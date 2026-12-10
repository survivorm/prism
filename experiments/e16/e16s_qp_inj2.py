#!/usr/bin/env python
"""QP-INJ r2 (закрытия ревью QP_AUDIT_REVIEW П1.4/П1.5, П2.1/П2.3):
1) gain-identity ГЕЙТ: rms(hs[-2])*(1+w) == hs[-1] (сама семантика gain, чего r1-гейт не ловил);
2) head_identity на ВСЕХ 3 докуках и на руке all (r1-гейт мерил один дока, fp32);
3) разложение abs(L)/‖h(L)‖ по ВСЕМ L для б0/б23 (строгое e/g, чего r1 не давал);
4) ранг-пара б0/б23, обе сетки, БЕЗ округления (5 знаков), ПО ДОКАМ (n=3, разброс);
5) банды в двух метриках: WᵀW (gain≡1) vs diag(g)WᵀW diag(g) — разница ярлыка «точная».
МЕХАНИКА (docs/AUDIT_QWEN35_LENS.md §tie): OutputRecorder пишет в [-1] выход последнего блока,
затем tie_last_hidden_states ЗАМЕНЯЕТ [-1] на normed; истинный pre-norm срез L24 в hidden_states
ОТСУТСТВУЕТ — снимается pre-hook'ом на m.model.norm. Слоты 0..L-1 при этом честные raw
(гейт lower-shift это проверяет).
r1 (e16s_qp_inj.py, sha 07b087ddc9cfdd80) не тронут — его числа в AUDIT_QWEN35_LENS.json."""
import sys, json, time, os
from pathlib import Path
sys.modules['fla'] = None
import torch
sys.path.insert(0, '/home/survivor/work/prism/experiments/e16')
sys.path.insert(0, '/home/survivor/work/prism/tools')
from e16s_sb2_extract import quant_targets, fake_quant

avail = int(open('/proc/meminfo').read().split('MemAvailable:')[1].split('kB')[0]) / 1048576
if avail < 10.5:
    print(f'FATAL avail={avail:.1f}G'); sys.exit(1)
print(f'гейт ok avail={avail:.1f}G', flush=True)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)
def rss(): return int(open(f'/proc/{os.getpid()}/statm').read().split()[1])*4/1048576

dev = Path('/data/Qwen/Qwen3.5-0.8B')
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(str(dev))
m = AutoModelForCausalLM.from_pretrained(str(dev), dtype=torch.float32).eval()
eptr = m.model.embed_tokens.weight.data_ptr()
orig = {n: p.data.clone() for n, p in quant_targets(m)}
W = m.lm_head.weight.data
g = 1.0 + m.model.norm.weight.data.float()
L = 24
log(f'модель RSS={rss():.1f}G | gain=1+w mean={g.mean():.4f} min={g.min():.4f} max={g.max():.4f}')

texts = json.loads(Path('/home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json').read_text())['texts']
IDS = [tok(texts[i][:180], return_tensors='pt').input_ids for i in (14, 37, 44)]

def set_arm(keep, bits=4, grp=128):
    for n, p in quant_targets(m):
        p.data.copy_(fake_quant(p.data, bits, grp) if (keep is not None and p.data_ptr() != eptr and keep(n)) else orig[n])

@torch.no_grad()
def full(keep=None, bits=4, grp=128):
    set_arm(keep, bits, grp)
    HS, LG = [], []
    RAW = {}
    hk = m.model.norm.register_forward_pre_hook(lambda mod, i: RAW.__setitem__('x', i[0][0].detach()))
    try:
        for ids in IDS:
            o = m(input_ids=ids, use_cache=False, output_hidden_states=True)
            hs = [h[0].float() for h in o.hidden_states] + [RAW['x'].float()]  # +истинный pre-norm срез L24
            HS.append(hs); LG.append(o.logits[0].float())
            del o
    finally:
        hk.remove()
    return HS, LG

# гейты
REF, RL = full()   # HS теперь длины L+2: [0..24] + [25]=raw24 (pre-norm)
RAWS = L + 1
d1 = max(float((REF[j][L] @ W.T - RL[j]).abs().max()) for j in range(3))
# gain-identity НАДЛЕЖАЩИМИ тензорами: norm(истинный pre-norm) == H[L]
with torch.no_grad():
    d2 = max(float((m.model.norm(REF[j][RAWS]) - REF[j][L]).abs().max()) for j in range(3))
# lower-shift: H[L-1] — это выход блока L-2 (не L-1) — проверяем хуком
outs = {}
hk2 = m.model.layers[L-2].register_forward_hook(lambda mod, i, o: outs.__setitem__('x', o.detach()))
with torch.no_grad(): m(input_ids=IDS[0], use_cache=False, output_hidden_states=True)
hk2.remove()
d4 = float((outs['x'] - REF[0][L-1]).abs().max())
if d1 > 1e-4 or d2 > 1e-4 or d4 > 1e-4:
    print(f'FATAL гейты: head={d1:.2e} gain(norm(raw24)==H24)={d2:.2e} lower_shift(H23==блок22)={d4:.2e}'); sys.exit(2)
log(f'ГЕЙТЫ: head_identity(all 3 дока)={d1:.2e} gain_identity(norm(raw24)==H24)={d2:.2e} lower_shift(H23==выход блока22)={d4:.2e}')
# head_identity на руке all
AQS, AQL = full(lambda n: True)
d3 = max(float((AQS[j][L] @ W.T - AQL[j]).abs().max()) for j in range(3))
log(f'head_identity на arm=all: {d3:.2e} (не гейт, наблюдение: W не квантуется eptr-guard’ом)')

# (3) разложение abs/h по всем L для б0/б23 + (4) ранг-пара по докукам без округления
SEL = {0: lambda n: n.startswith('model.layers.0.'), 23: lambda n: n.startswith('model.layers.23.')}
ABS = {}; RELDOC = {}
for tag, keep in [('b0', SEL[0]), ('b23', SEL[23])]:
    Q, _ = full(keep)
    ABS[tag] = [[float((Q[j][l] - REF[j][l]).norm()) for l in range(RAWS + 1)] for j in range(3)]
    RELDOC[tag] = [[ABS[tag][j][l] / float(REF[j][l].norm()) for l in range(RAWS + 1)] for j in range(3)]
Q3 = {}
for tag, keep in [('b0', SEL[0]), ('b23', SEL[23])]:
    Q3[tag], _ = full(keep, bits=3, grp=32)
print('\n(3) abs(L)/||h(L)|| по всем L (док37, j=1), б0 и б23 — e/g разложение:')
print('   ВНИМАНИЕ: L=24 — post-norm пространство (tie); сопоставимые между собой только L<=23 (raw):')
for tag in ('b0', 'b23'):
    row = [ABS[tag][1][l] / float(REF[1][l].norm()) for l in range(L+1)]
    print(f'  {tag}: ' + ' '.join(f'{v:.3f}' for v in row), flush=True)
print('  ||h_fp32|| (док37), e3: ' + ' '.join(f'{float(REF[1][l].norm())/1e3:.2f}' for l in range(L+1)) + f' | raw24={float(REF[1][RAWS].norm())/1e3:.2f}')
print('  rel23 (raw, предпоследний сохранённый срез = выход блока22): б0=' + ' '.join(f'{RELDOC["b0"][j][L-1]:.5f}' for j in range(3))
      + ' б23=' + ' '.join(f'{RELDOC["b23"][j][L-1]:.5f}' for j in range(3)))
print('  rel_raw24 (pre-norm, истинный вход norm): б0=' + ' '.join(f'{RELDOC["b0"][j][RAWS]:.5f}' for j in range(3))
      + ' б23=' + ' '.join(f'{RELDOC["b23"][j][RAWS]:.5f}' for j in range(3)))
print('\n(4) ранг-пара б0/б23, rel(L24) по докукам, 5 знаков:')
for tag in ('b0', 'b23'):
    r4 = [RELDOC[tag][j][L] for j in range(3)]
    r3 = [float((Q3[tag][j][L] - REF[j][L]).norm() / REF[j][L].norm()) for j in range(3)]
    print(f'  {tag}: 4bit ' + ' '.join(f'{v:.5f}' for v in r4) + ' | 3bit ' + ' '.join(f'{v:.5f}' for v in r3), flush=True)

# (5) банды: две метрики, рука all, L6/L12 (середина) — ярлык «точная»
Mm = (W.T @ W) / W.shape[0]; Mg = ((W * g).T @ (W * g)) / W.shape[0]
for name, Mx in (('WtW', Mm), ('diag(g)WtWdiag(g)', Mg)):
    ev, U = torch.linalg.eigh(Mx.double()); ev = ev.flip(0).float(); U = U.flip(1).float()
    k90 = int(((ev.cumsum(0) / ev.sum()) < 0.9).sum()) + 1
    line = [f'{name} k90={k90}:']
    for l in (6, 12):
        for j in range(3):
            D = AQS[j][l] - REF[j][l]
            p = D @ U[:, :k90]
            line.append(f'L{l}d{j+1}={float((p*p).sum()/(D*D).sum()):.3f}')
    print('  ' + ' '.join(line), flush=True)
log('DONE INJ2')
