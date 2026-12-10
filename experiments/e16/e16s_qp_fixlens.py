#!/usr/bin/env python
"""FIX (AUDIT_QWEN35_LENS): точные банды видимости и честный lensKL.
ГЕЙТ ДО ЧИСЕЛ: max|hs[-1]@W.T - logits| < 1e-4 (тождество головки), иначе FATAL.
Банды: доля L2-энергии D в top-k направлениях ТОЧНОЙ метрики головки M=W^T W (без nw):
  vis(D) = ||D@W||^2/||D||^2, энергетически = d^T M d / d^T d; top-k по собственным числам M.
lensKL(L): p=softmax(линза(L)_fp32), q=softmax(линза(L)_arm); L24 — тождественно logits."""
import sys, json, time, os
from pathlib import Path
sys.modules['fla'] = None
import torch
HERE = Path('/home/survivor/work/prism/experiments/e16')
sys.path.insert(0, str(HERE)); sys.path.insert(0, '/home/survivor/work/prism/tools')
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
W = m.lm_head.weight.data            # tied, точная
gtrue = 1.0 + m.model.norm.weight.data.float()   # СЕМАНТИКА qwen3_5: gain = 1+w
L = 24
log(f'модель RSS={rss():.1f}G | gain=1+w: mean={gtrue.mean():.3f} min={gtrue.min():.3f} max={gtrue.max():.3f}')

texts = json.loads(Path('/home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json').read_text())['texts']
IDS = [tok(texts[i][:180], return_tensors='pt').input_ids for i in (14, 37, 44)]

@torch.no_grad()
def pass_hs(keep):
    for n, p in quant_targets(m):
        p.data.copy_(fake_quant(p.data, 4, 128) if (p.data_ptr() != eptr and keep(n)) else orig[n])
    out = []
    for ids in IDS:
        o = m(input_ids=ids, use_cache=False, output_hidden_states=True)
        out.append([h[0].float() for h in o.hidden_states])
        del o
    return out

@torch.no_grad()
def pass_fp32():
    for n, p in quant_targets(m): p.data.copy_(orig[n])
    out, gate = [], None
    for j, ids in enumerate(IDS):
        o = m(input_ids=ids, use_cache=False, output_hidden_states=True)
        out.append([h[0].float() for h in o.hidden_states])
        if j == 0:
            d = (out[0][L] @ W.T - o.logits[0].float()).abs().max().item()
            gate = d
        del o
    return out, gate

REF, gate = pass_fp32()
if not (gate < 1e-4):
    print(f'FATAL: тождество головки не сошлось, max|Δ|={gate:.2e}'); sys.exit(2)
log(f'ГЕЙТ ПРОЙДЕН: hs[-1]@W.T == logits, max|Δ|={gate:.2e}')

# точная метрика головки: собственные числа W^T W (1024x1024, ровно)
Mm = (W.T @ W) / W.shape[0]
assert torch.allclose(Mm, Mm.T, atol=1e-5), 'M не симметрична'
ev, U = torch.linalg.eigh(Mm.double())
ev = ev.flip(0).float(); U = U.flip(1).float()
cum = ev.cumsum(0) / ev.sum()
k50 = int((cum < 0.5).sum()) + 1; k90 = int((cum < 0.9).sum()) + 1
log(f'спектр точной метрики: k50={k50} k90={k90} (сравнить со старым k90=779 на неверной метрике)')

def lens(H, l):
    if l == L: return H[L] @ W.T                       # тождественно
    h = H[l]
    return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * gtrue) @ W.T

def kl_rows(P, Q):
    out = []
    for s in range(0, P.shape[0], 8):
        la = torch.log_softmax(P[s:s+8], -1); lb = torch.log_softmax(Q[s:s+8], -1)
        out.append((la.exp() * (la - lb)).sum(-1)); del la, lb
    return torch.cat(out)

print('\nдок  L | vis_b0 vis_all (top-k90, точная метрика) | klL_b0 klL_all | rel_b0 rel_all')
ARMS = {}
for arm, keep in [('b0', lambda n: n.startswith('model.layers.0.')), ('all', lambda n: True)]:
    Q = pass_hs(keep); ARMS[arm] = Q
    log(f'рука {arm} RSS={rss():.1f}G')
for j in range(3):
    for l in (1, 6, 12, 24):
        vis, kl, rel = {}, {}, {}
        for arm in ('b0', 'all'):
            D = ARMS[arm][j][l] - REF[j][l]
            proj = D @ U[:, :k90]
            vis[arm] = float((proj * proj).sum() / (D * D).sum().clamp_min(1e-30))
            rel[arm] = float(D.norm() / REF[j][l].norm())
            k = kl_rows(lens(REF[j], l), lens(ARMS[arm][j], l)).mean()
            kl[arm] = float(k)
        print(f' {j+1:2d} L{l:02d} | {vis["b0"]:.3f} {vis["all"]:.3f} | {kl["b0"]:.4f} {kl["all"]:.4f} | {rel["b0"]:.4f} {rel["all"]:.4f}', flush=True)
log('DONE FIXLENS')
