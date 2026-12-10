#!/usr/bin/env python
"""ОБРАТНАЯ ЗАДАЧА: разъехать e(инжекция) и g(перенос).
Для блоков {0,3,8,14,19,23}: кван одного блока, rel(L) по всем слоям + ABS-L2 ‖D(L)‖
+ профиль ‖h_fp32(L)‖ по глубине. U-форма s(L24) обязана объясняться либо прыжком
на слое инжекции (e), либо наклоном после неё (g)."""
import sys, json, time, os
from pathlib import Path
sys.modules['fla'] = None
import torch
HERE = Path('/home/survivor/work/prism/experiments/e16')
sys.path.insert(0, str(HERE)); sys.path.insert(0, '/home/survivor/work/prism/tools')
import e16s_sb2_sweep as M
from e16s_sb2_extract import quant_targets, fake_quant
avail = int(open('/proc/meminfo').read().split('MemAvailable:')[1].split('kB')[0]) / 1048576
if avail < 10.5: print(f'FATAL avail={avail:.1f}G'); sys.exit(1)
print(f'гейт ok avail={avail:.1f}G', flush=True)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)
def rss(): return int(open(f'/proc/{os.getpid()}/statm').read().split()[1])*4/1048576

dev = Path('/data/Qwen/Qwen3.5-0.8B')
import transformers
m = transformers.AutoModelForCausalLM.from_pretrained(str(dev), dtype=torch.float32).eval()
eptr = m.model.embed_tokens.weight.data_ptr()
orig = {n: p.data.clone() for n, p in quant_targets(m)}
L = 24
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(dev))
texts = json.loads(Path('/home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json').read_text())['texts']
IDS = [tok(texts[i][:180], return_tensors='pt').input_ids for i in (14, 37, 44)]

def quant_sel(keep, bits, grp):
    for n, p in quant_targets(m):
        p.data.copy_(fake_quant(p.data, bits, grp) if (p.data_ptr() != eptr and keep(n)) else orig[n])

@torch.no_grad()
def traj(keep, bits=4, grp=128):
    quant_sel(keep, bits, grp)
    rel, abs_, hn = [], [], []
    for j, ids in enumerate(IDS):
        o = m(input_ids=ids, use_cache=False, output_hidden_states=True)
        H = [h[0].float() for h in o.hidden_states]  # L0..L24
        R = REF[j]
        rel.append([float((H[l]-R[l]).norm()/R[l].norm()) for l in range(L+1)])
        abs_.append([float((H[l]-R[l]).norm()) for l in range(L+1)])
        del o
    return rel, abs_

@torch.no_grad()
def ref():
    for n, p in quant_targets(m): p.data.copy_(orig[n])
    R, HN = [], []
    for ids in IDS:
        o = m(input_ids=ids, use_cache=False, output_hidden_states=True)
        R.append([h[0].float() for h in o.hidden_states])
        HN.append([float(h[0].float().norm()) for h in o.hidden_states])
        del o
    return R, HN

REF, HNORM = ref()
log(f'fp32 ref готова; RSS={rss():.1f}G')
print(' ‖h_fp32‖ по глубине (док37):', ' '.join(f'{v/1e3:.1f}' for v in HNORM[1]))
SEL = {0: lambda n: n.startswith('model.layers.0.'), 3: lambda n: n.startswith('model.layers.3.'),
       8: lambda n: n.startswith('model.layers.8.'), 14: lambda n: n.startswith('model.layers.14.'),
       19: lambda n: n.startswith('model.layers.19.'), 23: lambda n: n.startswith('model.layers.23.')}
print('\nблок | rel(L) инж-1,инж,инж+1,инж+3,+6,+12,L24 | abs(L24) | abs(инж)/abs(L24)')
SEL_REL = {}
for b, keep in SEL.items():
    rel, abs_ = traj(keep)
    rel = torch.tensor(rel).mean(0); abs_ = torch.tensor(abs_).mean(0)
    idx = [max(0,b-1), b, min(L,b+1), min(L,b+3), min(L,b+6), min(L,b+12), L]
    SEL_REL[b] = float(rel[L])
    print(f'{b:4d} | ' + ' '.join(f'{rel[i]:.3f}' for i in idx) + f' | {abs_[L]:.2f} | {abs_[min(L,b+1)]/max(abs_[L],1e-9):.2f}')
    log(f'блок {b} готов RSS={rss():.1f}G')

print('\nU-стабильность по СЕТКЕ: rel(L24) тем же 6 блокам при 3bit/g32')
for b, keep in SEL.items():
    rel, abs_ = traj(keep, bits=3, grp=32)
    print(f'  b{b:02d}: rel4={SEL_REL[b]:.3f}  rel3={torch.tensor(rel).mean(0)[L]:.3f}')
log('DONE INJ')
