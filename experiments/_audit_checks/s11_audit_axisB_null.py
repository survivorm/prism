"""Нуль-модель для оси B S11 r2c: воспроизводится ли контраст pair34-pair25 «мешком эмбеддингов»
(без attention вообще). Если да — ось B меряет структуру текста, а не вычисление модели."""
import sys
import numpy as np
import torch
sys.path.insert(0, "/home/survivor/work/prism/experiments/_audit_checks")
from phi_lib import TEXTS, tokens_of, load_model, phi_of_hidden

model, tok = load_model("gpt2", dtype=torch.float32, dev="cpu")
E = model.transformer.wte.weight.detach().numpy()   # [V,768]
print("E:", E.shape)

def phi_bag(ids, offsets, rowmin):
    a, b = offsets
    rows = []
    for i in range(rowmin, len(ids)):
        js = [i - a, i - b]
        if min(js) < 0:
            continue
        rows.append(E[ids[i]] + E[ids[js[0]]] + E[ids[js[1]]])
    H = np.stack(rows)
    return phi_of_hidden(H)["phi"]

out = []
for di, txt in enumerate(list(TEXTS.values())):
    ids = tokens_of(tok, txt, 160)
    p34 = phi_bag(ids, (3, 4), 5)
    p25 = phi_bag(ids, (2, 5), 5)
    d = None if (p34 is None or p25 is None) else p34 - p25
    print(f"doc{di} T={len(ids)}: pair34={p34}  pair25={p25}  Δ={d}", flush=True)
    if d is not None:
        out.append(d)
print(f"\nNULL-модель (мешок эмбеддингов): Δ_med по {len(out)} докам = {np.median(out):+.4f}  (модель: +0.3812 gpt2)")
print("S11_AUDIT_AXISB_NULL_DONE")
