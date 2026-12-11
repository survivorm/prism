#!/usr/bin/env python
"""B6-уточнение: перебрать λ-сетку и способы замера «усиления» и найти, что дало
числа 0.8915/0.7661/0.8008. Только диагностика. Гипотезы:
  H1 raw _solve(G,B,λ) при другом λ;
  H2 усиление = ‖Â‖_F/‖A_true‖_F (=тот же ‖Â‖_F, т.к. A_true=I, ‖I‖_F=√D) — уже проверено;
  H3 усиление = R_G(Â)/R_G(I) (R_G(A)=tr(AᵗGA)) — энергетическая норма, другая величина;
  H4 усиление = mean diag(Â);
  H5 held-out вариант: A с train-грамм, оценка на test-граммах (λ подбирается по LOO).
"""
import sys, math
from pathlib import Path
import torch
HERE = Path("/home/survivor/work/prism")
sys.path.insert(0, str(HERE / "experiments/e16")); sys.path.insert(0, str(HERE / "tools"))
import e16s_sb5 as SB5, prism_map as PM, e16s_sb2_sweep as M

torch.set_num_threads(4)
st = torch.load("/data/e16s_sb3a/sb3a_layers.pt", map_location="cpu", mmap=True)
mf = M.kfold(M.doc_slices(st["T_d"]), SB5.K_FOLDS)
D = SB5.D; I = torch.eye(D, dtype=torch.float64)
TZ = {3: 0.8915, 11: 0.7661, 23: 0.8008}
print("folds", len(mf), flush=True)
for l in SB5.A_TRIO:
    hQ = st["h_Q"][l].double()
    fg = [PM.fold_grams(hQ, hQ, f["test"]) for f in mf]
    G = sum(f["G"] for f in fg); B = sum(f["B"] for f in fg)
    print(f"=== слой {l}: заявлено {TZ[l]:.4f}", flush=True)
    for lam in PM.LAM_REL:
        A0 = PM._solve(G, B, lam)
        g_frob = float(A0.norm() / math.sqrt(D))
        g_RG = math.sqrt(float((A0.T * (G @ A0).T).sum()) / float((I.T * (G @ I).T).sum()))
        g_diag = float(A0.diagonal().mean())
        best = min(((abs(v - TZ[l]), lam, nm) for nm, v in
                    (("frob", g_frob), ("R_G", g_RG), ("diag", g_diag))), key=lambda t: t[0])
        print(f"  λ_rel={lam:<7g} frob={g_frob:.4f} R_G={g_RG:.4f} diag={g_diag:.4f}"
              f"   lam_abs={PM._lam_abs(G, lam):.4f}", flush=True)
    # held-out (H5): fit на Σ_{j≠k}, оценка gain по test-грамме k
    for lam in (1e-2, 1e-1, 1.0):
        gs = []
        for k, f in enumerate(fg):
            gtr = G - f["G"]; btr = B - f["B"]
            Ak = PM._solve(gtr, btr, lam)
            num = float((Ak.T * (f["G"] @ Ak).T).sum()); den = float((f["G"]).diagonal().sum())
            gs.append(math.sqrt(num / den))
        print(f"  H5 held-out R_G gain λ={lam:<7g} mean={sum(gs)/len(gs):.4f}", flush=True)
