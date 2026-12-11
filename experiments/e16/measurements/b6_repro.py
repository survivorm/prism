#!/usr/bin/env python
"""B6-воспроизведение (диагностика, без вердикта): какое именно выражение дало
числа 0.8915/0.7661/0.8008 в таблице TZ_E16S_SB5M §1.1.

known-answer: h_F := h_Q ⇒ верная карта ровно A=I (B=G).
Сравниваются ТРИ вызова на реальных граммах:
  (1) raw  = _solve(G,B,λ)                 — «абсолютный», prior-среднее A0=0
  (2) delta= _solve(G,B−G,λ)+I             — то, что реально делает chord_fit (A0=I)
  (3) chord_fit(hF:=hQ)                    — вся производственная машина целиком
Аналитическое ожидание: (2) и (3) дают A=I ровно (gain 1.0000, |A−I|=0) при любом λ;
(1) даёт gain<1 и, при B=G, gain = g/(g+λ) по направлениям ⇒ числа таблицы должны
совпасть с (1). Если совпадает — формулировка §1.1 про «известный ответ» относится не
к производственному вызову, и T1-обнаружитель ловит не тот дефект.
"""
import sys, math, json
from pathlib import Path
import torch

HERE = Path("/home/survivor/work/prism")
sys.path.insert(0, str(HERE / "experiments/e16"))
sys.path.insert(0, str(HERE / "tools"))
import e16s_sb5 as SB5          # noqa: E402
import prism_map as PM          # noqa: E402
import e16s_sb2_sweep as M    # kfold/doc_slices (канонический источник, как в sb5_spec_probe)

STORE = "/data/e16s_sb3a/sb3a_layers.pt"
LAM = 0.1

torch.set_num_threads(4)
st = torch.load(STORE, map_location="cpu", mmap=True)
mf = M.kfold(M.doc_slices(st["T_d"]), SB5.K_FOLDS)
D = SB5.D
I = torch.eye(D, dtype=torch.float64)
print(f"store={STORE} folds={len(mf)} D={D} lam={LAM}", flush=True)

for l in SB5.A_TRIO:
    hQ = st["h_Q"][l].double()
    n = hQ.shape[0]
    # known-answer: h_F := h_Q  (точные нули не трогаем, копия не нужна — только граммы)
    fg = [PM.fold_grams(hQ, hQ, f["test"]) for f in mf]
    G = sum(f["G"] for f in fg)
    B = sum(f["B"] for f in fg)
    assert torch.allclose(G, B, atol=0, rtol=0) or float((G - B).abs().max()) == 0.0, \
        f"слой {l}: B != G, известная истина не построена"
    lam_abs = PM._lam_abs(G, LAM)

    A_raw = PM._solve(G, B, LAM)                  # A0 = 0
    A_del = PM._solve(G, B - G, LAM) + I          # A0 = I (производственный вызов)
    A_mac, lam_mac, r2_mac = PM.chord_fit(fg)     # вся машина, λ выбирает сама

    def rep(A, name):
        gain = float(A.norm() / math.sqrt(D))
        dev = float((A - I).norm() / math.sqrt(D))
        print(f"слой {l:>2} {name:<34} gain={gain:.4f}  ‖A−I‖/√D={dev:.4f}", flush=True)
        return {"gain": gain, "dev": dev}

    out = {"lam_rel": LAM, "lam_abs": lam_abs,
           "raw": rep(A_raw, "raw _solve(G,B,λ)   A0=0"),
           "delta": rep(A_del, "delta _solve(G,B-G,λ)+I A0=I")}
    Am = A_mac[0] if isinstance(A_mac, list) else A_mac
    out["machine"] = rep(Am, f"chord_fit (λ*={lam_mac:g}, r2={r2_mac:.4f})")
    # что говорит ТЗ
    tz = {3: 0.8915, 11: 0.7661, 23: 0.8008}[l]
    print(f"          ТЗ §1.1 заявляет gain={tz:.4f} → |raw−ТЗ|={abs(out['raw']['gain']-tz):.4f} "
          f"|Δ−ТЗ|={abs(out['delta']['gain']-tz):.4f}", flush=True)
    print(f"          lam_abs={lam_abs:.4f}  diag(G): mean={float(G.diagonal().mean()):.4f} "
          f"max={float(G.diagonal().max()):.4f}", flush=True)
