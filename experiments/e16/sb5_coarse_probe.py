#!/usr/bin/env python3
"""Диагностика «грубости» карты (не метка, метрик не трогает).

Вопрос, поставленный ревьюером: «null_rand лучше identity — подозрительно; оправдать можно
только если карта очень грубая». Проверяется без логитов, по грамм-определениям машины:

  A = I + Δ  (chord_fit, λ по pooled LOO)  →  ||Δ||_F/√D   (= dist_I_folds у машины;
  для случайной ортогональной карты это √2≈1.414, для тождества 0),
  и энергию внедрения r = ||hΔ||/||h|| на holdout-фолдах = tr(ΔᵗGΔ)/⟨hᵗh⟩.

Если r оказывается того же порядка, что у случайной карты, обе карты — «мягкие» правки,
и разность null_rand vs identity лежит под разрешением прибора (это и надо зафиксировать).
Запуск: ./run_one.sh sb5_coarse "python3 experiments/e16/sb5_coarse_probe.py"
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import e16s_sb2_sweep as M            # noqa: E402
import e16s_sb5 as SB5                 # noqa: E402
import prism_map as PM                 # noqa: E402

STORE = os.environ.get("SB5_STORE", "/data/e16s_sb3a/sb3a_layers.pt")
OUT = HERE.parents[1] / "results/E16s/sb5_coarse_probe.json"


def main() -> int:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    st = torch.load(STORE, map_location="cpu", mmap=True)
    mf = M.kfold(M.doc_slices(st["T_d"]), SB5.K_FOLDS)
    I64 = torch.eye(SB5.D, dtype=torch.float64)
    rng = torch.Generator().manual_seed(SB5.SEED)
    rep = {}
    for l in SB5.A_TRIO:
        hF, hQ = st["h_F"][l], st["h_Q"][l]
        fg = [PM.fold_grams(hF, hQ, f["test"]) for f in mf]
        Al, lam, r2 = PM.chord_fit(fg)
        hh = sum(float(f["G"].trace()) for f in fg)          # Σ ⟨h_Qᵗh_Q⟩ по фолдам
        dE, dn = 0.0, []
        for f, A in zip(fg, Al):
            D_ = A - I64
            dE += PM.sse_gramm(D_, f["G"], torch.zeros_like(f["B"]), 0.0)
            dn.append(float(D_.norm() / math.sqrt(SB5.D)))
        # эталон «заметной» карты: случайная ортогональная (Qᵗ, ||Q||_F=√D ⇒ ||Q−I||/√D=√2)
        Qm, _ = torch.linalg.qr(torch.randn(SB5.D, SB5.D, generator=rng, dtype=torch.float64))
        oE = PM.sse_gramm(Qm - I64, sum(f["G"] for f in fg),
                          torch.zeros(SB5.D, SB5.D, dtype=torch.float64), 0.0)
        hhr = float(sum(f["G"].trace() for f in fg) / len(fg))
        rep[l] = {"lam": lam, "r2_loo": r2,
                  "rel_delta_norm_per_sqrtD": [round(x, 4) for x in dn],
                  "energy_ratio_hdelta_over_h": round(math.sqrt(max(dE, 0.0) / hh), 4),
                  "random_orth_energy_ratio": round(math.sqrt(oE / hhr), 4),
                  "identity_energy_ratio": 0.0}
        print(f"l={l:>2} lam={lam} r2_loo={r2:.4f} ||Δ||/√D={rep[l]['rel_delta_norm_per_sqrtD']} "
              f"||hΔ||/||h||={rep[l]['energy_ratio_hdelta_over_h']} "
              f"(случ.орт.={rep[l]['random_orth_energy_ratio']}, I=0)")
    out = {"kind": "diagnostic_no_verdict", "store": STORE, "store_sha256": SB5.sha256_file(Path(STORE)),
           "n_folds": SB5.K_FOLDS, "D": SB5.D, "per_layer": rep,
           "readout": ("||Δ||/√D: I=0, случайная ортогональная=√2. energy = ||hΔ||/||h|| на holdout. "
                       "Если energy(chord) того же порядка, что у мягкой карты, различие null_rand↔identity "
                       "не обязало быть видимым при разрешении ±0.113 nat (cluster-CI).")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    from artifact_io import dump_json_atomic
    dump_json_atomic(out, OUT)
    print("SB5_COARSE_OK", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
