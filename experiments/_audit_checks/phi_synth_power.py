"""S11 r2c, гейт (c) — восстановление известного размера эффекта (TZ §6.2, U11).

«Известного φ» не существует (φ — внутренний масштаб фита fit_phi); известно
Δ_true — сдвиг, вносимый в синтетические ΔH. Конструкция (проверена замером 30.11):
x_t = p·x_{t-1} + ε_t — D-мерный гауссов AR(1); единичные состояния u_t = x_t/‖x_t‖.
Тогда приращения единичных состояний ведут себя как разности AR(1)(p), и АКФ-профиль
совпадает с эталоном, по которому fit_phi и определён:
  ρ(l) = (2p^l − p^{l-1} − p^{l+1}) / (2(1−p))   (l ≥ 1)
(проверено: p=0 → АКФ(1)=−0.495 vs эталон −0.5; p=0.3 → −0.348/−0.112 vs −0.35/−0.105).
Δ_true := p (истинная персистентность синтетических ΔH; «сдвиг» относительно нуля p=0).
Требование гейта: |φ̂ − Δ_true| ≤ 0.05 на каждом Δ_true (по всему ансамблю).

Запуск: .venv/bin/python experiments/_audit_checks/phi_synth_power.py [--out PATH]
Вывод: JSON {delta_true: [...], delta_hat: [...], max_abs_err: ..., per_seed: {...}}.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_synth_power")
sys.path.insert(0, os.path.abspath("experiments/_audit_checks"))
import numpy as np  # noqa: E402
from phi_lib import fit_phi, unit_delta_acf  # noqa: E402

T = 320          # длина траектории (как MAXLEN в пречеках)
D = 64           # размерность состояний
N_SEED = 50      # ансамбль
DELTA_TRUES = [0.00, 0.10, 0.30]
TOL = 0.05


def synth_trajectory(p, seed):
    """x_t = p·x_{t-1} + ε_t (D-мерный гауссов AR(1)); возвращает единичные состояния [T,D]."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=D)
    U = np.zeros((T, D))
    U[0] = x / np.linalg.norm(x)
    for t in range(1, T):
        x = p * x + rng.normal(size=D)
        U[t] = x / np.linalg.norm(x)
    return U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/local_probe/s11_synth_power.json")
    a = ap.parse_args()
    out = {"T": T, "D": D, "n_seed": N_SEED, "tol": TOL,
           "delta_true": DELTA_TRUES, "delta_hat": [], "max_abs_err": None, "per_seed": {}}
    worst = 0.0
    for p in DELTA_TRUES:
        phis = []
        for seed in range(N_SEED):
            U = synth_trajectory(p, seed)
            phi = fit_phi(unit_delta_acf(U, kmax=10))
            phis.append(phi)
        phis = np.asarray(phis)
        out["delta_hat"].append(float(np.median(phis)))
        out["per_seed"][f"{p:.2f}"] = {"phi_hat": [float(x) for x in phis],
                                       "max_abs_err": float(np.abs(phis - p).max())}
        worst = max(worst, float(np.abs(phis - p).max()))
    out["max_abs_err"] = worst
    out["ok"] = bool(worst <= TOL)
    out["marker"] = "SYNTH_POWER_OK" if out["ok"] else "SYNTH_POWER_FAIL"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"max_abs_err={worst:.4f} (tol {TOL}) -> {out['marker']}")
    for p in DELTA_TRUES:
        print(f"  Δ_true={p:.2f}: Δ̂_med={out['delta_hat'][DELTA_TRUES.index(p)]:.4f} "
              f"max_err={out['per_seed'][f'{p:.2f}']['max_abs_err']:.4f}")
    print(f"ARTIFACT {a.out}")
    print(out["marker"])


if __name__ == "__main__":
    main()
