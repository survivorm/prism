#!/usr/bin/env python3
"""D4-референс T11.1 (TZ_AT11_r2 §2, hard-гейт ±1e-3).

Estimand (зафиксирован, проверен 27.11): random-walk по глубине,
вложенные частичные суммы по глубине:
    h_0 константа (тот же для всех t),
    h_l(t) = h_0 + sum_{k=1..l} xi_k(t),  xi_k(t) ~ iid N(0, I_D),
    S_l(t) = Delta h_l(t) = sum_{k<=l} (xi_k(t+1) - xi_k(t))   (т.е. вложенные по l),
    ref(l, l') = median_t cos(S_l(t), S_{l'}(t)) -> sqrt(l/l')  (l <= l').

Теоретически: cos = ||S_l||/||S_{l'}|| = sqrt(l/l') (вложенность: глубокое
приращение содержит мелкое; iid N(0, l*I) и iid N(0, l'*I) с общим подпространством).

Пины (D=1024, T=384, seed=2024) — фактические выходы этого скрипта:
    (1,5)   0.4456
    (5,11)  0.6723
    (11,17) 0.8044
    (17,23) 0.8599
Теор. sqrt(l/l'): 0.4472 / 0.6742 / 0.8044 / 0.8597.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "4"
import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

D = 1024
T = 384
LAYERS = [1, 5, 11, 17, 23]
PAIRS = [(1, 5), (5, 11), (11, 17), (17, 23)]
SEED = 2024
PINS = {
    "1->5": 0.4456,
    "5->11": 0.6723,
    "11->17": 0.8044,
    "17->23": 0.8599,
}
TOL = 1e-3


def main():
    rng = np.random.default_rng(SEED)
    # h_0 — константа (общая для всех t): один вектор.
    _h0 = rng.standard_normal(D)
    # xi_k(t) ~ iid N(0, I_D) для k = 1..23, t = 0..T-1.
    # Храним как (Lmax, T, D) — 23*384*1024*8 = 72 МБ, ок.
    xi = rng.standard_normal((max(LAYERS), T, D))
    # S_l(t) = sum_{k=1..l} (xi_k(t+1) - xi_k(t))  — вложенные частичные суммы
    # по глубине, t = 0..T-2 (как в real S-когерентности T11.0: t = 0..381).
    dxi = xi[:, 1:, :] - xi[:, :-1, :]  # (Lmax, T-1, D)
    S = np.zeros((max(LAYERS), T - 1, D))
    acc = np.zeros((T - 1, D))
    for li in range(1, max(LAYERS) + 1):
        acc = acc + dxi[li - 1]
        S[li - 1] = acc  # S_l = сумма первых l слоёв

    out = {}
    ok = True
    for (a, b) in PAIRS:
        Sa = S[a - 1]  # (T-1, D)
        Sb = S[b - 1]
        Na = np.linalg.norm(Sa, axis=1)
        Nb = np.linalg.norm(Sb, axis=1)
        c = (Sa * Sb).sum(axis=1) / (Na * Nb)
        ref = float(np.median(c))
        theo = (a / b) ** 0.5
        pin = PINS[f"{a}->{b}"]
        ok = ok and abs(ref - pin) <= TOL
        out[f"{a}->{b}"] = {
            "ref": ref,
            "theo_sqrt": round(theo, 6),
            "pin": pin,
            "diff_pin": round(ref - pin, 6),
        }
    print(json.dumps({"ok": ok, "D": D, "T": T, "seed": SEED, "pairs": out},
                     ensure_ascii=False, indent=1))
    print("D4_SYNTH_OK" if ok else "D4_SYNTH_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
