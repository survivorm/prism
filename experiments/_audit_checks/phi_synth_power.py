"""Калибровка прибора φ на СИНТЕТИКЕ с известной правдой (не Kaggle, CPU, секунды).

Зачем: S10/T34 утверждает «конус несёт вариацию, но не вязкость». Проверка S10 на реальных данных
показывает ТОЛЬКО отсутствие эффекта; чтобы отличить «эффекта нет» от «прибор не видит», нужен
синтетик, где вязкость заведомо лежит в конусе. Этот скрипт его ставит.

Схема: H_t = C*m + a_t*m + sum_j b_tj * r_j + noise, где m — направление конуса (||m||=1),
a_t — AR(1) с phi=cone_phi (вязкость В КОНУСЕ), b_tj — AR(1) с phi=orth_phi в ортогональном
подпространстве (вязкость В ОСТАТКЕ), C — постоянный офсет (доминирующее общее направление).

Метрики: phi_base, phi_decone (снято m), phi_de1 (снят PC1), phi_de32 (сняты топ-32 PC),
phi_pc1_only (реконструкция mean + a_t*v1 — проверка вырожденности прибора на низкоранговых данных).

Запуск: PRISM_KAGGLE_ROOT=/tmp/x .venv/bin/python experiments/_audit_checks/phi_synth_power.py
Артефакт: $PRISM_KAGGLE_ROOT/results/theory_phi/synth_power.json (копируется в results/local_probe/)
"""
import os, json
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phi_lib import phi_of_hidden

D, T = 768, 256
SEED = 11


def metrics(Hx):
    Hx = np.asarray(Hx, dtype=np.float64)
    m = Hx.mean(0)
    mm = m / max(np.linalg.norm(m), 1e-12)
    Xc = Hx - m
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    v1 = Vt[0]
    out = {
        "phi_base": phi_of_hidden(Hx)["phi"],
        "phi_decone": phi_of_hidden(Hx - np.outer(Hx @ mm, mm))["phi"],
        "phi_de1": phi_of_hidden(Xc - np.outer(Xc @ v1, v1) + m)["phi"],
        "phi_de32": phi_of_hidden(Xc - (Xc @ Vt[:32].T) @ Vt[:32] + m)["phi"],
        # низкоранговая реконструкция: mean + a_t*v1 (проверка вырожденности прибора)
        "phi_pc1_only": phi_of_hidden(np.outer(Xc @ v1, v1) + m)["phi"],
        "var_pc1": float(S[0] ** 2 / (S ** 2).sum()),
        "cos_m_v1": float(abs(np.dot(mm, v1))),
    }
    return out


def ar1(p, n, rng):
    x = np.zeros(n)
    e = rng.randn(n)
    for t in range(1, n):
        x[t] = p * x[t - 1] + e[t]
    return x


def scenario(rng, cone_phi, orth_phi, C=2.0, k=31, amp_cone=1.0, amp_orth=1.0, noise=0.02):
    """C — постоянный офсет вдоль конуса. C=2 даёт |cos(H,m)|~0.38 — диапазон реальных моделей
    (в S10 медианный cos(H_t,m) = 0.32..0.72). При C>=8 (cos~0.99) прибор слеп к радиальной
    гладкости — это видно на кривой слепоты ниже; реальные модели в этой зоне НЕ находятся."""
    m0 = rng.randn(D); m0 /= np.linalg.norm(m0)
    Q, _ = np.linalg.qr(np.column_stack([m0[:, None], rng.randn(D, D - 1)]))
    M, R = Q[:, 0], Q[:, 1:]
    a = ar1(cone_phi, T, rng)
    smooth = np.zeros((T, D))
    if orth_phi > 0:
        for j in range(k):
            smooth += np.outer(ar1(orth_phi, T, rng), R[:, j]) * amp_orth / np.sqrt(k)
    H = C * M + amp_cone * np.outer(a, M) + smooth + noise * (rng.randn(T, D - 1) @ R.T)
    return H


def main():
    root = os.environ.get("PRISM_KAGGLE_ROOT", "/tmp/kphi")
    os.makedirs(os.path.join(root, "results", "theory_phi"), exist_ok=True)
    rng = np.random.RandomState(SEED)
    cases = [
        ("белый шум (пол)", None),
        ("вязкость ТОЛЬКО в конусе (a_t AR .95)", (0.95, 0.0)),
        ("вязкость ТОЛЬКО в остатке (b AR .95)", (0.0, 0.95)),
        ("оба гладкие (.95/.95)", (0.95, 0.95)),
        ("оба белые (сильный конус)", (0.0, 0.0)),
    ]
    art = {"D": D, "T": T, "seed": SEED, "cases": []}
    print(f"{'сценарий':40s} {'base':>6s} {'decone':>7s} {'de1':>6s} {'de32':>6s} {'pc1only':>8s} {'var1':>6s}")
    for tag, spec in cases:
        H = rng.randn(T, D) if spec is None else scenario(rng, spec[0], spec[1])
        r = metrics(H)
        art["cases"].append(dict(tag=tag, **r))
        print(f"{tag:40s} {r['phi_base']:6.3f} {r['phi_decone']:7.3f} {r['phi_de1']:6.3f} "
              f"{r['phi_de32']:6.3f} {r['phi_pc1_only']:8.3f} {r['var_pc1']:6.3f}")
    # кривая слепоты: насколько доминирующий офсет C прячет вязкость конуса от phi_base
    print("\nКривая слепоты (вязкость ТОЛЬКО в конусе, a_t AR .95; растёт постоянный офсет C):")
    print(f"{'C':>6s} {'cos(H,m) медиана':>17s} {'phi_base':>9s} {'phi_decone':>11s}")
    sweep = []
    for C in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        H = scenario(rng, 0.95, 0.0, C=C)
        r = metrics(H)
        m = H.mean(0); mm = m / np.linalg.norm(m)
        cosM = float(np.mean(H @ mm / np.linalg.norm(H, axis=1)))
        sweep.append({"C": C, "cos_H_m": cosM, "phi_base": r["phi_base"], "phi_decone": r["phi_decone"]})
        print(f"{C:6.1f} {cosM:17.3f} {r['phi_base']:9.3f} {r['phi_decone']:11.3f}")
    art["blindness_sweep"] = sweep
    p = os.path.join(root, "results", "theory_phi", "synth_power.json")
    json.dump(art, open(p, "w"), indent=1)
    print(f"\nартефакт: {p}")
    print("ЧТЕНИЕ: если 'вязкость ТОЛЬКО в конусе' даёт base >> decone — тест S10 имеет силу;")
    print("         если 'вязкость ТОЛЬКО в остатке' даёт base ~ decone ~ пол — прибор слеп к остатку;")
    print("         pc1only далеко от base — прибор вырожден на низкоранговых данных.")


if __name__ == "__main__":
    main()
