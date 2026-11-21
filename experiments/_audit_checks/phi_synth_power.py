"""Калибровка прибора φ на СИНТЕТИКЕ с известной правдой (CPU, секунды).

Зачем: S10/T34 утверждает «конус несёт вариацию, но не вязкость». Проверка S10 на реальных данных
показывает ТОЛЬКО отсутствие эффекта; чтобы отличить «эффекта нет» от «прибор не видит», нужен
синтетик, где вязкость заведомо лежит в конусе.

Схема: H_t = C*m + a_t*w + sum_j b_tj*r_j + noise, где m — направление среднего (конуса),
w — направление ФЛУКТУАЦИИ, повёрнутое к m на угол theta (поэтому |cos(m,v1)| = cos(theta) ~ реальные
0.695..0.944), a_t — AR(1) с phi=cone_phi (вязкость В КОНУСЕ), b_tj — AR(1) с phi=orth_phi в
ортогональном дополнении (вязкость В ОСТАТКЕ), C — постоянный офсет (доминирующее общее направление).

Второй блок — «кривая переносимости»: та же конусная вязкость при реальных T (доки S10: 76..320) и
реальном угле m↔w, чтобы запас над наблюдаемым |Δ| <= 0.014 не выдавался за больший, чем он есть.

Провенанс: пишет sha256 самого скрипта, seed, аргументы, started_at. Запуск (правило 7.2 — через
trackio): ./run_one.sh phi_synth_cal "python3 experiments/trackio_run.py phi_synth_cal --rev r1 \\
    --seed 11 --device cpu --model synth -- .venv/bin/python experiments/_audit_checks/phi_synth_power.py"
"""
import os, json, sys, hashlib, platform
from datetime import datetime, timezone
import numpy as np

# phi_lib при импорте делает os.makedirs(PRISM_KAGGLE_ROOT) (по умолчанию /kaggle) — локальный
# прогон без этой строки падает с PermissionError. На Kaggle переменная уже задана снаружи.
os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_local")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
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
        # какую долю дисперсии PC1 реально снимает вычитание конуса (cos^2 угла m↔v1)
        "pc1_share_removed_by_decone": float(np.dot(mm, v1) ** 2),
        # ВНИМАНИЕ: (T,)/(T,1) даёт матрицу (T,T) — keepdims здесь был бы багом (cos>1);
        # считаем без keepdims, как в phi_s10_cone.py (там einsum).
        "cone": float(np.mean((Hx @ mm) / np.maximum(np.linalg.norm(Hx, axis=1), 1e-12))),
    }
    return out


def ar1(p, n, rng):
    x = np.zeros(n)
    e = rng.randn(n)
    for t in range(1, n):
        x[t] = p * x[t - 1] + e[t]
    return x


def basis(rng, theta):
    """m — направление среднего; w — направление флуктуации под углом theta к m (cos(m,w)=cos theta)."""
    m0 = rng.randn(D); m0 /= np.linalg.norm(m0)
    q = rng.randn(D); q -= (q @ m0) * m0; q /= np.linalg.norm(q)
    w = np.cos(theta) * m0 + np.sin(theta) * q
    return m0, w / np.linalg.norm(w)


def scenario(rng, cone_phi, orth_phi, C=2.0, Tn=None, theta=0.0, k=31,
             amp_cone=1.0, amp_orth=1.0, noise=0.02):
    """C — постоянный офсет. theta=0 => PC1 совпадает с m; theta~0.7 => |cos(m,v1)|~0.76 (реальные
    модели 0.695..0.944). k=31 гладких направлений в остатке (иначе de32 зависит от ранга — см. N8)."""
    Tn = Tn or T
    m0, w = basis(rng, theta)
    Q, _ = np.linalg.qr(np.column_stack([m0[:, None], rng.randn(D, D - 1)]))
    R = Q[:, 1:]
    a = ar1(cone_phi, Tn, rng)
    smooth = np.zeros((Tn, D))
    if orth_phi > 0:
        for j in range(k):
            smooth += np.outer(ar1(orth_phi, Tn, rng), R[:, j]) * amp_orth / np.sqrt(k)
    return C * m0 + amp_cone * np.outer(a, w) + smooth + noise * (rng.randn(Tn, D - 1) @ R.T)


def main():
    root = os.environ.get("PRISM_KAGGLE_ROOT", "/tmp/kphi")
    outdir = os.path.join(root, "results", "theory_phi")
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.RandomState(SEED)
    art = {
        "D": D, "T": T, "seed": SEED, "started_at": datetime.now(timezone.utc).isoformat(),
        "script": os.path.basename(__file__),
        "script_sha256_16": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16],
        "numpy": np.__version__, "host": platform.node(), "device": "cpu",
        "observed_real": {"abs_delta_med": 0.014, "delta_std_range": [0.003, 0.009],
                          "cone_range": [0.317, 0.767], "cos_m_v1_range": [0.695, 0.944],
                          "T_docs": [76, 320]},
    }
    cases = [
        ("белый шум (пол)", None),
        ("вязкость ТОЛЬКО в конусе (theta=0, C=2)", (0.95, 0.0, dict(theta=0.0, C=2.0))),
        ("вязкость ТОЛЬКО в остатке (theta=0, C=2)", (0.0, 0.95, dict(theta=0.0, C=2.0))),
        ("оба гладкие (theta=0, C=2)", (0.95, 0.95, dict(theta=0.0, C=2.0))),
        ("оба белые (сильный конус C=2)", (0.0, 0.0, dict(theta=0.0, C=2.0))),
    ]
    print(f"{'сценарий':44s} {'base':>6s} {'decone':>7s} {'de1':>6s} {'de32':>6s} {'pc1only':>8s} {'var1':>6s} {'cone':>5s}")
    for tag, spec in cases:
        H = rng.randn(T, D) if spec is None else scenario(rng, spec[0], spec[1], **spec[2])
        r = metrics(H)
        art.setdefault("cases", []).append(dict(tag=tag, **r))
        print(f"{tag:44s} {r['phi_base']:6.3f} {r['phi_decone']:7.3f} {r['phi_de1']:6.3f} "
              f"{r['phi_de32']:6.3f} {r['phi_pc1_only']:8.3f} {r['var_pc1']:6.3f} {r['cone']:5.3f}")

    # --- кривая переносимости: конусная вязкость при РЕАЛЬНЫХ T и углах m↔PC1 ---------------
    print("\nКривая переносимости (вязкость ТОЛЬКО в конусе, AR .95): реальные T и |cos(m,v1)|")
    print(f"{'T':>5s} {'theta':>6s} {'|cos(m,v1)|':>12s} {'cone':>6s} {'base':>6s} {'decone':>7s} {'Δ':>7s} {'запас/0.014':>12s}")
    transfer = []
    for Tn in (120, 256, 320):
        for theta in (0.0, 0.35, 0.55, 0.70, 0.85):
            H = scenario(rng, 0.95, 0.0, C=2.0, Tn=Tn, theta=theta)
            r = metrics(H)
            d = (r["phi_base"] - r["phi_decone"]) if r["phi_decone"] is not None else None
            transfer.append(dict(T=Tn, theta=theta, cos_m_v1=r["cos_m_v1"], cone=r["cone"],
                                 phi_base=r["phi_base"], phi_decone=r["phi_decone"], delta=d))
            print(f"{Tn:5d} {theta:6.2f} {r['cos_m_v1']:12.3f} {r['cone']:6.3f} {r['phi_base']:6.3f} "
                  f"{r['phi_decone']:7.3f} {d:7.3f} {(d / 0.014 if d is not None else float('nan')):12.1f}")
    art["transfer"] = transfer

    # --- согласование по наблюдаемому phi_base: сколько Δ дала бы конусная вязкость ---------
    # Реальные phi_base = 0.116..0.219. В сценариях выше base = 0.23..0.49 — там «было бы видно»
    # завышено. Здесь амплитуда гладкости подбирается так, чтобы base совпал с реальным уровнем.
    print("\nСогласование по phi_base (вязкость ТОЛЬКО в конусе, theta=0.70, T=120):")
    print(f"{'amp_cone':>9s} {'base':>6s} {'decone':>7s} {'Δ':>7s}")
    matched_rows = []
    for amp in (1.0, 0.6, 0.35, 0.2, 0.12, 0.07, 0.04):
        r = metrics(scenario(rng, 0.95, 0.0, C=2.0, Tn=120, theta=0.70, amp_cone=amp))
        d = (r["phi_base"] - r["phi_decone"]) if r["phi_decone"] is not None else None
        matched_rows.append({"amp_cone": amp, **r})
        print(f"{amp:9.2f} {r['phi_base']:6.3f} {r['phi_decone']:7.3f} {d:7.3f}")
    art["matched_phi_base"] = matched_rows

    # --- кривая слепоты по силе офсета ------------------------------------------------
    print("\nКривая слепоты (вязкость ТОЛЬКО в конусе, theta=0; растёт офсет C):")
    print(f"{'C':>6s} {'cos(H,m)':>9s} {'phi_base':>9s} {'phi_decone':>11s}")
    sweep = []
    for C in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        r = metrics(scenario(rng, 0.95, 0.0, C=C))
        sweep.append({"C": C, **r})
        print(f"{C:6.1f} {r['cone']:9.3f} {r['phi_base']:9.3f} {r['phi_decone']:11.3f}")
    art["blindness_sweep"] = sweep

    # --- ранг гладкого остатка (N8: de32 зависит от него) -----------------------------
    print("\nРанг гладкого остатка k -> de32 (сколько гладких направлений в остатке):")
    print(f"{'k':>4s} {'de32':>6s}")
    rank = []
    for k in (8, 31, 64, 128, 256):
        r = metrics(scenario(rng, 0.0, 0.95, C=2.0, k=k))
        rank.append({"k": k, "de32": r["phi_de32"], "phi_base": r["phi_base"]})
        print(f"{k:4d} {r['phi_de32']:6.3f}")
    art["rank_sweep"] = rank

    art["finished_at"] = datetime.now(timezone.utc).isoformat()
    art["status"] = "ok"
    p = os.path.join(outdir, "synth_power.json")
    json.dump(art, open(p, "w"), indent=1, default=float)
    print(f"\nартефакт: {p}")
    print("ЧТЕНИЕ: 'вязкость ТОЛЬКО в конусе' при реальном T/угле даёт Δ из кривой переносимости —")
    print("         именно этот запас, а не лучший случай theta=0/T=256, сравнивать с |Δ|<=0.014.")


if __name__ == "__main__":
    main()
