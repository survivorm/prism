#!/usr/bin/env python3
"""E16s: ответ на вопрос оператора («повышение разрядности — помогает только на q8 или на q4
тоже, и на тех же промтах или любых?») через ПАРНЫЕ каналы, которые НЕ упираются в пол
абсолютной разрешимости. Disk-only, новых прогонов нет.

Каналы (Р-правило):
  U1 доза по плечам (Q4-FP, Q8-FP) и её отношение — «помогает ли q8 сильнее, чем q4»
  U2 согласованность знака по 32 промптам (binom) — «те же промты или любые»
  U3 парный t по промпт-средним (df=31) и cluster-bootstrap se
  U4Replication по половине промптов (нечётные/чётные группы) — воспроизводимость на
     подвыборке промптов, т.е. про «любые промты» напрямую
Единицы объявлены явно (затыка 4): unit=prompt (32), объект=средняя норма приращения по строкам.
"""
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

BUNDLES = Path("/data/tlj_bundles")
LAYERS = (4, 8, 12, 18, 23)
K, NP = 8, 32
B_BOOT = 3000
PEAK_EST_GB = 0.9
MIN_AVAIL_GB = 6.0


def die(m):
    print(f"FATAL {m}")
    raise SystemExit(1)


def gate_mem():
    hit = [l for l in Path("/proc/meminfo").read_text().splitlines()
           if l.startswith("MemAvailable:")]
    if not hit:
        die("MemAvailable не прочитан")
    av = int(hit[0].split()[1]) / 1e6
    print(f"[mem] avail={av:.1f} GB peak_est={PEAK_EST_GB}")
    if av < MIN_AVAIL_GB:
        die(f"avail {av:.1f} < {MIN_AVAIL_GB}")


def groups_from_h0(h0):
    import scipy.sparse as sp
    import scipy.sparse.csgraph as cs
    X = h0.astype(np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    C = X @ X.T
    np.fill_diagonal(C, -9.0)
    nc, lab = cs.connected_components(sp.csr_matrix((C > 0.999).astype(np.int8)
                                                   + np.eye(len(X), dtype=np.int8)), directed=False)
    groups = [list(np.where(lab == k)[0]) for k in range(nc)]
    if nc != NP or any(len(g) != K for g in groups):
        die(f"группировка не 32x8: nc={nc}")
    return groups


def binom_two_sided(k_pos, n):
    """Точный двусторонний биномиальный p при p=0.5 (n<=32, без внешних зависимостей)."""
    from math import comb
    pmf = [comb(n, i) * 0.5 ** n for i in range(n + 1)]
    p_obs = pmf[k_pos]
    return min(1.0, 2.0 * sum(p for p in pmf if p <= p_obs + 1e-15))


def main():
    gate_mem()
    t0 = time.time()
    tr = None
    sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    try:
        import trackio
        tr = trackio.init(project="prism", name="exp16s_sb8_universality_r3",
                          config={"device": "cpu", "log": "/tmp/sb8_universality_r3.log",
                                  "revision": "r3", "script_sha": sha, "layers": str(LAYERS),
                                  "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        tr.log({"step": 0.0, "stage": "init", "stage_s": 0.0})
    except Exception as e:                                    # noqa: BLE001
        print(f"[trackio] {type(e).__name__}: {e}")
    D = {a: np.load(BUNDLES / f"tlj_disc_{a}.npz") for a in ("FP", "FP2", "Q4", "Q8")}
    for a, n in D.items():
        assert n["h"].shape == (256, 32, 5, 1024), (a, n["h"].shape)
    groups = groups_from_h0(D["FP"]["h"][:, 0, 0, :])
    rng = np.random.default_rng(7)

    def boot_se(a, b, gidx):
        # r2: ПАДАЮЩИЙ self-test. r1 молча возвращал SD одиночных промптных разностей
        # (se=0.153 вместо 0.027), потому что `[... for i in rng.integers(0,m,B)]` итерируется
        # ПО ЗНАЧЕНИЯМ индексов: скалярный i берёт одну строку, а не перевыборку.
        A = np.array([a[g] for g in gidx])          # (m, K)
        Bv = np.array([b[g] for g in gidx])
        d = Bv - A                                   # (m, K) парные разности внутри промпта
        m = len(gidx)
        assert d.shape == (m, K), (d.shape, m, K)
        out = np.empty(B_BOOT)
        for j in range(B_BOOT):
            idx = rng.integers(0, m, m)              # переводбор ПРОМПТОВ с возвращением
            rep = Bv[idx].mean() - A[idx].mean()
            assert np.ndim(rep) == 0, f"реплика не скаляр: ndim={np.ndim(rep)}"
            out[j] = rep
        se = float(out.std(ddof=1))
        # ожидаемый порядок: se не может превышать se промпт-средних x sqrt(1+(K-1)/m)
        se_ref = float(d.mean(1).std(ddof=1) / math.sqrt(m))
        se_max = se_ref * math.sqrt(1 + (K - 1) / m) * 1.5
        if not (0.2 * se_ref <= se <= se_max):
            die(f"boot_se вне правдоподобного коридора: se={se:.5f} ref={se_ref:.5f} max={se_max:.5f}")
        return se

    res = {"meta": {"script": "experiments/e16/e16s_universality_q8q4.py",
                    "script_path": str(Path(__file__).resolve()),
                    "peak_est_gb": PEAK_EST_GB, "layers": list(LAYERS), "script_sha": sha,
                    "machine": {
                        "revision": "r3",
                        "estimands": "dose(arm) = mean_prompt( mean_seed(spd_arm - spd_FP) ), "
                                     "spd = mean_t ||h_t - h_{t-1}|| (row scalar)",
                        "formulas": {
                            "spd_row": "np.linalg.norm(np.diff(h[:,:,LI,:],axis=1),axis=2).mean(axis=1)",
                            "groups": "компоненты связности cos(h[:,0,0,:])>0.999, ровно 32x8 (assert)",
                            "se_promptmean": "std(ddof=1)(per-prompt paired diffs)/sqrt(32)  # ПАРА: промпт фиксирован",
                            "t_promptmean": "mean(G)/se_promptmean, df=31",
                            "binom_p_two_sided": "точный двусторонний бином при p=0.5 по числу положительных G",
                            "halves": "G[0::2] vs G[1::2] (непересекающиеся промпты)",
                            "gate_fp2": "|FP2 dose| < 0.5*|Q4 dose| во всех слоях",
                        },
                        "recomputed_in_r2": {
                            "se_boot": "значение r2/r3 валидно (B=3000, seed=7, починенный cluster-bootstrap "
                                       "по 32 промптам); ЗАМЕЩАЕТ r1, отозванный REV-2026-12-16-e (тот "
                                       "r1-столбец был SD одиночных промптных разностей: 0.15281 vs se 0.02761)",
                            "t_boot": "значение r2/r3 валидно; производное от se_boot",
                            "note": "в предыдущей ревизии этот блок назывался retracted_fields и объявлял "
                                    "поля как null — ошибочно: артефакт перезаписан и несёт пересчитанные "
                                    "числа, а не null (замечание P3 OUTSIDE_CHECK_CODE_ART_REVIEW_R1)",
                        },
                    },
                    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(
                        Path(__file__).resolve().parents[2]),
                        capture_output=True, text=True).stdout.strip(),
                    "units": "unit=prompt (32x8); object=row-mean ||h_t-h_{t-1}||; dose=arm-FP",
                    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
           "layers": {}, "gates": {}}
    assert res["meta"]["script"], "G7: артефакт обязан нести путь к скрипту"
    # гейт известного ответа: симметрия — перестановка плеч FP<->FP не меняет |dose|,
    # а FP vs FP2 (разные сиды, та же точность) обязана дать дозу порядка шума
    print("[gate] sanity FP-vs-FP2 ниже в каждом слое — смотрим таблицу")
    for LI, L in enumerate(LAYERS):
        sp_ = {}
        for a in ("FP", "FP2", "Q4", "Q8"):
            h = D[a]["h"][:, :, LI, :].astype(np.float32)
            sp_[a] = np.asarray(np.linalg.norm(np.diff(h, axis=1), axis=2).mean(axis=1),
                                dtype=np.float32).ravel().astype(float)
        row = {}
        for arm in ("Q4", "Q8", "FP2"):
            d = sp_[arm] - sp_["FP"]
            G = np.array([d[g].mean() for g in groups])
            se_b = boot_se(sp_["FP"], sp_[arm], groups)
            se_p = float(G.std(ddof=1) / math.sqrt(NP))
            t_p = float(G.mean() / se_p)
            signs = int((G > 0).sum())
            odd = [G[i] for i in range(NP) if i % 2 == 0]
            even = [G[i] for i in range(NP) if i % 2 == 1]
            row[arm] = {
                "dose": float(G.mean()), "se_promptmean": se_p, "t_promptmean": t_p,
                "se_boot": se_b, "t_boot": (float(G.mean() / se_b) if se_b else None),
                "n_prompt_positive": signs, "binom_p_two_sided": binom_two_sided(signs, NP),
                "half_odd_dose": float(np.mean(odd)), "half_even_dose": float(np.mean(even)),
                "half_ratio": float(np.mean(even) / np.mean(odd)) if np.mean(odd) else None,
            }
        if row["Q4"]["dose"] != 0:
            row["ratio_q8_over_q4"] = float(row["Q8"]["dose"] / row["Q4"]["dose"])
        # гейт: FP2 (та же точность, другой сид) обязан быть на порядок слабее Q4
        row["gate_fp2_vs_q4"] = {
            "fp2_abs_over_q4_abs": float(abs(row["FP2"]["dose"]) / abs(row["Q4"]["dose"])),
            "expect_lt": 0.5, "pass": bool(abs(row["FP2"]["dose"]) < 0.5 * abs(row["Q4"]["dose"])),
        }
        res["layers"][str(L)] = row
        for arm in ("Q4", "Q8", "FP2"):
            r = row[arm]
            print(f"[L{L} {arm}] dose={r['dose']:+.4f} t_prompt={r['t_promptmean']:+.2f} "
                  f"t_boot={r['t_boot']:+.2f} sign {r['n_prompt_positive']}/32 "
                  f"p={r['binom_p_two_sided']:.2g} halves {r['half_odd_dose']:+.4f}/"
                  f"{r['half_even_dose']:+.4f}")
        print(f"      ratio Q8/Q4={row.get('ratio_q8_over_q4', float('nan')):.3f} "
              f"gate_FP2 {row['gate_fp2_vs_q4']['fp2_abs_over_q4_abs']:.2f} "
              f"({'ok' if row['gate_fp2_vs_q4']['pass'] else 'FAIL'})")
        if not row["gate_fp2_vs_q4"]["pass"]:
            die(f"L{L}: FP2-доза не мала vs Q4 — плечи перепутаны или машина врёт")
        del sp_
    bad = [L for L, r in res["layers"].items() if not r["gate_fp2_vs_q4"]["pass"]]
    res["gates"] = {"fp2_null_all_layers": "PASS" if not bad else f"FAIL {bad}"}
    res["meta"]["peak_rss_gb"] = float(
        [l.split()[1] for l in Path("/proc/self/status").read_text().splitlines()
         if l.startswith("VmHWM:")][0]) / 1e6
    res["meta"]["duration_s"] = time.time() - t0
    out = Path("results/E16s/sb8_universality.json")
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(res, f, ensure_ascii=False, allow_nan=False, indent=1)
    tmp.replace(out)
    if tr is not None:
        tr.log({"step": time.time() - t0, "stage": "done", "stage_s": time.time() - t0,
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "ok"})
        tr.finish()
    print(f"[write] {out} peak_rss={res['meta']['peak_rss_gb']:.2f}")
    print("UNIVERSALITY_DONE")


if __name__ == "__main__":
    main()
