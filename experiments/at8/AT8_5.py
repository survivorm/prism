#!/usr/bin/env python3
"""AT8_5 (T8.3b): локализация в CE-канале — disk-only реанализ стора AT8_3.

ТЗ: docs/TZ_AT8_5.md (r2). Машина: at8_5-r2. Форвардов: 0.

Вход (read-only): results/AT8/AT8_3_LOCALIZATION_store.json (sha сверяется с
`store_sha256` claim r3). Выход: results/AT8/AT8_5_CE_LOCALIZATION.json +
AT8_5_manifest.json + AT8_5_machine_calibration.json.

Геометрия — **per-doc** (B1): T_i, cut_i, D_i из стора; общий носитель
d_com = min_i D_i − 1 = 96. Конвенция оси (M6): ce[p] = CE предсказания токена
p+1 ⇒ позиция d после конца вставки = ce[cut_i + 9n + d − 1].
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
from scipy import optimize, stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

MACHINE = "at8_5-r2"  # правило r2.1 (позитивный контроль — фикс прибора)
SUBREV = "r2.3"
SEED = 0
DOSES = (2, 4, 8, 16)
ZONES = {"Z1": (0, 3), "Z2": (4, 31), "Z3": (32, 96)}
ALPHA = 0.05
N_PERM = 2000
N_BOOT = 10000
MIN_CONS = 9          # конвенция «окна» AT8_3 для d*
MIN_DOSES = 3         # агрегация §4.0

STORE = os.path.join(ROOT, "results", "AT8", "AT8_3_LOCALIZATION_store.json")
CLAIM_R3 = os.path.join(ROOT, "results", "AT8", "AT8_3_LOCALIZATION.json")
MANIFEST_R3 = os.path.join(ROOT, "results", "AT8", "AT8_3_LOCALIZATION_manifest.json")
TZ = os.path.join(ROOT, "docs", "TZ_AT8_5.md")
OUT = os.path.join(ROOT, "results", "AT8", "AT8_5_CE_LOCALIZATION.json")
MANIFEST = os.path.join(ROOT, "results", "AT8", "AT8_5_manifest.json")
CALIB = os.path.join(ROOT, "results", "AT8", "AT8_5_machine_calibration.json")
LOG = os.path.join(ROOT, "logs", "AT8", "AT8_5_run.log")

_t0 = time.time()


def logline(msg):
    line = f"[{time.time() - _t0:7.1f}s] {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------- trackio ------------------------------------
def init_trackio():
    tr = None
    try:
        import trackio
        trackio.init(project="prism", name=f"expAT8_5_ce_loc_{SUBREV}")
        trackio.log({"started_at": datetime.now(timezone.utc).isoformat(),
                     "device": "cpu",
                     "model": "at8_3_store(reanalysis)",
                     "log": os.path.relpath(LOG, ROOT),
                     "revision": SUBREV, "script_sha": sha256_file(__file__),
                     "seed": SEED}, step=0)
    except Exception as e:  # noqa: BLE001
        logline(f"trackio: init недоступен ({e}) — продолжаю без trackio")
        tr = None
    return tr


def tstage(tr, name):
    if tr is not None:
        try:
            tr.log({"stage": name, "stage_s": round(time.time() - _t0, 1)})
        except Exception:  # noqa: BLE001
            pass


def finish_trackio(tr, status):
    if tr is not None:
        try:
            tr.log({"finished_at": datetime.now(timezone.utc).isoformat(),
                    "status": status,
                    "duration_s": round(time.time() - _t0, 1)},
                   step=round(time.time() - _t0, 1))
        except Exception:  # noqa: BLE001
            pass


# ------------------------------- статистика --------------------------------
def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        prev = max(prev, min(1.0, (m - i) * p))
        out[k] = prev
    return out


def sign_test(vals):
    v = np.asarray(vals, dtype="float64")
    k = int(np.sum(v > 0))
    n = int(np.sum(v != 0))
    if n == 0:
        return dict(k=0, n=0, p=1.0)
    return dict(k=k, n=n, p=float(stats.binomtest(k, n, 0.5).pvalue))


def boot_ci(vals, rng, n_boot=N_BOOT):
    v = np.asarray(vals, dtype="float64")
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return dict(lo=float(np.percentile(means, 2.5)),
                hi=float(np.percentile(means, 97.5)),
                mean=float(v.mean()))


def ols_slope(x, y):
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    xm = x - x.mean()
    den = float(np.sum(xm * xm))
    return 0.0 if den == 0.0 else float(np.sum(xm * (y - y.mean())) / den)


def flip_null_p95(vals, n_perm=N_PERM, seed=SEED):
    """p95 |mean_i(π_i·v_i)| центрированный — нуль на ТОЙ ЖЕ статистике (B3)."""
    v = np.asarray(vals, dtype="float64")
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, v.size))
    means = (signs * v).mean(axis=1)
    means = means - means.mean()
    return float(np.percentile(np.abs(means), 95))


def flip_null_slope_p95(profile, lo, hi, n_perm=N_PERM, seed=SEED):
    """p95 |slope| нуль-профиля по sign-flip (B6, поле эквивалентности)."""
    p = np.asarray(profile, dtype="float64")[lo:hi + 1]
    p = p - p.mean()
    rng = np.random.default_rng(seed)
    x = np.arange(lo, hi + 1, dtype="float64")
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, p.size))
    slopes = np.array([ols_slope(x, s * p) for s in signs])
    return float(np.percentile(np.abs(slopes), 95))


def flip_null_pos_p95(per_doc_profiles, n_perm=N_PERM, seed=SEED):
    """p95 |mean_i(pi_i * x_i(d))| по пулу (перестановки x позиции) — нуль ТОЙ ЖЕ
    статистики для позиционного профиля (M2: как записано в ТЗ §3)."""
    X = np.asarray(per_doc_profiles, dtype="float64")   # [n_docs, d]
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, X.shape[0]))
    prof = np.einsum("bd,dn->bn", signs, X) / X.shape[0]
    return float(np.percentile(np.abs(prof), 95))


def seam_decay_test(per_a, per_b, n_perm=N_PERM, seed=SEED):
    """D1 = |mean_i a_i| - |mean_i b_i| с p из знаковой перестановки ПО ДОКАМ
    (пара (a_i, b_i) умножается на один знак) — как записано в ТЗ §3."""
    a = np.asarray(per_a, dtype="float64")
    b = np.asarray(per_b, dtype="float64")
    d1 = abs(a.mean()) - abs(b.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, a.size))
    pa = (signs * a).mean(axis=1)
    pb = (signs * b).mean(axis=1)
    perm = np.abs(pa) - np.abs(pb)
    p = float((1 + int(np.sum(perm >= d1))) / (n_perm + 1))
    return dict(D1=float(d1), p=p, k=int(np.sum(per_a > per_b)), n=int(a.size))


def fit_exp(d, y):
    d = np.asarray(d, dtype="float64")
    y = np.abs(np.asarray(y, dtype="float64"))
    A0 = float(max(y.max(), 1e-9))
    try:
        popt, _ = optimize.curve_fit(
            lambda t, A, xi, c: A * np.exp(-t / xi) + c, d, y,
            p0=(A0, 10.0, 0.0),
            bounds=([0.0, 1e-3, -np.inf], [1e3, 1e4, np.inf]), maxfev=20000)
        pred = popt[0] * np.exp(-d / popt[1]) + popt[2]
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
        return dict(A=float(popt[0]), xi=float(popt[1]), c=float(popt[2]),
                    r2=float(r2) if r2 is not None else None)
    except Exception as e:  # noqa: BLE001
        logline(f"fit_exp: сбой curve_fit ({e}) — ξ не оценена (note)")
        return None


# ------------------------------- данные ------------------------------------
def doc_geometry(store, problems=None):
    """Per-doc геометрия (B1) + проверка D_i = T_i − cut_i − 1 (гейт S2).

    РБ2 (ревью r2): при переданном `problems` док с `D_i != T_i − cut_i − 1`
    ОТБРАСЫВАЕТСЯ с записью в `problems` — дальше работает существующая ветка
    `problems → gate_fail → INSTRUMENT_DEFECT` (§5 ТЗ: claim, а не SystemExit/
    трейсбек). Вызов без `problems` сохраняет прежнее поведение (ValueError) для
    внешних потребителей (experiments/at8/AT8_5_audit.py вызывает с одним аргументом).
    Возвращает (geo, d_com); d_com is None — если валидных доков не осталось
    (ветка исполняется в main → claim INSTRUMENT_DEFECT).
    """
    geo = {}
    for name, d in store.items():
        if name == "__config__":
            continue
        T, cut, D = int(d["T"]), int(d["cut"]), int(d["D"])
        if D != T - cut - 1:
            msg = f"S2: {name}: D={D} != T-cut-1={T - cut - 1}"
            if problems is None:
                raise ValueError(msg)
            problems.append(msg)
            continue
        geo[name] = dict(T=T, cut=cut, D=D, domain=d["domain"],
                         sha=d["sha"])
    if not geo:
        return geo, None
    d_com = min(g["D"] for g in geo.values()) - 1
    return geo, d_com


def series_lengths(T, n):
    return {"loop": T + 9 * n - 1, "fillerA": T + 9 * n - 1,
            "fillerB": T + 9 * n - 1, "rand": T + 144 - 1, "ctrl": T - 1}


class BuildError(RuntimeError):
    """Ассерт уровня данных, который обязан стать claim INSTRUMENT_DEFECT (M1)."""


def build(store, geo, d_com, problems):
    """Δ, ΔB, N по докам/дозам на d ∈ [0, d_com]; R_16; report_long."""
    dz, dzB, nz = {n: [] for n in DOSES}, {n: [] for n in DOSES}, \
        {n: [] for n in DOSES}
    rz, ralt, rc_f, long_docs = [], [], [], []
    for name, g in geo.items():
        T, cut = g["T"], g["cut"]
        ser = store[name]["series"]
        if len(ser.get("ctrl", {}).get("ce", [])) != T - 1:
            problems.append(f"S2: {name}: длина ce ctrl")
        for n in DOSES:
            Ln = 9 * n
            if len(ser[f"n{n}"]["loop"]["ce"]) != series_lengths(T, n)["loop"]:
                problems.append(f"S2: {name} n{n}: длина ce")
            arr = {}
            for cond in ("loop", "fillerA", "fillerB"):
                a = np.asarray(ser[f"n{n}"][cond]["ce"], dtype="float64")
                if not np.all(np.isfinite(a)):
                    problems.append(f"S2: {name} n{n} {cond}: NaN/inf")
                arr[cond] = a
            idx = cut + Ln + np.arange(d_com + 1) - 1
            if idx.max() >= arr["loop"].size or idx.min() < 0:
                problems.append(f"S2: {name} n{n}: индекс d вне ce")
                continue
            dz[n].append(arr["loop"][idx] - arr["fillerA"][idx])
            dzB[n].append(arr["loop"][idx] - arr["fillerB"][idx])
            nz[n].append(arr["fillerA"][idx] - arr["fillerB"][idx])
        ar = np.asarray(ser["n16"]["rand"]["ce"], dtype="float64")
        af = np.asarray(ser["n16"]["fillerA"]["ce"], dtype="float64")
        ac = np.asarray(ser["ctrl"]["ce"], dtype="float64")
        if ar.size == series_lengths(T, 16)["rand"] and ac.size == T - 1:
            idx16 = cut + 144 + np.arange(d_com + 1) - 1
            idxc = cut + np.arange(d_com + 1) - 1
            # позитивный контроль (r2.1): случайная вставка vs БЕЗ вставки
            rz.append(ar[idx16] - ac[idxc])
            ralt.append(ar[idx16] - af[idx16])       # старый контроль (r2)
            rc_f.append(af[idx16] - ac[idxc])        # filler vs ctrl (note)
        else:
            problems.append(f"S2: {name}: длина ce rand/ctrl")
        # report-only: d ∈ [97, 126] у доков с D_i = 127
        if g["D"] - 1 >= 97:
            a16 = np.asarray(ser["n16"]["loop"]["ce"], dtype="float64")
            b16 = np.asarray(ser["n16"]["fillerA"]["ce"], dtype="float64")
            idxl = cut + 144 + np.arange(97, 126) - 1
            if idxl.max() < a16.size:
                long_docs.append((name, a16[idxl] - b16[idxl]))
    return dz, dzB, nz, np.asarray(rz), np.asarray(ralt), np.asarray(rc_f), \
        long_docs


def compute(dz, dzB, nz, rz, d_com, n_docs, ralt=None, rc_f=None):
    # M1: рассинхрон рядов не должен убивать процесс — возвращаемся в problems
    for n in DOSES:
        if not (len(dz[n]) == len(nz[n]) == len(dzB[n]) == n_docs):
            raise BuildError(f"S2: n{n}: рядов {len(dz[n])}/{len(nz[n])}/"
                             f"{len(dzB[n])} != доков {n_docs}")
    rng = np.random.default_rng(SEED)
    theta, m_slope, theta_pos = {}, {}, {}
    dbar = {n: np.mean(np.asarray(dz[n]), axis=0) for n in DOSES}
    nbar = {n: np.mean(np.asarray(nz[n]), axis=0) for n in DOSES}
    for n in DOSES:
        for z, (lo, hi) in ZONES.items():
            per_doc = np.asarray([float(np.mean(x[lo:hi + 1]))
                                  for x in nz[n]])
            theta[(n, z)] = flip_null_p95(per_doc)
        theta_pos[n] = flip_null_pos_p95(nz[n])
        m_slope[n] = flip_null_slope_p95(np.abs(nbar[n]), ZONES["Z3"][0],
                                         ZONES["Z3"][1])
    pvals, zstats = {}, {}
    for n in DOSES:
        for z, (lo, hi) in ZONES.items():
            v = np.asarray([float(np.mean(x[lo:hi + 1])) for x in dz[n]])
            st = sign_test(v)
            ci = boot_ci(v, rng)
            pvals[f"n{n}|{z}"] = st["p"]
            zstats[f"n{n}|{z}"] = dict(
                k=st["k"], n=st["n"], p=st["p"], mean=ci["mean"],
                ci_lo=ci["lo"], ci_hi=ci["hi"], theta=theta[(n, z)],
                pass_abs=bool(abs(ci["mean"]) >= theta[(n, z)]))
    res = dict(theta={f"n{n}|{z}": theta[(n, z)] for n in DOSES
                      for z in ZONES},
               m_slope={str(n): m_slope[n] for n in DOSES},
               theta_pos={str(n): theta_pos[n] for n in DOSES},
               zones=zstats, holm=holm(pvals), per_dose={})
    dgrid = np.arange(d_com + 1)
    for n in DOSES:
        th = theta_pos[n]
        below = np.abs(dbar[n]) < th
        d_star = None
        for d in range(d_com + 1):
            win = below[d:min(d + MIN_CONS, d_com + 1)]
            if win.size == MIN_CONS and bool(win.all()):
                d_star = int(d)
                break
        z3lo, z3hi = ZONES["Z3"]
        a0 = float(np.mean(np.abs(dbar[n][z3lo:z3lo + MIN_CONS])))
        a1 = float(np.mean(np.abs(dbar[n][z3hi - MIN_CONS + 1:z3hi + 1])))
        slope_abs = ols_slope(dgrid[z3lo:], np.abs(dbar[n][z3lo:]))
        if a0 >= th:
            rel = (a1 - a0) / a0
            flat = bool(abs(rel) <= 0.5)
            down = bool(rel <= -0.5)
            up = bool(rel >= 0.5)
        else:
            rel = None
            flat = down = up = False
        ms = m_slope[n]
        fit = fit_exp(dgrid, dbar[n])
        # спад у шва: D1 = |Δ̄(Z1)| − |Δ̄(Z2)|, p — sign-flip по докам (ТЗ §3, B1)
        per_a = [float(np.mean(x[0:4])) for x in dz[n]]
        per_b = [float(np.mean(x[4:32])) for x in dz[n]]
        sdt = seam_decay_test(per_a, per_b)
        decay = bool(sdt["p"] < ALPHA and sdt["D1"] > 0)
        res["per_dose"][str(n)] = dict(
            theta_pos=th, m_slope=ms,
            dz1=float(np.mean(dbar[n][0:4])),
            dz2=float(np.mean(dbar[n][4:32])),
            dz3=float(np.mean(dbar[n][32:])),
            d_star=d_star,
            xi=(fit["xi"] if fit else None),
            c=(fit["c"] if fit else None),
            r2=(fit["r2"] if fit else None),
            P96=float(np.sum(dbar[n])),
            P31=float(np.sum(dbar[n][:32])),
            slope_abs_z3=float(slope_abs),
            a0=float(a0), a1=float(a1), rel_tail=rel,
            tail_nonzero=bool(a1 >= th), tail_absent=bool(a0 < th),
            flat=flat, down=down, up=up,
            seam_decay=decay,
            seam_decay_p=float(sdt["p"]), seam_decay_D1=float(sdt["D1"]),
            seam_decay_k_vs=dict(k=int(sdt["k"]), n=int(sdt["n"]),
                                 rule="D1=|mean(Z1)|-|mean(Z2)|; p=sign-flip по докам"),
            slope_sign=sign_test([ols_slope(dgrid[z3lo:],
                                            np.abs(np.asarray(x)[z3lo:]))
                                  for x in dz[n]]))
        res["per_dose"][str(n)]["dzB1"] = float(np.mean(
            np.mean(np.asarray(dzB[n])[:, 0:4], axis=0)))
        res["per_dose"][str(n)]["dzB2"] = float(np.mean(
            np.mean(np.asarray(dzB[n])[:, 4:32], axis=0)))
    # позитивный контроль
    pc_p = {}
    for z, (lo, hi) in ZONES.items():
        v = np.asarray([float(np.mean(x[lo:hi + 1])) for x in rz])
        pc_p[z] = sign_test(v)["p"]
    pc_adj = holm(pc_p)
    res["pos_control"] = {}
    for z, (lo, hi) in ZONES.items():
        v = np.asarray([float(np.mean(x[lo:hi + 1])) for x in rz])
        res["pos_control"][z] = dict(k=sign_test(v)["k"], n=int(len(v)),
                                     p=pc_p[z], holm_p=pc_adj[z],
                                     mean=float(v.mean()))
    res["pos_control_pass"] = bool(
        any(p < ALPHA for p in pc_adj.values()) and
        all(res["pos_control"][z]["mean"] > 0 for z in ZONES))
    # старый контроль (r2): rand − fillerA — публикуется, гейт не решает
    res["pos_control_alt"] = {}
    if ralt is not None:
        for z, (lo, hi) in ZONES.items():
            v = np.asarray([float(np.mean(x[lo:hi + 1])) for x in ralt])
            st = sign_test(v)
            res["pos_control_alt"][z] = dict(k=st["k"], n=int(len(v)),
                                             p=st["p"], mean=float(v.mean()))
    res["filler_vs_ctrl"] = {}
    if rc_f is not None:
        for z, (lo, hi) in ZONES.items():
            v = np.asarray([float(np.mean(x[lo:hi + 1])) for x in rc_f])
            res["filler_vs_ctrl"][z] = dict(mean=float(v.mean()),
                                            k=sign_test(v)["k"],
                                            p=sign_test(v)["p"])
    # нуль плоский: знаковый тест N̄ против 0 по 12 клеткам
    res["null_flat"] = {}
    for n in DOSES:
        for z, (lo, hi) in ZONES.items():
            v = np.asarray([float(np.mean(x[lo:hi + 1])) for x in nz[n]])
            st = sign_test(v)
            res["null_flat"][f"n{n}|{z}"] = dict(k=st["k"], n=st["n"],
                                                 p=st["p"],
                                                 mean=float(v.mean()))
    res["null_shift"] = bool(any(st["p"] < ALPHA
                                 for st in res["null_flat"].values()))
    return res, dbar


# ------------------------------- вердикт -----------------------------------
def zone_state(res, n, z):
    key = f"n{n}|{z}"
    return bool(res["holm"][key] < ALPHA and res["zones"][key]["pass_abs"])


def decide(res):
    """Дерево §4.1: disjoint по приоритету + catch-all."""
    if res["gate_fail"]:
        return "INSTRUMENT_DEFECT", res["gate_fail"]
    if not res["pos_control_pass"]:
        return "INSTRUMENT_DEFECT", "позитивный контроль rand−ctrl не значим (ожидание >0)"
    per = res["per_dose"]

    def pred_branch(n):
        pd = per[str(n)]
        z1, z2, z3 = (zone_state(res, n, "Z1"), zone_state(res, n, "Z2"),
                      zone_state(res, n, "Z3"))
        flat, down, _up = pd["flat"], pd["down"], pd["up"]
        decay, d_star = pd["seam_decay"], pd["d_star"]
        if z1 and z2 and z3 and flat and decay and pd["tail_nonzero"]:
            return "CE_LOCALIZED_STABLE"
        if z3 and flat and not decay:
            return "CE_PERSISTENT"
        if (z1 or z2) and not z3:
            return "CE_LOCALIZED_FINITE"
        if z1 and z2 and decay and down and d_star is not None:
            return "CE_DECAY_TAIL"
        if not z1 and not z2 and not z3:
            return "CE_NULL"
        return None

    labels = [pred_branch(n) for n in DOSES]
    for v in ("CE_LOCALIZED_STABLE", "CE_PERSISTENT", "CE_LOCALIZED_FINITE",
              "CE_DECAY_TAIL", "CE_NULL"):
        hits = [n for n, lab in zip(DOSES, labels) if lab == v]
        if len(hits) >= MIN_DOSES:
            return v, f"{len(hits)}/4 доз: {hits}"
    return ("CE_INCONSISTENT_ACROSS_DOSES",
            f"ни одна ветвь не набрала {MIN_DOSES}/4: {labels}")


def two_part(res):
    """Exploratory (Z1/Z2) и confirmatory (Z3-хвост) метки §1/§7."""
    per = res["per_dose"]
    exp_hits, conf_hits = [], []
    for n in DOSES:
        pd = per[str(n)]
        z1, z2, z3 = (zone_state(res, n, "Z1"), zone_state(res, n, "Z2"),
                      zone_state(res, n, "Z3"))
        if z1 or z2:
            exp_hits.append("CE_EDGE_SIGNAL")
        else:
            exp_hits.append("CE_EDGE_NULL")
        if z3 and pd["flat"] and pd["seam_decay"]:
            conf_hits.append("CE_TAIL_STABLE")
        elif z3 and pd["flat"]:
            conf_hits.append("CE_TAIL_PLATEAU")
        elif pd["down"] and pd["d_star"] is not None:
            conf_hits.append("CE_TAIL_DECAY")
        else:
            conf_hits.append("CE_TAIL_NULL")
    def majority(labels):
        # B2: строгое большинство; ничья не решается порядком обхода set
        for lab in sorted(set(labels)):
            if labels.count(lab) * 2 > len(labels):
                return lab, f"{labels.count(lab)}/{len(labels)}"
        return "TIE", f"ничья {len(labels)//2}/{len(labels)}"
    return dict(exploratory=majority(exp_hits)[0],
                exploratory_hits=majority(exp_hits)[1],
                confirmatory=majority(conf_hits)[0],
                confirmatory_hits=majority(conf_hits)[1],
                labels=exp_hits, tail_labels=conf_hits)


def lodo(store, geo, d_com, full_verdict):
    out = {}
    domains = sorted({g["domain"] for g in geo.values()})
    for dom in domains:
        keep = {k: g for k, g in geo.items() if g["domain"] != dom}
        probs = []
        dz, dzB, nz, rz, ralt, rcf, _ = build({k: store[k] for k in keep},
                                              keep, d_com, probs)
        r, _ = compute(dz, dzB, nz, rz, d_com, len(keep), ralt, rcf)
        r["gate_fail"] = None if not probs else "; ".join(probs)
        v, why = decide(r)
        out[dom] = dict(verdict=v, reason=why, same=bool(v == full_verdict))
        logline(f"LODO без {dom}: {v} "
                f"({'совпал' if v == full_verdict else 'РАСХОЖДЕНИЕ'})")
    return out


# --------------------------------- main ------------------------------------
def write_instrument_defect(reason, got_sha):
    claim = dict(experiment="AT8_5", machine=MACHINE,
                 machine_subrevision=SUBREV, mode="reanalysis-disk-only",
                 channel="ce_next_token", scope="insertion_effect_ce",
                 estimator="loop_vs_fillerA",
                 tz=os.path.relpath(TZ, ROOT), tz_sha256=sha256_file(TZ),
                 script_sha256=sha256_file(__file__), store_sha256=got_sha,
                 verdict="INSTRUMENT_DEFECT", verdict_reason=reason,
                 q_closure_status="OPEN (долг: починить прибор, ≤30 мин, повтор)",
                 gates={"gate_fail": reason})
    dump_json_atomic(claim, OUT)
    dump_json_atomic(dict(experiment="AT8_5", machine=MACHINE,
                          claim=os.path.relpath(OUT, ROOT),
                          claim_sha256=sha256_file(OUT),
                          verdict="INSTRUMENT_DEFECT", gate_fail=reason,
                          store_sha256=got_sha), MANIFEST)
    return 1


def main():
    t_start = datetime.now(timezone.utc).isoformat()
    tr = init_trackio()
    logline(f"AT8_5 start machine={MACHINE} TZ={os.path.relpath(TZ, ROOT)}")
    status = "crash"
    try:
        claim_r3 = json.load(open(CLAIM_R3))
        want = claim_r3.get("store_sha256")
        got = sha256_file(STORE)
        logline(f"S_sha: store {got[:16]}… vs claim r3 {str(want)[:16]}…; "
                f"claim r3 sha {sha256_file(CLAIM_R3)[:16]}…")
        if got != want:
            status = "ok"      # claim записан — это штатный исход, не краш прогона
            return write_instrument_defect(
                f"S_sha: store {got[:16]} != claim {str(want)[:16]}", got)
        store = json.load(open(STORE))
        tstage(tr, "load")
        # РБ2: геометрия пишется в problems (§5 ТЗ — claim, не исключение)
        problems = []
        geo, d_com = doc_geometry(store, problems)
        if d_com is None:      # ни одного дока с корректной геометрией
            logline(f"S2 геометрия: {problems} → claim INSTRUMENT_DEFECT")
            status = "ok"      # claim записан — это штатный исход, не краш
            return write_instrument_defect("; ".join(problems), got)
        logline(f"доков {len(geo)}, d_com={d_com}, "
                f"D<127: {[k for k, g in geo.items() if g['D'] < 127]}"
                + (f"; геометрия отброшена: {problems}" if problems else ""))
        # S3: sha документов против манифеста r3
        m3 = json.load(open(MANIFEST_R3))
        docs_sha = m3.get("docs_sha256") or m3.get("docs") or {}
        n_sha_ok = 0
        if isinstance(docs_sha, dict):
            for k, g in geo.items():
                if docs_sha.get(k) == g["sha"]:
                    n_sha_ok += 1
        logline(f"S3: sha доков совпало {n_sha_ok}/{len(geo)}")
        dz, dzB, nz, rz, ralt, rcf, long_docs = build(store, geo, d_com,
                                                      problems)
        dz2, dzB2, nz2, rz2, ralt2, rcf2, _ = build(store, geo, d_com, [])
        s9 = all(float(np.max(np.abs(np.asarray(dz[n]) - np.asarray(dz2[n]))))
                 == 0.0 for n in DOSES)
        logline(f"S2 problems: {problems if problems else 'нет'}; "
                f"S9: {'PASS' if s9 else 'FAIL'}")
        try:
            res, dbar = compute(dz, dzB, nz, rz, d_com, len(geo), ralt, rcf)
        except BuildError as exc:      # M1: в claim, а не в трейсбек
            logline(f"FATAL-данные: {exc} → claim INSTRUMENT_DEFECT")
            # РБ1: локаль main называется `got` (был NameError: got_sha — имя
            # параметра write_instrument_defect); exc уже начинается с "S2: "
            status = "ok"      # claim записан — это штатный исход, не краш
            return write_instrument_defect(str(exc), got)
        gate_fail = None
        if problems:
            gate_fail = "; ".join(problems)
        elif not s9:
            gate_fail = "S9: повторный пересчёт не бит-идентичен"
        elif n_sha_ok != len(geo):
            gate_fail = f"S3: sha доков {n_sha_ok}/{len(geo)}"
        res["gate_fail"] = gate_fail
        tstage(tr, "stats")
        verdict, why = decide(res)
        parts = two_part(res)
        logline(f"verdict: {verdict} — {why}")
        logline(f"two-part: exploratory={parts['exploratory']} "
                f"({parts['exploratory_hits']}), "
                f"confirmatory={parts['confirmatory']} "
                f"({parts['confirmatory_hits']})")
        for n in DOSES:
            pd = res["per_dose"][str(n)]
            logline(f"n{n}: θ_pos={pd['theta_pos']:.4f} m_slope={pd['m_slope']:.5f}"
                    f" Δz1={pd['dz1']:+.4f} Δz2={pd['dz2']:+.4f} "
                    f"Δz3={pd['dz3']:+.4f} d*={pd['d_star']} "
                    f"flat={pd['flat']} down={pd['down']} "
                    f"decay={pd['seam_decay']} P96={pd['P96']:+.3f}")
        tstage(tr, "verdict")
        # Q-CLOSURE статус (§7)
        if verdict == "INSTRUMENT_DEFECT":
            qs = "OPEN (долг: прибор, ≤30 мин, повтор)"
        elif verdict == "CE_INCONSISTENT_ACROSS_DOSES":
            qs = "OPEN (долг: доза-нарушитель, ≤30 мин)"
        elif verdict == "CE_LOCALIZED_STABLE":
            qs = "ANSWER_YES_CANDIDATE (нужен confirmatory: новые доки + shuf)"
        elif (parts["confirmatory"] in ("CE_TAIL_NULL", "CE_TAIL_DECAY")) and \
                (parts["exploratory"] == "CE_EDGE_NULL" or
                 verdict in ("CE_LOCALIZED_FINITE", "CE_DECAY_TAIL")):
            qs = ("ANSWER_NO (канал CE, фиксированная модель, loop-vs-filler,"
                  f" d<={d_com})")
        else:
            qs = "OPEN (долг: разбор расхождения двух частей)"
        logline(f"q_closure: {qs}")
        report_long = None
        if long_docs:
            report_long = dict(n_docs=len(long_docs),
                               d_range=[97, 126],
                               mean=float(np.mean([x[1].mean()
                                                   for x in long_docs])))
        lodo_res = lodo(store, geo, d_com, verdict)
        tstage(tr, "lodo")
        claim = dict(
            experiment="AT8_5", machine=MACHINE, machine_subrevision=SUBREV,
            mode="reanalysis-disk-only", channel="ce_next_token",
            scope="insertion_effect_ce", estimator="loop_vs_fillerA",
            tz=os.path.relpath(TZ, ROOT), tz_sha256=sha256_file(TZ),
            script_sha256=sha256_file(__file__), store_sha256=got,
            claim_r3_sha256=sha256_file(CLAIM_R3),
            manifest_r3_sha256=sha256_file(MANIFEST_R3),
            log=os.path.relpath(LOG, ROOT),
            store_config={k: store["__config__"].get(k) for k in
                          ("revision", "mode", "attn", "model", "layers",
                           "seed")},
            alignment=dict(d_index="ce[cut_i + 9n + d - 1]",
                           d0="первый токен хвоста", L_n="9n",
                           T_per_doc={k: g["T"] for k, g in geo.items()},
                           cut_per_doc={k: g["cut"] for k, g in geo.items()},
                           D_per_doc={k: g["D"] for k, g in geo.items()},
                           d_com=d_com),
            verdict=verdict, verdict_reason=why,
            verdict_exploratory=parts["exploratory"],
            verdict_confirmatory=parts["confirmatory"],
            two_part=parts,
            q_closure_status=qs,
            zones={k: list(v) for k, v in ZONES.items()},
            theta=res["theta"], m_slope=res["m_slope"],
            theta_pos=res["theta_pos"],
            per_dose=res["per_dose"], zones_stats=res["zones"],
            holm=res["holm"],
            families=dict(holm12="вердиктный", holm3_pos="позитивный контроль",
                          slope_sign="диагностика", seam_decay="вердиктная форма"),
            null_flat=res["null_flat"], null_shift=res["null_shift"],
            pos_control=res["pos_control"],
            pos_control_alt=res["pos_control_alt"],
            filler_vs_ctrl=res["filler_vs_ctrl"],
            pos_control_pass=res["pos_control_pass"],
            report_long=report_long,
            lodo=lodo_res, lodo_all_same=bool(all(v["same"] for v in
                                                  lodo_res.values())),
            d_bar={n: [float(x) for x in dbar[n]] for n in DOSES},
            n_bar={n: [float(x) for x in np.mean(np.asarray(nz[n]), axis=0)]
                   for n in DOSES},
            gates=dict(s_sha="PASS", s2=("PASS" if not problems else "FAIL"),
                       s3=f"PASS (sha доков {n_sha_ok}/{len(geo)})" if
                       n_sha_ok == len(geo) else "FAIL",
                       s9="PASS" if s9 else "FAIL",
                       s_pos="PASS" if res["pos_control_pass"] else "FAIL",
                       s_null_flat=("PASS" if not res["null_shift"] else
                                    "FAIL (сдвиг нуля, note)")),
            n_docs=len(geo), domains=sorted({g["domain"] for g in geo.values()}),
            wall_s=round(time.time() - _t0, 1), started_at=t_start,
            notes=["эстиманд: вставка лупа vs вставка чужого текста; "
                   "специфичность к периодичности не устанавливается (AT8_4)",
                   "d* определён как 9 подряд позиций ниже θ_pos",
                   "P_n — интеграл по позиции, не по времени"])
        dump_json_atomic(claim, OUT)
        dump_json_atomic(dict(
            experiment="AT8_5", machine=MACHINE, tz=os.path.relpath(TZ, ROOT),
            tz_sha256=claim["tz_sha256"], claim=os.path.relpath(OUT, ROOT),
            claim_sha256=sha256_file(OUT), store_sha256=got,
            script=os.path.relpath(__file__, ROOT),
            script_sha256=claim["script_sha256"],
            log=os.path.relpath(LOG, ROOT), wall_s=claim["wall_s"],
            forwards=0, verdict=verdict,
            docs_D_lt_127=[k for k, g in geo.items() if g["D"] < 127],
            d_com=d_com, machine_calibration=os.path.relpath(CALIB, ROOT),
            trackio_run=f"expAT8_5_ce_loc_{SUBREV}", started_at=t_start,
            finished_at=datetime.now(timezone.utc).isoformat()), MANIFEST)
        logline(f"claim → {os.path.relpath(OUT, ROOT)} "
                f"(sha {sha256_file(OUT)[:16]}…); verdict={verdict}")
        status = "ok"
        logline("AT8_5_DONE")
        # RC=1, если опубликованный claim = INSTRUMENT_DEFECT (claim записан,
        # вердикта по вопросу нет); см. docs/dynamic/AT8_5_R2B_EXEC_NOTES.md п.1
        return 1 if verdict == "INSTRUMENT_DEFECT" else 0
    finally:
        finish_trackio(tr, status)
        if status == "crash":
            logline("CRASH: status=crash")


if __name__ == "__main__":
    sys.exit(main())
