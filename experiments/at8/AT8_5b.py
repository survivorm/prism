#!/usr/bin/env python3
"""AT8_5b (T8.3c): подтверждающая локализация в CE-канале — независимый стор AT8_4.

ТЗ: docs/TZ_AT8_5b.md (r1). Машина: at8_5b-r1. Форвардов: 0.

Вход (read-only): results/AT8/AT8_4_store.json (32 дока, 4 домена × 8; условия
loop/text/textB/shuf/rand/ctrl по дозам 2,4,8,16). Выход: claim + manifest +
calibration в results/AT8/.

Наблюдаемые нормированы на масштаб дока s_i (см. ТЗ §3) — в AT8_5 без нормировки
меж-доковая неоднородность CE давала θ в 2-3 раза больше сигнала.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from artifact_io import dump_json_atomic  # noqa: E402
import AT8_5 as A5  # noqa: E402

MACHINE = "at8_5b-r1"
SUBREV = "r4"
SEED = 0
DOSES = (2, 4, 8, 16)
ZONES = {"Z1": (0, 7), "Z2": (8, 31), "Z3": (32, 96)}
ALPHA = 0.05
N_PERM = 2000
N_BOOT = 10000
MIN_CONS = 8
MIN_DOSES = 3

STORE = os.path.join(ROOT, "results", "AT8", "AT8_4_store.json")
TZ = os.path.join(ROOT, "docs", "TZ_AT8_5b.md")
OUT = os.path.join(ROOT, "results", "AT8", "AT8_5b_CE_LOCALIZATION.json")
MANIFEST = os.path.join(ROOT, "results", "AT8", "AT8_5b_manifest.json")
STORE_AT8_3 = os.path.join(ROOT, "results", "AT8", "AT8_3_LOCALIZATION_store.json")
CALIB = os.path.join(ROOT, "results", "AT8", "AT8_5b_machine_calibration.json")
LOG = os.path.join(ROOT, "logs", "AT8", "AT8_5b_run.log")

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


def init_trackio():
    tr = None
    try:
        import trackio
        trackio.init(project="prism", name=f"expAT8_5b_ce_loc_{SUBREV}")
        trackio.log({"started_at": datetime.now(timezone.utc).isoformat(),
                     "device": "cpu", "model": "at8_4_store(reanalysis)",
                     "log": os.path.relpath(LOG, ROOT), "revision": SUBREV,
                     "script_sha": sha256_file(__file__), "seed": SEED}, step=0)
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


def flip_null_median_p95(vals, n_perm=N_PERM, seed=SEED):
    """p95 |median_i(π_i·v_i)| (центрированная медиана) — нуль той же статистики."""
    v = np.asarray(vals, dtype="float64")
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, v.size))
    med = np.median(signs * v, axis=1)
    med = med - np.median(med)
    return float(np.percentile(np.abs(med), 95))


def power_table(n_docs):
    out = {}
    for k in range(n_docs // 2 + 1, n_docs + 1):
        p = float(stats.binomtest(k, n_docs, 0.5).pvalue)
        if p < 0.01:
            out[str(k)] = p
    return out


# ------------------------------- данные ------------------------------------
def load_pool(store):
    pool = store["config"]["pool"]
    geo, probs = {}, []
    for d in pool:
        T, cut, D = int(d["T"]), int(d["cut"]), int(d["D"])
        if D != T - cut - 1:
            probs.append(f"S2: {d['name']}: D != T-cut-1")
        geo[d["name"]] = dict(T=T, cut=cut, D=D, domain=d["domain"],
                              sha=d["sha"])
    d_com = min(g["D"] for g in geo.values()) - 1
    return geo, d_com, probs


def key(doc, cond, n):
    return f"{doc}|primary|{cond}|{0 if cond == 'ctrl' else n}"


def build(store, geo, d_com, problems):
    cc = store["conds_ce"]
    dT, dS, nN = {n: [] for n in DOSES}, {n: [] for n in DOSES}, \
        {n: [] for n in DOSES}
    rz = []
    for doc, g in geo.items():
        T, cut = g["T"], g["cut"]
        ctrl = np.asarray(cc[key(doc, "ctrl", 0)], dtype="float64")
        if ctrl.size != T - 1:
            problems.append(f"S2: {doc}: ctrl len {ctrl.size} != {T - 1}")
            continue
        ic = cut + np.arange(d_com + 1) - 1
        if ic.max() >= ctrl.size:
            problems.append(f"S2: {doc}: ctrl index вне диапазона")
            continue
        ce_c = ctrl[ic]
        s_i = max(float(np.mean(ce_c[8:])), 0.05)
        for n in DOSES:
            arrs = {}
            for cond in ("loop", "text", "textB", "shuf"):
                a = np.asarray(cc.get(key(doc, cond, n), []), dtype="float64")
                if a.size != T + 9 * n - 1:
                    problems.append(f"S2: {doc} {cond} n{n}: len {a.size}")
                    arrs = {}
                    break
                if not np.all(np.isfinite(a)):
                    problems.append(f"S2: {doc} {cond} n{n}: NaN/inf")
                arrs[cond] = a
            if not arrs:
                continue
            idx = cut + 9 * n + np.arange(d_com + 1) - 1
            dT[n].append((arrs["loop"][idx] - arrs["text"][idx]) / s_i)
            dS[n].append((arrs["loop"][idx] - arrs["shuf"][idx]) / s_i)
            nN[n].append((arrs["text"][idx] - arrs["textB"][idx]) / s_i)
        ra = np.asarray(cc.get(key(doc, "rand", 16), []), dtype="float64")
        if ra.size == T + 144 - 1:
            idx16 = cut + 144 + np.arange(d_com + 1) - 1
            rz.append((ra[idx16] - ce_c) / s_i)
        else:
            problems.append(f"S2: {doc}: rand len")
    return dT, dS, nN, np.asarray(rz)


def zone_stat(mats, n, z, rng, null_mats=None):
    """Среднее по d в зоне (rev r2) → paired по 32 докам: mean, sign, CI, θ.

    r1 использовал медиану по d; вердикт r1: CE_INCONSISTENT — знак по докам не
    консистентен (11/32, 8/32), потому что эффект сосредоточен в первых позициях
    зоны, а медиана по 24 позициям его размывает. r2: среднее по зоне — эстиманд
    среднего эффекта в зоне; θ — sign-flip перестановка на ТОЙ ЖЕ статистике.
    """
    lo, hi = ZONES[z]
    per_doc = np.asarray([float(np.mean(x[lo:hi + 1])) for x in mats[n]])
    st = A5.sign_test(per_doc)
    ci = A5.boot_ci(per_doc, rng)
    out = dict(k=st["k"], n=st["n"], p=st["p"], med=float(np.median(per_doc)),
               mean=float(per_doc.mean()), ci_lo=ci["lo"], ci_hi=ci["hi"])
    if null_mats is not None:
        nul = np.asarray([float(np.mean(x[lo:hi + 1])) for x in null_mats[n]])
        out["theta"] = A5.flip_null_p95(nul)
        out["null_med"] = float(np.median(nul))
        out["pass_abs"] = bool(abs(out["mean"]) >= out["theta"])
    return out


class BuildError(RuntimeError):
    """Ассерт уровня данных → claim INSTRUMENT_DEFECT, не трейсбек (M1)."""


def compute(dT, dS, nN, rz, d_com, n_docs):
    for n in DOSES:
        if not (len(dT[n]) == len(dS[n]) == len(nN[n]) == n_docs):
            raise BuildError(f"S2: n{n}: рядов != доков {n_docs}")
    rng = np.random.default_rng(SEED)
    res = dict(est={}, holm={}, per_dose={}, theta_pos={})
    pvals = {}
    for est_name, mats in (("dT", dT), ("dS", dS)):
        for n in DOSES:
            for z in ZONES:
                st = zone_stat(mats, n, z, rng, nN)
                res["est"][f"{est_name}|n{n}|{z}"] = st
                pvals[f"{est_name}|n{n}|{z}"] = st["p"]
    res["holm"] = A5.holm(pvals)
    # позиционный порог для d*: нуль ТОЙ ЖЕ статистики (sign-flip по докам
    # на N̄(d), p95 по пулу перестановок × позиции) — как в AT8_5 (M2/M3)
    for n in DOSES:
        res["theta_pos"][str(n)] = A5.flip_null_pos_p95(nN[n])
    dgrid = np.arange(d_com + 1)
    for n in DOSES:
        pd = {}
        th3 = res["est"][f"dT|n{n}|Z3"]["theta"]
        v = np.mean(np.asarray(dT[n]), axis=0)
        z3lo, z3hi = ZONES["Z3"]
        a0 = float(np.mean(np.abs(v[z3lo:z3lo + MIN_CONS])))
        a1 = float(np.mean(np.abs(v[z3hi - MIN_CONS + 1:z3hi + 1])))
        if a0 >= th3:
            rel = (a1 - a0) / a0
            flat, down, up = abs(rel) <= 0.5, rel <= -0.5, rel >= 0.5
        else:
            rel, flat, down, up = None, False, False, False
        below = np.abs(v) < res["theta_pos"][str(n)]
        d_star = None
        for d in range(d_com + 1):
            win = below[d:min(d + MIN_CONS, d_com + 1)]
            if win.size == MIN_CONS and bool(win.all()):
                d_star = int(d)
                break
        m1 = abs(res["est"][f"dT|n{n}|Z1"]["mean"])
        m2 = abs(res["est"][f"dT|n{n}|Z2"]["mean"])
        per1 = np.abs([float(np.mean(x[0:8])) for x in dT[n]])
        per2 = np.abs([float(np.mean(x[8:32])) for x in dT[n]])
        sd = A5.sign_test(per1 - per2)
        pd = dict(theta_z3=th3, a0=float(a0), a1=float(a1), rel_tail=rel,
                  flat=bool(flat), down=bool(down), up=bool(up),
                  tail_nonzero=bool(a1 >= th3),
                  seam_decay=bool(sd["p"] < ALPHA and m1 - m2 > 0),
                  seam_decay_p=float(sd["p"]), d_star=d_star,
                  slope_abs_z3=float(A5.ols_slope(dgrid[z3lo:],
                                                  np.abs(v[z3lo:]))),
                  P96=float(np.sum(v)), P31=float(np.sum(v[:32])))
        res["per_dose"][str(n)] = pd
    # позитивный контроль
    pc_p = {}
    for z in ZONES:
        lo, hi = ZONES[z]
        v = np.asarray([float(np.mean(x[lo:hi + 1])) for x in rz])
        st = A5.sign_test(v)
        pc_p[z] = st["p"]
        res.setdefault("pos_control", {})[z] = dict(k=st["k"], n=int(len(v)),
                                                    p=st["p"],
                                                    mean=float(v.mean()))
    pc_adj = A5.holm(pc_p)
    for z in ZONES:
        res["pos_control"][z]["holm_p"] = pc_adj[z]
    res["pos_control_pass"] = bool(
        any(p < ALPHA for p in pc_adj.values()) and
        all(res["pos_control"][z]["mean"] > 0 for z in ZONES))
    # нуль текстом (text − textB)
    res["null"] = {}
    for n in DOSES:
        for z in ZONES:
            res["null"][f"n{n}|{z}"] = zone_stat(nN, n, z, rng)
    res["null_shift"] = bool(any(v["p"] < ALPHA for v in res["null"].values()))
    # дозо-монотонность (диагностика)
    res["dose_monotone"] = {}
    for est_name in ("dT", "dS"):
        vals = [res["est"][f"{est_name}|n{n}|Z2"]["mean"] for n in DOSES]
        res["dose_monotone"][est_name] = dict(
            values=[float(x) for x in vals],
            monotone=bool(np.all(np.diff(np.abs(vals)) >= 0)))
    return res


def zone_state(res, est, n, z):
    key_ = f"{est}|n{n}|{z}"
    return bool(res["holm"][key_] < ALPHA and res["est"][key_]["pass_abs"])


def decide_A(res):
    if res["gate_fail"]:
        return "INSTRUMENT_DEFECT", res["gate_fail"]
    if not res["pos_control_pass"]:
        return "INSTRUMENT_DEFECT", "позитивный контроль rand−ctrl не значим (ожидание >0)"
    per = res["per_dose"]

    def pred(n):
        pd = per[str(n)]
        z1 = zone_state(res, "dT", n, "Z1")
        z2 = zone_state(res, "dT", n, "Z2")
        z3 = zone_state(res, "dT", n, "Z3")
        if z1 and z2 and z3 and pd["flat"] and pd["seam_decay"] and \
                pd["tail_nonzero"]:
            return "CE_LOCALIZED_STABLE"
        if z3 and pd["flat"] and not pd["seam_decay"]:
            return "CE_PERSISTENT"
        if (z1 or z2) and not z3:
            return "CE_LOCALIZED_FINITE"
        if z1 and z2 and pd["seam_decay"] and pd["down"] and \
                pd["d_star"] is not None:
            return "CE_DECAY_TAIL"
        if not z1 and not z2 and not z3:
            return "CE_NULL"
        return None

    labels = [pred(n) for n in DOSES]
    for v in ("CE_LOCALIZED_STABLE", "CE_PERSISTENT", "CE_LOCALIZED_FINITE",
              "CE_DECAY_TAIL", "CE_NULL"):
        hits = [n for n, lab in zip(DOSES, labels) if lab == v]
        if len(hits) >= MIN_DOSES:
            return v, f"{len(hits)}/4 доз: {hits}"
    return ("CE_INCONSISTENT_ACROSS_DOSES",
            f"ни одна ветвь не набрала {MIN_DOSES}/4: {labels}")


def decide_B(res):
    """Ось B: специфичность к периодичности по ΔS=loop−shuf."""
    hits_spec, hits_nonspec = [], []
    for n in DOSES:
        st = res["est"][f"dS|n{n}|Z2"]
        sig = bool(res["holm"][f"dS|n{n}|Z2"] < ALPHA and st["pass_abs"])
        if sig and st["mean"] < 0:
            hits_spec.append(n)
        elif sig and st["mean"] > 0:
            hits_nonspec.append(n)
    if len(hits_spec) >= MIN_DOSES:
        return "LOOP_SPECIFIC", f"{len(hits_spec)}/4 доз: {hits_spec}"
    if len(hits_nonspec) >= MIN_DOSES:
        return "NOT_SPECIFIC", f"{len(hits_nonspec)}/4: {hits_nonspec}"
    return "UNDETERMINED", "ΔS ниже порога/незначима"


def common_docs_sha(geo):
    """B4: сколько общих имён с AT8_3 совпадает по sha (публикуется, не гейт)."""
    try:
        st3 = json.load(open(STORE_AT8_3))
    except Exception as exc:                     # noqa: BLE001
        return dict(n_common=0, n_same=0, mismatch=[], error=str(exc))
    out = dict(n_common=0, n_same=0, mismatch=[])
    for name, g in geo.items():
        rec = st3.get(name)
        if not isinstance(rec, dict) or "sha" not in rec:
            continue
        out["n_common"] += 1
        if rec["sha"] == g["sha"]:
            out["n_same"] += 1
        else:
            out["mismatch"].append(dict(doc=name, at8_3=rec["sha"][:12],
                                        at8_4=g["sha"][:12]))
    return out


def corner_block(store, geo):
    """M1: диагностика не должна сносить claim — ошибка публикуется как error."""
    try:
        return corners(store, geo)
    except Exception as exc:                     # noqa: BLE001
        return dict(error=f"{type(exc).__name__}: {exc}", report_only=True)


def corners(store, geo):
    """Q5-углы (T//4, 3T//4), доза 8 — независимая по позиции проверка формы.

    Не вердиктная (8 доков): публикуются числа, чтобы форма профиля «спад у шва +
    затухание» проверялась вне primary-позиции. Выравнивание: cut = T//4 или 3T//4.
    """
    cc = store["conds_ce"]
    out = {}
    for ang in ("T//4", "3T//4"):
        # на Q5-углах есть только 8 доков (по 2 на домен)
        docs_a = sorted({k.split("|")[0] for k in cc if f"|{ang}|loop|8" in k})
        geo_a = {n: geo[n] for n in docs_a}
        cuts = {n: (g["T"] // 4 if ang == "T//4" else 3 * g["T"] // 4)
                for n, g in geo_a.items()}
        dcom_a = min(g["T"] - cuts[n] for n, g in geo_a.items()) - 1
        dT_a, dS_a, nN_a = [], [], []
        for doc, g in geo_a.items():
            cut = cuts[doc]
            ctrl = np.asarray(cc[key(doc, "ctrl", 0)], dtype="float64")
            dcom_a = min(dcom_a, ctrl.size - cut - 1)
        for doc, g in geo_a.items():
            cut = cuts[doc]
            ctrl = np.asarray(cc[key(doc, "ctrl", 0)], dtype="float64")
            ic = cut + np.arange(dcom_a + 1) - 1
            ce_c = ctrl[ic]
            s_i = max(float(np.mean(ce_c[8:])), 0.05)
            idx = cut + 9 * 8 + np.arange(dcom_a + 1) - 1
            # на Q5-углах нет textB: нуль = text − P2 (другой чужой текст)
            arr = {c: np.asarray(cc[f"{doc}|{ang}|{c}|8"], dtype="float64")
                   for c in ("loop", "text", "P2", "shuf")}
            dT_a.append((arr["loop"][idx] - arr["text"][idx]) / s_i)
            dS_a.append((arr["loop"][idx] - arr["shuf"][idx]) / s_i)
            nN_a.append((arr["text"][idx] - arr["P2"][idx]) / s_i)
        _rng = np.random.default_rng(SEED)
        stats = {}
        for nm, mats in (("dT", dT_a), ("dS", dS_a), ("null", nN_a)):
            for z, (lo, hi) in ZONES.items():
                hi = min(hi, dcom_a)
                if lo > hi:
                    continue
                per_doc = np.asarray([float(np.mean(x[lo:hi + 1]))
                                      for x in mats])
                st = A5.sign_test(per_doc)
                stats[f"{nm}|{z}"] = dict(k=st["k"], n=st["n"], p=st["p"],
                                          mean=float(per_doc.mean()))
        out[ang] = dict(d_com=dcom_a, n_docs=len(dT_a),
                        docs=docs_a, null="text-P2", stats=stats)
        logline(f"угол {ang}: d_com={dcom_a}; dT Z1={stats.get('dT|Z1', {}).get('mean', float('nan')):+.4f} "
                f"Z2={stats.get('dT|Z2', {}).get('mean', float('nan')):+.4f} "
                f"Z3={stats.get('dT|Z3', {}).get('mean', float('nan')):+.4f}")
    return out


def lodo(store, geo, d_com, verdict_a):
    out = {}
    for dom in sorted({g["domain"] for g in geo.values()}):
        keep = {k: g for k, g in geo.items() if g["domain"] != dom}
        probs = []
        dT, dS, nN, rz = build(store, keep, d_com, probs)
        r = compute(dT, dS, nN, rz, d_com, len(keep))
        r["gate_fail"] = None if not probs else "; ".join(probs)
        v, why = decide_A(r)
        out[dom] = dict(verdict=v, reason=why, same=bool(v == verdict_a))
        logline(f"LODO без {dom}: {v} ({'совпал' if v == verdict_a else 'РАСХОЖДЕНИЕ'})")
    return out


def write_instrument_defect(reason, got_sha):
    claim = dict(experiment="AT8_5b", machine=MACHINE,
                 machine_subrevision=SUBREV, mode="reanalysis-disk-only",
                 channel="ce_next_token",
                 scope="insertion_effect_ce_confirmatory",
                 tz=os.path.relpath(TZ, ROOT), tz_sha256=sha256_file(TZ),
                 script_sha256=sha256_file(__file__), store_sha256=got_sha,
                 verdict="INSTRUMENT_DEFECT", verdict_reason=reason,
                 q_closure_status="OPEN (долг: починить прибор, ≤30 мин, повтор)",
                 gates={"gate_fail": reason})
    dump_json_atomic(claim, OUT)
    dump_json_atomic(dict(experiment="AT8_5b", machine=MACHINE,
                          claim=os.path.relpath(OUT, ROOT),
                          claim_sha256=sha256_file(OUT),
                          verdict="INSTRUMENT_DEFECT", gate_fail=reason,
                          store_sha256=got_sha), MANIFEST)
    return 1


def main():
    t_start = datetime.now(timezone.utc).isoformat()
    tr = init_trackio()
    logline(f"AT8_5b start machine={MACHINE} TZ={os.path.relpath(TZ, ROOT)}")
    status = "crash"
    try:
        store = json.load(open(STORE))
        sha = sha256_file(STORE)
        logline(f"store sha {sha[:16]}…")
        geo, d_com, probs = load_pool(store)
        logline(f"доков {len(geo)}, d_com={d_com}, "
                f"D<97: {[k for k, g in geo.items() if g['D'] < 97]}")
        tstage(tr, "load")
        dT, dS, nN, rz = build(store, geo, d_com, probs)
        dT2, dS2, nN2, rz2 = build(store, geo, d_com, [])
        s9 = all(float(np.max(np.abs(np.asarray(dT[n]) - np.asarray(dT2[n]))))
                 == 0.0 for n in DOSES)
        logline(f"S2 problems: {probs if probs else 'нет'}; "
                f"S9: {'PASS' if s9 else 'FAIL'}")
        try:
            res = compute(dT, dS, nN, rz, d_com, len(geo))
        except BuildError as exc:      # M1: в claim, а не в трейсбек
            logline(f"FATAL-данные: {exc} → claim INSTRUMENT_DEFECT")
            # РБ1: без двойного префикса "S2: S2:" (exc уже начинается с "S2: ")
            status = "ok"      # claim записан — это штатный исход, не краш
            return write_instrument_defect(str(exc), sha)
        # S3 (B4): совпадение sha общих документов со стором AT8_3 — публикуется
        s3 = common_docs_sha(geo)
        logline(f"S3: общих имён {s3['n_common']}, sha совпало "
                f"{s3['n_same']}/{s3['n_common']}, "
                f"расходятся {s3['mismatch']}")
        res["gate_fail"] = "; ".join(probs) if probs else (
            None if s9 else "S9: пересчёт не бит-идентичен")
        tstage(tr, "stats")
        va, whya = decide_A(res)
        vb, whyb = decide_B(res)
        logline(f"verdict A: {va} — {whya}")
        logline(f"verdict B: {vb} — {whyb}")
        for n in DOSES:
            e1 = res["est"][f"dT|n{n}|Z2"]
            e2 = res["est"][f"dS|n{n}|Z2"]
            logline(f"n{n}: ΔT Z1={res['est'][f'dT|n{n}|Z1']['mean']:+.4f} "
                    f"Z2={e1['mean']:+.4f} (k={e1['k']}/32 θ={e1['theta']:.4f} "
                    f"p={e1['p']:.4g}) "
                    f"Z3={res['est'][f'dT|n{n}|Z3']['mean']:+.4f} | "
                    f"ΔS Z2={e2['mean']:+.4f} (k={e2['k']}/32)")
        tstage(tr, "verdict")
        if va == "INSTRUMENT_DEFECT":
            qs = "OPEN (долг: прибор, ≤30 мин)"
        elif va == "CE_INCONSISTENT_ACROSS_DOSES":
            qs = "OPEN (долг: доза-нарушитель, ≤30 мин)"
        elif va == "CE_LOCALIZED_STABLE":
            qs = ("ANSWER_YES_CANDIDATE (нужен AT8_6: dQ/dt по времени)")
        elif va == "CE_NULL":
            qs = ("ANSWER_NO (канал CE, модель фикс., loop-vs-text, d<=%d; "
                  "мощность 29/32)" % d_com)
        else:
            qs = ("ANSWER_NO по устойчивости/локализации (канал CE, "
                  "loop-vs-text, d<=%d): след не солитон" % d_com)
        logline(f"q_closure: {qs} (spec={vb})")
        lodo_res = lodo(store, geo, d_com, va)
        tstage(tr, "lodo")
        claim = dict(
            experiment="AT8_5b", machine=MACHINE, machine_subrevision=SUBREV,
            mode="reanalysis-disk-only", channel="ce_next_token",
            scope="insertion_effect_ce_confirmatory",
            estimators=dict(delta_T="loop-text", delta_S="loop-shuf",
                            null="text-textB", pos="rand-ctrl"),
            tz=os.path.relpath(TZ, ROOT), tz_sha256=sha256_file(TZ),
            script_sha256=sha256_file(__file__), store_sha256=sha,
            log=os.path.relpath(LOG, ROOT),
            alignment=dict(d_index="ce[cut_i + 9n + d - 1]", L_n="9n",
                           d_com=d_com, normalization="s_i=max(mean(ctrl[8:]),0.05)"),
            verdict=va, verdict_reason=whya,
            verdict_specificity=vb, verdict_spec_reason=whyb,
            verdict_full=f"{va}·{vb}",
            q_closure_status=qs,
            zones={k: list(v) for k, v in ZONES.items()},
            est=res["est"], holm=res["holm"], per_dose=res["per_dose"],
            null=res["null"], null_shift=res["null_shift"],
            pos_control=res["pos_control"],
            pos_control_pass=res["pos_control_pass"],
            dose_monotone=res["dose_monotone"],
            power=power_table(len(geo)),
            independent_corners=corner_block(store, geo),
            lodo=lodo_res,
            lodo_all_same=bool(all(v["same"] for v in lodo_res.values())),
            theta_pos=res["theta_pos"], s3_common_docs=s3,
            gates=dict(s_sha="PASS (sha в claim)", s2="PASS" if not probs else "FAIL",
                       s3=f"{s3['n_same']}/{s3['n_common']}",
                       s9="PASS" if s9 else "FAIL",
                       s_pos="PASS" if res["pos_control_pass"] else "FAIL",
                       s_null_flat="PASS" if not res["null_shift"] else "FAIL (note)"),
            n_docs=len(geo), domains=sorted({g["domain"] for g in geo.values()}),
            wall_s=round(time.time() - _t0, 1), started_at=t_start,
            notes=["loop-text: знакомый повтор vs чужой текст; loop-shuf: "
                   "периодичность vs перемешанный тот же словарь",
                   "нормировка s_i на стабильном участке хвоста (Z1 исключён)",
                   "d* — 8 подряд позиций ниже θ; P_n — интеграл по позиции"])
        dump_json_atomic(claim, OUT)
        dump_json_atomic(dict(
            experiment="AT8_5b", machine=MACHINE, tz=os.path.relpath(TZ, ROOT),
            tz_sha256=claim["tz_sha256"], claim=os.path.relpath(OUT, ROOT),
            claim_sha256=sha256_file(OUT), store_sha256=sha,
            script=os.path.relpath(__file__, ROOT),
            script_sha256=claim["script_sha256"], log=os.path.relpath(LOG, ROOT),
            wall_s=claim["wall_s"], forwards=0, verdict=va,
            verdict_full=claim["verdict_full"], d_com=d_com,
            docs_D_lt_97=[k for k, g in geo.items() if g["D"] < 97],
            machine_calibration=os.path.relpath(CALIB, ROOT),
            trackio_run=f"expAT8_5b_ce_loc_{SUBREV}", started_at=t_start,
            finished_at=datetime.now(timezone.utc).isoformat()), MANIFEST)
        logline(f"claim → {os.path.relpath(OUT, ROOT)} "
                f"(sha {sha256_file(OUT)[:16]}…)")
        status = "ok"
        logline("AT8_5B_DONE")
        # RC=1, если опубликованный claim = INSTRUMENT_DEFECT (симметрично AT8_5,
        # см. docs/dynamic/AT8_5_R2B_EXEC_NOTES.md п.1)
        return 1 if va == "INSTRUMENT_DEFECT" else 0
    finally:
        finish_trackio(tr, status)
        if status == "crash":
            logline("CRASH: status=crash")


if __name__ == "__main__":
    sys.exit(main())
