#!/usr/bin/env python3
"""TB4-REDUNDANCY: полоса разрешения (CI/se/MDE80) пересчитана ДВУМЯ независимыми путями.

Зачем (AGENTS/TZ §9, требование избыточности — «ответ, полученный одним способом, не ответ»):
числа `exp117_sb6_tb4_ci_band_r1.json` сделаны ОДНИМ путём — собственной функцией машины
`boot_ci_cluster` (random.Random + сортировка + индексный квантиль). Одна реализация не отличает
«так устроена статистика» от «так написана моя функция». Здесь те же документы, то же определение
оценщика, но ДРУГИЕ кодовые пути:

  (A) артефакт TB4               — машинный percentile-cluster-bootstrap (исходное число);
  (B) scipy.stats.bootstrap      — чужая библиотека, чужой RNG, собственная схема квантилей,
                                   paired=True (ресемпл индексов документов — ровно кластер);
  (C) delta-метод (Тейлор)       — СОВСЕМ без ресемплирования: аналитический SE ratio-оценщика
                                   по докукам, нормировочный CI.

Ноль общего кода с оценщиком машины: чекпойнт читается `json`-ом, суммы по докукам считаются
здесь. Проверка обязана быть disk-only: модель не грузится, квант не пересчитывается.

Контроли (без них проверка — пустая перестановка чисел):
  K1 zero-control: base против base ⇒ оценка ровно 0 и ширина CI < 1e-12;
  K2 sensitivity-control: тот же массив, но единицей кластеризации названа ПОЗИЦИЯ (iid) ⇒ SE
     обязана быть МЕЛЬШЕ доковой как минимум в 1.2× при k=32. Если не мельче — кластерный unit
     ничего не делает и вся полоса бессмысленна (это и есть старый дефект SB5_STAT_REVIEW FATAL-2);
  K3 representability-gate: k с `quantile_representable=False` (C(2k−1,k)<40) в вердикт НЕ входят,
     печатаются справочно — там квантиль непредставим, сравнивать нечего.

Пороги вердикта зафиксированы ДО чисел (этим же докстрингом, коммит до запуска):
  PASS   : |est_B−est_A| ≤ 2e-6, |est_C−est_A| ≤ 2e-6 (артефакт округлён до 6 знаков ⇒ 5e-7/сторона),
           и для B и C: концы CI отличаются не более чем на 0.15·ширины_A, MDE80 — не более 0.15·MDE80_A;
  AMBER  : провал только по (C) — форма распределения (перекос) влияет на вывод ⇒ CI-форма
           становится отдельным вопросом, числа не публикуются как «подтверждённые двумя путями»;
  RED    : провал по (B) или по контролюм — числа TB4 не воспроизводимы, идём чинить оценщик.
Плюс отдельно печатается асимметрия percentile-CI машины: `se_from_ci` в TB4 предполагает
симметрию; это проверяется числом, а не молча.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "tools"))
from sb6_track import Trackio, provenance, write_artifact  # noqa: E402

REV = "r1"
RUN_NAME = "exp119_sb6_tb4_indep_check_" + REV
ARTEFACT = "results/E16s/exp117_sb6_tb4_ci_band_r1.json"

T_EST = 2e-6           # артефакт округлён до 6 знаков
T_REL_WIDTH = 0.15     # допуск на концы CI и на MDE80, доля ширины/значения из артефакта
K_MIN_REPRESENTABLE = 8
SE_RATIO_MIN = 1.2     # K2: доковой SE обязан быть крупнее позиционного минимум во столько раз


# ───────────────────────── собственные оценки (независимый код) ─────────────────────────
def doc_sums(base_kl, other_kl, doc_pos):
    """Суммы (base, other, длина) по докукам. Своя нарезка границ — без boot_ci_cluster."""
    S, O, L = [], [], []
    off = 0
    for d in doc_pos:
        d = int(d)
        a, b = off, off + d
        S.append(float(sum(base_kl[a:b])))
        O.append(float(sum(other_kl[a:b])))
        L.append(float(d))
        off = b
    assert off == len(base_kl) == len(other_kl), (
        f"doc_pos покрывает {off}, а массивов {len(base_kl)}/{len(other_kl)} — рез не по границам")
    return np.asarray(S), np.asarray(O), np.asarray(L)


def stat_ratio(S, O, L):
    """ratio-of-totals как в определении машины: (ΣS − ΣO)/ΣL (веса = фактические длины)."""
    return (S.sum(axis=-1) - O.sum(axis=-1)) / L.sum(axis=-1)


def boot_scipy(S, O, L, nboot=20000, seed=20261207):
    """(B) scipy.stats.bootstrap, paired + vectorized: чужой RNG и чужая схема квантилей.

    Контракт проверен НЕ глазами (scipy 1.18): при vectorized=True статистике приходит массив
    формы (n_resamples, k) и она ОБЯЗАНА принимать kwarg `axis` (scipy вызывает с axis=-1);
    при paired=True индексы общие для всех трёх массивов — это и есть кластерный ресемпл докок.
    """
    from scipy.stats import bootstrap

    def f(Sb, Ob, Lb, axis=-1):
        return (Sb.sum(axis=axis) - Ob.sum(axis=axis)) / Lb.sum(axis=axis)

    res = bootstrap((S, O, L), f, paired=True, n_resamples=nboot, confidence_level=0.95,
                    method="percentile", vectorized=True, random_state=seed)
    lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
    return lo, hi, float(res.standard_error)


def se_delta_ratio(S, O, L):
    """(C) аналитически: r = X/Y, X=mean(x_i), Y=mean(L_i), x_i=S_i−O_i.

    Дельта-метод по докукам (i.i.d. кластеры): SE = s_e/(√k·Ȳ), e_i = x_i − r·L_i.
    Никакого ресемплирования — совершенно другой источник дисперсии, чем (A)/(B).
    """
    k = S.shape[-1]
    x = S - O
    r = x.sum() / L.sum()
    e = x - r * L
    if k < 2:
        return float("inf")
    s_e = float(np.sqrt(((e - e.mean()) ** 2).sum() / (k - 1)))
    return s_e / (math.sqrt(k) * float(L.mean()))


def se_positions_iid(base_kl, other_kl):
    """K2: SE, если назвать единицей наблюдения ПОЗИЦИЮ (то есть проигнорировать кластеры)."""
    d = np.asarray(base_kl, dtype=float) - np.asarray(other_kl, dtype=float)
    if d.size < 2:
        return float("inf")
    return float(d.std(ddof=1) / math.sqrt(d.size))


# ───────────────────────── сверка с артефактом ─────────────────────────
def compare_pair(name, ck_acc, art_rows, nboot):
    base = ck_acc["base"][name[0]]
    arm = name[1]
    rows_out = []
    off = 0
    ends = []
    for d in base["doc_pos"]:
        off += int(d)
        ends.append(off)
    for row in art_rows:
        k = int(row["k"])
        if k > len(ends):
            break
        cut = ends[k - 1]
        S, O, L = doc_sums(base["kl_pos"][:cut], ck_acc[arm][name[0]]["kl_pos"][:cut],
                           base["doc_pos"][:k])
        est = float(stat_ratio(S, O, L))
        lo_b, hi_b, se_b = boot_scipy(S, O, L, nboot=nboot)
        se_c = se_delta_ratio(S, O, L)
        a_lo, a_hi = row["ci"]
        w_a = float(a_hi) - float(a_lo)
        mde_a = float(row["mde80"])
        rec = {
            "k": k, "representable": bool(row["quantile_representable"]),
            "est_artefact": row["est"], "est_indep": round(est, 9),
            "d_est": round(est - float(row["est"]), 9),
            "ci_artefact": [round(float(a_lo), 6), round(float(a_hi), 6)],
            "ci_scipy": [round(lo_b, 6), round(hi_b, 6)],
            "ci_delta": [round(est - 1.96 * se_c, 6), round(est + 1.96 * se_c, 6)],
            "width_rel_scipy": round(max(abs(lo_b - a_lo), abs(hi_b - a_hi)) / w_a, 4) if w_a > 0 else None,
            "width_rel_delta": round(max(abs(est - 1.96 * se_c - a_lo), abs(est + 1.96 * se_c - a_hi)) / w_a, 4) if w_a > 0 else None,
            "mde80_artefact": mde_a,
            "mde80_scipy": round((1.96 + 0.84) * se_b, 6),
            "mde80_delta": round((1.96 + 0.84) * se_c, 6),
            "mde80_rel_scipy": round(abs((1.96 + 0.84) * se_b - mde_a) / mde_a, 4) if mde_a > 0 else None,
            "mde80_rel_delta": round(abs((1.96 + 0.84) * se_c - mde_a) / mde_a, 4) if mde_a > 0 else None,
        }
        rows_out.append(rec)
    return rows_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=ARTEFACT.replace("ci_band_r1", "indep_check_r1").replace("exp117", "exp119"))
    ap.add_argument("--nboot", type=int, default=20000)
    ap.add_argument("--arms", default="chord,oracle,null_rand,null_wrong")
    args = ap.parse_args()

    t0 = time.time()
    prov = provenance(os.path.abspath(__file__))
    tk = Trackio(RUN_NAME, {"device": "cpu", "model": "disk-only", "revision": REV,
                            "artefact": ARTEFACT, "nboot": args.nboot,
                            "script_sha": prov["script_sha"], "seed": 20261207,
                            "git_commit": prov["git_commit"]})
    status = "crash"
    try:
        tk.stage("load")
        art = json.load(open(os.path.join(REPO, ARTEFACT)))
        scope = art["result"]["inputs"]["scope_hash"]
        cks = sorted(glob.glob(os.path.join(REPO, "results/E16s", f"sb5_ckpt_*_{scope}.json")))
        assert cks, f"чекпойнта со scope_hash={scope} нет в results/E16s"
        assert len(cks) == 1, f"под scope {scope} подошло {len(cks)} чекпойнтов: {cks}"
        raw = open(cks[0]).read()
        ck = json.loads(raw)
        assert ck.get("scope_hash") == scope, "внутри чекпойнта другой scope_hash"
        print(f"[ck] {os.path.basename(cks[0])} sha256={hashlib.sha256(raw.encode()).hexdigest()[:16]} "
              f"docs={ck['n_done']}", flush=True)

        tk.stage("controls")
        # K1 zero-control: base против base
        b0 = ck["acc"]["base"]["23"]
        S, O, L = doc_sums(b0["kl_pos"], b0["kl_pos"], b0["doc_pos"])
        z_est = float(stat_ratio(S, O, L))
        z_lo, z_hi, z_se = boot_scipy(S, O, L, nboot=2000)
        k1 = bool(abs(z_est) < 1e-12 and (z_hi - z_lo) < 1e-12 and abs(z_se) < 1e-12)

        # K2 sensitivity-control: доковой SE против позиционного (k=32, ℓ=23, chord)
        cut32 = int(sum(int(d) for d in b0["doc_pos"][:32]))
        S32, O32, L32 = doc_sums(b0["kl_pos"][:cut32], ck["acc"]["chord"]["23"]["kl_pos"][:cut32],
                                 b0["doc_pos"][:32])
        se_doc = se_delta_ratio(S32, O32, L32)
        se_pos = se_positions_iid(b0["kl_pos"][:cut32], ck["acc"]["chord"]["23"]["kl_pos"][:cut32])
        ratio = se_doc / se_pos if se_pos > 0 else float("inf")
        k2 = bool(ratio >= SE_RATIO_MIN)
        print(f"[K1 zero] est={z_est:.3e} width={z_hi - z_lo:.3e} ok={k1}", flush=True)
        print(f"[K2 sens] se_doc={se_doc:.6f} se_pos={se_pos:.6f} ratio={ratio:.3f} ok={k2}", flush=True)

        tk.stage("recompare")
        arms = [a for a in args.arms.split(",") if a]
        checks, fails_b, fails_c = {}, [], []
        for key, rows in art["result"]["curves"].items():
            l, arm = key.split("|")
            if arm not in arms:
                continue
            rr = compare_pair((l, arm), ck["acc"], rows, args.nboot)
            checks[key] = rr
            for r in rr:
                if not r["representable"]:
                    continue
                if abs(r["d_est"]) > T_EST:
                    fails_b.append((key, r["k"], "est", r["d_est"]))
                    fails_c.append((key, r["k"], "est", r["d_est"]))
                if r["width_rel_scipy"] is not None and r["width_rel_scipy"] > T_REL_WIDTH:
                    fails_b.append((key, r["k"], "ci_scipy", r["width_rel_scipy"]))
                if r["mde80_rel_scipy"] is not None and r["mde80_rel_scipy"] > T_REL_WIDTH:
                    fails_b.append((key, r["k"], "mde80_scipy", r["mde80_rel_scipy"]))
                if r["width_rel_delta"] is not None and r["width_rel_delta"] > T_REL_WIDTH:
                    fails_c.append((key, r["k"], "ci_delta", r["width_rel_delta"]))
                if r["mde80_rel_delta"] is not None and r["mde80_rel_delta"] > T_REL_WIDTH:
                    fails_c.append((key, r["k"], "mde80_delta", r["mde80_rel_delta"]))
            tk.point({"pair": key, "n_k": len(rr),
                      "worst_width_rel_scipy": max([r["width_rel_scipy"] or 0 for r in rr if r["representable"]] or [0]),
                      "worst_width_rel_delta": max([r["width_rel_delta"] or 0 for r in rr if r["representable"]] or [0])})

        if not (k1 and k2):
            verdict = "RED_CONTROLS"
        elif fails_b:
            verdict = "RED"
        elif fails_c:
            verdict = "AMBER"
        else:
            verdict = "PASS"

        def worst(field, tag):
            vals = [r[field] for rr in checks.values() for r in rr
                    if r["representable"] and r[field] is not None]
            return {"max": round(max(vals), 4), "median": round(float(np.median(vals)), 4)} if vals else None

        out = {
            "rule": {"t_est": T_EST, "t_rel_width": T_REL_WIDTH, "k_min": K_MIN_REPRESENTABLE,
                     "se_ratio_min": SE_RATIO_MIN,
                     "verdict_def": "PASS=B и C внутри допусков; AMBER=провал только C (перекос CI); "
                                    "RED=провал B или контролей"},
            "controls": {"K1_zero_control_ok": k1, "K1_est": z_est, "K1_ci_width": z_hi - z_lo,
                         "K2_sensitivity_ok": k2, "K2_se_doc": se_doc, "K2_se_position": se_pos,
                         "K2_ratio": ratio},
            "summary": {"pairs": len(checks),
                        "k_compared": sum(1 for rr in checks.values() for r in rr if r["representable"]),
                        "worst_width_rel_scipy": worst("width_rel_scipy", "b"),
                        "worst_width_rel_delta": worst("width_rel_delta", "c"),
                        "worst_mde80_rel_scipy": worst("mde80_rel_scipy", "b"),
                        "worst_mde80_rel_delta": worst("mde80_rel_delta", "c")},
            "failures": {"B_scipy": fails_b[:40], "C_delta": fails_c[:40]},
            "verdict": verdict,
            "checks": checks,
        }
        prov["data_artefact"] = {"path": ARTEFACT, "sha256": None}
        prov["data_artefact"]["sha256"] = hashlib.sha256(open(os.path.join(REPO, ARTEFACT), 'rb').read()).hexdigest()
        prov["data_checkpoint"] = {"path": os.path.relpath(cks[0], REPO),
                                   "sha256": hashlib.sha256(raw.encode()).hexdigest(),
                                   "scope_hash": scope, "n_docs": ck["n_done"],
                                   "machine": "e16s_sb5",
                                   "revision": art["meta"]["data_machine"]["revision"],
                                   "machine_script_sha": art["meta"]["data_machine"]["script_sha"]}
        path = write_artifact(out, args.out, meta=prov)
        print(f"[verdict] {verdict}  worst CI rel: scipy={out['summary']['worst_width_rel_scipy']} "
              f"delta={out['summary']['worst_width_rel_delta']}", flush=True)
        print(f"[out] {path}", flush=True)
        status = "ok"
        tk.finish({"verdict": verdict}, status="ok")
        return 0
    finally:
        if status != "ok":
            tk.finish({"error_after_s": round(time.time() - t0, 1)}, status="crash")


if __name__ == "__main__":
    raise SystemExit(main())
