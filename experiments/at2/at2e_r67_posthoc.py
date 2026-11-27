#!/usr/bin/env python3
"""AT2e r6.7 — post-hoc-верификация (TZ r6.7 §9.4): гейты C0/C1/C2/C3/C4/C5/C6/C7
+ независимый пересчёт X/X_M1/X_rand и вердикта r6.7.

Запуск:  .venv/bin/python experiments/at2/at2e_r67_posthoc.py
(пути — аргументы с дефолтами; exit 0 = все гейты ок, 1 = нарушение).

Источники:
  --art7   T4-артефакт r6.7 (pulled)
  --art5   T4-артефакт r6.5 (pulled) — эталон C0
  --prereg docs/AT2e_prereg.md — закреплённая пре-регистрация (C1)
  --prereg-sha   pre-run sha256 прерга (из дока; сверяется с артефактом И файлом)
  --src    experiments/at2/AT2e.py (локальный исходник)
  --main/--canary  T4-кейлы (C7: три копии кода)
  --manifest   pulled-манифест r6.7 (sha256 артефакта)

Gates (TZ §9.4):
  C0 — регрессия r6.5-машины: по клеткам (16 primary + 4 null) значения r6.5-блоков
       в артефакте r6.7 совпадают с артефактом r6.5 (<=1e-9): A_transfer, b0max,
       gap, ascent (lambda_vstar, vstar_i, v0_idx, cand_lam[33]), sham_fpr
       (A_Q, cos_Q, A_sham, start_idx), det_md5, per-cell verdict.
  C1 — r6_7.prereg_sha256 == pre-run sha == sha256(файла прерга).
  C2 — независимый пересчёт: sel_idx (3 разных, в [0,32), без v0_idx при <32),
       бюджеты M0/M1 (n_iters_used <= N_ASCENT=16, stop-коды из допустимых),
       v_norm_max_dev <= 1e-6; + in-run гейт r67_C2.ok из артефакта.
  C3 — непротекание реала: A_sham_M0/M1[j] != A_real/A_real_M1 (до 1e-12);
       sel_idx различны; + in-run r67_C3.ok.
  C4 — fair-версия (без истории, та же формула, что r6.5-selfcheck):
       A_start(j) = cand_lam_tprime[starts_j]/b0max; «A_real = минимум пула»
       (#{A_start < A_real} == 0) воспроизводится в 17/20 клеток. Расхождение → ABORT.
  C5 — null-клетки: 4 блока r6_7 (stage1b.cells), r6_7_null в корне (4 записи);
       их A_Q_M0 опубликованы, в X НЕ входят (n_primary == 16).
  C6 — чистота JSON: артефакт парсится strict-парсером (NaN/Infinity = FAIL).
  C7 — синхронность трёх копий кода: sha256(AT2e.py) == art7.r6_7.script_sha;
       diff(main, canary) после bootstrap (строка 33) = пуст; полный diff = 1 строка
       (bootstrap-argv "main" vs "--canary"); sha256(art7) == manifest.sha256.
  X  — пересчёт X/X_M1/X_rand из блоков клеток и сверка с корневым блоком +
       вердикт r6.7 по правилу (>=9 SPECIFIC / <=5 NOT_SPECIFIC / 6..8 INCONCLUSIVE,
       только при n_primary == 16).
"""
import argparse
import hashlib
import json
import sys

PRE_RUN_PREREG_SHA = ("610bb893863f0aede79e2f3758842ff70e152fc32f4ad49bd97840063ee59a2e"
                      # pre-run sha256 docs/AT2e_prereg.md (зафиксирован ДО T4-прогона,
                      # см. док TZ r6.7 / карточку; изменение прерга после этого sha = нарушение)
                      )
N_ASCENT_MAIN = 16
N_PRIMARY = 16
N_NULL = 4
STOP_CODES = {"power_limit", "rel_stop_early", "eta_floor"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strict_load(path):
    """C6: NaN/Infinity в JSON = FAIL (артефакт обязан быть чистым)."""
    def bad(x):
        raise ValueError(f"NaN/Infinity в JSON: {x} ({path})")
    with open(path) as f:
        return json.load(f, parse_constant=bad)


def close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a == 0 and b == 0:
            return True
        return abs(a - b) <= tol * max(abs(a), abs(b), 1e-30)
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[k], b[k], tol) for k in a)
    return a == b


def cell_fields(c):
    """Поле-многожественность клетки для C0 (r6.5-механика, должна быть
    побайтово воспроизводима в r6.7-прогоне — та же модель/данные/код стадии)."""
    s = c["stage1d"]
    a = c["ascent"]
    sf = s["sham_fpr"]
    return {
        "A_transfer": s["A_transfer"],
        "b0max_lam_tprime": s["b0max_lam_tprime"],
        "gap": s["gap"],
        "lambda_vstar_at_tprime": s["lambda_vstar_at_tprime"],
        "ascent_lambda_vstar": a["lambda_vstar"],
        "ascent_vstar_i": a["vstar_argmax"],
        "ascent_v0_idx": a["v0_idx"],
        "ascent_cand_lam": a["cand_lam"],
        "sham_A_Q": sf["A_Q"],
        "sham_cos_Q": sf["cos_Q"],
        "sham_A_sham": [x["A_sham"] for x in sf["ascents"]],
        "sham_start_idx": [x["start_idx"] for x in sf["ascents"]],
        "det_md5": c.get("det_md5"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art7", default="results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7.json")
    ap.add_argument("--art5", default="results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.json")
    ap.add_argument("--prereg", default="docs/AT2e_prereg.md")
    ap.add_argument("--src", default="experiments/at2/AT2e.py")
    ap.add_argument("--main", default="experiments/kaggle_at2e/at2e_t4_main.py")
    ap.add_argument("--canary", default="experiments/kaggle_at2e/at2e_t4_canary.py")
    ap.add_argument("--manifest", default="results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7.manifest.json")
    ap.add_argument("--log", default="results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7.log")
    ap.add_argument("--out", default="results/AT2e_r67_posthoc_gates.json")
    args = ap.parse_args()

    rep = {"check": "at2e_r67_posthoc_gates", "gates": {}, "failures": []}
    gates = rep["gates"]

    def gate(name, ok, details):
        gates[name] = {"ok": bool(ok), **details}
        if not ok:
            rep["failures"].append(name)

    # ---------- загрузка (C6: strict) ----------
    try:
        art7 = strict_load(args.art7)
        art5 = strict_load(args.art5)
        c6_ok, c6_det = True, {"art7": args.art7, "art5": args.art5}
    except ValueError as e:
        gate("C6_json_purity", False, {"error": str(e)})
        report_exit(rep, args.out)
        return
    gate("C6_json_purity", c6_ok, c6_det)

    if "r6_7" not in art7:
        gate("C0_r65_regression", False, {"error": "артефакт без корневого r6_7-блока — не r6.7-артефакт"})
        report_exit(rep, args.out)
        return

    r67 = art7["r6_7"]
    cells7 = {c["cell_id"]: c for c in art7["cells"]}
    cells5 = {c["cell_id"]: c for c in art5["cells"]}
    null7 = {c["cell_id"]: c for c in art7["stage1b"]["cells"]}
    null5 = {c["cell_id"]: c for c in art5["stage1b"]["cells"]}

    # ---------- C0: регрессия r6.5-машины ----------
    c0_bad = []
    for cid in sorted(set(cells5) & set(cells7)):
        f5, f7 = cell_fields(cells5[cid]), cell_fields(cells7[cid])
        for k in f5:
            if not close(f5[k], f7[k]):
                c0_bad.append({"cell": cid, "field": k, "r6.5": f5[k], "r6.7": f7[k]})
    for cid in sorted(set(null5) & set(null7)):
        s5, s7 = null5[cid]["stage1d"], null7[cid]["stage1d"]
        a5, a7 = null5[cid]["ascent"], null7[cid]["ascent"]
        sf5, sf7 = s5["sham_fpr"], s7["sham_fpr"]
        for k, v5, v7 in [
            ("A_transfer", s5["A_transfer"], s7["A_transfer"]),
            ("b0max", s5["b0max_lam_tprime"], s7["b0max_lam_tprime"]),
            ("ascent_lambda_vstar", a5["lambda_vstar"], a7["lambda_vstar"]),
            ("sham_A_Q", sf5["A_Q"], sf7["A_Q"]),
            ("sham_cos_Q", sf5["cos_Q"], sf7["cos_Q"]),
            ("sham_start_idx", [x["start_idx"] for x in sf5["ascents"]],
             [x["start_idx"] for x in sf7["ascents"]]),
            ("det_md5", null5[cid].get("det_md5"), null7[cid].get("det_md5")),
        ]:
            if not close(v5, v7):
                c0_bad.append({"null_cell": cid, "field": k, "r6.5": v5, "r6.7": v7})
    # per-cell verdict (машина вердикта не менялась)
    v5 = art5["verdicts"]["per_cell"]
    v7 = art7["verdicts"]["per_cell"]
    for k in v5:
        if v5[k] != v7.get(k):
            c0_bad.append({"verdict": k, "r6.5": v5[k], "r6.7": v7.get(k)})
    gate("C0_r65_regression", not c0_bad,
         {"n_primary_compared": len(set(cells5) & set(cells7)),
          "n_null_compared": len(set(null5) & set(null7)),
          "mismatches": c0_bad[:20]})

    # ---------- C1: prereg sha ----------
    # T4-режим: файла прерга в ядре нет ⇒ артефакт None (лог-строка «N/A (T4…» —
    # задокументированный путь кода); эффективная сверка = файл == pre-run константа
    # (прерг не менялся после записи pre-run sha) + наличие log-маркера.
    file_sha = sha256_file(args.prereg)
    art_sha = r67.get("prereg_sha256")
    log_txt = open(args.log, errors="replace").read()
    log_na = "prereg_sha256=N/A (T4" in log_txt
    c1 = (file_sha == PRE_RUN_PREREG_SHA
          and (art_sha == PRE_RUN_PREREG_SHA or (art_sha is None and log_na)))
    gate("C1_prereg_sha", c1,
         {"artifact_prereg_sha": art_sha,
          "file_prereg_sha": file_sha,
          "log_na_marker": log_na,
          "expected": PRE_RUN_PREREG_SHA})

    # ---------- C2: независимый пересчёт matched-блоков ----------
    m1_en = r67.get("m1_enabled")
    c2_bad = []
    for c in art7["cells"]:
        blk = (c.get("stage1d") or {}).get("r6_7")
        if blk is None:
            c2_bad.append({"cell": c["cell_id"], "error": "no r6_7 block"})
            continue
        ms = blk["matched_sel"]
        sel = ms["sel_idx"]
        v0i = c["ascent"]["v0_idx"]
        if len(sel) != 3 or len(set(sel)) != 3 or any(not (0 <= j < 32) for j in sel):
            c2_bad.append({"cell": c["cell_id"], "error": f"sel_idx bad: {sel}"})
        if v0i is not None and v0i < 32 and v0i in sel:
            c2_bad.append({"cell": c["cell_id"], "error": f"sel_idx содержит v0_idx={v0i}"})
        if any(n > N_ASCENT_MAIN for n in ms["n_iters_used"]):
            c2_bad.append({"cell": c["cell_id"], "error": f"n_iters_used > {N_ASCENT_MAIN}"})
        if any(st not in STOP_CODES for st in ms["ascent_stop"]):
            c2_bad.append({"cell": c["cell_id"], "error": f"stop: {ms['ascent_stop']}"})
        m1_cell = blk.get("m1_enabled", m1_en)
        if m1_cell:
            if ms["n_iters_real_M1"] is None or ms["n_iters_real_M1"] > N_ASCENT_MAIN \
                    or ms["real_M1_ascent_stop"] not in STOP_CODES:
                c2_bad.append({"cell": c["cell_id"], "error": "M1 budget"})
        else:
            if ms["n_iters_real_M1"] is not None or ms["real_M1_ascent_stop"] is not None:
                c2_bad.append({"cell": c["cell_id"], "error": "M1 off but fields present"})
        if ms["v_norm_max_dev"] is None or ms["v_norm_max_dev"] > 1e-6:
            c2_bad.append({"cell": c["cell_id"], "error": f"v_norm_dev={ms['v_norm_max_dev']}"})
    inrun_c2 = (art7["gates"].get("r67_C2") or {}).get("ok") is True
    gate("C2_matched_blocks", (not c2_bad) and inrun_c2,
         {"inrun_gate": inrun_c2, "mismatches": c2_bad[:20]})

    # ---------- C3: непротекание реала ----------
    c3_bad = []
    for c in art7["cells"]:
        blk = (c.get("stage1d") or {}).get("r6_7")
        if blk is None:
            continue
        ms = blk["matched_sel"]
        if any(s is not None and abs(s - blk["A_real"]) < 1e-12
               for s in ms["A_sham_M0"]):
            c3_bad.append({"cell": c["cell_id"], "error": "A_sham_M0 == A_real (1e-12)"})
        if blk["A_real_M1"] is not None:
            if any(s is not None and abs(s - blk["A_real_M1"]) < 1e-12
                   for s in ms["A_sham_M1"]):
                c3_bad.append({"cell": c["cell_id"], "error": "A_sham_M1 == A_real_M1 (1e-12)"})
        if len(set(ms["sel_idx"])) != 3:
            c3_bad.append({"cell": c["cell_id"], "error": "sel_idx не различны"})
    inrun_c3 = (art7["gates"].get("r67_C3") or {}).get("ok") is True
    gate("C3_no_real_leak", (not c3_bad) and inrun_c3,
         {"inrun_gate": inrun_c3, "mismatches": c3_bad[:20]})

    # ---------- C4: fair-версия 17/20 ----------
    c4_detail = {}
    n_min = 0
    for cid, c in list(cells7.items()) + list(null7.items()):
        s = c["stage1d"]
        sf = s["sham_fpr"]
        lam = s["ascent_tprime"]["cand_lam_tprime"]
        bmax = s["b0max_lam_tprime"]
        if bmax is None or bmax <= 0:
            c4_detail[str(cid)] = "no bmax"
            continue
        starts = [x["start_idx"] for x in sf["ascents"]]
        a_start = [lam[j] / bmax for j in starts]
        n_below = sum(1 for x in a_start if x < sf["A_real"])
        c4_detail[str(cid)] = {"n_below": n_below, "is_min": n_below == 0,
                               "A_real": sf["A_real"], "A_start": a_start}
        n_min += 1 if n_below == 0 else 0
    n_tot = len(c4_detail)
    c4_ok = (n_tot == N_PRIMARY + N_NULL and n_min == 17)
    gate("C4_fair_17_of_20", c4_ok,
         {"n_cells": n_tot, "n_real_is_min": n_min, "expected": 17,
          "per_cell": c4_detail})

    # ---------- C5: null-клетки ----------
    r67_null = r67.get("r6_7_null") or {}
    c5_ok = (len(null7) == N_NULL
             and all((c.get("stage1d") or {}).get("r6_7") is not None for c in null7.values())
             and len(r67_null) == N_NULL
             and all(v is not None for v in r67_null.values())
             and r67.get("n_primary") == N_PRIMARY)
    gate("C5_null_cells", c5_ok,
         {"n_null": len(null7), "r6_7_null": r67_null, "n_primary": r67.get("n_primary")})

    # ---------- C7: три копии кода ----------
    src_sha = sha256_file(args.src)
    man = strict_load(args.manifest)
    main_lines = open(args.main).read().splitlines()
    can_lines = open(args.canary).read().splitlines()
    body_diff = [i for i, (a, b) in enumerate(zip(main_lines[32:], can_lines[32:]), start=33)
                 if a != b]
    full_diff = [(i, a, b) for i, (a, b) in enumerate(zip(main_lines, can_lines), start=1)
                 if a != b]
    # C7 (TZ): полный diff = ровно 1 строка — bootstrap-argv ("main" vs "--canary")
    argv_ok = (len(full_diff) == 1
               and "_t4sys.argv" in full_diff[0][1]
               and "main" in full_diff[0][1]
               and "canary" in full_diff[0][2])
    c7_ok = (src_sha == r67.get("script_sha")
             and not body_diff
             and argv_ok
             and sha256_file(args.art7) == man.get("artifact_sha"))
    gate("C7_code_sync", c7_ok,
         {"src_sha": src_sha, "artifact_script_sha": r67.get("script_sha"),
          "full_diff": full_diff,
          "body_diff_lines": body_diff[:5],
          "manifest_artifact_sha": man.get("artifact_sha"),
          "artifact_sha": sha256_file(args.art7)})

    # ---------- X-пересчёт ----------
    X = sum(1 for c in art7["cells"]
            if (c.get("stage1d") or {}).get("r6_7", {}).get("strict_max") is True)
    if r67.get("m1_enabled"):
        X_M1 = sum(1 for c in art7["cells"]
                   if (c.get("stage1d") or {}).get("r6_7", {}).get("strict_max_M1") is True)
    else:
        X_M1 = None  # M1 не исполнялся (m1_enabled=False) — X_M1 не существует
    X_rand = sum(1 for c in art7["cells"]
                 if (c.get("stage1d") or {}).get("r6_7", {}).get("strict_max_rand") is True)
    if X >= 9:
        v = "SPECIFIC_TRANSFER"
    elif X <= 5:
        v = "NOT_SPECIFIC_TRANSFER"
    else:
        v = "INCONCLUSIVE"
    x_ok = (X == r67.get("X") and X_M1 == r67.get("X_M1") and X_rand == r67.get("X_rand")
            and v == r67.get("verdict_r67")
            and r67.get("n_primary") == N_PRIMARY)
    gate("X_recompute", x_ok,
         {"X": X, "X_M1": X_M1, "X_rand": X_rand, "verdict": v,
          "artifact": {"X": r67.get("X"), "X_M1": r67.get("X_M1"),
                       "X_rand": r67.get("X_rand"), "verdict": r67.get("verdict_r67")}})

    report_exit(rep, args.out)


def report_exit(rep, out):
    rep["marker"] = "POSTHOC_R67_DONE" if not rep["failures"] else "POSTHOC_R67_FAIL"
    with open(out, "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, allow_nan=False)
    ok = not rep["failures"]
    for name, g in rep["gates"].items():
        print(f"{'PASS' if g['ok'] else 'FAIL'}  {name}")
    print(f"POSTHOC_R67_{'DONE' if ok else 'FAIL'} failures={rep['failures']} report={out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
