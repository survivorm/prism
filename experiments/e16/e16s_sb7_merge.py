#!/usr/bin/env python3
"""
E16s SB7 r3-merge (p.10: disk-only-реанализ, новая ревизия машины).

Сборка ФИНАЛЬНОГО артефакта SB7 из двух исполненных ранов:
  - r2 stage-C артефакт (commit 919e97b): generation (7 карт), rows, verdicts,
    G3/G5/G7/G8/G_P1/G_ext/F8, meta-провенанс Stage C.
  - r1 полный ран (commit 87d0dc2, прерван budget на q3c): Stage A+B —
    stores (path/sha256/bytes/n_pos), gates G1/G2/G4/G6, analysis[q][l],
    derived{D1,D2,D3}. (Числа Stage A/B в r1-дампЕ целы — параноид-ревью r1
    П1/П5/П7: ноль расхождений лог<->дамп.)

Ремонт по параноид-ревью r2 (docs/dynamic/SB7_R2_PARANOID_REVIEW_r1.md, F1-F4):
  F1: stores-sha в meta финального артефакта (+ ре-вычисление на диске).
  F2: subrev "sha-verified" теперь ПОДКРЕПЛЕН: sha256 трёх сторов и трёх карт
      пересчитываются на диске в этом скрипте (K5/K6).
  F3: gates{} финального артефакта = G1/G2/G4/G6 (r1) + G7/G8/G3/G5/G_P1/G_ext/F8 (r2).
  F4: analysis/derived в финальном артефакте (r1); скоуп merge — явно в deviations[].

Post-hoc-правка ИСТОЧНИКОВЫХ артефактов НЕ Делается: sb7_qcorr.json (r2) и
sb7_qcorr_r1_partial.json (r1) остаются побайтовыми выводами своих ранов.

Known-answer гейты самого merge (p.11d, ответ известен ДО данных):
  K1: sha256 обоих источников == EXPECTED (assert).
  K2: rows == 357 = 51x7; 7 карт; по 51 уникальных i на карту.
  K3: W/L/T/p пересчёт из rows == verdicts.GEN_HELP (все q).
  K4: кросс-ран идентичность детерминированных known-answer гейтов r1==r2
      (G7 sst/sse_id/nan, G8 ok, G_P1 n_cases, G_ext n_cases, F8 ok).
  K5: sha256 сторов на диске == sha из r1-дампа (3 файла).
  K6: все ok-флаги G1/G2/G4/G6 (r1) == true (иначе merge невалиден).
  K7: (W-L)/51 == c_corr - c_raw (все q).
  K8: общие meta-sha (bank/pin/sb3a_store/vf8/tz) r1 == r2.

Прогон: python3 experiments/e16/e16s_sb7_merge.py   (~2-3 мин: sha256 4.5GB)
"""
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R2_ART = ROOT / "results/E16s/sb7_qcorr.json"          # r2 stage-C (побайтовый вывод)
R1_DMP = ROOT / "results/E16s/sb7_qcorr_r1_partial.json"  # r1 полный ран (побайтовый вывод)
OUT = ROOT / "results/E16s/sb7_qcorr_final.json"      # ФИНАЛЬНЫЙ артефакт (r3-merge)

# К1: ожидаемые sha256 источников (измерены на диске 14.12, до merge)
EXPECTED_R2_SHA = "7f775d40b6af53c51976c8ae8979eda0023c6d07540c4a14e727ded1b0b81187"
EXPECTED_R1_SHA = "35ac1734a09faad6f8c8b270caee070536477999310d2d3c70c0848ea384a851"

STORES_R1 = {
    "q2": "/data/e16s_sb7/sb7_layers_q2.pt",
    "q3": "/data/e16s_sb7/sb7_layers_q3.pt",
    "q4": "/data/e16s_sb7/sb7_layers_q4.pt",
}
MAPS = {
    "q2": "/data/e16s_sb7/maps_q2.pt",
    "q3": "/data/e16s_sb7/maps_q3.pt",
    "q4": "/data/e16s_sb7/maps_q4.pt",
}

MARKER = "SB7_MERGE_DONE"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fatal(msg: str) -> None:
    log(f"FATAL: {msg}")
    sys.exit(2)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def binom_p_ge(k: int, n: int):
    from math import comb
    return sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n)


def main() -> int:
    t0 = time.time()
    # ---- K1: sha256 источников ---------------------------------------------
    sha_r2 = sha256_file(str(R2_ART))
    sha_r1 = sha256_file(str(R1_DMP))
    if sha_r2 != EXPECTED_R2_SHA:
        fatal(f"K1 FAIL: sha256(r2-артефакта)={sha_r2[:16]}… != EXPECTED {EXPECTED_R2_SHA[:16]}…")
    if sha_r1 != EXPECTED_R1_SHA:
        fatal(f"K1 FAIL: sha256(r1-дампа)={sha_r1[:16]}… != EXPECTED {EXPECTED_R1_SHA[:16]}…")
    log(f"K1 ok: источники верифицированы по sha256 (r2={sha_r2[:12]}… r1={sha_r1[:12]}…)")

    r2 = json.loads(R2_ART.read_text(encoding="utf-8"))
    r1 = json.loads(R1_DMP.read_text(encoding="utf-8"))

    # ---- K8: общие meta-sha r1 == r2 ----------------------------------------
    common_sha_keys = ["bank_sha256", "pin_sha256", "sb3a_store_sha256",
                       "vf8_artifact_sha256", "tz_sha256_at_launch"]
    for k in common_sha_keys:
        if r1["meta"].get(k) != r2["meta"].get(k):
            fatal(f"K8 FAIL: meta.{k} r1 != r2 ({r1['meta'].get(k)} vs {r2['meta'].get(k)})")
    log(f"K8 ok: {len(common_sha_keys)} общих meta-sha совпадают между r1 и r2")

    # ---- K2: rows/карты ------------------------------------------------------
    rows = r2["rows"]
    cards = sorted({r["card"] for r in rows})
    if len(rows) != 357 or len(cards) != 7:
        fatal(f"K2 FAIL: rows={len(rows)} cards={len(cards)} (ожидалось 357/7)")
    for c in cards:
        is_ = {r["i"] for r in rows if r["card"] == c}
        if len(is_) != 51:
            fatal(f"K2 FAIL: карта {c} — уникальных i = {len(is_)} (ожидалось 51)")
    log(f"K2 ok: rows=357, карты={cards}, по 51 уникальных i")

    # ---- K3: вердикты пересчёт из rows ---------------------------------------
    items_n = 51
    for q in (2, 3, 4):
        raw_c = {r["i"] for r in rows if r["card"] == f"q{q}" and r["correct"]}
        corr_c = {r["i"] for r in rows if r["card"] == f"q{q}c" and r["correct"]}
        W = len(corr_c - raw_c); L = len(raw_c - corr_c); T = W + L
        p = binom_p_ge(W, T) if T > 0 else None
        art = r2["verdicts"]["GEN_HELP"][f"q{q}"]
        if not (art["W"] == W and art["L"] == L and art["T"] == T
                and art["p_one_sided"] == p):
            fatal(f"K3 FAIL q={q}: rows => W={W} L={L} T={T} p={p} vs artifact {art}")
    log("K3 ok: W/L/T/p пересчёт из rows == verdicts.GEN_HELP (q2/q3/q4)")

    # ---- K4: кросс-ран known-answer гейты ------------------------------------
    g1g7, g2g7 = r1["gates"]["G7_g_degenerate"], r2["gates"]["G7_g_degenerate"]
    if not (g1g7.get("sst") == g2g7.get("sst") and g1g7.get("sse_id") == g2g7.get("sse_id")
            and g1g7.get("nan_count") == g2g7.get("nan_count")):
        fatal(f"K4 FAIL: G7 r1 != r2 ({g1g7} vs {g2g7})")
    if r1["gates"]["G8_g_bits"].get("ok") != r2["gates"]["G8_g_bits"].get("ok"):
        fatal("K4 FAIL: G8 ok r1 != r2")
    if r1["gates"]["G_P1_known_answer"].get("n_cases") != r2["gates"]["G_P1_known_answer"].get("n_cases"):
        fatal("K4 FAIL: G_P1 n_cases r1 != r2")
    if r1["gates"]["G_ext_scoring"].get("n_cases") != r2["gates"]["G_ext_scoring"].get("n_cases"):
        fatal("K4 FAIL: G_ext n_cases r1 != r2")
    if r1["gates"]["F8_determinism"].get("ok") != r2["gates"]["F8_determinism"].get("ok"):
        fatal("K4 FAIL: F8 ok r1 != r2")
    log("K4 ok: G7/G8/G_P1/G_ext/F8 идентичны между r1 и r2 (детерминированность)")

    # ---- K5: stores-sha на диске == r1-дамп ----------------------------------
    stores_final = {}
    for q, path in STORES_R1.items():
        rec = r1["stores"][q]
        on_disk = sha256_file(path)
        if on_disk != rec["sha256"]:
            fatal(f"K5 FAIL: store {q} disk sha={on_disk[:16]}… != r1-дамп {rec['sha256'][:16]}…")
        stores_final[q] = {**rec, "verified_on_disk_at_merge": True}
        log(f"K5 store {q}: sha256 on-disk == r1-дамп ({on_disk[:16]}…)")

    # ---- K6: ok-флаги G1/G2/G4/G6 (r1) ---------------------------------------
    for q in ("q2", "q3", "q4"):
        if not r1["gates"]["G1_g_tied_embeds_fp"][q]["ok"]:
            fatal(f"K6 FAIL: G1 {q} ok=false в r1-дампЕ")
        if not r1["gates"]["G2_g_slice0_zero"][q]["ok"]:
            fatal(f"K6 FAIL: G2 {q} ok=false в r1-дампЕ")
        if not r1["gates"]["G6_g_field_n_pos"][q]["n_pos_ok"] or \
           not r1["gates"]["G6_g_field_n_pos"][q]["anchor_ok"]:
            fatal(f"K6 FAIL: G6 {q} не ok в r1-дампЕ")
    for l, v in r1["gates"]["G4_g_machine_vs_sb3a"].items():
        if not v["ok"]:
            fatal(f"K6 FAIL: G4 l={l} ok=false в r1-дампЕ")
    log("K6 ok: G1/G2/G4/G6 (r1) все ok")

    # ---- K7: c_raw/c_corr идентичность ---------------------------------------
    for q in (2, 3, 4):
        v = r2["verdicts"]["GEN_HELP"][f"q{q}"]
        if abs((v["W"] - v["L"]) / items_n - (v["c_corr"] - v["c_raw"])) > 1e-12:
            fatal(f"K7 FAIL q={q}: (W-L)/51 != c_corr - c_raw")
    log("K7 ok: (W-L)/51 == c_corr-c_raw (все q)")

    # ---- maps-sha (новый провенанс, F2) ---------------------------------------
    maps_final = {}
    for q, path in MAPS.items():
        msha = sha256_file(path)
        maps_final[q] = {"path": path, "sha256": msha}
        log(f"maps {q}: sha256={msha[:16]}…")

    # ---- сборка финального артефакта -----------------------------------------
    meta2 = r2["meta"]
    meta1 = r1["meta"]
    merge_script_rel = "experiments/e16/e16s_sb7_merge.py"
    merge_script_sha = sha256_file(str(ROOT / merge_script_rel))
    final = {
        "kind": "sb7_qcorr_final",
        "machine": "e16s_sb7-qcorr",
        "run": "exp130_e16s_sb7_qcorr-r3-merge",
        "meta": {
            **meta2,
            "status": "ok",
            # G7-конвенция: script — относительный путь ПРОИЗВОДИТЕЛЯ артефакта
            # (merge-скрипт), не абсолютный путь ран-скрипта (прецедент SB4).
            "script": merge_script_rel,
            "script_sha": merge_script_sha,
            "git_commit": _git_head(),
            "machine_subrevision": (
                "r3-merge: финальный артефакт = disk-only-сборка (p.10) из "
                "r2 stage-C артефакта (commit 919e97b: generation/rows/verdicts/"
                "G3/G5) + r1 полный ран (commit 87d0dc2, прерван budget на q3c: "
                "Stage A stores + Stage B analysis/derived/G1/G2/G4/G6). "
                "Stores sha-verified на диске в момент merge (K5). Ремонт по "
                "параноид-ревью r2 (SB7_R2_PARANOID_REVIEW_r1.md F1-F4)."),
            "source_r2_artifact": {
                "path": str(R2_ART.relative_to(ROOT)),
                "sha256": sha_r2,
                "script": "experiments/e16/e16s_sb7_qcorr.py",
                "script_sha": meta2["script_sha"],
                "git_commit": meta2["git_commit"],
                "run": r2.get("run"),
                "note": "побайтовый вывод r2-ранга (stage C); не изменялся merge'ом"},
            "source_r1_dump": {
                "path": str(R1_DMP.relative_to(ROOT)),
                "sha256": sha_r1,
                "script": "experiments/e16/e16s_sb7_qcorr.py",
                "script_sha": meta1["script_sha"],
                "git_commit": meta1["git_commit"],
                "run": r1.get("run"),
                "note": ("побайтовый вывод r1-ранга; meta.status='ok' в нём — "
                         "ЛОЖНАЯ метка (status-bug r1, фикс в r2); факт прерывания: "
                         "deviations + duration_s=15091.8 > 14400. Stage A/B-числа целы "
                         "(параноид-ревью r1 П1/П5/П7)")},
            "stores_sha256": {q: stores_final[q]["sha256_recomputed"] for q in STORES_R1},
            "maps_sha256_at_merge": {q: maps_final[q]["sha256"] for q in MAPS},
            "merge_tool": {
                "script": merge_script_rel,
                "script_sha": merge_script_sha,
                "git_commit_head": _git_head(),
                "generated_at": datetime.now().isoformat(),
                "duration_s": round(time.time() - t0, 1),
            },
        },
        "stores": stores_final,
        "maps": maps_final,
        "gates": {
            "G1_g_tied_embeds_fp": r1["gates"]["G1_g_tied_embeds_fp"],
            "G2_g_slice0_zero": r1["gates"]["G2_g_slice0_zero"],
            "G4_g_machine_vs_sb3a": r1["gates"]["G4_g_machine_vs_sb3a"],
            "G6_g_field_n_pos": r1["gates"]["G6_g_field_n_pos"],
            "G7_g_degenerate": r2["gates"]["G7_g_degenerate"],
            "G8_g_bits": r2["gates"]["G8_g_bits"],
            "G_P1_known_answer": r2["gates"]["G_P1_known_answer"],
            "G_ext_scoring": r2["gates"]["G_ext_scoring"],
            "F8_determinism": r2["gates"]["F8_determinism"],
            "G3_g_fp_card": r2["gates"]["G3_g_fp_card"],
            "G5_g_identity": r2["gates"]["G5_g_identity"],
        },
        "gates_source": {
            "G1_g_tied_embeds_fp": "r1-dump (commit 87d0dc2)",
            "G2_g_slice0_zero": "r1-dump (commit 87d0dc2)",
            "G4_g_machine_vs_sb3a": "r1-dump (commit 87d0dc2)",
            "G6_g_field_n_pos": "r1-dump (commit 87d0dc2)",
            "G7_g_degenerate": "r2-artifact (commit 919e97b; идентично r1 — K4)",
            "G8_g_bits": "r2-artifact (commit 919e97b; идентично r1 — K4)",
            "G_P1_known_answer": "r2-artifact (commit 919e97b; идентично r1 — K4)",
            "G_ext_scoring": "r2-artifact (commit 919e97b; идентично r1 — K4)",
            "F8_determinism": "r2-artifact (commit 919e97b; идентично r1 — K4)",
            "G3_g_fp_card": "r2-artifact (commit 919e97b)",
            "G5_g_identity": "r2-artifact (commit 919e97b)",
        },
        "analysis": r1["analysis"],
        "derived": r1["derived"],
        "generation": r2["generation"],
        "rows": rows,
        "verdicts": r2["verdicts"],
        "deviations": [
            "final = disk-only merge (r3-merge): Stage A+B-секции из r1-дампа "
            "(ран прерван budget'ом на карте q3c — Stage C r1 не завершён), "
            "Stage C-секции из r2-артефакта (полный 7-картный прогон).",
            "r1-дамп несёт meta.status='ok' — известная ложная метка (status-bug r1, "
            "исправлен в r2-скрипте); в финальном артефакте status='ok' относится "
            "к merge-сборке (все K1-K8 гейты прошли).",
        ],
    }

    sys.path.insert(0, str(ROOT / "tools"))
    from artifact_io import dump_json_atomic
    dump_json_atomic(final, str(OUT), indent=1)
    log(f"ФИНАЛЬНЫЙ артефакт: {OUT}")
    log(f"K1-K8 ВСЕ ok | merge {time.time() - t0:.0f}s")
    log(MARKER)
    return 0


def _git_head() -> str:
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT),
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    sys.exit(main())
