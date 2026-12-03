#!/usr/bin/env python3
"""AT0_11c r3 — формализация вердиктов A/B/C (disk-only, из аудиторского реанализа).

Пре-рег: docs/dynamic/TZ_AT0_11c_R3_REDERIVE.md (ревью: PROMPT_AT0_11c_R3_REVIEW_TZ.md).
Основа: аудит AT0_10_11_METHOD_AUDIT.md §6 (D5), §7 (D6), D1 (масштаб нуля).
Артефакт-основа: results/_audit_checks/at0_11c_audit_reanalysis.json (sha dc68d56854b0521d)
  — forward уже выполнен реанализом; r3 ТОЛЬКО disk-only формализация вердиктов.

Что делается (решающие правила — новые a priori на правильных наблюдаемых, вердикт на F23):
  * A: ANCHOR_GROWTH если R_end_mean(F23)>1 И trend(F23)>0 И |z|>=3; иначе NO_ANCHOR_GROWTH.
  * B: LOCALITY_TREND если |rho(F23)|>p99 И p_correct<0.05; иначе STATIONARY_LOCALITY.
  * C: CONCENTRATING если (Hnorm(F23)<0 И |z|>=3) И (recency(F23)>0 И |z|>=3);
       иначе STATIONARY_ENTROPY.
Публикуются ОБА вердикта (r2 опубликованный + r3 действующий).

Ноль forward. Per-doc стор рядов внимания — follow-up (открытый вопрос §11.3 аудита).

Запуск (только так):
  setsid nohup ./run_one.sh at0_11c_r3 \
      ".venv/bin/python -u experiments/_audit_checks/at0_11c_r3_rederive.py" < /dev/null &

Само-аудит (AGENTS.md, до запуска):
  1. disk-only: читает только reanalysis + r2 (никакого forward/модели);
  2. все величины правил берутся из конкретных блоков/полей reanalysis (проверено grep);
  3. контроли C1-C4 читаются ПЕРВЫМИ; нарушение -> ABORT (status 2, вердиктов нет);
  4. артефакт dump_json_atomic (allow_nan=False), все метрики float();
  5. вердикт обязан вытекать из чисел (не из ожиданий ТЗ);
  6. smoke: AT11C_R3_SMOKE=1 -> status SMOKE, гейты report-only, вердиктов нет.
"""
import os
import sys
import json
import time
import hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

REAN = os.path.join(ROOT, "results/_audit_checks/at0_11c_audit_reanalysis.json")
PREV = os.path.join(ROOT, "results/_audit_checks/at0_11c_attention.json")
OUT_SUFFIX = os.environ.get("AT11C_R3_OUT_SUFFIX", "")
OUT = os.path.join(ROOT, "results/_audit_checks/at0_11c_attention_r3%s.json" % OUT_SUFFIX)
TZ = os.path.join(ROOT, "docs/dynamic/TZ_AT0_11c_R3_REDERIVE.md")
PREREG_ORIG = os.path.join(ROOT, "docs/dynamic/TZ_AT0_11c_attention.md")
SMOKE = os.environ.get("AT11C_R3_SMOKE", "0") == "1"

FA_LAYERS = [3, 7, 11, 15, 19, 23]
F23 = "F23"
REAN_SHA = "dc68d56854b0521d"   # prefix 16
PREV_SHA = "2c51427418995ffa"   # prefix 16
PREV_VERDICTS = {"A_anchoring": "NO_ANCHOR_END",
                 "B_locality": "LOCALITY_TREND",
                 "C_entropy": "STATIONARY_ENTROPY"}


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def main():
    t0 = time.time()
    rean = json.load(open(REAN))
    prev = json.load(open(PREV))

    # ---------- C1: провенанс реанализа ----------
    c1_sha = sha16(REAN)
    c1 = {
        "rean_sha256": c1_sha,
        "rean_sha_expected": REAN_SHA,
        "rean_sha_ok": (c1_sha == REAN_SHA),
        "rean_status": rean.get("status"),
        "rean_nd": rean.get("nd"),
        "rean_B": rean.get("B"),
        "rean_layers": rean.get("layers"),
        "blocks_present": {
            "F23_A_R_trend": ("F23_A_R_trend" in rean.get("blocks", {})),
            "F23_B_rho_Aprev": ("F23_B_rho_Aprev" in rean.get("blocks", {})),
            "F23_C_Hnorm_trend": ("F23_C_Hnorm_trend" in rean.get("blocks", {})),
            "F23_D_recency_trend": ("F23_D_recency_trend" in rean.get("blocks", {})),
        },
    }
    c1_ok = (c1["rean_sha_ok"] and c1["rean_status"] == "ok" and c1["rean_nd"] == 32
             and c1["rean_B"] == 200 and c1["rean_layers"] == FA_LAYERS
             and all(c1["blocks_present"].values()))
    print("=== C1 (reanalysis provenance): %s" % c1_ok, flush=True)

    # ---------- C2: провенанс r2 ----------
    c2_sha = sha16(PREV)
    c2 = {
        "prev_sha256": c2_sha,
        "prev_sha_expected": PREV_SHA,
        "prev_sha_ok": (c2_sha == PREV_SHA),
        "prev_verdicts": prev.get("verdicts"),
        "prev_verdicts_ok": (prev.get("verdicts") == PREV_VERDICTS),
    }
    c2_ok = c2["prev_sha_ok"] and c2["prev_verdicts_ok"]
    print("=== C2 (r2 provenance): %s" % c2_ok, flush=True)

    B = rean["blocks"]
    A_trend = B["F23_A_R_trend"]
    B_rho = B["F23_B_rho_Aprev"]
    C_hnorm = B["F23_C_Hnorm_trend"]
    D_rec = B["F23_D_recency_trend"]

    # ---------- C3: структура (все величины правил конечны) ----------
    needed = {
        "A_R_end_mean": A_trend.get("R_end_mean"),
        "A_trend": A_trend.get("obs_pooled"),
        "A_z": A_trend.get("z"),
        "B_rho": B_rho.get("obs_pooled"),
        "B_p99": B_rho.get("null_mean_p99_abs"),
        "B_p_correct": B_rho.get("p_correct"),
        "C_hnorm": C_hnorm.get("obs_pooled"),
        "C_z_hnorm": C_hnorm.get("z"),
        "C_recency": D_rec.get("obs_pooled"),
        "C_z_rec": D_rec.get("z"),
    }
    def finite(v):
        return isinstance(v, (int, float)) and v == v and v not in (float("inf"), float("-inf"))
    c3 = {k: finite(v) for k, v in needed.items()}
    c3_ok = all(c3.values())
    print("=== C3 (structure, all rule values finite): %s" % c3_ok, flush=True)

    # ---------- C4: согласованность ----------
    c4 = {
        "R_end_gt1_le_32": (A_trend.get("R_end_gt1", 0) <= 32),
        "sign_pos_le_32": (B_rho.get("sign_pos", 0) <= 32),
        "p_correct_in_01": (0.0 <= B_rho.get("p_correct", -1) <= 1.0),
    }
    c4_ok = all(c4.values())
    print("=== C4 (consistency): %s" % c4_ok, flush=True)

    gates = {
        "c1_reanalysis": (bool(c1_ok) if not SMOKE else None),
        "c2_r2": (bool(c2_ok) if not SMOKE else None),
        "c3_structure": bool(c3_ok),
        "c4_consistency": bool(c4_ok),
    }
    gates_ok = all(v for v in gates.values() if v is not None)
    print("=== GATES: %s" % gates, flush=True)

    # ---------- per-layer числа (из реанализа) ----------
    block_A_layers = {}
    block_C_layers = {}
    for L in FA_LAYERS:
        at = B["F%d_A_R_trend" % L]
        block_A_layers["F%d" % L] = {
            "trend": float(at["obs_pooled"]), "z": float(at["z"]),
            "sign_pos": int(at["sign_pos"]), "nd": int(at["nd"]),
            "R_end_mean": float(at["R_end_mean"]), "R_end_gt1": int(at["R_end_gt1"]),
        }
        cn = B["F%d_C_Hnorm_trend" % L]
        rc = B["F%d_D_recency_trend" % L]
        block_C_layers["F%d" % L] = {
            "Hnorm_trend": float(cn["obs_pooled"]), "z_hnorm": float(cn["z"]),
            "recency_trend": float(rc["obs_pooled"]), "z_rec": float(rc["z"]),
        }

    # ---------- вердикты (на F23, правила §2) ----------
    a_re = float(A_trend["R_end_mean"])
    a_tr = float(A_trend["obs_pooled"])
    a_z = float(A_trend["z"])
    vA = "ANCHOR_GROWTH" if (a_re > 1 and a_tr > 0 and abs(a_z) >= 3) else "NO_ANCHOR_GROWTH"

    b_rho = float(B_rho["obs_pooled"])
    b_p99 = float(B_rho["null_mean_p99_abs"])
    b_p = float(B_rho["p_correct"])
    vB = "LOCALITY_TREND" if (abs(b_rho) > b_p99 and b_p < 0.05) else "STATIONARY_LOCALITY"

    c_hn = float(C_hnorm["obs_pooled"])
    c_zh = float(C_hnorm["z"])
    c_rc = float(D_rec["obs_pooled"])
    c_zr = float(D_rec["z"])
    vC = "CONCENTRATING" if ((c_hn < 0 and abs(c_zh) >= 3) and (c_rc > 0 and abs(c_zr) >= 3)) \
        else "STATIONARY_ENTROPY"

    print("=== VERDICTS (F23): A=%s B=%s C=%s" % (vA, vB, vC), flush=True)
    print("  A: R_end=%.4f trend=%.4f z=%.1f | B: rho=%.4f p99=%.4f p=%.3f | C: hnorm=%.4f(z=%.1f) rec=%.4f(z=%.1f)"
          % (a_re, a_tr, a_z, b_rho, b_p99, b_p, c_hn, c_zh, c_rc, c_zr), flush=True)

    # ---------- smoke / abort ----------
    if SMOKE:
        payload = {"experiment": "AT0_11c", "machine": "AT0_11c", "machine_subrevision": "r3",
                   "prereg": os.path.relpath(TZ, ROOT), "status": "SMOKE",
                   "nd": rean.get("nd"), "B": rean.get("B"), "fa_layers": FA_LAYERS,
                   "controls": {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "gates": gates},
                   "block_A": block_A_layers, "block_B": {"rho_pooled_F23": b_rho},
                   "block_C": block_C_layers,
                   "duration_s": round(time.time() - t0, 1),
                   "marker": "SMOKE_AT0_11C_R3_DONE"}
        dump_json_atomic(payload, OUT)
        print("ARTEFAKT: %s (status=SMOKE)" % OUT, flush=True)
        print("SMOKE_AT0_11C_R3_DONE", flush=True)
        return

    if not gates_ok:
        payload = {"experiment": "AT0_11c", "machine": "AT0_11c", "machine_subrevision": "r3",
                   "prereg": os.path.relpath(TZ, ROOT), "status": "ABORT",
                   "nd": rean.get("nd"), "B": rean.get("B"), "fa_layers": FA_LAYERS,
                   "controls": {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "gates": gates},
                   "duration_s": round(time.time() - t0, 1), "marker": None}
        dump_json_atomic(payload, OUT)
        print("ARTEFAKT: %s (status=ABORT, вердиктов нет)" % OUT, flush=True)
        sys.exit(2)

    # ---------- trackio (сломан) ----------
    trk = {"ok": False, "error": "not run"}
    try:
        import trackio  # noqa: F401
        trk = {"ok": True, "error": None}
    except Exception as e:  # noqa: BLE001
        trk = {"ok": False, "error": repr(e)}

    src = {
        "reanalysis": {"path": os.path.relpath(REAN, ROOT), "sha256": c1_sha},
        "prev_r2": {"path": os.path.relpath(PREV, ROOT), "sha256": c2_sha},
        "script": {"path": os.path.relpath(__file__, ROOT), "sha256": sha16(__file__)},
    }

    payload = {
        "experiment": "AT0_11c", "machine": "AT0_11c", "machine_subrevision": "r3",
        "prereg": {"path": os.path.relpath(TZ, ROOT), "sha256": sha16(TZ),
                   "role": "ТЗ ревизии r3 (disk-only формализация)"},
        "prereg_original": {"path": os.path.relpath(PREREG_ORIG, ROOT),
                            "sha256": sha16(PREREG_ORIG)},
        "status": "ok", "nd": 32, "B": 200, "fa_layers": FA_LAYERS,
        "controls": {"c1_reanalysis": c1, "c2_r2": c2, "c3_structure": c3,
                     "c4_consistency": c4, "gates": gates},
        "block_A": {
            "per_layer": block_A_layers,
            "verdict_prev": PREV_VERDICTS["A_anchoring"], "verdict": vA,
            "rule": "ANCHOR_GROWTH: R_end_mean(F23)>1 И trend(F23)>0 И |z|>=3; иначе NO_ANCHOR_GROWTH "
                    "(observable R(p)=A_start(p)*(p+1), перепредставленность key-0 vs uniform)",
            "F23": {"R_end_mean": a_re, "trend": a_tr, "z": a_z,
                    "sign_pos": int(A_trend["sign_pos"]), "R_end_gt1": int(A_trend["R_end_gt1"])},
        },
        "block_B": {
            "rho_pooled_F23": b_rho, "null_mean_p99_abs": b_p99, "p_correct": b_p,
            "z": float(B_rho["z"]), "sign_pos": int(B_rho["sign_pos"]),
            "verdict_prev": PREV_VERDICTS["B_locality"], "verdict": vB,
            "rule": "LOCALITY_TREND: |rho(F23)|>null_mean_p99_abs И p_correct<0.05; "
                    "иначе STATIONARY_LOCALITY (observable тот же что r2, нуль — среднего, D1-фикс)",
        },
        "block_C": {
            "per_layer": block_C_layers,
            "verdict_prev": PREV_VERDICTS["C_entropy"], "verdict": vC,
            "rule": "CONCENTRATING: (H_norm_trend(F23)<0 И |z|>=3) И (recency_trend(F23)>0 И |z|>=3); "
                    "иначе STATIONARY_ENTROPY (H_norm=H_full/ln(p+1), recency=A_last*(p+1)/min(p+1,8))",
            "F23": {"Hnorm_trend": c_hn, "z_hnorm": c_zh, "recency_trend": c_rc, "z_rec": c_zr},
        },
        "verdicts": {"A_anchoring": vA, "B_locality": vB, "C_entropy": vC},
        "published_prev": {"machine_subrevision": "r2",
                           "artifact": os.path.relpath(PREV, ROOT), "sha256": c2_sha,
                           "verdicts": prev.get("verdicts")},
        "verdicts_delta": {"A_anchoring": [PREV_VERDICTS["A_anchoring"], vA],
                           "B_locality": [PREV_VERDICTS["B_locality"], vB],
                           "C_entropy": [PREV_VERDICTS["C_entropy"], vC]},
        "sources": src,
        "note": "disk-only формализация из at0_11c_audit_reanalysis.json (forward уже выполнен "
                "реанализом, sha %s); per-doc стор рядов внимания — follow-up с forward "
                "(открытый вопрос §11.3 аудита), не часть этого прогона" % c1_sha,
        "trackio": trk,
        "duration_s": round(time.time() - t0, 1),
        "script_sha256": sha16(__file__),
        "marker": "AT0_11C_R3_DONE"}
    dump_json_atomic(payload, OUT)
    print("ARTEFAKT: %s (%d B)" % (OUT, os.path.getsize(OUT)), flush=True)
    print("AT0_11C_R3_DONE", flush=True)


if __name__ == "__main__":
    main()
