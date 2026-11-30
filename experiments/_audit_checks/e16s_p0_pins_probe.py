#!/usr/bin/env python3
"""E-16s P0, шаг 0: провенанс-гейты ОБЪЕКТОВ (без форвардов модели).

Здесь проверяется ровно то, что ТЗ `docs/dynamic/TZ_E16s.md` (r16) объявляет паспортом провенанса
§0/§0.1/§0.2 и что НЕ требует модели: sha256/`fp`/`pool_fp` пинов, `T_d` поля и `Σ(T_d − ROWMIN)`,
набор retention (24 запроса), доза `d*` методом fp64+`math.fsum` (G1 — ФУНКЦИЯ и dtype, не только число),
опубликованные якоря кривой E-16 (G9-входы: `bridge` 0.5999650210142136 → 0.9139889180660248),
`token_set` 256 строк, пересечение retention-текстов с текстами поля.

Гейты модели (G4/G4b/G9/G16/G17/G18 и т.д.) — отдельный шаг `e16s_p0_model.py`; здесь их НЕТ и это
объявлено, чтобы PASS этого файла нельзя было прочитать как «P0 пройден».

Все пути — от `__file__` (G2-правило репо). Артефакт пишется атомарно (`allow_nan=False`).
Fail-closed: любой провал → `status=FAIL`, rc=1, артефакт всё равно пишется (иначе нет следа).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.artifact_io import dump_json_atomic  # noqa: E402

OUT = Path(os.environ.get("E16S_P0_PINS_OUT", str(ROOT / "results/E16s/p0_pins_probe_r1.json")))
# E16S_P0_PINS_OUT — единственный способ увести артефакт: красные тесты/инъекции обязаны писа́ть в /tmp
# (иначе прогон с ПАТЧЕННЫМ ожиданием затирает боевой артефакт — трап r25c в E16S_MACHINE_TOTALITY.md).
MODEL_DIR = Path("/data/Qwen/Qwen3.5-0.8B")

PIN_FIELD = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n8__min32__max64__plain.json"
PIN_RET24 = ROOT / "data/calib_pins/e16s_retention_q24.json"
FINAL_PT = ROOT / "results/exp16_lm_head_final.pt"
CURVE_JSON = ROOT / "results/exp16_readout_pull.json"
KNEE_PT = ROOT / "results/exp16_lm_head_knee_info.pt"
SNAPS_PT = ROOT / "results/exp16_deltas/exp16_dW_snapshots.pt"

# Ожидаемые значения — из ТЗ §0/§0.1 (числа цитируются, не выводятся из самих данных).
EXP = {
    "pin_field_sha": "2a34a08fda3c32467db97dfb12a53ebea236f8163f6adba57771da71691104d4",
    "pin_field_pool_fp": "b786760ba3d93547",
    "pin_ret24_sha": "505b741598b0ae42f772f1a47a3c2e2cc534d84cd82d34ab690da6c1919168fd",
    "pin_ret24_fp": "06522118bae694d5",
    "T_d": [64, 64, 42, 64, 64, 64, 50, 64],
    "rowmin": 2,
    "field_rows": 460,
    "d_star": 161.85190737449375,
    "curve_dose_end": 161.85189819335938,
    "bridge_pub": 0.5999650210142136,
    "bridge_end": 0.9139889180660248,
    "knee_step": 84,
    "knee_dose": 100.24872589111328,
    "knee_bridge": 0.7395837604999542,
    "w_norm": 314.087890625,
    "n_curve": 1001,
    "n_ret": 24,
}
TOL_D = 1e-6
TOL_ANCHOR = 1e-12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def d_star_fp64(delta_w: torch.Tensor) -> float:
    """G1: ‖ΔW‖_F в float64 — суммы КВАДРАТОВ по строкам, затем math.fsum, затем sqrt."""
    if delta_w.dtype != torch.float16:
        raise SystemExit(f"G1: ожидался fp16-тензор пина, получен {delta_w.dtype}")
    w = delta_w.double()
    row_sq = (w * w).sum(dim=1)                      # (V,) fp64, внутри строки — torch (не fsum)
    return math.sqrt(math.fsum(row_sq.tolist()))     # fsum по V строкам


def token_lengths(texts: list[str]) -> list[int]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    return [len(tok(t, max_length=64, truncation=True)["input_ids"]) for t in texts]


def neq(got, want, tol=0.0):
    """Однородное сравнение: числа — с допуском, остальное — точно (без "float if isinstance" в условии)."""
    if isinstance(want, float):
        return got is None or abs(float(got) - want) > tol
    return got != want


def main() -> int:
    t0 = time.time()
    bad: list[str] = []
    res: dict = {"probe": "e16s_p0_pins", "revision": "r1", "tz": "docs/dynamic/TZ_E16s.md @ r16",
                 "not_an_experiment_run": True, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "skipped_steps": []}

    for p in (PIN_FIELD, PIN_RET24, FINAL_PT, CURVE_JSON, KNEE_PT, SNAPS_PT):
        if not p.exists():
            bad.append(f"absent/{p.relative_to(ROOT)}")

    # --- пины: sha256 + fp (G1b/G6b-входы, без модели) -------------------------------------------
    pins: dict = {}
    if not bad:
        pins["field"] = {"path": str(PIN_FIELD.relative_to(ROOT)), "sha256": sha256(PIN_FIELD)}
        pins["ret24"] = {"path": str(PIN_RET24.relative_to(ROOT)), "sha256": sha256(PIN_RET24)}
        if pins["field"]["sha256"] != EXP["pin_field_sha"]:
            bad.append("pin_field_sha")
        if pins["ret24"]["sha256"] != EXP["pin_ret24_sha"]:
            bad.append("pin_ret24_sha")
        jf = json.loads(PIN_FIELD.read_text(encoding="utf-8"))
        jr = json.loads(PIN_RET24.read_text(encoding="utf-8"))
        pins["field"]["pool_fp"] = jf.get("fp")
        pins["ret24"]["fp"] = jr.get("fp")
        if jf.get("fp") != EXP["pin_field_pool_fp"]:
            bad.append("pin_field_fp")
        if jr.get("fp") != EXP["pin_ret24_fp"]:
            bad.append("pin_ret24_fp")
        pins["field"]["n_texts"] = len(jf.get("texts") or [])
        pins["ret24"]["n_texts"] = len(jr.get("texts") or [])
        pins["ret24"]["declared_n"] = jr.get("n")
        if pins["field"]["n_texts"] != 8:
            bad.append(f"pin_field_texts={pins['field']['n_texts']} != 8")
        if pins["ret24"]["n_texts"] != EXP["n_ret"]:
            bad.append(f"pin_ret24_texts={pins['ret24']['n_texts']} != 24")
        if pins["ret24"]["declared_n"] != EXP["n_ret"]:
            bad.append(f"pin_ret24_declared_n={pins['ret24']['declared_n']} != 24")

        # --- G5-входы: T_d и число строк поля (токенизатор 0.8B) --------------------------------
        tl = token_lengths(jf["texts"])
        pins["field"]["T_d"] = tl
        pins["field"]["field_rows"] = sum(t - EXP["rowmin"] for t in tl)
        if tl != EXP["T_d"]:
            bad.append(f"T_d={tl} != {EXP['T_d']}")
        if pins["field"]["field_rows"] != EXP["field_rows"]:
            bad.append(f"field_rows={pins['field']['field_rows']} != {EXP['field_rows']}")
        rl = token_lengths(jr["texts"])
        pins["ret24"]["token_lengths_measured"] = rl
        pins["ret24"]["token_lengths_declared"] = jr.get("token_lengths")
        if jr.get("token_lengths") is not None and list(jr["token_lengths"]) != rl:
            bad.append("ret24_token_lengths_mismatch")
        if not all(4 <= x <= 11 for x in rl):
            bad.append(f"ret24_lengths_out_of_[4,11]: min={min(rl)} max={max(rl)}")
        # пересечение текстов retention и поля обязано быть пустым (ТЗ §0)
        inter = set(jr["texts"]) & set(jf["texts"])
        pins["ret24"]["overlap_with_field_texts"] = len(inter)
        if inter:
            bad.append(f"ret24_field_overlap={len(inter)}")
    res["pins"] = pins
    if bad:
        res["skipped_steps"].append("G1_dose/published_curve/snapshots (пины не прошли)")

    # --- G1: доза d* и якоря кривой ---------------------------------------------------------------
    if not bad:
        blob = torch.load(FINAL_PT, map_location="cpu", weights_only=False)
        dw = blob["delta_W"]
        cur = json.loads(CURVE_JSON.read_text(encoding="utf-8"))
        knee = torch.load(KNEE_PT, map_location="cpu", weights_only=False)
        snaps = torch.load(SNAPS_PT, map_location="cpu", weights_only=False)
        d = d_star_fp64(dw)
        d_torch64 = float(torch.linalg.vector_norm(dw.double()))
        d_torch32 = float(torch.linalg.vector_norm(dw.float()))
        g1 = {
            "shape": list(dw.shape),
            "dtype": str(dw.dtype),
            "d_star_fsum_fp64": d,
            "d_star_torch_fp64": d_torch64,
            "d_star_torch_fp32": d_torch32,
            "reduction": "sum(x**2, dim=1) fp64 -> math.fsum -> sqrt",
            "threads": torch.get_num_threads(),
            "abs_err_vs_tz": abs(d - EXP["d_star"]),
            "torch64_rel": abs(d_torch64 - d) / d,
            "torch32_rel": abs(d_torch32 - d) / d,
        }
        if list(dw.shape) != [248320, 1024]:
            bad.append(f"delta_W shape={list(dw.shape)}")
        if g1["abs_err_vs_tz"] > TOL_D:
            bad.append(f"d_star={d!r} отличается от ТЗ {EXP['d_star']!r} на {g1['abs_err_vs_tz']:.3e}")
        res["G1_dose"] = g1

        # опубликованная кривая: 1001 точка, якоря концов, W_norm
        curve = cur.get("curve") if isinstance(cur, dict) else None
        cur_info = {"n_points": len(curve) if curve else None,
                    "bridge_first": float(curve[0]["bridge"]) if curve else None,
                    "bridge_last": float(curve[-1]["bridge"]) if curve else None,
                    "dose_first": float(curve[0]["dose"]) if curve else None,
                    "dose_last": float(curve[-1]["dose"]) if curve else None,
                    "W_norm": float(cur["W_norm"]) if isinstance(cur, dict) and cur.get("W_norm") is not None else None,
                    "baseline_bridge": float(cur["baseline"]["bridge"]) if isinstance(cur, dict) else None}
        if cur_info["n_points"] != EXP["n_curve"]:
            bad.append(f"curve_n_points={cur_info['n_points']} != {EXP['n_curve']}")
        for key, want in (("bridge_first", EXP["bridge_pub"]), ("bridge_last", EXP["bridge_end"]),
                          ("dose_last", EXP["curve_dose_end"]), ("W_norm", EXP["w_norm"]),
                          ("baseline_bridge", EXP["bridge_pub"])):
            if neq(cur_info[key], want, TOL_ANCHOR):
                bad.append(f"curve_{key}={cur_info[key]!r} != {want!r}")
        res["published_curve"] = cur_info

        knee_info = {"knee_step": int(knee["knee_step"]), "knee_dose": float(knee["knee_dose"]),
                     "knee_bridge": float(knee["knee_bridge"])}
        for k, want in (("knee_step", EXP["knee_step"]), ("knee_dose", EXP["knee_dose"]),
                        ("knee_bridge", EXP["knee_bridge"])):
            if neq(knee_info[k], want, TOL_ANCHOR):
                bad.append(f"knee_{k}={knee_info[k]!r} != {want!r}")
        res["knee"] = knee_info

        ts = snaps.get("token_set")
        token_set = [int(x) for x in ts] if ts is not None else []
        snap_info = {"W_orig_shape": list(snaps["W_orig"].shape),
                     "W_orig_dtype": str(snaps["W_orig"].dtype),
                     "token_set_n": len(token_set),
                     "token_set_unique": len(set(token_set)),
                     "token_set_in_vocab": all(0 <= x < 248320 for x in token_set),
                     "n_snapshots": len(snaps.get("snapshots", [])),
                     "final_dose_fp32": (float(snaps["final_dose"]) if snaps.get("final_dose") is not None else None)}
        if snap_info["W_orig_shape"] != [256, 1024] or snap_info["W_orig_dtype"] != "torch.float16":
            bad.append(f"W_orig {snap_info['W_orig_shape']} {snap_info['W_orig_dtype']}")
        if snap_info["token_set_n"] != 256 or snap_info["token_set_unique"] != 256:
            bad.append(f"token_set n={snap_info['token_set_n']} unique={snap_info['token_set_unique']}")
        if not snap_info["token_set_in_vocab"]:
            bad.append("token_set_out_of_vocab")
        if neq(snap_info["final_dose_fp32"], EXP["curve_dose_end"], TOL_ANCHOR):
            bad.append(f"snapshots_final_dose={snap_info['final_dose_fp32']!r}")
        res["snapshots"] = snap_info

    res["gate"] = {"status": "PASS" if not bad else "FAIL", "bad": bad}
    res["gates_not_covered_here"] = ["G4_fused", "G4b_teacher", "G9_teacher", "G16_no_dense",
                                     "G16b_peak_loop", "G17_memory", "G18_uniform_valid", "G2/G2b/G3",
                                     "G7/G8/G10/G13/G14"]
    res["elapsed_s"] = round(time.time() - t0, 3)
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    dump_json_atomic(res, OUT)
    print(f"P0_PINS: {res['gate']['status']} {bad}")
    g1 = res.get("G1_dose")
    if g1 is None:
        print(f"d* : НЕ СЧИТАН (skipped_steps={res['skipped_steps']})")
    else:
        print(f"d* = {g1['d_star_fsum_fp64']!r} (abs_err {g1['abs_err_vs_tz']!r}, "
              f"torch64_rel {g1['torch64_rel']:.3g}, torch32_rel {g1['torch32_rel']:.3g})")
    print(f"T_d = {res.get('pins', {}).get('field', {}).get('T_d')}")
    print(f"artifact: {OUT}")
    print("E16S_P0_PINS_PROBE_DONE")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
