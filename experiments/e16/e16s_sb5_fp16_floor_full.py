#!/usr/bin/env python3
"""§3 REVIEW_3 на ПОЛНОМ n (не 8 доках): отношение медианы и сдвиг от fp16-шума.

Два числа, которые решают спор:
  (1) λ_median/λ_max на полном n — сравнение с unit roundoff fp16 = 4.88e-4 (таблица ревьюера);
  (2) сдвиг тонкого спектра при добавлении к h шума АМПЛИТУДОЙ ВЕСЬ шаг fp16 (консервативная
      верхняя оценка ошибки округления) против уровня тонкой полосы. Если сдвиг ≪ уровня —
      тонкая полоса не может быть порождена форматом (контраргумент к «по Вейлю O(1)»:
      Вейль даёт ‖δG‖ ≤ (ошибка в G), а не равенство; считается ‖δG‖, а не предполагается).
"""
import hashlib, os, sys, time
from datetime import datetime
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "tools"))
import e16s_sb2_sweep as M
import prism_map as PM
from artifact_io import dump_json_atomic
STORE = os.environ.get("SB5_STORE", "/data/e16s_sb3a/sb3a_layers.pt")
OUT = ROOT / "results/E16s/sb5_fp16_floor_full.json"
U16 = 2.0 ** -11
rows_all = None
st = torch.load(STORE, map_location="cpu", mmap=True)
tr = M.Trackio("exp115_e16s_sb5_fp16_floor_full_r1", {"store": STORE, "u16": U16,
        "started_at": datetime.now().isoformat(), "n_rows": int(st["h_F"].shape[1])})
rep = {"kind": "diagnostic_no_verdict", "store": STORE, "u16": U16, "n_rows": int(st["h_F"].shape[1]),
       "per_layer": {}}
try:
    for l in (3, 11, 23):
        t0 = time.time()
        h = st["h_Q"][l].double()                    # ВСЕ строки, как в сторе (fp16→fp64)
        ev = torch.linalg.eigvalsh((h.T @ h)).clamp_min(0.0)
        lmax = float(ev[-1]); med = float(ev.median())
        thin = ev < 1e-3 * lmax
        # консервативный контроль формата: |δh| ≤ 0.5·max|h|·u16 на каждой компоненте
        amp = 0.5 * float(h.abs().max()) * U16
        h2 = h + torch.empty_like(h).uniform_(-1.0, 1.0) * amp
        ev2 = torch.linalg.eigvalsh((h2.T @ h2)).clamp_min(0.0)
        shift = float((ev2 - ev).abs().max())
        shift_thin = float((ev2[thin] - ev[thin]).abs().max())
        rep["per_layer"][str(l)] = {
            "lmax": lmax, "lmedian": med, "median_over_max": med / lmax,
            "median_over_u16": med / lmax / U16, "n_thin": int(thin.sum()),
            "thin_level_over_max": float(ev[thin].max() / lmax),
            "weyl_bound_shift_over_max": shift / lmax,
            "thin_shift_over_max": shift_thin / lmax,
            "ratio_thin_shift_to_level": shift_thin / max(float(ev[thin].max()), 1e-300),
        }
        r = rep["per_layer"][str(l)]
        print(f"L{l}: median/top={r['median_over_max']:.3e} (= {r['median_over_u16']:.2f}·u16) "
              f"n_thin={r['n_thin']} уровень_тонких/top={r['thin_level_over_max']:.3e} | "
              f"макс.сдвиг спектра от fp16-шумa/top={r['weyl_bound_shift_over_max']:.3e} "
              f"(тонкие: {r['thin_shift_over_max']:.3e}) ⇒ сдвиг/уровень="
              f"{r['ratio_thin_shift_to_level']:.3e} ({time.time()-t0:.0f}s)", flush=True)
        tr.stage(f"layer{l}")
    rep["status"] = "ok"; rep["finished_at"] = datetime.now().isoformat()
    dump_json_atomic(rep, OUT); tr.finish({"status": "ok", "out": str(OUT)})
    print("ARTIFACT", OUT); print("FP16_FLOOR_FULL_DONE", flush=True)
except BaseException as e:
    tr.finish({"status": "crash", "error": f"{type(e).__name__}: {e}"}); raise
