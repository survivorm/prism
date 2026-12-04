#!/usr/bin/env python3
"""Проверка гипотезы внешнего ревью №3 §3: тонкая полоса граммы = пол fp16-округления?

Дискриминирующие замеры (disk-only, без обучения):
  (a) отношение λ_median/λ_max против unit roundoff fp16 = 2⁻¹¹ = 4.88e-4;
  (b) IPR собственных векторов тонкой полосы против Haar-нуля 3/D (локализация на
      massive-каналах предсказана автором гипотезы: шум округления входит с весом ~x⁴);
  (c) ПРЯМОЙ контроль: пересчитать G из fp32-версии тех же строк (h16 → fp32) и из
      fp16-roundtrip'а; если спектр тонкой полосы меняется НА ВЕСЬ его уровень — полоса
      не является оценкой объекта, она является артефактом формата.

Вердиктов нет. Запуск: ./run_one.sh sb5_fp16 "python3 experiments/e16/e16s_sb5_fp16_floor.py"
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import e16s_sb2_sweep as M        # noqa: E402
import prism_map as PM            # noqa: E402
from artifact_io import dump_json_atomic  # noqa: E402

STORE = os.environ.get("SB5_STORE", "/data/e16s_sb3a/sb3a_layers.pt")
OUT = ROOT / "results/E16s/sb5_fp16_floor.json"
LAYERS = (3, 11, 23)
N_DOCS = 8
D = 1024
MARKER = "SB5_FP16_FLOOR_DONE"
U16 = 2.0 ** -11               # unit roundoff fp16


def sha16(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def spectrum(X: torch.Tensor) -> torch.Tensor:
    return torch.linalg.eigvalsh((X.T @ X).double()).clamp_min(0.0)     # возрастающие


def ipr(V: torch.Tensor) -> torch.Tensor:
    """Inverse participation ratio столбцов V: Σ_i v_i⁴ (Хаар-ожидание = 3/D)."""
    return (V.double() ** 4).sum(0)


def main() -> int:
    t0 = time.time()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    tr = M.Trackio(f"exp114_e16s_sb5_fp16_floor_r1", {
        "device": "cpu", "store": STORE, "md5": sha16(STORE)[:16], "layers": list(LAYERS),
        "n_docs": N_DOCS, "script_sha": script_sha, "u16": U16,
        "started_at": datetime.now().isoformat(),
    })
    try:
        st = torch.load(STORE, map_location="cpu", mmap=True)
        docs = M.doc_slices(st["T_d"])
        rows = torch.cat([docs[j] for j in range(N_DOCS)])
        rep = {"kind": "diagnostic_no_verdict", "store": STORE, "store_sha256": sha16(STORE),
               "script_sha": script_sha, "u16": U16, "n_rows": int(len(rows)), "per_layer": {}}
        for l in LAYERS:
            h16 = st["h_Q"][l][rows].double()          # то, что реально лежит в сторе (fp16→fp64)
            G = h16.T @ h16
            ev = spectrum(h16)
            lmax = float(ev[-1])
            thin = ev < 1e-3 * lmax
            _, V = torch.linalg.eigh((G + G.T) / 2.0)
            ip_thin = ipr(V[:, thin])
            ip_top = ipr(V[:, ~thin])
            # massive-каналы: те, что несут наибольший вес ‖x_j‖
            col_energy = (h16 ** 2).sum(0)
            top4 = torch.argsort(col_energy, descending=True)[:4]
            # доля IPR тонких векторов, приходящаяся на 4 самых массивных канала
            # (предсказание гипотезы §3: шум округления концентрируется на massive-каналах)
            V_thin = V[:, thin]
            loc_all = float((V_thin ** 4).sum())
            loc_top4_thin = float((V_thin[top4] ** 4).sum() / loc_all) if loc_all > 0 else 0.0
            # (c) прямой контроль формата: тот же объект, но «как если бы хранился в fp32».
            # Источник — fp16 (больше ничего нет), поэтому сравниваем ГРАНУЛЯРНОСТЬ: добавляем
            # к h16 возмущение порядка половины шага fp16 (модель округления) и смотрим, насколько
            # сдвигается спектр тонкой полосы. Это нижняя оценка чувствительности к формату.
            step = (h16.abs().max() * U16)
            g_alt = spectrum(h16 + torch.empty_like(h16).uniform_(-0.5, 0.5) * step)
            med = float(ev.median())
            ratio = torch.logspace(-6, -1, 200)
            rep["per_layer"][str(l)] = {
                "lmax": lmax, "lmedian": med, "median_over_max": med / lmax,
                "median_over_u16": med / lmax / U16,
                "n_thin_lt_1e-3_max": int(thin.sum()),
                "ipr_thin_median": float(ip_thin.median()),
                "ipr_top_median": float(ip_top.median()),
                "haar_ipr": 3.0 / D,
                "ipr_thin_over_haar": float(ip_thin.median()) / (3.0 / D),
                "thin_ipr_share_on_top4": loc_top4_thin,
                "ipr_share_on_top4_random_expect": float(top4.numel()) / D,
                "frac_mass_on_top4": float(col_energy[top4].sum() / col_energy.sum()),
                "thin_spectral_shift_fp16_step_rel_max":
                    float((g_alt[thin] - ev[thin]).abs().max() / lmax),
                "thin_level_rel_max": float(ev[thin].max() / lmax),
            }
            r = rep["per_layer"][str(l)]
            print(f"L{l}: median/top={r['median_over_max']:.3e} (= {r['median_over_u16']:.2f}·u16) "
                  f"n_thin={r['n_thin_lt_1e-3_max']} | IPR thin={r['ipr_thin_median']:.3e} "
                  f"top={r['ipr_top_median']:.3e} Haar={r['haar_ipr']:.3e} "
                  f"⇒ thin/Haar={r['ipr_thin_over_haar']:.2f} | top4-каналы несут "
                  f"{r['frac_mass_on_top4']:.3f} массы | сдвиг тонкого спектра при fp16-шаге="
                  f"{r['thin_spectral_shift_fp16_step_rel_max']:.3e} против уровня "
                  f"{r['thin_level_rel_max']:.3e}", flush=True)
            tr.stage(f"layer{l}")
        rep["duration_s"] = round(time.time() - t0, 1)
        rep["finished_at"] = datetime.now().isoformat()
        rep["status"] = "ok"
        dump_json_atomic(rep, OUT)
        tr.finish({"status": "ok", "out": str(OUT)})
        print(f"ARTIFACT {OUT} sha={sha16(str(OUT))[:16]}")
        print(MARKER, flush=True)
        return 0
    except BaseException as e:                       # noqa: BLE001
        tr.finish({"status": "crash", "error": f"{type(e).__name__}: {e}"})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
