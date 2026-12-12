#!/usr/bin/env python3
"""SB4 r5 смок G-noise-real: exec точного фрагмента e16s_sb4_mlp.py на реальных данных.

Цель (чек-лист само-аудита п.2 — «exec точного фрагмента, не копия»):
- `l1_machine(hF, hQ, T_d)` и `g_noise_real(A_k[0], ...)` — импорт модуля
  `e16s_sb4_mlp` и вызовы с ТЕМИ ЖЕ аргументами, что в analyze (не копия кода);
- воспроизведение калибровки TZ (замеры 04.12, фолд 0):
  nl_base ≈ 0.000177, nl_inj ≈ 0.001413, Δnl ≈ 0.001236 (детерминизм: seed=0,
  fp32, фиксированные входные данные);
- оценка r5-гейта: Δnl ≥ max(0.25·var_inj_ratio, 0.0005) — до полного прогона.
Смок НЕ заменяет полный прогон и НЕ выдаёт вердикт SB4 (это фильтр «машина жива
и гейт достижим», правило 14: грязный ответ — фильтр вопроса, не число для доков).

Бюджет (замеры 04.12 r4-рана): L1-машина ~20 с + 2 фита × 60 эпох × 15.25 с/эпоху
≈ 30.5 мин → всего ~35 мин CPU.
Память (п.13): PEAK_GB = 4.0 (store 3.0G + h_F/h_Q[24] fp32 ~0.25G + Gram ~0.01G);
гейт avail > MIN_AVAIL_GB ДО загрузки, FATAL иначе.

Артефакт: results/E16s/sb4_r5_smoke_gnr.json (провенанс: script+sha, git_commit,
store_sha256, tz_sha256, started/finished, peak_rss_gb).
Trackio: exp130_sb4_r5_smoke_gnr_r1.
Маркер: SB4_R5_SMOKE_GNR_DONE — последняя строка stdout при rc=0.
Возврат: 0 ok / 3 crash (артефакт-заглушка на диске) / 4 нет стора.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import e16s_sb4_mlp as M  # noqa: E402  машина: вызываем её функции, не копируем
from artifact_io import dump_json_atomic  # noqa: E402

STORE = Path("/data/e16s_sb3a/sb3a_layers.pt")
OUT = ROOT / "results/E16s/sb4_r5_smoke_gnr.json"
MARKER = "SB4_R5_SMOKE_GNR_DONE"
TRACKIO_RUN = "exp130_sb4_r5_smoke_gnr_r1"

PEAK_GB = 4.0        # п.13: пик по формуле (store 3.0 + fp32-слои 0.25 + Gram 0.01)
MIN_AVAIL_GB = 6.0   # п.13: avail > MIN_AVAIL ДО загрузки (FATAL, не попытка)

# Калибровка TZ (замеры 04.12, фолд 0; docstring g_noise_real + §11 TZ_E16S_SB4.md)
CAL_BASE = 0.000177
CAL_INJ = 0.001413
CAL_DNL = 0.001236

_LOGF = None


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def mem_avail_gb() -> float:
    with open("/proc/meminfo", "r", encoding="ascii") as f:
        for ln in f:
            if ln.startswith("MemAvailable"):
                return int(ln.split()[1]) / 1024 ** 2


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def _artifact(started: str, status: str, results: dict | None,
              peak_rss: float, deviations: list[str]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        log(f"артефакт уже существует ({OUT}) — не перезаписываю")
        return
    payload = {
        "meta": {
            "experiment": "E16s SB4 r5 — смок G-noise-real (фолд 0, реальные данные)",
            "status": status, "verdict": None,
            "note": "смok — фильтр 'машина жива и r5-гейт достижим'; НЕ вердикт SB4",
            "started_at": started,
            "finished_at": datetime.now().isoformat(),
            "machine": "e16s_sb4_mlp (импорт, точный фрагмент)",
            "script": str(Path(__file__).relative_to(ROOT)),
            "script_sha": sha256_file(Path(__file__)),
            "git_commit": git_commit(),
            "store_sha256": sha256_file(STORE) if STORE.exists() else None,
            "tz_sha256": sha256_file(M.TZ),
            "trackio_run": TRACKIO_RUN,
            "deviations": deviations,
        },
        "memory": {"peak_est_gb": PEAK_GB, "min_avail_gate_gb": MIN_AVAIL_GB,
                   "peak_rss_gb": peak_rss},
        "calibration_TZ": {"nl_base": CAL_BASE, "nl_inj": CAL_INJ, "dnl": CAL_DNL,
                           "source": "замеры 04.12, фолд 0 (TZ_E16S_SB4.md §11 / docstring)"},
        "results": results,
    }
    dump_json_atomic(payload, OUT)
    log(f"артефакт: {OUT} (status={status})")


def main() -> int:
    global _LOGF
    torch.set_num_threads(M.TORCH_THREADS)
    started = datetime.now().isoformat()
    devs: list[str] = []

    # --- память (п.13): гейт ДО загрузки
    avail = mem_avail_gb()
    log(f"mem-gate: avail = {avail:.1f} ГБ (пик-оценка {PEAK_GB} ГБ, гейт > {MIN_AVAIL_GB} ГБ)")
    if avail <= MIN_AVAIL_GB:
        log(f"FATAL: avail {avail:.1f} ГБ ≤ {MIN_AVAIL_GB} ГБ — не запускаюсь (п.13)")
        _artifact(started, "crash", None, M.rss(), ["mem_gate"])
        return 3

    if not STORE.exists():
        log(f"нет стора: {STORE}")
        _artifact(started, "crash", None, M.rss(), ["no_store"])
        return 4

    cfg = M.cfg_extra()
    cfg["smoke"] = "gnr_fold0"
    tr = M.M.Trackio(TRACKIO_RUN, cfg)

    try:
        tr.stage("load_store")
        log("stage load_store")
        t0 = time.time()
        store = torch.load(STORE, map_location="cpu", weights_only=True)
        hF = store["h_F"][24].float()   # [30748, 1024] fp32 (как в analyze)
        hQ = store["h_Q"][24].float()
        T_d = [int(t) for t in store["T_d"]]
        del store
        log(f"store загружен: hF {tuple(hF.shape)} ({time.time() - t0:.1f} с, rss={M.rss():.1f} ГБ)")

        # --- L1-машина: тот же вызов, что в analyze (строка ~443)
        tr.stage("L1_machine")
        log("stage L1_machine")
        t0 = time.time()
        res, A_k, folds = M.l1_machine(hF, hQ, T_d)
        log(f"L1: λ* = {float(res['best']):g} ({time.time() - t0:.1f} с)")

        # --- G-noise-real r5: ТИХ ЖЕ вызов с теми же аргументами, что в analyze (строка ~505)
        tr.stage("G_noise_real")
        log("stage G_noise_real")
        f0 = folds[0]
        t0 = time.time()
        nr = M.g_noise_real(A_k[0], hF[f0["train"]], hQ[f0["train"]],
                            hF[f0["test"]], hQ[f0["test"]])
        t_gnr = time.time() - t0
        sse_base = float(nr["l2_fold0"][0])

        results = {
            "nl_base": float(nr["nl_base"]),
            "nl_injected": float(nr["nl_injected"]),
            "dnl": float(nr["dnl"]),
            "var_inj_ratio": float(nr["var_inj_ratio"]),
            "gate_thr": float(nr["gate_thr"]),
            "gate_ok": bool(nr["ok"]),
            "sigma": float(nr["sigma"]),
            "delta": float(nr["delta"]),
            "sse_base_fold0": sse_base,
            "t_gnr_s": round(t_gnr, 1),
            "lam_rel": float(res["best"]),
            "calibration_check": {
                "nl_base_abs_diff": abs(float(nr["nl_base"]) - CAL_BASE),
                "nl_inj_abs_diff": abs(float(nr["nl_injected"]) - CAL_INJ),
                "dnl_abs_diff": abs(float(nr["dnl"]) - CAL_DNL),
            },
        }
        log(f"G-noise-real r5: nl_base = {nr['nl_base']:.6f} (кал. {CAL_BASE}), "
            f"nl_inj = {nr['nl_injected']:.6f} (кал. {CAL_INJ}), "
            f"Δnl = {nr['dnl']:.6f} (кал. {CAL_DNL}); "
            f"var_inj_ratio = {nr['var_inj_ratio']:.5f}, gate_thr = {nr['gate_thr']:.6f} "
            f"→ ok={nr['ok']} ({t_gnr / 60:.1f} мин)")
        log(f"кал-проверка: |Δbase| = {results['calibration_check']['nl_base_abs_diff']:.2e}, "
            f"|Δinj| = {results['calibration_check']['nl_inj_abs_diff']:.2e}, "
            f"|Δnl| = {results['calibration_check']['dnl_abs_diff']:.2e}")
        tr.finish({"status": "ok", "dnl": results["dnl"], "gate_ok": results["gate_ok"]})
        _artifact(started, "ok", results, M.rss(), devs)
        log(MARKER)
        return 0
    except Exception:
        import traceback
        log("EXCEPTION:\n" + traceback.format_exc())
        tr.finish({"status": "crash"})
        _artifact(started, "crash", None, M.rss(), ["exception"])
        return 3


if __name__ == "__main__":
    sys.exit(main())
