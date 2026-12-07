#!/usr/bin/env python3
"""TB2 (TZ_E16S_SB6 §6): чего стоит держать ПОЛНЫЕ [T,V]-логиты вместо редьюса.

Только механика: байт/позиция, реальный поток записи/чтения на целевом `/data`, цена float32
деquantизации в RAM. Никаких форвардов и никаких научных чисел.

История ревизий (почему r4):
  r1 — не запустился (запустил скрипт раньше, чем написал его; RUN_RC=127);
  r2 — считал по константам из головы: V=262144 и «медиана T=484, 1082 дока». Артефакты говорят:
       модель `/data/Qwen/Qwen3.5-0.8B` (V=248320), единица наблюдения — срез ≤64 токена
       (cap=64, 30748/512 = 60.05 поз/док). Плюс отношение «редьюс меньше логитов» делило
       байты-на-позицию на байты-на-токен (занижение ровно в T);
  r3 — KeyError: 'vocab_size' (у этой модели конфиг вложенный);
  r4 — константы читаются из первоисточников с assert, артефакт и trackio — через `sb6_track`
       (G7: sha обязан быть восстановим).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sb6_track import Trackio, provenance, rel, write_artifact  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
TARGET_DIR = "/data/e16s_sb5_kaggle2"          # та самая целевая площадка дампов
MODEL = "/data/Qwen/Qwen3.5-0.8B"              # инструмент линии (TZ §7)
MANIFEST = "/data/e16s_sb3a/sb3a_layers_manifest.json"
CHUNK_POSITIONS = 2000                          # размер пробы для замера потока
CORPORA = (512, 4096, 14645)                    # существующий стор / ×8 / полный план
REV = "r4"
RUN_NAME = "exp116_sb6_tb2_logit_price_" + REV


def vocab_and_layers(model_dir: str):
    """V и число блоков из config.json. У Qwen3.5-0.8B vocab_size лежит НЕ в корне — поэтому
    читаем оба варианта и требуем, чтобы найденное было правдоподобным (assert, а не `.get`)."""
    cfg = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
    v = cfg.get("vocab_size")
    if v is None:
        v = (cfg.get("text_config") or {}).get("vocab_size")
    n = cfg.get("num_hidden_layers")
    if n is None:
        n = (cfg.get("text_config") or {}).get("num_hidden_layers")
    assert isinstance(v, int) and 10_000 < v < 1_000_000, "vocab_size не найден/подозрительный: %r" % v
    assert isinstance(n, int) and 1 <= n <= 200, "num_hidden_layers: %r" % n
    return int(v), int(n)


def rss_mb() -> float:
    with open("/proc/self/statm", encoding="ascii") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20


def main() -> int:
    prov = provenance(os.path.abspath(__file__))
    V, n_layers = vocab_and_layers(MODEL)

    man = json.load(open(MANIFEST, encoding="utf-8"))
    assert man.get("status") == "ok", "манифест стора не ok: %r" % man.get("status")
    assert man.get("model") == MODEL, "манифест стора про другую модель: %r" % man.get("model")
    n_docs_store, n_pos_store, cap = int(man["n_docs"]), int(man["n_pos"]), int(man["cap"])
    pos_per_doc = n_pos_store / n_docs_store

    out = {
        "model": MODEL, "vocab_size": V, "num_hidden_layers": n_layers,
        "store_manifest": rel(MANIFEST) if MANIFEST.startswith(REPO) else MANIFEST,
        "store_manifest_sha256": None, "store_n_docs": n_docs_store, "store_n_pos": n_pos_store,
        "cap": cap, "positions_per_doc": round(pos_per_doc, 3),
        "positions_per_doc_source": "n_pos/n_docs из %s" % os.path.basename(MANIFEST),
        "chunk_positions": CHUNK_POSITIONS,
    }
    tk = Trackio(RUN_NAME, {"device": "cpu", "model": MODEL, "revision": REV,
                            "log": "logs/E16s/%s.log" % RUN_NAME, "seed": 0,
                            "target_dir": TARGET_DIR, **prov})
    try:
        tk.stage("probe_generate")
        blk = np.random.default_rng(0).integers(0, 65536,
                                                size=(CHUNK_POSITIONS // 4, V),
                                                dtype=np.uint16)
        payload = np.tile(blk, (4, 1))          # без second-copy на весь блок
        payload_gb = payload.nbytes / 1024 ** 3
        out["probe_payload_GB"] = round(payload_gb, 3)
        out["disk_free_GB_before"] = round(os.statvfs(TARGET_DIR).f_bavail
                                           * os.statvfs(TARGET_DIR).f_frsize / 1024 ** 3, 1)

        tk.stage("probe_write")
        path = os.path.join(TARGET_DIR, "_tb2_probe.bin")
        r0 = rss_mb()
        t0 = time.time()
        payload.tofile(path)                    # without tobytes(): не удваивает RSS
        with open(path, "rb") as f:
            f.flush()
            os.fsync(f.fileno())
        dt_w = time.time() - t0
        out["write_GB_s"] = round(payload_gb / dt_w, 2)
        out["write_seconds"] = round(dt_w, 2)

        tk.stage("probe_read")
        t0 = time.time()
        raw = np.fromfile(path, dtype=np.uint16).reshape(CHUNK_POSITIONS, V)
        out["read_raw_GB_s"] = round(payload_gb / (time.time() - t0), 2)

        tk.stage("probe_float32")
        t0 = time.time()
        f32 = raw.astype(np.float32)            # то, что реально нужно readout-измерениям
        out["to_float32_s"] = round(time.time() - t0, 2)
        out["RSS_delta_MB_f32_block"] = round(rss_mb() - r0, 1)
        out["RSS_MB_per_1k_positions_f32"] = round(out["RSS_delta_MB_f32_block"]
                                                   / CHUNK_POSITIONS * 1000, 1)
        del f32, raw, payload, blk
        os.remove(path)
        out["disk_free_GB_after_cleanup"] = round(os.statvfs(TARGET_DIR).f_bavail
                                                  * os.statvfs(TARGET_DIR).f_frsize / 1024 ** 3, 1)

        tk.stage("scale")
        per_pos = 2 * V                          # bf16 логиты на позицию
        red_per_pos = 4 + 5 * (4 + 2)            # teacher-forced logp + top-5 (id f32, logit bf16)
        out["logit_bytes_per_position_MB"] = round(per_pos / 1024 ** 2, 3)
        out["logit_MB_per_doc"] = round(per_pos * pos_per_doc / 1024 ** 2, 1)
        for n in CORPORA:
            gb1 = per_pos * n * pos_per_doc / 1024 ** 3
            out["logit_GB_%d_docs_1_slice" % n] = round(gb1, 1)
            out["logit_GB_%d_docs_25_slices" % n] = round(n_layers * gb1 + gb1, 1)
            out["write_min_%d_docs_1_slice" % n] = round(
                gb1 / max(out["write_GB_s"], 1e-9) / 60, 2)
        out["reduced_bytes_per_doc"] = int(red_per_pos * pos_per_doc)
        out["reduced_GB_512_docs_25_slices"] = round(
            (n_layers + 1) * red_per_pos * pos_per_doc * n_docs_store / 1024 ** 3, 4)
        # СРАВНИВАЕМ ОДНО С ТЕМ ЖЕ: байт на документ целиком (r2 делил на позицию/токен).
        out["reduced_vs_logits_ratio_per_doc"] = round(red_per_pos / per_pos, 10)
        out["reduced_is_N_times_smaller"] = round(per_pos / red_per_pos, 1)
        out["free_GB_at_launch"] = round(float(subprocess.run(
            ["free", "-g"], capture_output=True, text=True).stdout.split("\n")[1].split()[6]), 1)
        out["verdict"] = {
            "full_logits_on_disk_feasible_512_docs": bool(
                out["logit_GB_512_docs_25_slices"] <= out["disk_free_GB_before"]),
            "reduced_form_always_feasible": bool(out["reduced_GB_512_docs_25_slices"] < 1),
            "note": "полные логиты живут только как стриминговый редьюс внутри цикла форварда",
        }

        tk.stage("artifact")
        art = write_artifact({"metrics": out}, "results/E16s/%s.json" % RUN_NAME, meta=prov)
        print("TB2_LOGIT_PRICE " + json.dumps(out, sort_keys=True))
        ok = (out["disk_free_GB_after_cleanup"] >= out["disk_free_GB_before"] - 1
              and V > 0 and pos_per_doc > 0)
        print("TB2_ARTIFACT %s" % art)
        tk.finish({"ok": bool(ok), "artifact": art})
        print("TB2_DONE ok=%s V=%d pos_per_doc=%.2f" % (ok, V, pos_per_doc))
        return 0 if ok else 1
    except Exception:
        tk.finish(status="crash")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
