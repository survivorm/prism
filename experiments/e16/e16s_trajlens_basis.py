#!/usr/bin/env python
"""E16s SB8 TRAJLENS — строитель «базисов» для поиска линзы (offline, БЕЗ загрузки модели).

Зачем (проверено числами, docs/E16_metric_review.md + мой замер 15.12):
  1. ‖h‖ растёт с 1.79 (L4) до 9.84 (L23), и сырые евклидовы меры измеряют в первую очередь
     длину вектора: mmd_lin(Q8/Q4) = 12.5/61.1 на сырых против 0.0079/0.053 на сфере. Перед
     каждым блоком и перед lm_head модель применяет RMSNorm, т.е. норму itself уничтожает →
     офлайн-линзе нужны веса нормировки, чтобы видеть «то же, что видит модель».
  2. Мотив «есть ядро у lm_head ⇒ слепота к null-space» ПРОВЕРЕН И ОПРОВЕРГНУТ: W_U (248320×1024,
     tied к embed_tokens) имеет ранг 1024/1024, σ_min/σ_max = 2.4e−2 → ядра нет. Топ-128
     направлений несут 38.7 % энергии ‖W‖² — это законная УПОРЯДОЧИВАЮЩАЯ линза (какие
     направления сильнее всего конвертируются в логиты), но не «лекарь от слепоты».

Ничего не пересобирается: читаем safetensors напрямую (модель не грузится), поэтому файл можно
строить и ПОСЛЕ прогона генерации.

Выход: /data/tlj_bundles/tlj_basis.npz
  w_u_vh      (128, 1024) float32  правые сингулярные векторы W_U (топ-k, torch.svd_lowrank)
  w_u_sv      (128,)      float32  сингулярные числа (для энергии/весов направлений)
  final_norm  (1024,)     float32  model.language_model.norm.weight
  in_ln_{L}   (1024,)     float32  input_layernorm.weight перед слоем L (для L в LAYERS)
  post_ln_{L} (1024,)     float32  post_attention_layernorm.weight слоя L
  + метаданные (sha скрипта, пути, энергии).

МАРКЕР: TRAJLENS_BASIS_DONE последней строкой вывода.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.isdir(os.path.join(ROOT, "tools")):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

CKPT = "/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors"
PREFIX = "model.language_model."
EMBED_KEY = PREFIX + "embed_tokens.weight"
FINAL_NORM = PREFIX + "norm.weight"
LAYERS = (4, 8, 12, 18, 23)
K_SVD = 128
OUT_NPZ = "/data/tlj_bundles/tlj_basis.npz"
ART = os.path.join(ROOT, "results", "E16s", "sb8_trajlens_basis.json")
T0 = time.time()
PEAK_GB = 3.0          # W_U float32 1.02 ГБ + Q (248320×~160) 0.16 ГБ + мелочь низкого ранга


def _log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0 / 1024.0
    raise RuntimeError("MemAvailable не найден")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=K_SVD)
    a = ap.parse_args()
    import torch
    from safetensors import safe_open

    av = avail_gb()
    assert av > PEAK_GB + 2.0, f"avail={av:.1f}G мало для пика ~{PEAK_GB:.1f}G"
    _log(f"avail={av:.1f}G, ckpt={os.path.basename(CKPT)}")

    need_norm = [FINAL_NORM]
    for L in LAYERS:
        need_norm += [f"{PREFIX}layers.{L}.input_layernorm.weight",
                      f"{PREFIX}layers.{L}.post_attention_layernorm.weight"]
    norms = {}
    with safe_open(CKPT, framework="pt") as f:
        keys = set(f.keys())
        for k in need_norm:
            assert k in keys, f"нет ключа {k} — имена ключей чекпойнта изменились"
            norms[k] = f.get_tensor(k).float()
        # W_U читаем последней: в float32 это 1.02 ГБ, держать её одновременно с нормами можно,
        # но порядок «сначала мелочь, потом крупный блок» держит пик предсказуемым
        W = f.get_tensor(EMBED_KEY).float()
    assert W.shape[1] == 1024, W.shape
    _log(f"W_U {tuple(W.shape)} float32 = {W.numel() * 4 / 1e9:.2f}G; svd_lowrank q={a.k}")

    # torch.svd_lowrank: случайное подпространство → детерминизм только с фиксированным seed
    torch.manual_seed(20261215)
    q = min(a.k + 32, W.shape[1])
    U, S, Vh = torch.svd_lowrank(W, q=q)          # Vh: (d, q) — ПРАВЫЕ векторы
    vh = Vh[:, :a.k].T.contiguous().float().numpy()
    sv = S[:a.k].numpy()
    # известная проверка: ‖W − U S Vhᵗ‖ на подвыборке строк обязан быть мал относительно ‖W‖
    idx = torch.randperm(W.shape[0])[:4000]
    rec = (W[idx] - (U[idx] * S) @ Vh.T)
    rel_recon = float(rec.norm() / W[idx].norm())
    tot_energy = float((S ** 2).sum()) / max(float((W ** 2).sum()), 1e-30)
    _log(f"recon_rel(подвыборка 4000 строк)={rel_recon:.4f} доля энергии топ-{a.k} (оценка)={tot_energy:.4f}")
    assert rel_recon < 0.35, f"SVD низкого ранга плохо восстанавливает W_U: rel={rel_recon:.3f}"

    out = {"w_u_vh": vh, "w_u_sv": sv, "final_norm": norms[FINAL_NORM].numpy()}
    for L in LAYERS:
        out[f"in_ln_{L}"] = norms[f"{PREFIX}layers.{L}.input_layernorm.weight"].float().numpy()
        out[f"post_ln_{L}"] = norms[f"{PREFIX}layers.{L}.post_attention_layernorm.weight"].float().numpy()
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    np.savez_compressed(OUT_NPZ, **out)

    art = {"kind": "sb8_trajlens_basis", "ckpt": CKPT, "embed_key": EMBED_KEY,
           "k": a.k, "layers": list(LAYERS),
           "rank_check_note": ("ядро W_U отсутствует: ранг 1024/1024, σ_min/σ_max=2.44e-2 "
                              "(замер Gram-собstw. 15.12) ⇒ тезис 'слепота к null-space' ОПРОВЕРГНУТ; "
                              "топ-k используется как упорядочивающая линза"),
           "recon_rel_subsample": rel_recon, "topk_energy_share_estimate": tot_energy,
           "keys": sorted(out.keys()), "out_npz": OUT_NPZ,
           "npz_sha256": sha256_file(OUT_NPZ), "npz_bytes": os.path.getsize(OUT_NPZ),
           "script_sha": sha256_file(os.path.abspath(__file__)),
           "peak_avail_gb": round(av, 2)}
    dump_json_atomic(art, ART)
    _log(f"npz {OUT_NPZ} ({art['npz_bytes'] / 1e6:.1f} MB), artifact {ART}")
    print("TRAJLENS_BASIS_DONE")


if __name__ == "__main__":
    main()
