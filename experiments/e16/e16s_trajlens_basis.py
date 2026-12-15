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
import math
import os
import subprocess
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
    _log(f"W_U {tuple(W.shape)} float32 = {W.numel() * 4 / 1e9:.2f}G; базис = точная эйгенова "
         f"декомпозиция Грамма WᵗW (k={a.k})")

    # БАЗИС БЕЗ РАНДОМАЙЗА. Прежняя сборка звала torch.svd_lowrank: (а) это рандомизированный
    # алгоритм (воспроизводимость только при фиксированном seed, а при q=k+32 и медленном
    # спектре ещё и приближённый: ЗАМЕР 15.12 — усечённая проекция рассогласована с полной
    # оценкой на 1.73e-01); (б) точная цена той же задачи — Грамм 1024×1024, ~260 GFLOP.
    # Поэтому G = WᵗW накапливается чанками в float64, а дальше eigh: детерминировано и точно.
    # Оговорки (внешнее ревью Q4): (1) «детерминировано» = machine-local — знаки собственных
    # векторов есть конвенция LAPACK и могут отличаться между версиями/платформами (для линзы-
    # проекции знак неважен, побитовое сравнение векторов между машинами — нет); (2) чанк
    # blk.T@blk считается в float32, в float64 лишь НАКАПЛИВАЕТСЯ, т.е. на элемент G теряется
    # ~eps_f32·sqrt(CH) ≈ 1e-5 относительных; влияние на подпространство топ-k порядка
    # 1e-5·(λ/зазор) — для линзы пренебрежимо, но «G в float64» писать нельзя.
    # ПИК ПАМЯТИ: W (float32) 1.02 GB + чанк 8192×1024 (32 MB) + G/собstvenные 8 MB ⇒ ~1.2 GB.
    CH = 8192
    G = torch.zeros(1024, 1024, dtype=torch.float64)
    for lo in range(0, W.shape[0], CH):
        blk = W[lo:lo + CH]
        G += (blk.T @ blk).double()
    asym = float((G - G.T).abs().max() / max(G.abs().max(), 1e-30))
    G = 0.5 * (G + G.T)
    lam, V = torch.linalg.eigh(G)                  # возрастает
    lam = torch.clamp(lam.flip(0), min=0.0)        # убывает
    V = V.flip(1).double()
    assert bool(torch.all(lam[:-1] >= lam[1:])), "ВРАМКА: собственные числа не упорядочены"
    assert asym < 1e-6, f"ВРАМКА: Грамм не симметричен, относительная асимметрия={asym:.2e}"
    vh = V[:, :a.k].T.contiguous().float().numpy()
    sv = lam[:a.k].sqrt().float().numpy()

    # ГЕЙТЫ ИЗВЕСТНОГО ОТВЕТА (п.11d) — ТОЛЬКО тождества, не свойства модели:
    #  (а) VᵗV = I на выбранных векторах;
    #  (б) аналитический остаток: ‖G − V_k Λ_k V_kᵗ‖²_F обязан равняться Σ_{i>k} λ_i²;
    #  (в) порядок λ по убыванию и λ ≥ 0 (проверены выше).
    Vsel, Lsel = V[:, :a.k], lam[:a.k]
    orth = float((Vsel.T @ Vsel - torch.eye(a.k, dtype=torch.float64)).abs().max())
    resid = G - (Vsel * Lsel) @ Vsel.T
    fro_resid2 = float((resid ** 2).sum())
    fro_tail2 = float((lam[a.k:] ** 2).sum())
    consist = abs(fro_resid2 - fro_tail2) / max(fro_tail2, 1e-30)
    assert orth < 1e-8, f"ВРАМКА: правые векторы не ортонормальны, max|VᵗV−I|={orth:.2e}"
    assert consist < 1e-10, f"ВРАМКА: остаток Грамма не равен хвосту λ, отн.расхождение={consist:.2e}"

    # ГЕЙТ ПРЕМИССЫ (закрытие P1 внешнего ревью METRICS_MACHINE_REVIEW_R1 Q4): два гейта выше
    # верны для ЛЮБОГО симметричного G, т.е. они ничего не говорят о том, что накопленное G
    # вообще равно WᵗW — баг чанкового цикла (пропущенный/задвоенный кусок строк, неверный срез,
    # чужой ключ) прошёл бы их молча. Независимые проверки, без повторения того же цикла:
    #  (г) след: tr(G) обязан равняться Σ_i ‖w_i‖², накопленному другим путём (поэлементное
    #      возведение в квадрат и сумма по строкам, без матричного произведения). Ловит пропуск
    #      и задвоение строк, потому что это ОДНА сумма по всем 248320 строкам;
    #  (д) подблок G[:64,:64] против ОДНОГО матричного произведения по всем строкам без чанков
    #      (срез (248320,64) float32 = 63 МБ, даблится ТОЛЬКО срез — п.13b). Порядок сложения
    #      другой, метод другой: совпадение значит, что разбиение на чанки не исказило G.
    tr_row = 0.0
    for lo in range(0, W.shape[0], CH):
        tr_row += float((W[lo:lo + CH].double() ** 2).sum())
    tr_gram = float(torch.diagonal(G).sum())
    tr_rel = abs(tr_row - tr_gram) / max(tr_row, 1e-30)
    W64 = W[:, :64].double()                      # 127 МБ, НЕ весь W
    G64_ind = W64.T @ W64
    g64_rel = float((G64_ind - G[:64, :64]).abs().max() / G64_ind.abs().max())
    del W64, G64_ind
    # ДОПУСК ВЫВОДИТСЯ, а не назначается «на веру» (моя же ошибка п.11d в чистом виде:
    # первая версия гейта требовала 1e-10 и упала на 2.09e-07 ПРАВИЛЬНОЙ кодом — шум идёт от
    # того, что blk.T@blk считается в float32: eps_f32·sqrt(CH) = 1.19e-7·90.5 ≈ 1.1e-5 на
    # элемент, в агрегате по 1024 слагаемым получаем ~1e-7). Чувствительность гейта при этом
    # остаётся: пропуск ОДНОГО чанка дал бы относительную ошибку CH/n_rows =
    # 8192/248320 = 3.3e-2, т.е. в ~3000 раз больше допуска.
    TOL_RND = 1e-5
    assert tr_rel < TOL_RND, f"ВРАМКА: tr(G)≠Σ‖w_i‖², отн.расхождение={tr_rel:.2e} > {TOL_RND:.0e}"
    assert g64_rel < TOL_RND, f"ВРАМКА: чанковое G[:64,:64] не совпало с поблочным, {g64_rel:.2e}"
    # ПОЗИТИВНЫЙ КОНТРОЛЛ нетождественности (п.11d): гейт не пустой, если ловит Designed--case.
    # Ровно один чанк убирается из G — обе проверки обязаны подскочить на порядок выше допуска.
    lo_mid = (W.shape[0] // 2) // CH * CH
    blk_m = W[lo_mid:lo_mid + CH]
    G_m = G - (blk_m.T @ blk_m).double()
    tr_m = abs(tr_row - float(torch.diagonal(G_m).sum())) / max(tr_row, 1e-30)
    W64m = W[:, :64].double()
    g64_m = float((W64m.T @ W64m - G_m[:64, :64]).abs().max()
                  / (W64m.T @ W64m).abs().max())
    del W64m
    assert tr_m > 100 * TOL_RND and g64_m > 100 * TOL_RND, (
        f"ВРАМКА: гейт premises пуст — пропуск чанка дал tr={tr_m:.2e}, G64={g64_m:.2e}")

    # СВОЙСТВО МОДЕЛИ (измеряется, а не гейтится). Порог rel_recon < 0.35 был ошибкой п.11d
    # (ожидание про мир вместо тождества). Теперь величина считается ТОЧНО, без подвыборки:
    # для лучшего приближения ранга k относительная невязка по Фробениусу =
    # sqrt(Σ_{i>k}λ_i / Σλ_i). Контроль канала: рандомизированная оценка давала 0.7778 при
    # доле энергии 0.3950, точная формула обязана дать sqrt(1−0.395)=0.7778 — сходятся.
    tot = float(lam.sum())
    tot_energy = float(lam[:a.k].sum()) / max(tot, 1e-30)
    rel_recon = float(math.sqrt(max(1.0 - tot_energy, 0.0)))
    _log(f"тождества: max|VᵗV−I|={orth:.2e}  невязка-остаток vs хвост λ: {consist:.2e}  "
         f"премисса G=WᵗW: tr-отн.={tr_rel:.2e}  G[:64,:64]-отн.={g64_rel:.2e}  порядок λ ok")
    _log(f"ТОЧНО: доля энергии топ-{a.k} = {tot_energy:.4f}  rel_невязка_Фробениуса = {rel_recon:.4f} "
         f"(сверка с прежней выборочной оценкой 0.7778/0.3950)")
    if tot_energy < 0.6:
        _log(f"ПАМЯТКА: топ-{a.k} держит лишь {100*tot_energy:.1f}% энергии W_U — "
             f"wu_*-линза читаётся как 'проекция на доминирующее подпространство', не как 'пространство логитов'")

    out = {"w_u_vh": vh, "w_u_sv": sv, "final_norm": norms[FINAL_NORM].numpy()}
    for L in LAYERS:
        out[f"in_ln_{L}"] = norms[f"{PREFIX}layers.{L}.input_layernorm.weight"].float().numpy()
        out[f"post_ln_{L}"] = norms[f"{PREFIX}layers.{L}.post_attention_layernorm.weight"].float().numpy()
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    np.savez_compressed(OUT_NPZ, **out)

    art = {"kind": "sb8_trajlens_basis", "ckpt": CKPT, "embed_key": EMBED_KEY,
           "meta": {"script": os.path.relpath(os.path.abspath(__file__), ROOT),
                    "script_sha": hashlib.sha256(
                        open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                    "git_commit": subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                                                 capture_output=True, text=True).stdout.strip() or None,
                    "seed": None, "peak_est_gb": PEAK_GB},
           "k": a.k, "layers": list(LAYERS),
           "rank_check_note": ("ядро W_U отсутствует: ранг 1024/1024, σ_min/σ_max=2.44e-2 "
                              "(замер Gram-собstw. 15.12) ⇒ тезис 'слепота к null-space' ОПРОВЕРГНУТ; "
                              "топ-k используется как упорядочивающая линза"),
           "recon_rel_exact": rel_recon, "topk_energy_share_estimate": tot_energy,
           "machine_subrevision": "basis_r2_premise_gates",
           "key_rename_note": ("в артефакте 15.12 (до этого коммита) та же величина называлась "
                               "recon_rel_subsample — имя было ложным: с той же ревизии значение "
                               "считается точно по всем строкам, без подвыборки"),
           "identity_gates": {"max_abs_VtV_minus_I": orth,
                              "gram_resid_vs_lambda_tail_rel": consist,
                              "premise_tr_G_vs_sum_norms_rel": tr_rel,
                              "premise_G64_chunk_vs_single_matmul_rel": g64_rel,
                              "premise_gate_power_missing_chunk": {"tr": tr_m, "g64": g64_m},
                              "premise_gate_tolerance": TOL_RND,
                              "basis": ("точная eigh Грамма WᵗW (без рандомизации, без seed); "
                                        "знаки векторов — конвенция LAPACK, воспроизводимость "
                                        "побитово-машинная")},
           "lens_fidelity_note": (f"top-{a.k} сохраняет {100*tot_energy:.1f}% энергии W_U; "
                                  "wu_* — потери-несущая линза, не 'пространство логитов'"),
           "keys": sorted(out.keys()), "out_npz": OUT_NPZ,
           "npz_sha256": sha256_file(OUT_NPZ), "npz_bytes": os.path.getsize(OUT_NPZ),
           "script_sha": sha256_file(os.path.abspath(__file__)),
           "peak_avail_gb": round(av, 2)}
    dump_json_atomic(art, ART)
    _log(f"npz {OUT_NPZ} ({art['npz_bytes'] / 1e6:.1f} MB), artifact {ART}")
    print("TRAJLENS_BASIS_DONE")


if __name__ == "__main__":
    main()
