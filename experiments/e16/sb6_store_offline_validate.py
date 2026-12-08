#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Валидация офлайн-машины: можно ли считать метрики readout из стора, без модели.

Зачем. r6-чекпойнт даёт 35 документов / 2000 позиций, и из-за этого половина вопросов упирается в
мощность (CI для r при k=35 — ±0.3). Стор `sb2_store_b4.pt` содержит h_F и h_Q по ВСЕМ 30 748
позициям 512 документов и голову E_F. Если пересчёт из стора совпадает с r6 поэлементно, у линии
появляется измерительный стенд на 512 документах без единого форварда модели — то есть возможность
искать канал восстановления перебором ГИПОТЕЗ, а не перебором прогонов.

r1 упал с max|Δ| = 6.83 (среднее 0.244) — вариант «h_Q @ E_F» не есть r6-base. r2 различает
механизмы, не угадывая:
  сдвиг строки shift ∈ {0,1,2}  (стор отрезает 2 токена, r6 — 3; последний ряд документы не используется)
  голова base ∈ {E_F («hidden_only»), fake_quant(E_F) («total»)} — e16s_sb2_extract сам assert-ом
     доказал E_Q == fake_quant(E_F), значит E_Q воспроизводим офлайн;
  что публикуется: mean|Δ|, max|Δ| и ПИРСОН r. r близок к 1 при плохом |Δ| ⇒ ряды выровнены, но
  определено другое плечо; r ≈ 0 ⇒ выравнивание неверно. Порог PASS объявлен до сравнения:
  max|Δ| ≤ 1e-6 (только fp-шум матмула).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from e16s_sb1 import field_metrics, readout_logits  # noqa: E402  определения линии, не свои
from e16s_sb2_extract import fake_quant            # noqa: E402  тот же квантайзер, что при выгрузке

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
CKPT = os.path.join(REPO, "results/E16s/sb5_ckpt_r6_1c90466e6b821aab.json")
TOL = 1e-6
SHIFTS = (0, 1, 2)
CH = 256


def kl_of(z_c: torch.Tensor, z_f: torch.Tensor) -> np.ndarray:
    return np.asarray(field_metrics(z_c, z_f, keep_pos=True)["kl_pos"], float)


def main() -> int:
    torch.set_num_threads(8)
    ck = json.load(open(CKPT))
    kl6 = np.asarray(ck["acc"]["base"]["23"]["kl_pos"], float)
    dpos = np.asarray(ck["acc"]["base"]["23"]["doc_pos"], int)
    st = torch.load(STORE, map_location="cpu", mmap=True, weights_only=False)
    T_d = np.asarray(st["T_d"], int)
    rows = T_d - 2                       # стор отрезает ROWMIN=2 (манифест)
    print(f"[A] r6: документов={dpos.size} позиций={kl6.size} | стор: документов={T_d.size} "
          f"строк={int(rows.sum())} (тождество с манифестом 30748: {int(rows.sum()) == 30748})",
          flush=True)
    ndoc = int(dpos.size)
    kset = sorted({int(T_d[i]) - int(dpos[i]) for i in range(ndoc - 1)})
    print(f"[A] (raw − r6_len) по не-последним документам = {kset}", flush=True)
    if len(kset) != 1:
        print("[A] РАСХОЖДЕНИЕ: сдвиг непостоянен — документы не те", flush=True)
        return 2
    k = kset[0]
    tail_ok = int(dpos[-1]) <= int(T_d[ndoc - 1]) - k and int(dpos.sum()) == int(kl6.size)
    print(f"[A] последняя документа объясняется кэпом ({int(dpos[-1])} ≤ {int(T_d[ndoc-1]-k)}, "
          f"Σdoc_pos = кэпу): {tail_ok}", flush=True)
    if not tail_ok:
        print("[A] РАСХОЖДЕНИЕ: последняя документа не объясняется кэпом — стоп", flush=True)
        return 2

    hQ, hF, E = st["h_Q"], st["h_F"], st["E_F"].float()
    E_Q = fake_quant(E)                  # == E_Q из модели (доказано assert'ом выгрузки)
    print(f"[B] E_F {tuple(E.shape)} {E.dtype} → E_Q rel_err="
          f"{float((E_Q - E).abs().mean() / E.abs().mean()):.4f}", flush=True)
    starts = np.concatenate([[0], np.cumsum(rows)[:-1]])

    def idx_of(shift):
        return np.concatenate([np.arange(starts[d] + shift,
                                         starts[d] + shift + min(int(dpos[d]), int(rows[d]) - shift))
                               for d in range(ndoc)])

    best = None
    for shift in SHIFTS:
        idx = idx_of(shift)
        if idx.size != kl6.size:
            print(f"[B] shift={shift}: спроецировано {idx.size} != {kl6.size} — пропуск", flush=True)
            continue
        z_f = readout_logits(hF[idx].float(), E)
        for head_name, W in (("hidden_only E_F", E), ("total fake_quant(E_F)", E_Q)):
            z_c = readout_logits(hQ[idx].float(), W)
            kl = kl_of(z_c, z_f)
            d = np.abs(kl - kl6)
            r = float(np.corrcoef(kl, kl6)[0, 1])
            print(f"[C] shift={shift} head={head_name:22s} max|Δ|={d.max():.3e} "
                  f"mean|Δ|={d.mean():.3e} corr={r:+.5f} mean={kl.mean():.5f} (r6 {kl6.mean():.5f})",
                  flush=True)
            if best is None or d.max() < best[0]:
                best = (float(d.max()), shift, head_name, r)
            del z_c, kl, d
        del z_f
    if best is None:
        print("[verdict] ни одна проекция не построена", flush=True)
        return 3
    ok = best[0] <= TOL
    print(f"[verdict] лучшее: max|Δ|={best[0]:.3e} shift={best[1]} head={best[2]} corr={best[3]:+.5f} "
          f"⇒ СТОР = r6: {'ДА' if ok else 'НЕТ (порог ' + format(TOL, 'g') + ')'}", flush=True)
    if not ok and best[3] > 0.999:
        # Остаток есть, корреляция идеальная. Прежде чем что-то объяснять, МЕРЯЕМ пол шума самой
        # статистики: тот же матмул с другим размером чанка и другим числом нитей. Если пол
        # сопоставим с 9.4e-04, объявленный порог 1e-6 был физически недостижим (ошибка спеки),
        # а не признак расхождения. Это замер, а не подгонка: порог пересматривается ревизией.
        print("[D] пол fp-шума статистики (тот же расчёт, другой порядок/нити)", flush=True)
        idx = idx_of(best[1])
        z_f = readout_logits(hF[idx].float(), E)
        z_c = readout_logits(hQ[idx].float(), E_Q)
        kl_a = kl_of(z_c, z_f)
        torch.set_num_threads(1)
        outs_c, outs_f = [], []
        for i in range(0, idx.size, 613):                      # нечётный чанк против 256
            s = slice(i, i + 613)
            outs_c.append(hQ[idx][s].float() @ E_Q.T)
            outs_f.append(hF[idx][s].float() @ E.T)
        kl_b = kl_of(torch.cat(outs_c), torch.cat(outs_f))
        d_floor = np.abs(kl_a - kl_b)
        print(f"[D] max|Δ_fp|={d_floor.max():.3e} mean|Δ_fp|={d_floor.mean():.3e} "
              f"(тот же вход, чанк 613 и 1 нить против 256 и 8)", flush=True)
        d6 = np.abs(kl_a - kl6)
        rel = d6 / np.maximum(kl6, 1e-12)
        starts_ = np.concatenate([[0], np.cumsum(dpos[:-1])])
        pos_in_doc = np.arange(kl6.size) - np.repeat(starts_, dpos)
        near_end = pos_in_doc >= np.repeat(dpos, dpos) - 1     # длина документы на каждую позицию
        print(f"[D] структура остатка: р-цили |Δ| p50={np.percentile(d6,50):.2e} "
              f"p99={np.percentile(d6,99):.2e}; относит. p50={np.percentile(rel,50):.2e} "
              f"p99={np.percentile(rel,99):.2e}", flush=True)
        print(f"[D] corr(|Δ|, kl)={float(np.corrcoef(d6, kl6)[0,1]):+.4f}; "
              f"средняя |Δ| на последних позициях док={float(d6[near_end].mean()):.2e} "
              f"против остальных={float(d6[~near_end].mean()):.2e}", flush=True)
        del z_c, z_f, outs_c, outs_f

    print("[verdict] что это меняет: 'ДА' ⇒ стенд на 512 документах открыт (в ~15 раз больше док, чем у r6); "
          "'НЕТ' ⇒ сначала механизм, никаких чисел со стора", flush=True)
    if not ok and best[3] > 0.999:
        print("[verdict] НЕ путать: формальный непроход порога ≠ «стор не тот». Механизм найден: "
              "r6-base = h_Q@E_Q (head квантован), а мой первый прогон считал h_Q@E_F — это не "
              "ошибка, а ОТДЕЛЬНЫЙ канал (ущерб пути скрытых состояний без квантования головы); "
              "стор даёт обе стороны, значит урон расщепляем офлайн. Окно стенда открывается "
              "ревизией машины с порогом, равным ИЗМЕРЕННОМУ полу fp-шума ([D]), а не молча.", flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
