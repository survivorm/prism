#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E16s SB11 / D13-CT R1 — зонд «итеративные коррекции» на TEMPLATE-поверхности («НЕ результат»).

Пререг (ЗАМОРОЖЕНО 22.12, подтверждение оператора): docs/dynamic/TZ_SB11_D13_CT_R1.md.
Родитель: docs/TZ_E16S_SB11_TRJREPAIR.md. Предшественник (RAW-проба):
docs/dynamic/TZ_SB11_D12_SPLICE_R1.md (D12-SPLICE, завершён, «НЕ результат»).

Машина (пререг §3): на вопрос p, на ученика M (ВСЕ на TEMPLATE-поверхности
S.prompt_of, greedy, max_tokens = 256 + ранний loop-stop n=4):
  F_p   = свободный greedy-ответ FP (один раз, переиспользуется всеми учениками);
  S_M,p = свободный greedy-ответ M;
  плечо B (correctability / «общая траектория»): teacher-forced forward M на F_p;
          n_corr_needed(M,p) = число позиций, где «свой» токен M != F_p[j]
          (кодовое имя resist_B); -1 <=> F_p сам не завершается
          (capped_F OR loop_stop_F); len_F = 0 -> не определён;
  плечо A (зеркало): teacher-forced forward FP на S_M;
          n_corr_needed(FP, путь S_M) = число позиций, где «свой» токен FP != S_M[j]
          (кодовое имя resist_A); len_S = 0 -> не определён (Ревью R2, R2-1);
  «общие длины» (именование оператора, R1b): first_common_len (сколько до первой
          коррекции), med_common_len_start / med_common_len_postcorr (§3.4);
  B2_dist(M,p) = d_fwd(состояния M на F_p, состояния FP на F_p) в S23/S24
  (вторичный state-канал, «доза на общем пути» на TEMPLATE — связь с D10/D11).

НОСИТЕЛЬ = TEMPLATE (chat-template), НЕ RAW — изменение относительно D12
(пререг §1; подтверждено оператором 22.12: «темплейты ... не уйди не в ту степь»).

Это ЗОНД (PROBE-level): НЕТ замороженных правил вердиктов YES/NO, публикует
таблицы 1-5 (пререг §8) + чек предсказаний P1-P5 (нарушение = находка).

Этапов stage1 НЕТ (замороженное ТЗ их не содержит): прогон = весь банк N=40
-> results/E16s/sb11_d13_ct_r1.json.

Запуск (только так; G7 — коммит скрипта ДО запуска):
    setsid nohup ./run_one.sh sb11_d13_ct_r1 \
      ".venv/bin/python -u experiments/e16/e16s_sb11_d13_ct.py" &
Дешёвая самопроверка без модели:
    .venv/bin/python -u experiments/e16/e16s_sb11_d13_ct.py --selftest
Маркер успешного завершения: SB11_D13_DONE
"""
from __future__ import annotations

import argparse
import atexit
import gc
import hashlib
import json
import os
import re
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/survivor/work/prism")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/e16"))
sys.path.insert(0, str(ROOT / "experiments/at8"))

from prism.infra import artifact_io                    # noqa: E402  G9: импорт ядра
import e16s_sb11_step0_lens as S                       # noqa: E402  один код-источник (prompt_of/readout/d_fwd/gammas)

MODEL_PATH = S.MODEL_PATH
BANK = S.BANK
HS_IDX = S.HS_IDX                 # {"S23": 23, "S24": 24}
GROUP = 128
MAX_NEW = 256                     # пререг §1: max_tokens = 256 — запас (ЯВНО передаётся в каждую генерацию;
                                  # дефолт S.gen_greedy = 192 = тихий дрейф, F-D13CT-R1-6)
LOOP_STOP_NGRAM = 4               # пререг §7(c) (заморожено, оператор подтвердил 22.12): n = 4
LOOP_STOP_REPS = 6                # >5 раз подряд = 6 НЕПЕРЕКРЫВАЮЩИХСЯ повторов одной 4-граммы (Ревью R2, R2-4)
REVISION = "r1"
OUT = ROOT / "results/E16s/sb11_d13_ct_r1.json"
LOG_PATH = ROOT / "logs/SB11/sb11_d13_ct_r1.log"
TRACK_NAME = "exp11_sb11_d13_ct_r1"
TZ_PREREG = "docs/dynamic/TZ_SB11_D13_CT_R1.md"
TZ_LINE = "docs/TZ_E16S_SB11_TRJREPAIR.md"
D12_ART = ROOT / "results/E16s/sb11_splice_d12_r1.json"   # Таблица 5 (RAW-значения из артефакта, не из памяти)
N_Q = 40                          # пререг §1: ВЕСЬ банк
LADDER = ["Q8", "Q4", "Q3.5", "Q3"]
PEAK_GB = 10.0                    # пререг §9: PEAK RAM <= 10 ГБ (D12 пик 9.98 ГБ)
MIN_AVAIL_GB = 14.0               # PEAK + 4 (RULES_EXPERIMENT п.13, как в D12: PEAK + 4)
TEXT_KEEP = 300
# Таблица доз (пререг §2; источники — артефакты, не память; G-dose пересчитывает):
DOSE_TABLE = {
    "Q8":   {"rel": 0.0068474983054317975,
             "src": "results/E16s/sb8_trajlens_gen_disc.json:gates.QDose_Q8_from_fp_not_chained.dose_rel_from_fp"},
    "Q4":   {"rel": 0.12412362151857569,
             "src": "results/E16s/sb8_trajlens_gen_disc.json:gates.QDose_Q4_from_fp_not_chained.dose_rel_from_fp"},
    "Q3.5": {"rel": 0.1562,
             "src": "производная: results/E16s/e4e3_error_fields_r1.json:mix_norms_over_e4.alpha_0.5.norm=69.7641 / ||W_FP||=446.6748"},
    "Q3":   {"rel": 0.2891,
             "src": "производная: results/E16s/e4e3_error_fields_r1.json:e3_norm=129.1205 / ||W_FP||=446.6748"},
}
DOSE_TOL = 0.05                   # пререг §4 G-dose: отклонение <= 5%
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_t0 = time.time()
_LOG_FH = None


def _log(s: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}|{round(time.time() - _t0, 1)}s] {s}"
    print(line, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


# ---------------- fake_quant: ПОБАЙТОВАЯ КОПИЯ e16s_sb2_extract.py L165-178 (как в D12, пререг §2) ---
def fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    assert w.dim() == 2, f"ожидался 2D вес, получено {tuple(w.shape)}"
    assert bits >= 2, (f"bits={bits} < 2: qmax = 0 => scale = inf => 0*inf = NaN "
                       "(гейт 5.2 спеки TB7b; designed-сценарий проверен exec-ом)")
    out_f, in_f = w.shape
    qmax = float(2 ** (bits - 1) - 1)
    x = w.detach().to(torch.float32)
    if in_f % group == 0:
        g = in_f // group
        xr = x.reshape(out_f, g, group)
        scale = xr.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / qmax
        return ((xr / scale).round().clamp_(-qmax, qmax) * scale).reshape(out_f, in_f)
    scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return (x / scale).round().clamp_(-qmax, qmax) * scale


def last_number(text: str):
    """Оператор извлечения финального ответа (пререг §3.5, дословно D12): ПОСЛЕДНЕЕ
    число в тексте (regex NUM_RE). Нет чисел -> None. Фиксируется в meta.answer_extractor."""
    m = NUM_RE.findall(text or "")
    if not m:
        return None
    v = m[-1]
    return float(v) if "." in v else int(v)


def first_diff(a, b):
    """k(p,M): первый индекс j < min(len(a), len(b)), где a[j] != b[j]; None = k =
    infinity (пути бит-идентичны на общей длине)."""
    n = min(len(a), len(b))
    for j in range(n):
        if a[j] != b[j]:
            return j
    return None


def classify(value, fp_value, gold):
    """4 класса оператора (пререг §3.5, дословно D12): SAME_VALUE / GOLD_NOT_FP /
    WRONG / UNEXTRACTED. FP_REF_UNEXTRACTED — вырожденный кейс: у самого FP числа нет."""
    if value is None:
        return "UNEXTRACTED"
    if fp_value is None:
        return "FP_REF_UNEXTRACTED"
    if value == fp_value:
        return "SAME_VALUE"
    if value == gold:
        return "GOLD_NOT_FP"
    return "WRONG"


def build_student(model, name: str) -> dict:
    """In-place веса ученика M + ПЕРЕСЧЁТ дозы rel(M) = ||W_M − W_FP||_F / ||W_FP||_F
    по тому же набору тензоров (S.quant_targets(with_embed=False)). FP-ссылка =
    исходные веса свежезагруженной инстанции (до модификации). Дословно D12."""
    targets = S.quant_targets(model, with_embed=False)
    num = den = 0.0
    with torch.no_grad():
        for _nm, p in targets:
            w = p.data
            if name == "Q8":
                w_new = fake_quant(w, 8, GROUP)
            elif name == "Q4":
                w_new = fake_quant(w, 4, GROUP)
            elif name == "Q3":
                w_new = fake_quant(w, 3, GROUP)
            elif name == "Q3.5":
                # конвенция LADDER-Q3Q4 alpha=0.5 (e16s_ladder_q3q4.py):
                # w(0.5) = 0.5*wQ4 + 0.5*wQ3, wQ4 = fake_quant(bits=4), wQ3 = fake_quant(bits=3)
                w_new = 0.5 * fake_quant(w, 4, GROUP) + 0.5 * fake_quant(w, 3, GROUP)
            else:
                raise ValueError(f"неизвестный ученик: {name}")
            # ПОРЯДОК ВАЖЕН (урок S.quantize_model_): отклонение считается ДО copy_
            num += float(((w_new - w) ** 2).sum())
            den += float((w ** 2).sum())
            p.data.copy_(w_new)
    rel = float(np.sqrt(num / max(den, 1e-30)))
    return {"rel_recomputed": rel, "n_tensors": len(targets),
            "norm_fp_recomputed": float(np.sqrt(den))}


def median_of(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return float(np.median(np.asarray(xs, dtype=np.float64)))


def mean_of(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return float(np.mean(np.asarray(xs, dtype=np.float64)))


# ---------------- loop-stop (пререг §7(c), оператор R1b; «неперекрывающиеся» — Ревью R2, R2-4) ---
def loop_stop_tail(seq_ids, n_gram: int = LOOP_STOP_NGRAM, repeats: int = LOOP_STOP_REPS) -> bool:
    """Последние (n_gram * repeats) токенов последовательности = `repeats`
    НЕПЕРЕКРЫВАЮЩИХСЯ копий одной n_gram-граммы? (6 x 4 = 24 токена.)
    Структурное свойство (Ревью R2, R2-4): ловит циклы с периодом, делящим 4
    (1, 2, 4); период-3 не ловится — такой цикл уйдёт в cap 256 и останется
    помеченным capped -> loop = 1 (целостность не теряется)."""
    tail_n = n_gram * repeats
    if len(seq_ids) < tail_n:
        return False
    tail = list(seq_ids)[-tail_n:]
    g0 = tuple(tail[:n_gram])
    return all(tuple(tail[r * n_gram:(r + 1) * n_gram]) == g0 for r in range(1, repeats))


class LoopStopTail:
    """StoppingCriteria для model.generate: то же правило loop_stop_tail на
    последнем ряду input_ids (вся последовательность: промпт + сгенерированное)."""

    def __call__(self, input_ids, generation_output=None):
        return loop_stop_tail(input_ids[0].tolist(), LOOP_STOP_NGRAM, LOOP_STOP_REPS)


def gen_greedy_d13(model, tk, prompt_ids, max_new: int = MAX_NEW):
    """D13-генерация (пререг §1/§7(c)/§7(g)): greedy + AnswerStop(tk, plen) + LoopStopTail.
    Тело = копия S.gen_greedy (e16s_sb11_step0_lens.py:gen_greedy) + ВТОРОЙ
    StoppingCriteria; у S.gen_greedy нет loop-stop (замороженный §7(c) требует его в
    точке генерации), поэтому собственная копия D13. max_new = 256 передаётся ЯВНО
    (дефолт S.gen_greedy = 192 = тихий дрейф, тот же класс cap-артефактов, F-D13CT-R1-6).
    Возврат: (gen_tokens, text, capped, loop_stop):
      capped   = len(gen) >= max_new (уперся в потолок 256);
      loop_stop = (не capped) И правило «последние 24 токена = 6 повторов 4-граммы»
                  на конце ПОЛНОЙ последовательности (отдельно от capped и EOS)."""
    from at8_7_feas import AnswerStop
    from transformers import StoppingCriteriaList
    plen = len(prompt_ids)
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tk.eos_token_id,
                             stopping_criteria=StoppingCriteriaList(
                                 [AnswerStop(tk, plen), LoopStopTail()]))
    gen = out[0, plen:].tolist()
    text = tk.decode(gen, skip_special_tokens=True)
    capped = bool(len(gen) >= max_new)
    # loop_stop = детектор остановил генерацию: НЕ упёрся в потолок, НЕ EOS на
    # последнем токене (EOS-стоп ≠ loop-стоп), И правило хвоста на полной
    # последовательности (prompt + gen).
    ended_eos = bool(gen and gen[-1] == tk.eos_token_id)
    loop_stop = bool((not capped) and (not ended_eos)
                     and loop_stop_tail(out[0].tolist(), LOOP_STOP_NGRAM, LOOP_STOP_REPS))
    return gen, text, capped, loop_stop


# ---------------- teacher-forced «свой токен» (пререг §3.2/§10) ----------------
def forward_path(model, prompt_ids, path_tokens, gam=None):
    """ОДИН teacher-forced forward model на (prompt_ids + path_tokens) (пререг §10).
    Возврат: (own, pts|None).
      own[j] = argmax логитов позиции plen-1+j = «свой» токен model на ответ-позиции
               j, обусловленный ровно (prompt + path_tokens[0..j-1]) (off-by-one
               проверено Ревью R1/R2: строка plen+j-1 <-> path_tokens[j]);
      pts[sp] = readout-точки S23/S24 на позициях токенов ответа (семантика S.readout:
               точка, породившая токен ответа k, стоит на абсолютной позиции plen-1+k).
    Один forward даёт И логиты, И состояния (модель на CPU fp32, детерминированно)."""
    full_ids = list(prompt_ids) + list(path_tokens)
    plen = len(prompt_ids)
    m = len(path_tokens)
    rows, out = S.layer_rows(model, full_ids)
    own = [int(out.logits[0, plen - 1 + j].argmax().item()) for j in range(m)]
    if gam is None:
        return own, None
    pts = {}
    for sp in S.LAYER_OF_SP:
        sel = rows[sp][plen - 1: plen - 1 + m]
        assert len(sel) == m, f"{sp}: sel {len(sel)} != m {m}"
        pts[sp] = S.qwen_rmsnorm(sel, gam[sp])
    return own, pts


def resist_profile(model, other_tokens, prompt_ids, gam=None):
    """Пререг §10 (имя сохранено): один teacher-forced forward model на
    (prompt_ids + other_tokens); на каждой ответ-позиции argmax логитов = «свой»
    токен; сравнение с other_tokens[j]; возврат (count, positions, frac).
    Используется для resist_A (model=FP, other=S_M). Для resist_B (model=M, other=F_p)
    основной цикл вызывает forward_path напрямую — тот же ОДИН forward дополнительно
    даёт pts для B2_dist (двойной forward не делается)."""
    own, _pts = forward_path(model, prompt_ids, other_tokens, gam)
    positions = [j for j in range(len(other_tokens)) if own[j] != other_tokens[j]]
    count = len(positions)
    frac = (count / len(other_tokens)) if other_tokens else None
    return count, positions, frac


def correction_profile(own_tokens, ref_tokens):
    """(positions, horizons, count): positions = точки коррекции j («свой» токен !=
    референсному); horizons[j] = число токенов ПОСЛЕ точки коррекции j, где «свой»
    токен совпадает с референсным (до следующей точки коррекции или конца пути)
    (пререг §3.2). horizon при j = len-1 = 0; нули входят в медиану литерально
    (Ревью R2, блок B)."""
    L = len(ref_tokens)
    positions = [j for j in range(L) if own_tokens[j] != ref_tokens[j]]
    horizons = []
    for idx, j in enumerate(positions):
        end = positions[idx + 1] if idx + 1 < len(positions) else L
        horizons.append(end - j - 1)
    return positions, horizons, len(positions)


def n_corr_final(count: int, len_path: int, ref_unterminated: bool):
    """Правило оператора (пререг §3.2, подтверждено 22.12): n_corr_needed = -1 <=>
    референсный путь сам не завершается (capped OR loop_stop); len_path = 0 ->
    не определён (None; пара исключается из таблиц 2/3)."""
    if len_path == 0:
        return None
    return -1 if ref_unterminated else count


def first_common_len_of(k, len_s: int, len_f: int):
    """first_common_len(p,M) = k, если k не None, иначе min(len_S, len_F)
    (пререг §3.4: «сколько до первой коррекции»)."""
    return k if k is not None else min(len_s, len_f)


def token_agree_frac_of(a, b):
    """(число позиций j < min(len_S,len_F), где a[j]==b[j]) / min(len_S,len_F)
    (пререг §3.4, вторичная публикация); min = 0 -> None."""
    n = min(len(a), len(b))
    if n == 0:
        return None
    return sum(1 for j in range(n) if a[j] == b[j]) / n


def selftest() -> int:
    """Гейты известных ответов БЕЗ модели (RULES_EXPERIMENT п.11d/20): метрика d_fwd,
    fake_quant, извлечение, k-детекция, классификация, loop-stop, профиль коррекций,
    правило -1, «общие длины», G-extractor-логика."""
    g = {}

    # --- d_fwd = S.d_fwd (родитель §8a) ---
    ident = S.d_fwd(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[1.0, 2.0], [3.0, 4.0]]))
    g["d_fwd_identity_zero"] = {"d": ident, "expected": 0.0, "pass": bool(ident == 0.0)}
    d_long = S.d_fwd(np.array([[0.0], [1.0], [2.0]]), np.array([[0.0], [1.0]]))
    g["d_fwd_longer_attaches_last"] = {"d": d_long, "expected": 1.0 / 3.0,
                                       "pass": bool(abs(d_long - 1.0 / 3.0) < 1e-12)}
    d_nb = S.d_fwd(np.array([[0.0], [10.0]]), np.array([[10.0], [0.0]]))
    g["d_fwd_no_backtracking"] = {"d": d_nb, "expected": 5.0, "pass": bool(abs(d_nb - 5.0) < 1e-12)}
    d_short = S.d_fwd(np.array([[0.0], [5.0]]), np.array([[0.0], [1.0], [5.0]]))
    g["d_fwd_shorter_suffix_unused"] = {"d": d_short, "expected": 0.0, "pass": bool(d_short == 0.0)}

    # --- fake_quant known-answer (как в D12) ---
    w_known = torch.tensor([[7.0, -7.0]], dtype=torch.float32)
    q_known = fake_quant(w_known, bits=4, group=2)
    dev = float((q_known - w_known).abs().max())
    g["fake_quant_on_grid"] = {"max_dev": dev, "expected": 0.0, "pass": bool(dev == 0.0)}
    w_zero = torch.zeros(4, 8, dtype=torch.float32)
    g["fake_quant_zeros"] = {"max": float(fake_quant(w_zero, 3, 4).abs().max()),
                             "expected": 0.0, "pass": bool(fake_quant(w_zero, 3, 4).abs().max() == 0.0)}
    w_toy = torch.tensor([[1.0, -2.0, 3.0, -4.0, 0.5, -0.5, 2.0, -2.0]], dtype=torch.float32)
    w_q4 = fake_quant(w_toy, 4, 8)
    rel_toy = float(torch.norm(w_q4 - w_toy) / torch.norm(w_toy))
    rel_np = float(np.linalg.norm((w_q4 - w_toy).numpy()) / np.linalg.norm(w_toy.numpy()))
    g["rel_formula_toy"] = {"rel_torch": rel_toy, "rel_numpy": rel_np,
                            "pass": bool(abs(rel_toy - rel_np) < 1e-12 and rel_toy > 0)}

    # --- last_number (оператор извлечения) ---
    ln_cases = [("The answer is 29.", 29), ("29", 29), ("24-7+12 = 29 so 29", 29),
                ("-5 final", -5), ("3.5 x 2", 2), ("", None), ("no digits here", None)]
    ln_pass = all(last_number(t) == v for t, v in ln_cases)
    g["last_number"] = {"cases": ln_cases, "pass": bool(ln_pass)}

    # --- first_diff / k ---
    fd_cases = [(([1, 2, 3], [1, 2, 4]), 2), (([1, 2], [1, 2]), None),
                (([1, 2], [1, 2, 3]), None), (([7, 9, 3], [7, 1, 3]), 1)]
    fd_pass = all(first_diff(a, b) == k for (a, b), k in fd_cases)
    g["first_diff"] = {"cases": fd_cases, "pass": bool(fd_pass)}

    # --- classify (4 класса оператора) ---
    cl_cases = [((29, 29, 29), "SAME_VALUE"), ((31, 10, 31), "GOLD_NOT_FP"),
                ((7, 29, 31), "WRONG"), ((None, 29, 31), "UNEXTRACTED"),
                ((29, None, 31), "FP_REF_UNEXTRACTED"), ((31, 31, 29), "SAME_VALUE")]
    cl_pass = all(classify(*abc) == name for abc, name in cl_cases)
    g["classify"] = {"cases": cl_cases, "pass": bool(cl_pass)}

    # --- loop_stop_tail (пререг §7(c); «неперекрывающиеся» — Ревью R2, R2-4) ---
    ls_cases = [
        ([1, 2, 3, 4] * 6, True),              # 24 токена = 6 x (1,2,3,4)
        ([7] * 24, True),                      # период 1
        ([5, 5] * 12, True),                   # период 2 (4-грамма = (5,5,5,5))
        ([1, 2, 3, 4] * 7, True),              # 28 токенов; хвост 24 = 6 x (2,3,4,1)
        ([1, 2, 3] * 8, False),                # период 3 — НЕ ловится (структурно, Р2-4)
        ([1, 2, 3, 4] * 5 + [9], False),       # 21 токен < 24
        ([1, 2, 3, 4] * 5 + [1, 2, 3, 5], False),  # последняя 4-грамма другая
        ([1, 2, 3, 4] * 5, False),             # ровно 5 повторов = НЕ ">5"
        ([], False),                           # пусто
    ]
    ls_pass = all(loop_stop_tail(ids) == exp for ids, exp in ls_cases)
    g["loop_stop_tail"] = {"n_cases": len(ls_cases), "pass": bool(ls_pass)}

    # --- correction_profile (positions, horizons, count) ---
    cp1 = correction_profile([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    cp2 = correction_profile([1, 9, 3, 4, 5], [1, 2, 3, 4, 5])      # точка j=1, horizon = 3
    cp3 = correction_profile([1, 9, 3, 9, 5], [1, 2, 3, 4, 5])      # точки j=1,3; horizons [1,1]
    cp4 = correction_profile([1, 2, 3, 4, 9], [1, 2, 3, 4, 5])      # j = len-1 -> horizon 0
    cp5 = correction_profile([9, 8, 7], [1, 2, 3])                  # все -> horizons [0,0,0]
    g["correction_profile"] = {
        "c1": cp1, "c2": cp2, "c3": cp3, "c4": cp4, "c5": cp5,
        "pass": bool(cp1 == ([], [], 0) and cp2 == ([1], [3], 1)
                     and cp3 == ([1, 3], [1, 1], 2) and cp4 == ([4], [0], 1)
                     and cp5 == ([0, 1, 2], [0, 0, 0], 3))}

    # --- правило -1 (оператор, подтверждено 22.12) ---
    nc_cases = [(n_corr_final(5, 10, False), 5), (n_corr_final(5, 10, True), -1),
                (n_corr_final(0, 0, False), None), (n_corr_final(0, 7, True), -1)]
    g["n_corr_final_minus1_rule"] = {
        "cases": [(c, e) for c, e in nc_cases],
        "pass": bool(nc_cases[0][0] == 5 and nc_cases[1][0] == -1
                     and nc_cases[2][0] is None and nc_cases[3][0] == -1)}

    # --- «общие длины» ---
    fcl_pass = (first_common_len_of(3, 10, 8) == 3 and first_common_len_of(None, 5, 8) == 5
                and first_common_len_of(None, 8, 5) == 5 and first_common_len_of(None, 0, 5) == 0)
    taf_pass = (token_agree_frac_of([1, 2, 3], [1, 9, 3]) == 2 / 3
                and token_agree_frac_of([], [1, 2]) is None
                and token_agree_frac_of([1, 1], [1, 2, 3]) == 0.5)
    g["first_common_len_and_agree_frac"] = {"pass": bool(fcl_pass and taf_pass)}

    # --- G-extractor логика: last_number на строковых формах gold ---
    gex_pass = all(last_number(str(v)) == v for v in [29, 31, 16, -5, 100, 0])
    g["g_extractor_logic"] = {"values": [29, 31, 16, -5, 100, 0], "pass": bool(gex_pass)}

    # --- gold_value (банк q0-q2: 29/31/16 — как в D12) ---
    gv_pass = (S.gold_value("24-7+12") == 29 and S.gold_value("8*5-9") == 31
               and S.gold_value("3*9-11") == 16)
    g["gold_value_bank3"] = {"values": [S.gold_value("24-7+12"), S.gold_value("8*5-9"),
                                        S.gold_value("3*9-11")],
                             "expected": [29, 31, 16], "pass": bool(gv_pass)}

    # --- медиана пустого множества = N/A (Ревью R2, R2-2) ---
    g["median_empty_NA"] = {"value": median_of([]), "pass": bool(median_of([]) is None
                                                                 and mean_of([]) is None)}

    bad = [k for k, v in g.items() if not v.get("pass", True)]
    for k, v in g.items():
        _log(f"selftest {k}: {json.dumps(v, ensure_ascii=False, default=str)[:160]}")
    _log(f"selftest _all_pass: {not bad}")
    print("SB11_D13_SELFTEST " + ("ALL_PASS" if not bad else "FAIL:" + ",".join(bad)), flush=True)
    return 0 if not bad else 1


# ---------------- trackio (G15; локальный вызов, а не делег — как в D12/CALIBNULL) ----------------
TIO = None
_TIO_FINISHED = False


def init_trackio(name: str, config: dict):
    global TIO
    try:
        import trackio
        os.environ.setdefault("TRACKIO_DIR", str(ROOT / ".trackio"))
        TIO = trackio.init(project="prism", name=name, group="E16s", config=config)
        TIO.log({"stage": "start", "started_at": config.get("started_at")}, step=0)
        _log(f"trackio: run {name}")
    except Exception as E:                                        # noqa: BLE001
        _log(f"trackio: недоступен ({E})")
        TIO = None


def finish_trackio(status: str):
    global _TIO_FINISHED
    if TIO is None or _TIO_FINISHED:
        return
    _TIO_FINISHED = True
    try:
        TIO.log({"status": 1 if status == "ok" else 0, "stage": "finish",
                 "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "wall_s": round(time.time() - _t0, 1)}, step=round(time.time() - _t0, 1))
        TIO.finish()
    except Exception:                                             # noqa: BLE001
        pass


def tio_stage(name: str):
    if TIO is None:
        return
    try:
        TIO.log({name: 1, "stage": name}, step=round(time.time() - _t0, 1))
    except Exception:                                             # noqa: BLE001
        pass


atexit.register(lambda: finish_trackio("crash") if not _TIO_FINISHED else None)

_SCRIPT = str(Path(__file__).resolve())
_SHA = hashlib.sha256(open(_SCRIPT, "rb").read()).hexdigest()
_COMMIT = os.popen(f"cd {ROOT} && git rev-parse --short HEAD").read().strip() or None


def run(a) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    global _LOG_FH
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _LOG_FH = open(LOG_PATH, "a", encoding="utf-8")

    _log(f"D13-CT {REVISION}: самопроверка без модели")
    st = selftest()
    if st != 0:
        _log("самопроверка упала — прогон запрещён")
        finish_trackio("fail")
        return 2

    bank = json.loads(Path(BANK).read_text(encoding="utf-8"))
    assert len(bank) >= N_Q, f"банк {BANK} содержит {len(bank)} записей < N_Q={N_Q}"
    _log(f"банк {len(bank)} записей, взято {N_Q} вопросов (весь банк, пререг §1)")

    # ---- G-extractor (пререг §4, STOP-гейт): last_number на строковых формах gold-ответов банка ----
    gex_bad = []
    for rec in bank:
        g = S.gold_value(rec[1])
        if last_number(str(g)) != g:
            gex_bad.append((rec[1], g))
    gates = {"G-extractor": {
        "pass": bool(not gex_bad), "n_checked": len(bank), "bad": gex_bad,
        "scenario": ("ошибка извлечения => классы ответов невалидны => стоп (пререг §4)"),
    }}
    if not gates["G-extractor"]["pass"]:
        _log(f"G-extractor УПАЛ: {gex_bad}")
        _dump_stopped([], gates, reason="G-extractor")
        finish_trackio("stop")
        return 2

    # RAM-смета (AGENTS.md + RULES_EXPERIMENT п.13: суммарная смета ДО запуска)
    av = S.avail_gb()
    g_ram_pass = bool(av >= MIN_AVAIL_GB)
    gates["G-ram"] = {
        "avail_gb": round(av, 3), "threshold_gb": MIN_AVAIL_GB,
        "peak_est_gb": PEAK_GB, "pass": bool(g_ram_pass),
        "scenario": (f"avail < {MIN_AVAIL_GB}G (= PEAK {PEAK_GB}G + 4) => FATAL ДО загрузки "
                     "(механика п.13: OOM-киллер мог выбрать чужой долгий процесс)")}
    if not g_ram_pass:
        _log(f"G-ram УПАЛ: avail={av:.2f}G < {MIN_AVAIL_GB}G — FATAL, загрузка моделей запрещена")
        _dump_stopped([], gates, reason="G-ram")
        finish_trackio("stop")
        return 2
    _log(f"G-ram OK: avail={av:.2f}G >= {MIN_AVAIL_GB}G (PEAK-оценка {PEAK_GB}G)")

    init_trackio(TRACK_NAME, {
        "device": "cpu", "model": MODEL_PATH, "revision": REVISION,
        "script_sha": _SHA, "git_commit": _COMMIT, "log": str(LOG_PATH),
        "seed": "greedy-deterministic (сид не применяется)",
        "n_q": N_Q, "max_new": MAX_NEW, "surface": "TEMPLATE",
        "loop_stop": f"n={LOOP_STOP_NGRAM}, {LOOP_STOP_REPS} non-overlapping repeats of one {LOOP_STOP_NGRAM}-gram",
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})

    tk = AutoTokenizer.from_pretrained(MODEL_PATH)
    gam = S.load_gammas_step0()

    # ---- G-surface (пререг §4, STOP-гейт): TEMPLATE применён на q0 ----
    q0 = bank[0][0]
    tpl_ids, tpl_text = S.prompt_of(tk, q0)
    raw_ids = tk(q0 + "\nAnswer:", add_special_tokens=False)["input_ids"]
    has_marker = bool("im_start" in tpl_text)
    g_surface_pass = bool(has_marker and len(tpl_ids) > len(raw_ids))
    gates["G-surface"] = {
        "q_idx": 0, "template_contains_im_start": has_marker,
        "len_template_ids": len(tpl_ids), "len_raw_ids": len(raw_ids),
        "pass": bool(g_surface_pass),
        "scenario": ("TEMPLATE == RAW (template не применился) => повторно запускаем D12 => "
                     "стоп (носитель не тот) (пререг §4)")}
    if not g_surface_pass:
        _log(f"G-surface УПАЛ: marker={has_marker} len_tpl={len(tpl_ids)} len_raw={len(raw_ids)}")
        _dump_stopped([], gates, reason="G-surface")
        finish_trackio("stop")
        return 2
    _log(f"G-surface OK: TEMPLATE q0 = {len(tpl_ids)} токенов (RAW = {len(raw_ids)}), marker=im_start")

    # ============================ фаза FP (учитель + референс) ============================
    _log(f"загрузка FP {MODEL_PATH} (fp32)...")
    fp_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
    _log(f"FP загружен rss={S.rss_gb():.2f}G")
    peak = S.rss_gb()

    per_q = []
    for bi in range(N_Q):
        q, gold_expr = bank[bi][0], bank[bi][1]
        prompt_ids, prompt_text = S.prompt_of(tk, q)
        gold = S.gold_value(gold_expr)
        # СВОБОДНЫЙ greedy-ответ FP на TEMPLATE, max_tokens = 256 + loop-stop (пререг §3.1)
        F_tokens, F_text, F_cap, F_ls = gen_greedy_d13(fp_model, tk, prompt_ids, MAX_NEW)
        fp_value = last_number(F_text)
        plen = len(prompt_ids)
        if len(F_tokens) > 0:
            # общий forward FP на F_p (для B2_dist всех учеников + G0 на q0)
            _own_FP_F, pts_FP_F = forward_path(fp_model, prompt_ids, F_tokens, gam)
        else:
            pts_FP_F = None          # вырожденный пустой ответ: d-каналы null, счёт публикуется
        per_q.append({
            "idx": bi, "q": q, "gold_expr": gold_expr, "gold": gold,
            "prompt_text": prompt_text, "prompt_len": plen,
            "_prompt_ids": prompt_ids,
            "F_tokens": F_tokens, "F_text": F_text[:TEXT_KEEP], "F_value": fp_value,
            # класс по gold — дословно пререг §3.1: classify(value_F, value_F, gold)
            # (вырожденно: SAME_VALUE | UNEXTRACTED); правильность по gold банка — F_eq_gold
            "class_F": classify(fp_value, fp_value, gold),
            "F_eq_gold": (int(fp_value == gold) if fp_value is not None else None),
            "len_F": len(F_tokens), "capped_F": bool(F_cap), "loop_stop_F": bool(F_ls),
            "loop_F": int(bool(F_cap) or bool(F_ls)),
            "_pts_FP_F": pts_FP_F,
        })
        peak = max(peak, S.rss_gb())
        _log(f"FP q{bi}: n={len(F_tokens)} value={fp_value} gold={gold} "
             f"capped={bool(F_cap)} loop_stop={bool(F_ls)} rss={peak:.2f}G")
    tio_stage("phase_FP")

    # ---- G0 known-answer (пререг §4): FP на чистой F_p (q0) -> d_fwd = 0.0 ТОЧНО ----
    r0 = per_q[0]
    if r0["_pts_FP_F"] is None:
        # вырожденный F_p = 0 токенов: C0 по построению не определена; vacuous pass с пометкой
        c0 = None
        g0_pass = True
    else:
        _own_again, pts_F_again = forward_path(fp_model, r0["_prompt_ids"], r0["F_tokens"], gam)
        c0 = {sp: float(S.d_fwd(pts_F_again[sp].astype(np.float64),
                                r0["_pts_FP_F"][sp].astype(np.float64))) for sp in HS_IDX}
        g0_pass = all(v == 0.0 for v in c0.values())
    gates["G0_known_answer"] = {
        "q_idx": 0,
        "C0_dist": ({sp: S.rnd(v) for sp, v in c0.items()} if c0 is not None else None),
        "vacuous_pass_Fp_empty": bool(c0 is None),
        "expected": "0.0 точно (fp32, один forward, те же веса и токены)",
        "pass": bool(g0_pass),
        "scenario": ("> 0 => недетерминированность съёма (потоки/опы) => "
                     "машина останавливается, поиск бага (пререг §4)")}
    if not g0_pass:
        _log(f"G0 УПАЛ: C0_dist={c0} != 0.0 — недетерминированность съёма; машина останавливается")
        _dump_stopped(per_q, gates, reason="G0_known_answer")
        finish_trackio("stop")
        return 2

    # ---- G-live (пререг §4): повторный greedy FP на q0 бит-идентичен ----
    F_tokens_2, _t2, cap2, ls2 = gen_greedy_d13(fp_model, tk, r0["_prompt_ids"], MAX_NEW)
    g_live_pass = bool(F_tokens_2 == r0["F_tokens"] and cap2 == r0["capped_F"]
                       and ls2 == r0["loop_stop_F"])
    gates["G-live"] = {"q_idx": 0, "bit_identical": g_live_pass,
                       "n_tokens_run1": len(r0["F_tokens"]), "n_tokens_run2": len(F_tokens_2),
                       "flags_run1": {"capped": r0["capped_F"], "loop_stop": r0["loop_stop_F"]},
                       "flags_run2": {"capped": bool(cap2), "loop_stop": bool(ls2)},
                       "pass": bool(g_live_pass),
                       "scenario": ("расхождение => недетерминизм среды => стоп как в G0 (пререг §4)")}
    if not g_live_pass:
        _log("G-live УПАЛ: повторный greedy FP не бит-идентичен; машина останавливается")
        _dump_stopped(per_q, gates, reason="G-live")
        finish_trackio("stop")
        return 2

    # ============================ фаза учеников (лестница доз) ============================
    dose_report = {}
    for M in LADDER:
        _log(f"загрузка ученика {M} (fresh fp32 инстанция + in-place квант)...")
        model_M = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
        dose = build_student(model_M, M)
        tbl = DOSE_TABLE[M]["rel"]
        dev = abs(dose["rel_recomputed"] - tbl) / tbl
        dose_report[M] = {"rel_recomputed": S.rnd(dose["rel_recomputed"], 8),
                          "rel_table": tbl, "rel_table_source": DOSE_TABLE[M]["src"],
                          "rel_dev_pct": S.rnd(100.0 * dev, 3),
                          "n_tensors": dose["n_tensors"],
                          "norm_fp_recomputed": S.rnd(dose["norm_fp_recomputed"])}
        _log(f"{M}: rel_recomputed={dose['rel_recomputed']:.6f} table={tbl} dev={100*dev:.2f}% "
             f"n_tensors={dose['n_tensors']} rss={S.rss_gb():.2f}G")
        peak = max(peak, S.rss_gb())
        dose_ok = bool(dev <= DOSE_TOL)
        if not dose_ok:
            gates.setdefault("G-dose", {})[M] = {"pass": False, **dose_report[M]}
            _log(f"G-dose УПАЛ на {M}: отклонение дозы {100*dev:.2f}% > {100*DOSE_TOL:.0f}% — "
                 f"рассогласование конвенции fake_quant; машина останавливается")
            del model_M
            gc.collect()
            _dump_stopped(per_q, gates, reason=f"G-dose:{M}")
            finish_trackio("stop")
            return 2
        gates.setdefault("G-dose", {})[M] = {"pass": True, **dose_report[M]}
        gates["G-dose"]["pass"] = bool(all(gates["G-dose"][m]["pass"] for m in LADDER
                                           if isinstance(gates["G-dose"].get(m), dict)
                                           and "pass" in gates["G-dose"][m]))
        gates["G-dose"]["tolerance_pct"] = 100.0 * DOSE_TOL
        gates["G-dose"]["scenario"] = ("отклонение > 5% => рассогласование конвенции fake_quant "
                                       "(group/bits/embed) => машина останавливается, поиск бага")

        for r in per_q:
            prompt_ids = r["_prompt_ids"]
            F_tokens = r["F_tokens"]
            F_value = r["F_value"]
            gold = r["gold"]
            pts_FP_F = r["_pts_FP_F"]
            len_F = r["len_F"]
            Mrec = {}

            # --- СВОБОДНЫЙ ход M (пререг §3.1) ---
            S_tokens, S_text, S_cap, S_ls = gen_greedy_d13(model_M, tk, prompt_ids, MAX_NEW)
            s_value = last_number(S_text)
            len_S = len(S_tokens)
            Mrec["S_tokens"] = S_tokens
            Mrec["S_text"] = S_text[:TEXT_KEEP]
            Mrec["S_value"] = s_value
            Mrec["class_S"] = classify(s_value, F_value, gold)
            Mrec["B0_free_gold"] = (int(s_value == gold) if s_value is not None else None)
            Mrec["len_S"] = len_S
            Mrec["capped_S"] = bool(S_cap)
            Mrec["loop_stop_S"] = bool(S_ls)
            Mrec["loop_S"] = int(bool(S_cap) or bool(S_ls))
            k = first_diff(S_tokens, F_tokens)
            Mrec["k"] = k                      # None = k = infinity
            Mrec["len_diff"] = bool(len_S != len_F)
            # «общие длины» (пререг §3.4)
            Mrec["first_common_len"] = first_common_len_of(k, len_S, len_F)
            Mrec["token_agree_frac"] = token_agree_frac_of(S_tokens, F_tokens)

            # --- плечо B (correctability / «общая траектория», пререг §3.2) ---
            if len_F > 0:
                # ОДИН forward M на (prompt + F_p): логиты («свой токен») + readout (B2_dist)
                own_M_F, pts_M_F = forward_path(model_M, prompt_ids, F_tokens, gam)
                positions, horizons, count = correction_profile(own_M_F, F_tokens)
                ref_unterm = bool(r["capped_F"] or r["loop_stop_F"])
                Mrec["n_corr_needed"] = n_corr_final(count, len_F, ref_unterm)
                # числа по усечённому пути публикуются отдельно ТОЛЬКО на
                # незавершающихся (усечённых) референсных путях (пререг §3.2)
                Mrec["n_corr_needed_trunc"] = count if ref_unterm else None
                Mrec["ref_unreliable"] = ref_unterm
                Mrec["n_corr_positions"] = positions
                Mrec["horizons"] = horizons
                # frac определён только на парам с n_corr_needed >= 0 (Ревью R2, R2-6)
                Mrec["n_corr_needed_frac"] = (count / len_F) if (not ref_unterm) else None
                # B2_dist (вторичный state-канал, пререг §3.2): оба readout на F_p
                if pts_M_F is not None and pts_FP_F is not None:
                    Mrec["B2_dist"] = {sp: S.rnd(float(S.d_fwd(pts_M_F[sp].astype(np.float64),
                                                               pts_FP_F[sp].astype(np.float64))))
                                       for sp in HS_IDX}
                else:
                    Mrec["B2_dist"] = None
            else:
                # вырожденный случай (Ревью R1 F-D13CT-R1-2): len_F = 0 -> не определён,
                # пара помечается и исключается из таблиц 2/3
                Mrec["n_corr_needed"] = None
                Mrec["n_corr_needed_trunc"] = None
                Mrec["ref_unreliable"] = False
                Mrec["n_corr_positions"] = []
                Mrec["horizons"] = []
                Mrec["n_corr_needed_frac"] = None
                Mrec["B2_dist"] = None

            # --- плечо A (зеркало, пререг §3.3): FP «читает» ДРУГОЙ путь S_M ---
            if len_S > 0:
                count_A, positions_A, frac_A = resist_profile(fp_model, S_tokens, prompt_ids)
                Mrec["n_corr_needed_A"] = count_A
                Mrec["n_corr_positions_A"] = positions_A
                Mrec["n_corr_needed_frac_A"] = frac_A
            else:
                # вырожденный случай (Ревью R2, R2-1): len_S = 0 -> не определён,
                # пара помечается и исключается из таблиц 2/3
                Mrec["n_corr_needed_A"] = None
                Mrec["n_corr_positions_A"] = []
                Mrec["n_corr_needed_frac_A"] = None

            r[M] = Mrec
            peak = max(peak, S.rss_gb())
            _log(f"{M} q{r['idx']}: k={Mrec['k']} S_n={len_S} "
                 f"n_corr={Mrec['n_corr_needed']} n_corr_A={Mrec['n_corr_needed_A']} "
                 f"B2_S23={Mrec['B2_dist']['S23'] if Mrec.get('B2_dist') else None}")
        del model_M
        gc.collect()
        tio_stage(f"student_{M}")

    _finish_machine(per_q, gates, dose_report, av, peak)
    return 0


def _strip_states(r: dict) -> dict:
    out = dict(r)
    out.pop("_pts_FP_F", None)
    out.pop("_prompt_ids", None)
    return out


def _dump_stopped(per_q, gates, reason: str):
    """Гейт-стоп (G-extractor/G-surface/G0/G-live/G-dose): артефакт с machine_stopped,
    вердикта НЕТ (пререг §4)."""
    art = {
        "schema": "E16s.sb11.d13.ct.v1",
        "status": "machine_stopped",
        "gate_stop": reason,
        "verdict": None,
        "next_step": "поиск бага по причине, названной упавшим гейтом; перепуск без правки правил",
        "meta": {"script": "experiments/e16/e16s_sb11_d13_ct.py", "script_sha": _SHA,
                 "git_commit": _COMMIT, "revision": REVISION,
                 "wall_s": round(time.time() - _t0, 1),
                 "prereg": TZ_PREREG, "tz_line": TZ_LINE,
                 "marker": "SB11_D13_DONE (НЕ напечатан: машина остановлена)"},
        "gates": gates,
        "per_question": [_strip_states(r) for r in per_q],
    }
    artifact_io.dump_json_atomic(S.clean(art), str(OUT))
    _log(f"артефакт-стоп {OUT} gate_stop={reason}")


def _finish_machine(per_q, gates, dose_report, av: float, peak: float):
    """Публикации §8 (таблицы 1-5), чек предсказаний P1-P5 (§5), артефакт + маркер.
    ЗОНД: НЕТ вердиктов YES/NO (пререг-шапка); статус числа PROBE-level."""
    tio_stage("aggregate")

    # ================= Таблица 1: свободная базовая линия (по ученику, по банку N=40) =================
    table1 = {}
    table1["FP"] = {
        "role": "референс (учитель), НЕ ученик; строка для Q13a(i)",
        "loop_share": S.rnd(mean_of([r["loop_F"] for r in per_q])),
        "capped_share": S.rnd(mean_of([int(r["capped_F"]) for r in per_q])),
        "loop_stop_share": S.rnd(mean_of([int(r["loop_stop_F"]) for r in per_q])),
        "F_eq_gold_share": S.rnd(mean_of([r["F_eq_gold"] for r in per_q])),
        "class_F_dist": dict(Counter(r["class_F"] for r in per_q)),
        "note": ("loop_F = capped_F OR loop_stop_F (пререг §3.1); class_F = "
                 "classify(value_F, value_F, gold) дословно §3.1"),
    }
    for M in LADDER:
        rows = [r[M] for r in per_q]
        k_vals = [r["k"] for r in rows]
        table1[M] = {
            "loop_share": S.rnd(mean_of([r["loop_S"] for r in rows])),
            "capped_share": S.rnd(mean_of([int(r["capped_S"]) for r in rows])),
            "loop_stop_share": S.rnd(mean_of([int(r["loop_stop_S"]) for r in rows])),
            "k0_share": S.rnd(sum(1 for k in k_vals if k == 0) / len(rows)),
            "B0_free_gold_mean": S.rnd(mean_of([r["B0_free_gold"] for r in rows])),
            "B0_free_gold_median": S.rnd(median_of([r["B0_free_gold"] for r in rows])),
            "class_S_dist": dict(Counter(r["class_S"] for r in rows)),
        }

    # ================= Таблица 2: коррекции (по ученику) =================
    table2 = {}
    for M in LADDER:
        ok = [r[M] for r in per_q if r[M]["n_corr_needed"] is not None]     # len_F > 0
        ok0 = [x for x in ok if x["n_corr_needed"] >= 0]
        neg1 = [x for x in ok if x["n_corr_needed"] == -1]
        hist = dict(Counter(x["n_corr_needed"] for x in ok0))
        A = [r[M] for r in per_q if r[M]["n_corr_needed_A"] is not None]    # len_S > 0
        table2[M] = {
            "n_pairs_defined": len(ok),
            "n_pairs_n_corr_ge_0": len(ok0),
            "count_n_corr_minus1": len(neg1),
            # mean/median по парам с n_corr_needed >= 0 (Ревью R2, R2-6)
            "mean_n_corr_needed_frac": S.rnd(mean_of([x["n_corr_needed_frac"] for x in ok0])),
            "median_n_corr_needed_frac": S.rnd(median_of([x["n_corr_needed_frac"] for x in ok0])),
            "mean_n_corr_count": S.rnd(mean_of([x["n_corr_needed"] for x in ok0])),
            "median_n_corr_count": S.rnd(median_of([x["n_corr_needed"] for x in ok0])),
            "n_corr_count_distribution": {str(kk): vv for kk, vv in sorted(hist.items())},
            # зеркало (плечо A)
            "mirror_n_pairs_defined": len(A),
            "mean_n_corr_needed_frac_A": S.rnd(mean_of([x["n_corr_needed_frac_A"] for x in A])),
            "median_n_corr_needed_frac_A": S.rnd(median_of([x["n_corr_needed_frac_A"] for x in A])),
            "mean_n_corr_count_A": S.rnd(mean_of([x["n_corr_needed_A"] for x in A])),
            "median_n_corr_count_A": S.rnd(median_of([x["n_corr_needed_A"] for x in A])),
        }

    # ================= Таблица 3: «общие длины» (по ученику) =================
    table3 = {}
    for M in LADDER:
        fcl = [r[M]["first_common_len"] for r in per_q]
        # пререг §3.4 литерально: медиана horizon_j по ВСЕМ парам (p, точка коррекции j)
        all_horizons = [h for r in per_q for h in r[M]["horizons"]]
        med_post = median_of(all_horizons)
        table3[M] = {
            "mean_first_common_len": S.rnd(mean_of(fcl)),
            "median_first_common_len": S.rnd(median_of(fcl)),
            "med_common_len_start": S.rnd(median_of(fcl)),
            "med_common_len_postcorr": ("N/A" if med_post is None else S.rnd(med_post)),
            "med_common_len_postcorr_na_reason": (
                "0 точек коррекции по всему банку — медиана пустого множества (Ревью R2, R2-2)"
                if med_post is None else None),
            "n_horizon_pairs": len(all_horizons),
            "mean_token_agree_frac": S.rnd(mean_of([r[M]["token_agree_frac"] for r in per_q])),
        }

    # ================= Таблица 4: вторичный state-канал (по ученику) =================
    table4 = {}
    for M in LADDER:
        b2 = [r[M]["B2_dist"] for r in per_q if r[M].get("B2_dist") is not None]
        table4[M] = {
            "mean_B2_dist_S23": S.rnd(mean_of([x["S23"] for x in b2])),
            "mean_B2_dist_S24": S.rnd(mean_of([x["S24"] for x in b2])),
            "n_defined": len(b2),
        }

    # ================= Таблица 5: сравнение RAW -> TEMPLATE (RAW-значения из D12-артефакта) =================
    table5 = None
    if D12_ART.exists():
        d12 = json.loads(D12_ART.read_text(encoding="utf-8"))
        pq12 = d12["per_question"]
        n12 = d12["meta"]["n_q"]
        raw_loop_F = d12["meta"]["counts"]["hit_max_tokens_fp"] / n12
        raw_k0_Q4 = sum(1 for r in pq12 if r["Q4"]["k"] == 0) / len(pq12)
        raw_B0_Q4 = mean_of([r["Q4"]["B0_free_gold"] for r in pq12
                             if r["Q4"].get("B0_free_gold") is not None])
        raw_B0_Q8 = mean_of([r["Q8"]["B0_free_gold"] for r in pq12
                             if r["Q8"].get("B0_free_gold") is not None])
        raw_FP_eq_gold = (sum(1 for r in pq12
                              if r.get("F_value") is not None and r["F_value"] == r["gold"])
                          / len(pq12))
        table5 = {
            "source_RAW": "results/E16s/sb11_splice_d12_r1.json (RAW-носитель, D12-SPLICE, «НЕ результат»)",
            "loop_F": {"RAW": S.rnd(raw_loop_F),
                       "RAW_key": "meta.counts.hit_max_tokens_fp / meta.n_q (7/40)",
                       "TEMPLATE": S.rnd(table1["FP"]["loop_share"])},
            "k0_Q4": {"RAW": S.rnd(raw_k0_Q4),
                      "RAW_key": "count(per_question[*].Q4.k == 0) / 40 (25/40)",
                      "TEMPLATE": S.rnd(table1["Q4"]["k0_share"])},
            "B0_free_gold_Q4": {"RAW": S.rnd(raw_B0_Q4),
                                "RAW_key": "mean(per_question[*].Q4.B0_free_gold, non-null)",
                                "TEMPLATE": S.rnd(table1["Q4"]["B0_free_gold_mean"])},
            "B0_free_gold_Q8": {"RAW": S.rnd(raw_B0_Q8),
                                "RAW_key": "mean(per_question[*].Q8.B0_free_gold, non-null)",
                                "TEMPLATE": S.rnd(table1["Q8"]["B0_free_gold_mean"])},
            "FP_eq_gold": {"RAW": S.rnd(raw_FP_eq_gold),
                           "RAW_key": "count(per_question[*].F_value == gold, non-null) / 40",
                           "TEMPLATE": S.rnd(table1["FP"]["F_eq_gold_share"])},
            "answer_Q13a": ("сменился ли ценный остаток (Q13a): сравнение RAW vs TEMPLATE по ключевым "
                            "скалярам; нарушение предсказания P1/P2 = находка (пререг §5/§8)"),
        }
    else:
        table5 = {"RAW_reference": None,
                  "note": f"D12-артефакт {D12_ART} отсутствует — сравнение RAW->TEMPLATE не собрано"}

    # ================= чек предсказаний P1-P5 (пререг §5; нарушение = НАХОДКА, не гейт-фейл) =================
    med_b_frac = {M: median_of([r[M]["n_corr_needed_frac"] for r in per_q
                                if r[M]["n_corr_needed_frac"] is not None]) for M in LADDER}
    med_A_frac = {M: median_of([r[M]["n_corr_needed_frac_A"] for r in per_q
                                if r[M]["n_corr_needed_frac_A"] is not None]) for M in LADDER}
    loopF_share = mean_of([r["loop_F"] for r in per_q])
    k0_Q4_share = table1["Q4"]["k0_share"]
    b0_Q8 = table1["Q8"]["B0_free_gold_mean"]
    b0_Q4 = table1["Q4"]["B0_free_gold_mean"]

    def _strict_order(med: dict) -> bool | None:
        vals = [med["Q8"], med["Q4"], med["Q3.5"], med["Q3"]]
        if any(v is None for v in vals):
            return None
        return bool(0 < vals[0] < vals[1] < vals[2] < vals[3])

    p3_ordered = _strict_order(med_b_frac)
    p4_ordered = _strict_order(med_A_frac)
    pred_check = {
        "rule": ("нарушение любого предсказания = НАХОДКА (публикуется), не падение гейта "
                 "(пререг §5); статус: PROBE-level"),
        "P1_loop_F_lt_RAW_level": {
            "predicted": "доля loop_F на TEMPLATE < 7/40 = 0.175 (RAW-уровень)",
            "measured": S.rnd(loopF_share),
            "pass": (bool(loopF_share < 7 / 40) if loopF_share is not None else None)},
        "P2_k0_Q4_remeasure": {
            "predicted": "сильного directional-предсказания НЕТ (RAW было 25/40 = 0.625); публикуем полученное",
            "measured": k0_Q4_share,
            "RAW_reference": {"value": 0.625,
                              "source": "results/E16s/sb11_splice_d12_r1.json:count(per_question[*].Q4.k==0)/40"},
            "pass": None},
        "P3_n_corr_frac_dose_order": {
            "predicted": "FP(=0) < Q8 < Q4 < Q3.5 < Q3 (median n_corr_needed_frac по парам с n_corr_needed >= 0)",
            "median_by_student": {M: S.rnd(med_b_frac[M]) for M in LADDER},
            "ordered": p3_ordered},
        "P4_mirror_dose_order": {
            "predicted": "FP(=0) < Q8 < Q4 < Q3.5 < Q3 (median n_corr_needed_frac(FP, путь S_M))",
            "median_by_student": {M: S.rnd(med_A_frac[M]) for M in LADDER},
            "ordered": p4_ordered},
        "P5_B0_free_gold_Q8_gt_Q4": {
            "predicted": "mean B0_free_gold(Q8) > mean B0_free_gold(Q4)",
            "measured_Q8": b0_Q8, "measured_Q4": b0_Q4,
            "pass": (bool(b0_Q8 > b0_Q4) if (b0_Q8 is not None and b0_Q4 is not None) else None)},
    }
    findings = []
    if pred_check["P1_loop_F_lt_RAW_level"]["pass"] is False:
        findings.append("P1 нарушено: loop_F на TEMPLATE >= RAW-уровня (цикл модельно-присущ)")
    if p3_ordered is False:
        findings.append("P3 нарушено: n_corr_needed_frac не упорядочен по дозе (дозовая ось немонотонна на TEMPLATE)")
    if p4_ordered is False:
        findings.append("P4 нарушено: зеркало не упорядочено по дозе")
    if pred_check["P5_B0_free_gold_Q8_gt_Q4"]["pass"] is False:
        findings.append("P5 нарушено: mean B0_free_gold(Q8) <= mean B0_free_gold(Q4)")

    # ================= счётчики для meta =================
    counts = {
        "capped_fp": sum(1 for r in per_q if r["capped_F"]),
        "loop_stop_fp": sum(1 for r in per_q if r["loop_stop_F"]),
        "len_F_zero": sum(1 for r in per_q if r["len_F"] == 0),
        "capped_per_student": {M: sum(1 for r in per_q if r[M]["capped_S"]) for M in LADDER},
        "loop_stop_per_student": {M: sum(1 for r in per_q if r[M]["loop_stop_S"]) for M in LADDER},
        "len_S_zero_per_student": {M: sum(1 for r in per_q if r[M]["len_S"] == 0) for M in LADDER},
        "k_zero_per_student": {M: sum(1 for r in per_q if r[M]["k"] == 0) for M in LADDER},
        "n_corr_minus1_per_student": {M: sum(1 for r in per_q if r[M]["n_corr_needed"] == -1)
                                      for M in LADDER},
        # точки коррекции на НЕнадёжных (усечённых) референсных путях — публикация прозрачности
        "n_corr_points_on_unreliable_ref_per_student": {
            M: sum(len(r[M]["n_corr_positions"]) for r in per_q if r[M].get("ref_unreliable"))
            for M in LADDER},
        "len_diff_pairs": {M: sum(1 for r in per_q if r[M]["len_diff"]) for M in LADDER},
        "ambiguous_extraction": 0,   # извлечение детерминировано — операционального триггера нет
    }

    decision = {
        "machine_status": ("зонд D13-CT («НЕ результат»); НЕТ замороженных правил вердиктов YES/NO "
                           "(пререг-шапка); статус числа: PROBE-level"),
        "q13a_surface_effect": {"numbers": "Таблица 1 (FP-строка) + Таблица 5",
                                "finding": (findings[0] if findings and findings[0].startswith("P1") else None)},
        "q13b_correctability": {"numbers": "Таблица 2 (n_corr_needed_frac) + Таблица 3 (общие длины)"},
        "q13c_mirror": {"numbers": "Таблица 2 (n_corr_needed_frac_A)"},
        "predictions_findings": findings if findings else "нарушений нет",
        "next_step": ("опубликовать числа (артефакт: sb11_d13_ct_r1.json:ключ); оператор решает вопрос "
                      "носителя полной машины SB11 (RAW vs TEMPLATE) — «полный будет с починками» (оператор)"),
        "budget": ("0 (зонд завершён); при необходимости перепуска: 1 повтор этой машины "
                   "(<=200 генераций + ~520 forwards, <=4.5 ч, PEAK <=10 ГБ)"),
    }

    art = {
        "schema": "E16s.sb11.d13.ct.v1",
        "status": "ok",
        "meta": {
            "script": "experiments/e16/e16s_sb11_d13_ct.py", "script_sha": _SHA,
            "git_commit": _COMMIT, "revision": REVISION,
            "seed": "greedy-deterministic (сид не применяется)",
            "wall_s": round(time.time() - _t0, 1),
            "peak_est_gb": PEAK_GB, "peak_rss_gb": round(peak, 3),
            "avail_gb_at_start": round(av, 3),
            "model": MODEL_PATH, "bank": BANK, "n_q": len(per_q), "max_new": MAX_NEW,
            "surface": "TEMPLATE (chat)",
            "surface_definition": ("S.prompt_of = apply_chat_template([{'role':'user','content': q + "
                                   "'\\nAnswer:'}], add_generation_prompt=True, enable_thinking=False) "
                                   "(D12 использовал RAW — изменение пререг §1, подтверждено оператором 22.12)"),
            "max_new_note": ("256 передаётся ЯВНО в каждую генерацию (дефолт S.gen_greedy = 192 = тихий "
                             "дрейф; F-D13CT-R1-6); gen_greedy_d13 = копия тела S.gen_greedy + LoopStopTail "
                             "(замороженный §7(c) требует loop-stop в точке генерации)"),
            "loop_stop_rule": (f"n = {LOOP_STOP_NGRAM}: последние {LOOP_STOP_NGRAM * LOOP_STOP_REPS} токенов "
                               f"последовательности = {LOOP_STOP_REPS} НЕПЕРЕКРЫВАЮЩИХСЯ повторов одной "
                               f"{LOOP_STOP_NGRAM}-граммы -> останов генерации (пререг §7(c), оператор R1b; "
                               "«неперекрывающиеся» — Ревью R2, R2-4); флаг loop_stop отдельно от capped и EOS"),
            "answer_extractor": ("last_number: последнее совпадение regex r'-?\\d+(?:\\.\\d+)? в тексте "
                                 "ответа; нет совпадений -> null (UNEXTRACTED). Дословно D12 (пререг §3.5)"),
            "n_corr_rule": ("n_corr_needed(M,p) = число позиций j ∈ [0,len_F), где «свой» токен M (argmax "
                            "логитов, обусловленных (prompt + F_p[0..j-1])) != F_p[j]; -1 <=> F_p сам не "
                            "завершается (capped_F OR loop_stop_F); числа по усечённому пути = "
                            "n_corr_needed_trunc (ref_unreliable=true); len_F = 0 -> не определён (пара "
                            "исключена из таблиц 2/3) (пререг §3.2)"),
            "greedy_equivalence_note": ("Свойство пререг §3.2 (проверено Ревью R1/R2): в greedy итеративная "
                                        "процедура оператора «в точке расхождения заменить на токен "
                                        "референса и продолжить» эквивалентна одному teacher-forced проходу "
                                        "вдоль F_p; гибридная траектория в этом построении не существует"),
            "number_status": "PROBE-level (один скрипт, один носитель TEMPLATE, greedy) — не paper-level",
            "prereg": TZ_PREREG, "tz_line": TZ_LINE,
            "student_models_measured": LADDER,
            "counts": counts,
            "cost_estimate": {"measured_s_per_generation_RAW": 13.2,
                              "measure_source": "smoke-лог CALIBNULL (18.12), пререг §1 (RAW-cap=128)",
                              "max_generations": ("200 свободных + teacher-forced/readout forwards: "
                                                  "4 ученика x (forward M на F_p + forward FP на S_M) "
                                                  "+ 1 общий forward FP на F_p + 1 G0 = ~10/вопрос "
                                                  "(вывод из протокола, пререг §9)")},
            "torch": torch.__version__,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "started_utc_note": ("поле = время ПИСИ артефакта, НЕ старт машины (урок D12 F13); "
                                 "истинный старт = время писи артефакта - wall_s"),
            "marker": "SB11_D13_DONE",
        },
        "gates": gates,
        "dose": dose_report,
        "prerogated_references": {
            "dose_table": {M: DOSE_TABLE[M] for M in LADDER},
            "raw_reference_values": (table5 if table5 else None),
        },
        "tables": {
            "table1_free_baseline": table1,
            "table2_corrections": table2,
            "table3_common_lengths": table3,
            "table4_state_channel": table4,
            "table5_raw_vs_template": table5,
        },
        "statistics": {
            "predictions_check": pred_check,
            "median_n_corr_needed_frac_by_student": {M: S.rnd(med_b_frac[M]) for M in LADDER},
            "median_n_corr_needed_frac_A_by_student": {M: S.rnd(med_A_frac[M]) for M in LADDER},
        },
        "per_question": [_strip_states(r) for r in per_q],
        "decision": decision,
    }
    artifact_io.dump_json_atomic(S.clean(art), str(OUT))
    _log(f"артефакт {OUT} findings={findings if findings else 'нет'}")
    finish_trackio("ok")
    print("SB11_D13_DONE", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="E16s SB11 D13-CT R1")
    ap.add_argument("--selftest", action="store_true", help="проверка без модели")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    try:
        return run(a)
    except Exception as E:                                        # noqa: BLE001
        _log(f"FATAL {type(E).__name__}: {E}")
        traceback.print_exc()
        finish_trackio("crash")
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
