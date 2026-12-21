#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E16s SB11 / D12-SPLICE R1 — зеркальный сплайс: «hostility» и «correctability» (зонд, «НЕ результат»).

Пре-рег: `docs/dynamic/TZ_SB11_D12_SPLICE_R1.md` (ЗАМОРОЖЕНО 21.12, подтверждение оператора).
Родитель: `docs/TZ_E16S_SB11_TRJREPAIR.md` §1/§8a. Семейство зондов D8–D11:
`docs/dynamic/TZ_SB11_CALIBNULL_R1.md` §5a (якоря: d_tf(Q8)=0.9496, d_tf(Q4)=16.9209,
«другой путь»=36.1122 S23).

Машина (пре-рег §3): на вопрос p, ученика M:
  F_p   = свободный greedy-ответ FP (один раз, переиспользуется всеми учениками);
  S_M,p = свободный greedy-ответ M;
  k(p,M) = первый индекс токена, где S_M[p][k] != F_p[k] (None = k = infinity:
           пути бит-идентичны на общей длине — сплайс вырождается, наблюдаемые null);
  плечо A (hostility): ЧИТАЕТ FP: H_A = F_p[0..k-1] + S_M[p][k], далее FP продолжает
           СВОИМ greedy до EOS или max_tokens;
  плечо B (correctability): ЧИТАЕТ M: H_B = S_M[p][0..k-1] + F_p[k] (= F_p[0..k],
           префикс общий), далее M продолжает СВОИМ greedy;
  контроли C0 (FP на F_p -> d = 0.0 точно), C1 (M на S_M vs FP на F_p),
  C2 (FP teacher-forced по ВСЕМ токенам S_M vs FP на F_p); B0_free_gold(M,p).

Носитель (пре-рег §1): поверхность RAW «question + \\nAnswer:» (БЕЗ chat-template),
greedy (детерминированно), max_tokens = 128, пространства S23 = qwen_rmsnorm(hs[23], 1 + in_ln_23),
S24 = hs[24] (S.readout — один код-источник с шаг-0/CALIBNULL), метрика d_fwd родителя §8a
(S.d_fwd; «длиннее ветки — лишние шаги прилепляются к v_{L-1}» выполнено постройкой:
домен поиска sужается до [v_{L-1}]).

fake_quant — побайтовая копия e16s_sb2_extract.py (L165-178), как предписано пре-рег §6.2.
Квантуются веса Linear кроме embed_tokens/lm_head (конвенция S.quant_targets(with_embed=False);
соответствует дозам sb8_trajlens_gen_disc.json: 186 тензоров, embed_max_dev_vs_fp = 0.0).

Этапы (пре-рег §6.1): --stage1 = вопросы с индексами 0,1,2 -> /tmp («НЕ результат»);
по умолчанию = весь банк N=40 -> results/E16s/sb11_splice_d12_r1.json.

Запуск (только так; G7 — коммит скрипта ДО запуска):
    setsid nohup ./run_one.sh sb11_splice_d12_r1 \
      ".venv/bin/python -u experiments/e16/e16s_sb11_splice_d12.py" &
Дешёвая самопроверка без модели:
    .venv/bin/python -u experiments/e16/e16s_sb11_splice_d12.py --selftest
Маркер успешного завершения: SB11_SPLICE_DONE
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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/survivor/work/prism")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/e16"))
sys.path.insert(0, str(ROOT / "experiments/at8"))

from prism.infra import artifact_io                    # noqa: E402  G9: импорт ядра
import e16s_sb11_step0_lens as S                       # noqa: E402  один код-источник (readout/d_fwd/gammas)

MODEL_PATH = S.MODEL_PATH
BANK = S.BANK
HS_IDX = S.HS_IDX                 # {"S23": 23, "S24": 24}
GROUP = 128
MAX_NEW = 128                     # пре-рег §1: max_tokens = 128 (НЕ S.MAX_NEW=192 — там AT8_7-носитель)
REVISION = "r1"
OUT = ROOT / "results/E16s/sb11_splice_d12_r1.json"
OUT_STAGE1 = Path("/tmp/sb11_splice_d12_stage1.json")
LOG_PATH = ROOT / "logs/SB11/sb11_splice_d12_r1.log"
LOG_PATH_STAGE1 = Path("/tmp/sb11_splice_d12_stage1.log")
TRACK_NAME = "exp11_sb11_splice_d12_r1"
TZ_PREREG = "docs/dynamic/TZ_SB11_D12_SPLICE_R1.md"
TZ_LINE = "docs/TZ_E16S_SB11_TRJREPAIR.md"
N_Q = 40                          # пре-рег §1: ВЕСЬ банк
STAGE1_IDX = [0, 1, 2]            # пре-рег §6.1 этап 1 (те же, что D10v2)
LADDER = ["Q8", "Q4", "Q3.5", "Q3"]
ANCHOR_A2_S23 = 36.1122           # пре-рег §5a блок D10v2 «другой путь» mean (вписан ДО прогона)
N_MIN = 10                        # пре-рег §5 (Ревью R1 #4)
PEAK_GB = 8.0                     # пре-рег §9: модель fp32 ~3.2G + ученик in-place ~3.2G + состояния/логиты
MIN_AVAIL_GB = 12.0               # PEAK + 4 (правило 7)
TEXT_KEEP = 300
# Таблица доз (пре-рег §2; источники — артефакты, не память):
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
DOSE_TOL = 0.05                   # пре-рег §4 G-dose: отклонение <= 5%
# Прорегистрированные справочные числа D10v2 (S23) — для профиля при G-div fail и для §8:
REF_DTF_S23 = {"Q8": 0.9496, "Q4": 16.9209, "other_path": 36.1122,
               "src": "docs/dynamic/TZ_SB11_CALIBNULL_R1.md §5a (D10v2, RAW, 3 вопроса, 18.12)"}
REF_D8_C1_S23 = 42.80             # D8 mean d_null S23 RAW N=4 (пре-рег §5a) — сравнительная базовая линия C1
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_t0 = time.time()
_LOG_FH = None


def _log(s: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}|{round(time.time() - _t0, 1)}s] {s}"
    print(line, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


# ---------------- fake_quant: ПОБАЙТОВАЯ КОПИЯ e16s_sb2_extract.py L165-178 (пре-рег §6.2) ---
def fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    assert w.dim() == 2, f"ожидался 2D вес, получено {tuple(w.shape)}"
    assert bits >= 2, (f"bits={bits} < 2: qmax = 0 ⇒ scale = inf ⇒ 0·inf = NaN "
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


def raw_prompt_ids(tk, q: str):
    """Поверхность RAW (пре-рег §1): «question + \\nAnswer:», БЕЗ chat-template
    (S.prompt_of — CHAT-поверхность шаг-0, здесь НЕ используется)."""
    text = q + "\nAnswer:"
    ids = tk(text, add_special_tokens=False)["input_ids"]
    return ids, text


def last_number(text: str):
    """Оператор извлечения финального ответа (пре-рег §3.4/§7(e), фиксируется в
    meta.answer_extractor): ПОСЛЕДНЕЕ число в тексте (regex NUM_RE). Нет чисел -> None."""
    m = NUM_RE.findall(text or "")
    if not m:
        return None
    v = m[-1]
    return float(v) if "." in v else int(v)


def first_diff(a, b):
    """k(p,M): первый индекс j < min(len(a), len(b)), где a[j] != b[j]; None = k = infinity
    (путь бит-идентичен на общей длине; если длины различаются — сплайс невырожден
    операционно невозможен, пара помечается k=None + len_diff в meta-счётах)."""
    n = min(len(a), len(b))
    for j in range(n):
        if a[j] != b[j]:
            return j
    return None


def resync_stay(new_ans, ref_ans, k):
    """A1/B1 (операционализация публикуется в meta): позиции выровнены по АБСОЛЮТНОМУ
    индексу в последовательности токенов ответа (промпт общий по построению).
    resync = первый j > k, где new_ans[j] == ref_ans[j] (по общему диапазону);
    stay   = 1 ⟺ от точки resync ВСЕ токены до min(len) совпадают (ре-синк и «остался»).
    Нет ни одного совпадения -> (None, 0)."""
    lo = k + 1
    hi = min(len(new_ans), len(ref_ans))
    resync = None
    for j in range(lo, hi):
        if new_ans[j] == ref_ans[j]:
            resync = j
            break
    if resync is None:
        return None, 0
    stay = 1 if all(new_ans[j] == ref_ans[j] for j in range(resync, hi)) else 0
    return resync, stay


def classify(value, fp_value, gold):
    """A3_class по ЦЕННОСТИ (пре-рег §3.4): SAME_VALUE / GOLD_NOT_FP / WRONG / UNEXTRACTED.
    FP_REF_UNEXTRACTED — вырожденный кейс: у самого FP на F_p числа нет."""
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
    исходные веса свежезагруженной инстанции (до модификации)."""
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


def verdict_5_1(med_b2, med_c1):
    if med_b2 is None or med_c1 is None:
        return "UNANSWERABLE"
    return "ANSWER_YES" if med_b2 < med_c1 else "ANSWER_NO"


def verdict_5_2(med_a2):
    if med_a2 is None:
        return "UNANSWERABLE"
    return "ANSWER_YES" if med_a2 < ANCHOR_A2_S23 else "ANSWER_NO"


def verdict_5_3(med_a2: dict, med_b2: dict):
    """пре-рег §5.3 + Ревью R4 N1 («выпавшая ступенька»). med_a2/med_b2: {M: float|None}.
    Возврат: (verdict, rung_missing, ordering_A2|None, ordering_B2|None)."""
    rung_missing = [M for M in LADDER if med_a2[M] is None]
    computable = [M for M in LADDER if med_a2[M] is not None]
    if len(computable) < 2:
        return "UNANSWERABLE", rung_missing, None, None
    a2v = [med_a2[M] for M in computable]
    b2v = [med_b2[M] for M in computable]
    a2_ok = all(a2v[i] < a2v[i + 1] for i in range(len(a2v) - 1))
    b2_ok = all(b2v[i] < b2v[i + 1] for i in range(len(b2v) - 1))
    return ("ANSWER_YES" if (a2_ok and b2_ok) else "ANSWER_NO"), rung_missing, a2_ok, b2_ok


def selftest() -> int:
    """Гейты известных ответов БЕЗ модели (RULES_EXPERIMENT п.11d/20): метрика d_fwd,
    fake_quant, извлечение, k-детекция, resync/stay, классификация, правила вердиктов."""
    g = {}

    # --- d_fwd = S.d_fwd (родитель §8a дословно; «длиннее -> прилепляется к v_{L-1}» постройке) ---
    ident = S.d_fwd(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[1.0, 2.0], [3.0, 4.0]]))
    g["d_fwd_identity_zero"] = {"d": ident, "expected": 0.0, "pass": bool(ident == 0.0)}
    # T длиннее b: третий шаг T=[2] прилепляется к v_{L-1}=[1] -> d = (0+0+1)/3
    d_long = S.d_fwd(np.array([[0.0], [1.0], [2.0]]), np.array([[0.0], [1.0]]))
    g["d_fwd_longer_attaches_last"] = {"d": d_long, "expected": 1.0 / 3.0,
                                       "pass": bool(abs(d_long - 1.0 / 3.0) < 1e-12)}
    # Время не отматывается: T=[[0],[10]], b=[[10],[0]]: u0->v1 (0), u1 с j>=1: только v1 -> 10. d=5 (не 0)
    d_nb = S.d_fwd(np.array([[0.0], [10.0]]), np.array([[10.0], [0.0]]))
    g["d_fwd_no_backtracking"] = {"d": d_nb, "expected": 5.0, "pass": bool(abs(d_nb - 5.0) < 1e-12)}
    # T короче b: суффикс b не используется
    d_short = S.d_fwd(np.array([[0.0], [5.0]]), np.array([[0.0], [1.0], [5.0]]))
    g["d_fwd_shorter_suffix_unused"] = {"d": d_short, "expected": 0.0, "pass": bool(d_short == 0.0)}

    # --- fake_quant known-answer (gen1 G4 / ladder G4) ---
    w_known = torch.tensor([[7.0, -7.0]], dtype=torch.float32)
    q_known = fake_quant(w_known, bits=4, group=2)
    dev = float((q_known - w_known).abs().max())
    g["fake_quant_on_grid"] = {"max_dev": dev, "expected": 0.0, "pass": bool(dev == 0.0)}
    w_zero = torch.zeros(4, 8, dtype=torch.float32)
    g["fake_quant_zeros"] = {"max": float(fake_quant(w_zero, 3, 4).abs().max()),
                             "expected": 0.0, "pass": bool(fake_quant(w_zero, 3, 4).abs().max() == 0.0)}
    # формула rel на toy-тензоре: rel = ||w_new - w||/||w||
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

    # --- resync_stay ---
    x0, x1, x2, x3, x4, y = 101, 102, 103, 104, 105, 999
    rs1 = resync_stay([x0, y, x2, x3], [x0, x1, x2, x3], 1)      # ре-синк на 2 и остался
    rs2 = resync_stay([x0, y, x2, x4], [x0, x1, x2, x3], 1)      # ре-синк на 2, но ушёл снова
    rs3 = resync_stay([x0, y, 777, x3], [x0, x1, x2, x3], 1)     # ре-синк на 3 (catch-up)
    rs4 = resync_stay([x0, y, 777, 888], [x0, x1, x2, x3], 1)    # ни одного совпадения
    g["resync_stay"] = {
        "case1": rs1, "expected1": (2, 1),
        "case2": rs2, "expected2": (2, 0),
        "case3": rs3, "expected3": (3, 1),
        "case4": rs4, "expected4": (None, 0),
        "pass": bool(rs1 == (2, 1) and rs2 == (2, 0) and rs3 == (3, 1) and rs4 == (None, 0))}

    # --- classify (A3_class) ---
    cl_cases = [((29, 29, 29), "SAME_VALUE"), ((31, 10, 31), "GOLD_NOT_FP"),
                ((7, 29, 31), "WRONG"), ((None, 29, 31), "UNEXTRACTED"),
                ((29, None, 31), "FP_REF_UNEXTRACTED"), ((31, 31, 29), "SAME_VALUE")]
    cl_pass = all(classify(*abc) == name for abc, name in cl_cases)
    g["classify"] = {"cases": cl_cases, "pass": bool(cl_pass)}

    # --- правила вердиктов (пре-рег §5, включая N1 «выпавшая ступенька») ---
    g["v51"] = {"yes": verdict_5_1(10.0, 20.0), "no": verdict_5_1(25.0, 20.0),
                "unans": verdict_5_1(None, 20.0),
                "pass": bool(verdict_5_1(10.0, 20.0) == "ANSWER_YES"
                             and verdict_5_1(25.0, 20.0) == "ANSWER_NO"
                             and verdict_5_1(None, 20.0) == "UNANSWERABLE")}
    g["v52"] = {"below": verdict_5_2(30.0), "above": verdict_5_2(40.0),
                "pass": bool(verdict_5_2(30.0) == "ANSWER_YES"
                             and verdict_5_2(40.0) == "ANSWER_NO"
                             and verdict_5_2(ANCHOR_A2_S23) == "ANSWER_NO")}
    # N1: Q8 выпал (null), остальные упорядочены -> YES + rung_missing=[Q8], НЕ форсирует NO
    v3a, rm_a, a2ok, b2ok = verdict_5_3({"Q8": None, "Q4": 5.0, "Q3.5": 7.0, "Q3": 9.0},
                                        {"Q8": None, "Q4": 10.0, "Q3.5": 12.0, "Q3": 15.0})
    # нарушение упорядочения A2 -> NO
    v3b, _rm_b, _x, _y = verdict_5_3({"Q8": None, "Q4": 5.0, "Q3.5": 9.0, "Q3": 7.0},
                                     {"Q8": None, "Q4": 10.0, "Q3.5": 12.0, "Q3": 15.0})
    # < 2 вычислимых -> UNANSWERABLE
    v3c, rm_c, _z, _w = verdict_5_3({"Q8": None, "Q4": 5.0, "Q3.5": None, "Q3": None},
                                    {"Q8": None, "Q4": 10.0, "Q3.5": None, "Q3": None})
    g["v53_rung_missing"] = {
        "ordered_yes": v3a, "rung_missing": rm_a, "ordering": (a2ok, b2ok),
        "violation": v3b, "less_than_two": v3c, "less_than_two_rung_missing": rm_c,
        "pass": bool(v3a == "ANSWER_YES" and rm_a == ["Q8"] and a2ok and b2ok
                     and v3b == "ANSWER_NO" and v3c == "UNANSWERABLE" and rm_c == ["Q8", "Q3.5", "Q3"])}

    # --- gold_value (банк q0-q2: 29/31/16 — пре-рег §6.1) ---
    gv_pass = (S.gold_value("24-7+12") == 29 and S.gold_value("8*5-9") == 31
               and S.gold_value("3*9-11") == 16)
    g["gold_value_bank3"] = {"values": [S.gold_value("24-7+12"), S.gold_value("8*5-9"),
                                        S.gold_value("3*9-11")],
                             "expected": [29, 31, 16], "pass": bool(gv_pass)}

    bad = [k for k, v in g.items() if not v.get("pass", True)]
    for k, v in g.items():
        _log(f"selftest {k}: {json.dumps(v, ensure_ascii=False, default=str)[:160]}")
    _log(f"selftest _all_pass: {not bad}")
    print("SB11_SPLICE_SELFTEST " + ("ALL_PASS" if not bad else "FAIL:" + ",".join(bad)),
          flush=True)
    return 0 if not bad else 1


# ---------------- trackio (G15; локальный вызов, а не делег — как в CALIBNULL) ----------------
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
    """а — namespace argparse (stage1). Stage1 = вопросы 0,1,2 -> /tmp («НЕ результат»)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    global _LOG_FH
    stage1 = bool(a.stage1)
    log_path = LOG_PATH_STAGE1 if stage1 else LOG_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _LOG_FH = open(log_path, "a", encoding="utf-8")

    _log(f"D12-SPLICE {REVISION}{' (STAGE1)' if stage1 else ''}: самопроверка без модели")
    st = selftest()
    if st != 0:
        _log("самопроверка упала — прогон запрещён")
        finish_trackio("fail")
        return 2

    # ---- G-ram (пре-рег §4): free RAM >= PEAK + 4 ДО загрузки ----
    av = S.avail_gb()
    g_ram = {"avail_gb": round(av, 3), "threshold_gb": MIN_AVAIL_GB,
             "pass": bool(av >= MIN_AVAIL_GB),
             "scenario": ("не хватило => последовательная загрузка моделей (она и есть режим этой "
                          "машины: FP резидент + один ученик за раз); числам не вредит")}
    if not g_ram["pass"]:
        _log(f"G-ram: avail={av:.1f}G < {MIN_AVAIL_GB}G — режим последовательной загрузки "
             f"(это и есть наш режим; продолжаем, публикуем avail)")

    bank = json.loads(Path(BANK).read_text(encoding="utf-8"))
    idxs = STAGE1_IDX if stage1 else list(range(N_Q))
    qs = [(bank[i], i) for i in idxs]          # (запись, индекс в банке)
    _log(f"банк {len(bank)} записей, взято {len(qs)} вопросов (индексы {idxs[:5]}...)"
         if len(idxs) > 5 else f"банк {len(bank)} записей, взято {len(qs)} (индексы {idxs})")

    init_trackio(TRACK_NAME + ("_stage1" if stage1 else ""), {
        "device": "cpu", "model": MODEL_PATH, "revision": REVISION,
        "script_sha": _SHA, "git_commit": _COMMIT, "log": str(log_path),
        "seed": "greedy-deterministic (сид не применяется)",
        "n_q": len(qs), "max_new": MAX_NEW, "surface": "RAW",
        "anchor_a2_s23": ANCHOR_A2_S23, "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage1": stage1})

    tk = AutoTokenizer.from_pretrained(MODEL_PATH)
    gam = S.load_gammas_step0()

    # ============================ фаза FP (учитель + референс) ============================
    _log(f"загрузка FP {MODEL_PATH} (fp32)...")
    fp_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
    _log(f"FP загружен rss={S.rss_gb():.2f}G")
    peak = S.rss_gb()

    per_q = []
    for (rec_bank, bi) in qs:
        q, gold_expr = rec_bank[0], rec_bank[1]
        prompt_ids, prompt_text = raw_prompt_ids(tk, q)
        gold = S.gold_value(gold_expr)
        F_tokens, F_text, F_cap, _h = S.gen_greedy(fp_model, tk, prompt_ids, MAX_NEW)
        fp_value = last_number(F_text)
        full_F = prompt_ids + F_tokens
        if len(F_tokens) > 0:
            pts_F, _mF = S.readout(fp_model, full_F, len(prompt_ids), gam)
        else:
            pts_F = None          # вырожденный пустой ответ: d-каналы null, счёт публикуется
        per_q.append({
            "idx": bi, "q": q, "gold_expr": gold_expr, "gold": gold,
            "prompt_text": prompt_text, "prompt_len": len(prompt_ids),
            "_prompt_ids": prompt_ids,
            "F_tokens": F_tokens, "F_text": F_text[:TEXT_KEEP], "F_value": fp_value,
            "F_hit_cap": bool(F_cap), "F_n_tokens": len(F_tokens),
            "q1_class": (bool(fp_value is not None and fp_value != gold)
                         if fp_value is not None else None),
            "_pts_F": pts_F,
        })
        peak = max(peak, S.rss_gb())
        _log(f"FP q{bi}: n={len(F_tokens)} value={fp_value} gold={gold} "
             f"hit_cap={bool(F_cap)} rss={peak:.2f}G")
    tio_stage("phase_FP")

    # ---- G0 known-answer (пре-рег §4): C0 = FP на чистой F_p -> d_fwd = 0.0 ТОЧНО ----
    r0 = per_q[0]
    # F-SCR-R1-5 (второй порядок, латентная робастность): вырожденный F_p = 0 токенов —
    # C0 по построению не определена; vacuous pass с пометкой (практически недостижимо)
    if r0["_pts_F"] is None:
        c0 = None
        g0_pass = True
    else:
        pts_F_again, _mF2 = S.readout(fp_model, r0["_prompt_ids"] + r0["F_tokens"],
                                r0["prompt_len"], gam)
        c0 = {sp: float(S.d_fwd(pts_F_again[sp].astype(np.float64),
                                r0["_pts_F"][sp].astype(np.float64))) for sp in HS_IDX}
        g0_pass = all(v == 0.0 for v in c0.values())
    gates = {
        "G0_known_answer": {"C0_dist": ({sp: S.rnd(v) for sp, v in c0.items()} if c0 is not None else None),
                            "vacuous_pass_Fp_empty": bool(c0 is None),
                            "expected": "0.0 точно (fp32, один forward, те же веса и токены)",
                            "pass": bool(g0_pass),
                            "scenario": ("> 0 => недетерминированность съёма (потоки/опы) => "
                                         "машина останавливается, поиск бага, вердикта нет")},
        "G-ram": g_ram,
    }
    if not g0_pass:
        _log(f"G0 УПАЛ: C0_dist={c0} != 0.0 — недетерминированность съёма; машина останавливается")
        gates["G-dose"] = {"skipped": True, "reason": "G0 упал до фазы учеников"}
        _dump_stopped(per_q, gates, stage1, reason="G0_known_answer")
        finish_trackio("stop")
        return 2

    # ---- G-live (пре-рег §4): повторный greedy FP на q0 бит-идентичен ----
    F_tokens_2, _t2, _c2, _h2 = S.gen_greedy(fp_model, tk, r0["_prompt_ids"], MAX_NEW)
    g_live_pass = bool(F_tokens_2 == r0["F_tokens"])
    gates["G-live"] = {"q_idx": 0, "bit_identical": g_live_pass,
                       "n_tokens_run1": len(r0["F_tokens"]), "n_tokens_run2": len(F_tokens_2),
                       "pass": bool(g_live_pass),
                       "scenario": ("расхождение => недетерминизм среды => стоп как в G0")}
    if not g_live_pass:
        _log("G-live УПАЛ: повторный greedy FP не бит-идентичен; машина останавливается")
        _dump_stopped(per_q, gates, stage1, reason="G-live")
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
            _dump_stopped(per_q, gates, stage1, reason=f"G-dose:{M}")
            finish_trackio("stop")
            return 2
        gates.setdefault("G-dose", {})[M] = {"pass": True, **dose_report[M]}
        gates["G-dose"]["tolerance_pct"] = 100.0 * DOSE_TOL
        gates["G-dose"]["scenario"] = ("отклонение > 5% => рассогласование конвенции fake_quant "
                                       "(group/bits/embed) => машина останавливается, поиск бага")

        for r in per_q:
            prompt_ids = r["_prompt_ids"]
            plen = r["prompt_len"]
            F_tokens = r["F_tokens"]
            F_value = r["F_value"]
            gold = r["gold"]
            pts_F = r["_pts_F"]
            Mrec = {"k": None, "len_diff": False}

            # --- свободный ход M ---
            S_tokens, S_text, S_cap, _h = S.gen_greedy(model_M, tk, prompt_ids, MAX_NEW)
            s_value = last_number(S_text)
            Mrec["S_n_tokens"] = len(S_tokens)
            Mrec["S_text"] = S_text[:TEXT_KEEP]
            Mrec["S_value"] = s_value
            Mrec["S_hit_cap"] = bool(S_cap)
            Mrec["B0_free_gold"] = (int(s_value == gold) if s_value is not None else None)
            if len(S_tokens) != len(F_tokens):
                Mrec["len_diff"] = True

            k = first_diff(S_tokens, F_tokens)
            Mrec["k"] = k                      # None = k = infinity

            # --- C1: M на своём свободном пути vs FP на F_p ---
            Mrec["C1_dist"] = None
            if len(S_tokens) > 0 and pts_F is not None:
                pts_M_S, _mMS = S.readout(model_M, prompt_ids + S_tokens, plen, gam)
                Mrec["C1_dist"] = {sp: S.rnd(float(S.d_fwd(pts_M_S[sp].astype(np.float64),
                                                           pts_F[sp].astype(np.float64))))
                                   for sp in HS_IDX}
            # --- C2: FP teacher-forced по ВСЕМ токенам S_M vs FP на F_p ---
            Mrec["C2_dist"] = None
            if len(S_tokens) > 0 and pts_F is not None:
                pts_F_S, _mFS = S.readout(fp_model, prompt_ids + S_tokens, plen, gam)
                Mrec["C2_dist"] = {sp: S.rnd(float(S.d_fwd(pts_F_S[sp].astype(np.float64),
                                                          pts_F[sp].astype(np.float64))))
                                   for sp in HS_IDX}

            caps = [r["F_hit_cap"], bool(S_cap), False, False]
            if k is not None:
                # ============ плечо A (hostility): ЧИТАЕТ FP ============
                forced_A = F_tokens[:k] + [S_tokens[k]]
                gen_A, _tA, cap_A, _hA = S.gen_greedy(fp_model, tk, prompt_ids + forced_A, MAX_NEW)
                caps[2] = bool(cap_A)
                H_A_ans = forced_A + gen_A
                Mrec["H_A_n_tokens"] = len(H_A_ans)
                Mrec["H_A_hit_cap"] = caps[2]
                Mrec["A1_resync"] = None
                Mrec["A1_stay"] = None
                Mrec["A2_dist"] = None
                Mrec["A3_value"] = None
                Mrec["A3_class"] = None
                if len(H_A_ans) > 0 and pts_F is not None:
                    pts_F_HA, _mFHA = S.readout(fp_model, prompt_ids + H_A_ans, plen, gam)
                    Mrec["A2_dist"] = {sp: S.rnd(float(S.d_fwd(pts_F_HA[sp].astype(np.float64),
                                                             pts_F[sp].astype(np.float64))))
                                       for sp in HS_IDX}
                    Mrec["A1_resync"], Mrec["A1_stay"] = resync_stay(H_A_ans, F_tokens, k)
                    a3_value = last_number(tk.decode(H_A_ans, skip_special_tokens=True))
                    Mrec["A3_value"] = a3_value
                    Mrec["A3_class"] = classify(a3_value, F_value, gold)

                # ============ плечо B (correctability): ЧИТАЕТ M ============
                forced_B = S_tokens[:k] + [F_tokens[k]]      # = F_p[0..k], префикс общий
                gen_B, _tB, cap_B, _hB = S.gen_greedy(model_M, tk, prompt_ids + forced_B, MAX_NEW)
                caps[3] = bool(cap_B)
                H_B_ans = forced_B + gen_B
                Mrec["H_B_n_tokens"] = len(H_B_ans)
                Mrec["H_B_hit_cap"] = caps[3]
                Mrec["B1_resync"] = None
                Mrec["B1_stay"] = None
                Mrec["B2_dist"] = None
                Mrec["B2a_dist"] = None
                Mrec["B3_value"] = None
                Mrec["B3_gold"] = None
                Mrec["B3_fp"] = None
                if len(H_B_ans) > 0:
                    pts_M_HB, _mMHB = S.readout(model_M, prompt_ids + H_B_ans, plen, gam)
                    if pts_F is not None:
                        Mrec["B2_dist"] = {sp: S.rnd(float(S.d_fwd(pts_M_HB[sp].astype(np.float64),
                                                                 pts_F[sp].astype(np.float64))))
                                           for sp in HS_IDX}
                    pts_F_HB, _mFHB = S.readout(fp_model, prompt_ids + H_B_ans, plen, gam)
                    Mrec["B2a_dist"] = {sp: S.rnd(float(S.d_fwd(pts_M_HB[sp].astype(np.float64),
                                                              pts_F_HB[sp].astype(np.float64))))
                                        for sp in HS_IDX}
                    Mrec["B1_resync"], Mrec["B1_stay"] = resync_stay(H_B_ans, S_tokens, k)
                    b3_value = last_number(tk.decode(H_B_ans, skip_special_tokens=True))
                    Mrec["B3_value"] = b3_value
                    Mrec["B3_gold"] = (int(b3_value == gold) if b3_value is not None else None)
                    Mrec["B3_fp"] = (int(b3_value == F_value)
                                     if (b3_value is not None and F_value is not None) else None)
            # hit_max_tokens (Ревью R4 N6): чья-либо из ЧЕТЫРЁХ генераций
            # (F_p / S_M / H_A / H_B) уперлась в потолок max_tokens = 128
            Mrec["hit_max_tokens"] = bool(any(caps))
            r[M] = Mrec
            peak = max(peak, S.rss_gb())
            _log(f"{M} q{r['idx']}: k={Mrec['k']} S_n={len(S_tokens)} "
                 f"C1_S23={Mrec['C1_dist']['S23'] if Mrec['C1_dist'] else None} "
                 f"A2_S23={Mrec['A2_dist']['S23'] if Mrec.get('A2_dist') else None} "
                 f"B2_S23={Mrec['B2_dist']['S23'] if Mrec.get('B2_dist') else None}")
        del model_M
        gc.collect()
        tio_stage(f"student_{M}")

    _finish_machine(per_q, gates, dose_report, stage1, av, peak)
    return 0


def _dump_stopped(per_q, gates, stage1: bool, reason: str):
    """Гейт-стоп (G0/G-dose/G-live): артефакт с machine_stopped, вердикта НЕТ (пре-рег §4)."""
    art = {
        "schema": "E16s.sb11.splice.d12.v1",
        "status": "machine_stopped",
        "gate_stop": reason,
        "verdict": None,
        "next_step": "поиск бага по причине, названной упавшим гейтом; перепуск без правки правил",
        "meta": {"script": "experiments/e16/e16s_sb11_splice_d12.py", "script_sha": _SHA,
                 "git_commit": _COMMIT, "revision": REVISION, "stage1": stage1,
                 "wall_s": round(time.time() - _t0, 1), "prereg": TZ_PREREG, "tz_line": TZ_LINE,
                 "marker": "SB11_SPLICE_DONE (НЕ напечатан: машина остановлена)"},
        "gates": gates,
        "per_question": [ _strip_states(r) for r in per_q],
    }
    out = OUT_STAGE1 if stage1 else OUT
    artifact_io.dump_json_atomic(S.clean(art), str(out))
    _log(f"артефакт-стоп {out} gate_stop={reason}")


def _strip_states(r: dict) -> dict:
    out = dict(r)
    out.pop("_pts_F", None)
    out.pop("_prompt_ids", None)
    return out


def _finish_machine(per_q, gates, dose_report, stage1: bool, av: float, peak: float):
    """G-div, правила вердикта §5 (заморожены ДО данных), публикации §5.4,
    чек предсказаний §8, артефакт + маркер."""
    tio_stage("verdicts")
    # ---- G-div (пре-рег §4) ----
    finite_k = {M: [i for i, r in enumerate(per_q) if r[M]["k"] is not None] for M in LADDER}
    g_div_pass = bool(finite_k["Q4"] or finite_k["Q3"])
    gates["G-div"] = {
        "finite_k_counts": {M: len(finite_k[M]) for M in LADDER},
        "pass": bool(g_div_pass),
        "scenario": ("k = infinity для ВСЕХ учеников на всём банке => «улица та же, доза разная» — "
                     "находка, фиксируется; Q12a/Q12b = UNANSWERABLE (сплайс вырождается в E), "
                     "Q12c измеряется через d_tf-лестницу D10v2 (не падение)")}

    # первичный ученик §5.1/§5.2 (порядок приоритета §2 + Ревью R4 N2)
    student_switched = None
    primary = "Q4"
    if len(finite_k["Q4"]) == 0 and len(finite_k["Q3"]) > 0:
        primary = "Q3"
        student_switched = "Q3"
    n_finite_k_q4 = len(finite_k["Q4"])
    n_small_sample = bool(n_finite_k_q4 < N_MIN)

    # база §5.1/§5.2: ОДНО подмножество {k(primary,p) конечен} ∩ {¬hit_max_tokens}
    # (Ревью R2 D.8: обе медианы по одной базе)
    base51 = [i for i in finite_k[primary]
              if (not per_q[i][primary]["hit_max_tokens"])
              and per_q[i][primary].get("B2_dist") is not None
              and per_q[i][primary].get("C1_dist") is not None]
    med_B2 = median_of([per_q[i][primary]["B2_dist"]["S23"] for i in base51])
    med_C1 = median_of([per_q[i][primary]["C1_dist"]["S23"] for i in base51])
    # справочная медиана C1_dist по ВСЕМ вопросам (пре-рег §5 «база медиан»)
    med_C1_all = median_of([r[primary]["C1_dist"]["S23"] for r in per_q
                            if r[primary].get("C1_dist") is not None])
    if (len(finite_k["Q4"]) == 0 and len(finite_k["Q3"]) == 0) or not base51:
        v51 = "UNANSWERABLE"
    else:
        v51 = verdict_5_1(med_B2, med_C1)

    med_A2 = median_of([per_q[i][primary]["A2_dist"]["S23"] for i in base51
                        if per_q[i][primary].get("A2_dist") is not None])
    v52 = verdict_5_2(med_A2) if (len(finite_k[primary]) > 0 or student_switched) else "UNANSWERABLE"

    # ---- §5.3: профиль лестницы (каждый M по СВОЕМУ подмножеству — Ревью R3 E1) ----
    med_a2_s23, med_b2_s23, med_a2_s24, med_b2_s24 = {}, {}, {}, {}
    for M in LADDER:
        baseM = [i for i in finite_k[M] if not per_q[i][M]["hit_max_tokens"]]
        med_a2_s23[M] = median_of([per_q[i][M]["A2_dist"]["S23"] for i in baseM
                                   if per_q[i][M].get("A2_dist") is not None])
        med_b2_s23[M] = median_of([per_q[i][M]["B2_dist"]["S23"] for i in baseM
                                   if per_q[i][M].get("B2_dist") is not None])
        med_a2_s24[M] = median_of([per_q[i][M]["A2_dist"]["S24"] for i in baseM
                                   if per_q[i][M].get("A2_dist") is not None])
        med_b2_s24[M] = median_of([per_q[i][M]["B2_dist"]["S24"] for i in baseM
                                   if per_q[i][M].get("B2_dist") is not None])
    v53, rung_missing, a2_ok, b2_ok = verdict_5_3(med_a2_s23, med_b2_s23)

    # ---- §5.4: бинарные каналы и срезы (публикация) на вопросах с конечным k(primary) ----
    base54 = list(finite_k[primary])
    def _share(field):
        vals = [per_q[i][primary][field] for i in base54 if per_q[i][primary].get(field) is not None]
        return (float(np.mean(vals)) if vals else None), len(vals)
    sh_a1, n_a1 = _share("A1_stay")
    sh_b1, n_b1 = _share("B1_stay")
    sh_b3g, n_b3g = _share("B3_gold")
    sh_b3fp, n_b3fp = _share("B3_fp")
    cells = {}
    n_unextracted_cells = 0
    n_ikr = 0
    for i in base54:
        mrec = per_q[i][primary]
        a3 = mrec.get("A3_class")
        if a3 == "SAME_VALUE":
            n_ikr += 1
        if not mrec.get("A2_dist") or a3 is None:
            continue
        if a3 not in ("SAME_VALUE", "GOLD_NOT_FP", "WRONG"):
            n_unextracted_cells += 1      # UNEXTRACTED исключён из клеток (Ревью R2 D.9)
            continue
        row = "A2_lt_36.1122" if mrec["A2_dist"]["S23"] < ANCHOR_A2_S23 else "A2_ge_36.1122"
        cells[f"{row} x {a3}"] = cells.get(f"{row} x {a3}", 0) + 1
    ikR_share = (float(n_ikr / len(base54)) if base54 else None)
    # парная медиана разности (Ревью R4 N3)
    med_delta = median_of([per_q[i][primary]["B2_dist"]["S23"] - per_q[i][primary]["C1_dist"]["S23"]
                           for i in base51])

    # ---- срез q1-класса (FP != gold) ----
    n_q1 = sum(1 for r in per_q if r["q1_class"] is True)
    n_fp_eq_gold = sum(1 for r in per_q if r["q1_class"] is False)
    # §5.1-медианы на подмножестве «FP = gold» (обязательный срез, публикация)
    base51_fpg = [i for i in base51 if per_q[i]["q1_class"] is False]
    med_B2_fpg = median_of([per_q[i][primary]["B2_dist"]["S23"] for i in base51_fpg])
    med_C1_fpg = median_of([per_q[i][primary]["C1_dist"]["S23"] for i in base51_fpg])
    med_A2_fpg = median_of([per_q[i][primary]["A2_dist"]["S23"] for i in base51_fpg
                            if per_q[i][primary].get("A2_dist") is not None])

    # ---- корреляции каналов (пре-рег §8 ортогональность: проверяемое утверждение) ----
    ORD = {"SAME_VALUE": 0, "GOLD_NOT_FP": 1, "WRONG": 2}
    chan_names = ["A2_dist_S23", "B2_dist_S23", "B2a_dist_S23", "A3_class_ord",
                  "B3_gold", "B1_stay", "A1_stay"]
    rows_c = []
    # F-SCR-R1-1 (обязательная, код-ревью R1): ТЗ §8 «матрица корреляций ПО БАНКУ» —
    # не по base51, а по всем строкам банка; строка входит, если все 7 каналов primary
    # определены (строки с k=inf/UNEXTRACTED отпадают по None-проверке).
    for i in range(len(per_q)):
        mrec = per_q[i][primary]
        a3 = mrec.get("A3_class")
        if a3 not in ORD:
            continue
        row = [mrec["A2_dist"]["S23"] if mrec.get("A2_dist") else None,
               mrec["B2_dist"]["S23"] if mrec.get("B2_dist") else None,
               mrec["B2a_dist"]["S23"] if mrec.get("B2a_dist") else None,
               ORD[a3], mrec.get("B3_gold"), mrec.get("B1_stay"), mrec.get("A1_stay")]
        if any(v is None for v in row):
            continue
        rows_c.append(row)
    corr = None
    if len(rows_c) >= 3:
        C = np.corrcoef(np.asarray(rows_c, dtype=np.float64).T)
        corr = {"channels": chan_names, "n_rows": len(rows_c),
                "matrix": [[S.rnd(float(C[r][c]), 4) if np.isfinite(C[r][c]) else None
                            for c in range(len(chan_names))]
                           for r in range(len(chan_names))],
                "nan_policy": "NaN (канал с нулевой дисперсией) -> null"}

    # ---- чек предсказаний ДО прогона (пре-рег §8; нарушение = находка, не падение гейта) ----
    q8_a2 = med_a2_s23.get("Q8")
    q4_a2 = med_a2_s23.get("Q4")
    q3_a2 = med_a2_s23.get("Q3")
    q4_b2 = med_b2_s23.get("Q4")
    pred_check = {
        "C0_dist_zero": {"predicted": 0.0,
                         "measured_S23": gates["G0_known_answer"]["C0_dist"]["S23"],
                         "pass": bool(gates["G0_known_answer"]["C0_dist"]["S23"] == 0.0)},
        "E_rung_Q8_S23": {"predicted_ref": REF_DTF_S23["Q8"],
                          "source": "pre-reg §5a D10v2 d_tf(Q8) mean (3 вопроса)",
                          "note": ("строка = референс E-ступеньки (Ревью R1 #2): B2_dist(Q8) при "
                                   "k = infinity НЕ определена (null по §3.3) — сплайс вырожден")},
        "B2_dist_Q4_S23_range": {"predicted": f"[{REF_DTF_S23['Q4']}; {ANCHOR_A2_S23}] S23",
                                 "measured_median": S.rnd(q4_b2),
                                 "in_range": (bool(REF_DTF_S23["Q4"] <= q4_b2 <= ANCHOR_A2_S23)
                                              if q4_b2 is not None else None)},
        "A2_dist_Q8_S23_lt5": {"predicted": "< 5 S23 (условное: при отсутствии конечных k у Q8 — null, Ревью R1 #2)",
                               "measured": S.rnd(q8_a2),
                               "pass": (bool(q8_a2 < 5.0) if q8_a2 is not None else None)},
        "A2_dist_Q4_S23_lt_anchor": {"predicted": f"< {ANCHOR_A2_S23} S23",
                                     "measured": S.rnd(q4_a2),
                                     "pass": (bool(q4_a2 < ANCHOR_A2_S23) if q4_a2 is not None else None)},
        "A2_ordering_Q8_Q4_Q3": {"predicted": "Q8 < Q4 < Q3 (предсказание, не гейт)",
                                 "measured": [S.rnd(q8_a2), S.rnd(q4_a2), S.rnd(q3_a2)],
                                 "ordered": (bool(q8_a2 is not None and q4_a2 is not None
                                                  and q3_a2 is not None
                                                  and q8_a2 < q4_a2 < q3_a2)
                                             if None not in (q8_a2, q4_a2, q3_a2) else None)},
        "B1_stay_Q4_ge50pct": {"predicted": ">= 50% вопросов с конечным k",
                               "measured_share": S.rnd(sh_b1),
                               "pass": (bool(sh_b1 >= 0.5) if sh_b1 is not None else None)},
    }

    # ---- счётчики для meta ----
    counts = {
        "hit_max_tokens_per_student": {M: sum(1 for r in per_q if r[M]["hit_max_tokens"])
                                       for M in LADDER},
        "hit_max_tokens_fp": sum(1 for r in per_q if r["F_hit_cap"]),
        "A3_unextracted_primary": sum(1 for i in base54
                                      if per_q[i][primary].get("A3_class") == "UNEXTRACTED"),
        "A3_fp_ref_unextracted_primary": sum(1 for i in base54
                                             if per_q[i][primary].get("A3_class") == "FP_REF_UNEXTRACTED"),
        "len_diff_pairs": {M: sum(1 for r in per_q if r[M].get("len_diff")) for M in LADDER},
        "ambiguous_extraction": 0,   # извлечение детерминировано — операционального триггера нет (Ревью R4 N4)
        # F-SCR-R1-4: k = 0 «ВХОДИТ в подмножество и помечается отдельно» (правило базы медиан §5.1/§5.2)
        "n_k_zero_primary": sum(1 for i in finite_k[primary]
                                if per_q[i][primary]["k"] == 0),
        # F-SCR-R1-2: ТЗ R1 #6(c) — комбинация «Q12b = ANSWER_YES И A3_class = WRONG» публикуется явно:
        # число вопросов с A3_class = WRONG на finite-k(base) при вердикте Q12b = YES (иначе null)
        "n_q12b_yes_and_A3_wrong": (sum(1 for i in finite_k[primary]
                                        if per_q[i][primary].get("A3_class") == "WRONG")
                                    if v52 == "ANSWER_YES" else None),
    }

    # ---- Q-CLOSURE (пре-рег §5) ----
    any_unans = "UNANSWERABLE" in (v51, v52, v53)
    decision = {
        "machine_status": "зонд семейства D8–D11 («НЕ результат»); гейты и константы машин SB11 не трогались",
        "q12a_correctability": {
            "question": "Один принудительный токен учителя в точке первого расхождения rapproche ли "
                        "траекторию ученика к F по сравнению с его же свободным ходом?",
            "verdict": v51, "rule": "§5.1: ANSWER_YES <=> median B2_dist(primary, S23) < median C1_dist(primary, S23)",
            "student_used": primary,
            "median_B2_dist_S23": S.rnd(med_B2), "median_C1_dist_S23": S.rnd(med_C1),
            "median_C1_dist_S23_all_questions_reference": S.rnd(med_C1_all),
            "n_base": len(base51), "n_finite_k_primary": len(finite_k[primary])},
        "q12b_hostility": {
            "question": "Один чужой токен ученика сдвигает ли ЗДОРОВУЮ модель меньше, чем «другой путь» целиком?",
            "verdict": v52, "rule": "§5.2: ANSWER_YES <=> median A2_dist(primary, S23) < 36.1122",
            "student_used": primary,
            "median_A2_dist_S23": S.rnd(med_A2),
            "anchor_S23": ANCHOR_A2_S23,
            "anchor_source": "пре-рег §5a блок D10v2 «другой путь» mean (3 вопроса, FP2-токены через FP)",
            "n_base": len(base51)},
        "q12c_dose_ladder": {
            "question": "Упорядочены ли A(M)/B(M) по дозе на лестнице FP < Q8 < Q4 < Q3.5 < Q3?",
            "verdict": v53,
            "rule": "§5.3: ANSWER_YES = строгое упорядочение медиан (A2 и B2, S23) Q8 < Q4 < Q3.5 < Q3; "
                    "ANSWER_NO = любое нарушение = находка; выпавшая ступенька (Ревью R4 N1) не форсирует NO",
            "medians_S23": {"A2": {M: S.rnd(med_a2_s23[M]) for M in LADDER},
                            "B2": {M: S.rnd(med_b2_s23[M]) for M in LADDER}},
            "medians_S24": {"A2": {M: S.rnd(med_a2_s24[M]) for M in LADDER},
                            "B2": {M: S.rnd(med_b2_s24[M]) for M in LADDER}},
            "ordering_A2": a2_ok, "ordering_B2": b2_ok,
            "rung_missing": rung_missing,
            # F-SCR-R1-3: семантика флага — раздельные причины null-медианы (код-ревью R1):
            # no_finite_k = дословный N1 «выпавшая ступенька»; all_capped = finite k есть,
            # но база медиан пуста после кап-исключения §7(d)
            "rung_missing_reasons": {M: ("no_finite_k" if len(finite_k[M]) == 0
                                         else "all_capped_by_hit_max_tokens")
                                     for M in rung_missing},
            "profile_on_UNANSWERABLE_from_d10v2": (REF_DTF_S23 if v53 == "UNANSWERABLE" else None)},
        "q_closure": "все три вопроса закрываются ANSWER_YES / ANSWER_NO / UNANSWERABLE",
        "flags": {"n_small_sample": n_small_sample,
                  "n_small_sample_rule": f"число вопросов с конечным k(Q4,p) < {N_MIN} (Ревью R1 #4)",
                  "student_switched": student_switched,
                  "rung_missing": rung_missing},
        "student_model": primary,
        "next_step": ("опубликовать числа в пре-рег §5a с источником sb11_splice_d12_r1.json:ключ; "
                      "интерпретировать дозовую лестницу (находки: нарушение упорядочения / якоря — "
                      "фиксируются, не гейт-фейлы)"
                      if not any_unans else
                      "UNANSWERABLE-часть — долг: next_step = починка/проверка по упавшему условию, "
                      "budget = 1 повтор этой машины (<=520 генераций, <=3 ч, PEAK 8 ГБ)"),
        "budget": ("0 (вердикты получены)" if not any_unans
                   else "1 повтор этой машины (<=520 генераций, <=3 ч, PEAK 8 ГБ)"),
    }

    art = {
        "schema": "E16s.sb11.splice.d12.v1",
        "status": "stage1_not_result" if stage1 else "ok",
        "meta": {
            "script": "experiments/e16/e16s_sb11_splice_d12.py", "script_sha": _SHA,
            "git_commit": _COMMIT, "revision": REVISION,
            "seed": "greedy-deterministic (сид не применяется)",
            "wall_s": round(time.time() - _t0, 1),
            "peak_est_gb": PEAK_GB, "peak_rss_gb": round(peak, 3),
            "avail_gb_at_start": round(av, 3),
            "model": MODEL_PATH, "bank": BANK, "n_q": len(per_q), "max_new": MAX_NEW,
            "surface": "RAW", "surface_definition": "q + '\\nAnswer:' (БЕЗ chat-template; S.prompt_of — CHAT-поверхность, не используется)",
            "answer_extractor": ("last_number: последнее совпадение regex r'-?\\d+(?:\\.\\d+)? в тексте "
                                 "ответа; нет совпадений -> null (UNEXTRACTED). Конвенция отличается от "
                                 "арбитра родителя §8e (явный ответный оператор + точное равенство строки) — "
                                 "отличие опубликовано (Ревью R4 N4)"),
            "a1_b1_operationalization": ("позиции выровнены по абсолютному индексу в токенах ответа; "
                                         "resync = первый j > k, где new[j] == ref[j]; stay = 1 <=> от resync "
                                         "все токены до min(len) совпадают (ре-синк и «остался»); нет совпадений -> (null, 0)"),
            "k_rule": ("k = первый индекс, где S_M[p][k] != F_p[k] по последовательности токенов ответа; "
                       "null = k = infinity (путь бит-идентичен на общей длине; сплайс вырожден, "
                       "splice-наблюдаемые null — пре-рег §3.3)"),
            "hit_max_tokens_rule": ("чья-либо из четырёх генераций (F_p / S_M / H_A / H_B) уперлась в потолок "
                                    "max_tokens = 128 первым (Ревью R4 N6); вопросы с флагом исключаются из медиан"),
            "prereg": TZ_PREREG, "tz_line": TZ_LINE,
            "student_model": primary, "student_models_measured": LADDER,
            "stage1": stage1,
            "correlation_matrix": corr,
            "correlation_note": ("Pearson по строкам БАНКА (все вопросы, где все 7 каналов primary "
                                 "определены; ТЗ §8 «по банку»; F-SCR-R1-1); A3_class_ord: "
                                 "SAME_VALUE=0, GOLD_NOT_FP=1, WRONG=2; NaN (нулевая дисперсия) -> null"),
            "counts": counts,
            "cost_estimate": {"measured_s_per_generation_RAW": 13.2,
                              "measure_source": "smoke-лог CALIBNULL (18.12), пре-рег §1",
                              "max_generations": "200 свободных + <=320 splice-плеч + 1 G-live"},
            "torch": torch.__version__,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "marker": "SB11_SPLICE_DONE",
        },
        "gates": gates,
        "dose": dose_report,
        "prerogated_references": {
            "anchor_a2_s23": {"value": ANCHOR_A2_S23,
                              "source": "пре-рег §5a D10v2 «другой путь» mean (3 вопроса, FP2-токены через FP)"},
            "d_tf_ladder_s23": REF_DTF_S23,
            "d8_C1_baseline_s23": {"value": REF_D8_C1_S23,
                                   "source": "пре-рег §5a D8 mean d_null S23 RAW N=4"},
            "dose_table": {M: DOSE_TABLE[M] for M in LADDER},
        },
        "statistics": {
            "medians_5_1_5_2": {
                "student": primary, "n_base": len(base51),
                "B2_dist_S23": S.rnd(med_B2), "C1_dist_S23": S.rnd(med_C1),
                "C1_dist_S23_all40_reference": S.rnd(med_C1_all),
                "A2_dist_S23": S.rnd(med_A2),
                "paired_median_delta_B2_minus_C1_S23": S.rnd(med_delta),
                "paired_median_note": "Ревью R4 N3: парная медиана разности мощнее двух маргинальных"},
            "ladder_profile": {
                "A2_S23": {M: S.rnd(med_a2_s23[M]) for M in LADDER},
                "B2_S23": {M: S.rnd(med_b2_s23[M]) for M in LADDER},
                "A2_S24": {M: S.rnd(med_a2_s24[M]) for M in LADDER},
                "B2_S24": {M: S.rnd(med_b2_s24[M]) for M in LADDER}},
            "publications_5_4": {
                "base": f"вопросы с конечным k({primary})", "n_base": len(base54),
                "share_A1_stay": S.rnd(sh_a1), "n_A1_stay_defined": n_a1,
                "share_B1_stay": S.rnd(sh_b1), "n_B1_stay_defined": n_b1,
                "share_B3_gold": S.rnd(sh_b3g), "n_B3_gold_defined": n_b3g,
                "share_B3_fp": S.rnd(sh_b3fp), "n_B3_fp_defined": n_b3fp,
                "cells_2x2": cells,
                "n_unextracted_excluded_from_cells": n_unextracted_cells,
                "IKR_share_A3_SAME_VALUE": S.rnd(ikR_share),
                "IKR_note": "доля A3_class = SAME_VALUE = доля вопросов, достигших ИКР (справочник §8)"},
            "q1_class_slice": {
                "definition": "q1-класс = вопросы, где ответ FP != gold («токен учителя» = токен пути НЕправильного ответа)",
                "n_q1_class": n_q1, "n_fp_eq_gold": n_fp_eq_gold,
                "medians_on_fp_eq_gold_subset": {"B2_dist_S23": S.rnd(med_B2_fpg),
                                                 "C1_dist_S23": S.rnd(med_C1_fpg),
                                                 "A2_dist_S23": S.rnd(med_A2_fpg)},
                "note": "вердикты §5.1/§5.2 по ВСЕМУ банку; подмножество опубликовано отдельно"},
            "predictions_check": pred_check,
        },
        "per_question": [_strip_states(r) for r in per_q],
        "decision": decision,
    }
    out = OUT_STAGE1 if stage1 else OUT
    artifact_io.dump_json_atomic(S.clean(art), str(out))
    _log(f"артефакт {out} v51={v51} v52={v52} v53={v53} primary={primary} "
         f"n_small_sample={n_small_sample} rung_missing={rung_missing}")
    finish_trackio("ok")
    if stage1:
        print("SB11_SPLICE_STAGE1_DONE", flush=True)
    else:
        print("SB11_SPLICE_DONE", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="E16s SB11 D12-SPLICE R1")
    ap.add_argument("--selftest", action="store_true", help="проверка без модели")
    ap.add_argument("--stage1", action="store_true",
                    help="этап 1 пре-рега §6.1: вопросы 0,1,2 -> /tmp («НЕ результат»)")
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
