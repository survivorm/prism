#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S11 r8 «усиление графта: 3 копии донора» (s11-v3-probe-r8) — ветка (г) r7-ТЗ §9.

ТЗ (норматив, замороженная пре-регистрация): docs/TZ_S11_R8_GRAFT2.md v3,
sha256 bd5ace2cffaa53e9c65a57da6302072e601f8a225fcf0e16d878aa55b3d340ad.
Ревью-луп ТЗ: R1..R3 (R3 PASS, docs/dynamic/TZ_S11_R8_REVIEW_R3.md).

Машина = r7-машина (import s11_v3_probe_r6 as R6 + ядро графта) с точечными заменами по TZ r8:
N_PROBES_MAX 4 -> 12 (3 копии донора), УНАСЛЕДОВАННЫЙ сид отбора SEED7 (первые 4 пробы = r7
побайтово, G8_4), НОВЫЕ сиды измерения SEED8/SEED_BOOT8, кросс-прогоновый identity-гейт G8_4
против артефакта r7 (disk-only), расширенный G8_8 (support — ВСЕ 14 полей из источников +
адверсариальная батарея F-R8-5), D-11 (versions transformers/datasets vs r7 — STOP до измерений),
NOTE-1 (log_md5 ФИНАЛЬНОГО лога в meta И trackio-config), NOTE-2 (traceback в crash-артефакт +
суффикс _rN имени лога), NOTE-5 (n_qd_narrow_post_deg публикуется всегда). Всё, что не
переписано TZ r8, — дословный перенос r7 (указано в TZ §0-§8).

Запуск: ТОЛЬКО ./run_one.sh s11_r8_full .venv/bin/python experiments/_audit_checks/s11_v3_probe_r8.py
Смоук: --limit-docs 12 (--no-trackio) + смоук-критерии M5 (>=1 успех И >=1 принятая пара);
само-аудит правил: --self-check (без модели); disk-only реанализ: --reanalyze <artifact> (G8_8).
Финальный маркер: S11_V3_PROBE_R8_DONE.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time
import traceback
import zlib

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.artifact_io import dump_json_atomic  # noqa: E402
import s11_v3_probe_zoo as Z  # noqa: E402
# r6 как библиотека: МЫ импортируем r6 (гард __main__ не даёт ему исполниться).
# env OMP/MKL/OPENBLAS=4 выставляется уже при импорте R6 (его шапка, M6) — до load_model.
import s11_v3_probe_r6 as R6  # noqa: E402

# ── машина и провенанс ───────────────────────────────────────────────────────
MACHINE = "s11-v3-probe-r8"
MACHINE_SUBREVISION = 1                            # первый прогон машины = 1 (политика TZ r8 §2.4)
KIND = "probe"
MARKER = "S11_V3_PROBE_R8_DONE"
RUN_NAME = "expS11_probe_r8_r1"                    # trackio: ревизия в имени (0.45.1: дубль при повторном init)
RUN_REVISION = 1                                   # суффикс _rN имени рана И лога (G8_9, NOTE-2)
TZ_PATH = os.path.join(ROOT, "docs", "TZ_S11_R8_GRAFT2.md")
TZ_SHA256 = ("bd5ace2cffaa53e9c65a57da6302072e601f8a225fcf0e16d878aa55b3d340ad")
R7_ART = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_r7.json")
R7_ART_SHA256 = ("1a71942244b9c2438e3917e7341fa9b744585cf7a0099b22aa268c04e938d4a9")  # F-R8-1: пин артефакта r7 (G8_4)
POOL48 = os.path.join(ROOT, "data", "calib_pins",
                      "wiki___data_Qwen_Qwen3.5_0.8B__n48__min384__max512__plain.json")
POOL48_SHA = "ed567c6426c27b7991ad4b7a9b003ae0603ffbcd43c134ac9e9a6964c286aaf3"
MIN_GPT2_TOKENS = 226                              # F-TOKENS (r6-ассерт >225 НЕ переносится)
STORE_16S = R6.STORE_16S
STORE_16S_SHA = R6.STORE_16S_SHA
ZOO_ART = Z.CANON_ART
ZOO_ART_SHA = R6.ZOO_ART_SHA
CANON_LOG = os.path.join(ROOT, "logs", "S11", "s11_v3_probe_r8_r1.log")   # NOTE-2: суффикс _rN — релонч не перезаписывает
REPORT_PATH = os.path.join(ROOT, "docs", "dynamic", "S11_R8_REPORT.md")
SELF_CHECK_ART = "/tmp/s11_r8_selfcheck_artifact.json"
PRODUCER_VERSIONS = {"datasets": "5.0.1", "transformers": "5.15.1"}     # F-POOL (стадия -1)

# ── определения (перенос r6 §0.1; полосы/расстояние/популяция не меняются) ──
DOCS48 = list(range(48))
T_PRED = Z.T_PRED                                  # 224
S_OFF = R6.S_OFF                                   # s = 225 - j
NEAR = R6.NEAR                                     # (2, 4)
NEAR_WIDE = R6.NEAR_WIDE                           # (2, 8) — п.дегр
FAR = R6.FAR                                       # (24, 48) ⇔ j in [177, 201]
J_POP = R6.J_POP                                   # терцили: j in [1, 224]
J_GRAFT_RANGE = (1, 223)                           # донор: sink 0 и anchor 224 исключены (§2.1)
FLOOR_D, FLOOR_R = R6.FLOOR_D, R6.FLOOR_R          # 0.20 / 0.05, перенесены без пересмотра
DLN_MAX = R6.DLN_MAX                               # ln 1.5
DS_MIN_D = R6.DS_MIN_D                             # 20 — явный фильтр Q_D' (NEW-4)
PAIRS_MAX_D = 3                                    # cap пар Q_D' на документ
PAIRS_MAX_A = 2                                    # cap пар Q_A' на документ (отличие от r6 = 4)
DS_MAX_A = R6.DS_MAX_A                             # |ds| <= 1
SUP_MIN_PAIRS, SUP_MIN_DOCS = 24, 10               # support_ok (единое правило NEW-1)
GDOC_MIN = 10                                      # структурный порог доков с >=1 успехом графта
N_PROBES_MAX = 12                                  # проб графта на документ (TZ r8 §2.1: 4 -> 12)
K_START, K_MAX, BUDGET_FWD = 6, 24, 4000
P_CAP = 528                                        # структурный максимум P (TZ r8 §2.4, не меняется)
N_FIXED_MAX = 48 + 48 + N_PROBES_MAX * 48 + 8      # 48 скан + 48 identity база + 576 + 8 = 680 (F-R8-4)
RATE_S_PER_FWD = 1.0510                            # F-R8-4: фактическая ставка r7 (584 fwd, 613.7854 s)
BOOT_B, BOOT_METHOD, ALPHA = 10000, "percentile", 0.05

# ── сиды (TZ r8 §2.4): SEED7 УНАСЛЕДОВАН (отбор/порядки пар), SEED8/SEED_BOOT8 — новые (измерение) ──
SEED7 = 20261203                                   # УНАСЛЕДОВАН: отбор проб (doc*7919+303), порядок Q_D' (doc*7919+101)
SEED8 = 20261205                                   # НОВЫЙ: позиции базовых И графнутых контекстов (измерение)
SEED_BOOT8 = 20261206                              # D-3 (r8): бутстрап
SEED_STORE = Z.SEED                                # 20261202 — только сверка G8_3 (zoo-формула, дословно r7)

# ── §5 гейт формулировок: десять литералов r6 + негативное расширение r7 ─────
FORBIDDEN7 = list(R6.FORBIDDEN) + ["оживает", "оживляет", "оживание", "важен", "важна"]
CJK_RE = re.compile(r"[\u3000-\u9fff\u3040-\u30ff]")
SENT_SPLIT = re.compile(r"[.!?\n]")                # MINOR-2 r6: проверка по предложениям


def logline(s):
    print(s, flush=True)
    if LOG_F is not None:
        LOG_F.write(s + "\n")
        LOG_F.flush()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tz_revision(path=TZ_PATH):
    """Ревизия из заголовка документа (K-R5-2/K-R6-2: документ = источник ревизии).
    Формат r8: «… — v3 (пре-регистрация, до запуска)» — берём ПЕРВОЙ найденный токен «— vN»."""
    with open(path, "r", encoding="utf-8") as f:
        head = f.readline()
    m = re.search(r"—\s*v(\d+)\b", head.strip())
    assert m, f"не распознана ревизия ТЗ в заголовке: {head!r}"
    return f"v{m.group(1)}"


def jnum(x):
    return R6.jnum(x)


def jlist(a):
    return R6.jlist(a)


def s_of(j):
    return R6.s_of(j)


def band_js(band):
    return R6.band_js(band)


def lnav(a):
    return R6.lnav(a)


# r6-статистика/машина — те же функции (провенанс чисел: один код на два прогона)
t_crit = R6.t_crit
coef_n = R6.coef_n
k_min_of = R6.k_min_of
sign_p_two_sided = R6.sign_p_two_sided
boot_ci_mean = R6.boot_ci_mean
ci_inside = R6.ci_inside
ci_excludes_zero = R6.ci_excludes_zero
ci_contains_zero = R6.ci_contains_zero
status_of = R6.status_of
apply_lodo = R6.apply_lodo
axis_of = R6.axis_of
closure_label = R6.closure_label
needs_section9 = R6.needs_section9
terciles = R6.terciles
doc_cand_info = R6.doc_cand_info
load_model = R6.load_model
make_fwd_plain = R6.make_fwd_plain
fwd_attn = R6.fwd_attn
k_max_from_P = R6.k_max_from_P
k_escalate = R6.k_escalate


# ══════════════════════════════════════════════════════════════════════════════
# СИДЫ r8 (TZ r8 §2.4). Измерение — семья SEED8 (новая); отбор/порядки пар — семья SEED7 (унаследована).
# ══════════════════════════════════════════════════════════════════════════════
def pick_base8(doc, j, cand, k):
    """Позиция базового контекста (ANCHOR): SEED8 + crc32(f'{doc}|{j}|{k}') % 100003 (TZ r8 §2.4)."""
    key = f"{doc}|{j}|{k}"
    rng = np.random.default_rng(SEED8 + zlib.crc32(key.encode()) % 100003)
    return int(cand[int(rng.integers(len(cand)))])


def pick_graft8(doc, probe_idx, j, cand, k):
    """Позиция в ГРАФНУТОМ контексте: SEED8 + crc32(f'{doc}|{probe_idx}|{j}|{k}') % 2**31 (TZ r8 §2.4)."""
    key = f"{doc}|{probe_idx}|{j}|{k}"
    rng = np.random.default_rng(SEED8 + zlib.crc32(key.encode()) % 2 ** 31)
    return int(cand[int(rng.integers(len(cand)))])


def seed_collisions(seed_values):
    """Disk-only само-чек: коллизии ЗНАЧЕНИЙ сидов внутри семьи (R1 MINOR-5): n_collisions =
    n_draws - n_unique(значений); коллизия значений = два рисуев одним сидом."""
    return {"n_draws": len(seed_values), "n_unique_values": len(set(seed_values)),
            "n_collisions": len(seed_values) - len(set(seed_values))}


def family_seed_values(positions, k_used, family):
    """Значения сидов исполненных рисуев семьи измерения (для n_seed_collisions, TZ r8 §2.4):
    base — SEED8+crc32('doc|j|k')%100003, graft — SEED8+crc32('doc|pi|j|k')%2**31."""
    vals = []
    for (d, key) in positions:
        if family == "base" and key[0] != "base":
            continue
        if family == "graft" and key[0] == "base":
            continue
        for k in range(k_used):
            kk = (f"{d}|{T_PRED}|{k}" if family == "base"
                  else f"{d}|{key[0]}|{key[1]}|{k}")
            m = 100003 if family == "base" else 2 ** 31
            vals.append(int(SEED8 + zlib.crc32(kk.encode()) % m))
    return vals


# ══════════════════════════════════════════════════════════════════════════════
# ГЕЙТ ФОРМУЛИРОВОК §5 r7 (предложения; негативное расширение графта)
# ══════════════════════════════════════════════════════════════════════════════
def wording7(obj=None, text=None):
    strings = list(R6.iter_strings(obj)) if obj is not None else []
    if text is not None:
        strings.append(("$report", text))
    bad = [{"path": p, "needle": sub} for p, s in strings for sub in FORBIDDEN7 if sub in s]
    cjk = [{"path": p} for p, s in strings if CJK_RE.search(s)]
    term = []
    for p, s in strings:
        if "важност" not in s.lower():
            continue
        for sent in SENT_SPLIT.split(s):
            sl = sent.lower()
            # «важность» только с «видимый счёт» в том же предложении; стволы и нижний регистр
            # (падежи и начало предложения с заглавной: c58561298977)
            if "важност" in sl and not ("видим" in sl and "счёт" in sl):
                term.append({"path": p, "sent": sent.strip()[:80]})
    return bad, cjk, term


# ══════════════════════════════════════════════════════════════════════════════
# ГРАФТ §2.1: донор, отбор проб, подстановка, классы
# ══════════════════════════════════════════════════════════════════════════════
def pick_donor(A):
    """Донор j* = argmax_j A[j] по j in [1,223] (sink 0 и anchor 224 исключены); связь — меньший j."""
    lo, hi = J_GRAFT_RANGE
    best_j, best_a = None, None
    for j in range(lo, hi + 1):
        a = float(A[j])
        if best_a is None or a > best_a or (a == best_a and j < best_j):
            best_j, best_a = j, a
    return int(best_j), float(best_a)


def far_candidates_for_probes(ids, A, thr_t1, cand_base, j_star):
    """Far-позиции для проб (§2.1, R1-ревью MAJOR-2): допустимость ровно `j_g in far`, `j_g != j*`,
    `ids[j_g] != w` — фильтр n_cand_base УБРАН: он считает кандидатов по токену самой позиции в
    БАЗЕ, а success-гейт читает candidates^g(j_g) по `w` в графнутом контексте (r6:539-551) —
    логической связи нет, незааявленный фильтр молча сужал бы популяцию к NO_CARRIER."""
    w = int(ids[j_star])
    far_js = [j for j in band_js(FAR) if J_POP[0] <= j <= J_POP[1] and j != j_star]
    identical = [j for j in far_js if int(ids[j]) == w]
    ok = [j for j in far_js if int(ids[j]) != w]
    return far_js, identical, ok, w


def has_low_partner(doc, j_g, A, thr_t1, cand_base):
    """Предикат приоритизации = парное определение Q_A (NEW-8/M-R3-4), БАЗОВЫЕ значения/пороги:
    j_l in far, s(j_l) in [24,48], |ds| <= 1, A[j_l] <= thrT1, candidates(j_l) != empty."""
    for j_l in band_js(FAR):
        if j_l == j_g or not (J_POP[0] <= j_l <= J_POP[1]):
            continue
        if abs(s_of(j_l) - s_of(j_g)) > DS_MAX_A:
            continue
        if float(A[j_l]) > float(thr_t1):
            continue
        if cand_base[j_l]["n_cand"] <= 0:
            continue
        return True
    return False


def select_graft_probes(doc, ids, A, thr_t1, cand_base, j_star):
    """<=12 проб на документ (TZ r8 §2.1): permutation(SEED7+doc*7919+303) — УНАСЛЕДОВАННЫЙ сид r7
    (первые 4 пробы r8 = пробы r7), сначала позиции с базовым T1-партнёром (стабильная приоритизация),
    далее остальные; тождественные подстановки исключены (§2.1)."""
    far_js, identical, ok, w = far_candidates_for_probes(ids, A, thr_t1, cand_base, j_star)
    rng = np.random.default_rng(SEED7 + doc * 7919 + 303)
    perm = [ok[i] for i in rng.permutation(len(ok))]
    prio = [j for j in perm if has_low_partner(doc, j, A, thr_t1, cand_base)]
    rest = [j for j in perm if j not in set(prio)]
    chosen = prio + rest
    return chosen[:N_PROBES_MAX], {"n_far_total": len(far_js), "n_identical_excluded": len(identical),
                                   "n_identical_js": identical, "n_valid": len(ok),
                                   "n_prio": len(prio), "order": chosen,
                                   "n_dropped_by_cap": max(0, len(chosen) - N_PROBES_MAX)}


def window_class(agg, j_g, band):
    """window_class пробы по полосе band (опубликованной): in | above | below | n_a (§2.1 v4).
    agg — полный вектор A^g графнутого контекста; сравнения — по ВСЕМ позициям полосы (без j*-фильтра,
    геометрический класс). Приоритет: in (есть позиция с |dln| <= ln1.5), затем above
    (a_g > 1.5*max_n), иначе below; на равенстве ровно 1.5 — in (гейты дизъюнктны по построению)."""
    js = [j for j in band_js(band) if 0 <= j <= T_PRED]
    if not js:
        return "n_a"
    a_g = float(agg[j_g])
    mx = max(float(agg[j]) for j in js)
    if any(abs(lnav(a_g) - lnav(float(agg[j]))) <= DLN_MAX for j in js):
        return "in"
    if a_g > 1.5 * mx:
        return "above"
    return "below"


def ratio_to_near_max(agg, j_g, band):
    js = [j for j in band_js(band) if 0 <= j <= T_PRED]
    if not js:
        return None
    return jnum(float(agg[j_g]) / max(max(float(agg[j]) for j in js), 1e-300))


def graft_success(a_g_jg, a_base_jg, cand_g):
    """Успех графта (v4): эффект подстановки A^g >= 2*A И candidates^g(j_g) != empty.
    thrT3 условием успеха НЕ является (F-R6-5). fail_reason=null <=> success (M-R3-1)."""
    ok = bool(a_g_jg >= 2.0 * a_base_jg and len(cand_g) > 0)
    if ok:
        return True, None
    if a_g_jg < 2.0 * a_base_jg:
        return False, "below_effect"
    return False, "no_cand"


def qa_pairable_of(a_g_jg, thr_t3, agg_g, cand_g_by_j, A_base, thr_t1, j_g):
    """qa_pairable по фиксированному порядку причин: сначала below_thrT3, потом no_low_partner.
    ok-условия: A^g[j_g] >= thrT3(док) И существует j_l (far, |ds|<=1, A[j_l] <= thrT1 базовый
    И A^g[j_l] <= thrT1 в графнутом контексте, candidates^g(j_l) != empty). Считается по ВСЕМ
    исполненным пробам (N-R4-3); ok не влечёт существования пары (успех/cap/уникальность — §2.2);
    успех графта условием qa_pairable НЕ является (пересекающиеся оси разделены намеренно)."""
    if not (a_g_jg >= float(thr_t3)):
        return "below_thrT3"
    for j_l in band_js(FAR):
        if j_l == j_g or not (J_POP[0] <= j_l <= J_POP[1]):
            continue
        if abs(s_of(j_l) - s_of(j_g)) > DS_MAX_A:
            continue
        if float(A_base[j_l]) > float(thr_t1):
            continue
        if float(agg_g[j_l]) > float(thr_t1):
            continue
        if cand_g_by_j[j_l]["n_cand"] <= 0:
            continue
        return "ok"
    return "no_low_partner"


def shares7(probes, band, only_effect):
    """Доли above/below (window_class) на выборке: все пробы или подмножество С ЭФФЕКТОМ.
    Пустое подмножество -> доли None (K-R4-3; (в)/(г) не срабатывают)."""
    sel = [p for p in probes
           if p[f"window_class_{band[0]}_{band[1]}"] != "n_a"
           and (not only_effect or p["effect"]) and p["executed"]]
    n = len(sel)
    if n == 0:
        return {"n": 0, "overshoot_share": None, "undershoot_share": None}
    n_ov = sum(1 for p in sel if p[f"window_class_{band[0]}_{band[1]}"] == "above")
    n_un = sum(1 for p in sel if p[f"window_class_{band[0]}_{band[1]}"] == "below")
    return {"n": n, "overshoot_share": jnum(n_ov / n), "undershoot_share": jnum(n_un / n)}



# ══════════════════════════════════════════════════════════════════════════════
# СТАДИЯ 3: графт-скан (§2.1). <=192 форварда; классы/доли/пары — по числам скана.
# ══════════════════════════════════════════════════════════════════════════════
def phase_graft_scan(ids_all, docs, model, torch, nf, scan, thr_by_doc, cand_by_doc, donors):
    """Для каждого дока: отбор <=12 проб (TZ r8 §2.1), подстановка (не вставка) ids_g[j_g]=w, полный форвард.

    Возвращает (probes список сериализуемых записей, gctx {(doc,pi)->ids_g[:225]},
    cand_g {(doc,pi)->doc_cand_info(ids_g)}, agg_g {(doc,pi)->A^g[225]}, ce0g {(doc)->{pi:ce0^g}},
    sel_meta [{doc, n_far_total, n_valid, n_prio, n_identical_excluded, n_dropped_by_cap, order}] —
    публикация счёта отбора (R1-ревью MAJOR-2)). Каждая проба несёт sha16_ids_g (M6).
    """
    probes, gctx, cand_g, agg_g, ce0g, sel_meta = [], {}, {}, {}, {}, []
    idx = {d: i for i, d in enumerate(docs)}
    for d in docs:
        ids = ids_all[d]
        i = idx[d]
        A = [float(x) for x in scan["A_mean"][i]]
        thr_t1 = float(thr_by_doc[d][0])
        thr_t3 = float(thr_by_doc[d][1])
        j_star, a_star = donors[d]["j_star"], donors[d]["A_star"]
        chosen, meta = select_graft_probes(d, ids, A, thr_t1, cand_by_doc[d], j_star)
        sel_meta.append({"doc": int(d), **meta})
        w = int(ids[j_star])
        for pi, j_g in enumerate(chosen):
            ctx = list(ids[:T_PRED + 1])
            ids_g = list(ctx)
            ids_g[j_g] = w
            lp, A_lay = fwd_attn(ids_g, model, torch)
            nf["n"] += 1
            Ag = A_lay.mean(dim=(0, 1)).tolist()               # (225,) F5-то же определение
            ce0_g = float(-lp[int(scan["y"][i])])
            cg = doc_cand_info(_pad_to(ids_g, ids))
            agg_g[(d, pi)], cand_g[(d, pi)], gctx[(d, pi)] = Ag, cg, ids_g
            ce0g.setdefault(d, {})[pi] = jnum(ce0_g)
            a_g_jg = float(Ag[j_g])
            succ, fail = graft_success(a_g_jg, float(A[j_g]), cg[j_g]["cand"])
            rec = {"doc": d, "probe_idx": pi, "j_g": int(j_g), "s_g": s_of(j_g),
                   "j_star": int(j_star), "tok_w": w, "A_jstar": jnum(a_star),
                   "A_base": jnum(float(A[j_g])), "A_g": jnum(a_g_jg),
                   "effect": bool(a_g_jg >= 2.0 * float(A[j_g])),
                   "delta_A": jnum(a_g_jg - float(A[j_g])),
                   "success": bool(succ), "fail_reason": fail,
                   "window_class_2_4": window_class(Ag, j_g, NEAR),
                   "window_class_2_8": window_class(Ag, j_g, NEAR_WIDE),
                   "ratio_narrow": ratio_to_near_max(Ag, j_g, NEAR),
                   "ratio_wide": ratio_to_near_max(Ag, j_g, NEAR_WIDE),
                   "qa_pairable": qa_pairable_of(a_g_jg, thr_t3, Ag, cg, A, thr_t1, j_g),
                   "ce0_g": jnum(ce0_g), "ce0_delta": jnum(ce0_g - float(scan["ce0"][i])),
                   "n_cand_g": int(cg[j_g]["n_cand"]),
                   "w_in_far_pre": int(sum(1 for jj in band_js(FAR)
                                           if jj != j_g and int(ids[jj]) == w)),
                   "sha16_ids_g": hashlib.sha256(json.dumps(ids_g).encode("utf-8")).hexdigest()[:16],
                   "executed": True,
                   "n_identical_excluded_doc": int(meta["n_identical_excluded"])}
            probes.append(rec)
    return probes, gctx, cand_g, agg_g, ce0g, sel_meta


def _pad_to(ids_g, ids_full):
    """doc_cand_info читает ids[:225]; графнутый контекст — ровно эти 225 — хвост не важен,
    но длина >=225 обязательна: возвращаем как есть ( assert внутри doc_cand_info не нужен )."""
    assert len(ids_g) == T_PRED + 1, f"graft ctx len {len(ids_g)} != {T_PRED + 1}"
    return ids_g


def donors_of(docs, scan):
    """j*/w/A[j*] по каждому доку (§2.1) + распределение (публикуется до заморозки)."""
    out = {}
    for i, d in enumerate(docs):
        A = [float(x) for x in scan["A_mean"][i]]
        j_star, a_star = pick_donor(A)
        out[d] = {"j_star": j_star, "A_star": a_star, "w_token": None}  # tok заполняется ниже
    return out


def donors_tokens(out, ids_all):
    for d, rec in out.items():
        rec["w_token"] = int(ids_all[d][rec["j_star"]])
    return out


# ══════════════════════════════════════════════════════════════════════════════
# ПАРЫ §2.2 (обе стороны — в КОНТЕКСТЕ ОДНОГО проба)
# ══════════════════════════════════════════════════════════════════════════════
def build_pairs_qd7(doc, probes, agg_g, cand_g, j_star, near_band):
    """Q_D' (близость при равном НОВОМ A): для каждой near-позиции — far-минимум |dln A^g| по
    успешным графтам дока; cap 3; j_n != j* в любой полосе; ds >= 20 явно."""
    ok = [p for p in probes if p["doc"] == doc and p["success"]]
    near_js = [j for j in band_js(near_band) if J_POP[0] <= j <= J_POP[1]]
    rng = np.random.default_rng(SEED7 + doc * 7919 + 101)
    order = [near_js[i] for i in rng.permutation(len(near_js))] if near_js else []
    pairs = []
    n_acc, n_excl_same, n_rej_ds, n_rej_dln, n_rej_nocand = 0, 0, 0, 0, 0
    for j_n in order:
        if j_n == j_star:
            n_excl_same += 1
            continue
        if not ok:
            pairs.append(_pd(doc, None, j_n, None, "no_successful_graft", near_band))
            continue

        def keyf(p):
            return (abs(lnav(agg_g[(doc, p["probe_idx"])][j_n])
                        - lnav(agg_g[(doc, p["probe_idx"])][p["j_g"]])), p["j_g"])

        cand_ps = sorted(ok, key=keyf)
        picked, dln = None, None
        for p in cand_ps:
            Ag = agg_g[(doc, p["probe_idx"])]
            if cand_g[(doc, p["probe_idx"])][j_n]["n_cand"] <= 0:
                continue
            picked = p
            dln = abs(lnav(Ag[j_n]) - lnav(Ag[p["j_g"]]))
            break
        if picked is None:
            n_rej_nocand += 1
            pairs.append(_pd(doc, None, j_n, None, "near_without_cand_in_graft_ctx", near_band))
            continue
        ds = abs(s_of(j_n) - s_of(picked["j_g"]))
        rec = _pd(doc, picked, j_n, picked["j_g"], None, near_band, agg_g, dln, ds)
        if n_acc >= PAIRS_MAX_D:
            rec.update(accepted=False, reason=f"cap_{PAIRS_MAX_D}_pairs")
        elif dln > DLN_MAX:
            n_rej_dln += 1
            rec.update(accepted=False, reason="dlnA_gt_ln1.5")
        elif ds < DS_MIN_D:
            n_rej_ds += 1
            rec.update(accepted=False, reason=f"ds_lt_{DS_MIN_D}")
        else:
            rec.update(accepted=True, reason="")
            n_acc += 1
        pairs.append(rec)
    counters = {"n_near": len(near_js), "n_excl_same_token": n_excl_same, "n_rej_ds": n_rej_ds,
                "n_rej_dlnA": n_rej_dln, "n_rej_near_no_cand": n_rej_nocand,
                "n_ok_probes": len(ok)}
    return pairs, counters


def _pd(doc, probe, j_n, j_g, force_reason, near_band, agg_g=None, dln=None, ds=None):
    rec = {"doc": doc, "kind": "Q_D", "probe_idx": None if probe is None else probe["probe_idx"],
           "j_a": j_n, "j_b": j_g, "s_a": s_of(j_n), "s_b": None if j_g is None else s_of(j_g),
           "A_g_a": None if agg_g is None or probe is None else jnum(
               agg_g[(doc, probe["probe_idx"])][j_n]),
           "A_g_b": None if agg_g is None or probe is None else jnum(
               agg_g[(doc, probe["probe_idx"])][j_g]),
           "dlnA": jnum(dln) if dln is not None else None,
           "ds": ds, "near_band": f"{near_band[0]}_{near_band[1]}",
           "accepted": False, "reason": force_reason or ""}
    return rec


def build_pairs_qa7(doc, probes, agg_g, cand_g, thr_by_doc, A_base):
    """Q_A' (видимый счёт при равном расстоянии): успешный графт с A^g[j_g] >= thrT3 (базовый)
    + партнёр j_l (far, |ds|<=1, A[j_l] и A^g[j_l] <= thrT1, candidates^g(j_l) != empty);
    cap 2, без повторов позиций (j_l занимает пару; j_g тоже уникален)."""
    thr_t1 = float(thr_by_doc[doc][0])
    thr_t3 = float(thr_by_doc[doc][1])
    cands = [p for p in probes if p["doc"] == doc and p["success"]
             and float(p["A_g"]) >= thr_t3]
    used, pairs, n_acc = set(), [], 0
    for p in cands:                                   # порядок = порядок отбора проб (детерминирован)
        j_g = p["j_g"]
        rec = {"doc": doc, "kind": "Q_A", "probe_idx": p["probe_idx"], "j_a": j_g, "j_b": None,
               "s_a": s_of(j_g), "s_b": None, "A_g_a": p["A_g"], "A_base_a": p["A_base"],
               "A_g_b": None, "A_base_b": None, "ds": None,
               "accepted": False, "reason": ""}
        if j_g in used:
            rec["reason"] = "position_reused"
            pairs.append(rec)
            continue
        if n_acc >= PAIRS_MAX_A:
            rec["reason"] = f"cap_{PAIRS_MAX_A}_pairs"
            pairs.append(rec)
            continue
        free = []
        for j_l in band_js(FAR):
            if j_l == j_g or not (J_POP[0] <= j_l <= J_POP[1]) or j_l in used:
                continue
            if abs(s_of(j_l) - s_of(j_g)) > DS_MAX_A:
                continue
            if float(A_base[j_l]) > thr_t1 or float(agg_g[(doc, p["probe_idx"])][j_l]) > thr_t1:
                continue
            if cand_g[(doc, p["probe_idx"])][j_l]["n_cand"] <= 0:
                continue
            free.append(j_l)
        if not free:
            rec["reason"] = "no_low_partner"
            pairs.append(rec)
            continue
        j_l = min(free, key=lambda x: (abs(s_of(x) - s_of(j_g)), x))
        Ag = agg_g[(doc, p["probe_idx"])]
        rec.update(j_b=int(j_l), s_b=s_of(j_l), A_g_b=jnum(float(Ag[j_l])),
                   A_base_b=jnum(float(A_base[j_l])),
                   ds=abs(s_of(j_g) - s_of(j_l)), accepted=True, reason="")
        used.add(j_g)
        used.add(j_l)
        n_acc += 1
        pairs.append(rec)
    # пробы, не дошедшие даже до qa-кандидатов (для support-числа n_docs_qa_candidate не считаются:
    # кандидат дока =>=1 проба с qa_pairable ok И успехом — см. support_stage3)
    return pairs


def qa_candidate_docs(docs, probes):
    """Доки с >=1 парным кандидатом Q_A' (геометрическая непустота, BAND_EMPTY-гейт):
    проба с success И qa_pairable == ok (кап/уникальность здесь НЕ применяются — пред-чек)."""
    out = []
    for d in docs:
        if any(p["doc"] == d and p["success"] and p["qa_pairable"] == "ok" for p in probes):
            out.append(int(d))
    return out


def graft_ok_docs(docs, probes):
    return [int(d) for d in docs if any(p["doc"] == d and p["success"] for p in probes)]


def support_stage3(docs, probes, pairs_qd, pairs_qa, near_band, counters_by_doc):
    """Числа пред-чека КОНЦА стадии 3 (§2.3 G7-S0): до графт-скана успех не определён."""
    gd = graft_ok_docs(docs, probes)
    qad = qa_candidate_docs(docs, probes)
    acc_qd = [p for p in pairs_qd if p["accepted"]]
    acc_qa = [p for p in pairs_qa if p["accepted"]]
    docs_qd = sorted({int(p["doc"]) for p in acc_qd})
    docs_qa = sorted({int(p["doc"]) for p in acc_qa})
    return {"docs": [int(d) for d in docs],
            "n_docs_graft_ok": len(gd), "docs_graft_ok": gd,
            "n_docs_qa_candidate": len(qad), "docs_qa_candidate": qad,
            "N_qd": len(acc_qd), "n_docs_qd": len(docs_qd), "docs_qd": docs_qd,
            "N_qa": len(acc_qa), "n_docs_qa": len(docs_qa), "docs_qa": docs_qa,
            "n_rej_ds": int(sum(c["n_rej_ds"] for c in counters_by_doc.values())),
            "n_excl_same_token": int(sum(c["n_excl_same_token"] for c in counters_by_doc.values())),
            "near_band_published": f"{near_band[0]}_{near_band[1]}"}


def decide_g7s0(sup):
    """Единое правило NO_CARRIER_q (NEW-1) + суб-статусы; приоритет: структурный, потом CAND_LT24,
    потом DOCS_LT10. Возвращает (support_state {OK|NO_CARRIER}, substatus {q: код|''})."""
    state, sub = {}, {}
    if sup["n_docs_graft_ok"] < GDOC_MIN:
        state["Q_D"], sub["Q_D"] = "NO_CARRIER", "GRAFT_EMPTY"
    elif sup["N_qd"] < SUP_MIN_PAIRS:
        state["Q_D"], sub["Q_D"] = "NO_CARRIER", "CAND_LT24"
    elif sup["n_docs_qd"] < SUP_MIN_DOCS:
        state["Q_D"], sub["Q_D"] = "NO_CARRIER", "DOCS_LT10"
    else:
        state["Q_D"], sub["Q_D"] = "OK", ""
    if sup["n_docs_qa_candidate"] == 0:
        state["Q_A"], sub["Q_A"] = "NO_CARRIER", "BAND_EMPTY"
    elif sup["N_qa"] < SUP_MIN_PAIRS:
        state["Q_A"], sub["Q_A"] = "NO_CARRIER", "CAND_LT24"
    elif sup["n_docs_qa"] < SUP_MIN_DOCS:
        state["Q_A"], sub["Q_A"] = "NO_CARRIER", "DOCS_LT10"
    else:
        state["Q_A"], sub["Q_A"] = "OK", ""
    return state, sub


def identity_graft_probes(docs, probes):
    """<=8 identity-проб графнутых контекстов (NEW-5a — выполняются всегда): первые 2 валидных
    дока selection.support.docs с разницей индексов >= 24 (по возрастанию), от каждого <=4 пробы;
    если такой пары нет — все валидные доки, <=8 проб всего."""
    valid = [int(d) for d in docs]
    pair = None
    for i, d1 in enumerate(valid):
        for d2 in valid[i + 1:]:
            if d2 - d1 >= 24:
                pair = (d1, d2)
                break
        if pair:
            break
    chosen_docs = list(pair) if pair else valid
    out = []
    for d in chosen_docs:
        for p in [x for x in probes if x["doc"] == d and x["executed"]][:4]:
            out.append((int(d), int(p["probe_idx"])))
        if len(out) >= 8:
            break
    return out[:8], chosen_docs, ("pair_ge24" if pair else "all_valid_docs"), valid


def selection_sha7(graft_probes, pairs_qd, pairs_qa, near_band, terc_thr, seeds_info):
    blob = json.dumps({"graft": [{k: v for k, v in p.items() if k != "n_identical_excluded_doc"}
                                 for p in graft_probes],
                       "qd": pairs_qd, "qa": pairs_qa, "band": list(near_band),
                       "thr": terc_thr, "seeds": seeds_info},
                      sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# СТАДИЯ 4: измерение (стадия 4). Позиция = (doc, ctx_key, j); ctx_key = int(probe_idx) | "base".
# ══════════════════════════════════════════════════════════════════════════════
def pair_positions(pair):
    """Уникальные позиции пары в КОНТЕКСТЕ пробы (обе стороны меряются в графнутом контексте)."""
    pi = int(pair["probe_idx"])
    return [(int(pair["doc"]), (pi, int(pair["j_a"]))), (int(pair["doc"]), (pi, int(pair["j_b"])))]


def measure_positions7(docs, pairs_qd, pairs_qa, cand_by_doc, support_state):
    """Позиции замороженного selection + ANCHOR (базовый контекст, входит в P, §2.4).
    Позиции остановленного (NO_CARRIER) вопроса НЕ измеряются (бюджет, §2.3 G7-S0)."""
    skip = {q for q, v in support_state.items() if v == "NO_CARRIER"}
    pos = set()
    for prs, q in ((pairs_qd, "Q_D"), (pairs_qa, "Q_A")):
        if q in skip:
            continue
        for p in prs:
            if p["accepted"]:
                pos.update(pair_positions(p))
    anchors_skipped = []
    for d in docs:
        if cand_by_doc[d][T_PRED]["n_cand"] > 0:
            pos.add((int(d), ("base", T_PRED)))
        else:
            anchors_skipped.append(int(d))
    return sorted(pos, key=lambda x: (x[0], str(x[1][0]), x[1][1])), anchors_skipped


def build_recs7(docs, positions, scan, cand_by_doc, cand_g, gctx_keys, ce0g):
    idx = {d: i for i, d in enumerate(docs)}
    recs = {}
    for (d, key) in positions:
        kind, j = key
        i = idx[d]
        if kind == "base":
            info, ce0ctx = cand_by_doc[d][j], float(scan["ce0"][i])
            ctx_kind = "base"
        else:
            info, ce0ctx = cand_g[(d, kind)][j], float(ce0g[d][kind])
            ctx_kind = f"grafted_p{kind}"
        recs[(d, key)] = {"doc": int(d), "ctx": ctx_kind,
                          "probe_idx": (None if kind == "base" else int(kind)),
                          "j": int(j), "s": s_of(j), "tok": int(info["tok"]),
                          "cnt": int(info["cnt"]), "bucket": info["bucket"],
                          "n_cand": int(info["n_cand"]), "ce0ctx": jnum(ce0ctx),
                          "jp": [], "cej": [], "inf": [], "R": None, "M": None,
                          "is_anchor": bool(kind == "base" and j == T_PRED)}
    return recs


def phase_measure7(ids_all, gctx, positions, cand_by_doc, cand_g, ce0g, scan_y, recs,
                   k_from, k_to, fwd, nf):
    """k розыгрышей на позицию; семьи сидов §2.4 (base: %100003, grafted: %2**31)."""
    for (d, key) in positions:
        kind, j = key
        rec = recs[(d, key)]
        ce0ctx = float(rec["ce0ctx"])
        yy = int(scan_y[d])
        if kind == "base":
            ctx0 = list(ids_all[d][:T_PRED + 1])
            cand = cand_by_doc[d][j]["cand"]
        else:
            ctx0 = list(gctx[(d, kind)])
            cand = cand_g[(d, kind)][j]["cand"]
        for kk in range(k_from, k_to):
            if cand:
                jp = (pick_base8(d, j, cand, kk) if kind == "base"
                      else pick_graft8(d, kind, j, cand, kk))
            else:
                jp = None
            if jp is None:
                rec["jp"].append(None)
                rec["cej"].append(None)
                rec["inf"].append(None)
                continue
            ctx = list(ctx0)
            assert jp != int(ctx[j]), f"INSTRUMENT_DEFECT: jp == tok (doc={d} ctx={kind} j={j})"
            ctx[j] = jp
            lp = fwd(ctx)
            nf["n"] += 1
            cej = float(-lp[yy])
            rec["jp"].append(int(jp))
            rec["cej"].append(cej)
            rec["inf"].append(ce0ctx - cej)
        vals = [c for c in rec["cej"] if c is not None]
        rec["R"] = float(np.mean([c - ce0ctx for c in vals])) if vals else None
        inf = [v for v in rec["inf"] if v is not None]
        rec["M"] = float(np.mean([abs(v) for v in inf])) if inf else None
    return recs


def r_by_pos7(recs):
    return {k: (None if v.get("R") is None else float(v["R"])) for k, v in recs.items()}


def stats_pairs(pairs_q):
    """Адаптер к R6.contrast_from_pairs: ключ позиции = (probe_idx, j) — контекст пробы."""
    out = []
    for p in pairs_q:
        if not p["accepted"]:
            continue
        pi = int(p["probe_idx"])
        out.append({"doc": int(p["doc"]), "kind": p["kind"],
                    "j_a": (pi, int(p["j_a"])), "j_b": (pi, int(p["j_b"])), "probe_idx": pi})
    return out


# ══════════════════════════════════════════════════════════════════════════════
# §9 r8 — тотальная таблица next_step (TZ r8 §9) + композиция веток
# ══════════════════════════════════════════════════════════════════════════════
NS_YES = ("r9 = перенос ТОЙ ЖЕ конструкции (12 позиций графта на документ) на вторую модель "
          "(/data/Qwen/Qwen3-0.6B, RoPE — отдельное ТЗ); карточка T31/T35 получает вердикт контраста; "
          "формальное закрытие T31/T35 — отдельное ТЗ (TZ r8 §9, YES).")
NS_YES_NEG = ("r9 = сначала пересмотр операционализации знака (отдельное мини-ТЗ), затем перенос на "
              "вторую модель (Qwen3-0.6B, RoPE — отдельное ТЗ) (TZ r8 §9, YES_NEG).")
NS_NO = ("r9 = масштабная проверка (вторая длина документов или t) БЕЗ снижения порога FLOOR; "
         "T31/T35 — отдельное ТЗ (TZ r8 §9, NO/SUB_FLOOR).")
NS_B = ("r9 = (б) RPE-модель: локальный кандидат /data/Qwen/Qwen3-0.6B (RoPE, отдельное ТЗ); "
        "усиление (г) свыше 3 копий НЕ пре-регистрировано — ветка (г) исчерпана TZ r8 "
        "(TZ r8 §9, NO_CARRIER_*).")
NS_V = ("r9 = (в) тот же дизайн с ОДНИМ заранее объявленным пересчётом окна партнёрства по "
        "опубликованной доле overshoot (число фиксируется в r9-TZ до запуска); FLOOR не меняются "
        "(TZ r8 §9, ветка (в); при пограничном 0.5/0.5 исполняется только (в) — N2).")
NS_POWER = ("r9 = условно: при k'_max > k (P <= 474) — добор k до k'_max на тех же контекстах; "
            "при k'_max <= k (P >= 475) — (б) RPE (Qwen3-0.6B, отдельное ТЗ; MDE зависит от модели) "
            "(TZ r8 §9, UNKNOWN(POWER), D-R8-1).")
NS_LODO = ("r9 = добор k до k'_max на тех же контекстах (если k'_max > k, иначе — ветка POWER; "
           "при k'_max <= k (P >= 475) — (б) RPE) (TZ r8 §9, UNKNOWN(LODO), D-R8-1).")
NS_AMB = ("r9 = то же измерение шире (добор k до k'_max) + публикация распределения "
          "delta_doc; пороги FLOOR не меняются (TZ r8 §9, UNKNOWN(AMBIGUOUS)).")
NS_SUPP = ("r9 = починка вычисления статистики (не дизайна), перепуск с machine_subrevision + 1 "
           "(оба прогона публикуются) (TZ r8 §9, UNKNOWN(SUPPORT)).")
NS_DEFECT = ("r9 = починка гейта/прибора, перепуск с machine_subrevision + 1; публикуются оба "
             "прогона (TZ r8 §9, INSTRUMENT_DEFECT).")
CARD_NOTE8 = ("Карточка S11 в docs/ref-exp.md: r8 ответил на операционализацию §0/§9 r7 "
              "(усиление графта: 12 копий донора на документ, n48); исходный вопрос T31/T35 "
              "не закрывался и закрытым не считается (TZ r8 §0, §8).")

# приоритет кодов для композиции next_step (возрастающий = по TZ r8 §9)
CODE_PRIORITY = {"BR_V": 0,                # §9 (в) «приоритет над (б)» — явным нулём; ветка (г) в r8 исчерпана (N2)
                 "GRAFT_EMPTY": 1, "BAND_EMPTY": 1, "CAND_LT24": 1, "DOCS_LT10": 1,
                 "SUB_FLOOR": 2, "NO": 2, "SIGN_REVERSED": 2,
                 "YES": 3, "YES_NEG": 3, "POWER": 4, "LODO": 4, "AMBIGUOUS": 4, "SUPPORT": 4}
NS_BY_CODE = {"YES": NS_YES, "YES_NEG": NS_YES_NEG, "NO": NS_NO, "SUB_FLOOR": NS_NO,
              "GRAFT_EMPTY": NS_B, "BAND_EMPTY": NS_B, "CAND_LT24": NS_B, "DOCS_LT10": NS_B,
              "BR_V": NS_V, "POWER": NS_POWER, "LODO": NS_LODO,
              "AMBIGUOUS": NS_AMB, "SUPPORT": NS_SUPP, "SIGN_REVERSED": NS_YES_NEG,
              "INSTRUMENT_DEFECT": NS_DEFECT}


def branch_v8_codes(sup_shares_effect, sub_qd):
    """Ветка (в): NO_CARRIER_D'(CAND_LT24) и доля above на пробах С ЭФФЕКТОМ >= 0.5
    (published полоса); пустое подмножество -> доля None -> не срабатывает (K-R4-3).
    TZ r8 N2: ветка (г) исчерпана этим ТЗ — в r8 исполняется только (в) (и при пограничном 0.5/0.5)."""
    if sub_qd != "CAND_LT24":
        return []
    ov = sup_shares_effect.get("overshoot_share")
    return ["BR_V"] if (ov is not None and ov >= 0.5) else []


def next_step8(codes, label):
    """Композиция: конкатенация веток по возрастанию приоритета кода; деривативные имена
    (NO_CARRIER_BOTH/SIGN_REVERSED/_UNSTABLE) не третья ось — их код уже в списке осей."""
    if "INSTRUMENT_DEFECT" in codes:
        return NS_DEFECT + " " + CARD_NOTE8
    uniq = []
    for c in codes:
        if c not in uniq:
            uniq.append(c)
    uniq.sort(key=lambda c: (CODE_PRIORITY.get(c, 5), c))
    # позиция текста = минимум приоритетов кодов, его порождающих; порядок ТЕКСТОВ по
    # (min-prio, текст): §9 «(в) приоритет над (б)» выполняется и когда (б) порождена
    # второй осью (BAND_EMPTY/CAND_LT24), иначе позиционный tie-break ломал бы приоритет
    prio_of = {}
    for c in uniq:
        for t in ([NS_BY_CODE[c]] if c in NS_BY_CODE else []):
            p = CODE_PRIORITY.get(c, 5)
            prio_of[t] = min(prio_of.get(t, 99), p)
    parts = sorted(prio_of, key=lambda t: (prio_of[t], t))
    # (тексты дедуплицированы по построению; коды осей видны в verdict.codes)
    if not parts:
        parts = [NS_AMB]
    if label.endswith("_PARTIAL_LODO"):
        # суффикс не порождает отдельного шага (M-R3-3): источник next_step — ветки решённых статусов
        parts = [p for p in parts] + [
            "Суффикс _PARTIAL_LODO опубликован; отдельного шага не порождает (TZ r8 §2.3)."]
    return " || ".join(parts + [CARD_NOTE8])


# ══════════════════════════════════════════════════════════════════════════════
# СТАДИЯ 5: analyze (машина статусов — приоритет/дизъюнктность r6 + суб-статусы r7)
# ══════════════════════════════════════════════════════════════════════════════
Q_TAG = {"Q_D": "D\u2032", "Q_A": "A\u2032"}


def analyze8(sel, recs, docs, support_state, sub, shares_eff_pub):
    """contrasts/verdict; остановленный вопрос — null-заполнение по r6-прецеденту (§2.3 G8-S0 v3)."""
    Rb = r_by_pos7(recs)
    contr, stab_val = {}, {}
    for name, floor, pairs in (("Q_D", FLOOR_D, sel["pairs_q_d_prime"]),
                               ("Q_A", FLOOR_R, sel["pairs_q_a_prime"])):
        state = support_state[name]
        acc = stats_pairs(pairs) if state == "OK" else []
        c = R6.contrast_from_pairs(acc, Rb, docs, floor, seed_boot=SEED_BOOT8, boot_b=BOOT_B)
        c["support_state"] = state
        c["substatus"] = sub[name]
        c["n_pairs_selected"] = int(sum(1 for p in pairs if p["accepted"]))
        if state == "NO_CARRIER":
            stab = {"value": None, "label": "N/A (измерений вопроса нет)", "n_runs": 0,
                    "n_sign_preserved": None, "n_status_preserved": None, "runs": [],
                    "rule": R6.LODO_RULE_TEXT}
            status, reason = "NO_CARRIER", sub[name]
            c["split_half"] = {}
        else:
            status_raw, reason_raw = R6.status_of(c, floor, state)
            c["status_raw"], c["reason_raw"] = status_raw, reason_raw
            if c.get("sign") is not None:
                docs_used = [int(d) for i, d in enumerate(docs)
                             if c["delta_doc"][i] is not None]
                stab = R6.lodo_stability(c, acc, Rb, docs_used, floor)
            else:
                stab = {"value": None, "label": "N/A (нет контраста)", "n_runs": 0,
                        "n_sign_preserved": None, "n_status_preserved": None, "runs": [],
                        "rule": R6.LODO_RULE_TEXT}
            status, reason = R6.apply_lodo(status_raw, reason_raw, stab["value"])
            c["split_half"] = (R6.split_half_block(acc, recs, docs, floor)
                               if state == "OK" and c.get("sign") is not None else {})
        c.update(status=status, reason=reason, lodo=stab,
                 status_raw=c.get("status_raw"), reason_raw=c.get("reason_raw"))
        if status == "NO_CARRIER":
            c["label"] = f"NO_CARRIER_{Q_TAG[name]}({reason})"
        else:
            c["label"] = status + (f"({reason})" if reason else "")
        contr[name] = c
        stab_val[name] = stab["value"]
    label = R6.closure_label(contr["Q_D"]["status"], contr["Q_A"]["status"],
                             stab_val["Q_D"], stab_val["Q_A"])
    codes = []
    for q in ("Q_D", "Q_A"):
        st, rs = contr[q]["status"], contr[q]["reason"]
        if st == "UNKNOWN":
            codes += [x for x in str(rs).split(",") if x]
        elif st == "NO_CARRIER":
            codes.append(rs)                       # суб-статус = код ветки (§9)
        elif st in ("YES", "YES_NEG", "NO", "SUB_FLOOR"):
            codes.append(st)
    if support_state["Q_D"] == "NO_CARRIER" and sub["Q_D"] == "CAND_LT24":
        codes += branch_v8_codes(shares_eff_pub, sub["Q_D"])
    verdict = {"closure": label, "q_d": contr["Q_D"]["status"], "q_a": contr["Q_A"]["status"],
               "reason_d": contr["Q_D"]["reason"], "reason_a": contr["Q_A"]["reason"],
               "substatus": dict(sub),
               "stability": {"q_d": stab_val["Q_D"], "q_a": stab_val["Q_A"],
                             "detail_d": contr["Q_D"]["lodo"], "detail_a": contr["Q_A"]["lodo"]},
               "rule_text": RULE_TEXT8, "next_step": next_step8(codes, label),
               "code_priority": dict(CODE_PRIORITY),
               "s9_mandatory": R6.needs_section9(label), "codes": codes}
    return contr, verdict


def shares_all(probes, near_band):
    """Публикуемые доли: по обеим полосам x две популяции (все пробы / пробы С ЭФФЕКТОМ)."""
    return {"narrow_all": shares7(probes, NEAR, False),
            "narrow_effect": shares7(probes, NEAR, True),
            "wide_all": shares7(probes, NEAR_WIDE, False),
            "wide_effect": shares7(probes, NEAR_WIDE, True),
            "published_band": f"{near_band[0]}_{near_band[1]}",
            "published_all": shares7(probes, near_band, False),
            "published_effect": shares7(probes, near_band, True)}


RULE_TEXT8 = (
    "S0: провал G8-1…G8-9 => INSTRUMENT_DEFECT (вердикта нет); G8-0 провал = STOP до измерений. "
    f"NO_CARRIER_q <=> not support_ok(selection_q) (единое правило NEW-1): суб-статусы GRAFT_EMPTY "
    f"(доков с >=1 успешным графтом < {GDOC_MIN}, Q_D'), BAND_EMPTY (n_docs_qa_candidate == 0, Q_A'), "
    f"CAND_LT24 (пар < {SUP_MIN_PAIRS}), DOCS_LT10 (доков < {SUP_MIN_DOCS}); имя берёт первым "
    "сработавший в этом порядке. UNKNOWN(POWER_SUPPORT) в r8 не наступает (N-R3-3); живая ветка "
    "r6-кода = нестыковка гейтов -> INSTRUMENT_DEFECT-разбор. "
    f"S2: одна эскалация k' = min(k'_max, max(k+1, ceil(k*(mde_80/FLOOR)^2))), k'_max = "
    f"min({K_MAX}, floor(({BUDGET_FWD} - n_fixed_actual)/P)) — n_fixed = 680 (F-R8-4); k'_max >= 7 "
    "только при P <= 474, при P >= 475 эскалация невозможна (D-R8-1). "
    "S3: YES/YES_NEG/NO/SUB_FLOOR/UNKNOWN(POWER|AMBIGUOUS|SUPPORT) — дословная машина r6 "
    "(t-ДИ решающая, знак-тест k_min(n_used) точный бином, бутстрап робастность). "
    f"S4: LODO по фактическому n_docs_used r8 (STABLE = счётчики == n_used; SIGN_UNSTABLE = "
    "знак-счётчик < k_min(n_used); else PARTIAL+суффикс _PARTIAL_LODO). "
    f"Ветка §9 (в) — при NO_CARRIER_D'(CAND_LT24) и доле above на пробах С ЭФФЕКТОМ "
    ">= 0.5 (published полоса); ветка (г) исчерпана TZ r8 (N2: при 0.5/0.5 исполняется только (в)). "
    f"success графта = (A^g[j_g] >= 2*A[j_g]) И (candidates^g(j_g) != empty); fail_reason=null "
    f" <=> success; FLOOR_D={FLOOR_D} FLOOR_R={FLOOR_R}; окна пар ln1.5; ds>=20 (Q_D'); cap "
    f"{PAIRS_MAX_D}/{PAIRS_MAX_A} пар/док; {N_PROBES_MAX} проб/док; сиды измерения SEED8/SEED_BOOT8 (TZ r8 §2.4).")


# ══════════════════════════════════════════════════════════════════════════════
# ГЕЙТЫ G8 (r6 G6 с точечными заменами + G8_3g + G8_4 кросс-прогоновый + G8_4p identity)
# ══════════════════════════════════════════════════════════════════════════════
def gate_g8_0(pool48, pool16, sha48):
    ok_bytes = list(pool48["texts"][:16]) == list(pool16["texts"])
    return {"ok": bool(ok_bytes and sha48 == POOL48_SHA), "n16_prefix_equal": bool(ok_bytes),
            "pool_n48_sha256": sha48, "sha_expected": POOL48_SHA,
            "note": "G8-0 суперсет: texts[:16] == n16 побайтово; равенство полных fp не требуется "
                    "(F-POOL v3)"}


def gate_g8_3g(cand_g, gctx, k_sample=2):
    """G8_3g: стор для графнутых контекстов не определён — само-воспроизводимость генератора
    (два вызова -> идентичные списки кандидатов и pick'ов)."""
    miss, n = [], 0
    for (d, pi), cg in cand_g.items():
        again = doc_cand_info(list(gctx[(d, pi)]))
        again2 = doc_cand_info(list(gctx[(d, pi)]))
        n += 1
        for j, info in cg.items():
            if (again[j]["cand"] != info["cand"] or again2[j]["cand"] != info["cand"]):
                miss.append({"doc": d, "probe": pi, "j": j, "why": "candidates differ"})
        for j, info in cg.items():
            if not info["cand"]:
                continue
            for kk in range(k_sample):
                p1 = pick_graft8(d, pi, j, info["cand"], kk)
                p2 = pick_graft8(d, pi, j, again2[j]["cand"], kk)
                if p1 != p2:
                    miss.append({"doc": d, "probe": pi, "j": j, "why": "pick differs"})
    return {"ok": not miss, "n_ctx": n, "n_mismatch": len(miss), "mismatches": miss[:10],
            "note": "детерминизм кандидатов/pick в графнутом контексте (стор не определён)"}


def gate_g8_4p(devs_base, devs_graft):
    mb = max(devs_base, default=None)
    mg = max(devs_graft, default=None)
    ok = bool(mb is not None and mb == 0.0 and (mg is None or mg == 0.0))
    return {"ok": ok, "tol": 0.0, "n_base": len(devs_base), "n_grafted": len(devs_graft),
            "max_abs_dev_base": jnum(mb), "max_abs_dev_grafted": jnum(mg),
            "note": "identity базовых (cej==ce0) + графнутых (cej==ce0^g); графнутые <=8 — всегда "
                    "(NEW-5a)"}


def gate_g8_4(probes, r7_art, tol=1e-12):
    """G8_4 (НОВОЕ, TZ r8 §2.1/§3 M6): кросс-прогоновый identity первых 4 проб против артефакта r7.
    Соединение по (doc, probe_idx); сравнение СКАЛЯРНЫХ полей A_g и ce0_g (допуск 1e-12);
    отдельная проверка равенства j_g. Полный вектор A^g и ids_g в артефакте r7 не хранятся
    (сравнение только по следствиям). Провал => INSTRUMENT_DEFECT (не статус вопроса).
    На смоуке (--limit-docs 12) — 12x4 контекста (TZ r8 §3)."""
    r7_by_key = {(int(p["doc"]), int(p["probe_idx"])): p
                 for p in r7_art["grafts"]["probes"] if int(p["probe_idx"]) < 4}
    docs_seen = {int(p["doc"]) for p in probes}
    n_compared, max_ag, max_ce, j_ok, missing = 0, 0.0, 0.0, True, []
    for p in probes:
        if int(p["probe_idx"]) >= 4:
            continue
        q = r7_by_key.get((int(p["doc"]), int(p["probe_idx"])))
        if q is None:
            missing.append([int(p["doc"]), int(p["probe_idx"])])
            continue
        n_compared += 1
        max_ag = max(max_ag, abs(float(p["A_g"]) - float(q["A_g"])))
        max_ce = max(max_ce, abs(float(p["ce0_g"]) - float(q["ce0_g"])))
        if int(p["j_g"]) != int(q["j_g"]):
            j_ok = False
    expected = 4 * len(docs_seen)
    ok = bool(not missing and n_compared == expected and j_ok
              and max_ag <= tol and max_ce <= tol)
    return {"ok": ok, "tol": tol, "n_compared": int(n_compared), "n_expected": int(expected),
            "max_abs_dev_Ag": jnum(max_ag), "max_abs_dev_ce0g": jnum(max_ce),
            "j_g_equal": bool(j_ok), "missing": missing[:10],
            "r7_artifact_sha16": R7_ART_SHA256[:16],
            "note": "identity первых 4 проб r8 == r7 по (doc, probe_idx); скаляры A_g/ce0_g; "
                    "провал = INSTRUMENT_DEFECT (кросс-прогоновая детерминизма)"}


def gate_g8_6(est, n_forwards, printed_before):
    return {"ok": bool(printed_before and n_forwards <= BUDGET_FWD), "n_fwd_est": est,
            "n_forwards": int(n_forwards), "budget": BUDGET_FWD,
            "printed_before_measurement": bool(printed_before)}


def gate_g8_7(artifact, report_path=REPORT_PATH, artifact_only=False):
    bad, cjk, term = wording7(obj=artifact)
    rep_exists = os.path.exists(report_path)
    hits = bad + cjk + term
    if rep_exists:
        with open(report_path, "r", encoding="utf-8") as f:
            b2, c2, t2 = wording7(text=f.read())
        hits += [dict(h, scope="report") for h in b2 + c2 + t2]
    if artifact_only:
        # прогон: ok = только артефактная часть (r6-прецедент: отчёт пишется после прогона, D-2);
        # полный гейт (артефакт+отчёт) пересчитывается --reanalyze
        return {"ok": not hits, "hits": hits, "report_exists": rep_exists,
                "report_path": report_path,
                "note": "artifact-only ok; отчётная часть pending (D-2), полный G8_7 — --reanalyze"}
    return {"ok": bool(rep_exists and not hits), "hits": hits, "report_exists": rep_exists,
            "report_path": report_path,
            "note": "артефактная часть — всегда; отчётная — при наличии отчёта (D-2)"}


def _g8_8_contrast_check(base, reart, tol=1e-12):
    """(2) contrasts/verdict 1e-12, метка идентична (логика r7 G7-8, дословно; схема Q_D/Q_A)."""
    diffs = []
    for q in ("Q_D", "Q_A"):
        b, r = base["contrasts"][q], reart["contrasts"][q]
        for key in ("mean", "median", "sd_doc", "mde_80", "sign_test_p", "n_used", "k_same"):
            vb, vr = b.get(key), r.get(key)
            if vb is not None and vr is not None:
                diffs.append(abs(float(vb) - float(vr)))
        for key in ("ci_t", "ci_boot"):
            if b.get(key) and r.get(key):
                diffs += [abs(float(x) - float(y)) for x, y in zip(b[key], r[key])]
        if str(b.get("status")) != str(r.get("status")) or str(b.get("substatus")) != \
                str(r.get("substatus")):
            diffs.append(float("inf"))
    label_ok = str(base["verdict"]["closure"]) == str(reart["verdict"]["closure"])
    if str(base["verdict"].get("next_step")) != str(reart["verdict"].get("next_step")):
        diffs.append(float("inf"))   # R1-ревью NOTE (G7-8): next_step — тоже детерминант артефакта
    mx = max(diffs, default=0.0)
    return {"ok": bool(mx <= tol and label_ok), "max_abs_diff": jnum(mx), "tol": tol,
            "closure_identical": bool(label_ok), "closure_base": base["verdict"]["closure"],
            "closure_reanalyze": reart["verdict"]["closure"]}


def support_from_artifact(art):
    """G8_8 (1, M1): пересчёт ВСЕХ 14 полей support из источников артефакта ТОЙ ЖЕ функцией
    support_stage3, что в прогоне (не реимплементация). Источники (TZ r8 §2.4):
    docs ← meta.docs; n_docs_graft_ok/docs_graft_ok ← пробы (>=1 успеха на док);
    docs_qa_candidate/n_docs_qa_candidate ← пробы с success И qa_pairable == 'ok' (предикат
    qa_candidate_docs ровно); N_qd/n_docs_qd/docs_qd ← accepted-ряды pairs_q_d_prime;
    N_qa/n_docs_qa/docs_qa ← accepted-ряды pairs_q_a_prime; n_rej_ds ← ряды с reason 'ds_lt_20';
    n_excl_same_token ← перечислением полосы (j* ∈ полоса; такие ряды не порождаются);
    near_band_published ← selection.near_band."""
    docs = [int(d) for d in art["meta"]["docs"]]
    probes = art["grafts"]["probes"]
    pairs_qd = art["selection"]["pairs_q_d_prime"]
    pairs_qa = art["selection"]["pairs_q_a_prime"]
    band = NEAR if art["selection"]["near_band"] == "narrow" else NEAR_WIDE
    js = [j for j in band_js(band) if J_POP[0] <= j <= J_POP[1]]
    jstar = {int(d): int(js_) for d, js_ in zip(docs, art["scan"]["j_star"])}
    counters = {}
    for d in docs:
        rows = [p for p in pairs_qd if p["doc"] == d]
        counters[d] = {"n_rej_ds": int(sum(1 for p in rows
                                           if p.get("reason") == f"ds_lt_{DS_MIN_D}")),
                       "n_excl_same_token": int(jstar[d] in js)}
    return support_stage3(docs, probes, pairs_qd, pairs_qa, band, counters)


def _synth_nonempty_artifact(n_docs=12, k=6):
    """(c, NOTE-6 r7): синтетический артефакт с НЕПУСТЫМИ контрастами на обеих осях
    (pairs_used > 0). Собирается теми же функциями машины (support_stage3/decide_g7s0/analyze8),
    поэтому хранимые support/contrasts/verdict побайтово равны пересчёту (детерминизм: SEED_BOOT8, B)."""
    docs = list(range(n_docs))
    probes, pairs_qd, pairs_qa, recs = [], [], [], {}
    for d in docs:
        for pi, j_g in ((0, 190), (1, 192)):
            probes.append({"doc": d, "probe_idx": pi, "j_g": j_g, "s_g": s_of(j_g),
                           "j_star": 223, "tok_w": 77, "A_jstar": 0.9,
                           "A_base": 0.02, "A_g": 0.5, "effect": True,
                           "delta_A": 0.48, "success": True, "fail_reason": None,
                           "window_class_2_4": "in", "window_class_2_8": "in",
                           "ratio_narrow": 1.0, "ratio_wide": 1.0,
                           "qa_pairable": "ok", "ce0_g": 0.1, "ce0_delta": 0.0,
                           "n_cand_g": 5, "w_in_far_pre": 0, "executed": True,
                           "n_identical_excluded_doc": 0,
                           "sha16_ids_g": "synth0000000000000"})
        for pi, (j_a, j_b) in ((0, (221, 190)), (1, (220, 192))):
            pairs_qd.append({"doc": d, "kind": "Q_D", "probe_idx": pi, "j_a": j_a, "j_b": j_b,
                             "s_a": s_of(j_a), "s_b": s_of(j_b), "A_g_a": 0.5, "A_g_b": 0.5,
                             "dlnA": 0.0, "ds": abs(s_of(j_a) - s_of(j_b)),
                             "near_band": "2_4", "accepted": True, "reason": ""})
            pairs_qa.append({"doc": d, "kind": "Q_A", "probe_idx": pi, "j_a": j_g,
                             "j_b": j_b + 1, "s_a": s_of(j_g), "s_b": s_of(j_b + 1),
                             "A_g_a": 0.5, "A_base_a": 0.02, "A_g_b": 0.5, "A_base_b": 0.02,
                             "ds": abs(s_of(j_g) - s_of(j_b + 1)),
                             "accepted": True, "reason": ""})
        for pi, (j_a, j_b) in ((0, (221, 190)), (1, (220, 192))):
            for j, v in ((j_a, 0.5), (j_b, 0.1), (j_b + 1, 0.1)):
                recs[(d, (pi, j))] = {"doc": d, "ctx": f"grafted_p{pi}", "probe_idx": pi, "j": j,
                                      "s": s_of(j), "tok": 500 + j, "cnt": 1, "bucket": "B1",
                                      "n_cand": 5, "ce0ctx": 0.0,
                                      "jp": [500 + j + 1] * k, "cej": [v] * k,
                                      "inf": [-v] * k, "R": v, "M": abs(v),
                                      "is_anchor": False}
        recs[(d, ("base", T_PRED))] = {"doc": d, "ctx": "base", "probe_idx": None, "j": T_PRED,
                                       "s": s_of(T_PRED), "tok": 500, "cnt": 1, "bucket": "B1",
                                       "n_cand": 5, "ce0ctx": 0.0,
                                       "jp": [501] * k, "cej": [0.05] * k, "inf": [-0.05] * k,
                                       "R": 0.05, "M": 0.05, "is_anchor": True}
    band = NEAR
    # counters — теми же формулами, что в прогоне (build_pairs_qd7): n_excl_same_token = 1, если
    # j* в near-полосе (j_n == j* исключается), иначе 0; n_rej_ds = 0 (все пары синт. приняты)
    js = [j for j in band_js(band) if J_POP[0] <= j <= J_POP[1]]
    sup = support_stage3(docs, probes, pairs_qd, pairs_qa, band,
                         {d: {"n_rej_ds": 0, "n_excl_same_token": int(223 in js)} for d in docs})
    state, sub = decide_g7s0(sup)
    contr, verdict = analyze8({"pairs_q_d_prime": pairs_qd, "pairs_q_a_prime": pairs_qa},
                              recs, docs, state, sub,
                              {"overshoot_share": None, "undershoot_share": None})
    positions = [recs[key] for key in
                 sorted(recs, key=lambda x: (x[0], str(x[1][0]), x[1][1]))]
    return {"source": "synthetic G8_8 (c)", "kind": KIND, "machine": MACHINE,
            "machine_subrevision": MACHINE_SUBREVISION,
            "meta": {"machine": MACHINE, "machine_subrevision": MACHINE_SUBREVISION,
                     "docs": docs, "status": "ok"},
            "scan": {"j_star": [223] * n_docs},
            "grafts": {"probes": probes},
            "selection": {"pairs_q_d_prime": pairs_qd, "pairs_q_a_prime": pairs_qa,
                          "support": sup, "support_state": state, "substatus": sub,
                          "near_band": "narrow"},
            "measure": {"positions": positions, "n_positions": len(positions)},
            "contrasts": contr, "verdict": verdict,
            "gates": {}, "status": "ok", "deviations": []}


def _g8_8_core(art, tol=1e-12):
    """Чистый G8_8-пайплайн по dict-артефакту: (1) support пересчитан == хранимому;
    (2) contrasts/verdict 1e-12. Фальшивый support_state ловит assert в analyze8_from_artifact.
    Возвращает bool ok (без file I/O)."""
    contr, verdict = analyze8_from_artifact(art)
    sup_re = support_from_artifact(art)
    if sup_re != art["selection"]["support"]:
        return False
    base = {"contrasts": art.get("contrasts", {}), "verdict": art.get("verdict", {})}
    reart = {"contrasts": contr, "verdict": verdict}
    g = _g8_8_contrast_check(base, reart, tol)
    return bool(g["ok"])


def g8_8_battery(art, tol=1e-12):
    """Адверсариальная батарея (F-R8-5, TZ r8 §2.4):
    (a) +4 фиктивные принятые Q_D-пары (support не тронут) => G8_8 ok=False (не ok=True, как в r7);
    (b) подделка support под OK => провал (assert или гейт);
    (c) синтетический артефакт с непустыми контрастами (NOTE-6) => G8_8 ok=True;
    (c-M1) мутация ХРАНИМОГО контраста +1e-3 в mean => G8_8 ok=False."""
    res = {}
    # (a)
    art_a = json.loads(json.dumps(art))
    real_acc = [p for p in art_a["selection"]["pairs_q_d_prime"] if p.get("accepted")]
    if real_acc:
        fake = json.loads(json.dumps(real_acc[0]))
    else:
        d0 = int(art_a["meta"]["docs"][0])
        fake = {"doc": d0, "kind": "Q_D", "probe_idx": 0, "j_a": 221, "j_b": 190,
                "s_a": s_of(221), "s_b": s_of(190), "A_g_a": 0.5, "A_g_b": 0.5,
                "dlnA": 0.0, "ds": 20, "near_band": "2_4", "accepted": True, "reason": ""}
    art_a["selection"]["pairs_q_d_prime"] = \
        art_a["selection"]["pairs_q_d_prime"] + [json.loads(json.dumps(fake)) for _ in range(4)]
    res["a_fake_pairs_rejected"] = _g8_8_core(art_a, tol) is False
    # (b)
    art_b = json.loads(json.dumps(art))
    docs = [int(d) for d in art_b["meta"]["docs"]]
    art_b["selection"]["support"] = {
        "docs": docs, "n_docs_graft_ok": len(docs), "docs_graft_ok": docs,
        "n_docs_qa_candidate": min(len(docs), 12), "docs_qa_candidate": docs[:12],
        "N_qd": 24, "n_docs_qd": 12, "docs_qd": sorted(docs[:12]),
        "N_qa": 24, "n_docs_qa": 12, "docs_qa": sorted(docs[:12]),
        "n_rej_ds": 0, "n_excl_same_token": 0,
        "near_band_published": art_b["selection"]["support"]["near_band_published"]}
    art_b["selection"]["support_state"] = {"Q_D": "OK", "Q_A": "OK"}
    art_b["selection"]["substatus"] = {"Q_D": "", "Q_A": ""}
    try:
        res["b_forged_support_rejected"] = _g8_8_core(art_b, tol) is False
    except AssertionError:
        res["b_forged_support_rejected"] = True   # внутренний assert = поймано (F-R8-5)
    # (c) + (c-M1)
    synth = _synth_nonempty_artifact()
    res["c_nonempty_ok"] = _g8_8_core(synth, tol) is True
    synth_m = json.loads(json.dumps(synth))
    synth_m["contrasts"]["Q_D"]["mean"] = float(synth_m["contrasts"]["Q_D"]["mean"]) + 1e-3
    res["c_m1_stored_contrast_mutation_rejected"] = _g8_8_core(synth_m, tol) is False
    res["ok"] = bool(all(res.values()))
    return res


def gate_g8_8(base, reart, art, tol=1e-12):
    """G8_8 (расширено, F-R8-5/M1): disk-only реанализ: (1) support пересчитан из источников
    §2.4 (ВСЕ 14 полей) == хранимому побайтово; (2) contrasts/verdict 1e-12, метка идентична;
    (3) батарея (a)/(b)/(c) + мутация хранимого контраста +1e-3 => ok=False."""
    cc = _g8_8_contrast_check(base, reart, tol)
    sup_re = support_from_artifact(art)
    sup_stored = art["selection"]["support"]
    sup_diffs = {k: (sup_stored.get(k), sup_re.get(k))
                 for k in set(sup_stored) | set(sup_re)
                 if sup_stored.get(k) != sup_re.get(k)}
    battery = g8_8_battery(art, tol)
    ok = bool(cc["ok"] and not sup_diffs and battery["ok"])
    return {"ok": ok, "max_abs_diff": cc["max_abs_diff"], "tol": tol,
            "closure_identical": cc["closure_identical"], "closure_base": cc["closure_base"],
            "closure_reanalyze": cc["closure_reanalyze"],
            "support_recomputed_equal": not bool(sup_diffs), "support_diffs": sup_diffs,
            "battery": battery}


def gate_g8_9(tinfo, log_path, meta):
    """G8_9 (TZ r8 §3): trackio — config (started_at/script_sha/seed7/seed8/seed_store/seed_boot8/
    torch_version/tz_sha/tz_revision/run_revision (целое)/machine/machine_subrevision/log_md5 финальный),
    stage-точки, финальный status; run name expS11_probe_r8_r1. M2: machine/machine_subrevision
    сверяются с meta артефакта."""
    need = ("tz_revision", "run_revision", "machine", "machine_subrevision", "started_at",
            "script_sha", "seed7", "seed8", "seed_store", "seed_boot8", "torch_version",
            "tz_sha", "log_md5")
    cfg = tinfo.get("config_fields") or {}
    missing = [k for k in need if k not in cfg]
    types_ok = (isinstance(cfg.get("tz_revision"), str)
                and isinstance(cfg.get("run_revision"), int)
                and isinstance(cfg.get("machine_subrevision"), int))
    log_md5_ok = cfg.get("log_md5") is not None and R6.md5_file(log_path) == cfg["log_md5"]
    m2_ok = (cfg.get("machine") == meta.get("machine")
             and cfg.get("machine_subrevision") == meta.get("machine_subrevision"))
    return dict(tinfo, ok=bool(tinfo.get("init_ok") and tinfo.get("stages")
                               and tinfo.get("final_status") and not missing and types_ok
                               and log_md5_ok and m2_ok),
                config_missing=missing, config_types_ok=bool(types_ok),
                log_md5_ok=bool(log_md5_ok), meta_crosscheck_ok=bool(m2_ok))


GATE_ORDER8 = [f"G8_{i}" for i in range(1, 11)]
S0_PENDING_POST_RUN = ("G8_9",)


def gates8_s0(gates):
    keys = [k for k in GATE_ORDER8 if k in gates and int(k.split("_")[1]) <= 9]
    bad = [k for k in keys if gates[k].get("ok") is False]
    return (not bad), keys, bad


def s8_recheck(gates):
    return gates8_s0({k: v for k, v in gates.items() if k not in S0_PENDING_POST_RUN})


# ══════════════════════════════════════════════════════════════════════════════# ОПИСАТЕЛЬНЫЕ БЛОКИ (§3.5 стадия 5) — в вердикт не входят
# ══════════════════════════════════════════════════════════════════════════════
LAYER_GROUPS = R6.LAYER_GROUPS
BUCKET_GROUPS = R6.BUCKET_GROUPS


def descriptive7(sel, recs, docs, scan, probes, support_state, ident_graft_info, donors):
    desc = {}
    idx = {d: i for i, d in enumerate(docs)}
    desc["graft_success_share_by_doc"] = {
        str(d): [sum(1 for p in probes if p["doc"] == d and p["success"]),
                 sum(1 for p in probes if p["doc"] == d)] for d in docs}
    desc["delta_A_probes"] = [p["delta_A"] for p in probes]
    desc["ce0_delta_probes"] = [p["ce0_delta"] for p in probes]
    desc["w_in_far_pre_probes"] = [p["w_in_far_pre"] for p in probes]
    desc["j_star_distribution"] = {}
    for d in docs:
        j = int(donors[d]["j_star"])
        desc["j_star_distribution"][str(j)] = desc["j_star_distribution"].get(str(j), 0) + 1
    anc = [v for v in recs.values() if v["is_anchor"] and v["R"] is not None]
    desc["R_anchor"] = {"n": len(anc), "mean": jnum(float(np.mean([v["R"] for v in anc])))
                        if anc else None,
                        "expectation_note": "F-R6-3 r6: R_anchor > 0 (s=1) — описательно"}
    desc["M_measured"] = {"mean": jnum(float(np.mean([v["M"] for v in recs.values()
                                                      if v["M"] is not None])))
                          if any(v["M"] is not None for v in recs.values()) else None}
    ratios = [p["ratio_narrow"] for p in probes if p.get("ratio_narrow") is not None]
    desc["max_ratio_to_near_max"] = jnum(max(ratios)) if ratios else None
    bk = {}
    for v in recs.values():
        bk[v["bucket"]] = bk.get(v["bucket"], 0) + 1
    desc["buckets_measured"] = bk
    lay = {}
    for lg, (lo, hi) in LAYER_GROUPS.items():
        vals = []
        for v in recs.values():
            i = idx[v["doc"]]
            vals.append(float(np.mean([scan["A_layer"][i][L][v["j"]] for L in range(lo, hi)])))
        lay[lg] = jnum(float(np.mean(vals))) if vals else None
    desc["layer_thirds_base_ctx"] = {"values": lay,
                                     "note": "слои хранятся только для базового скана (F5); "
                                             "значения — для измеренных j в базовом контексте"}
    desc["identity_graft"] = ident_graft_info
    desc["stopped_questions_note"] = {q: "NO_CARRIER: измерений вопроса нет (§2.3 G7-S0)"
                                      for q, v in support_state.items() if v == "NO_CARRIER"}
    return desc


# ══════════════════════════════════════════════════════════════════════════════
# РЕАНАЛИЗ (disk-only, G7-8): побайтово тот же код анализа по полям артефакта
# ══════════════════════════════════════════════════════════════════════════════
def recs_from_artifact(art):
    recs = {}
    for p in art.get("measure", {}).get("positions", []):
        kind = "base" if p.get("ctx") == "base" else int(p["probe_idx"])
        recs[(int(p["doc"]), (kind, int(p["j"])))] = {
            "doc": int(p["doc"]), "probe_idx": p.get("probe_idx"), "j": int(p["j"]),
            "ce0ctx": p.get("ce0ctx"), "cej": [x for x in (p.get("cej") or []) if x is not None],
            "inf": [x for x in (p.get("inf") or []) if x is not None],
            "R": p.get("R"), "M": p.get("M")}
    return recs


def support_state_from_art(art):
    sup = art["selection"]["support"]
    st, sub = decide_g7s0(sup)
    stored = art["selection"].get("support_state")
    assert stored is None or dict(stored) == st, \
        f"support_state в артефакте {stored} != пересчитанный {st}"
    stored_sub = art["selection"].get("substatus")
    assert stored_sub is None or dict(stored_sub) == sub, \
        f"substatus в артефакте {stored_sub} != пересчитанный {sub}"
    art["selection"]["support_state_recomputed"] = st
    return st, sub


def analyze8_from_artifact(art):
    docs = [int(d) for d in art["selection"]["support"]["docs"]]
    recs = recs_from_artifact(art)
    state, sub = support_state_from_art(art)
    sel = {"pairs_q_d_prime": art["selection"]["pairs_q_d_prime"],
           "pairs_q_a_prime": art["selection"]["pairs_q_a_prime"]}
    probes = art.get("grafts", {}).get("probes", [])
    band = NEAR if art["selection"]["near_band"] == "narrow" else NEAR_WIDE
    shares_eff = shares7(probes, band, True)
    return analyze8(sel, recs, docs, state, sub, shares_eff)


def reanalyze(artifact_path, out_path=None, quiet=False):
    """disk-only реанализ (G8_8 расширенный): support из источников + contrasts/verdict 1e-12 + батарея."""
    with open(artifact_path, "r", encoding="utf-8") as f:
        art = json.load(f)
    contr, verdict = analyze8_from_artifact(art)
    base = {"contrasts": art.get("contrasts", {}), "verdict": art.get("verdict", {})}
    reart = {"contrasts": contr, "verdict": verdict}
    g = gate_g8_8(base, reart, art) if base["contrasts"] and base["verdict"] else \
        {"ok": None, "note": "в артефакте нет contrasts/verdict — сравнивать нечего"}
    out = {"source": "s11_v3_probe_r8 --reanalyze", "machine": art.get("machine"),
           "machine_subrevision": art.get("meta", {}).get("machine_subrevision"),
           "artifact_path": artifact_path, "artifact_sha256": sha256_file(artifact_path),
           "contrasts": contr, "verdict": verdict,
           "gates_reanalyze": {"G8_8": g, "G8_7": gate_g8_7(art)},
           "marker": MARKER + " (reanalyze)"}
    path = out_path or (artifact_path + ".reanalyze.json")
    dump_json_atomic(out, path)
    if not quiet:
        for q in ("Q_D", "Q_A"):
            c = contr[q]
            logline(f"reanalyze {q}: label={c.get('label')} mean={c.get('mean')} "
                    f"ci_t={c.get('ci_t')} n_used={c.get('n_used')} k_same={c.get('k_same')} "
                    f"p={c.get('sign_test_p')} mde={c.get('mde_80')} "
                    f"stability={c.get('lodo', {}).get('label')}")
        logline(f"reanalyze closure={verdict['closure']} | G8_8 ok={g.get('ok')} "
                f"max_abs_diff={g.get('max_abs_diff')} identical={g.get('closure_identical')} "
                f"support_equal={g.get('support_recomputed_equal')} battery={g.get('battery', {}).get('ok')}")
        logline(f"reanalyze G8_7: ok={out['gates_reanalyze']['G8_7']['ok']} "
                f"report_exists={out['gates_reanalyze']['G8_7']['report_exists']} "
                f"hits={len(out['gates_reanalyze']['G8_7']['hits'])}")
        logline(f"reanalyze artifact -> {path}")
    return out, g


# ══════════════════════════════════════════════════════════════════════════════
# trackio (AGENTS §7): expS11_probe_r8_r1; G8_9: tz_revision/run_revision/log_md5 финальный
# ══════════════════════════════════════════════════════════════════════════════
def trackio_init(args, self_sha, started, pool_sha, tz_rev, torch_version):
    cfg = {"started_at": started, "device": "cpu", "model": Z.MODEL, "log": args.log,
           "script_sha": self_sha, "seed7": SEED7, "seed8": SEED8, "seed_store": SEED_STORE,
           "seed_boot8": SEED_BOOT8, "torch_version": torch_version,
           "pool_n48_sha256": pool_sha, "t_pred": T_PRED,
           "threads": R6.N_THREADS, "machine": MACHINE, "machine_subrevision": MACHINE_SUBREVISION,
           "tz_sha": TZ_SHA256, "tz_revision": tz_rev, "run_revision": RUN_REVISION,
           "floor_d": FLOOR_D, "floor_r": FLOOR_R, "k_start": K_START, "budget_fwd": BUDGET_FWD,
           "n_probes_max": N_PROBES_MAX,
           "log_md5": None}  # NOTE-1: log_md5 ФИНАЛЬНОГО лога подставляется в __main__ до финальной точки
    info = {"run_name": RUN_NAME, "tz_revision": tz_rev, "run_revision": RUN_REVISION,
            "init_ok": False, "stages": [], "final_status": None, "note": "",
            "config_fields": cfg}
    RUN = None
    if getattr(args, "no_trackio", False):
        info["note"] = "--no-trackio: точки не пишутся (G8_9 фиксируется как не исполнен)"
        return None, info
    try:
        import trackio
        RUN = trackio.init(project="prism", name=RUN_NAME, group="PROBE", config=cfg)
        info["init_ok"] = True
    except Exception as e:                                          # noqa: BLE001
        info["note"] = f"trackio init FAILED: {type(e).__name__}: {e}"
    return RUN, info


RUN = None
TINFO = None
LOG_F = None
T0 = None
STATUS = {"status": "crash"}


def tlog(stage):
    if RUN is None:
        return
    TINFO["stages"].append({"stage": stage, "stage_s": round(time.time() - T0, 1)})
    try:
        RUN.log({"stage": stage, "stage_s": round(time.time() - T0, 1)}, step=time.time() - T0)
    except Exception:                                               # noqa: BLE001
        pass


def mlog(d):
    if RUN is None:
        return
    try:
        RUN.log(d, step=time.time() - T0)
    except Exception:                                               # noqa: BLE001
        pass


def trackio_finish(status, final_log_md5=None):
    TINFO["final_status"] = status
    if RUN is None:
        return
    rec = {"finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "status": status, "duration_s": round(time.time() - T0, 1)}
    if final_log_md5 is not None:
        # NOTE-1: md5 ФИНАЛЬНОГО лога публикуется в trackio-конфиге последней точкой
        # (config в init = None; явный config в записи проходит без искажения)
        rec["config"] = {"log_md5": final_log_md5}
    try:
        RUN.log(rec, step=time.time() - T0)
        RUN.finish()
    except Exception:                                               # noqa: BLE001
        pass


# ══════════════════════════════════════════════════════════════════════════════
# пред-чек стадии 0 (far-структура, без пар) и мета/артефакт
# ══════════════════════════════════════════════════════════════════════════════
def support_pre0(docs, scan, thr_by_doc, cand_by_doc, labs):
    out = {"n_far_above_thrT3": [], "n_T1_far_cand": [], "n_T3_far_cand": [], "n_adjacent_ds1": []}
    for i, d in enumerate(docs):
        A = [float(x) for x in scan["A_mean"][i]]
        far_js = [j for j in band_js(FAR) if J_POP[0] <= j <= J_POP[1]]
        out["n_far_above_thrT3"].append(
            int(sum(1 for j in far_js if A[j] >= float(thr_by_doc[d][1]))))
        t1 = [j for j in far_js if labs[d].get(j) == "T1" and cand_by_doc[d][j]["n_cand"] > 0]
        t3 = [j for j in far_js if labs[d].get(j) == "T3" and cand_by_doc[d][j]["n_cand"] > 0]
        out["n_T1_far_cand"].append(len(t1))
        out["n_T3_far_cand"].append(len(t3))
        out["n_adjacent_ds1"].append(
            int(sum(1 for j3 in t3 for j1 in t1 if abs(s_of(j3) - s_of(j1)) <= DS_MAX_A)))
    return out


def print_support7(sup, tag):
    logline(f"support[{tag}]: N_qd={sup['N_qd']} docs_qd={sup['n_docs_qd']} | "
            f"N_qa={sup['N_qa']} docs_qa={sup['n_docs_qa']} | "
            f"n_docs_graft_ok={sup['n_docs_graft_ok']} (порог {GDOC_MIN}) | "
            f"n_docs_qa_candidate={sup['n_docs_qa_candidate']} | n_rej_ds={sup['n_rej_ds']} "
            f"n_excl_same_token={sup['n_excl_same_token']} | band={sup['near_band_published']}")


def versions_now():
    import importlib.metadata as im
    def _v(name):
        try:
            return im.version(name)
        except Exception:                                           # noqa: BLE001
            return None
    return {"datasets": _v("datasets"), "transformers": _v("transformers")}


GRAFT_RULE_DOC = {
    "donor": "argmax A[j] по j in [1,223], связь — меньший j; w=ids[j*]",
    "probes": "far j_g != j*, ids[j_g] != w; rng(SEED7+doc*7919+303).permutation (УНАСЛЕДОВАН от r7), "
              "приоритет — позиции с базовым T1-партнёром (NEW-8 предикат), <=12 (TZ r8 §2.1)",
    "substitute": "ids_g[j_g] = w (подстановка, не вставка); длина/y/s фиксированы",
    "success": "(A^g[j_g] >= 2*A[j_g]) AND (candidates^g(j_g) nonempty)",
    "window": "in: существует j_n полосы |dln A^g| <= ln1.5; above: A^g > 1.5*max_n; else below; "
              "n_a — полоса пуста",
    "pairs_qd": "near опубликованной полосы != j*, rng(SEED7+doc*7919+101) (УНАСЛЕДОВАН), far-минимум |dln A^g| "
                f"по успешным пробам, ds>=20, cap {PAIRS_MAX_D}",
    "pairs_qa": f"успешный проб с A^g>=thrT3, j_l far |ds|<=1 A[j_l]<=thrT1 И A^g[j_l]<=thrT1 "
                f"candidates^g != empty, cap {PAIRS_MAX_A}, без повторов позиций",
    "seeds": {"probe_select": "SEED7+doc*7919+303 (унаследован)", "qd_order": "SEED7+doc*7919+101 (унаследован)",
              "draw_base": "SEED8+crc32('doc|j|k')%100003",
              "draw_graft": "SEED8+crc32('doc|pi|j|k')%2**31", "store": "Z.SEED+crc32('doc|j')"},
}


# ══════════════════════════════════════════════════════════════════════════════
# META / ARTIFACT (схема §4, allow_nan=False)
# ══════════════════════════════════════════════════════════════════════════════
def k_min_table7():
    """Таблица k_min 6..48 той же формулой (D-4) + само-чек минимальности на каждой строке."""
    table, bad = {}, []
    for n in range(6, 49):
        k = R6.k_min_exact(n)
        table[str(n)] = k
        if k is None or R6.sign_p_two_sided(k, n) > 0.05:
            bad.append({"n": n, "k": k, "why": "p(k) > 0.05"})
        elif k > 1 and R6.sign_p_two_sided(k - 1, n) <= 0.05:
            bad.append({"n": n, "k": k, "why": "p(k-1) <= 0.05 (не минимально)"})
    assert not bad, f"k_min self-check FAIL: {bad[:5]}"
    return table


def meta_block8(ctx, est, k_used, k_max_allowed, escalated, status, tz_rev, versions):
    sel, nf = ctx["selection"], ctx["nf"]
    return {"machine": MACHINE, "machine_subrevision": MACHINE_SUBREVISION, "kind": KIND,
            "script_sha256": ctx["self_sha"], "tz_sha256": TZ_SHA256, "tz_path": TZ_PATH,
            "tz_revision": tz_rev, "run_revision": RUN_REVISION,
            "store_16s": STORE_16S, "store_16s_sha256": sha256_file(STORE_16S),
            "zoo_artifact": ZOO_ART, "zoo_artifact_sha256": sha256_file(ZOO_ART),
            "r7_artifact": R7_ART, "r7_artifact_sha256": sha256_file(R7_ART),  # F-R8-1: кросс-прогоновый пин
            "pool_n48_sha256": ctx["pool_sha"], "pool_fingerprint": ctx["pool"].get("fp"),
            "datasets_version": versions["datasets"], "transformers_version": versions["transformers"],
            "torch_version": ctx["torch_version"],   # N5: публикуется для следующих раундов; D-11 сверяет datasets/transformers
            "producer_versions": PRODUCER_VERSIONS,
            "model": Z.MODEL, "device": "cpu", "dtype": "fp32", "n_threads": R6.N_THREADS,
            "torch_get_num_threads": int(nf.get("threads", R6.N_THREADS)),
            "seed7": SEED7, "seed8": SEED8, "seed_store": SEED_STORE,
            "SEED_BOOT8": SEED_BOOT8, "boot_B": BOOT_B, "boot_method": BOOT_METHOD,
            "started_at": ctx["started"],
            "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "wall_s": jnum(time.time() - T0), "n_forwards": int(nf["n"]), "n_fwd_est": est,
            "n_fwd_est_final": ctx.get("n_fwd_est_final", est), "P_measured": ctx["P"],
            "k_used": k_used, "k_start": K_START, "k_max": K_MAX, "k_prime_max": k_max_allowed,
            "k_escalated": bool(escalated), "near_band": sel["near_band"],
            "near_band_published": sel["support"]["near_band_published"],
            "floor_d": FLOOR_D, "floor_r": FLOOR_R,
            "selection_sha": sel["selection_sha"],
            "graft_rule_sha": hashlib.sha256(json.dumps(
                GRAFT_RULE_DOC, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
            "n_docs_pool": len(ctx["pool"]["texts"]), "n_docs_valid": len(ctx["docs"]),
            "n_docs_scanned": len(ctx["docs"]),
            "probe_identities": [[int(p["doc"]), int(p["probe_idx"]), int(p["j_g"]),
                                  int(p["tok_w"])] for p in ctx["probes"]],
            "n_seed_collisions": {"base_family": seed_collisions(
                                     family_seed_values(ctx["positions"], k_used, "base")),
                                 "graft_family": seed_collisions(
                                     family_seed_values(ctx["positions"], k_used, "graft"))},
            "early_stop_qa": bool(ctx["support_state"]["Q_A"] == "NO_CARRIER"),
            "early_stop_qd": bool(ctx["support_state"]["Q_D"] == "NO_CARRIER"),
            "marker": MARKER, "status": status, "docs": [int(d) for d in ctx["docs"]],
            "t_pred": T_PRED, "s_definition": "s = 225 - j (t=224)",
            "k_min_table": {str(k): v for k, v in R6.K_MIN_TABLE.items()},
            "k_min_table_6_48": ctx["k_min_table"],
            "bands": {"near": list(NEAR), "near_wide": list(NEAR_WIDE), "far": list(FAR),
                      "tercile_population_j": list(J_POP), "donor_range_j": list(J_GRAFT_RANGE)},
            "n_measure_positions": ctx["P"],
            "rate_s_per_forward_assumed": RATE_S_PER_FWD,
            "rate_s_per_forward_actual": jnum((time.time() - T0) / nf["n"]) if nf["n"] else None}


def artifact_block8(args, ctx, meta, contr, descriptive, gates, verdict, status):
    scan = dict(ctx["scan"])
    scan["j_star"] = [int(ctx["donors"][d]["j_star"]) for d in ctx["docs"]]
    scan["w_token"] = [int(ctx["donors"][d]["w_token"]) for d in ctx["docs"]]
    scan["A_star"] = [jnum(ctx["donors"][d]["A_star"]) for d in ctx["docs"]]
    scan["tercile_thr"] = [ctx["thr"][d] for d in ctx["docs"]]
    scan["support_pre0"] = ctx["support_pre0"]
    positions = [ctx["recs"][k] for k in sorted(ctx["recs"], key=lambda x: (x[0], str(x[1][0]), x[1][1]))] \
        if ctx.get("recs") else []
    return {"source": "s11_v3_probe_r8", "kind": KIND, "machine": MACHINE,
            "machine_subrevision": MACHINE_SUBREVISION, "meta": meta, "scan": scan,
            "grafts": {"probes": ctx["probes"], "shares": ctx["shares"],
                       "probe_selection": ctx.get("sel_meta", []),
                       "graft_rule_sha": hashlib.sha256(json.dumps(
                           GRAFT_RULE_DOC, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
                       "qa_pairable_counts": {
                           cls: int(sum(1 for p in ctx["probes"] if p["qa_pairable"] == cls))
                           for cls in ("ok", "below_thrT3", "no_low_partner")},
                       "n_identical_excluded": int(sum(p["n_identical_excluded_doc"]
                                                       for p in ctx["probes"])),
                       "n_probes": len(ctx["probes"])},
            "selection": ctx["selection"],
            "measure": {"positions": positions, "n_positions": len(positions),
                        "definition_R": "R = mean_k(cej_k - ce0ctx), наты, контекст пробы (§2.2)",
                        "definition_inf": "inf_k = ce0ctx - cej_k", "definition_M": "M = mean_k|inf_k|"},
            "contrasts": contr, "descriptive": descriptive, "gates": gates,
            "deviations": ctx["deviations"], "verdict": verdict, "status": status,
            "status_note": ctx.get("status_note", ""), "next_step": (verdict or {}).get("next_step"),
            "canon_path": os.path.abspath(args.out), "log_path": os.path.abspath(args.log),
            "report_path": REPORT_PATH, "marker": MARKER}


def build_ctx_artifact(args, ctx, contr, verdict, gates, desc, meta, status):
    return artifact_block8(args, ctx, meta, contr, desc, gates, verdict, status)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN r8
# ══════════════════════════════════════════════════════════════════════════════
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="S11 r8 (s11-v3-probe-r8) — ТЗ docs/TZ_S11_R8_GRAFT2.md v3")
    ap.add_argument("--log", default=CANON_LOG)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "local_probe",
                                                  "s11_v3_probe_r8.json"))
    ap.add_argument("--reanalyze", metavar="ARTIFACT", default=None,
                    help="disk-only пересчёт contrasts/verdict (G8-8), без стора/zoo/модели")
    ap.add_argument("--reanalyze-out", metavar="PATH", default=None)
    ap.add_argument("--self-check", action="store_true", help="батарея правил на синтетике, без модели")
    ap.add_argument("--limit-docs", type=int, default=0, help="смоук: первые N документов")
    ap.add_argument("--no-trackio", action="store_true")
    return ap.parse_args(argv)


class StopD11(RuntimeError):
    """D-11 (TZ r8 §7): расхождение versions r8 vs r7 — STOP ДО измерений (не вердикт)."""


def d11_versions_check(versions, r7_meta):
    """D-11 (N5 + R2-m1): сравниваются transformers_version И datasets_version r8 (runtime)
    vs meta артефакта r7. В r7-мете НЕТ поля torch_version — torch объектом сверки r8 не
    является (torch-only апгрейд ловит сам G8_4: сверка 1e-12 => INSTRUMENT_DEFECT); torch_version
    записывается в meta r8 и config G8_9 для СЛЕДУЮЩИХ раундов."""
    ok = (versions["datasets"] == r7_meta.get("datasets_version")
          and versions["transformers"] == r7_meta.get("transformers_version"))
    return bool(ok)


def phase_prepare8(args):
    global LOG_F, RUN, TINFO, T0
    started = datetime.datetime.now().isoformat(timespec="seconds")
    T0 = time.time()
    STATUS["started_at"] = started
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    LOG_F = open(args.log, "w")
    self_sha = sha256_file(__file__)
    tz_sha = sha256_file(TZ_PATH)
    assert tz_sha == TZ_SHA256, f"sha ТЗ {tz_sha} != {TZ_SHA256} (пре-регистрация изменилась!)"
    tz_rev = tz_revision()
    assert store_ok_or_raise()
    pool48 = json.load(open(POOL48))
    pool16 = json.load(open(Z.POOL))
    assert sha256_file(Z.POOL) == Z.POOL_SHA, "sha n16-пула != канон"
    sha48 = sha256_file(POOL48)
    g0 = gate_g8_0(pool48, pool16, sha48)
    assert g0["ok"], f"G8-0 FAIL (STOP до измерений): {g0}"
    versions = versions_now()
    # артефакт r7 (G8_4 + D-11): disk-only, пин полным sha256 (F-R8-1)
    r7_sha = sha256_file(R7_ART)
    assert r7_sha == R7_ART_SHA256, (f"sha артефакта r7 {r7_sha[:16]} != {R7_ART_SHA256[:16]} "
                                     "(кросс-прогоновый пин изменён)")
    r7_art = json.load(open(R7_ART))
    if not d11_versions_check(versions, r7_art["meta"]):
        # D-11 (TZ r8 §7): расхождение => STOP до измерений (не вердикт)
        raise StopD11(f"versions r8 {versions} != r7 (datasets="
                      f"{r7_art['meta'].get('datasets_version')}, transformers="
                      f"{r7_art['meta'].get('transformers_version')})")
    import torch                                                   # версия без загрузки модели
    torch_version = torch.__version__
    RUN, TINFO = trackio_init(args, self_sha, started, sha48, tz_rev, torch_version)
    logline(f"{MACHINE}.{MACHINE_SUBREVISION} start {started} model={Z.MODEL} t={T_PRED} "
            f"seed7={SEED7} seed8={SEED8} seed_store={SEED_STORE} seed_boot8={SEED_BOOT8} "
            f"tz={tz_rev} sha16={self_sha[:16]} pool48_sha16={sha48[:16]} "
            f"r7_art_sha16={r7_sha[:16]}")
    logline(f"G8-0 PASS (runtime): texts[:16]==n16, versions={versions} producer={PRODUCER_VERSIONS}")
    logline(f"D-11 PASS: versions r8 == r7 (datasets/transformers); torch_version={torch_version} "
            f"(объектом сверки r8 не является)")
    deviations = [{"id": "D-1", "note": "n_fwd_est включает фактическую фиксированную часть "
                                        "(скан/графт-скан/identity); формула n_fixed + P*k; жёсткий "
                                        "гейт <= 4000 (n_fixed = 680, F-R8-4)"}]
    deviations.append({"id": "D-7", "note": "ветка тонтинга при P>P_CAP не реализована (мертва "
                                        "аналитически: верх P = 48+48*(3+2)*2 = 528 = P_CAP; срабатывание "
                                        "трактуется как INSTRUMENT_DEFECT по §2.4 NEW-10); "
                                        "список отброшенных пуст — прогон не отбрасывал"})
    deviations.append({"id": "D-2", "note": "G8_7 отчётная часть pending до --reanalyze (D-2 r6)"})
    deviations.append({"id": "D-3", "note": f"SEED_BOOT8={SEED_BOOT8} зафиксирован TZ r8 §7 (D-3 r8)"})
    deviations.append({"id": "D-4", "note": "k_min расширен до 48 той же формулой; полная таблица "
                                            "в meta.k_min_table_6_48, само-чек минимальности исполнен"})
    deviations.append({"id": "D-11", "note": f"D-11 PASS: versions r8 {versions} == r7 meta "
                                             f"(datasets/transformers); torch_version={torch_version} "
                                             "публикуется для следующих раундов, объектом сверки r8 не является (N5)"})
    deviations.append({"id": "D-R8-2", "note": "N_qd_narrow_post_deg публикуется ВСЕГДА (NOTE-5 r7)"})
    tk, model, torch = R6.load_model()
    ids_all = [tk(x, add_special_tokens=False)["input_ids"] for x in pool48["texts"]]
    docs_all = DOCS48
    invalid = [int(d) for d in docs_all if len(ids_all[d]) < MIN_GPT2_TOKENS]
    docs = [d for d in docs_all if d not in invalid]
    if invalid:
        deviations.append({"id": "D-T", "note": f"доки < {MIN_GPT2_TOKENS} gpt2-токенов исключены: "
                                                f"{invalid} (F-TOKENS); поддержка пересчитана по "
                                                "оставшимся"})
    if args.limit_docs:
        docs = docs[:args.limit_docs]
        deviations.append({"id": "D-8", "note": f"--limit-docs={args.limit_docs}: смоук, verdict не "
                                                "публикуется как результат"})
    assert docs, "нет валидных документов"
    nf = {"n": 0}
    scan = R6.phase_scan(ids_all, docs, model, torch, nf)
    scan["tercile_population_j"] = list(J_POP)
    thr, labs = {}, {}
    A_by_doc, cand_by_doc = {}, {}
    for i, d in enumerate(docs):
        lab, t2, _tm = R6.terciles(scan["A_mean"][i])
        labs[d], thr[d] = lab, t2
        A_by_doc[d] = [float(x) for x in scan["A_mean"][i]]
        cand_by_doc[d] = R6.doc_cand_info(ids_all[d])
    donors = donors_tokens(donors_of(docs, scan), ids_all)
    pre0 = support_pre0(docs, scan, thr, cand_by_doc, labs)
    logline(f"скан: docs={len(docs)} fwd={nf['n']} wall={time.time()-T0:.1f}s; "
            f"j*: {[(d, donors[d]['j_star']) for d in docs][:8]}...")
    logline("пред-чек стадии 0 (far-структура, без пар): " + json.dumps(pre0, ensure_ascii=False)[:600])
    tlog("scan")
    return {"started": started, "self_sha": self_sha, "tz_rev": tz_rev, "pool": pool48,
            "pool_sha": sha48, "versions": versions, "ids_all": ids_all, "docs": docs,
            "tk": tk, "model": model, "torch": torch, "nf": nf, "scan": scan, "thr": thr,
            "labs": labs, "A_by_doc": A_by_doc, "cand_by_doc": cand_by_doc, "donors": donors,
            "support_pre0": pre0, "deviations": deviations, "r7_art": r7_art,
            "torch_version": torch_version, "gates0": {"G8_0": g0}}


def store_ok_or_raise():
    s = sha256_file(STORE_16S)
    z = sha256_file(ZOO_ART)
    assert s == STORE_16S_SHA, f"sha стора {s} != {STORE_16S_SHA}"
    assert z == ZOO_ART_SHA, f"sha zoo {z} != {ZOO_ART_SHA}"
    return True


def run8(args):
    ctx = phase_prepare8(args)
    docs = ctx["docs"]
    ids_all, model, torch, nf = ctx["ids_all"], ctx["model"], ctx["torch"], ctx["nf"]
    ctx["extra_deviations"] = []
    nf["threads"] = int(torch.get_num_threads())
    ce0_by_doc = {d: float(ctx["scan"]["ce0"][i]) for i, d in enumerate(docs)}
    y_by_doc = {d: int(ctx["scan"]["y"][i]) for i, d in enumerate(docs)}
    fwd = make_fwd_plain(model, torch)
    # identity базы (48) — часть фиксированного бюджета, до первого контраста
    devs_base = R6.phase_identity(ids_all, docs, fwd, ce0_by_doc, nf)
    tlog("identity_base")
    # ── стадия 3: графт-скан ─────────────────────────────────────────────────
    probes, gctx, cand_g, agg_g, ce0g, sel_meta = phase_graft_scan(
        ids_all, docs, model, torch, nf, ctx["scan"], ctx["thr"], ctx["cand_by_doc"], ctx["donors"])
    ctx.update(probes=probes, gctx=gctx, cand_g=cand_g, agg_g=agg_g, ce0g=ce0g,
               sel_meta=sel_meta,
               ce0_by_doc=ce0_by_doc, y_by_doc=y_by_doc)
    n_succ = sum(1 for p in probes if p["success"])
    logline(f"графт-скан: probes={len(probes)} success={n_succ} fwd={nf['n']} "
            f"wall={time.time()-T0:.1f}s qa_pairable=" + json.dumps(
                {cls: int(sum(1 for p in probes if p['qa_pairable'] == cls))
                 for cls in ('ok', 'below_thrT3', 'no_low_partner')}, ensure_ascii=False))
    tlog("graft_scan")
    # G8_4 (кросс-прогоновый identity первых 4 проб против r7) — после графт-скана, до измерений
    gates4 = gate_g8_4(probes, ctx["r7_art"])
    ctx["g8_4"] = gates4
    logline(f"G8_4 (identity первых 4 проб vs r7): ok={gates4['ok']} n_compared={gates4['n_compared']} "
            f"max_dev_Ag={gates4['max_abs_dev_Ag']} max_dev_ce0g={gates4['max_abs_dev_ce0g']} "
            f"j_g_equal={gates4['j_g_equal']}")
    # ── пары (узкая) + п.дегр + заморозка ────────────────────────────────────
    pairs_qd_narrow, counters = [], {}
    for d in docs:
        prs, c = build_pairs_qd7(d, probes, agg_g, cand_g, ctx["donors"][d]["j_star"], NEAR)
        pairs_qd_narrow += prs
        counters[d] = c
    n_qd_narrow = sum(1 for p in pairs_qd_narrow if p["accepted"])
    pairs_qa = []
    for d in docs:
        pairs_qa += build_pairs_qa7(d, probes, agg_g, cand_g, ctx["thr"], ctx["A_by_doc"][d])
    degraded = n_qd_narrow < SUP_MIN_PAIRS
    if degraded:
        pairs_qd, counters = [], {}
        for d in docs:
            prs, c = build_pairs_qd7(d, probes, agg_g, cand_g, ctx["donors"][d]["j_star"], NEAR_WIDE)
            pairs_qd += prs
            counters[d] = c
        near_band = NEAR_WIDE
        ctx["deviations"].append({"id": "D-9r", "note": f"п.дегр: узкая полоса дала {n_qd_narrow} "
                                                        "пар Q_D' (< 24); ОДИН пересчёт на широкой "
                                                        "[2,8]; оба набора опубликованы"})
    else:
        pairs_qd = pairs_qd_narrow
        near_band = NEAR
    sup = support_stage3(docs, probes, pairs_qd, pairs_qa, near_band, counters)
    print_support7(sup, "конец стадии 3")
    support_state, sub = decide_g7s0(sup)
    logline(f"G8-S0: support={json.dumps(support_state)} substatus={json.dumps(sub)} "
            f"(ожидаемо по TZ r8 §2.1: Q_A' с высокой вероятностью останется NO_CARRIER — "
            "заранее объявленный ожидаемый исход, не провал)")
    id_probes, id_docs, id_rule, _valid = identity_graft_probes(sup["docs"], probes)
    seed_order = {"graft_select": "SEED7+doc*7919+303", "qd_near_order": "SEED7+doc*7919+101",
                  "qa_order": "порядок отбора проб", "deg": "один пересчёт при N_qd_narrow < 24"}
    sha_sel = selection_sha7(probes, pairs_qd, pairs_qa, near_band,
                             {str(d): ctx["thr"][d] for d in docs}, seed_order)
    selection = {"pairs_q_d_prime": pairs_qd, "pairs_q_a_prime": pairs_qa,
                 "pairs_q_d_narrow_pre_deg": pairs_qd_narrow,   # NOTE-5: узкий набор публикуется всегда
                 "n_qd_narrow_post_deg": n_qd_narrow,           # NOTE-5: число узких пар — всегда (D-R8-2)
                 "graft_probes": sel_meta,                      # TZ r8 §4: 12/док с order и приоритизацией
                 "support": sup, "support_state": support_state, "substatus": sub,
                 "near_band": "wide" if degraded else "narrow",
                 "seed_pair_order": seed_order, "selection_sha": sha_sel,
                 "identity_rule": {"probes": [[d, p] for d, p in id_probes], "docs": id_docs,
                                   "rule": id_rule}}
    ctx.update(selection=selection, support_state=support_state, sub=sub, near_band=near_band,
               degraded=degraded, id_probes=id_probes)
    if "NO_CARRIER" in support_state.values():
        # NEW-5b / R1-ревью MINOR-5: фактические P_measured/n_fwd_est_final перепубликованы в meta
        # с явным кодом; остановленный вопрос не измеряется, его contrasts — null-filled
        ctx["deviations"].append({"id": "D-10", "note": "ранний стоп вопроса: не измеряется, "
                                  "contrasts null-filled; фактические P_measured/n_fwd_est_final — "
                                  f"meta (support={json.dumps(support_state, ensure_ascii=False)})"})
    if degraded:
        print_support7(sup, "published wide")
    # identity графт-проб (<=8, всегда — NEW-5a; TZ r8 §3 N7: 2 дока (разница >= 24) x первые 4 пробы)
    devs_graft = []
    for (d, pi) in id_probes:
        lp = fwd(list(gctx[(d, pi)]))
        nf["n"] += 1
        devs_graft.append(abs(float(-lp[y_by_doc[d]]) - float(ce0g[d][pi])))
    ctx["devs_graft"] = devs_graft
    # ── S0 гейты до измерений R ──────────────────────────────────────────────
    store = json.load(open(STORE_16S))
    zoo_art = json.load(open(ZOO_ART))
    gates = dict(ctx["gates0"])
    gates["G8_4"] = ctx["g8_4"]
    gates["G8_1"] = R6.gate_g6_1(ctx["scan"], docs, store, zoo_art)
    gates["G8_2"] = R6.gate_g6_2(ctx["scan"], docs, zoo_art.get("rows", []))
    gates["G8_3"] = R6.gate_g6_3(store.get("rows", []), ids_all, ctx["cand_by_doc"])
    gates["G8_3g"] = gate_g8_3g(cand_g, gctx)
    gates["G8_4p"] = gate_g8_4p(devs_base, devs_graft)
    gates["G8_10"] = R6.gate_g6_10({"n_threads": R6.N_THREADS,
                                    "torch_get_num_threads": nf["threads"]}, store, zoo_art)
    for k in ("G8_1", "G8_2", "G8_3", "G8_3g", "G8_4", "G8_4p", "G8_10"):
        logline(f"гейт {k}: ok={gates[k].get('ok')}")
    gates["G8_10"]["note"] = "S0 охватывает G8-1..G8-9 (A-6 r6): ok=false не останавливает прогон, " \
        "факт опубликован в гейте"
    s0_ok, s0_keys, s0_bad = gates8_s0(gates)
    if gates["G8_3g"].get("ok") is False:
        s0_ok, s0_bad = False, s0_bad + ["G8_3g"]
    if gates["G8_4p"].get("ok") is False:
        s0_ok, s0_bad = False, s0_bad + ["G8_4p"]
    if not s0_ok:
        return early_stop8(args, ctx, gates, s0_bad)
    # ── стадия 4: позиции, оценка, измерение ─────────────────────────────────
    positions, anchors_skipped = measure_positions7(docs, pairs_qd, pairs_qa, ctx["cand_by_doc"],
                                                    support_state)
    P = len(positions)
    if P > P_CAP:
        # R1-ревью MINOR-4 / TZ §2.4 NEW-10: срабатывание ветки тонтинга означает, что P посчитан
        # НЕ по §2.4 — отказ прибора, не управляющий ресурс: тонтинг удалён (не пересобирал пары,
        # рвал ссылки selection/pairs); ветка мертва аналитически: верх P = 48+48*(3+2)*2 = 528.
        ctx["deviations"].append({"id": "D-7", "note": f"P={P} > P_CAP={P_CAP}: ветка мертва по §2.4 "
                                        "(верх 528); срабатывание = INSTRUMENT_DEFECT, вердикта нет"})
        ctx["P"] = P          # R2 MINOR-2: фактический вызвавший стоп P уходит в meta, не обнуляется
        return early_stop8(args, ctx, gates, ["P_CAP"])
    ctx.update(positions=positions, P=P, anchors_skipped=anchors_skipped)
    selection["anchors_skipped_no_candidates"] = anchors_skipped
    n_fixed_actual = int(nf["n"])
    est = {"n_fixed": n_fixed_actual, "P": P, "k": K_START,
           "n_fwd_est": n_fixed_actual + P * K_START, "budget": BUDGET_FWD,
           "wall_est_s": jnum((n_fixed_actual + P * K_START) * RATE_S_PER_FWD),
           "components": {"scan": len(docs), "identity_base": len(docs),
                          "graft_scan": len(probes), "identity_graft": len(id_probes)}}
    logline(f"n_fwd_est(до измерения)={json.dumps(est, ensure_ascii=False)} P={P} "
            f"(ANCHOR {len(docs) - len(anchors_skipped)}, deg={degraded})")
    k_max_allowed = k_max_from_P(P, n_fixed_actual)
    afford = (BUDGET_FWD - n_fixed_actual) // P if P > 0 else K_MAX
    k_allowed = min(k_max_allowed, afford)
    logline(f"k'_max={k_max_allowed} k_allowed={k_allowed}")
    # D-R8-1: расчёт границы эскалации публикуется (TZ r8 §2.4/§7: k'_max = min(24, floor((4000-680)/P));
    # эскалация возможна только при P <= 474; при P >= 475 — k'_max <= k, эскалация невозможна (бюджет))
    ctx["deviations"].append({"id": "D-R8-1", "note": f"k'_max = min({K_MAX}, floor(({BUDGET_FWD} - "
                                        f"{n_fixed_actual})/P)) = {k_max_allowed} при P={P}: "
                                        + ("эскалация невозможна (бюджет; граница P >= 475)"
                                           if k_max_allowed <= K_START else
                                           "эскалация возможна (P <= 474)")})
    ctx["recs"] = build_recs7(docs, positions, ctx["scan"], ctx["cand_by_doc"], cand_g,
                              set(gctx.keys()), ce0g)
    phase_measure7(ids_all, gctx, positions, ctx["cand_by_doc"], cand_g, ce0g, y_by_doc,
                   ctx["recs"], 0, K_START, fwd, nf)
    tlog("measure")
    shares = shares_all(probes, near_band)
    ctx["shares"] = shares
    contr, verdict = analyze8(selection, ctx["recs"], docs, support_state, sub,
                              shares["published_effect"])
    k_used, escalated = K_START, False
    k_new, notes = R6.escalation_need(contr, K_START, k_allowed)
    logline("эскалация §2.4: " + "; ".join(str(n) for n in notes) + f" => k'={k_new}")
    if k_new and k_new > k_used:
        phase_measure7(ids_all, gctx, positions, ctx["cand_by_doc"], cand_g, ce0g, y_by_doc,
                       ctx["recs"], k_used, k_new, fwd, nf)
        k_used, escalated = k_new, True
        contr, verdict = analyze8(selection, ctx["recs"], docs, support_state, sub,
                                  shares["published_effect"])
    ctx["n_fwd_est_final"] = {"n_fixed": n_fixed_actual, "P": P, "k": k_used,
                              "n_fwd_est": n_fixed_actual + P * k_used, "budget": BUDGET_FWD}
    tlog("analyze")
    ctx["k_min_table"] = k_min_table7()
    desc = descriptive7(selection, ctx["recs"], docs, ctx["scan"], probes, support_state,
                        {"probes": [[int(d), int(p)] for d, p in id_probes], "docs": id_docs,
                         "rule": id_rule, "max_abs_dev": jnum(max(devs_graft, default=None))},
                        ctx["donors"])
    desc["wave1_pre_escalation"] = {q: {k: contr[q][k] for k in
                                        ("mean", "mde_80", "ci_t", "n_used", "k_same", "status")}
                                    for q in ("Q_D", "Q_A")}
    desc["escalation"] = {"k_start": K_START, "k_used": k_used, "k_allowed": k_allowed,
                          "k_prime_max": k_max_allowed, "notes": [str(n) for n in notes]}
    # смоук-критерии M5 (TZ r8 §3): >=1 успешный графт И >=1 принятая пара хотя бы на одной оси;
    # нарушение => STOP как инструмент (не вердикт)
    if args.limit_docs:
        n_succ_smoke = sum(1 for p in probes if p["success"])
        n_acc_smoke = (sum(1 for p in pairs_qd if p["accepted"])
                       + sum(1 for p in pairs_qa if p["accepted"]))
        gates["SMOKE_M5"] = {"ok": bool(n_succ_smoke >= 1 and n_acc_smoke >= 1),
                             "n_success": int(n_succ_smoke), "n_accepted_pairs": int(n_acc_smoke),
                             "note": "M5: (1) >=1 успешный графт на 12 доках; (2) >=1 принятая пара "
                                     "хотя бы на одной оси И selection.pairs_* непусто с accepted=true"}
        if not gates["SMOKE_M5"]["ok"]:
            logline(f"смоук M5 FAIL: success={n_succ_smoke}, accepted_pairs={n_acc_smoke} "
                    f"=> STOP как инструмент (не вердикт)")
    status = "ok_smoke" if args.limit_docs else "ok"
    if args.limit_docs and gates["SMOKE_M5"]["ok"] is False:
        status = "instrument_defect"
        verdict = dict(verdict, closure="INSTRUMENT_DEFECT", failed_gates=["SMOKE_M5"],
                       next_step=next_step8(["INSTRUMENT_DEFECT"], "INSTRUMENT_DEFECT"))
    ctx["status_note"] = ("смоук: verdict не публикуется как результат; " if args.limit_docs else "")
    ctx["status_note"] += ("support: " + json.dumps(support_state, ensure_ascii=False)
                           + "; substatus: " + json.dumps(sub, ensure_ascii=False))
    meta = meta_block8(ctx, est, k_used, k_max_allowed, escalated, status, ctx["tz_rev"],
                       ctx["versions"])
    art = artifact_block8(args, ctx, meta, contr, desc, gates, verdict, status)
    dump_json_atomic(art, args.out)
    gates["G8_5"] = R6.gate_g6_5(args.out)
    gates["G8_6"] = gate_g8_6(ctx["n_fwd_est_final"], nf["n"], True)
    with open(args.out, "r", encoding="utf-8") as f:
        art_disk = json.load(f)
    rc, rv = analyze8_from_artifact(art_disk)
    gates["G8_8"] = gate_g8_8({"contrasts": contr, "verdict": verdict},
                              {"contrasts": rc, "verdict": rv}, art_disk)
    gates["G8_7"] = gate_g8_7(art_disk, artifact_only=True)
    gates["G8_9"] = dict(gate_g8_9(TINFO, args.log, art["meta"]), ok=None,
                         pending="финальная trackio-точка в __main__ (trackio_finish); там же "
                                 "гейт пересчитывается (с финальным log_md5)")
    s0_ok2, _, s0_bad2 = s8_recheck(gates)
    if not s0_ok2:
        verdict = dict(verdict, closure="INSTRUMENT_DEFECT", failed_gates=s0_bad2,
                       next_step=next_step8(["INSTRUMENT_DEFECT"], "INSTRUMENT_DEFECT"))
        art["status"] = "instrument_defect"
        art["meta"]["status"] = "instrument_defect"
        logline(f"S0: провален гейт {s0_bad2} => INSTRUMENT_DEFECT (вердикта нет)")
    art["verdict"], art["gates"] = verdict, gates
    art["next_step"] = verdict.get("next_step")
    dump_json_atomic(art, args.out)
    logline(f"артефакт {args.out} n_forwards={nf['n']} wall={time.time()-T0:.1f}s "
            f"rate={((time.time()-T0)/nf['n'] if nf['n'] else 0):.3f} с/форвард")
    for q in ("Q_D", "Q_A"):
        c = art["contrasts"][q]
        logline(f"итог {q}: {c['label']} mean={c['mean']} ci_t={c['ci_t']} n_used={c['n_used']} "
                f"stability={c['lodo']['label']} pairs={c['pairs_used']}")
    logline(f"closure={verdict['closure']} shares(published_effect)=" +
            json.dumps(shares["published_effect"], ensure_ascii=False))
    return art, TINFO


def early_stop8(args, ctx, gates, bad):
    """Провал прибора/ранний стоп — публикуем числа и проваленный гейт, вердикта нет (§2.4).
    R2-ревью MINOR-1/NOTE-2 (перенос r7): G8_9 через setdefault (не затирать посчитанный факт),
    в триггере — фактический P,
    логлиния не врёт о стадии (печатает bad)."""
    for k in ("G8_5", "G8_6", "G8_7", "G8_8", "G8_9"):
        gates.setdefault(k, {"ok": None, "note": "early stop — стадия не исполнялась",
                             "pending": "early stop"})
    status = "instrument_defect"
    ctx["recs"] = {}
    ctx["positions"] = []
    trig = [b for b in bad if b == "P_CAP"]
    p_trigger = int(ctx.get("P", 0)) if trig else 0   # MINOR-2: вызвавший стоп P не обнулять
    ctx["P"] = p_trigger
    ctx["n_fwd_est_final"] = {"n_fixed": int(ctx["nf"]["n"]), "P": p_trigger, "k": 0,
                              "n_fwd_est": int(ctx["nf"]["n"]), "budget": BUDGET_FWD}
    ctx["k_min_table"] = k_min_table7()
    ctx["shares"] = shares_all(ctx["probes"], NEAR)
    meta = meta_block8(ctx, ctx["n_fwd_est_final"], 0, 0, False, status, ctx["tz_rev"],
                       ctx["versions"])
    art = artifact_block8(args, ctx, meta, None, {}, gates,
                          {"closure": "INSTRUMENT_DEFECT", "failed_gates": bad,
                           "next_step": next_step8(["INSTRUMENT_DEFECT"], "INSTRUMENT_DEFECT")},
                          status)
    dump_json_atomic(art, args.out)
    logline(f"EARLY STOP (триггеры {bad}): артефакт {args.out}")
    return art, TINFO


def crash_artifact(args, err, status="crash"):
    try:
        dump_json_atomic({"source": "s11_v3_probe_r8", "machine": MACHINE,
                          "machine_subrevision": MACHINE_SUBREVISION,
                          "meta": {"machine_subrevision": MACHINE_SUBREVISION,
                                   "script_sha256": sha256_file(__file__), "tz_sha256": TZ_SHA256,
                                   "started_at": STATUS.get("started_at"),
                                   "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
                                   "wall_s": jnum(time.time() - T0) if T0 else None,
                                   "n_threads": R6.N_THREADS, "seed7": SEED7, "seed8": SEED8,
                                   "SEED_BOOT8": SEED_BOOT8,
                                   "boot_B": BOOT_B, "status": status,
                                   "error": f"{type(err).__name__}: {err}",
                                   "traceback": traceback.format_exc()},  # NOTE-2: traceback в crash-артефакт
                          "status": status, "gates": {}, "verdict": None,
                          "canon_path": os.path.abspath(args.out), "log_path": os.path.abspath(args.log),
                          "report_path": REPORT_PATH, "marker": MARKER}, args.out)
        print(f"артефакт о {status} записан: {args.out}", flush=True)
    except Exception as e2:                                          # noqa: BLE001
        print(f"не удалось записать артефакт о {status}: {e2}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# SELF-CHECK (без модели): designed-сценарии guard'ов и машины (§7 п.2 само-аудита)
# ══════════════════════════════════════════════════════════════════════════════
def _cand(n=1, tok=999):
    return {"tok": tok, "cnt": 1, "bucket": "B1", "n_cand": n, "cand": [tok] if n else []}


def _cands_for(js, bad=()):
    return {j: _cand(0 if j in bad else 1, 500 + j) for j in range(0, 225)}


def _probe(doc, pi, j_g, succ=True, effect=True, wc_n="below", wc_w="below", qa="ok",
           a_g=0.05, a_b=0.02):
    return {"doc": doc, "probe_idx": pi, "j_g": j_g, "success": succ, "effect": effect,
            "executed": True, "fail_reason": None if succ else "below_effect",
            "window_class_2_4": wc_n, "window_class_2_8": wc_w, "qa_pairable": qa,
            "A_g": a_g, "A_base": a_b, "ratio_narrow": 0.8, "ratio_wide": 0.8,
            "delta_A": a_g - a_b, "ce0_delta": 0.0, "w_in_far_pre": 0, "n_cand_g": 1,
            "j_star": 223, "tok_w": 77, "n_identical_excluded_doc": 0}


def self_check():
    checks = []

    def ck(name, cond, note=""):
        checks.append({"name": name, "ok": bool(cond), "note": note})
        assert cond, f"SELF-CHECK FAIL: {name} {note}"

    # 1. донор: argmax [1,223]; sink/anchor исключены; tie -> меньший j
    A = [0.0] * 225
    A[0] = 9.0
    A[224] = 8.0
    A[100] = 0.5
    A[150] = 0.5
    ck("donor_excludes_sink_anchor_tie", pick_donor(A) == (100, 0.5))
    A[223] = 0.9
    ck("donor_argmax_223", pick_donor(A)[0] == 223)
    # 2. отбор проб: identical/cand/cap/приоритет
    ids = [1000 + i for i in range(225)]
    A2 = [0.01] * 225
    A2[223] = 0.9
    thr_t1 = 0.2
    A2[177] = 0.01
    ids[180] = ids[223]          # тождественная позиция
    cands = _cands_for(range(1, 225), bad=(185,))
    chosen, meta = select_graft_probes(3, ids, A2, thr_t1, cands, 223)
    ck("probe_identical_excluded", 180 not in chosen and 180 in meta["n_identical_js"])
    ck("probe_no_cand_NOT_excluded", 185 in meta["order"] and len(chosen) <= N_PROBES_MAX)
    A3 = [0.01] * 225
    A3[223] = 0.9
    A3[201] = 0.05               # базовое значение ниже thr_t1=0.06 — годный партнёр
    chosen2, meta2 = select_graft_probes(3, ids, A3, 0.06, _cands_for(range(1, 225)), 223)
    has177_partner = has_low_partner(3, 200, A3, 0.06, _cands_for(range(1, 225)))
    ck("partner_predicate_far_ds1", has177_partner is True)
    ck("cap_12", len(chosen2) == N_PROBES_MAX == 12)
    # 3. success инвариант
    ck("success_ok", graft_success(0.05, 0.02, [5]) == (True, None))
    ck("success_below", graft_success(0.03, 0.02, [5]) == (False, "below_effect"))
    ck("success_nocand", graft_success(0.05, 0.02, []) == (False, "no_cand"))
    # 4. window_class: in на границе 1.5 (<=), above строго >, below, n_a
    Ag = [0.01] * 225
    Ag[200] = 0.06
    Ag[221] = 0.04                # 0.06/0.04 = 1.5 -> in (<= ln1.5), НЕ above
    ck("window_boundary_in", window_class(Ag, 200, NEAR) == "in")
    Ag[221] = 0.039               # 1.538 > 1.5 -> above
    ck("window_above", window_class(Ag, 200, NEAR) == "above")
    Ag[221] = 0.05
    Ag[222] = 0.05
    Ag[223] = 0.05                # max 0.05, a_g 0.06 dln=0.18 < ln1.5 -> in
    ck("window_in_mid", window_class(Ag, 200, NEAR) == "in")
    Ag[200] = 0.011               # далеко от 0.05? ln(0.05/0.011)=1.516 > ln1.5 -> below
    ck("window_below", window_class(Ag, 200, (300, 400)) == "n_a")
    ck("window_below2", window_class(Ag, 200, NEAR) == "below")
    # 5. доли
    pr = [_probe(0, 0, 190, effect=True, wc_n="above", wc_w="below"),
          _probe(1, 0, 190, effect=False, wc_n="above", wc_w="above")]
    s_all = shares7(pr, NEAR, False)
    s_eff = shares7(pr, NEAR, True)
    ck("shares_all_vs_effect", s_all["n"] == 2 and abs(s_all["overshoot_share"] - 1.0) < 1e-12
       and s_eff["n"] == 1)
    ck("shares_empty_none", shares7([], NEAR, True)["undershoot_share"] is None)
    # 6. qa_pairable порядок причин
    Agq = [0.01] * 225
    ck("qa_below_thrT3_first",
       qa_pairable_of(0.05, 0.10, Agq, _cands_for(range(1, 225)), [0.01] * 225, 0.2, 190)
       == "below_thrT3")
    ck("qa_no_partner",
       qa_pairable_of(0.50, 0.10, Agq, _cands_for(range(1, 225), bad=range(176, 202)),
                      [0.01] * 225, 0.2, 190) == "no_low_partner")
    ck("qa_ok", qa_pairable_of(0.50, 0.10, Agq, _cands_for(range(1, 225)), [0.01] * 225, 0.2, 190)
       == "ok")
    # 7. decide_g7s0 приоритеты
    base_sup = {"n_docs_graft_ok": 20, "docs_graft_ok": [], "n_docs_qa_candidate": 5,
                "docs_qa_candidate": [], "N_qd": 30, "n_docs_qd": 12, "docs_qd": [], "N_qa": 3,
                "n_docs_qa": 3, "docs_qa": [], "n_rej_ds": 1, "n_excl_same_token": 14,
                "near_band_published": "wide", "docs": list(range(48))}
    st, sb = decide_g7s0(base_sup)
    ck("g7s0_ok_qd_cand_lt24_qa", (st["Q_D"], st["Q_A"], sb["Q_A"]) == ("OK", "NO_CARRIER",
                                                                        "CAND_LT24"))
    s2 = dict(base_sup, n_docs_graft_ok=9, N_qd=3)
    st2, sb2 = decide_g7s0(s2)
    ck("g7s0_graft_empty_priority", (st2["Q_D"], sb2["Q_D"]) == ("NO_CARRIER", "GRAFT_EMPTY"))
    s3 = dict(base_sup, N_qd=24, n_docs_qd=9)
    st3, sb3 = decide_g7s0(s3)
    ck("g7s0_docs_lt10_after_cand", sb3["Q_D"] == "DOCS_LT10")
    s4 = dict(base_sup, n_docs_qa_candidate=0, N_qa=0)
    st4, sb4 = decide_g7s0(s4)
    ck("g7s0_band_empty", sb4["Q_A"] == "BAND_EMPTY")
    s5 = dict(base_sup, N_qd=23, n_docs_qd=20)
    ck("g7s0_cand_lt24", decide_g7s0(s5)[1]["Q_D"] == "CAND_LT24")
    # 8. пары Q_D': j* исключение, ds>=20, cap
    probes_d = [_probe(0, 0, 201), _probe(0, 1, 200, succ=False)]
    Agg = {(0, 0): [0.02] * 225}
    for t in (217, 218, 219, 220, 221, 222, 223):
        Agg[(0, 0)][t] = 0.045
    Agg[(0, 0)][201] = 0.05
    prs, cnt = build_pairs_qd7(0, probes_d, Agg, {(0, 0): _cands_for(range(0, 225))}, 223,
                               NEAR_WIDE)
    ck("qd_excl_jstar", cnt["n_excl_same_token"] == 1)
    acc = [p for p in prs if p["accepted"]]
    ck("qd_ds20_rejects_wide_16_19", cnt["n_rej_ds"] > 0 and all(p["ds"] >= 20 for p in acc))
    ck("qd_cap3", len(acc) <= 3)
    # 9. пары Q_A': thrT3/base&g thresholds, cap 2, уникальность
    probes_a = [_probe(0, 0, 201, a_g=0.5), _probe(0, 1, 199, a_g=0.5), _probe(0, 2, 197, a_g=0.5)]
    Abase = [0.3] * 225
    for j in range(177, 202):
        Abase[j] = 0.3
    AggA = {(0, 0): [0.3] * 225, (0, 1): [0.3] * 225, (0, 2): [0.3] * 225}
    for pi in (0, 1, 2):
        AggA[(0, pi)][probes_a[pi]["j_g"]] = 0.5
    for j in (202, 200, 198, 196):
        Abase[j] = 0.01
        for pi in (0, 1, 2):
            AggA[(0, pi)][j] = 0.01
    prs_a = build_pairs_qa7(0, probes_a, AggA, {(0, pi): _cands_for(range(0, 225))
                                                for pi in (0, 1, 2)}, {0: [0.05, 0.4]}, Abase)
    acc_a = [p for p in prs_a if p["accepted"]]
    ck("qa_cap2", len(acc_a) == 2)
    ck("qa_unique_partners", len({p["j_b"] for p in acc_a}) == 2 and
       len({p["j_a"] for p in acc_a}) == 2)
    # 10. seed-семьи измерения (SEED8): формулы проверены ручным пересчётом; коллизии считаются
    rng_b = np.random.default_rng(SEED8 + zlib.crc32(b"1|2|3") % 100003)
    exp_b = [7, 8, 9][int(rng_b.integers(3))]
    ck("seed_base_formula_manual", pick_base8(1, 2, [7, 8, 9], 3) == exp_b)
    rng_g = np.random.default_rng(SEED8 + zlib.crc32(b"1|2|3|4") % 2 ** 31)
    ck("seed_graft_formula_manual",
       pick_graft8(1, 2, 3, [7, 8, 9], 4) == [7, 8, 9][int(rng_g.integers(3))])
    ck("seed_collisions", seed_collisions(["a", "a", "b"])["n_collisions"] == 1)
    # 11. identity probe выбор
    pr_id = [_probe(d, pi, 190) for d in (3, 30, 40) for pi in (0, 1, 2, 3, 4)]
    ip, idocs, rule, _v = identity_graft_probes([3, 30, 40], pr_id)
    ck("identity_pair_ge24", idocs == [3, 30] and rule == "pair_ge24" and len(ip) == 8)
    pr_id2 = [_probe(d, pi, 190) for d in (1, 2) for pi in (0, 1, 2, 3, 4)]
    ip2, idocs2, rule2, _v2 = identity_graft_probes([1, 2], pr_id2)
    ck("identity_all_valid_fallback", rule2 == "all_valid_docs" and len(ip2) <= 8 and
       idocs2 == [1, 2])
    # 12. measure_positions7: стоп-вопрос не измеряется, ANCHOR в P
    pq = [{"doc": 0, "kind": "Q_A", "accepted": True, "probe_idx": 0, "j_a": 201, "j_b": 199}]
    pd_ = [{"doc": 0, "kind": "Q_D", "accepted": True, "probe_idx": 0, "j_a": 221, "j_b": 201}]
    cb = {0: _cands_for(range(0, 225))}
    pos, sk = measure_positions7([0], pd_, pq, cb, {"Q_D": "NO_CARRIER", "Q_A": "OK"})
    keys = [p[1] for p in pos]
    ck("early_stop_skips_qd_positions", (0, 221) not in keys and (0, 199) in keys
       and (0, 201) in keys)
    ck("anchor_in_positions", ("base", 224) in keys)
    cb0 = {0: _cands_for(range(0, 225))}
    cb0[0][224] = _cand(0)
    pos0, sk0 = measure_positions7([0], [], [], cb0, {"Q_D": "NO_CARRIER", "Q_A": "NO_CARRIER"})
    ck("anchor_skip_no_cand", pos0 == [] and sk0 == [0])
    # 13. analyze8 YES / NO / null-fill / ветки
    docs8 = list(range(8))
    selY = {"pairs_q_d_prime": [{"doc": d, "kind": "Q_D", "accepted": True, "probe_idx": 0,
                                 "j_a": 221, "j_b": 201} for d in docs8],
            "pairs_q_a_prime": []}
    recsY = {}
    for d in docs8:
        recsY[(d, (0, 221))] = {"doc": d, "cej": [0.5] * 6, "ce0ctx": 0.0, "R": 0.5, "M": 0.5}
        recsY[(d, (0, 201))] = {"doc": d, "cej": [0.0] * 6, "ce0ctx": 0.0, "R": 0.0, "M": 0.5}
    cY, vY = analyze8(selY, recsY, docs8, {"Q_D": "OK", "Q_A": "NO_CARRIER"},
                      {"Q_D": "", "Q_A": "CAND_LT24"},
                      {"overshoot_share": None, "undershoot_share": None})
    ck("machine_yes_qd", cY["Q_D"]["status"] == "YES" and cY["Q_D"]["lodo"]["value"] == "STABLE")
    ck("machine_nullfill_stopped", cY["Q_A"]["pairs_used"] == 0 and
       cY["Q_A"]["label"] == "NO_CARRIER_A\u2032(CAND_LT24)")
    ck("closure_suffix_untestable", vY["closure"] == "CLOSE_PARTIAL_Q_A_UNTESTABLE", vY["closure"])
    # ветка (в) (TZ r8 N2: ветка (г) исчерпана этим ТЗ — код BR_G в r8 не порождается)
    ck("branch_v_boundary", branch_v8_codes({"overshoot_share": 0.5, "undershoot_share": 0.0},
                                            "CAND_LT24") == ["BR_V"])
    ck("branch_v_above", branch_v8_codes({"overshoot_share": 0.6, "undershoot_share": 0.0},
                                         "CAND_LT24") == ["BR_V"])
    ck("branch_g_exhausted_no_trigger", branch_v8_codes(
        {"overshoot_share": None, "undershoot_share": 0.9}, "CAND_LT24") == [])
    ck("branch_below_threshold", branch_v8_codes({"overshoot_share": 0.4, "undershoot_share": 0.0},
                                                 "CAND_LT24") == [])
    ck("branch_none_empty", branch_v8_codes({"overshoot_share": None, "undershoot_share": None},
                                            "CAND_LT24") == [])
    ck("branch_not_for_graft_empty", branch_v8_codes({"undershoot_share": 0.9},
                                                     "GRAFT_EMPTY") == [])
    ns = next_step8(["CAND_LT24", "BR_V"], "NO_CARRIER_BOTH_X")
    ck("nextstep_v_before_b_order", ns.index("(в)") < ns.index("(б)"))
    ck("nextstep_defect_wins", "починка гейта" in next_step8(["INSTRUMENT_DEFECT", "YES"], "X"))
    ck("nextstep_yes_before_power", next_step8(["POWER", "YES"], "X").find("перенос ТОЙ ЖЕ") <
       next_step8(["POWER", "YES"], "X").find("условно"))
    # 14. k_min таблица
    t48 = k_min_table7()
    ck("kmin_matches_r6_rows", all(t48[str(n)] == R6.K_MIN_TABLE[n] for n in range(6, 17)))
    ck("kmin_48", t48["48"] == 32)
    # 15. wording7
    b, c, tm = wording7(obj={"x": "токен оживает в позиции", "y": "причина веса",
                             "z": "\u6f22"})
    ck("wording_negative", any(h["needle"] == "оживает" for h in b))
    ck("wording_literal", any(h["needle"] == "причина веса" for h in b))
    ck("wording_cjk", len(c) == 1)
    _, _, tm = wording7(obj={"s": "Важность измеряется только через видимый счёт A."})
    ck("wording_term_sentence_ok", tm == [])
    b2, _, tm2 = wording7(obj={"s": "Важность вне счёта."})
    ck("wording_term_bad_sentence", len(tm2) == 1)
    b3, _, _ = wording7(obj={"s": "Позиция важна."})
    ck("wording_negative_vazhna", any(h["needle"] == "важна" for h in b3))
    # 16. G8_8: статус-рассогласование + адверсариальная батарея (F-R8-5) по сценариям
    base = {"contrasts": {"Q_D": {"mean": 0.1}, "Q_A": {"mean": 0.2, "status": "NO",
                                                        "substatus": ""}},
            "verdict": {"closure": "X", "next_step": "NS"}}
    base["contrasts"]["Q_D"]["status"] = "NO"
    base["contrasts"]["Q_D"]["substatus"] = ""
    okg = _g8_8_contrast_check(base, {"contrasts": json.loads(json.dumps(base["contrasts"])),
                                      "verdict": {"closure": "X", "next_step": "NS"}})
    badg = _g8_8_contrast_check(base, {"contrasts": {"Q_D": {"mean": 0.1, "status": "YES", "substatus": ""},
                                                    "Q_A": {"mean": 0.2, "status": "NO", "substatus": ""}},
                                       "verdict": {"closure": "X", "next_step": "NS"}})
    ck("g88_ok_identical", okg["ok"] is True)
    ck("g88_status_diff_fails", badg["ok"] is False)
    synth = _synth_nonempty_artifact()
    ck("g88_core_nonempty_ok", _g8_8_core(synth) is True)
    a_art = json.loads(json.dumps(synth))
    fake_p = json.loads(json.dumps(a_art["selection"]["pairs_q_d_prime"][0]))
    a_art["selection"]["pairs_q_d_prime"] += [json.loads(json.dumps(fake_p))] * 4
    ck("g88_a_fake_pairs_rejected", _g8_8_core(a_art) is False)
    b_art = json.loads(json.dumps(synth))
    b_art["selection"]["support"]["N_qd"] = 23   # подделка: значения НЕ равны реальным
    b_art["selection"]["support_state"] = {"Q_D": "OK", "Q_A": "OK"}
    b_art["selection"]["substatus"] = {"Q_D": "", "Q_A": ""}
    try:
        ck("g88_b_forged_support_rejected", _g8_8_core(b_art) is False)
    except AssertionError:
        ck("g88_b_forged_support_rejected", True)   # внутренний assert = поймано (F-R8-5)
    m_art = json.loads(json.dumps(synth))
    m_art["contrasts"]["Q_D"]["mean"] = float(m_art["contrasts"]["Q_D"]["mean"]) + 1e-3
    ck("g88_c_m1_stored_mutation_rejected", _g8_8_core(m_art) is False)
    # 17. selection_sha стабилен и чувствителен
    s1x = selection_sha7([], prs, [], NEAR, {"0": [0.1, 0.4]}, {})
    s2x = selection_sha7([], prs, [], NEAR, {"0": [0.1, 0.4]}, {})
    s3x = selection_sha7([], prs, [], NEAR_WIDE, {"0": [0.1, 0.4]}, {})
    ck("selsha_stable_sensitive", s1x == s2x and s1x != s3x)
    # 18. ветка тонтинга мертва: структурный верх P (TZ r8 §2.4) = 528 = P_CAP (превысить нельзя);
    # фиксированный бюджет n_fixed = 680 (F-R8-4)
    ck("p_cap_structural", 48 + 48 * (3 + 2) * 2 == 528 == P_CAP)
    ck("n_fixed_budget", N_FIXED_MAX == 48 + 48 + N_PROBES_MAX * 48 + 8 == 680)
    # 18b. R1-ревью: MAJOR-2 (нет фильтра n_cand_base), MAJOR-1 (порядок (в)/(г) до (б)),
    # MINOR-2 (дедуп текста ветки), MINOR-5 (коллизии значений сидов)
    cands_zero = {j: _cand(0, 500 + j) for j in range(0, 225)}
    ids_fresh = [1000 + i for i in range(225)]          # без мутаций предыдущих тестов
    far_z, ident_z, ok_z, w_z = far_candidates_for_probes(ids_fresh, [0.01] * 225, 0.06,
                                                          cands_zero, 223)
    # ids в батарее уникальны -> identical=0; весь far (25) допустим, несмотря на n_cand=0 везде
    ck("probe_eligibility_no_ncand_filter", len(far_z) == 25 and not ident_z and len(ok_z) == 25)
    ns2 = next_step8(["CAND_LT24", "BR_V"], "NO_CARRIER_D'_PARTIAL")
    ck("branch_v_before_b", 0 <= ns2.index("(в)") < ns2.index("(б)"), ns2[:60])
    ns3 = next_step8(["CAND_LT24", "BR_V"], "NO_CARRIER_BOTH_X")
    ck("branch_v_before_b_2", 0 <= ns3.index("(в)") < ns3.index("(б)"))
    ns4 = next_step8(["GRAFT_EMPTY", "BAND_EMPTY"], "NO_CARRIER_BOTH")
    ck("nextstep_text_dedup", ns4.count("RPE-") == 1, ns4[:80])
    ns5 = next_step8(["CAND_LT24", "BAND_EMPTY", "BR_V"], "NO_CARRIER_BOTH_X")
    ck("branch_v_before_b_even_with_band_empty", 0 <= ns5.index("(в)") < ns5.index("(б)"))
    ck("ns_dedup_smoke_case", ns4.count("RPE-модель") == 1)
    sv = family_seed_values([(0, (0, 201)), (0, ("base", 224))], 3, "base")
    ck("family_seed_values_formula", sv == [SEED8 + zlib.crc32(f"0|224|{k}".encode()) % 100003
                                            for k in range(3)])
    ck("seed_value_collisions", seed_collisions([5, 5, 5, 7])["n_collisions"] == 2)
    # 19. tz_revision
    ck("tz_rev_v3", tz_revision() == "v3")
    # 20. R6 адаптер контраста с tuple-ключами
    c_ad = R6.contrast_from_pairs([{"doc": 0, "j_a": (0, 221), "j_b": (0, 201)}],
                                  {(0, (0, 221)): 0.3, (0, (0, 201)): 0.1}, [0], 0.2, boot=False)
    ck("adapter_tuple_keys", abs(c_ad["mean"] - 0.2) < 1e-12)
    # 21. эскалация с r7 support_state
    kn, notes = R6.escalation_need(cY, 6, 24)
    ck("escalation_only_ok_questions", isinstance(kn, (int, type(None))))
    # 22. R7-krash-фикс: build_pairs_qa7 принимает per-doc список A_base (KeyError(186) в
    # полном прогоне: вызов передавал dict doc->list; путь с успехами графта в смоуке не жил)
    pr22 = [{"doc": 0, "probe_idx": 0, "success": True, "A_g": 0.5, "A_base": 0.01, "j_g": 180},
            {"doc": 0, "probe_idx": 1, "success": True, "A_g": 0.5, "A_base": 0.01, "j_g": 190}]
    Ag22 = [0.01] * 225
    Ag22[180] = Ag22[190] = 0.5
    cd22 = [{"n_cand": 1, "cand": [(500 + i, 0.5)]} for i in range(225)]
    pq22 = build_pairs_qa7(0, pr22, {(0, 0): Ag22, (0, 1): Ag22}, {(0, 0): cd22, (0, 1): cd22},
                           {0: [0.2, 0.1]}, Ag22)
    acc22 = [r for r in pq22 if r["accepted"]]
    ck("build_pairs_qa7_per_doc", len(acc22) == 2 and {r["j_a"] for r in acc22} == {180, 190}
       and all(r["j_b"] not in (180, 190) and r["A_base_b"] == 0.01 for r in acc22))
    ck("build_pairs_qa7_partner_low_gate", not any(
        r["accepted"] for r in build_pairs_qa7(
            0, pr22[:1], {(0, 0): Ag22}, {(0, 0): cd22}, {0: [0.2, 0.1]},
            [0.9] * 225)))
    _src22 = open(__file__, encoding="utf-8").read()
    _bad22 = 'ctx["A_by_doc"]' + ')'          # собрано из частей: не матчится самому себе
    ck("caller_passes_per_doc_A", 'ctx["A_by_doc"][d])' in _src22 and _bad22 not in _src22)
    path = SELF_CHECK_ART
    dump_json_atomic({"machine": MACHINE, "n_checks": len(checks), "checks": checks,
                      "marker": MARKER}, path)
    return len(checks)


if __name__ == "__main__":
    ap = parse_args()
    if ap.self_check:
        n_checks = self_check()
        print(f"SELF_CHECK_ARTIFACT {SELF_CHECK_ART} checks={n_checks}", flush=True)
        sys.exit(0)
    if ap.reanalyze:
        _, g8 = reanalyze(ap.reanalyze, ap.reanalyze_out)
        print(f"REANALYZE G8_8 ok={g8.get('ok')} closure={g8.get('closure_base')} "
              f"max_abs_diff={g8.get('max_abs_diff')} battery={g8.get('battery', {}).get('ok')}",
              flush=True)
        print(MARKER + " (reanalyze)", flush=True)
        sys.exit(0)
    try:
        art_out, tinfo = run8(ap)
        STATUS["status"] = art_out["status"]
        if os.path.abspath(ap.log) != os.path.abspath(CANON_LOG):
            with open(ap.log) as f_src, open(CANON_LOG, "w") as f_dst:
                f_dst.write(f_src.read())
        logline(MARKER)
        with open(ap.out, "r", encoding="utf-8") as f:
            a9 = json.load(f)
        # NOTE-1: md5 ФИНАЛЬНОГО лога. Лог на этом моменте стабилен; если гейт G8_9 провалится,
        # лог вырастет на одну строку — md5 пересчитывается после неё (и публикуется финальный).
        tinfo["config_fields"]["log_md5"] = R6.md5_file(ap.log)
        g9 = gate_g8_9(tinfo, ap.log, a9["meta"])
        if ap.no_trackio:
            g9 = dict(g9, ok=None, skipped="--no-trackio (смоук): гейт не исполняется оператором")
        if not ap.no_trackio and not g9["ok"]:
            a9["verdict"] = dict(a9["verdict"], closure="INSTRUMENT_DEFECT", failed_gates=["G8_9"],
                                 next_step=next_step8(["INSTRUMENT_DEFECT"], "INSTRUMENT_DEFECT"))
            a9["status"] = "instrument_defect"
            a9["meta"]["status"] = "instrument_defect"
            logline("S0: провален гейт G8_9 (trackio) => INSTRUMENT_DEFECT (вердикта нет)")
            tinfo["config_fields"]["log_md5"] = R6.md5_file(ap.log)   # NOTE-1: лог вырос
            g9 = gate_g8_9(tinfo, ap.log, a9["meta"])
        final_md5 = tinfo["config_fields"]["log_md5"]
        a9["meta"]["log_md5"] = final_md5        # NOTE-1: финальный log_md5 в meta
        a9["gates"]["G8_9"] = g9
        mlog({"log_md5": final_md5,
              "closure": (a9.get("verdict") or {}).get("closure"),
              "n_forwards": a9["meta"]["n_forwards"]})
        trackio_finish(a9["status"], final_md5)
        dump_json_atomic(a9, ap.out)
    except BaseException as err:                                     # noqa: BLE001
        STATUS["status"] = "crash"
        crash_artifact(ap, err, "interrupted" if isinstance(err, KeyboardInterrupt) else "crash")
        try:
            if TINFO is not None:
                trackio_finish("crash")
        except Exception:                                            # noqa: BLE001
            pass
        raise
