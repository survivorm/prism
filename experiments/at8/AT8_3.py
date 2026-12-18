#!/usr/bin/env python
"""AT8_3 (TZ v1.6, пре-рег 17.11, ревизии до 26.11): локализация + квази-
интеграл вдоль последовательности.

ТЗ (пре-рег): docs/AT8_3_TZ.md v1.6. Машина: at8_3-r2 (v1.6: S7a
позиционный + S7b зона за хвостом + вердикт INSERTION_ONLY; диск-реанализ
того же стора — перепуска нет).

Дизайн (TZ §1–§12): 16 доков (4×4, S_base-фильтр) × 14 условий
(ctrl + loop×4 дозы + fillerA×4 + fillerB×4 + rand n16) = 224 форварда;
слои {6,11,18,23} (2 GDN + 2 full) в одном форварде (hooks, raw h).
Наблюдаемые позиционные: A_spec (ПЕРВИЧНАЯ: луп − филлер, векторная
разница), A_null (fillerA − fillerB → floor δ_min), A_ins, A_rand (позитивный
контроль), q(d)/Q(d)/capture(d) (PCA-базис r=32 из центрированного H_ctrl).
Вердиктное дерево TZ §9 (v1.6): INSENSITIVE_CELL (S7a) → INSERTION_ONLY
(S7a pass + S7b fail) → DOSE_MIXED → NOT_LOCALIZED → LOCALIZED →
NOT_RESOLVED (+теги). Doc-bootstrap B=2e5 (seed 0) + basic.

Confirmatory №1 (TZ §12.2): обменный sharp-null тест AT8_2b на новой
геометрии (та же PHRASE — PHRASE1 AT8_2b; независимость — в геометрии,
v1.6/F2): группа A = {L1_R2 (стор), fillerA_fresh, fillerB_fresh},
группа B = {loop_fresh, fillerA_R2 (стор), fillerB_R2 (стор)}; docs =
пересечение R2-14 ∩ AT8_3-16 по тексту (факт: 9); REP — n16/cos_raw,
E_phr — n2/norm_delta; MC 20000 (seed 0), p = (1+count)/(MC+1); исходы
CONFIRMED / PARTIAL / NOT_CONFIRMED (оба ≤0.025 / ровно один / ни один).
S_cross_store 14/14 на n16 ДО confirmatory (r7 #9): 14 форвардов L1 n16 на
R2-геометрии (max_length=512, no-bos, cut=T//2), гейт = bit-identity
округлённых рядов ИЛИ max rel < 1e-6 (5 слоёв R2, 3 ряда).

Дизайн-решения r1 (фиксация, шапка + claim — PLAN.md AT8_3):
  1. PERSISTENT/LOCALIZED: окно = m+1 = 9 позиций подряд ≤ floor;
     приоритет NO_RESPONSE (все d ≤ floor) перед поиском окон.
  2. FAR_BUMP: доля ПОЗИЦИЙ d ∈ [ξ+m, D] выше floor > 10%.
  3. WIDE_CI: CI95 frac_persistent(n) (соотв. frac_localized) на дозе с
     точечным ≥ 0.5 содержит 0.5.
  4. BELOW_RESOLUTION: на всех 4 дозах и всех слоях max_{док,d} A_spec ≤
     δ_global(n,L).
  5. DOSE_TREND: строго монотонный рост медианного ξ_док по дозам
     (диагностика; медиана по докам с определённым ξ).
  6. Статус дока: статус s на ≥3/4 слоях, среди согласованных ≥1 GDN и
     ≥1 full (для 2+2-набора автоматически, assert); ξ_док = медиана ξ по
     согласованным слоям; LAYER_INCONSISTENT — в neither-счётчики
     (входит в знаменатель /16).
  7. I(n) = Σ_{i=cut}^{cut+9n−1} ce[i] (ce[i] = CE токена i | префикс) —
     CE луп-блока на док; медиана по докам в отчёте.
  8. Деноминаторы A_*: ‖h_ctrl(t_ctrl)‖ с полом 1e-6 (S5-finite; для
     A_spec/A_null TZ-формула ‖h_ctrl‖ — тот же пол, не меняет значений).
  9. capture(d) = q(d)/max(‖δh_loop(d)‖², 1e-12); q(d) — clamp ≥ 0
     (r7 C1-гигиена; числовой шум у нуля).
  10. Обменный тест — disk-only (ряды стора, round 6; квантизация 1e-6
     против near ~0.03 — не материальна).
  11. Стор: полный (серии всех условий round 6 + A_*/q/Q/capture round 6 +
     PCA-базис round 5) — самодостаточен для disk-only reanalysis.
     >10MB → gitignore + бэкап /data/prism_backups/at8_3 + sha в манифесте.

Моды:
  (нет флага)     полный прогон: 224 фд + 14 (S_cross_store) + 1 (S9-rerun)
                  = 239; resume по config-fingerprint (S2)
  --smoke         2 дока (wiki_0, math_0) × 14 = 28 + S0 (3 фд eager) +
                  S9 (1) = 32; критерии TZ §14 → SMOKE_PASS (smoke-файл)
  --reanalysis    disk-only: store → вердикт + claim (машина at8_3-r2)
  --test-synth    8 синтетических сценариев вердикт-машины (без модели)

Артефакты: results/AT8/AT8_3_LOCALIZATION{,_store,_manifest,_smoke}.json,
logs/AT8/AT8_3_run.log, trackio at8_3_localization_r2 / _smoke.

Привилегия 16.11: prism/infra/explog.py + prism/core/nulls_and_stats.py (по файлу —
prism/__init__ тянет matplotlib, которого нет в runtime-окружении).
"""

import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dump_json_atomic(obj, path):
    """G6: атомарный JSON (allow_nan=False) через tools/artifact_io."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from artifact_io import dump_json_atomic
    dump_json_atomic(obj, path)


_explog = _load("prism_explog", os.path.join(ROOT, "prism", "infra", "explog.py"))
ExpLog = _explog.ExpLog
_nstats = _load("prism_nulls_and_stats",
                os.path.join(ROOT, "prism", "core", "nulls_and_stats.py"))
binom_sf = _nstats.binom_sf  # точный биномиальный SF

# ----------------------------- константы (TZ v1.6 §12) -----------------------------
MODEL = "/data/Qwen/Qwen3.5-0.8B"
LAYERS = [6, 11, 18, 23]
GDN_LAYERS = [6, 18]
FULL_LAYERS = [11, 23]
FULL_SET_EXPECT = [3, 7, 11, 15, 19, 23]      # TZ §3: full 0-idx
LAYER_TYPE_EXPECT = {6: "linear_attention", 11: "full_attention",
                     18: "linear_attention", 23: "full_attention"}
PHRASE = " The class will be held at the park."
PHRASE_IDS = [561, 523, 668, 381, 5467, 506, 279, 5926, 13]
DOSES = [2, 4, 8, 16]
R_MODE = 32          # TZ §6: r (мод) = 32
M_WIN = 8            # TZ §9: m (окно устойчивого падения) = 8
N_DOCS = 16
B_BOOT = 200000      # TZ §10 (р6 C2)
SEED = 0
POS_DOCS_MIN = 12    # TZ §8: ≥12 из 16 доков
POS_LAYERS_MIN = 3   # TZ §8: ≥3 из 4 слоёв
POS_D_MAX = 31       # TZ §8: d ∈ [0, 31]
POS_POST_EDGE_MIN = 4  # TZ v1.6 §8 S7b: зона за хвостом блока d ∈ [4,31]
Q_SAT_MAX = 0.10     # TZ §12: порог насыщения 10%
CAPTURE_MIN = 0.5    # TZ §12: capture-медиана
GRAM = 9
T_MIN_A3 = 192
T_MAX_A3 = 256
DOMAIN_ORDER = ["wiki", "math", "code", "chat"]
PINS = {
    d: os.path.join(ROOT, "data", "calib_pins",
                    f"{d}___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json")
    for d in DOMAIN_ORDER
}
POOL_FPS = {  # TZ §4 (заморожены)
    "wiki": "34e1b144", "math": "305336b9",
    "code": "a9a27312", "chat": "b5c57da7"}

# TZ §12: rand-блок (default_rng(0).integers(0, 248320, 144)); sha256(json.dumps)
RND_SHA = "0dae5659e99518de2d5b94b9ac320202d41a887577910eecc121b336d47b19cc"
RND = [211227, 158170, 126925, 66993, 76440, 10174, 18683, 4104, 43522, 201951,
       161262, 226655, 125060, 150639, 241054, 181148, 157005, 134992, 139038,
       232197, 68870, 202592, 166592, 680, 97875, 212910, 137647, 8339, 189937,
       181188, 210221, 43618, 22171, 214344, 5488, 134455, 19964, 74424, 119457,
       104961, 100132, 7032, 1329, 30862, 2057, 166529, 130521, 160710, 63892,
       152812, 189730, 95274, 114456, 247627, 199894, 243561, 94243, 170233,
       235928, 161522, 208666, 170955, 174817, 96576, 217318, 33547, 143753,
       179159, 209949, 130455, 93223, 77039, 105029, 120642, 178497, 220877,
       18114, 231941, 131943, 88847, 167054, 141922, 63223, 79926, 178668,
       147576, 125257, 83910, 188886, 97246, 81492, 221072, 65538, 56407,
       177343, 154749, 12055, 20862, 93651, 206762, 99538, 195452, 78584,
       59440, 196592, 217648, 19691, 14543, 166688, 83464, 142448, 37317,
       213565, 111828, 222244, 197743, 175150, 57273, 190463, 12917,
       141565, 100458, 247486, 49294, 235041, 22535, 154746, 144108,
       223226, 74172, 224003, 166869, 221103, 49543, 188286, 233945,
       12067, 90664, 158058, 26196, 126658, 156220, 189713, 230231]

# TZ §4: 16 доков заморожены (имя, домен, pin-индекс, T, cut, D, sha по токенам)
FROZEN16 = [
    ("wiki_0", "wiki", 0, 256, 128, 127, "aee50b8d7f539dea965b3a0ca5c019c58bac84b32a1899198308b77eb6667578"),
    ("wiki_1", "wiki", 1, 254, 127, 126, "27667723986a625a63e8e18e3a78e3793250a2dab6a60fa52a3f026f937c1a12"),
    ("wiki_2", "wiki", 2, 205, 102, 102, "d5dc5583f4e72de8cca9a6607b0ea99573dacfe2d8087a773a73d7af9b09b89d"),
    ("wiki_3", "wiki", 3, 256, 128, 127, "6303e547ecda5af3558c6c5ad7fd5390ccd6fc4d076b235a0d5b6ad365df532a"),
    ("math_0", "math", 0, 256, 128, 127, "46fe674f2d2faf92f85240abfb80bbf0f305a3036508b3d38ce9a5f9f7c5c0f4"),
    ("math_1", "math", 1, 256, 128, 127, "28d34550eb930f88fb9770e1b2ab61f480fb55bed5b1dab74f4fda256f669560"),
    ("math_2", "math", 2, 238, 119, 118, "1e95a4c7b4c4f7eab208edf248eb4f7f8fbc00b407049dc64d095d4c234227c6"),
    ("math_3", "math", 3, 256, 128, 127, "edb5736a34e4b37e72020cdaf11bc1f00019a5cd426ff69ce6b1d951b97d081a"),
    ("code_0", "code", 0, 200, 100, 99, "ebdee4214dbfd847e640ece8db89373b94784aa74aa8c5ccee465768b0d1aaa3"),
    ("code_1", "code", 1, 196, 98, 97, "956db4478c88ebf54bd09085580aba78651050b00906c1738e5ce54754319ce7"),
    ("code_2", "code", 3, 256, 128, 127, "e09f33b644fbb87fdd1836f8b6b072c468e38191d492d86fbb0bc825821ddebb"),
    ("code_3", "code", 4, 256, 128, 127, "bc352b995bc6e765b0b4270ec0a6bd0412e9434da4802b9bf3fa2cd95c942587"),
    ("chat_0", "chat", 0, 256, 128, 127, "53e44c27194bbd9efca74c24d9a6b2ef85f78258b8c27540488e3c60b56cafd9"),
    ("chat_1", "chat", 1, 256, 128, 127, "25cb2529c1a3100b558526523a0c0328ffca8771804c1e290d5afba3356b15a4"),
    ("chat_2", "chat", 2, 256, 128, 127, "8b5d1ded93bb27ab4c86a3caf01158d4bf4364c0aafb0aeb58a4225f5f331782"),
    ("chat_3", "chat", 3, 256, 128, 127, "24ae7d5fb3c0a51dbd57873391e969aa738434bd666757b958d2988d263c012a"),
]

# R2-store (TZ §12.2: read-only, sha-пин; обменный тест + S_cross_store)
R2_STORE = os.path.join(ROOT, "results", "AT8", "AT8_2_R2_store.json")
R2_STORE_SHA = "78419a69a2edbc767248b3a8f9512e1961ea82c154970772c66c35e2a42b16c0"
R2_LAYERS = [6, 12, 18, 19, 23]
R2_H = 64
NEAR_NW = 16           # near: d ∈ [0, 15] (AT8_2b verbatim)
N_EXCH_DOCS_EXPECT = 9  # факт 24.11: |R2-14 ∩ A3-16| по тексту = 9

CLAIM = os.path.join(ROOT, "results", "AT8", "AT8_3_LOCALIZATION.json")
STORE = os.path.join(ROOT, "results", "AT8", "AT8_3_LOCALIZATION_store.json")
MANIFEST = os.path.join(ROOT, "results", "AT8", "AT8_3_LOCALIZATION_manifest.json")
SMOKE_FILE = os.path.join(ROOT, "results", "AT8", "AT8_3_LOCALIZATION_smoke.json")
R3_SMOKE_FILE = os.path.join(ROOT, "results", "AT8",
                             "AT8_3_LOCALIZATION_r3_smoke.json")
LOG = os.path.join(ROOT, "logs", "AT8", "AT8_3_run.log")
R3_LOG = os.path.join(ROOT, "logs", "AT8", "AT8_3_r3_run.log")  # TZ §8: r3-лог
REVISION = "r2"

_explog_file = os.path.abspath(__file__)


def logline(msg):
    print(msg, flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha256_ids(ids):
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def init_trackio(t0, mode):
    """AGENTS trackio: t=0 config с started_at; стадии; finish; crash — в finally."""
    trackio = None
    try:
        import trackio
        run_name = f"at8_3_localization_{REVISION}" if mode == "full" \
            else "at8_3_localization_smoke"
        trackio.init(project="prism", name=run_name)
        trackio.log({"started_at": datetime.now(timezone.utc).isoformat(),
                     "mode": mode, "revision": REVISION,
                     "script_sha": sha256_file(_explog_file)[:16], "seed": SEED,
                     "device": "cpu", "model": MODEL, "log": LOG}, step=0)
    except Exception as e:
        logline(f"trackio: init недоступен ({e}) — продолжаю без trackio")
        trackio = None
    return trackio


def tstage(tr, t0, name):
    if tr is not None:
        try:
            tr.log({"stage": name, "stage_s": round(time.time() - t0, 1)})
        except Exception:
            pass


def finish_trackio(tr, t0, status):
    if tr is not None:
        try:
            tr.log({"finished_at": datetime.now(timezone.utc).isoformat(),
                    "status": status, "duration_s": round(time.time() - t0, 1)},
                   step=round(time.time() - t0, 1))
        except Exception:
            pass


# ----------------------------- пул (TZ §4, S_base) -----------------------------


def _grams9(ids):
    return [tuple(ids[j:j + GRAM]) for j in range(len(ids) - GRAM + 1)]


def s_base_reason(ids):
    """TZ §4: отклоняется, если (а) 9-грамма со счётчиком ≥ 4 в первых 256
    токенах, ИЛИ (б) rep_rate(≥3) = (# различных 9-грамм со счётчиком ≥ 3) /
    (всего различных) > 0.02. Возвращает None (pass) или причину reject."""
    c = Counter(_grams9(ids))
    if not c:
        return None
    if max(c.values()) >= 4:
        return "gram9_count>=4"
    rr = sum(1 for v in c.values() if v >= 3) / len(c)
    if rr > 0.02:
        return f"rep_rate>0.02 ({rr:.4f})"
    return None


def load_pool(tk):
    """16 доков: первые 4 прошедших S_base в порядке пина на домен.
    Возвращает (docs, report S3): docs — {name, domain, pin_idx, text, ids,
    T, cut, D, sha}; report — pass/reject на каждого кандидата (S3)."""
    docs, report = [], []
    for d in DOMAIN_ORDER:
        pin = json.load(open(PINS[d]))
        if not pin["fp"].startswith(POOL_FPS[d]):
            raise SystemExit(f"pool: pin {d} fp {pin['fp']} != пин TZ §4 "
                             f"{POOL_FPS[d]} — стоп (S6)")
        chosen = []
        for pi, t in enumerate(pin["texts"]):
            ids = tk(t, max_length=T_MAX_A3, truncation=True,
                     add_special_tokens=True)["input_ids"][:T_MAX_A3]
            if len(ids) < T_MIN_A3:
                report.append(dict(domain=d, pin_idx=pi, decision="reject",
                                   reason=f"T={len(ids)} < {T_MIN_A3}"))
                continue
            reason = s_base_reason(ids)
            if reason:
                report.append(dict(domain=d, pin_idx=pi, decision="reject",
                                   reason=reason))
                continue
            if len(chosen) < 4:
                T = len(ids)
                chosen.append(dict(name=f"{d}_{len(chosen)}", domain=d,
                                   pin_idx=pi, text=t, ids=ids, T=T,
                                   cut=T // 2, D=T - T // 2 - 1,
                                   sha=sha256_ids(ids)))
                report.append(dict(domain=d, pin_idx=pi, decision="pass",
                                   name=f"{d}_{len(chosen) - 1}", T=T))
            else:
                report.append(dict(domain=d, pin_idx=pi, decision="skip",
                                   reason="уже 4 дока в домене"))
        if len(chosen) != 4:
            raise SystemExit(f"pool: домен {d} — {len(chosen)} < 4 доков "
                             f"(S_base) — стоп")
        docs.extend(chosen)
    if len(docs) != N_DOCS:
        raise SystemExit(f"pool: {len(docs)} != {N_DOCS} доков — стоп")
    # TZ §4: 16 доков заморожены — сверка T/cut/D/sha с таблицей 1:1
    fr = {r[0]: r for r in FROZEN16}
    for doc in docs:
        name, dom, pidx, T, cut, D, sha = fr[doc["name"]]
        if (doc["domain"], doc["pin_idx"], doc["T"], doc["cut"], doc["D"],
                doc["sha"]) != (dom, pidx, T, cut, D, sha):
            raise SystemExit(f"pool: {name} факт "
                             f"({doc['domain']},{doc['pin_idx']},{doc['T']},"
                             f"{doc['cut']},{doc['D']},{doc['sha'][:16]}…) != "
                             f"замерзшей таблицы TZ §4 — стоп (S3)")
    return docs, report


def filler_map(docs):
    """TZ §5: cross-doc внутри домена, (j+1)/(j+2) mod 4 (j — локальный
    индекс в домене). Возвращает {name: (srcA, srcB)} + источники токенов."""
    by_dom = {d: [] for d in DOMAIN_ORDER}
    for doc in docs:
        by_dom[doc["domain"]].append(doc)
    fmap, src = {}, {}
    for d in DOMAIN_ORDER:
        k = len(by_dom[d])
        assert k == 4, "filler_map: 4 дока на домен (TZ §4)"
        for j, doc in enumerate(by_dom[d]):
            a, b = by_dom[d][(j + 1) % k], by_dom[d][(j + 2) % k]
            fmap[doc["name"]] = (a["name"], b["name"])
            src[doc["name"]] = (a["ids"], b["ids"])
    return fmap, src


def cond_seqs(doc, fmap, src):
    """14 условий на док (TZ §5): ctrl + loop×4 + fillerA×4 + fillerB×4 +
    rand(n16). Возвращает {(dose, cond): seq} + filler-таблицу (sha блоков).
    S8 (суффикс-идентичность) и S4-проверки филлеров — fail-loud тут же."""
    T, cut = doc["T"], doc["cut"]
    out, ftab = {}, {}
    out[(0, "ctrl")] = list(doc["ids"])
    for n in DOSES:
        Ln = 9 * n

        def make(blk, tag, is_loop=False):
            seq = doc["ids"][:cut] + blk + doc["ids"][cut:]
            if len(seq) != T + Ln:
                raise SystemExit(f"{doc['name']} n={n} {tag}: len != T+9n "
                                 f"— стоп")
            if seq[cut + Ln:] != list(doc["ids"][cut:]):
                raise SystemExit(f"{doc['name']} n={n} {tag}: суффикс != "
                                 f"ids[cut:] (S8) — стоп")
            g = Counter(_grams9(blk))
            mg = max(g.values()) if g else 0
            if is_loop:
                # луп — периодичен по построению (bug-guard: иначе баг сборки)
                period9 = all(blk[k] == blk[k + 9] for k in range(len(blk) - 9))
                if not period9:
                    raise SystemExit(f"{doc['name']} n={n} loop: не-периодичен "
                                     f"(баг сборки стимула) — стоп")
            elif mg >= 3:
                # TZ §5/S4: в ФИЛЛЕРНОМ блоке нет 9-грамм со счётчиком ≥ 3
                raise SystemExit(f"{doc['name']} n={n} {tag}: 9-грамма со "
                                 f"счётчиком {mg} ≥ 3 в филлере (S4) — стоп")
            out[(n, tag)] = seq
            if not is_loop:
                ftab[f"{n}|{tag}"] = dict(src=fmap[doc["name"]][
                    0 if tag == "fillerA" else 1], max_gram9=mg,
                    sha256=hashlib.sha256(
                        np.asarray(blk, dtype="int64").tobytes()).hexdigest())
        make(list(PHRASE_IDS) * n, "loop", is_loop=True)
        fa_ids, fb_ids = src[doc["name"]]
        make(list(fa_ids[:Ln]), "fillerA")
        make(list(fb_ids[:Ln]), "fillerB")
        if out[(n, "fillerA")] == out[(n, "fillerB")]:
            raise SystemExit(f"{doc['name']} n={n}: fillerA == fillerB — стоп")
        if out[(n, "fillerA")] == out[(n, "loop")]:
            raise SystemExit(f"{doc['name']} n={n}: fillerA == loop — стоп")
    out[(16, "rand")] = doc["ids"][:cut] + list(RND) + doc["ids"][cut:]
    if len(out[(16, "rand")]) != T + 144 or \
            out[(16, "rand")][cut + 144:] != list(doc["ids"][cut:]):
        raise SystemExit(f"{doc['name']}: rand — len/суффикс (S8) — стоп")
    return out, ftab


# ----------------------------- форвард + ряды -----------------------------


def fwd(m, ids, torch, layers):
    """Один forward: per-position CE + raw h (output слоя, pre-following-norm;
    hidden_states[l+1] серии) на слоях `layers`. use_cache=False — путь серии."""
    caps = {}
    hooks = []
    for L in layers:
        hooks.append(m.model.layers[L].register_forward_hook(
            lambda mod, i, o, li=L: caps.__setitem__(
                li, (o[0] if isinstance(o, (tuple, list)) else o).detach())))
    t = torch.tensor([ids])
    try:
        with torch.no_grad():
            o = m(input_ids=t, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    ce = torch.nn.functional.cross_entropy(
        o.logits[0, :-1].float(), t[0, 1:], reduction="none")
    T = len(ids)
    return dict(
        ce=[round(float(x), 6) for x in ce.numpy()],
        h={L: caps[L][0, :T].to(torch.float32).numpy() for L in layers},
        T=T)


def cond_series(res):
    """Позиционные ряды условия (R2 verbatim, round 6): cos_raw, cos_state,
    norm_delta на каждый слой + ce. p = 0..T'-2; post-индекс d: cut + L_n + d
    (условие) или cut + d (ctrl)."""
    T_ = res["T"]
    out = {"ce": res["ce"]}
    for L in res["h"].keys():
        h = res["h"][L]
        dh = h[1:] - h[:-1]
        nrm_dh = np.linalg.norm(dh, axis=1)
        nrm_h = np.linalg.norm(h, axis=1)
        cos_raw = np.zeros(T_ - 2, dtype="float32")
        for p in range(T_ - 2):
            cos_raw[p] = (float(dh[p] @ dh[p + 1]) /
                          max(float(nrm_dh[p] * nrm_dh[p + 1]), 1e-12))
        u = h / np.maximum(nrm_h[:, None], 1e-12)
        cos_state = np.array([float(u[p] @ u[p + 1]) for p in range(T_ - 2)],
                             dtype="float32")
        out[f"L{L}"] = dict(
            cos_raw=[round(float(x), 6) for x in cos_raw],
            cos_state=[round(float(x), 6) for x in cos_state],
            norm_delta=[round(float(x), 6) for x in nrm_dh])
    return out


def check_r2_store():
    """S6-часть: R2-store read-only, sha-пин."""
    if not os.path.exists(R2_STORE):
        raise SystemExit(f"R2-store отсутствует: {R2_STORE} — стоп")
    sha = sha256_file(R2_STORE)
    if sha != R2_STORE_SHA:
        raise SystemExit(f"R2-store sha {sha[:16]}… != пин {R2_STORE_SHA[:16]}… "
                         f"— стоп (TZ §12.2)")
    r2 = json.load(open(R2_STORE))
    docs = sorted(k for k in r2 if k != "__config__")
    if len(docs) != 14:
        raise SystemExit(f"R2-store: {len(docs)} != 14 доков — стоп")
    return r2


# ----------------------------- наблюдаемые (TZ §6) -----------------------------


def pca_basis(h_ctrl):
    """TZ §6: топ-r=32 правых сингулярных вектора центрированного H_ctrl
    (T×1024). Возвращает Vt[r×1024] float32."""
    Hc = h_ctrl.astype("float64") - h_ctrl.mean(axis=0)
    _, _, Vt = np.linalg.svd(Hc, full_matrices=False)
    return Vt[:R_MODE].astype("float32")


def observables_doc(doc, cells):
    """Per (док): A_*, q, Q, capture на (dose, layer, d) + PCA-базис.
    cells: {(dose, cond): res} (res = fwd-вывод с h). TZ §6 формулы;
    деноминаторы — ‖h_ctrl(t_ctrl)‖ с полом 1e-6 (решение r1-8); q — clamp ≥ 0
    (решение r1-9); capture — пол 1e-12."""
    _T, cut, D = doc["T"], doc["cut"], doc["D"]
    ctrl = cells[(0, "ctrl")]
    h_ctrl = {L: ctrl["h"][L] for L in LAYERS}
    basis = {L: pca_basis(h_ctrl[L]) for L in LAYERS}
    out = {}
    for n in DOSES:
        Ln = 9 * n
        hl = cells[(n, "loop")]
        hfa = cells[(n, "fillerA")]
        hfb = cells[(n, "fillerB")]
        hr = cells.get((16, "rand"))
        has_rand = (n == 16) and (hr is not None)  # rand — только n16
        for L in LAYERS:
            hc, hl_, hfa_, hfb_ = h_ctrl[L], hl["h"][L], hfa["h"][L], hfb["h"][L]
            Aspec, Anull, Ains, Arand = [], [], [], []
            q, capture = [], []
            for d in range(D + 1):
                ti = cut + Ln + d
                tc = cut + d
                nrmc = max(float(np.linalg.norm(hc[tc])), 1e-6)
                dhl = hl_[ti] - hc[tc]
                dhfa = hfa_[ti] - hc[tc]
                dhfb = hfb_[ti] - hc[tc]
                Aspec.append(float(np.linalg.norm(dhl - dhfa)) / nrmc)
                Anull.append(float(np.linalg.norm(dhfa - dhfb)) / nrmc)
                Ains.append(float(np.linalg.norm(dhl)) / nrmc)
                if has_rand:
                    dhra = hr["h"][L][ti] - hc[tc]
                    Arand.append(float(np.linalg.norm(dhra)) / nrmc)
                # q(d) = Σ_{i≤32} ⟨δh_loop, v_i⟩² (clamp ≥ 0)
                qd = float(np.sum((basis[L] @ dhl) ** 2))
                qd = max(qd, 0.0)
                q.append(qd)
                capture.append(qd / max(float(np.dot(dhl, dhl)), 1e-12))
            Q = list(np.cumsum(q))
            out[f"n{n}|L{L}"] = dict(
                A_spec=[round(x, 6) for x in Aspec],
                A_null=[round(x, 6) for x in Anull],
                A_ins=[round(x, 6) for x in Ains],
                A_rand=([round(x, 6) for x in Arand] if has_rand else None),
                q=[round(x, 6) for x in q],
                Q=[round(x, 6) for x in Q],
                capture=[round(x, 6) for x in capture])
    return out, basis


def delta_min(obs_by_doc):
    """TZ §7: позиционный floor δ_min(n, L, d) = 95th pct A_null по докам с
    D_doc ≥ d (numpy linear); скалярный δ_global(n, L) — по всем (док, d)."""
    out_min, out_glob = {}, {}
    for n in DOSES:
        out_min[str(n)] = {}
        out_glob[str(n)] = {}
        for L in LAYERS:
            vals = {d: [] for d in range(128)}
            glob = []
            for doc_name, v in obs_by_doc.items():
                cell = v[f"n{n}|L{L}"]
                D_doc = len(cell["A_null"]) - 1
                for d in range(D_doc + 1):
                    vals[d].append(cell["A_null"][d])
                    glob.append(cell["A_null"][d])
            out_min[str(n)][str(L)] = [
                float(np.percentile(vals[d], 95)) if vals[d] else 0.0
                for d in range(128)]
            out_glob[str(n)][str(L)] = float(np.percentile(glob, 95))
    return out_min, out_glob


# ----------------------------- статусы (TZ §9) -----------------------------


def status_doc_dose_layer(A_spec, floor, D):
    """TZ §9 per (док, n, слой): NO_RESPONSE → окно m+1 позиций ≤ floor
    (LOCALIZED, ξ = d_min) → PERSISTENT (ξ = D). FAR_BUMP-тег (доля позиций
    d ∈ [ξ+m, D] выше floor > 10%, решение r1-2)."""
    if all(A_spec[d] <= floor[d] for d in range(D + 1)):
        return "NO_RESPONSE", None, False
    for d in range(D - M_WIN + 1):
        if all(A_spec[d_] <= floor[d_] for d_ in range(d, d + M_WIN + 1)):
            tail = range(d + M_WIN, D + 1)
            n_bump = sum(1 for d_ in tail
                         if A_spec[d_] > floor[d_])
            frac_bump = n_bump / max(len(tail), 1)
            return "LOCALIZED", d, frac_bump > 0.10
    return "PERSISTENT", D, False


def status_doc(status_by_layer):
    """TZ §9 per (док, n): статус s на ≥3/4 слоях, среди согласованных ≥1 GDN
    и ≥1 full (для 2+2-набора автоматически — assert); ξ_док = медиана ξ по
    согласованным слоям; иначе LAYER_INCONSISTENT (neither-счётчики).
    status_by_layer: {L: (status, xi, far_bump)}."""
    from collections import Counter
    cnt = Counter(st for st, _, _ in status_by_layer.values())
    cand = [st for st, c in cnt.items() if c >= 3]
    if not cand:
        return "LAYER_INCONSISTENT", None
    st = cand[0]
    assert len(cand) == 1, (
        f"status_doc: два статуса с ≥3 слоями ({cand}) — не может быть "
        "(4 слоя)")
    agree = [L for L in LAYERS if status_by_layer[L][0] == st]
    assert any(L in GDN_LAYERS for L in agree), \
        "status_doc: среди согласованных нет GDN (TZ §9) — не может быть"
    assert any(L in FULL_LAYERS for L in agree), \
        "status_doc: среди согласованных нет full (TZ §9) — не может быть"
    if st == "NO_RESPONSE":
        return "NO_RESPONSE", None
    xis = [status_by_layer[L][1] for L in agree]
    return st, float(np.median(xis))


def doc_dose_status(obs_doc, dmin, doc_T_cut_D):
    """Per (док, n): статус + ξ_док + FAR_BUMP. obs_doc: {"n{n}|L{L}": cell}."""
    out = {}
    for n in DOSES:
        sbl = {}
        for L in LAYERS:
            cell = obs_doc[f"n{n}|L{L}"]
            D = doc_T_cut_D[2]
            sbl[L] = status_doc_dose_layer(cell["A_spec"],
                                           dmin[str(n)][str(L)], D)
        st, xi = status_doc(sbl)[:2]
        far = any(sbl[L][2] for L in LAYERS if sbl[L][0] == st)
        out[f"n{n}"] = dict(status=st, xi=xi, far_bump=far,
                            layers={str(L): list(sbl[L]) for L in LAYERS})
    return out



# ----------------------------- позитивный контроль (TZ §8) -----------------------------


def pos_control(obs_by_doc, dmin):
    """TZ v1.6 §8: S7a (позиционный, d ∈ [0,31]) и S7b (зона за хвостом
    блока, d ∈ [POS_POST_EDGE_MIN, 31]): док проходит, если на ≥3 из 4
    слоёв ∃ d с A_rand(d) > δ_min(16, L, d) (локальное сравнение на одной
    d — D_A3-2: глобальный max-тест v1.5 конфаундирован эффектом вставки).
    S7a/S7b PASS при ≥12 из 16 доков. Возвращает (s7a, s7b)."""
    def _run(d_lo):
        per_doc = {}
        n_pass_docs = 0
        for name, v in obs_by_doc.items():
            layers_ok = {}
            for L in LAYERS:
                cell = v[f"n16|L{L}"]
                if cell["A_rand"] is None:
                    layers_ok[L] = False
                    continue
                d_hi = min(POS_D_MAX, len(cell["A_rand"]) - 1)
                layers_ok[L] = any(
                    cell["A_rand"][d] > dmin["16"][str(L)][d]
                    for d in range(d_lo, d_hi + 1))
            n_ok = sum(layers_ok.values())
            per_doc[name] = dict(n_layers=n_ok,
                                 layers={str(L): b
                                         for L, b in layers_ok.items()})
            n_pass_docs += int(n_ok >= POS_LAYERS_MIN)
        return dict(ok=n_pass_docs >= POS_DOCS_MIN,
                    n_pass_docs=n_pass_docs, n_docs=len(obs_by_doc),
                    threshold=(f"≥{POS_DOCS_MIN}/{len(obs_by_doc)} доков × "
                               f"≥{POS_LAYERS_MIN}/4 слоя, d ∈ "
                               f"[{d_lo},{POS_D_MAX}]"),
                    per_doc=per_doc)
    return _run(0), _run(POS_POST_EDGE_MIN)


# ----------------------------- статистика (TZ §10) -----------------------------


def doc_bootstrap(status_arr, xi_arr, b_boot=B_BOOT, seed=SEED):
    """Doc-bootstrap B=2e5 (seed 0): CI95 перцентильные + basic на
    frac_persistent/frac_localized per доза и на медиану ξ_док per доза.
    status_arr: (n_docs, n_doses) статусы доков; xi_arr: (n_docs, n_doses)
    ξ (nan — не определён)."""
    status_arr = np.asarray(status_arr)
    xi_arr = np.asarray(xi_arr, dtype="float64")
    n, nd = status_arr.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(b_boot, n))
    out = []
    for j in range(nd):
        pb = (status_arr[idx, j] == "PERSISTENT").mean(axis=1)
        lb = (status_arr[idx, j] == "LOCALIZED").mean(axis=1)
        xb = np.nanmedian(xi_arr[idx, j], axis=1)

        def ci(b):
            lo, hi = np.percentile(b, [2.5, 97.5])
            p = float(np.mean(b))
            return (p, float(lo), float(hi),
                    2 * p - float(hi), 2 * p - float(lo))
        out.append(dict(
            persist=ci(pb), localized=ci(lb),
            xi_median=dict(point=float(np.nanmedian(xi_arr[:, j]))
                           if np.isfinite(xi_arr[:, j]).any() else None,
                           ci=[float(x) for x in np.percentile(
                               xb[np.isfinite(xb)], [2.5, 97.5])]
                           if np.isfinite(xb).any() else None,
                           basic=[float(x) for x in (
                               2 * np.nanmean(xb[np.isfinite(xb)])
                               - np.percentile(xb[np.isfinite(xb)], 97.5),
                               2 * np.nanmean(xb[np.isfinite(xb)])
                               - np.percentile(xb[np.isfinite(xb)], 2.5))]
                           if np.isfinite(xb).any() else None),
            B=b_boot, seed=seed))
    return out


# ----------------------------- дерево вердикта (TZ §9, v1.2) -----------------------------


def verdict_tree(an):
    """Полностью явное дерево (приоритет сверху вниз). an: analysis-дикт
    (pos_control, per-dose np/nl точечные + CI, below_resolution, far-bump
    счётчики, xi-медианы). Возвращает (verdict, tags, detail)."""
    tags = {}
    pos = an["pos_control"]
    if not pos["s7a"]["ok"]:
        return "INSENSITIVE_CELL", tags, dict(
            reason="S7a провален (TZ v1.6 §8) — артефакт не "
                   "интерпретируется", pos=pos)
    if not pos["s7b"]["ok"]:
        return "INSERTION_ONLY", tags, dict(
            reason="S7a passed, S7b провален (TZ v1.6 §9 случай 2): "
                   "чувствительность к содержимому блока ограничена "
                   "вставочной зоной (d ≤ 3); вопрос локализации не "
                   "решён, метрики — диагностика", pos=pos)
    # Граничная арифметика (TZ §9, v1.2): «≥2 из 4 доз: frac ≥ 0.5» —
    # доза-граница = ровно 2 из 4; при 16 доках frac ≥ 0.5 ⇔ ≥8/16.
    np_doses = [n for n in DOSES if an["np"][str(n)] >= 0.5]
    nl_doses = [n for n in DOSES if an["nl"][str(n)] >= 0.5]
    if len(np_doses) >= 2 and len(nl_doses) >= 2:
        v = "NOT_RESOLVED"
        tags["DOSE_MIXED"] = dict(np_doses=np_doses, nl_doses=nl_doses,
                                  note="смешанный дозовый режим (TZ §9, случай 2)")
    elif len(np_doses) >= 2:
        v = "NOT_LOCALIZED"
    elif len(nl_doses) >= 2:
        v = "LOCALIZED"
    else:
        v = "NOT_RESOLVED"
    # Теги (TZ §9)
    if an.get("below_resolution"):
        tags["BELOW_RESOLUTION"] = ("на всех 4 дозах max A_spec ≤ δ_global "
                                    "— ниже разрешения (not_testable, не "
                                    "refuted, как AT8_2 v3)")
    # WIDE_CI (решение r1-3): CI95 frac на дозе с точечным ≥ 0.5 содержит
    # 0.5 (an["ci"][i] — doc_bootstrap per доза: persist/localized =
    # (point, lo, hi, basic_lo, basic_hi)).
    for i, n in enumerate(DOSES):
        for key, name in (("np", "persist"), ("nl", "localized")):
            pt = an[key][str(n)]
            lo, hi = an["ci"][i][name][1], an["ci"][i][name][2]
            if pt >= 0.5 and lo <= 0.5 <= hi:
                tags["WIDE_CI"] = (f"CI95 frac_{name}(n={n}) "
                                   f"[{lo:.3f}, {hi:.3f}] содержит 0.5 при "
                                   "точечном ≥ 0.5 — verdict по точным "
                                   "оценкам (TZ §9/§10)")
    if an.get("far_bump_frac_localized") is not None and \
            an["far_bump_frac_localized"] > 0.25:
        tags["FAR_BUMP"] = (">25% локализованных доков несут тег (доля "
                            f"{an['far_bump_frac_localized']:.2f})")
    if an.get("xi_trend") == "increasing":
        tags["DOSE_TREND"] = "монотонный рост медианного ξ по дозам (диагностика)"
    return v, tags, dict(np_doses=np_doses, nl_doses=nl_doses,
                         np=an["np"], nl=an["nl"])


# ----------------------------- обменный тест (TZ §12.2, confirmatory №1) -----------------------------

PERM3 = list(__import__("itertools").permutations(range(3)))


def r2_pool_texts(tk):
    """Детерминированная реконструкция R2-пула (правила AT8_2b: ids512 no-bos,
    max 9-грамма ≤ 1, первые 4/домен в порядке пина). Текст каждого дока
    верифицируется text-hash'ем R2-store (cfg docs_sha256, 16 hex)."""
    pool = {}
    for d in DOMAIN_ORDER:
        pin = json.load(open(PINS[d]))
        passed = []
        for t in pin["texts"]:
            ids = tk(t, max_length=512, truncation=True,
                     add_special_tokens=False)["input_ids"]
            if len(ids) < 192:
                continue
            if max(Counter(_grams9(ids)).values() or [0]) <= 1:
                passed.append((t, ids))
        pool[d] = passed[:4]
    return pool


def _near(vals):
    """near = 90th pct |vals| по первым 16 позициям (AT8_2b verbatim)."""
    return float(np.percentile(np.abs(np.asarray(vals, dtype="float64")[:NEAR_NW]), 90))


def cross_store_gate(m, tk, torch, r2store):
    """TZ §12.2 (r7 #9): S_cross_store 14/14 на n16 ДО confirmatory.
    14 форвардов: L1 (loop n16) на R2-геометрии (max_length=512, no-bos,
    cut = T//2 из store). Гейт per док: bit-identity округлённых рядов ИЛИ
    max rel < 1e-6 (5 слоёв R2 × 3 ряда). 14/14 обязательно."""
    cfg = r2store["__config__"]
    r2pool = r2_pool_texts(tk)
    report = {}
    n_fwd = 0
    for d in DOMAIN_ORDER:
        for j, (t, ids) in enumerate(r2pool[d]):
            name = f"{d}_{j}"
            if name not in r2store:
                raise SystemExit(f"cross_store: {name} не в R2-store — стоп")
            if sha256_text(t)[:16] != cfg["docs_sha256"][name]:
                raise SystemExit(f"cross_store: {name} text-hash реконструкции "
                                 f"!= R2-store — стоп")
            T, cut = r2store[name]["T"], r2store[name]["cut"]
            if len(ids) != T or cut != T // 2:
                raise SystemExit(f"cross_store: {name} T/cut реконструкции "
                                 f"({len(ids)},{T//2}) != store ({T},{cut}) — стоп")
            seq = ids[:cut] + list(PHRASE_IDS) * 16 + ids[cut:]
            res = fwd(m, seq, torch, R2_LAYERS)
            n_fwd += 1
            ser = cond_series(res)
            stored = r2store[name]["n16"]["loop"]
            bit = 0
            maxrel = 0.0
            for L in R2_LAYERS:
                for obs in ("cos_raw", "cos_state", "norm_delta"):
                    f = np.asarray(ser[f"L{L}"][obs], dtype="float64")
                    s = np.asarray(stored[f"L{L}"][obs], dtype="float64")
                    if f.shape != s.shape:
                        raise SystemExit(f"cross_store: {name} L{L} {obs} "
                                         f"shape {f.shape} != {s.shape} — стоп")
                    if np.array_equal(f, s):
                        bit += 1
                    else:
                        maxrel = max(maxrel, float(np.max(
                            np.abs(f - s) / np.maximum(np.abs(s), 1e-9))))
            ok = bit == 15 or maxrel < 1e-6
            report[name] = dict(ok=ok, n_series_bit_identical=bit,
                                max_rel=round(maxrel, 9), n_fwd=n_fwd)
    n_ok = sum(1 for v in report.values() if v["ok"])
    if n_ok != 14:
        raise SystemExit(f"S_cross_store: {n_ok}/14 < 14/14 (r7 #9) — "
                         f"confirmatory запрещён; артефакт не интерпретируется "
                         f"(report={report})")
    return True, report


def exchange_test_3(store3, r2store, name_map, n_mc=20000, seed=SEED):
    """Confirmatory №1 (TZ §12.2): обменный sharp-null на независимой
    геометрии. Группа A = [L1_R2, fillerA_fresh, fillerB_fresh], группа B =
    [loop_fresh, fillerA_R2, fillerB_R2] (р7 #9: L1 из R2-стора в одну
    обменяемую группу со свежими fillers). REP — n16/cos_raw, E_phr —
    n2/norm_delta (AT8_2b verbatim: слой L23, near = p90|d∈[0,15]|, H=64).
    MC 20000 (seed 0), p = (1+count)/(MC+1). Исходы зафиксированы ДО прогона.
    Disk-only (ряды сторов; квантизация round 6 — не материальна, решение
    r1-10)."""
    L23 = "23"
    docs_exch = list(name_map)
    if len(docs_exch) != N_EXCH_DOCS_EXPECT:
        raise SystemExit(f"exchange: пересечение {len(docs_exch)} != "
                         f"{N_EXCH_DOCS_EXPECT} (факт 24.11) — стоп")

    def _arr(vals):
        return np.asarray(vals, dtype="float64")

    def post_r2(name, n, cond, obs):
        r2n = name_map[name]
        cell = r2store[r2n][f"n{n}"][cond]
        start = r2store[r2n]["cut"] + 9 * n
        arr = cell[f"L{L23}"][obs]
        return [arr[start + d] for d in range(R2_H)]

    def post_fresh(dn, n, cond, obs):
        cell = store3[dn]["series"][f"n{n}"][cond][f"L{L23}"]
        start = store3[dn]["cut"] + 9 * n
        arr = cell[obs]
        return [arr[start + d] for d in range(R2_H)]

    T36 = np.empty((len(docs_exch), 36))
    T9 = np.empty((len(docs_exch), 9))
    for di, dn in enumerate(docs_exch):
        A_ = [post_r2(dn, 16, "loop", "cos_raw"),
              post_fresh(dn, 16, "fillerA", "cos_raw"),
              post_fresh(dn, 16, "fillerB", "cos_raw")]
        B_ = [post_fresh(dn, 16, "loop", "cos_raw"),
              post_r2(dn, 16, "fillerA", "cos_raw"),
              post_r2(dn, 16, "fillerB", "cos_raw")]
        for i, pa in enumerate(PERM3):
            la, aa, ba = (_arr(x) for x in (A_[pa[0]], A_[pa[1]], A_[pa[2]]))
            for j, pb in enumerate(PERM3):
                lb, ab, bb = (_arr(x) for x in (B_[pb[0]], B_[pb[1]], B_[pb[2]]))
                T36[di, i * 6 + j] = (_near((la + lb - aa - ab) / 2.0)
                                      - _near((aa + ab - ba - bb) / 2.0))
        A2 = [post_r2(dn, 2, "loop", "norm_delta"),
              post_fresh(dn, 2, "fillerA", "norm_delta"),
              post_fresh(dn, 2, "fillerB", "norm_delta")]
        B2 = [post_fresh(dn, 2, "loop", "norm_delta"),
              post_r2(dn, 2, "fillerA", "norm_delta"),
              post_r2(dn, 2, "fillerB", "norm_delta")]
        for i in range(3):
            for j in range(3):
                T9[di, i * 3 + j] = _near(_arr(A2[i]) - _arr(B2[j]))
    obs36 = float(T36[:, 0].mean())
    obs9 = float(T9[:, 0].mean())
    rng = np.random.default_rng(seed)
    idx36 = rng.integers(0, 36, (n_mc, len(docs_exch)))
    null36 = T36[np.arange(len(docs_exch))[None, :], idx36].mean(1)
    assert null36.shape == (n_mc,)
    p_ge_rep = float((1 + (null36 >= obs36).sum()) / (n_mc + 1))
    idx9 = rng.integers(0, 9, (n_mc, len(docs_exch)))
    null9 = T9[np.arange(len(docs_exch))[None, :], idx9].mean(1)
    assert null9.shape == (n_mc,)
    p_le_phr = float((1 + (null9 <= obs9).sum()) / (n_mc + 1))
    pdoc36 = [float((1 + (T36[di] >= T36[di, 0]).sum()) / 37)
              for di in range(len(docs_exch))]
    pdoc9 = [float((1 + (T9[di] <= T9[di, 0]).sum()) / 10)
             for di in range(len(docs_exch))]
    n_pos = int((T36[:, 0] > 0).sum())
    sign_p = float(binom_sf(n_pos, len(docs_exch), 0.5))
    ok_rep = p_ge_rep <= 0.025
    ok_phr = p_le_phr <= 0.025
    if ok_rep and ok_phr:
        outcome = "CONFIRMED"
    elif ok_rep != ok_phr:
        outcome = "PARTIAL"
    else:
        outcome = "NOT_CONFIRMED"
    return dict(
        outcome=outcome,
        n_docs=len(docs_exch), docs=list(docs_exch), n_mc=n_mc, seed=seed,
        layer=L23,
        rep=dict(dose=16, obs="cos_raw", n_relabelings=36, T_obs=obs36,
                 p_ge=round(p_ge_rep, 7),
                 null_mean=round(float(null36.mean()), 6),
                 null_sd=round(float(null36.std()), 6),
                 null_max=round(float(null36.max()), 6),
                 per_doc_p_exact=[round(x, 4) for x in pdoc36],
                 per_doc_min_p=round(2 / 37, 4),
                 per_doc_sign=dict(n_pos=n_pos, n_docs=len(docs_exch),
                                   p_one_sided=round(sign_p, 6),
                                   note="r7 (#1): per-doc точный слой при "
                                        "α=0.05 недостижим по построению "
                                        "(min p = 2/37); per-doc слой — "
                                        "sign-test (P(знак>0)=1/2 под "
                                        "sharp-null)")),
        e_phr=dict(dose=2, obs="norm_delta", n_relabelings=9, T_obs=obs9,
                   p_le=round(p_le_phr, 7),
                   null_mean=round(float(null9.mean()), 6),
                   null_sd=round(float(null9.std()), 6),
                   null_min=round(float(null9.min()), 6),
                   null_max=round(float(null9.max()), 6),
                   per_doc_p_exact=[round(x, 2) for x in pdoc9],
                   per_doc_min_p=0.2),
        note=("r6 C1: confirmatory №1 — обменный sharp-null AT8_2b на новой "
              "геометрии (третья фраза-стимул в смысле «независимая "
              "реализация»: та же фраза, новая геометрия 256/bos + R2 512/"
              "no-bos); исходы зафиксированы ДО прогона (TZ §12.2); per-doc p "
              "— отчёт (min 2/37 / 2/10), исходы — агрегатные MC p; r7 #9: "
              "S_cross_store 14/14 ДО записи исхода"))


# ----------------------------- анализ (disk-only от стора) -----------------------------


def analyze_3(store3, r2store, cross_ok, cross_report, name_map, n_mc=20000):
    """Выводы машины at8_3-r2 из стора (disk-only): floor, статусы,
    frac, позитивный контроль, bootstrap, Q_sat/capture, I(n), обменный
    тест, вердикт. name_map: {a3_name: r2_name} — соответствие по ТЕКСТУ
    (имена-интерсекция неверна: R2/A3-пулы различаются — math_1, code_2/3,
    chat_2/3 под одинаковыми именами — разные тексты; факт 24.11: 9 доков).
    Возвращает (an, verdict, tags, detail, exch)."""
    docs = [d for d in store3 if d != "__config__"]
    if sorted(docs) != sorted(f[0] for f in FROZEN16):
        raise SystemExit(f"analyze: доки стора {sorted(docs)} != TZ §4 — стоп")
    obs_by_doc = {d: store3[d]["obs"] for d in docs}
    dmin, dglob = delta_min(obs_by_doc)

    # статусы per (док, доза)
    doc_dose = {}
    for d in docs:
        T, cut, D = store3[d]["T"], store3[d]["cut"], store3[d]["D"]
        doc_dose[d] = doc_dose_status(obs_by_doc[d], dmin, (T, cut, D))
    # per доза: frac + массивы для bootstrap
    status_arr, xi_arr = [], []
    np_pt, nl_pt = {}, {}
    for n in DOSES:
        row_s, row_x = [], []
        for d in docs:
            st = doc_dose[d][f"n{n}"]["status"]
            xi = doc_dose[d][f"n{n}"]["xi"]
            row_s.append(st)
            row_x.append(xi if xi is not None else np.nan)
        status_arr.append(row_s)
        xi_arr.append(row_x)
        np_pt[str(n)] = float(row_s.count("PERSISTENT") / len(docs))
        nl_pt[str(n)] = float(row_s.count("LOCALIZED") / len(docs))
    ci = doc_bootstrap(np.array(status_arr).T, np.array(xi_arr).T)

    # позитивный контроль (TZ v1.6 §8): S7a позиционный + S7b зона за хвостом
    s7a, s7b = pos_control(obs_by_doc, dmin)

    # BELOW_RESOLUTION (решение r1-4): все дозы, все слои
    below = True
    for n in DOSES:
        for L in LAYERS:
            mx = max(max(v[f"n{n}|L{L}"]["A_spec"])
                     for v in obs_by_doc.values())
            if mx > dglob[str(n)][str(L)]:
                below = False
                break
        if not below:
            break

    # FAR_BUMP (TZ §9): доля локализованных ДОКОВ (LOCALIZED на ≥1 дозе,
    # тег на ≥1 локализованной дозе)
    loc_docs = [d for d in docs
                if any(doc_dose[d][f"n{n}"]["status"] == "LOCALIZED"
                       for n in DOSES)]
    far_docs = [d for d in loc_docs
                if any(doc_dose[d][f"n{n}"]["far_bump"]
                       for n in DOSES
                       if doc_dose[d][f"n{n}"]["status"] == "LOCALIZED")]
    far_frac = (len(far_docs) / len(loc_docs)) if loc_docs else None

    # DOSE_TREND (решение r1-5): медианный ξ по дозам
    xi_med = [c["xi_median"]["point"] for c in ci]
    trend = "none"
    if all(x is not None and np.isfinite(x) for x in xi_med):
        if all(b > a for a, b in zip(xi_med, xi_med[1:])):
            trend = "increasing"
        elif all(b < a for a, b in zip(xi_med, xi_med[1:])):
            trend = "decreasing"

    # I(n) (решение r1-7): Σ CE луп-блока; медиана по докам
    Im = {}
    for n in DOSES:
        vals = []
        for d in docs:
            ce = store3[d]["series"][f"n{n}"]["loop"]["ce"]
            cut = store3[d]["cut"]
            vals.append(sum(ce[cut:cut + 9 * n]))
        Im[str(n)] = dict(median_docs=round(float(np.median(vals)), 4),
                         per_doc={d: round(v, 4)
                                  for d, v in zip(docs, vals)})

    # Q_sat / capture (TZ §9, вторично)
    qsat = {}
    for n in DOSES:
        n_sat, n_onspace, n_all = 0, 0, 0
        for d in docs:
            for L in LAYERS:
                cell = obs_by_doc[d][f"n{n}|L{L}"]
                D = len(cell["Q"]) - 1
                k = int(0.75 * D)
                qd = max(cell["Q"][D], 1e-9)
                qsat_val = (cell["Q"][D] - cell["Q"][k]) / qd
                cap_med = float(np.median(cell["capture"]))
                n_all += 1
                if cap_med >= CAPTURE_MIN:
                    n_onspace += 1
                    if qsat_val <= Q_SAT_MAX:
                        n_sat += 1
        qsat[str(n)] = dict(n_saturated=n_sat, n_capture_ge_half=n_onspace,
                            n_total=n_all,
                            frac_saturated=round(n_sat / n_all, 3),
                            note=("отчитано только при capture-медиане ≥ "
                                  f"{CAPTURE_MIN}; насыщение: Q_sat ≤ "
                                  f"{Q_SAT_MAX} (TZ §12)"))

    # A_max / d_peak per доза
    a_max = {}
    for n in DOSES:
        best = (-1.0, None)
        for d in docs:
            for L in LAYERS:
                cell = obs_by_doc[d][f"n{n}|L{L}"]
                i = int(np.argmax(cell["A_spec"]))
                if cell["A_spec"][i] > best[0]:
                    best = (cell["A_spec"][i], (d, L, i))
        a_max[str(n)] = dict(A_max=round(best[0], 6), d_peak=best[1])

    # обменный тест (TZ §12.2) — только при S_cross_store 14/14
    if cross_ok:
        exch = exchange_test_3(store3, r2store, name_map, n_mc=n_mc)
    else:
        exch = dict(outcome="NOT_RUN",
                    note="S_cross_store < 14/14 — confirmatory запрещён (r7 #9)")

    an = dict(
        n_docs=len(docs),
        n_domains=len({store3[d]["domain"] for d in docs}),
        pos_control=dict(s7a=s7a, s7b=s7b),
        np=np_pt, nl=nl_pt, ci=ci,
        below_resolution=below,
        far_bump_frac_localized=(round(far_frac, 4)
                                 if far_frac is not None else None),
        xi_trend=trend,
        doc_dose=doc_dose,
        delta_min=dmin, delta_global=dglob,
        Im=Im, qsat=qsat, a_max=a_max,
        exchange=exch)
    verdict, tags, detail = verdict_tree(an)
    return an, verdict, tags, detail, exch


# ----------------------------- синтетика (TZ §14.5: 8/8) -----------------------------


def _synth_ci(pt_p, pt_l, wide_n=None):
    """Синтетические CI: узкие по умолчанию; wide_n — индекс дозы, где CI
    localized содержит 0.5."""
    out = []
    for i in range(4):
        p_lo, p_hi = pt_p - 0.05, pt_p + 0.05
        l_lo, l_hi = pt_l - 0.05, pt_l + 0.05
        if wide_n == i:
            l_lo, l_hi = 0.44, 0.56
        out.append(dict(persist=(pt_p, p_lo, p_hi, 2 * pt_p - p_hi,
                                 2 * pt_p - p_lo),
                        localized=(pt_l, l_lo, l_hi, 2 * pt_l - l_hi,
                                   2 * pt_l - l_lo),
                        xi_median=dict(point=None, ci=None, basic=None)))
    return out


def test_synth():
    """TZ §14.5: 8 сценариев вердикт-машины (без модели; v1.6 — добавлен
    INSERTION_ONLY)."""
    ok = 0
    def run(name, an, expect_v, expect_tags=()):
        nonlocal ok
        v, tags, _ = verdict_tree(an)
        for t in expect_tags:
            assert t in tags, f"{name}: нет тега {t} (tags={tags})"
        assert v == expect_v, f"{name}: {v} != {expect_v}"
        ok += 1
        logline(f"synth {ok}/8: {name} → {v} tags={sorted(tags)}")

    base = dict(n_docs=16, n_domains=4,
                pos_control=dict(s7a=dict(ok=True, n_pass_docs=14),
                                 s7b=dict(ok=True, n_pass_docs=14)),
                below_resolution=False, far_bump_frac_localized=None,
                xi_trend="none", doc_dose={}, delta_min={}, delta_global={},
                Im={}, qsat={}, a_max={}, exchange=dict(outcome="NOT_RUN"))

    # 1. LOCALIZED
    an = dict(base, np={"2": 0.0, "4": 0.0, "8": 0.0, "16": 0.0},
              nl={"2": 0.75, "4": 0.75, "8": 0.75, "16": 0.75},
              ci=_synth_ci(0.0, 0.75))
    run("LOCALIZED", an, "LOCALIZED")
    # 2. PERSISTENT → NOT_LOCALIZED
    an = dict(base, np={"2": 0.75, "4": 0.75, "8": 0.75, "16": 0.75},
              nl={"2": 0.0, "4": 0.0, "8": 0.0, "16": 0.0},
              ci=_synth_ci(0.75, 0.0))
    run("PERSISTENT→NOT_LOCALIZED", an, "NOT_LOCALIZED")
    # 3. NO_RESPONSE → BELOW_RESOLUTION
    an = dict(base, np={str(n): 0.0 for n in DOSES},
              nl={str(n): 0.0 for n in DOSES},
              below_resolution=True, ci=_synth_ci(0.0, 0.0))
    run("NO_RESPONSE→BELOW_RESOLUTION", an, "NOT_RESOLVED",
        ("BELOW_RESOLUTION",))
    # 4. INSENSITIVE_CELL
    an = dict(base, pos_control=dict(s7a=dict(ok=False, n_pass_docs=2),
                                     s7b=dict(ok=False, n_pass_docs=2)),
              np={str(n): 0.75 for n in DOSES}, nl={str(n): 0.0 for n in DOSES},
              ci=_synth_ci(0.75, 0.0))
    run("INSENSITIVE_CELL", an, "INSENSITIVE_CELL")
    # 8. INSERTION_ONLY (v1.6): S7a passed, S7b fail
    an = dict(base, pos_control=dict(s7a=dict(ok=True, n_pass_docs=13),
                                     s7b=dict(ok=False, n_pass_docs=9)),
              np={str(n): 0.0 for n in DOSES},
              nl={str(n): 0.875 for n in DOSES}, ci=_synth_ci(0.0, 0.0))
    run("INSERTION_ONLY (S7a pass + S7b fail)", an, "INSERTION_ONLY")
    # 5. LAYER_INCONSISTENT → NOT_RESOLVED (без тегов)
    an = dict(base, np={str(n): 0.0 for n in DOSES},
              nl={str(n): 0.0 for n in DOSES}, ci=_synth_ci(0.0, 0.0))
    run("LAYER_INCONSISTENT→NOT_RESOLVED", an, "NOT_RESOLVED")
    # 6. DOSE_MIXED
    an = dict(base, np={"2": 0.75, "4": 0.75, "8": 0.0, "16": 0.0},
              nl={"2": 0.0, "4": 0.0, "8": 0.75, "16": 0.75},
              ci=_synth_ci(0.0, 0.0))
    run("DOSE_MIXED", an, "NOT_RESOLVED", ("DOSE_MIXED",))
    # 7. NOT_RESOLVED (граничная арифметика: 8/16 триггерит, 7/16 — нет)
    #    + WIDE_CI на n2
    an = dict(base, np={str(n): 0.0 for n in DOSES},
              nl={"2": 8 / 16, "4": 7 / 16, "8": 0.0, "16": 0.0},
              ci=_synth_ci(0.0, 0.0, wide_n=0))
    run("NOT_RESOLVED+WIDE_CI (8/16 vs 7/16)", an, "NOT_RESOLVED",
        ("WIDE_CI",))
    assert ok == 8, f"synth: {ok} != 8/8"
    logline("SYNTH_8_8_PASS")
    return True


# ----------------------------- гейты S1/S0/S9 -----------------------------


def s1_config(m):
    """TZ §11 S1: config-ассерты + layer_types всех 24 слоёв + full-набор
    {3,7,11,15,19,23} + tied weights."""
    c = m.config
    tc = getattr(c, "text_config", c)
    facts = dict(model_type=tc.model_type, num_hidden_layers=tc.num_hidden_layers,
                 hidden_size=tc.hidden_size, vocab_size=tc.vocab_size,
                 full_attention_interval=tc.full_attention_interval,
                 layer_types=list(tc.layer_types),
                 tie_word_embeddings=c.tie_word_embeddings)
    assert facts["model_type"] == "qwen3_5_text", f"S1: model_type {facts['model_type']}"
    assert facts["num_hidden_layers"] == 24, "S1: 24 слоя"
    assert facts["hidden_size"] == 1024, "S1: hidden 1024"
    assert facts["vocab_size"] == 248320, "S1: vocab 248320"
    assert facts["full_attention_interval"] == 4, "S1: interval 4"
    full = [i for i, t in enumerate(facts["layer_types"]) if t == "full_attention"]
    assert full == FULL_SET_EXPECT, f"S1: full-набор {full} != {FULL_SET_EXPECT}"
    for L, t in LAYER_TYPE_EXPECT.items():
        assert facts["layer_types"][L] == t, f"S1: слой {L} != {t}"
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr(), \
        "S1: tied weights нарушены"
    return facts


def build_exch_name_map(docs, r2store):
    """Соответствие A3-дока → R2-дока по ТЕКСТУ (verif: text-hash R2-store).
    Факт 24.11: 9 доков (имя-интерсекция 13 неверна — разные тексты под
    одинаковыми именами)."""
    cfg = r2store["__config__"]
    r2_by_text = {v: k for k, v in cfg["docs_sha256"].items()}
    nm = {}
    for doc in docs:
        h = sha256_text(doc["text"])[:16]
        if h in r2_by_text:
            nm[doc["name"]] = r2_by_text[h]
    return nm


def s0_gate(cells_e, cells_s, doc):
    """TZ §11 S0 (ТЗ v2): кроссчек eager/sdpa на 1 доке: max относ.
    разница A_spec (n16, все слои, все d) < 1e-5 → идём в sdpa.
    cells — 3 условия {(0,ctrl),(16,loop),(16,fillerA)} (A_spec по
    определению требует fillerA; A_null — вне S0: нужен fillerB, решение
    r1; TZ §14 «ctrl + loop n=16» — см. note)."""
    _T, cut, D = doc["T"], doc["cut"], doc["D"]

    def a_spec(cells):
        out = {}
        for L in LAYERS:
            hc = cells[(0, "ctrl")]["h"][L]
            hl = cells[(16, "loop")]["h"][L]
            hfa = cells[(16, "fillerA")]["h"][L]
            v = []
            for d in range(D + 1):
                ti = cut + 144 + d
                tc = cut + d
                nrmc = max(float(np.linalg.norm(hc[tc])), 1e-6)
                dhl = hl[ti] - hc[tc]
                dhfa = hfa[ti] - hc[tc]
                v.append(float(np.linalg.norm(dhl - dhfa)) / nrmc)
            out[L] = np.asarray(v, dtype="float64")
        return out

    e, s_ = a_spec(cells_e), a_spec(cells_s)
    worst = 0.0
    where = None
    for L in LAYERS:
        rel = np.abs(e[L] - s_[L]) / np.maximum(s_[L], 1e-9)
        i = int(np.argmax(rel))
        if float(rel[i]) > worst:
            worst, where = float(rel[i]), ("A_spec", L, i)
    ok = worst < 1e-5
    return ok, dict(ok=ok, max_rel=round(worst, 9), where=where,
                    threshold=1e-5,
                    note="TZ §11 S0; TZ §14 говорит «ctrl + loop n=16», но "
                         "A_spec по определению требует fillerA — 3 условия "
                         "(решение r1); eager-модель — отдельный load")


def s9_gate(m, ids, torch, layers, baseline):
    """TZ §11 S9: повторный ctrl-форвард d0 — bit-identical ИЛИ max rel
    diff < 1e-6 (по h всех слоёв и CE). baseline — исходный fwd-вывод
    (1 extra-форвард); None (resume: первый док не перемерялся) — 2
    свежих форварда друг против друга."""
    if baseline is None:
        baseline = fwd(m, ids, torch, layers)
    r1 = baseline
    r2 = fwd(m, ids, torch, layers)
    bit = True
    maxrel = 0.0
    for L in layers:
        a = r1["h"][L].astype("float64")
        b = r2["h"][L].astype("float64")
        if not np.array_equal(a, b):
            bit = False
        maxrel = max(maxrel, float(np.max(np.abs(a - b) /
                                          np.maximum(np.abs(b), 1e-9))))
    ca = np.asarray(r1["ce"], dtype="float64")
    cb = np.asarray(r2["ce"], dtype="float64")
    if not np.array_equal(ca, cb):
        bit = False
    maxrel = max(maxrel, float(np.max(np.abs(ca - cb) / np.maximum(cb, 1e-9))))
    ok = bit or maxrel < 1e-6
    return ok, dict(ok=ok, bit_identical=bit, max_rel=round(maxrel, 9),
                    threshold=1e-6)


# ----------------------------- store / claim / manifest -----------------------------


def store_fingerprint(mode, attn):
    import sys
    import torch
    import transformers
    return dict(revision=REVISION, mode=mode, attn=attn,
                model=MODEL, layers=LAYERS, seed=SEED,
                script_sha=sha256_file(os.path.abspath(__file__)),
                py=sys.version.split()[0], torch=torch.__version__,
                transformers=transformers.__version__,
                OMP=os.environ.get("OMP_NUM_THREADS", "?"),
                use_cache="False", grad_enabled="False",
                started_at=datetime.now(timezone.utc).isoformat())


def make_claim(verdict, tags, an, store_sha, manifest_sha, mode, wall_s,
               prev_claim=None, s0=None, s9=None, cross_report=None,
               machine_sub=None):
    """Claim (TZ §15): гейты, вердикт, ξ(n), A_max, d_peak, frac_* с CI,
    Q_sat, capture, слои, домены, store-sha. machine_sub — под-ревизия
    машины (AGENTS п.10), None — базовая. Provenance-поля (self-review
    27.11 F5/F6): analysis_script_sha — sha256 исполняемой машины;
    log_md5 — md5 лога (провенанс «лог == прогон» без доверия к копии)."""
    log_md5 = None
    if os.path.exists(LOG):
        h = hashlib.md5()
        with open(LOG, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        log_md5 = h.hexdigest()
    return dict(
        experiment="AT8_3 (T8.3 локализация + квази-интеграл)",
        tz="docs/AT8_3_TZ.md v1.6", machine=f"at8_3-{REVISION}",
        machine_revision=f"{REVISION}",
        machine_subrevision=machine_sub, mode=mode,
        verdict=verdict, tags=tags,
        gates=dict(s1="PASS",
                   s0=("PASS" if (s0 or {}).get("ok") else "N/A (full)"),
                   s2="PASS (store-полнота)", s3="PASS", s4="PASS",
                   s5="PASS", s6="PASS",
                   s7a=("PASS" if an["pos_control"]["s7a"]["ok"] else "FAIL"),
                   s7b=("PASS" if an["pos_control"]["s7b"]["ok"] else "FAIL"),
                   s8="PASS (fail-loud при сборке)",
                   s9=("PASS" if (s9 or {}).get("ok") else "N/A (full)"),
                   s_cross_store=(
                       "PASS 14/14" if cross_report is not None
                       and all(v["ok"] for v in cross_report.values())
                       else "FAIL/NOT_RUN")),
        layers=LAYERS, layer_types=dict(
            GDN=GDN_LAYERS, full=FULL_LAYERS),
        n_docs=an["n_docs"],
        domains=sorted({d.split("_")[0] for d in an["doc_dose"]}),
        np={n: an["np"][n] for n in an["np"]},
        nl={n: an["nl"][n] for n in an["nl"]},
        ci={str(i): an["ci"][i] for i in range(4)},
        pos_control=an["pos_control"],
        a_max=an["a_max"],
        qsat=an["qsat"],
        delta_global=an["delta_global"],
        Im=an["I"],
        exchange=an["exchange"],
        boundary_note=("LOCALIZED — необходимое условие, НЕ подтверждение "
                       "солитона (аддентум А7); NOT_LOCALIZED — "
                       "фальсификация солитона (TZ §1); teacher-forced "
                       "статика — НЕ тест динамики (TZ §6/§16)"),
        store_sha256=store_sha, manifest_sha256=manifest_sha,
        analysis_script_sha=sha256_file(os.path.abspath(__file__)),
        log_md5=log_md5,
        prev_claim=prev_claim,
        finished_at=datetime.now(timezone.utc).isoformat(),
        wall_s=round(wall_s, 1))


def write_manifest(docs, ftab_all, pool_report, r2_sha, attn, mode, store_sha=None):
    """TZ §15: sha входов (модель-config, пины, filler-таблица, rand-блок),
    script sha, seed, attn, docs_sha256; store >10MB → sha в манифесте +
    бэкап /data (правило AGENTS)."""
    pin_shas = {d: sha256_file(PINS[d]) for d in DOMAIN_ORDER}
    model_cfg_sha = sha256_file(os.path.join(MODEL, "config.json"))
    ftab_sha = sha256_text(json.dumps(ftab_all, sort_keys=True))
    assert sha256_text(json.dumps(RND)) == RND_SHA, "S4: rand-блок sha != TZ §12"
    man = dict(
        experiment="AT8_3", revision=REVISION, mode=mode,
        model=MODEL, model_config_sha256=model_cfg_sha, attn=attn,
        seed=SEED, script_sha=sha256_file(os.path.abspath(__file__)),
        pin_sha256=pin_shas, pool_fps={d: json.load(open(PINS[d]))["fp"]
                                       for d in DOMAIN_ORDER},
        pool_report=pool_report,
        filler_table_sha256=ftab_sha,
        rand_block_sha256=RND_SHA,
        r2_store_sha256=r2_sha,
        docs_sha256={d["name"]: d["sha"] for d in docs},
        phrase_ids=PHRASE_IDS,
        store_sha256=store_sha,
        created_at=datetime.now(timezone.utc).isoformat())
    _dump_json_atomic(man, MANIFEST)
    return man


def run_main(mode):
    import torch
    sys.modules["fla"] = None
    sys.modules["fla.ops"] = None
    torch.set_grad_enabled(False)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tr = init_trackio(t0, mode)
    status = "crash"
    try:
        logline(f"AT8_3 {mode}: старт (TZ v1.6, машина at8_3-{REVISION})")
        r2store = check_r2_store()
        logline(f"S6: R2-store sha OK ({R2_STORE_SHA[:16]}…)")

        tk = AutoTokenizer.from_pretrained(MODEL)
        # S4: phrase-token-check
        pcheck = tk(PHRASE, add_special_tokens=False)["input_ids"]
        assert pcheck == list(PHRASE_IDS), f"S4: phrase mismatch {pcheck}"
        logline(f"S4: phrase-token-check PASS {PHRASE_IDS}")
        assert sha256_text(json.dumps(RND)) == RND_SHA, \
            "S4: rand-блок sha != TZ §12 (0dae5659…)"
        logline(f"S4: rand-блок sha OK ({RND_SHA[:16]}…)")

        docs_all, pool_report = load_pool(tk)
        tstage(tr, t0, "pool")
        logline(f"S3: пул 16/16 (S_base-отчёт: {sum(1 for r in pool_report if r['decision'] == 'pass')} pass / "
                f"{sum(1 for r in pool_report if r['decision'] == 'reject')} reject)")

        # name-mapping для обменного теста (по тексту, S4-verif внутри)
        name_map = build_exch_name_map(docs_all, r2store)
        if len(name_map) != N_EXCH_DOCS_EXPECT:
            raise SystemExit(f"exch name-map: {len(name_map)} != "
                             f"{N_EXCH_DOCS_EXPECT} — стоп")
        logline(f"exchange: name-map (по тексту) {len(name_map)} доков: "
                f"{sorted(name_map)}")

        if mode == "smoke":
            docs = [d for d in docs_all if d["name"] in ("wiki_0", "math_0")]
            assert len(docs) == 2
        else:
            docs = docs_all
        n_docs = len(docs)
        logline(f"docs: {n_docs} ({mode})")

        m = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float32, attn_implementation="sdpa").eval()
        attn_impl = getattr(m.config, "_attn_implementation", "unknown")
        s1 = s1_config(m)
        logline(f"S1: PASS (model_type={s1['model_type']}, full={FULL_SET_EXPECT}, "
                f"tied weights OK; attn_impl={attn_impl}, fla=None)")
        tstage(tr, t0, "model_load")

        # fillers + seqs (filler_map — по ВСЕМ 16 докам: cross-doc в домене
        # требует 4 дока на домен; seqs — только на выбранных)
        fmap, src = filler_map(docs_all)
        seqs = {}
        ftab_all = {}
        for doc in docs:
            out, ftab = cond_seqs(doc, fmap, src)
            seqs[doc["name"]] = out
            ftab_all[doc["name"]] = ftab
        logline("S8/S4: seqs собраны (fail-loud: суффикс, multiset, 9g ≤ 2, A≠B≠loop)")

        n_fwd = 0
        store = dict(__config__=store_fingerprint(mode, attn_impl))
        store["__config__"]["n_docs"] = n_docs
        store["__config__"]["filler_map"] = fmap
        store["__config__"]["exch_name_map"] = name_map
        store["__config__"]["pool_fps"] = {
            d: json.load(open(PINS[d]))["fp"] for d in DOMAIN_ORDER}

        # S2 (TZ §11): resume по config-fingerprint; чужой store → STOP
        resume = {}
        cfg_fp = store["__config__"]
        if mode == "full" and os.path.exists(STORE):
            prev_store = json.load(open(STORE))
            pcfg = prev_store.get("__config__", {})
            same = (pcfg.get("script_sha") == cfg_fp["script_sha"]
                    and pcfg.get("seed") == SEED
                    and pcfg.get("attn") == cfg_fp["attn"]
                    and pcfg.get("model") == MODEL
                    and pcfg.get("revision") == REVISION
                    and pcfg.get("mode") == "full"
                    and pcfg.get("pool_fps") == cfg_fp["pool_fps"])
            if not same:
                raise SystemExit("S2: существует store с ЧУЖОЙ конфигурацией "
                                 "(script/attn/seed/fps) — STOP (TZ §11)")
            resume = {k: v for k, v in prev_store.items()
                      if k != "__config__"}
            logline(f"S2: resume — {len(resume)} доков уже в сторе")
            for dn, dstore in resume.items():
                _check_doc_complete(dstore, dn)
        fail_cause = []

        first_ctrl = None
        s0_cells = None
        # основной цикл форвардов
        for di, doc in enumerate(docs):
            name = doc["name"]
            if name in resume:
                store[name] = resume[name]
                logline(f"forwards: док {di + 1}/{n_docs} ({name}) — resume "
                        f"(n_fwd={n_fwd})")
                continue
            cells = {}
            for (n, cond), seq in seqs[name].items():
                cells[(n, cond)] = fwd(m, seq, torch, LAYERS)
                n_fwd += 1
            if first_ctrl is None:
                first_ctrl = cells[(0, "ctrl")]
            if mode == "smoke" and di == 0:
                s0_cells = {c: cells[c] for c in ((0, "ctrl"), (16, "loop"),
                                                   (16, "fillerA"))}
            obs, basis = observables_doc(doc, cells)
            ser = {}
            for n2 in DOSES:
                conds = ("loop", "fillerA", "fillerB") + \
                    (("rand",) if n2 == 16 else ())
                ser[f"n{n2}"] = {c: cond_series_full(cells[(n2, c)], LAYERS)
                                 for c in conds}
            ser["ctrl"] = cond_series_full(cells[(0, "ctrl")], LAYERS)
            for key, cell in obs.items():
                for f in ("A_spec", "A_null", "A_ins", "A_rand", "q", "Q",
                          "capture"):
                    a = cell[f]
                    if a is not None and not np.all(np.isfinite(a)):
                        fail_cause.append(f"S5: NaN/inf {name}/{key}.{f}")
            store[name] = dict(
                T=doc["T"], cut=doc["cut"], D=doc["D"], domain=doc["domain"],
                sha=doc["sha"], pin_idx=doc["pin_idx"],
                obs=obs,
                basis={str(L): basis[L].tolist() for L in LAYERS},
                series=ser)
            if di % 4 == 0:
                logline(f"forwards: док {di + 1}/{n_docs} ({name}), n_fwd={n_fwd}, "
                        f"wall={time.time() - t0:.0f}s")
        if fail_cause:
            raise SystemExit("S5: finite-гейт FAIL: " + "; ".join(fail_cause[:5]))
        tstage(tr, t0, "forwards")
        logline(f"forwards: {n_fwd} фд, wall={time.time() - t0:.0f}s")

        # S9 (TZ §11): повторный ctrl-форвард d0 (1 extra-fwd против baseline)
        s9_ok, s9_rep = s9_gate(m, seqs[docs[0]["name"]][(0, "ctrl")],
                                torch, LAYERS, first_ctrl)
        n_fwd += 2 if first_ctrl is None else 1
        logline(f"S9: {'PASS' if s9_ok else 'FAIL'} "
                f"(bit={s9_rep['bit_identical']}, max_rel={s9_rep['max_rel']})")
        if not s9_ok:
            raise SystemExit(f"S9: стоп (max_rel={s9_rep['max_rel']} ≥ 1e-6)")
        tstage(tr, t0, "s9")

        # S0 (smoke): eager-модель, 3 условия (ctrl, loop, fillerA) n16;
        # sdpa-сторона — переиспользование main-cells (решение r1)
        s0_ok, s0_rep = None, None
        if mode == "smoke":
            m_e = AutoModelForCausalLM.from_pretrained(
                MODEL, dtype=torch.float32, attn_implementation="eager").eval()
            doc0 = docs[0]
            cells_e = {c: fwd(m_e, seqs[doc0["name"]][c], torch, LAYERS)
                       for c in s0_cells}
            n_fwd += 3
            s0_ok, s0_rep = s0_gate(cells_e, s0_cells, doc0)
            logline(f"S0: {'PASS' if s0_ok else 'FAIL'} "
                    f"(max_rel={s0_rep['max_rel']}, where={s0_rep['where']})")
            if not s0_ok:
                raise SystemExit(f"S0: STOP — eager/sdpa расхождение "
                                 f"{s0_rep['max_rel']} ≥ 1e-5 (TZ §11)")
            tstage(tr, t0, "s0")

        # S_cross_store 14/14 ДО confirmatory (r7 #9) — только full
        cross_ok, cross_rep = None, {}
        if mode == "full":
            cross_ok, cross_rep = cross_store_gate(m, tk, torch, r2store)
            n_fwd += 14
            logline(f"S_cross_store: PASS 14/14 (р7 #9), n_fwd={n_fwd}")
            tstage(tr, t0, "cross_store")
        else:
            cross_ok = False  # смок: confirmatory не записывается
            cross_rep = dict(note="smoke: confirmatory — только full-прогон")

        store["__config__"]["n_fwd_total"] = n_fwd
        store["__config__"]["cross_store_ok"] = bool(cross_ok)
        store["__config__"]["cross_store_report"] = cross_rep
        store["__config__"]["s0"] = s0_rep
        store["__config__"]["s9"] = s9_rep

        if mode == "smoke":
            # смоук-критерии TZ §14
            smoke = dict(marker=None, criteria={}, s0=s0_rep, s9=s9_rep,
                         n_fwd=n_fwd, machine=f"at8_3-{REVISION}",
                         revision=REVISION)
            c1 = {}
            # D_A3-1: TZ §14-якорь «ctrl CE ∈ [2.0, 4.0] (R2 ~3.2)» —
            # wiki-калиброван: R2-математика — 0.68/1.38, весь math-домен
            # 0.46–1.63 (4/4 дока) — якорь недостижим для любого math-дока
            # (модель предсказывает шаблонные формулы; медиана CE 0.03–0.77).
            # Движок верифицирован bit-exact-пересчётом (см. smoke-факты).
            # Domain-якоря: math — [0.3, 2.0] (R2-math 0.68/1.38 ± запас),
            # filler math — ≥ 0.8 (филлер = чужой math-текст того же порядка).
            CE_RANGE = {"wiki": (2.0, 4.0), "math": (0.3, 2.0),
                        "code": (2.0, 4.0), "chat": (2.0, 4.0)}
            FILLER_MIN = {"wiki": 2.0, "math": 0.8, "code": 2.0, "chat": 2.0}
            for doc in docs:
                name = doc["name"]
                dom = doc["domain"]
                lo, hi = CE_RANGE[dom]
                ce_ctrl = np.mean(store[name]["series"]["ctrl"]["ce"])
                I16 = sum(store[name]["series"]["n16"]["loop"]["ce"][
                    doc["cut"]:doc["cut"] + 144]) / 144
                fa16 = sum(store[name]["series"]["n16"]["fillerA"]["ce"][
                    doc["cut"]:doc["cut"] + 144]) / 144
                fb16 = sum(store[name]["series"]["n16"]["fillerB"]["ce"][
                    doc["cut"]:doc["cut"] + 144]) / 144
                c1[name] = dict(ctrl_ce=round(float(ce_ctrl), 4),
                                loop_block_ce_n16=round(float(I16), 4),
                                fillerA_block_ce_n16=round(float(fa16), 4),
                                fillerB_block_ce_n16=round(float(fb16), 4),
                                ce_range=(lo, hi),
                                ok=(lo <= float(ce_ctrl) <= hi
                                    and float(I16) < 1.0
                                    and float(fa16) >= FILLER_MIN[dom]
                                    and float(fb16) >= FILLER_MIN[dom]))
            smoke["deviation_D_A3_1"] = ("TZ §14 ctrl-якорь [2.0, 4.0] — "
                                          "wiki-калиброван; math-домен "
                                          "0.46–1.63 (4/4) и R2-math 0.68/1.38 — "
                                          "недостижим; domain-якоря math "
                                          "[0.3, 2.0] / filler ≥ 0.8; движок — "
                                          "bit-exact-пересчёт (см. facts)")
            smoke["ce_verify"] = "bit-exact с независимым пересчётом " \
                "(wiki_0 3.0545 / math_0 0.4576, 24.11)"
            smoke["criteria"]["ce_anchors"] = c1
            # позитивный контроль (слабый, 2 дока, ≥2 слоя; v1.6 — позиционный)
            obs2 = {d["name"]: store[d["name"]]["obs"] for d in docs}
            dmin_s, _ = delta_min(obs2)
            pc = {}
            ok2 = True
            for name, v in obs2.items():
                okl = {}
                for L in LAYERS:
                    cell = v[f"n16|L{L}"]
                    d_hi = min(POS_D_MAX, len(cell["A_rand"]) - 1)
                    okl[str(L)] = any(
                        cell["A_rand"][d] > dmin_s["16"][str(L)][d]
                        for d in range(d_hi + 1))
                pc[name] = okl
                if sum(okl.values()) < 2:
                    ok2 = False
            smoke["criteria"]["pos_control_weak"] = pc
            smoke["pos_control_weak_ok"] = ok2
            smoke["synth"] = test_synth()
            smoke["criteria"]["s8_s5"] = "PASS (fail-loud; S5 — выше)"
            smoke_ok = (all(v["ok"] for v in c1.values())
                        and ok2 and s0_ok and s9_ok and smoke["synth"])
            smoke["marker"] = "SMOKE_PASS" if smoke_ok else "SMOKE_FAIL"
            smoke["wall_s"] = round(time.time() - t0, 1)
            _dump_json_atomic(smoke, SMOKE_FILE)
            logline(f"SMOKE: {smoke['marker']} → {SMOKE_FILE}")
            finish_trackio(tr, t0, "ok" if smoke_ok else "smoke_fail")
            status = "ok" if smoke_ok else "smoke_fail"
            return

        # full: анализ + claim
        tstage(tr, t0, "pca_analysis")
        store_tmp = os.path.join(ROOT, "results", "AT8", ".AT8_3_store.tmp.json")
        _dump_json_atomic(store, store_tmp)
        os.replace(store_tmp, STORE)
        store_sha = sha256_file(STORE)
        if os.path.getsize(STORE) > 10 * 1024 * 1024:
            # AGENTS: >10MB — gitignored (уже в .gitignore) + бэкап /data +
            # sha в манифесте
            bdir = "/data/prism_backups/at8_3"
            os.makedirs(bdir, exist_ok=True)
            shutil.copy2(STORE, os.path.join(bdir, "AT8_3_LOCALIZATION_store.json"))
            logline(f"store {os.path.getsize(STORE) // (1024 * 1024)}MB > 10MB — "
                    f"бэкап → {bdir}, sha в манифесте")
        _man = write_manifest(docs_all, ftab_all, pool_report, R2_STORE_SHA,
                             attn_impl, mode, store_sha)
        man_sha = sha256_file(MANIFEST)

        an, verdict, tags, detail, exch = analyze_3(
            store, r2store, bool(cross_ok), cross_rep, name_map)
        claim = make_claim(verdict, tags, an, store_sha, man_sha, mode,
                           time.time() - t0, s0=s0_rep, s9=s9_rep,
                           cross_report=cross_rep)
        _dump_json_atomic(claim, CLAIM)
        logline(f"VERDICT: {verdict} (tags={sorted(tags)})")
        logline(f"exchange (confirmatory №1): {exch.get('outcome')}")
        logline(f"claim → {CLAIM} (sha {sha256_file(CLAIM)[:16]}…); store {store_sha[:16]}…")
        finish_trackio(tr, t0, "ok")
        status = "ok"
    finally:
        if status != "ok":
            logline(f"CRASH: {status}")
            finish_trackio(tr, t0, "crash")


def _check_doc_complete(dstore, dn):
    """TZ §11 S2: полнота ключей стора дока: 14 condition-ячеек
    (ctrl, loop×4, fillerA×4, fillerB×4, rand n16)."""
    ser = dstore.get("series", {})
    assert "ctrl" in ser, f"S2: {dn}: нет ctrl"
    for n in DOSES:
        for c in ("loop", "fillerA", "fillerB"):
            assert c in ser.get(f"n{n}", {}), f"S2: {dn}: нет n{n} {c}"
    assert "rand" in ser.get("n16", {}), f"S2: {dn}: нет rand n16"


def cond_series_full(res, layers):
    """cond_series (R2 verbatim) + ce — формат стора AT8_3."""
    return {"ce": res["ce"], **{f"L{L}": cond_series(res)[f"L{L}"]
                                for L in layers}}


def reanalysis_main():
    """--reanalysis: disk-only store → verdict + claim (машина at8_3-r2,
    TZ v1.6)."""
    t0 = time.time()
    store3 = json.load(open(STORE))
    cfg = store3["__config__"]
    r2store = check_r2_store()
    if not cfg.get("cross_store_ok"):
        raise SystemExit("reanalysis: S_cross_store < 14/14 в сторе — "
                         "confirmatory запрещён (r7 #9)")
    prev = None
    if os.path.exists(CLAIM):
        prev = sha256_file(CLAIM)
        # под-ревизия машины (AGENTS п.10): предыдущий claim сохраняем под
        # именем из ЕГО machine_subrevision (без перезаписи: r1 уже в .r1.json)
        base = os.path.splitext(CLAIM)[0]
        prev_sub = json.load(open(CLAIM)).get("machine_subrevision") or "r1"
        prev_label = str(prev_sub).split()[0]
        keep = base + f".{prev_label}.json"
        if not os.path.exists(keep):
            os.replace(CLAIM, keep)
            logline(f"claim {prev_label} сохранён как {keep}")
    an, verdict, tags, _detail, exch = analyze_3(
        store3, r2store, True, cfg["cross_store_report"],
        cfg["exch_name_map"])
    store_sha = sha256_file(STORE)
    man_sha = sha256_file(MANIFEST)
    claim = make_claim(verdict, tags, an, store_sha, man_sha, "reanalysis",
                       time.time() - t0, prev_claim=prev,
                       s0=cfg.get("s0"), s9=cfg.get("s9"),
                       cross_report=cfg["cross_store_report"],
                       machine_sub="r2.0 (TZ v1.6: S7a позиционный + S7b "
                                   "зона за хвостом; вердикт INSERTION_ONLY; "
                                   "правило решения изменено — новая ревизия "
                                   "машины, вердикт r1 INSENSITIVE_CELL "
                                   "остаётся опубликованным по правилам v1.5)")
    _dump_json_atomic(claim, CLAIM)
    logline(f"REANALYSIS: {verdict} (tags={sorted(tags)}), exchange="
            f"{exch.get('outcome')}, prev_claim={str(prev)[:16]}…")
    logline(f"claim → {CLAIM} (sha {sha256_file(CLAIM)[:16]}…)")


# ----------------------------- r3 (TZ r3-дифф r3.2, машина at8_3-r3) -----------------------------
# docs/dynamic/TZ_AT8_3_r3.md (архитектор, 27.11; r3.2 — после внешнего ревью r1
# (TZ_AT8_3_r3_AT8_4_REVIEW.md) и независимого ревью r2 (AT8_3_AT8_4_REVIEW_INDEP_r2.md),
# ответы — AT8_3_R3_TZ_REVIEW_ANSWERS.md + AT8_3_AT8_4_REVIEW_INDEP_r2_ANSWERS.md):
# калиброванное правило
# решения — window-max пол θ(n,L;W) = p95 по 16 докам от S_null ТОЙ ЖЕ дозы
# (та же агрегация, тот же канал), парный тест по докам k = #{x: S_c > S_null}
# (сырой k≥13, эффективный под Holm-16 k≥15), Holm
# внутри семейства. r3.2 (INDEP r2 A1–A3): INSTRUMENT_DEFECT — только при
# реверсе (k≤3) в ≥2 слоях (семейный FPR ≈ 0.26 %, публикуется в claim);
# семья B = только W1 (16 гипотез, Holm-16) — W2 вне вердикта (S7b — проваленный
# позитивный контроль в этом окне), публикуется report-only; S-cal-in-sample —
# ≤ 4/64 на (дозу, окно) + число тайов у пола (ровно 4/64 — тождество только без
# тайов). S-split — публикуемая
# диагностика с замороженными половинами (не гейт). 0 форвардов, disk-only. Вердикты:
# CONTENT_SIG_HIDDEN / NO_CONTENT_SIG_HIDDEN (только канал «норма
# возмущения h»), INSENSITIVE_CELL (S7 провал), INSTRUMENT_DEFECT (реверс в ≥2
# слоях семейства A). Отклонение от ТЗ §8 (решение пользователя 27.11): машина —
# в этом файле (не AT8_3_r3_analysis.py), claim — в основном claim-файле
# (не _r3.json), провенанс — в claim.
R3_STORE_SHA = "0c9e73099d74d927f374498ef985f952a4e6f990748dfab4e1c5686ec5c55823"
R3_W1 = (0, 31)     # TZ §3.2: вставочная зона (эталон); assert min(D) ≥ 31
R3_W2 = (4, 31)     # TZ §3.2: за хвостом блока
R3_W3 = (32, 127)   # TZ §3.2: диагностический (D_x ≥ 97 у всех 16 доков)
R3_K_PASS = 13      # TZ §3.6: сырой порог k ≥ 13 (p = 0.0213 при α = 0.05);
                    # эффективный порог семьи B под Holm-16 (только W1, r3.2): k ≥ 15
R3_K_DEFECT = 3     # TZ §3.6: k ≤ 3 — реверс (двусторонний p(3|16) = 0.02127)
R3_DEFECT_MIN = 2   # TZ §3.8 r3.2 (INDEP r2 A1): дефект — только при реверсе в ≥2
                    # слоях (семейный FPR = P(≥2 из 4) ≈ 0.26 %)
R3_S7_MIN = 3       # TZ §3.8: ≥3 из 4 слоёв
R3_CAL_MAX = 4      # TZ §4.1 r3.2 (INDEP r2 A3): ≤ 4/64 на (дозу, окно) — S-cal-in-sample
                    # (ровно 4/64 — тождество только без тайов → тайы публикуются)
R3_ALPHA = 0.05     # TZ §3.7
# TZ §4.2 r3.1: S-split — половины заморожены (публикуемая диагностика, НЕ гейт)
R3_SPLIT_A = [f"wiki_{i}" for i in range(4)] + [f"code_{i}" for i in range(4)]
R3_SPLIT_B = [f"math_{i}" for i in range(4)] + [f"chat_{i}" for i in range(4)]
# TZ §5 (пре-рег, раскрыто): числа, которые обязан воспроизвести первый
# прогон — иначе STOP (TZ §10), не «поправить правило».
R3_EXPECTED = dict(
    familyA={6: 12, 11: 14, 18: 16, 23: 16},   # S7: L6/L11/L18/L23
    s7b={6: 10, 11: 9, 18: 8, 23: 12},          # S7b (W2, диагностический)
    cells_n16={"A_null|W1": 4, "A_null|W2": 4, "A_rand|W1": 30,
               "A_rand|W2": 14, "A_spec|W1": 7, "A_spec|W2": 5,
               "A_ins|W1": 19},
    pair_spec_W1={6: 11, 11: 11, 18: 6, 23: 5},  # A_spec > A_null, W1
    split={"A->B|W1": 52, "A->B|W2": 24, "B->A|W1": 2, "B->A|W2": 6},
    # TZ §4.2/§5 r3.1: S-split пре-расчёт (128 клеток: 4 дозы × 4 слоя × 8 доков)
    familyB_sig=0,      # ни одной k≥13 в B
    familyB_max_k=11,   # max k среди 32 гипотез B (n16|L6|W1); min = 4
    familyB_min_k=4)    # нет k ≤ 3 ⇒ PAIRED_REVERSAL пусто


def r3_binom_two_p(k, n=16):
    """Точный двусторонний биномиальный p для k из n при p=0.5
    (2×min-хвост; при p=0.5 совпадает с методом упорядочения вероятностей,
    TZ §3.6)."""
    from math import comb
    return min(2.0 * sum(comb(n, x) for x in range(0, min(k, n - k) + 1))
               / 2.0 ** n, 1.0)


def r3_holm(ps):
    """Holm–Bonferroni: возвращает скорректированные p (TZ §3.7)."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    corr = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order, start=1):
        running = max(running, (m - rank + 1) * ps[i])
        corr[i] = min(running, 1.0)
    return corr


def r3_smax(doc, n, L, key, lo, hi):
    """TZ §3.3: S_c(x, L; W) = max_{d∈W} A_c(x, d) — один скаляр на
    (док, слой, условие, окно). hi обрезается по длине ряда (D_x)."""
    a = doc["obs"][f"n{n}|L{L}"][key]
    d_hi = min(hi, len(a) - 1)
    if d_hi < lo:
        return None
    return float(max(a[lo:d_hi + 1]))


def r3_rule(store3, doc_names=None):
    """TZ r3 §3 (r3.1): окна, пол по дозе θ(n,L;W), клетки, парные тесты,
    семейства A/B, A_ins, S-split (замороженные половины, диагностика).
    Только вычисления — вердикт в reanalysis_r3_main."""
    docs = doc_names or [d for d in store3 if d != "__config__"]
    n_docs = len(docs)
    if doc_names is None and min(store3[d]["D"] for d in docs) < 31:
        raise SystemExit("r3 STOP (TZ §3.2 r3.1): min(D) < 31 — док с "
                         "D_x < hi исключается из окна, а не усекается")
    out = dict(n_docs=n_docs,
               windows=dict(W1=list(R3_W1), W2=list(R3_W2),
                            W3=list(R3_W3)))
    # пол θ(n, L; W) = p95 по 16 докам, тот же n, то же окно (TZ §3.4 r3.1)
    floors = {}
    for n in DOSES:
        for W, (lo, hi) in (("W1", R3_W1), ("W2", R3_W2), ("W3", R3_W3)):
            fl = {}
            for L in LAYERS:
                vals = np.array([r3_smax(store3[d], n, L, "A_null", lo, hi)
                                 for d in docs], dtype="float64")
                fl[L] = float(np.percentile(vals, 95))
            floors.setdefault(str(n), {})[W] = {str(L): fl[L] for L in LAYERS}
    out["floors"] = floors
    # клетки (TZ §3.5 r3.1): S_c(x,L;n,W) > θ(n,L;W); A_rand — только n16
    cells = {}
    for key in ["A_null", "A_rand", "A_spec", "A_ins"]:
        for n in DOSES:
            if key == "A_rand" and n != 16:
                continue
            for W, (lo, hi) in (("W1", R3_W1), ("W2", R3_W2), ("W3", R3_W3)):
                c = 0
                for d in docs:
                    for L in LAYERS:
                        s = r3_smax(store3[d], n, L, key, lo, hi)
                        if s is not None and s > floors[str(n)][W][str(L)]:
                            c += 1
                cells[f"{key}|n{n}|{W}"] = c
    out["cells"] = cells
    # парный тест (TZ §3.6): k = #{x: S_c(x,L;W) > S_null(x,L;W)}
    def _paired(key, n, W):
        lo, hi = W
        per_layer = {}
        for L in LAYERS:
            k = 0
            for d in docs:
                s_c = r3_smax(store3[d], n, L, key, lo, hi)
                s_n = r3_smax(store3[d], n, L, "A_null", lo, hi)
                if s_c is not None and s_n is not None and s_c > s_n:
                    k += 1
            per_layer[str(L)] = dict(k=k, p=r3_binom_two_p(k, n_docs))
        return per_layer

    familyA = _paired("A_rand", 16, R3_W1)          # TZ §3.8 (S7)
    familyA_w2 = _paired("A_rand", 16, R3_W2)       # TZ §3.8 (S7b, diag)
    out["familyA"] = familyA
    out["familyA_w2"] = familyA_w2
    out["pair_spec_W1"] = _paired("A_spec", 16, R3_W1)
    # семейство B (TZ §3.7 r3.2): 4 дозы × 4 слоя × W1 (16 гипотез, Holm-16).
    # INDEP r2 A2: W2 вне вердикта — позитивный контроль S7b провален именно в
    # этом окне (положительный результат в W2 публиковался бы как сигнал в
    # неподтверждённом окне); W2 публикуется report-only диагностикой.
    def _pair_k(n, L, lo, hi):
        return sum(1 for d in docs
                   if r3_smax(store3[d], n, L, "A_spec", lo, hi) is not None
                   and r3_smax(store3[d], n, L, "A_null", lo, hi) is not None
                   and r3_smax(store3[d], n, L, "A_spec", lo, hi)
                   > r3_smax(store3[d], n, L, "A_null", lo, hi))

    hyps = []
    for n in DOSES:
        for L in LAYERS:
            k = _pair_k(n, L, *R3_W1)
            hyps.append(dict(id=f"n{n}|L{L}|W1", n=n, layer=L,
                             window="W1", k=k, p=r3_binom_two_p(k, n_docs)))
    holm = r3_holm([h["p"] for h in hyps])
    for h, hp in zip(hyps, holm):
        h["holm_p"] = hp
    out["familyB"] = hyps
    w2 = []
    for n in DOSES:
        for L in LAYERS:
            k = _pair_k(n, L, *R3_W2)
            w2.append(dict(id=f"n{n}|L{L}|W2", k=k,
                           p=r3_binom_two_p(k, n_docs),
                           note=("positive_control_in_window: FAIL (S7b) — "
                                 "report only, вне вердикта (INDEP r2 A2)")))
    out["familyB_w2_report"] = w2
    # INDEP r2 A3: тайы у пола (значение == θ) — публикуются; «ровно 4/64» —
    # тождество только при отсутствии тайов.
    out["s_cal_ties"] = sum(
        sum(1 for d in docs
            if r3_smax(store3[d], n, L, "A_null", lo, hi)
            == floors[str(n)][W][str(L)])
        for n in DOSES for W, (lo, hi) in (("W1", R3_W1), ("W2", R3_W2))
        for L in LAYERS)
    # A_ins описательное (TZ §3.10): доли прошедших клеток по (доза × окно),
    # пол по дозе (из floors)
    a_ins = {}
    for n in DOSES:
        for W, (lo, hi) in (("W1", R3_W1), ("W2", R3_W2), ("W3", R3_W3)):
            c = sum(1 for d in docs for L in LAYERS
                    if r3_smax(store3[d], n, L, "A_ins", lo, hi) is not None
                    and r3_smax(store3[d], n, L, "A_ins", lo, hi)
                    > floors[str(n)][W][str(L)])
            a_ins[f"n{n}|{W}"] = dict(cells=c, out_of=4 * n_docs,
                                      floor_n=f"n{n} (свой пол по дозе)")
    out["a_ins"] = a_ins
    # S-split (TZ §4.2 r3.1): половины заморожены, на каждую дозу, 128 клеток;
    # публикуемая диагностика (НЕ гейт). Смоук-режим (подмножество доков):
    # половины = половинки подмножества (только код-путь).
    if doc_names is None:
        halves = (("A->B", R3_SPLIT_A, R3_SPLIT_B),
                  ("B->A", R3_SPLIT_B, R3_SPLIT_A))
    else:
        halves = (("A->B", docs[:n_docs // 2], docs[n_docs // 2:]),
                  ("B->A", docs[n_docs // 2:], docs[:n_docs // 2]))
    split = {}
    for lab, tr, te in halves:
        for W, (lo, hi) in (("W1", R3_W1), ("W2", R3_W2)):
            cnt = 0
            for n in DOSES:
                for L in LAYERS:
                    th = float(np.percentile(
                        [r3_smax(store3[d], n, L, "A_null", lo, hi) for d in tr],
                        95))
                    cnt += sum(1 for d in te
                               if r3_smax(store3[d], n, L, "A_null", lo, hi)
                               > th)
            out_of = 4 * len(te) * len(LAYERS)
            split[f"{lab}|{W}"] = dict(cells=cnt, out_of=out_of,
                                       fpr=cnt / out_of)
    out["split"] = split
    return out


def smoke_r3_main():
    """--smoke-r3: код-пути r3-правила на подмножестве 8 доков (TZ §8:
    «smoke на подмножестве доков»); гейты r3 требуют 16 доков — здесь
    проверяется только корректность вычислений (маркер SMOKE_R3_PASS)."""
    t0 = time.time()
    store3 = json.load(open(STORE))
    store_sha = sha256_file(STORE)
    if store_sha != R3_STORE_SHA:
        raise SystemExit(f"smoke-r3: store sha {store_sha[:16]}… != "
                         f"TZ §10 {R3_STORE_SHA[:16]}…")
    docs = [d for d in store3 if d != "__config__"]
    r3 = r3_rule(store3, doc_names=docs[:8])
    ok = True
    notes = []
    for n in DOSES:
        for W in ["W1", "W2", "W3"]:
            for L in LAYERS:
                if not np.isfinite(r3["floors"][str(n)][W][str(L)]):
                    ok = False
                    notes.append(f"floor n{n} {W} L{L} не конечен")
    for h in r3["familyB"]:
        if not (0 <= h["k"] <= 8 and 0.0 <= h["p"] <= 1.0
                and 0.0 <= h["holm_p"] <= 1.0):
            ok = False
            notes.append(f"familyB {h['id']} вне диапазона")
    for v in r3["split"].values():
        if not (0 <= v["cells"] <= v["out_of"] and 0.0 <= v["fpr"] <= 1.0):
            ok = False
            notes.append(f"split {v} вне диапазона")
    # floor n16 W1 L6: независимый пересчёт (sorted + линейная интерполяция)
    vals = sorted(r3_smax(store3[d], 16, 6, "A_null", *R3_W1)
                  for d in docs[:8])
    pos = 0.95 * (len(vals) - 1)
    lo_i = int(pos)
    frac = pos - lo_i
    alt = vals[lo_i] * (1 - frac) + vals[lo_i + 1] * frac
    if abs(alt - r3["floors"]["16"]["W1"]["6"]) > 1e-12:
        ok = False
        notes.append(f"floor n16 W1 L6: {r3['floors']['16']['W1']['6']} != "
                     f"{alt} (независимый пересчёт)")
    # Holm-монотонность: p_i ≤ p_j ⇒ holm_i ≤ holm_j
    hs = r3["familyB"]
    for i in range(len(hs)):
        for j in range(len(hs)):
            if hs[i]["p"] <= hs[j]["p"] and hs[i]["holm_p"] > hs[j]["holm_p"]:
                ok = False
                notes.append(f"holm-монотонность нарушена: {hs[i]['id']}, "
                             f"{hs[j]['id']}")
    smoke = dict(marker="SMOKE_R3_PASS" if ok else "SMOKE_R3_FAIL",
                 notes=notes, n_docs=8, machine="at8_3-r3", revision="r3",
                 familyA=r3["familyA"], familyA_w2=r3["familyA_w2"],
                 cells_n16=r3["cells"], floors=r3["floors"],
                 split=r3["split"],
                 familyB_sample=[h for h in r3["familyB"][:4]],
                 store_sha256=store_sha, wall_s=round(time.time() - t0, 1))
    _dump_json_atomic(smoke, R3_SMOKE_FILE)
    logline(f"SMOKE_R3: {smoke['marker']} → {R3_SMOKE_FILE}")


def reanalysis_r3_main():
    """--reanalysis-r3: disk-only store → вердикт (машина at8_3-r3, TZ r3-
    дифф `docs/dynamic/TZ_AT8_3_r3.md`). Калиброванное правило решения:
    window-max пол + парный тест по 16 докам + Holm; 0 форвардов.
    Отклонение от ТЗ §8 (решение пользователя 27.11): машина — в этом
    файле, claim — в основном claim-файле (r2 → .r2.json), отдельного
    _r3.json/манифеста нет (провенанс — в claim)."""
    t0 = time.time()
    # TZ §8: r3-лог (disk-only прогон) — tee: stdout + файл с маркером
    # AT8_3_R3_DONE; claim несёт log_md5 этого файла.
    _r3log = open(R3_LOG, "a", encoding="utf-8")
    def logline(msg):
        print(msg, flush=True)
        _r3log.write(msg + "\n")
        _r3log.flush()
    store3 = json.load(open(STORE))
    store_sha = sha256_file(STORE)
    if store_sha != R3_STORE_SHA:
        raise SystemExit(f"r3 STOP: store sha {store_sha[:16]}… != TZ §10 "
                         f"{R3_STORE_SHA[:16]}…")
    cfg = store3["__config__"]
    r2store = check_r2_store()
    if not cfg.get("cross_store_ok"):
        raise SystemExit("r3: S_cross_store < 14/14 в сторе — confirmatory "
                         "запрещён (r7 #9)")
    # exchange (confirmatory) — тот же код, что в r2 (bit-совпадение)
    an, v16, _tags16, _det, exch = analyze_3(
        store3, r2store, True, cfg["cross_store_report"],
        cfg["exch_name_map"])
    r3 = r3_rule(store3)

    # гейты (TZ §4 r3.1, порядок: S-cal-in-sample → S7 → вердикт; S-split —
    # публикуемая диагностика, не обрывает прогон)
    # INDEP r2 A3: ≤ 4/64 (ровно 4 — тождество только без тайов; тайы — в claim)
    s_cal_bad = [f"n{n}|{W}" for n in DOSES for W in ("W1", "W2")
                 if r3["cells"][f"A_null|n{n}|{W}"] > R3_CAL_MAX]
    if s_cal_bad:
        raise SystemExit("r3 STOP: S-cal-in-sample нарушен (> 4/64 "
                         f"на (дозу, окно): {s_cal_bad}) — баг реализации")
    s7 = (sum(1 for L in LAYERS
              if r3["familyA"][str(L)]["k"] >= R3_K_PASS) >= R3_S7_MIN)
    s7b = (sum(1 for L in LAYERS
               if r3["familyA_w2"][str(L)]["k"] >= R3_K_PASS) >= R3_S7_MIN)
    defect_k = [f"L{L}" for L in LAYERS
                if r3["familyA"][str(L)]["k"] <= R3_K_DEFECT]
    paired_reversal = [h["id"] for h in r3["familyB"]
                       if h["k"] <= R3_K_DEFECT]
    # S7 под Holm-4 (TZ §5 r3.1): эффективный порог k ≥ 14
    famA_holm = dict(zip(LAYERS,
                         r3_holm([r3["familyA"][str(L)]["p"] for L in LAYERS])))
    s7_holm4 = (sum(1 for L in LAYERS
                    if famA_holm[L] < R3_ALPHA) >= R3_S7_MIN)
    # TZ §10: числа §5 обязаны воспроизводиться (иначе STOP)
    for L in LAYERS:
        if r3["familyA"][str(L)]["k"] != R3_EXPECTED["familyA"][L]:
            raise SystemExit(f"r3 STOP: §5 не воспроизводится: S7 L{L} k="
                             f"{r3['familyA'][str(L)]['k']} != "
                             f"{R3_EXPECTED['familyA'][L]}")
        if r3["familyA_w2"][str(L)]["k"] != R3_EXPECTED["s7b"][L]:
            raise SystemExit(f"r3 STOP: §5 не воспроизводится: S7b L{L}")
    for key, exp in R3_EXPECTED["cells_n16"].items():
        got = r3["cells"][f"{key.split('|')[0]}|n16|{key.split('|')[1]}"]
        if got != exp:
            raise SystemExit(f"r3 STOP: §5 не воспроизводится: cells "
                             f"{key} = {got} != {exp}")
    for key, exp in R3_EXPECTED["split"].items():
        got = r3["split"][key]["cells"]
        if got != exp:
            raise SystemExit(f"r3 STOP: §5 не воспроизводится: S-split "
                             f"{key} = {got} != {exp}")
    if max(h["k"] for h in r3["familyB"]) != R3_EXPECTED["familyB_max_k"] \
            or min(h["k"] for h in r3["familyB"]) != R3_EXPECTED["familyB_min_k"]:
        raise SystemExit("r3 STOP: §5 не воспроизводится: familyB max/min k "
                         f"= {max(h['k'] for h in r3['familyB'])}/"
                         f"{min(h['k'] for h in r3['familyB'])} != "
                         f"{R3_EXPECTED['familyB_max_k']}/"
                         f"{R3_EXPECTED['familyB_min_k']}")
    for L in LAYERS:
        if r3["pair_spec_W1"][str(L)]["k"] != R3_EXPECTED["pair_spec_W1"][L]:
            raise SystemExit(f"r3 STOP: §5 не воспроизводится: pair W1 L{L}")

    # вердикт (TZ §3.8/§3.9 r3.2)
    # INDEP r2 A1: дефект — только при реверсе в ≥2 слоях (один слой — не
    # дефект; семейный FPR ≈ 0.26 % вместо 8.2 %)
    if len(defect_k) >= R3_DEFECT_MIN:
        verdict = "INSTRUMENT_DEFECT"
    elif not s7:
        verdict = "INSENSITIVE_CELL"
    else:
        sig = [h for h in r3["familyB"]
               if h["k"] >= R3_K_PASS and h["holm_p"] < R3_ALPHA]
        verdict = ("CONTENT_SIG_HIDDEN" if sig
                   else "NO_CONTENT_SIG_HIDDEN")

    # §3.11 r3.1: D_ξ = {x: ∃L, S_spec(x,L,16;W1) > θ(16,L;W1)} (ожидание
    # 5/16); ξ — правило v1.6 §9 на d ∈ [0,31], где позиционный пол δ_min
    # заменён скалярным θ(16,L;W1) (status_doc_dose_layer с constant-floor,
    # D=31 — тот же код, что в v1.6)
    docs = [d for d in store3 if d != "__config__"]
    xi = {}
    n_xi_docs = 0
    for d in docs:
        passed = any(
            r3_smax(store3[d], 16, L, "A_spec", *R3_W1)
            > r3["floors"]["16"]["W1"][str(L)]
            for L in LAYERS)
        if passed:
            n_xi_docs += 1
            sbl = {}
            for L in LAYERS:
                a_spec = list(store3[d]["obs"][f"n16|L{L}"]["A_spec"])[:32]
                th = r3["floors"]["16"]["W1"][str(L)]
                sbl[L] = status_doc_dose_layer(a_spec, [th] * 32, 31)
            st, xi_v = status_doc(sbl)[:2]
            xi[d] = dict(passed=True, status=st, xi=xi_v,
                         rule="v1.6 §9 на [0,31], скалярный пол θ(16,L;W1)")
        else:
            xi[d] = dict(passed=False, xi=None,
                         note="not_applicable_calibrated")

    man_sha = sha256_file(MANIFEST)
    from math import comb as _comb
    _q = r3_binom_two_p(R3_K_DEFECT, 16)
    defect_fpr = sum(_comb(4, j) * _q ** j * (1 - _q) ** (4 - j)
                     for j in range(R3_DEFECT_MIN, 5))
    prev = None
    if os.path.exists(CLAIM):
        cur = json.load(open(CLAIM))
        cur_sub = str(cur.get("machine_subrevision") or "r1").split()[0]
        if cur_sub == "r3.2":
            # S-repro: повторный прогон той же ревизии — перезапись in-place,
            # без архива, цепочка сохраняется (prev_claim → r2)
            prev = cur.get("prev_claim")
        else:
            prev = sha256_file(CLAIM)
            base = os.path.splitext(CLAIM)[0]
            keep = base + f".{cur_sub}.json"
            if not os.path.exists(keep):
                os.replace(CLAIM, keep)
                logline(f"claim {cur_sub} сохранён как {keep}")

    log_md5 = None  # пломбируется после маркера (низом), см. хвост функции

    # TZ §8 r3.2: реестр — до реанализа (отдельный коммит); в claim — факт.
    # Реестр хранит sha256_16 (конвенция tools/artifacts.py) → сверка по 16-
    # префиксу + local_path (r3.2: прежний чек «полный sha в тексте» давал
    # store_registered=False всегда).
    store_registered = False
    reg_path = os.path.join(ROOT, "artifacts", "registry.json")
    if os.path.exists(reg_path):
        reg = json.load(open(reg_path))
        ent = (reg.get("items") or {}).get(os.path.relpath(STORE, ROOT))
        store_registered = bool(
            ent and ent.get("sha256_16") == store_sha[:16]
            and ent.get("local_path") == os.path.relpath(STORE, ROOT))
    tz_base_path = os.path.join(ROOT, "docs", "AT8_3_TZ.md")
    tz_r3_path = os.path.join(ROOT, "docs", "dynamic", "TZ_AT8_3_r3.md")
    tz_sha = dict(base_v16=sha256_file(tz_base_path),
                  r3_diff=sha256_file(tz_r3_path))

    claim = dict(
        experiment="AT8_3 (T8.3 локализация + квази-интеграл)",
        tz=("docs/AT8_3_TZ.md v1.6 (коммит 66679a2) + "
            "docs/dynamic/TZ_AT8_3_r3.md (r3-дифф r3.2, после внешних "
            "ревью r1 + INDEP r2)"),
        tz_sha256=tz_sha,
        machine="at8_3-r3",
        machine_subrevision=("r3.2 (TZ r3-дифф после внешних ревью: INDEP r2 A1–A3 + "
                             "провенанс (sha/registry). Пол по дозе θ(n,L;W), "
                             "S-cal-in-sample (≤ 4/64 на (дозу, окно) + тайы), "
                             "S-split — публикуемая диагностика с замороженными "
                             "половинами (не гейт), ξ по скалярному полу (v1.6 §9 на "
                             "[0,31]), эффективный порог k≥15 под Holm-16 (семья B = "
                             "только W1; W2 — report-only, позитивный контроль S7b "
                             "провален в этом окне), INSTRUMENT_DEFECT — реверс в ≥2 "
                             "слоях (FPR ≈ 0.26 %, в claim), assert min(D)≥31; "
                             "вердикт — только канал hidden_norm; заменяет правило "
                             "v1.6 — вердикты r1 (v1.5) и r2 (v1.6) опубликованы, "
                             "не пересчитаны)"),
        mode="reanalysis-r3", channel="hidden_norm",
        verdict=verdict,
        tags=dict(defect_layers=defect_k if defect_k else None,
                  paired_reversal=paired_reversal if paired_reversal else None,
                  familyB_significant=[h["id"] for h in r3["familyB"]
                                      if h["k"] >= R3_K_PASS
                                      and h["holm_p"] < R3_ALPHA]),
        gates=dict(s_cal_insamp=(f"PASS (≤ 4/64 на каждую (дозу, окно); "
                                 f"ties={r3['s_cal_ties']})"),
                   s7=("PASS" if s7 else "FAIL"),
                   s7b_diag=("PASS" if s7b else "FAIL"),
                   s7_holm4=("PASS" if s7_holm4 else "FAIL"),
                   s_split_diag="публикуемая диагностика (не гейт), §4.2 r3.1",
                   s_sha="PASS (analysis_script_sha + log_md5 в claim)",
                   s1="PASS", s2="PASS (store-полнота)", s3="PASS",
                   s4="PASS", s5="PASS", s6="PASS",
                   s7a_v16=("PASS" if an["pos_control"]["s7a"]["ok"]
                            else "FAIL (v1.6, ref)"),
                   s7b_v16=("PASS" if an["pos_control"]["s7b"]["ok"]
                            else "FAIL (v1.6, ref)"),
                   s8="PASS (fail-loud при сборке)", s9="PASS",
                   s_cross_store=(
                       "PASS 14/14" if cfg["cross_store_report"] is not None
                       and all(v["ok"] for v in
                               cfg["cross_store_report"].values())
                       else "FAIL/NOT_RUN")),
        familyA=r3["familyA"], familyA_w2_diag=r3["familyA_w2"],
        familyA_holm4=dict(adjusted_p={str(L): famA_holm[L] for L in LAYERS},
                           s7_pass=("PASS" if s7_holm4 else "FAIL")),
        familyB=r3["familyB"],
        familyB_w2_report=r3["familyB_w2_report"],
        familyB_note=("семья B = только W1 (16 гипотез, Holm-16); W2 вне вердикта — "
                      "позитивный контроль S7b провален в этом окне (INDEP r2 A2)"),
        effective_k_threshold=15,
        instrument_defect_rule=dict(
            rule=f"реверс k ≤ {R3_K_DEFECT} в ≥{R3_DEFECT_MIN} слоях семейства A",
            per_layer_p=_q, family_fpr=round(defect_fpr, 6),
            note=("INDEP r2 A1: FPR правила публикуется (прежнее правило — "
                  "любой слой — 1−(1−p)⁴ ≈ 8.2 %)")),
        cells=r3["cells"], floors=r3["floors"],
        s_cal_insamp={f"n{n}|{W}": r3["cells"][f"A_null|n{n}|{W}"]
                      for n in DOSES for W in ("W1", "W2")},
        split=r3["split"],
        a_ins_descriptive=r3["a_ins"],
        xi={d: xi[d] for d in xi}, n_xi_docs=n_xi_docs,
        xi_applicable=f"{n_xi_docs}/16",
        xi_semantics=("xi=null ⇒ ось неприменима (not_applicable_calibrated), "
                      "НЕ 'нет эффекты'"),
        v16_reference=dict(verdict=v16, pos_control=an["pos_control"],
                           np=an["np"], nl=an["nl"], I=an["I"],
                           boundary_note=("INSERTION_ONLY — канал нормы h; "
                                          "loop-specific функциональный эффект "
                                          "в CE-канале — отдельная клетка AT8_3b "
                                          "(F1b, self-review 27.11)")),
        exchange=exch,
        boundary_note=("вердикт относится ТОЛЬКО к каналу «норма возмущения "
                       "сырого h» (channel: hidden_norm); teacher-forced "
                       "статика — НЕ тест динамики (TZ v1.6 §6/§16)"),
        store_sha256=store_sha, manifest_sha256=man_sha,
        store_registered=store_registered,
        analysis_script_sha=sha256_file(os.path.abspath(__file__)),
        # log_md5 — заполняется ниже, после пломбировки лога маркером
        prev_claim=prev,
        finished_at=datetime.now(timezone.utc).isoformat(),
        wall_s=round(time.time() - t0, 1))
    # TZ §8: лог пломбируется маркером (log_md5 = md5 файла на момент маркера);
    # строка «claim →» — только stdout (несёт sha самого claim — само-ссылка).
    logline(f"r3: {verdict} (channel=hidden_norm), S7={'PASS' if s7 else 'FAIL'}"
            f" (Holm-4: {'PASS' if s7_holm4 else 'FAIL'}), "
            f"S7b(diag)={'PASS' if s7b else 'FAIL'}, "
            f"S-cal-in-sample=PASS (≤ 4/64; ties={r3['s_cal_ties']}), S-split(diag)="
            + ", ".join(f"{k}={v['cells']}/{v['out_of']}"
                        for k, v in sorted(r3['split'].items()))
            + ", familyB sig="
            f"{sum(1 for h in r3['familyB'] if h['k'] >= R3_K_PASS and h['holm_p'] < R3_ALPHA)}, "
            f"store_registered={store_registered}")
    logline(f"AT8_3_R3_DONE: {verdict}")
    log_md5 = None
    h = hashlib.md5()
    with open(R3_LOG, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    log_md5 = h.hexdigest()
    claim["log_md5"] = log_md5
    _dump_json_atomic(claim, CLAIM)
    print(f"claim → {CLAIM} (sha {sha256_file(CLAIM)[:16]}…)", flush=True)
    _r3log.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--test-synth" in args:
        test_synth()
    elif "--smoke" in args:
        run_main("smoke")
    elif "--smoke-r3" in args:
        smoke_r3_main()
    elif "--reanalysis-r3" in args:
        reanalysis_r3_main()
    elif "--reanalysis" in args:
        reanalysis_main()
    else:
        run_main("full")
