#!/usr/bin/env python
"""AT8_4 (TZ r1.2 + патч r1.3, пре-рег 27.11, внешнее ревью INDEP r2 B1-B6):
«Луп vs вырожденный блок vs чужой контекст: что живёт за швом».

Дизайн (TZ §1-§11): 32 дока (8×4 домена, FROZEN32) × 28 условий
(ctrl + {loop,P2,one,shuf,text,textB}×4 дозы + self(8) + bag(16) + rand)
= 896 форвардов + Q5-свип 8 дока × 2 cut × 5 условий = 80 форвардов = 976.
Первичная: ΔCE_{a,b}(d) и KL_{a,b}(d) (полный словарь 248320, ε-floor 1e-30,
logsumexp fp64, KL ≥ 0; носитель и способ зафиксированы TZ §8). Окна V1..V4,
N=8: окно тестируется только при ≥8 позиций (V1 = 4 позиции — не тестируется;
r1.3 п.3). Машина вердиктов §5 (8 веток, порядок фиксирован) + калибровка на
синтетике (B1/B2). Статистика §4: точный двусторонний знаковый тест методом
упорядочения вероятностей, Wilcoxon (вторичный), Holm-16, margin из S-null
(ДО контрастов → AT8_4_margins.json), bootstrap 20000 seed 0, LODO n=24.

Решения r1.3 (TZ-аддендум 30.11, ДО прогона): log p — транзиент в памяти
(в сторе — per-position KL-скаляры для замороженного списка пар); пул —
литеральный (первые 8 пинов, замена только за T<192, S_base — отчёт);
Holm-16 с мёртвыми V1-клетками (m=16); h для третичной q(d) — L23;
«проходит» в ветках 4-5 = после Holm, в 2/3/6 — raw.

Моды:
  (нет флага)  полный прогон: 976 фд; resume НЕ поддерживается; стор пишется
               сразу после S2 (r1.5/B3: краш статфазы теряет статистику, не
               форварды); S2-gate на существующий стор с другим sha → STOP
  --smoke      2 дока (wiki_0, math_0) × 28 условий + S6 (2 фд) = 58; без Q5;
               SMOKE_PASS (smoke-файл)
  --calib      калибровка машины на синтетике (без модели) →
               AT8_4_machine_calibration.json
  --reanalysis disk-only: store → вердикты + claim (машина at8_4-r1.5)

Машина at8_4-r1.5 (TZ r1.5, 30.11, по ревью r3 FAIL): S-pos — на CSPOS =
[1, min(71, D−1)] (поддержка сигнала копии; пороги 23/32 и −0.5 без изм.),
двойной вердикт r1.5 (первичный) + r1.4 (V4) из одного стора; cost-stop v2
(медиана последних 10 фд + предусловие LA15<8/avail≥12G + стоп при >2×приора
11.75 с/фд); стор до статфазы; лог append; claim по ревизии.

Артефакты: results/AT8/AT8_4_LOOP_FUNCTIONAL_{r3|smoke}.json (claim), _store,
_manifest, _machine_calibration, _margins.json, logs/AT8/AT8_4_run.log
(маркер AT8_4_R3_DONE), trackio at8_4_loop_functional_r3 / _smoke.

Привилегия 16.11: prism/infra/explog.py + prism/core/nulls_and_stats.py (file-pinned
importlib; prism/__init__ тянет matplotlib).
"""

import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"load: spec/loader is None для {path} — стоп")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clean_nan(o):
    """JSON: NaN/inf → null; numpy-типы → python (allow_nan=False в
    artifact_io, json не сериализует int64)."""
    if isinstance(o, np.ndarray):
        return [_clean_nan(v) for v in o.tolist()]
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if not math.isfinite(f) else f
    if isinstance(o, dict):
        return {k: _clean_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean_nan(v) for v in o]
    return o


def _dump_json_atomic(obj, path):
    """G6: атомарный JSON (allow_nan=False) через tools/artifact_io."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from artifact_io import dump_json_atomic  # type: ignore[import-unresolved]
    dump_json_atomic(_clean_nan(obj), path)


_explog = _load("prism_explog", os.path.join(ROOT, "prism", "infra", "explog.py"))
ExpLog = _explog.ExpLog
_nstats = _load("prism_nulls_and_stats",
                os.path.join(ROOT, "prism", "core", "nulls_and_stats.py"))
binom_sf = _nstats.binom_sf  # точный биномиальный SF (самопроверка порогов)

# ----------------------------- константы (TZ r1.2/r1.3) -----------------------------
MODEL = "/data/Qwen/Qwen3.5-0.8B"
REVISION = "r3"    # r1 = crash (стор утерян), r2 = cost-stop в шторме — оба заняты в trackio; r3 = перепуск на машине r1.5
MACHINE = "at8_4-r1.5"   # TZ patch r1.5 (30.11, ревью r3 FAIL): S-pos на CSPOS, cost-stop v2, стор до статфазы
MACHINE_R14 = "at8_4-r1.4"  # вердикт r1.4 (S-pos на V4) публикуется параллельно из того же стора
MACHINE_R13 = "at8_4-r1.3"  # вердикт r1.3 (S-pos V4 + KL-суб-чек) — пересчёт из стора
PHRASE = " The class will be held at the park."
PHRASE_IDS = [561, 523, 668, 381, 5467, 506, 279, 5926, 13]
THE_ID = 279  # " the" (PHRASE_IDS[6]) — условие one(n)
P2_CANDS = [
    " The meeting will be held in the hall.",
    " A group of people sat down at the table.",
    " The students will finish the work soon.",
    " It will rain tomorrow, so take an umbrella.",
    " The project will be completed before the end.",
    " We will have dinner at the restaurant tonight.",
    " The train leaves from the station at noon.",
    " A new building will be constructed next year.",
    " The teacher asked the students to read the book.",
    " The company will hire new employees this month.",
]
P2 = " The meeting will be held in the hall."
P2_IDS = [561, 6236, 668, 381, 5467, 303, 279, 13592, 13]  # зафиксировано (30.11, проба)
DOSES = [2, 4, 8, 16]
N_DOCS = 32
N_PER_DOM = 8
T_MIN = 192
T_MAX = 256
DOMAIN_ORDER = ["wiki", "math", "code", "chat"]
PINS = {
    d: os.path.join(ROOT, "data", "calib_pins",
                    f"{d}___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json")
    for d in DOMAIN_ORDER
}
POOL_FPS = {
    "wiki": "34e1b144", "math": "305336b9",
    "code": "a9a27312", "chat": "b5c57da7"}
# TZ §2: rand — 144 случайных id (numpy default_rng(0), заморожены) — тот же
# рецепт, что AT8_3; список не переписывается: file-pinned load из
# experiments/at8/AT8_3.py (RND + RND_SHA) + sha-ассерт (S4)
_A83 = _load("at8_3_mod", os.path.join(ROOT, "experiments", "at8", "AT8_3.py"))
RND = list(_A83.RND)
RND_SHA = _A83.RND_SHA

N_WIN = 8  # TZ §3: окно тестируется только при ≥ N позиций
WINDOWS = [("V1", 0, 3), ("V2", 4, 15), ("V3", 16, 63), ("V4", 64, None)]
V_NAMES = [w[0] for w in WINDOWS]
# TZ r1.5 п.1: окно контроля S-pos = поддержка сигнала копии (блок содержит
# пары (ids[cut+d], ids[cut+d+1]) при d≤71; замер d=72 = +1.66 — сигнала нет).
# Только для S-pos; Q3/Q4 — на V4. В d-координатах: [1, 71].
CSPOS_LO, CSPOS_HI = 1, 71

ALPHA = 0.05
B_BOOT = 20000
SEED_BOOT = 0
MARGIN_CE0 = 0.05   # TZ §4.4: нижняя граница правила margin
MARGIN_KL0 = 0.02
SPOS_K = 23         # TZ §6.1: S-pos — 23/32 доков (пороги без изм. в r1.5)
SPOS_CE = 0.5       # и Δ̄CE ≤ −0.5 нат (r1.5: на CSPOS, не на V4)
SNULL_MAX_SIG = 1   # TZ §6.2 (r1.2 B2): ≤1 значимой клетки из 12 (V2..V4 × 4 дозы)
SCAL_MAX = 16       # TZ §7 S-cal: ≤16 из 128 клеток на окно (4 дозы × 32 дока)
CAPTURE_MIN = 0.5   # TZ §3 третичная: capture ≥ 0.5
R_Q = 32            # TZ §3: top-32 главных направлений
H_LAYER = 23        # r1.3 п.4: слой h для q(d)
# замороженный список пар (TZ §8) — расширение запрещено
PAIRS_Q3 = [("loop", "P2"), ("loop", "shuf")]
PAIR_Q4 = ("loop", "text")
PAIRS_GEN = [("loop", "ctrl"), ("text", "ctrl")]
PAIR_SNULL = ("text", "textB")
PAIR_SSPEC = ("one", "shuf")     # n=16
PAIR_SPOS = ("self", "ctrl")     # self(8)
PAIR_RAND = ("rand", "text")     # n=16, V1, report_only
Q5_DOCS = ["wiki_0", "wiki_1", "math_0", "math_1",
           "code_0", "code_1", "chat_0", "chat_1"]  # r1.3 п.6
Q5_CUTS = ("T//4", "3T//4")
Q5_CONDS = ["ctrl", "loop", "P2", "shuf", "text"]  # n=8

# TZ r1.5 п.3 (cost-stop v2): приор = факт r1.3 (3.19 ч/976 фд = 11.75 с/фд);
# сметы 7.9 с/фд (AT8_3) было оптимистично — «2×» от приора, не от сметы.
COST_PRIOR_S = 11468.9        # r1.3 факт (trackio: 11468.9 с, 976 фд)
COST_STOP_S = 2 * COST_PRIOR_S  # ≈ 6.4 ч — стоп при прогнозе выше
COST_STOP_LA = 8.0            # замер действителен только при LA15 < 8
COST_STOP_AVAIL = 12          # и avail ≥ 12 ГБ
COST_STOP_MEDIAN = 10         # скорость = медиана последних 10 форвардов


def claim_path(mmode, revision=REVISION):
    """TZ r1.5 п.4d: claim по ревизии — старые файлы не перезаписываются."""
    tag = "smoke" if mmode == "smoke" else revision
    return os.path.join(ROOT, "results", "AT8", f"AT8_4_LOOP_FUNCTIONAL_{tag}.json")


CLAIM = claim_path("full")   # дефолт (run_full/run_reanalysis); для смока — claim_path("smoke")
STORE = os.path.join(ROOT, "results", "AT8", "AT8_4_store.json")
MANIFEST = os.path.join(ROOT, "results", "AT8", "AT8_4_manifest.json")
CALIB = os.path.join(ROOT, "results", "AT8", "AT8_4_machine_calibration.json")
MARGINS = os.path.join(ROOT, "results", "AT8", "AT8_4_margins.json")
LOG = os.path.join(ROOT, "logs", "AT8", "AT8_4_run.log")
CAL_LOG = os.path.join(ROOT, "logs", "AT8", "AT8_4_calib.log")
TZ_PATH = os.path.join(ROOT, "docs", "dynamic", "TZ_AT8_4.md")
LOG_FH = None

_explog_file = os.path.abspath(__file__)


def logline(msg):
    if LOG_FH is not None:
        LOG_FH.write(msg + "\n")
        LOG_FH.flush()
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
    trackio = None
    try:
        import trackio
        run_name = f"at8_4_loop_functional_{REVISION}" if mode == "full" \
            else f"at8_4_loop_functional_smoke_{REVISION}"
        trackio.init(project="prism", name=run_name)
        trackio.log({"started_at": datetime.now(timezone.utc).isoformat(),
                     "mode": mode, "revision": REVISION,
                     "script_sha": sha256_file(_explog_file)[:16], "seed": 2024,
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


# ----------------------------- статистика (TZ §4) -----------------------------


def sign_test_p(k_pos, k_neg):
    """Точный двусторонний знаковый тест, метод упорядочения вероятностей:
    p = Σ_{j: C(n,j) ≤ C(n,k_obs)} C(n,j) / 2^n, n = k_pos + k_neg (ties
    исключены), k_obs = min(k_pos, k_neg). Проверяется против TZ-критических:
    23/32 → 0.0201, 25/32 → 0.0021 (16× = 0.0336), 24/32 → 0.0070 (16× = 0.112),
    18/24 → 0.0227, 20/24 → 0.0015 (16× = 0.0247)."""
    n = k_pos + k_neg
    if n == 0:
        return 1.0
    k_obs = min(k_pos, k_neg)
    pk = math.comb(n, k_obs)
    return sum(math.comb(n, j) for j in range(n + 1)
               if math.comb(n, j) <= pk) / (2 ** n)


def _check_sign_thresholds():
    """Самопроверка критических порогов TZ §4.1 (до любых чисел)."""
    checks = [
        (sign_test_p(23, 9), 0.0201, 5e-4),    # 23/32
        (sign_test_p(25, 7), 0.0021, 2e-4),    # 25/32 (16× = 0.0336 ≤ 0.05)
        (16 * sign_test_p(25, 7), 0.0336, 2e-3),
        (16 * sign_test_p(24, 8), 0.112, 2e-3),  # k=24 не проходит Holm-16
        (sign_test_p(18, 6), 0.0227, 5e-4),    # LODO 18/24
        (sign_test_p(20, 4), 0.0015, 2e-4),    # LODO 20/24 (16× = 0.0247 ≤ 0.05)
    ]
    for got, want, tol in checks:
        assert abs(got - want) <= tol, \
            f"sign-test порог: got {got} != TZ {want} (tol {tol}) — стоп"
    logline(f"sign-test: TZ-пороги сверены (23/32={sign_test_p(23, 9):.4f}, "
            f"25/32={sign_test_p(25, 7):.4f}, 18/24={sign_test_p(18, 6):.4f})")


def wilcoxon_p(vals):
    """Вторичный Wilcoxon sign-rank (scipy, approx, zero_method='wilcox',
    correction=True) — публикуется рядом, вердикта не даёт (TZ §4.2)."""
    try:
        from scipy import stats
        v = np.asarray(vals, dtype=float)
        w = stats.wilcoxon(v, zero_method="wilcox", correction=True,
                           method="approx")
        return float(w.pvalue)  # type: ignore[attr-defined]
    except Exception:
        return float("nan")


def cell_stats(vals) -> Dict[str, Any]:
    """Per-doc значения → mean/median/k/p_sign/Wilcoxon (TZ §4.6: сырые числа)."""
    v = [float(x) for x in vals if float(x) != 0.0]
    k_pos = sum(1 for x in v if x > 0.0)
    k_neg = sum(1 for x in v if x < 0.0)
    n = len(v)
    return dict(n=n, k_pos=k_pos, k_neg=k_neg,
                mean=float(np.mean(v)) if v else None,
                median=float(np.median(v)) if v else None,
                p_sign=sign_test_p(k_pos, k_neg) if n else 1.0,
                wilcoxon_p=wilcoxon_p(v) if v else float("nan"))


def boot_ci(vals, B=B_BOOT, seed=SEED_BOOT):
    """CI95 bootstrap по докам (TZ §4.5): B=20000, seed 0 (свежий rng на клетку),
    ресемпл пер-doc значений, percentile [2.5, 97.5]."""
    if not vals:
        return [None, None]
    v = np.asarray([float(x) for x in vals], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def holm_pass(pvals, m_total=16):
    """Holm step-down (TZ §4.3). pvals: {cell: p или None (мёртвая клетка —
    r1.3 п.3: не тестирована, входит в m как непрошедшая, ранги в конце)}.
    Возвращает set прошедших клеток."""
    items = sorted([(float("inf") if p is None else float(p), c)
                    for c, p in pvals.items()])
    passed = set()
    for i, (p, c) in enumerate(items):
        if p == float("inf"):
            continue
        if p <= ALPHA / (m_total - i):
            passed.add(c)
    return passed


def _check_holm_thresholds():
    """Самопроверка: одиночная клетка p(25/32) проходит Holm-16, p(24/32) — нет
    (TZ §4.1: 16·p(25/32) = 0.0336 ≤ 0.05; k=24 → 0.112)."""
    cells: Dict[str, Any] = {f"c{i}": None for i in range(16)}
    cells["c0"] = sign_test_p(25, 7)
    assert "c0" in holm_pass(cells), "Holm: p(25/32) должна проходить (rank 1)"
    cells["c0"] = sign_test_p(24, 8)
    assert "c0" not in holm_pass(cells), "Holm: p(24/32) не должна проходить"
    logline("holm-16: TZ-пороги сверены (25/32 pass, 24/32 fail, m=16)")


# ----------------------------- пул (TZ §2, r1.3 п.2) -----------------------------


def _grams(k, ids):
    return [tuple(ids[j:j + k]) for j in range(len(ids) - k + 1)]


def s_base_reason(ids):
    """S_base (как AT8_3): отклоняется, если (а) 9-грамма со счётчиком ≥ 4 в
    первых 256 токенах, ИЛИ (б) rep_rate(≥3) > 0.02. r1.3 п.2: в AT8_4 —
    ОТЧЁТ в конфиге, не фильтр (замена только за T < T_MIN)."""
    c = Counter(_grams(9, ids))
    if not c:
        return None
    if max(c.values()) >= 4:
        return "gram9_count>=4"
    rr = sum(1 for v in c.values() if v >= 3) / len(c)
    if rr > 0.02:
        return f"rep_rate>0.02 ({rr:.4f})"
    return None


def load_pool(tk):
    """FROZEN32: первые 8 пинов каждого домена в порядке файла; замена только
    за T < 192 следующим пином в порядке; S_base — отчёт (r1.3 п.2).
    Возвращает (docs, report)."""
    docs, report = [], []
    for d in DOMAIN_ORDER:
        pin = json.load(open(PINS[d]))
        if not pin["fp"].startswith(POOL_FPS[d]):
            raise SystemExit(f"pool: pin {d} fp {pin['fp']} != пин TZ §2 "
                             f"{POOL_FPS[d]} — стоп")
        chosen = []
        for pi, t in enumerate(pin["texts"]):
            ids = tk(t, max_length=T_MAX, truncation=True,
                     add_special_tokens=True)["input_ids"][:T_MAX]
            sb = s_base_reason(ids)
            if len(ids) < T_MIN:
                report.append(dict(domain=d, pin_idx=pi, decision="reject",
                                   reason=f"T={len(ids)} < {T_MIN}", s_base=sb))
                continue
            if len(chosen) >= N_PER_DOM:
                report.append(dict(domain=d, pin_idx=pi, decision="skip",
                                   reason="уже 8 в домене", s_base=sb))
                continue
            T = len(ids)
            chosen.append(dict(name=f"{d}_{len(chosen)}", domain=d, pin_idx=pi,
                               text=t, ids=ids, T=T, cut=T // 2, D=T - T // 2 - 1,
                               sha=sha256_ids(ids), s_base=sb))
            report.append(dict(domain=d, pin_idx=pi, decision="pass",
                               name=f"{d}_{len(chosen) - 1}", T=T, s_base=sb))
        if len(chosen) != N_PER_DOM:
            raise SystemExit(f"pool: домен {d} — {len(chosen)} < {N_PER_DOM} — стоп")
        docs.extend(chosen)
    if len(docs) != N_DOCS:
        raise SystemExit(f"pool: {len(docs)} != {N_DOCS} — стоп")
    return docs, report


def pick_p2(tk, pool_ids):
    """TZ §2: P2 — другая фраза, ровно 9 токенов, частотный регистр как у P;
    критерий: не подстрока ни одного доку пула, не делит с P ни одного 4-грамма.
    Первый прошедший из зафиксированного списка P2_CANDS (детерминировано)."""
    p4 = set(_grams(4, PHRASE_IDS))
    for c in P2_CANDS:
        ids = tk(c, add_special_tokens=False)["input_ids"]
        if len(ids) != 9:
            continue
        if set(_grams(4, ids)) & p4:
            continue
        t9 = tuple(ids)
        if any(t9 in [tuple(f[j:j + 9]) for j in range(len(f) - 8)]
               for f in pool_ids):
            continue
        return c, list(ids)
    raise SystemExit("P2: ни один кандидат не прошёл (9 токенов / 4-граммы / "
                     "подстрока) — стоп")


# ----------------------------- стимулы (TZ §2, S8 fail-loud) -----------------------------


def shuf_perm_for(doc_idx, n, r):
    """Одна свежая перестановка 9 токенов P (TZ §2: seed = (док, n, r))."""
    return list(np.random.default_rng((doc_idx, n, r)).permutation(PHRASE_IDS))


def _insert(doc, cut, blk, tag):
    """Вставка блока + S8-проверки (длина, суффикс)."""
    L = len(blk)
    seq = list(doc["ids"][:cut]) + list(blk) + list(doc["ids"][cut:])
    T = doc["T"]
    if len(seq) != T + L:
        raise SystemExit(f"{doc['name']} {tag}: len {len(seq)} != T+L — стоп (S8)")
    if seq[cut + L:] != list(doc["ids"][cut:]):
        raise SystemExit(f"{doc['name']} {tag}: суффикс != ids[cut:] — стоп (S8)")
    return seq


def build_stimuli(docs, p2_ids, q5=True, full_docs=None):
    """28 условий на док (TZ §2) + Q5-свип. Возвращает (seqs, perm_table, s8).
    seqs: {(doc_name, cut_label, tag, n): ids}; cut_label: "primary" | "T//4"
    | "3T//4". S8 — fail-loud на месте (длины, суффиксы, коллизии P2/shuf,
    периодичность loop). full_docs — пул целиком для соседей text/textB
    (smoke: доки-субмножество, соседи — из полного пула)."""
    seqs, perm_table, s8 = {}, {}, []
    base = full_docs if full_docs is not None else docs
    by_dom = {d: [] for d in DOMAIN_ORDER}
    for doc in base:
        by_dom[doc["domain"]].append(doc)
    doc_idx = {doc["name"]: i for i, doc in enumerate(docs)}
    for doc in docs:
        T, cut = doc["T"], doc["cut"]
        dom_docs = by_dom[doc["domain"]]
        j = dom_docs.index(doc)
        nbA = dom_docs[(j + 1) % N_PER_DOM]
        nbB = dom_docs[(j + 2) % N_PER_DOM]
        if nbA["name"] == nbB["name"]:
            raise SystemExit(f"{doc['name']}: text-сосед == textB-сосед — стоп (S8)")
        seqs[(doc["name"], "primary", "ctrl", 0)] = list(doc["ids"])
        for n in DOSES:
            Ln = 9 * n
            blk_loop = PHRASE_IDS * n
            # loop: периодичен по построению (bug-guard)
            if not all(blk_loop[k] == blk_loop[k + 9] for k in range(Ln - 9)):
                raise SystemExit(f"{doc['name']} n={n}: loop не-периодичен — стоп")
            seqs[(doc["name"], "primary", "loop", n)] = _insert(doc, cut, blk_loop, f"loop({n})")
            blk_p2 = p2_ids * n
            if blk_p2 == blk_loop:
                raise SystemExit(f"{doc['name']} n={n}: P2 == loop — стоп (S8)")
            seqs[(doc["name"], "primary", "P2", n)] = _insert(doc, cut, blk_p2, f"P2({n})")
            seqs[(doc["name"], "primary", "one", n)] = _insert(doc, cut, [THE_ID] * Ln, f"one({n})")
            perms = [shuf_perm_for(doc_idx[doc["name"]], n, r) for r in range(1, n + 1)]
            perm_table[f"{doc['name']}|{n}"] = perms
            blk_shuf = [t for p in perms for t in p]
            if blk_shuf == blk_loop:
                raise SystemExit(f"{doc['name']} n={n}: shuf == loop — стоп (S8)")
            if blk_shuf == blk_p2:
                raise SystemExit(f"{doc['name']} n={n}: shuf == P2 — стоп (S8)")
            seqs[(doc["name"], "primary", "shuf", n)] = _insert(doc, cut, blk_shuf, f"shuf({n})")
            blk_text = list(nbA["ids"][:Ln])
            if blk_text == blk_loop:
                raise SystemExit(f"{doc['name']} n={n}: text == loop — стоп (S8)")
            seqs[(doc["name"], "primary", "text", n)] = _insert(doc, cut, blk_text, f"text({n})")
            blk_textB = list(nbB["ids"][:Ln])
            if blk_textB == blk_loop or blk_textB == blk_text:
                raise SystemExit(f"{doc['name']} n={n}: textB коллизия — стоп (S8)")
            seqs[(doc["name"], "primary", "textB", n)] = _insert(doc, cut, blk_textB, f"textB({n})")
        # self(8): собственное продолжение ids[cut+1 : cut+1+72] × 2 = 144
        self_blk = list(doc["ids"][cut + 1: cut + 1 + 72]) * 2
        if len(self_blk) != 144:
            raise SystemExit(f"{doc['name']}: self(8) длина {len(self_blk)} != 144 — стоп")
        seqs[(doc["name"], "primary", "self", 8)] = _insert(doc, cut, self_blk, "self(8)")
        # bag(16): одна перестановка всего блока 9·16 (default_rng(0))
        bag_blk = list(np.random.default_rng(0).permutation(np.asarray(PHRASE_IDS * 16)))
        if bag_blk == PHRASE_IDS * 16:
            raise SystemExit(f"{doc['name']}: bag == loop — стоп (S8)")
        seqs[(doc["name"], "primary", "bag", 16)] = _insert(doc, cut, bag_blk, "bag(16)")
        seqs[(doc["name"], "primary", "rand", 16)] = _insert(doc, cut, RND, "rand")
        s8.append(f"{doc['name']}: 28/28 условий (len+суффикс+коллизии) OK")
    if q5:
        q5_set = set(Q5_DOCS)
        for doc in docs:
            if doc["name"] not in q5_set:
                continue
            T = doc["T"]
            for cl in Q5_CUTS:
                cut = T // 4 if cl == "T//4" else 3 * T // 4
                D = T - cut - 1
                if D < 1:
                    raise SystemExit(f"{doc['name']} {cl}: D={D} — стоп (S8)")
                seqs[(doc["name"], cl, "ctrl", 0)] = list(doc["ids"])
                for tag in ("loop", "P2", "shuf", "text"):
                    n = 8
                    Ln = 9 * n
                    if tag == "loop":
                        blk = PHRASE_IDS * n
                    elif tag == "P2":
                        blk = p2_ids * n
                    elif tag == "shuf":
                        perms = [shuf_perm_for(doc_idx[doc["name"]], n, r)
                                 for r in range(1, n + 1)]
                        perm_table[f"{doc['name']}|{cl}|{n}"] = perms
                        blk = [t for p in perms for t in p]
                        if blk == PHRASE_IDS * n:
                            raise SystemExit(f"{doc['name']} {cl}: shuf == loop — стоп (S8)")
                    else:
                        dom_docs = by_dom[doc["domain"]]
                        j = dom_docs.index(doc)
                        blk = list(dom_docs[(j + 1) % N_PER_DOM]["ids"][:Ln])
                        if blk == PHRASE_IDS * n:
                            raise SystemExit(f"{doc['name']} {cl}: text == loop — стоп (S8)")
                    seqs[(doc["name"], cl, tag, n)] = _insert(doc, cut, blk, f"{cl}:{tag}(8)")
                s8.append(f"{doc['name']} {cl}: 5/5 условий (Q5) OK")
    return seqs, perm_table, s8


# ----------------------------- форвард + KL (TZ §3/§8, r1.3 п.1) -----------------------------


def fwd(m, torch, ids, suffix_start, suffix_len, want_logp=True, want_h23=False) -> Dict[str, Any]:
    """Один forward (fp32 CPU, sdpa, use_cache=False): ce на всех позициях
    (round 6, как AT8_3) + log p на выровненных позициях p = suffix_start ..
    suffix_start+suffix_len-1 (транзиент, r1.3 п.1) + h23 там же (только для
    ctrl и loop(16) — r1.3 п.4)."""
    t = torch.tensor([ids])
    with torch.no_grad():
        o = m(input_ids=t, use_cache=False, output_hidden_states=True)
    logits = o.logits.float()
    ce = torch.nn.functional.cross_entropy(
        logits[0, :-1], t[0, 1:], reduction="none")
    out = dict(ce=[round(float(x), 6) for x in ce.numpy()])
    if want_logp:
        l64 = logits[0, suffix_start: suffix_start + suffix_len].double()
        lse = torch.logsumexp(l64, dim=1, keepdim=True)  # logsumexp в fp64 (TZ §8)
        out["logp"] = (l64 - lse).float().cpu()  # [S, V]
    if want_h23:
        out["h23"] = (o.hidden_states[H_LAYER + 1][0,
                  suffix_start: suffix_start + suffix_len].cpu().float().numpy())
    return out


def kl_positions(lp_a, lp_b):
    """KL(p_a ‖ p_b) на каждой позиции: общий носитель полного словаря,
    ε-floor 1e-30 на p, logsumexp fp64 (в fwd), KL клампится в ≥ 0 (TZ §8)."""
    la = np.asarray(lp_a, dtype=np.float64)
    lb = np.asarray(lp_b, dtype=np.float64)
    pa = np.maximum(np.exp(la), 1e-30)
    lbe = np.log(np.maximum(np.exp(lb), 1e-30))
    lae = np.log(pa)
    kl = (pa * (lae - lbe)).sum(axis=1)
    return np.maximum(kl, 0.0)


# ----------------------------- окна + per-doc значения (TZ §3) -----------------------------


def window_pos(lo, hi, D, metric):
    """Доступные d окна: CE определён на p ≤ Tc-2 ⇒ d ≤ D-1; KL — на всех d ≤ D
    (распределение logits существует на последней позиции)."""
    hi_eff = (D - 1) if metric == "CE" else D
    hi_eff = min(hi, hi_eff) if hi is not None else hi_eff
    if hi_eff < lo:
        return []
    return list(range(lo, hi_eff + 1))


def cell_dvals(ce_a, ce_b, kl_arr, cut, La, Lb, ds, metric):
    """Per-doc значения клетки: среднее по d окна (TZ §4: 32 значения на ячейку).
    Возвращает (per-doc value) — среднее; пустое окно → None."""
    if not ds:
        return None
    if metric == "CE":
        v = [ce_a[cut + La + d] - ce_b[cut + Lb + d] for d in ds]
    else:
        v = [float(kl_arr[d]) for d in ds]
    return float(np.mean(v))


def L_of(tag, n):
    """Длина блока условия: ctrl = 0; self(8) = 144 (72×2, TZ §2); остальное — 9n."""
    if tag == "ctrl":
        return 0
    if tag == "self":
        return 144
    return 9 * n


def pair_per_doc(ce_data, kl_data, docs, a, b, n, metric):
    """Per-doc значения пары (a,b) дозы n во ВСЕХ окнах (primary cut).
    Возвращает {V: [32 значений]}; окно без позиций у дока → None в списке."""
    out = {}
    for V, lo, hi in WINDOWS:
        vals = []
        for doc in docs:
            _T, cut, D = doc["T"], doc["cut"], doc["D"]
            nk_a = 0 if a == "ctrl" else n
            nk_b = 0 if b == "ctrl" else n
            ce_a = ce_data[(doc["name"], "primary", a, nk_a)]
            ce_b = ce_data[(doc["name"], "primary", b, nk_b)]
            ds = window_pos(lo, hi, D, metric)
            vals.append(cell_dvals(ce_a, ce_b,
                                   kl_data.get((a, b, n, doc["name"], "primary")),
                                   cut, L_of(a, n), L_of(b, n), ds, metric))
        out[V] = vals
    return out


def _spos_vals(ce_data, kl_data, docs, lo, hi, metric):
    """Per-doc среднее self(8)−ctrl на окне [lo, hi] (d-координаты) — r1.5 (CSPOS).
    Тот же рецепт, что pair_per_doc, но для произвольного окна (не V1..V4)."""
    vals = []
    for doc in docs:
        _T, cut, D = doc["T"], doc["cut"], doc["D"]
        ds = window_pos(lo, hi, D, metric)
        if metric == "CE":
            ce_a = ce_data[(doc["name"], "primary", "self", 8)]
            ce_b = ce_data[(doc["name"], "primary", "ctrl", 0)]
            vals.append(cell_dvals(ce_a, ce_b, None, cut, 144, 0, ds, "CE"))
        else:
            kl_arr = kl_data.get(("self", "ctrl", 8, doc["name"], "primary"))
            vals.append(cell_dvals(None, None, kl_arr, cut, 144, 0, ds, "KL"))
    return vals


# ----------------------------- машина вердиктов (TZ §5) -----------------------------


V_ALL = ["V1", "V2", "V3", "V4"]
V_234 = ["V2", "V3", "V4"]
PAIR_NAMES = ["loop_text", "loop_P2", "loop_shuf"]


def machine_verdict(pair_pass, ctrl_pass, controls,
                    holm_pair_pass=None, holm_ctrl_pass=None, all_nan=False) -> tuple:
    """TZ §5 (порядок веток фиксирован).
    pair_pass: {pair: {V: (ce_pass, kl_pass)}} — raw-проход (вход машины).
    holm_*: то же — прошедшие после Holm (ветки 4-5, r1.3 п.5); None → raw (LODO).
    controls: {s_pos, s_cal, s_null}. Возвращает (verdict, info)."""
    if all_nan:
        return "INCONCLUSIVE", {"reason": "degenerate: все клетки NaN"}
    if not (controls["s_pos"] and controls["s_cal"] and controls["s_null"]):
        bad = [k for k in ("s_pos", "s_cal", "s_null") if not controls[k]]
        return "INCONCLUSIVE", {"reason": "контроль(и) не пройдены: " + ",".join(bad)}

    def anyw(pr, ws):
        for V in ws:
            ce, kl = pr.get(V, (False, False))
            if ce or kl:
                return True
        return False

    # ветка 2: NO_EFFECT
    if not any(anyw(pair_pass[p], V_ALL) for p in PAIR_NAMES):
        return "NO_EFFECT", {}
    # ветка 3: SEAM_ONLY (r1.2 B1: все три пары только в V1)
    if all(anyw(pair_pass[p], ["V1"]) and not anyw(pair_pass[p], V_234)
           for p in PAIR_NAMES):
        return "SEAM_ONLY", {}
    hp = holm_pair_pass if holm_pair_pass is not None else pair_pass
    lt_h = [V for V in V_234 if any(hp.get("loop_text", {}).get(V, (False, False)))]
    if lt_h:
        p2_h = [V for V in V_234 if any(hp.get("loop_P2", {}).get(V, (False, False)))]
        sh_h = [V for V in V_234 if any(hp.get("loop_shuf", {}).get(V, (False, False)))]
        # ветка 4: LONG_RANGE_GENERIC
        if not p2_h and not sh_h:
            return "LONG_RANGE_GENERIC", {"loop_text_holm_windows": lt_h}
        # ветка 5: LOOP_SPECIFIC (та же окном, после Holm и margin)
        if any(V in lt_h for V in (set(p2_h) | set(sh_h))):
            return "LOOP_SPECIFIC", {"loop_text_holm_windows": lt_h,
                                     "loop_P2_holm_windows": p2_h,
                                     "loop_shuf_holm_windows": sh_h}
    # ветка 6: GENERIC_INSERTION_FOOTPRINT
    hc = holm_ctrl_pass if holm_ctrl_pass is not None else ctrl_pass
    g = {k: [V for V in V_234 if any(hc.get(k, {}).get(V, (False, False)))]
         for k in ("loop_ctrl", "text_ctrl")}
    if any(g.values()):
        return "GENERIC_INSERTION_FOOTPRINT", g
    # ветка 8: NOT_RESOLVED
    return "NOT_RESOLVED", {"note": "ни одна ветка не выполнена (включая «дыру») — "
                                    "публикуется как есть, без интерпретации"}


def run_calibration():
    """Калибровка машины ДО прогона (TZ §5 обязательна, отдельный артефакт;
    B1/B2): на синтетических сторах правило §5 обязано дать ВСЕ ветки."""
    _check_sign_thresholds()
    _check_holm_thresholds()
    T = (True, False)
    F = (False, False)
    OKC = {"s_pos": True, "s_cal": True, "s_null": True}
    full = {V: F for V in V_ALL}

    def pairs(**kw):
        out = {}
        for p in PAIR_NAMES + ["loop_ctrl", "text_ctrl"]:
            out[p] = dict(full)
        for p, d in kw.items():
            out[p] = dict(d)
        return out

    scenarios = [
        dict(name="null", expected="NO_EFFECT",
             pair_pass=pairs(), ctrl_pass=pairs(), controls=OKC, holm=None,
             note="нулевой стор → NO_EFFECT"),
        dict(name="long_range_generic", expected="LONG_RANGE_GENERIC",
             pair_pass=pairs(loop_text={"V2": T, "V3": T}),
             ctrl_pass=pairs(), controls=OKC,
             holm={"loop_text": {"V2": T, "V3": T}},
             note="только loop−text в V2..V4 → LONG_RANGE_GENERIC"),
        dict(name="loop_specific", expected="LOOP_SPECIFIC",
             pair_pass=pairs(loop_text={"V2": T, "V3": T},
                             loop_P2={"V2": T}),
             ctrl_pass=pairs(), controls=OKC,
             holm={"loop_text": {"V2": T, "V3": T}, "loop_P2": {"V2": T}},
             note="loop−text + loop−P2 в том же окне → LOOP_SPECIFIC"),
        dict(name="hole_not_resolved", expected="NOT_RESOLVED",
             pair_pass=pairs(loop_text={"V2": T}, loop_P2={"V3": T}),
             ctrl_pass=pairs(), controls=OKC,
             holm={"loop_text": {"V2": T}, "loop_P2": {"V3": T}},
             note="«дыра»: пары проходят в разных окнах → NOT_RESOLVED"),
        dict(name="seam_only", expected="SEAM_ONLY",
             pair_pass=pairs(loop_text={"V1": T}, loop_P2={"V1": T},
                             loop_shuf={"V1": T}),
             ctrl_pass=pairs(), controls=OKC,
             holm=None,
             note="шов (только V1) → SEAM_ONLY (B1-регрессия: прежнее «V2..V4» "
                  "в ветке 2 давало NO_EFFECT)"),
        dict(name="generic_footprint", expected="GENERIC_INSERTION_FOOTPRINT",
             pair_pass=pairs(loop_text={"V2": T}),
             ctrl_pass=pairs(loop_ctrl={"V3": T}), controls=OKC,
             holm={"loop_text": {"V2": F}, "loop_ctrl": {"V3": T}},
             note="контраст с ctrl: loop−text raw-проход не выжил Holm, "
                  "ctrl-пара (loop−ctrl) прошла → GENERIC_INSERTION_FOOTPRINT"),
        dict(name="inconclusive_controls", expected="INCONCLUSIVE",
             pair_pass=pairs(), ctrl_pass=pairs(),
             controls={"s_pos": False, "s_cal": True, "s_null": True},
             holm=None, note="провал S-pos → INCONCLUSIVE"),
        dict(name="inconclusive_nan", expected="INCONCLUSIVE",
             pair_pass=None, ctrl_pass=None, controls=OKC, holm=None,
             all_nan=True, note="дегенеративный случай (все NaN) → INCONCLUSIVE"),
    ]
    results = []
    ok = True
    for sc in scenarios:
        if sc.get("pair_pass") is not None:
            v, info = machine_verdict(sc["pair_pass"], sc["ctrl_pass"], sc["controls"],
                                      holm_pair_pass=sc["holm"],
                                      holm_ctrl_pass=sc["holm"] if sc["holm"] else None)
        else:
            v, info = machine_verdict({}, {}, sc["controls"], all_nan=sc["all_nan"])
        got_ok = (v == sc["expected"])
        ok = ok and got_ok
        results.append(dict(name=sc["name"], expected=sc["expected"], got=v,
                            ok=got_ok, info=info, note=sc["note"]))
        logline(f"calib: {sc['name']}: expected {sc['expected']}, got {v} "
                f"{'OK' if got_ok else 'FAIL'}")
    art = dict(machine=MACHINE, tz="docs/dynamic/TZ_AT8_4.md (r1.2+r1.3+r1.4+r1.5)",
               rule="TZ §5 (ветки 1-8, порядок фиксирован)",
               scenarios=results, all_pass=ok,
               done_marker="AT8_4_CALIB_DONE",
               created_at=datetime.now(timezone.utc).isoformat())
    _dump_json_atomic(art, CALIB)
    if not ok:
        raise SystemExit("калибровка машины: не все ветки — стоп (TZ §5)")
    logline("AT8_4_CALIB_DONE (все ветки машины получены на синтетике)")
    return art


# ----------------------------- статфаза (TZ §4-§7) -----------------------------


def _pass_structure(ce_data, kl_data, docs_sub, margins, testable_map):
    """raw-проход 5 семейств + 2 ctrl-пары на подмножестве доков (k-порог через
    p_sign < α — TZ-формула: p_sign + margin + направление).
    Возвращает (pair_pass, ctrl_pass, cells)."""
    families = {
        "loop_P2": ("loop", "P2"),
        "loop_shuf": ("loop", "shuf"),
        "loop_text": ("loop", "text"),
        "loop_ctrl": ("loop", "ctrl"),
        "text_ctrl": ("text", "ctrl"),
    }
    pair_pass = {p: {} for p in families}
    cells = {}
    for pname, (a, b) in families.items():
        fam = {}
        for n in DOSES:
            cew = pair_per_doc(ce_data, kl_data, docs_sub, a, b, n, "CE")
            klw = pair_per_doc(ce_data, kl_data, docs_sub, a, b, n, "KL")
            for V, _, _ in WINDOWS:
                tested = testable_map[(V, "CE")] or testable_map[(V, "KL")]
                if not tested:
                    fam[f"{n}|{V}"] = dict(tested=False, ce_pass=False,
                                           kl_pass=False, raw_pass=False)
                    pair_pass[pname][V] = (False, False)
                    continue
                cv = [x for x in cew[V] if x is not None]
                kv = [x for x in klw[V] if x is not None]
                cs = cell_stats(cv)
                ks = cell_stats(kv)
                mce = margins[V]["margin_ce"]
                mkl = margins[V]["margin_kl"]
                ce_pass = (cs["p_sign"] < ALPHA and cs["mean"] is not None
                           and cs["mean"] < 0.0 and abs(cs["mean"]) >= mce)
                kl_pass = (ks["p_sign"] < ALPHA and ks["mean"] is not None
                           and abs(ks["mean"]) >= mkl)
                fam[f"{n}|{V}"] = dict(
                    tested=True, dose=n,
                    ce=dict(n=cs["n"], k_pos=cs["k_pos"], k_neg=cs["k_neg"],
                            mean=cs["mean"], median=cs["median"],
                            p_sign=cs["p_sign"], wilcoxon_p=cs["wilcoxon_p"],
                            ci=boot_ci(cv)),
                    kl=dict(n=ks["n"], k_pos=ks["k_pos"], k_neg=ks["k_neg"],
                            mean=ks["mean"], median=ks["median"],
                            p_sign=ks["p_sign"], wilcoxon_p=ks["wilcoxon_p"],
                            ci=boot_ci(kv)),
                    margin_ce=mce, margin_kl=mkl,
                    ce_pass=ce_pass, kl_pass=kl_pass,
                    raw_pass=ce_pass or kl_pass)
                pair_pass[pname][V] = (ce_pass, kl_pass)
        cells[pname] = fam
    ctrl_pass = {"loop_ctrl": pair_pass["loop_ctrl"],
                 "text_ctrl": pair_pass["text_ctrl"]}
    return pair_pass, ctrl_pass, cells


def _tertiary_q(h23_data, docs):
    """Tertiary q(d): top-32 SVD basis on the first 16 docs,
    capture on the other 16 (TZ section 3; L23, r1.3 p.4)."""
    basis_docs = docs[:16]
    cap_docs = docs[16:]
    rows = []
    for doc in basis_docs:
        c, l16 = h23_data[doc["name"]]
        for d in range(doc["D"] + 1):
            rows.append(l16[d] - c[d])
    M = np.asarray(rows, dtype=np.float64)
    _, Svals, Vt = np.linalg.svd(M, full_matrices=False)
    V32 = Vt[:R_Q].T
    per = {}
    for doc in cap_docs:
        c, l16 = h23_data[doc["name"]]
        row = l16 - c
        nrm = np.linalg.norm(row, axis=1)
        proj2 = ((row @ V32) ** 2).sum(axis=1)
        cap_d = proj2 / np.maximum(nrm ** 2, 1e-24)
        drow = {}
        for V, lo, hi in WINDOWS:
            ds = [d for d in range(doc["D"] + 1)
                  if lo <= d <= (hi if hi is not None else doc["D"])]
            if not ds:
                continue
            drow[V] = float(np.median([cap_d[d] for d in ds if nrm[d] > 1e-12]))
        per[doc["name"]] = drow
    gate = {}
    for V, _, _ in WINDOWS:
        med = [per[doc["name"]][V] for doc in cap_docs
               if V in per[doc["name"]]]
        gate[V] = dict(median_capture=float(np.median(med)) if med else None,
                       ok=bool(med) and float(np.median(med)) >= CAPTURE_MIN)
    tertiary = dict(
        basis_docs=[d["name"] for d in basis_docs],
        capture_docs=[d["name"] for d in cap_docs],
        layer=H_LAYER, rank=R_Q,
        top_singular_values=[float(x) for x in Svals[:R_Q]],
        per_doc_capture=per, gate=gate,
        basis_used=all(u["ok"] for u in gate.values()) if gate else False,
        capture_note=("нет capture-доков (смок, n_docs<16) — базис не используется (TZ §3)"
                      if not cap_docs else
                      ("ok: все окна capture ≥ 0.5"
                       if all(u["ok"] for u in gate.values()) else
                       f"capture < {CAPTURE_MIN} в окнах "
                       f"{[V for V in V_NAMES if not gate[V]['ok']]} — базис не используется (TZ §3)")),
        note="q(d) в базисе top-32 главных направлений δh = h23(loop(16)) − h23(ctrl) "
             "на 16 доках; capture на других 16; capture ≥ 0.5 обязателен, иначе "
             "базис не используется и это фиксируется (TZ §3; слой L23 — r1.3 п.4)")
    return tertiary




def compute_stats(ce_data, kl_data, h23_data, docs, tertiary_override=None,
                  mmode="full"):
    """Вся статфаза. Порядок «null → контрасты» фиксирован (TZ §4.4): сначала
    S-null таблица + margins, только потом контрасты. Возвращает (stats,
    margins_art). mmode — для margins-полей (r1.5/B3)."""
    # ---------- S-null (text − textB): ДО контрастов ----------
    snull = {}
    for V, lo, hi in WINDOWS:
        for n in DOSES:
            ce_vals = pair_per_doc(ce_data, kl_data, docs, "text", "textB", n, "CE")[V]
            kl_vals = pair_per_doc(ce_data, kl_data, docs, "text", "textB", n, "KL")[V]
            snull[f"{V}|{n}"] = dict(
                ce=cell_stats([v for v in ce_vals if v is not None]),
                kl=cell_stats([v for v in kl_vals if v is not None]),
                ce_per_doc=ce_vals, kl_per_doc=kl_vals)
    margins = {}
    for V, _, _ in WINDOWS:
        mces = [abs(snull[f"{V}|{n}"]["ce"]["mean"]) for n in DOSES
                if snull[f"{V}|{n}"]["ce"]["mean"] is not None]
        mcls = [abs(snull[f"{V}|{n}"]["kl"]["mean"]) for n in DOSES
                if snull[f"{V}|{n}"]["kl"]["mean"] is not None]
        if not mces or not mcls:
            raise SystemExit(f"margins: нет S-null значений для {V} — стоп")
        margins[V] = dict(margin_ce=max(MARGIN_CE0, max(mces)),
                          margin_kl=max(MARGIN_KL0, max(mcls)))
    # S-null прохождение (r1.2 B2: ≤1 значимой клетки из 12, отдельно CE/KL;
    # сырая значимость = k ≥ 23 (любой знак) И p_sign < 0.05)
    n_sig_ce = n_sig_kl = 0
    sig_cells = []
    for V in V_234:
        for n in DOSES:
            c = snull[f"{V}|{n}"]["ce"]
            k = snull[f"{V}|{n}"]["kl"]
            if max(c["k_pos"], c["k_neg"]) >= 23 and c["p_sign"] < ALPHA:
                n_sig_ce += 1
                sig_cells.append(f"CE {V}|{n}")
            if max(k["k_pos"], k["k_neg"]) >= 23 and k["p_sign"] < ALPHA:
                n_sig_kl += 1
                sig_cells.append(f"KL {V}|{n}")
    # r1.3 (TZ §6.2 дословно): sign-гейт на 12 CE- и 12 KL-клетках
    s_null_pass_r13 = (n_sig_ce <= SNULL_MAX_SIG and n_sig_kl <= SNULL_MAX_SIG)
    # r1.4 (TZ patch r1.4): sign-гейт только на 8 CE-клетках (V2..V4 × 4 дозы).
    # KL-метрика неотрицательна (KL(p_a‖p_b) ≥ 0): дословный sign-test деградирует
    # в non-zero-тест (per-cell α≈1), а TZ-собственный FPR-расчёт Binom(12, 0.0201)
    # валиден только для знакового теста. Величина KL-нуля зафиксирована margin_KL
    # (TZ §4.4) — это и есть реальный контроль KL-канала.
    s_null_pass_r14 = (n_sig_ce <= SNULL_MAX_SIG)
    family_fpr_r13 = float(binom_sf(2, 12, 0.0201))  # P(≥2 из 12) при Binom(12, 0.0201)
    family_fpr_r14 = float(binom_sf(2, 8, 0.0201))   # P(≥2 из 8) при Binom(8, 0.0201)
    margins_art = dict(
        rule="TZ §4.4: margin_CE(V) = max(0.05, max_n |Δ̄CE_S-null(V)|); "
             "margin_KL(V) = max(0.02, max_n |Δ̄KL_S-null(V)|)",
        snull_table={k: {"ce": {kk: vv for kk, vv in v["ce"].items()},
                         "kl": {kk: vv for kk, vv in v["kl"].items()}}
                     for k, v in snull.items()},
        margins=margins,
        s_null_check=dict(n_sig_ce=n_sig_ce, n_sig_kl=n_sig_kl,
                          max_sig=SNULL_MAX_SIG,
                          sig_cells=sig_cells,
                          ok_r13=bool(s_null_pass_r13),
                          ok_r14=bool(s_null_pass_r14),
                          family_fpr_r13=family_fpr_r13,
                          family_fpr_r14=family_fpr_r14,
                          note="r1.3: семейный FPR = P(≥2 из 12) при Binom(12, 0.0201) "
                               "≈ 2.3 %; r1.4: sign-гейт только на 8 CE-клетках "
                               "(FPR ≈ 1.0 %), KL-клетки вне sign-гейта "
                               "(неотрицательная метрика — TZ patch r1.4)"),
        mode=mmode,
        n_docs=len(docs),
        margins_provisional=bool(len(docs) < N_DOCS),  # r1.5/B3: н=2 — вакуумный s_null_check
        written_before_contrasts=True,
        created_at=datetime.now(timezone.utc).isoformat())
    _dump_json_atomic(margins_art, MARGINS)
    logline(f"margins: CE {['%.4f' % margins[v]['margin_ce'] for v in V_NAMES]} "
            f"KL {['%.4f' % margins[v]['margin_kl'] for v in V_NAMES]} "
            f"(S-null: CE {n_sig_ce}/8, KL {n_sig_kl}/12 значимых — "
            f"r1.3 {'pass' if s_null_pass_r13 else 'FAIL'}, "
            f"r1.4 {'pass' if s_null_pass_r14 else 'FAIL'})")

    # ---------- S-pos (self(8) − ctrl): r1.5 — на CSPOS (поддержка сигнала
    # копии, TZ r1.5 п.1); r1.4/r1.3 — на V4 ----------
    n_docs = len(docs)
    sst = cell_stats([v for v in _spos_vals(ce_data, kl_data, docs,
                                            CSPOS_LO, CSPOS_HI, "CE")
                      if v is not None])
    sst_kl = cell_stats([v for v in _spos_vals(ce_data, kl_data, docs,
                                               CSPOS_LO, CSPOS_HI, "KL")
                         if v is not None])
    sst_v4 = cell_stats([v for v in pair_per_doc(ce_data, kl_data, docs,
                                                 "self", "ctrl", 8, "CE")["V4"]
                         if v is not None])
    sst_kl_v4 = cell_stats([v for v in pair_per_doc(ce_data, kl_data, docs,
                                                    "self", "ctrl", 8, "KL")["V4"]
                            if v is not None])
    # r1.5 (TZ r1.5 п.1): гейт на CSPOS = [1, 71]; пороги без изменений
    # (23/32 и −0.5 нат, пре-рег r1.2). V4 остаётся окном Q3/Q4; для S-pos —
    # дескриптор (сигнал на V4 разбавлен 63:8 — ревью r3 B1).
    s_pos_pass_r15 = (sst["k_neg"] >= SPOS_K and sst["mean"] is not None
                      and sst["mean"] <= -SPOS_CE)
    # r1.4: S-pos на V4 (CE; KL-суб-чек убран — неотрицательная метрика).
    s_pos_pass_r14 = (sst_v4["k_neg"] >= SPOS_K and sst_v4["mean"] is not None
                      and sst_v4["mean"] <= -SPOS_CE)
    # r1.3 (TZ §6.1 дословно): V4 CE + KL-суб-чек (дескриптор-вердикт).
    s_pos_pass_r13 = (sst_v4["k_neg"] >= SPOS_K and sst_kl_v4["k_neg"] >= SPOS_K
                      and sst_v4["mean"] is not None and sst_v4["mean"] <= -SPOS_CE)
    logline(f"S-pos r1.5 (CSPOS d=1..71): k_CE={sst['k_neg']}/{n_docs}, "
            f"Δ̄CE={sst['mean'] and round(sst['mean'], 4)} нат, "
            f"k_KL={sst_kl['k_neg']}/{n_docs} (дескриптор) — "
            f"{'PASS' if s_pos_pass_r15 else 'FAIL'} "
            f"(нужно ≥{SPOS_K}/{n_docs} и ≤−{SPOS_CE})")
    logline(f"S-pos r1.4/r1.3 (V4): k_CE={sst_v4['k_neg']}/{n_docs}, "
            f"k_KL={sst_kl_v4['k_neg']}/{n_docs} (дескриптор), "
            f"Δ̄CE={sst_v4['mean'] and round(sst_v4['mean'], 4)} — "
            f"r1.3 {'PASS' if s_pos_pass_r13 else 'FAIL'}, "
            f"r1.4 {'PASS' if s_pos_pass_r14 else 'FAIL'}")

    # ---------- S-cal (пол из S-null; TZ §7) ----------
    s_cal, s_cal_pass = {}, True
    for V, _, _ in WINDOWS:
        per_cell, n_pass = {}, 0
        for n in DOSES:
            null_abs = [abs(v) for v in snull[f"{V}|{n}"]["ce_per_doc"]
                        if v is not None]
            floor = float(np.percentile(null_abs, 95))  # in-sample, 32 значения
            cnt = sum(1 for v in null_abs if v > floor)
            per_cell[str(n)] = dict(floor=floor, n_pass=cnt)
            n_pass += cnt
        s_cal[V] = dict(cells=per_cell, n_pass_of_128=n_pass,
                        ok=bool(n_pass <= SCAL_MAX))
        s_cal_pass = s_cal_pass and n_pass <= SCAL_MAX
    oos = {}
    half = len(docs) // 2
    for V, _, _ in WINDOWS:
        per = {}
        for n in DOSES:
            vals = snull[f"{V}|{n}"]["ce_per_doc"]
            a = [abs(v) for v in vals[:half] if v is not None]
            b = [abs(v) for v in vals[half:] if v is not None]
            f16 = float(np.percentile(a, 95))
            per[str(n)] = dict(floor_from_first16=f16,
                               n_pass_last16=sum(1 for v in b if v > f16))
        oos[V] = per
    s_cal["oos_diag"] = oos
    logline(f"S-cal: pass={s_cal_pass} "
            f"(per window: {[s_cal[v]['n_pass_of_128'] for v in V_NAMES]} ≤ {SCAL_MAX}/128)")

    # ---------- окна: тестируемость (≥ N позиций у всех доков) ----------
    testable_map = {}
    for V, lo, hi in WINDOWS:
        for metric in ("CE", "KL"):
            testable_map[(V, metric)] = all(
                len(window_pos(lo, hi, d["D"], metric)) >= N_WIN for d in docs)
    logline("тестируемые окна (N=%d): CE %s / KL %s (V1 не тестируется — "
            "4 позиции < 8; r1.3 п.3)" % (
                N_WIN,
                [v for v in V_NAMES if testable_map[(v, "CE")]],
                [v for v in V_NAMES if testable_map[(v, "KL")]]))

    # ---------- контрасты + Holm-16 ----------
    pair_pass, ctrl_pass, cells = _pass_structure(
        ce_data, kl_data, docs, margins, testable_map)
    holm_map = {}
    for pname in ("loop_P2", "loop_shuf", "loop_text", "loop_ctrl", "text_ctrl"):
        pvals = {c: (cells[pname][c]["ce"]["p_sign"]
                     if cells[pname][c].get("tested") else None)
                 for c in cells[pname]}
        hp = holm_pass(pvals, m_total=16)
        holm_map[pname] = hp
        for c in cells[pname]:
            cells[pname][c]["holm_pass"] = (c in hp) and cells[pname][c]["raw_pass"]
    logline("holm-16: " + ", ".join(
        f"{p}={sorted(holm_map[p])}" for p in holm_map))

    # ---------- машина (r1.5 первичный; r1.4/r1.3 — из того же стора, TZ r1.5 п.2) ----------
    controls_r15 = dict(s_pos=bool(s_pos_pass_r15), s_cal=bool(s_cal_pass),
                        s_null=bool(s_null_pass_r14))
    controls_r14 = dict(s_pos=bool(s_pos_pass_r14), s_cal=bool(s_cal_pass),
                        s_null=bool(s_null_pass_r14))
    controls_r13 = dict(s_pos=bool(s_pos_pass_r13), s_cal=bool(s_cal_pass),
                        s_null=bool(s_null_pass_r13))
    holm_pair_pass = {}
    for pname in ("loop_text", "loop_P2", "loop_shuf"):
        holm_pair_pass[pname] = {}
        for c, cell in cells[pname].items():
            V = c.split("|")[1]
            hp = bool(cell["holm_pass"])
            holm_pair_pass[pname][V] = (hp, hp)
    holm_ctrl_pass = {}
    for pname in ("loop_ctrl", "text_ctrl"):
        holm_ctrl_pass[pname] = {}
        for c, cell in cells[pname].items():
            V = c.split("|")[1]
            hp = bool(cell["holm_pass"])
            holm_ctrl_pass[pname][V] = (hp, hp)
    verdict, vinfo = machine_verdict(pair_pass, ctrl_pass, controls_r15,
                                     holm_pair_pass=holm_pair_pass,
                                     holm_ctrl_pass=holm_ctrl_pass)
    verdict_r14, vinfo_r14 = machine_verdict(pair_pass, ctrl_pass, controls_r14,
                                             holm_pair_pass=holm_pair_pass,
                                             holm_ctrl_pass=holm_ctrl_pass)
    verdict_r13, vinfo_r13 = machine_verdict(pair_pass, ctrl_pass, controls_r13,
                                             holm_pair_pass=holm_pair_pass,
                                             holm_ctrl_pass=holm_ctrl_pass)
    # ---------- LODO (n=24; знак + сырой порог; Holm/margin не пересчитываются) ----------
    lodo = {}
    lodo_r14 = {}
    lodo_r13 = {}
    domain_dependent = False
    domain_dependent_r14 = False
    domain_dependent_r13 = False
    for d0 in DOMAIN_ORDER:
        docs24 = [d for d in docs if d["domain"] != d0]
        tm24 = {}
        for V, lo, hi in WINDOWS:
            for metric in ("CE", "KL"):
                tm24[(V, metric)] = all(
                    len(window_pos(lo, hi, d["D"], metric)) >= N_WIN
                    for d in docs24)
        pp24, cp24, _ = _pass_structure(ce_data, kl_data, docs24, margins, tm24)
        v24, _ = machine_verdict(pp24, cp24, controls_r15,
                                 holm_pair_pass=None, holm_ctrl_pass=None)
        v24_r14, _ = machine_verdict(pp24, cp24, controls_r14,
                                     holm_pair_pass=None, holm_ctrl_pass=None)
        v24_r13, _ = machine_verdict(pp24, cp24, controls_r13,
                                     holm_pair_pass=None, holm_ctrl_pass=None)
        same = (v24 == verdict)
        domain_dependent = domain_dependent or (not same)
        lodo[d0] = dict(n=24, verdict=v24, same_as_base=same)
        lodo_r14[d0] = dict(n=24, verdict=v24_r14,
                            same_as_base=(v24_r14 == verdict_r14))
        lodo_r13[d0] = dict(n=24, verdict=v24_r13,
                            same_as_base=(v24_r13 == verdict_r13))
        domain_dependent_r14 = domain_dependent_r14 or (v24_r14 != verdict_r14)
        domain_dependent_r13 = domain_dependent_r13 or (v24_r13 != verdict_r13)
    if domain_dependent:
        verdict_out = "DOMAIN_DEPENDENT"
        vinfo["base_verdict"] = verdict
        vinfo["lodo"] = lodo
        vinfo["note"] = "вердикт меняется при leave-one-domain-out — публикуется " \
                        "вместе с базовым (TZ §5.7)"
    else:
        verdict_out = verdict
    verdict_r14_out = ("DOMAIN_DEPENDENT" if domain_dependent_r14 else verdict_r14)
    verdict_r13_out = ("DOMAIN_DEPENDENT" if domain_dependent_r13 else verdict_r13)
    logline(f"машина r1.5: {verdict_out} (controls: {controls_r15}); "
            f"r1.4: {verdict_r14_out} (controls: {controls_r14}); "
            f"r1.3: {verdict_r13_out} (controls: {controls_r13}); "
            f"LODO: {lodo}, DOMAIN_DEPENDENT r1.5/r1.4/r1.3 = "
            f"{domain_dependent}/{domain_dependent_r14}/{domain_dependent_r13}")

    # ---------- Q4 (описательно): профиль Δ̄CE(d) loop(16)−text(16) ----------
    D_max = max(d["D"] for d in docs)
    prof = []
    for dpos in range(D_max):
        vals = []
        for doc in docs:
            if dpos > doc["D"] - 1:
                continue
            ca = ce_data[(doc["name"], "primary", "loop", 16)]
            cb = ce_data[(doc["name"], "primary", "text", 16)]
            vals.append(ca[doc["cut"] + 144 + dpos] - cb[doc["cut"] + 144 + dpos])
        if vals:
            prof.append(float(np.mean(vals)))
    windows_prof = {}
    for V, lo, hi in WINDOWS:
        hi_eff = hi if hi is not None else D_max - 1
        seg = [prof[d] for d in range(lo, min(hi_eff, len(prof) - 1) + 1)]
        windows_prof[V] = float(np.mean(seg)) if seg else None
    ds_arr = np.arange(len(prof))
    y = np.asarray(prof, dtype=float)
    best = None
    for lam in np.logspace(-0.5, 3.0, 400):
        e = np.exp(-ds_arr / lam)
        a = float((y * e).sum() / (e * e).sum())
        ss = float(((y - a * e) ** 2).sum())
        if best is None or ss < best[1]:
            best = (float(lam), ss, a)
    if best is None:
        raise SystemExit("Q4 fit: нет лучшего λ — стоп")
    lam, ss_res, a_fit = best
    ss_tot = float(((y - y.mean()) ** 2).sum())
    q4 = dict(pair="loop(16) − text(16)", profile_per_d=prof,
              per_window=windows_prof,
              fit=dict(a=a_fit, lam=lam,
                       r2=(1 - ss_res / ss_tot) if ss_tot > 0 else None,
                       note="Δ(d) = a·exp(−d/λ); описательно, вердикта по λ нет (TZ §5)"))

    # ---------- Q5 (report_only, n=8) ----------
    q5_out = {}
    q5_set = set(Q5_DOCS)
    for cl in Q5_CUTS:
        for (a, b) in (("loop", "text"), ("loop", "P2"), ("loop", "shuf")):
            for V, lo, hi in WINDOWS:
                vals = []
                for doc in docs:
                    if doc["name"] not in q5_set:
                        continue
                    if (doc["name"], cl, a, 8) not in ce_data:
                        continue
                    Td = doc["T"]
                    qcut = Td // 4 if cl == "T//4" else 3 * Td // 4
                    Dq = Td - qcut - 1
                    ds = window_pos(lo, hi, Dq, "CE")
                    if len(ds) < N_WIN:
                        continue
                    ca = ce_data[(doc["name"], cl, a, 8)]
                    cb = ce_data[(doc["name"], cl, b, 8)]
                    vals.append(cell_dvals(ca, cb, None, qcut,
                                           L_of(a, 8), L_of(b, 8), ds, "CE"))
                if not vals:
                    continue
                st = cell_stats(vals)
                q5_out[f"{cl}|{a}-{b}|{V}"] = dict(
                    n=st["n"], k_pos=st["k_pos"], k_neg=st["k_neg"],
                    mean=st["mean"], p_sign=st["p_sign"], report_only=True)

    # ---------- rand vs text(16), V1 (report_only, r1.2 B6) ----------
    rv = [x for x in pair_per_doc(ce_data, kl_data, docs, "rand", "text", 16,
                                  "CE")["V1"] if x is not None]
    rand_vs_text = dict(window="V1", pair="rand − text(16)",
                        ce=cell_stats(rv), report_only=True,
                        note="«прибор видит случайный блок» — публикуется, в "
                             "вердикт и гейты не входит (r1.2 B6)")

    # ---------- S-spec (one(16) − shuf(16), диагностика) ----------
    sspec = {}
    for V, lo, hi in WINDOWS:
        cv = [x for x in pair_per_doc(ce_data, kl_data, docs, "one", "shuf", 16,
                                      "CE")[V] if x is not None]
        kv = [x for x in pair_per_doc(ce_data, kl_data, docs, "one", "shuf", 16,
                                      "KL")[V] if x is not None]
        sspec[V] = dict(ce=cell_stats(cv), kl=cell_stats(kv),
                        note="S-spec — диагностика, в вердикт не входит (TZ §6.3)")

    # ---------- bag(16) vs loop(16) (report_only, CE; bag вне заморож. списка пар) ----------
    bag_out = {}
    for V, lo, hi in WINDOWS:
        cv = [x for x in pair_per_doc(ce_data, kl_data, docs, "bag", "loop", 16,
                                      "CE")[V] if x is not None]
        bag_out[V] = dict(ce=cell_stats(cv), report_only=True)



    # ---------- tertiary q(d) (L23, r1.3 p.4) ----------
    if tertiary_override is not None:
        tertiary = tertiary_override
    else:
        tertiary = _tertiary_q(h23_data, docs)
    stats = dict(
        snull=snull, margins=margins, s_null_check=margins_art["s_null_check"],
        s_pos=dict(ce_cspos=sst, kl_cspos=sst_kl,
                   ce_v4=sst_v4, kl_v4=sst_kl_v4,
                   ok_r13=bool(s_pos_pass_r13), ok_r14=bool(s_pos_pass_r14),
                   ok_r15=bool(s_pos_pass_r15),
                   required_r15=f"k_neg≥{SPOS_K}/{n_docs} и Δ̄CE≤−{SPOS_CE} на "
                                f"CSPOS=[1,71] (r1.5: окно = поддержка сигнала "
                                f"копии; пороги без изм.)",
                   required_r14=f"k_neg≥{SPOS_K}/{n_docs} и Δ̄CE≤−{SPOS_CE} на V4 "
                                f"(CE; r1.4: KL-суб-чек убран — неотрицательная метрика)"),
        s_cal=s_cal,
        controls_r15=controls_r15, controls_r14=controls_r14,
        controls_r13=controls_r13,
        testable_windows={v: {"CE": testable_map[(v, "CE")],
                              "KL": testable_map[(v, "KL")]} for v in V_NAMES},
        cells=cells, holm={p: sorted(hp) for p, hp in holm_map.items()},
        verdict=dict(verdict=verdict_out, info=vinfo, lodo=lodo,
                     domain_dependent=domain_dependent, machine=MACHINE),
        verdict_r14=dict(verdict=verdict_r14_out, info=vinfo_r14,
                         lodo=lodo_r14,
                         domain_dependent=domain_dependent_r14,
                         machine=MACHINE_R14),
        verdict_r13=dict(verdict=verdict_r13_out, info=vinfo_r13,
                         lodo=lodo_r13,
                         domain_dependent=domain_dependent_r13,
                         machine=MACHINE_R13),
        q4=q4, q5=q5_out, rand_vs_text=rand_vs_text, s_spec=sspec,
        bag_report=bag_out, tertiary_q=tertiary)
    return stats, margins_art


# ----------------------------- S1 / S2 / store / claim -----------------------------


def s1_config(m):
    """TZ §7 S1: отпечаток модели."""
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
    assert full == [3, 7, 11, 15, 19, 23], f"S1: full-набор {full}"
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr(), \
        "S1: tied weights нарушены"
    return facts


def s2_check(ce_data, docs, mmode, docs_by_name):
    """TZ §7 S2: полнота стора — все (док × условие) на месте, ce длины Tc−1,
    nan нет. (logit'ы не хранятся — r1.3 п.1: per-position KL-скаляры.)"""
    n_exp = 28 * len(docs) + (80 if mmode == "full" else 0)
    if len(ce_data) != n_exp:
        raise SystemExit(f"S2: {len(ce_data)} условий != {n_exp} — стоп")
    for (name, cut, tag, n), ce in ce_data.items():
        T = docs_by_name[name]["T"]
        Tc = T + L_of(tag, n)
        if len(ce) != Tc - 1:
            raise SystemExit(f"S2: {name}|{cut}|{tag}|{n}: len(ce)={len(ce)} != "
                             f"Tc−1={Tc - 1} — стоп")
        if any(not math.isfinite(x) for x in ce):
            raise SystemExit(f"S2: {name}|{cut}|{tag}|{n}: NaN/inf в ce — стоп")


R13_NOTES = [
    "r1.3 п.1: log p на оконных позициях — транзиент в памяти; в сторе per-position "
    "KL-скаляры для замороженного списка пар + оконные агрегаты (числа вердикта "
    "идентичны; формула/носитель KL не меняются)",
    "r1.3 п.2: пул — литеральный (первые 8 пинов, замена только за T<192; S_base — "
    "отчёт в конфиге, не фильтр)",
    "r1.3 п.3: Holm-16: семья 4 дозы × 4 окна; V1 (4 позиции < N=8) не тестируется — "
    "её клетки мёртвые (m=16, эффективный порог 25/32 без изменений)",
    "r1.3 п.4: h для третичной q(d) — L23 (ТЗ слой не указывает)",
    "r1.3 п.5: «проходит» в ветках 4-5 — после Holm и margin; в 2/3/6 — raw-проход",
    "r1.3 п.6: Q5-доки = первые 2 дока каждого домена в порядке пула",
]


def build_store(docs, pool_report, p2_pick, perm_table, s8, s6, s1, wall, n_fwd,
                mmode, ce_data, kl_data, tertiary):
    """r1.5/B3: стор пишется ДО статфазы — tertiary_q приходит отдельно
    (вычисляется до стора)."""
    conds = {}
    for (name, cut, tag, n), ce in sorted(ce_data.items()):
        conds[f"{name}|{cut}|{tag}|{n}"] = ce
    kls = {}
    for (a, b, n, name, cut), arr in sorted(kl_data.items()):
        kls[f"{a}-{b}|{n}|{name}|{cut}"] = [round(float(x), 6) for x in arr]
    return dict(
        config=dict(
            pool=[{k: d[k] for k in ("name", "domain", "pin_idx", "T", "cut", "D",
                                     "sha", "s_base")} for d in docs],
            pool_report=pool_report,
            pool_fp={d: json.load(open(PINS[d]))["fp"] for d in DOMAIN_ORDER},
            phrase=PHRASE, phrase_ids=PHRASE_IDS,
            P2=p2_pick[0], P2_ids=p2_pick[1], P2_cands=P2_CANDS,
            shuf_permutations=perm_table,
            rand_block_sha256=RND_SHA,
            q5_docs=Q5_DOCS, q5_cuts=list(Q5_CUTS), q5_n=8,
            windows={w[0]: [w[1], w[2]] for w in WINDOWS},
            n_win=N_WIN,
            frozen_pairs=["loop-P2", "loop-shuf", "loop-text", "text-ctrl",
                          "loop-ctrl", "text-textB", "one(16)-shuf(16)",
                          "self(8)-ctrl", "rand-text(16)"],
            r13_notes=R13_NOTES),
        docs={d["name"]: {k: d[k] for k in ("domain", "pin_idx", "T", "cut", "D",
                                            "sha", "s_base")} for d in docs},
        conds_ce=conds,
        kl=kls,
        tertiary_q=tertiary,
        s1=s1, s6=s6, s8=s8,
        mode=mmode, wall_s=round(wall, 1), n_fwd=n_fwd,
        created_at=datetime.now(timezone.utc).isoformat())


def build_manifest(mmode, s1, store_sha, n_fwd, wall):
    man = dict(experiment="AT8_4", revision=REVISION, mode=mmode, model=MODEL,
               machine=MACHINE, machine_subrevision=1.5,  # r1.5/M3: правило 10
               model_config_sha256=sha256_file(os.path.join(MODEL, "config.json")),
               attn="sdpa", seed=2024,
               script_sha=sha256_file(_explog_file),
               pin_sha256={d: sha256_file(PINS[d]) for d in DOMAIN_ORDER},
               tz_sha256=sha256_file(TZ_PATH),
               phrase_ids=PHRASE_IDS, P2_ids=P2_IDS,
               rand_block_sha256=RND_SHA,
               s1_facts={k: v for k, v in s1.items() if k != "layer_types"},
               layer_types=s1["layer_types"],
               store_sha256=store_sha,
               n_fwd=n_fwd, wall_s=round(wall, 1),
               created_at=datetime.now(timezone.utc).isoformat())
    _dump_json_atomic(man, MANIFEST)
    return man


def build_claim(mmode, stats, store_sha, man_sha, store_registered, s6, s8,
                wall, n_fwd, p2_pick, docs):
    import platform
    try:
        import torch as _t
        tv = _t.__version__
    except Exception:
        tv = None
    claim = dict(
        experiment="AT8_4", machine=MACHINE, machine_subrevision=1.5,
        tz="docs/dynamic/TZ_AT8_4.md", tz_sha256=sha256_file(TZ_PATH),
        tz_rev="r1.2 + r1.3 + r1.4 + r1.5 (30.11)",
        mode=mmode, prev_claim=None,
        machine_env=dict(python=sys.executable,
                         python_version=platform.python_version(),
                         numpy=np.__version__,
                         torch=tv),
        verdict=stats["verdict"]["verdict"],
        verdict_info=stats["verdict"]["info"],
        verdict_r14=stats["verdict_r14"]["verdict"],
        verdict_r14_info=stats["verdict_r14"]["info"],
        verdict_r13=stats["verdict_r13"]["verdict"],
        verdict_r13_info=stats["verdict_r13"]["info"],
        controls=stats["controls_r15"],
        controls_r14=stats["controls_r14"],
        controls_r13=stats["controls_r13"],
        gates=dict(
            s1="pass",
            s2="pass (полнота стора: условия, длины ce, no-NaN)",
            s3=dict(pool_n=len(docs), docs=[d["name"] for d in docs],
                    report="full report — store config.pool_report"),
            s4="pass (P/P2-токены, sha rand-блока, P2-выбор)",
            s6=s6,
            s8="pass (" + str(len(s8)) + " строк проверок)",
            s9="pass (script_sha/model_config_sha в claim/манифесте; "
               "store_registered=" + str(store_registered) + ")"),
        margins=stats["margins"],
        s_null_check=stats["s_null_check"],
        s_pos=stats["s_pos"],
        s_cal=stats["s_cal"],
        testable_windows=stats["testable_windows"],
        cells=stats["cells"],
        holm=stats["holm"],
        lodo=stats["verdict"]["lodo"],
        lodo_r14=stats["verdict_r14"]["lodo"],
        lodo_r13=stats["verdict_r13"]["lodo"],
        domain_dependent=stats["verdict"]["domain_dependent"],
        q4=stats["q4"], q5=stats["q5"],
        rand_vs_text=stats["rand_vs_text"],
        s_spec=stats["s_spec"], bag_report=stats["bag_report"],
        tertiary_q=stats["tertiary_q"],
        P2=p2_pick,
        FROZEN32=[{k: d[k] for k in ("name", "domain", "pin_idx", "T", "cut",
                                    "D", "sha", "s_base")} for d in docs],
        r13_notes=R13_NOTES,
        store_sha256=store_sha, manifest_sha256=man_sha,
        store_registered=store_registered,
        script_sha=sha256_file(_explog_file),
        n_fwd=n_fwd, wall_s=round(wall, 1),
        finished_at=datetime.now(timezone.utc).isoformat(),
        done_marker=f"AT8_4_{ 'SMOKE' if mmode == 'smoke' else REVISION.upper()}_DONE",
        notes=["holm: p-значения семейств — p_sign CE-клетки (первичный наблюдаемый "
               "TZ §3); ветки 4-5 требуют Holm-выживания И raw-прохода (margin + "
               "направление)",
               "LODO: n=24, знак + сырой порог (18/24), Holm/margin не "
               "пересчитываются (TZ §4.1)",
               "S-cal in-sample: floor = p95 из 32 значений S-null → ожидаемо "
               "ровно 8/128 на окно (2 на (дозу, окно)); гейт ≤16/128 — защита от "
               "грубого сдвига; OOS-версия — диагностика (TZ §7)"])
    return claim


# ----------------------------- форварды (TZ §2/§8) -----------------------------


def _box_state():
    """(LA15, avail ГБ) — предусловие cost-stop v2 (TZ r1.5 п.3b): замер
    недействителен при LA15 ≥ 8 или avail < 12G (ложный стоп r2 — шторм
    LA 48→105). None — чтение не удалось (проверка пропускается)."""
    try:
        la15 = float(open("/proc/loadavg").read().split()[1])
        with open("/proc/meminfo") as f:
            avail_g = int(f.read().split("MemAvailable:")[1].split()[0]) / 1048576
        return la15, avail_g
    except Exception:
        return None


def run_forwards(m, torch, docs, seqs, mmode):
    """Форварды: 28 условий/док (×32) + Q5 8×2×5 (full) + S6 (2). Удержание
    logp: ctrl + loop(16) + shuf(16) + text(16) + текущее (≤5×127 МБ; пик
    ~1–2 ГБ, TZ §8). h23 — только ctrl и loop(16) (все доки, ~32 МБ)."""
    ce_data, kl_data, h23_data = {}, {}, {}
    n_fwd = 0
    fw_times = []   # r1.5/B2: время последнего форварда (медиана последних 10)
    t_prev = time.time()
    docs_by_name = {d["name"]: d for d in docs}
    t_fw0 = time.time()
    n_total = 28 * len(docs) + (80 if mmode == "full" else 0)

    def run(name, cut, tag, n, want_h23=False):
        nonlocal n_fwd, t_prev
        doc = docs_by_name[name]
        T = doc["T"]
        num_cut = doc["cut"] if cut == "primary" \
            else (T // 4 if cut == "T//4" else 3 * T // 4)
        L = L_of(tag, n)
        n_seq = len(seqs[(name, cut, tag, n)])
        suffix_len = min(doc["D"] + 1, n_seq - (num_cut + L))
        r = fwd(m, torch, seqs[(name, cut, tag, n)], num_cut + L, suffix_len,
                want_logp=True, want_h23=want_h23)
        ce_data[(name, cut, tag, n)] = r["ce"]
        n_fwd += 1
        now = time.time()
        fw_times.append(now - t_prev)
        t_prev = now
        return r

    # S6: replay — повторный forward одного дока bit-identical (TZ §7)
    rA = run("wiki_0", "primary", "ctrl", 0)
    rB = run("wiki_0", "primary", "ctrl", 0)
    s6 = dict(doc="wiki_0", ce_bit_identical=bool(rA["ce"] == rB["ce"]),
              n_positions=len(rA["ce"]))
    if not s6["ce_bit_identical"]:
        raise SystemExit("S6: replay не bit-identical — стоп")
    logline(f"S6: replay wiki_0 bit-identical ({len(rA['ce'])} позиций)")

    for di, doc in enumerate(docs):
        name = doc["name"]
        r = run(name, "primary", "ctrl", 0, want_h23=True)
        logp_ctrl = r["logp"]
        h23_data[name] = [r["h23"], None]
        if name == "wiki_0":
            if r["ce"] != rA["ce"]:
                raise SystemExit("S6: ctrl(wiki_0) в основном цикле != S6-ce — стоп")
        _logp_loop16_ = logp_shuf16 = logp_text16 = None
        for n in DOSES:
            r = run(name, "primary", "loop", n, want_h23=(n == 16))
            logp_loop = r["logp"]
            if n == 16:
                h23_data[name][1] = r["h23"]
                _logp_loop16 = logp_loop
            kl_data[("loop", "ctrl", n, name, "primary")] = \
                kl_positions(logp_loop, logp_ctrl)
            r = run(name, "primary", "P2", n)
            kl_data[("loop", "P2", n, name, "primary")] = \
                kl_positions(logp_loop, r["logp"])
            r = run(name, "primary", "shuf", n)
            logp_shuf = r["logp"]
            kl_data[("loop", "shuf", n, name, "primary")] = \
                kl_positions(logp_loop, logp_shuf)
            if n == 16:
                logp_shuf16 = logp_shuf
            r = run(name, "primary", "one", n)
            if n == 16:
                kl_data[("one", "shuf", 16, name, "primary")] = \
                    kl_positions(r["logp"], logp_shuf16)
            r = run(name, "primary", "text", n)
            logp_text = r["logp"]
            kl_data[("loop", "text", n, name, "primary")] = \
                kl_positions(logp_loop, logp_text)
            kl_data[("text", "ctrl", n, name, "primary")] = \
                kl_positions(logp_text, logp_ctrl)
            if n == 16:
                logp_text16 = logp_text
            r = run(name, "primary", "textB", n)
            kl_data[("text", "textB", n, name, "primary")] = \
                kl_positions(logp_text, r["logp"])
        r = run(name, "primary", "rand", 16)
        kl_data[("rand", "text", 16, name, "primary")] = \
            kl_positions(r["logp"], logp_text16)
        r = run(name, "primary", "self", 8)
        kl_data[("self", "ctrl", 8, name, "primary")] = \
            kl_positions(r["logp"], logp_ctrl)
        r = run(name, "primary", "bag", 16)  # ce only (bag вне заморож. списка пар)
        if mmode == "full":
            # cost-stop v2 (TZ r1.5 п.3): медиана последних 10 фд;
            # замер действителен только при LA15 < 8 и avail ≥ 12G;
            # стоп при прогнозе > 2× приора (11.75 с/фд, факт r1.3).
            box = _box_state()
            if box is None:
                logline("cost-stop: состояние бокса не прочитано — "
                        "проверка пропущена")
            elif box[0] >= COST_STOP_LA or box[1] < COST_STOP_AVAIL:
                logline(f"cost-stop: LA15={box[0]:.2f}, avail={box[1]:.0f}G — "
                        f"замер недействителен (нужно LA15<{COST_STOP_LA:.0f}, "
                        f"avail≥{COST_STOP_AVAIL}G); прогон продолжается")
            else:
                rate = float(np.median(fw_times[-COST_STOP_MEDIAN:]))
                est_total = rate * (n_total + 2)
                if est_total > COST_STOP_S:
                    raise SystemExit(
                        f"cost-stop v2: медиана последних {COST_STOP_MEDIAN} фд = "
                        f"{rate:.1f} с/фд → прогноз {est_total / 3600:.1f} ч > "
                        f"2× приора ({COST_STOP_S / 3600:.1f} ч, приор r1.3 = "
                        f"{COST_PRIOR_S / 3600:.2f} ч) — останов и пересмотр (TZ r1.5 п.3)")
                logline(f"cost-stop: {n_fwd}/{n_total + 2} фд, медиана-10 = "
                        f"{rate:.1f} с/фд, прогноз {est_total / 3600:.1f} ч "
                        f"(стоп >{COST_STOP_S / 3600:.1f} ч)")
        logline(f"forwards: док {di + 1}/{len(docs)} ({name}), n_fwd={n_fwd}, "
                f"wall={time.time() - t_fw0:.0f}s")

    if mmode == "full":
        q5_set = set(Q5_DOCS)
        for doc in docs:
            if doc["name"] not in q5_set:
                continue
            name, T = doc["name"], doc["T"]
            for cl in Q5_CUTS:
                _cut = T // 4 if cl == "T//4" else 3 * T // 4
                r = run(name, cl, "ctrl", 0)
                logp_ctrl_q = r["logp"]
                r = run(name, cl, "loop", 8)
                logp_loop_q = r["logp"]
                kl_data[("loop", "ctrl", 8, name, cl)] = \
                    kl_positions(logp_loop_q, logp_ctrl_q)
                r = run(name, cl, "P2", 8)
                kl_data[("loop", "P2", 8, name, cl)] = \
                    kl_positions(logp_loop_q, r["logp"])
                r = run(name, cl, "shuf", 8)
                kl_data[("loop", "shuf", 8, name, cl)] = \
                    kl_positions(logp_loop_q, r["logp"])
                r = run(name, cl, "text", 8)
                kl_data[("loop", "text", 8, name, cl)] = \
                    kl_positions(logp_loop_q, r["logp"])
                kl_data[("text", "ctrl", 8, name, cl)] = \
                    kl_positions(r["logp"], logp_ctrl_q)
    wall = time.time() - t_fw0
    return ce_data, kl_data, h23_data, wall, n_fwd, s6


# ----------------------------- прогон -----------------------------


def _md5_log():
    import hashlib as _hl
    h = _hl.md5()
    with open(LOG, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def run_full(mode, tr, t0):
    import torch
    sys.modules["fla"] = None  # type: ignore[assignment]
    sys.modules["fla.ops"] = None  # type: ignore[assignment]
    torch.set_grad_enabled(False)
    torch.set_num_threads(6)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mmode = "smoke" if mode == "--smoke" else "full"
    logline(f"AT8_4 {mmode}: старт (TZ r1.2+r1.3, машина {MACHINE})")
    _check_sign_thresholds()
    _check_holm_thresholds()

    tk = AutoTokenizer.from_pretrained(MODEL)
    docs_all, pool_report = load_pool(tk)
    p2_pick = pick_p2(tk, [d["ids"] for d in docs_all])
    if p2_pick != (P2, P2_IDS):
        raise SystemExit(f"P2: выбор {p2_pick} != зафиксированного (P2, P2_IDS) — стоп")
    pcheck = tk(PHRASE, add_special_tokens=False)["input_ids"]
    if pcheck != list(PHRASE_IDS):
        raise SystemExit(f"S4: P-токенизация {pcheck} != {PHRASE_IDS} — стоп")
    if tk(P2, add_special_tokens=False)["input_ids"] != list(P2_IDS):
        raise SystemExit("S4: P2-токенизация != P2_IDS — стоп")
    if sha256_text(json.dumps(RND)) != RND_SHA:
        raise SystemExit("S4: sha rand-блока != AT8_3 — стоп")
    logline(f"S4: P/P2-токены + sha rand-блока OK; P2 = {P2!r} {P2_IDS}")
    if mmode == "smoke":
        docs = [d for d in docs_all if d["name"] in ("wiki_0", "math_0")]
    else:
        docs = docs_all
    logline(f"пул: {len(docs)} доков ({mmode}); S_base-отчёты: "
            f"{sum(1 for r in pool_report if r.get('s_base'))} с флагом")
    tstage(tr, t0, "stimuli")
    seqs, perm_table, s8 = build_stimuli(docs, P2_IDS, q5=(mmode == "full"),
                                         full_docs=docs_all)
    logline(f"S8: стимулы собраны ({len(seqs)} последовательностей, "
            f"{len(s8)} строк проверок)")

    m = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="sdpa").eval()
    s1 = s1_config(m)
    logline(f"S1: PASS (model_type={s1['model_type']}, full=[3,7,11,15,19,23], "
            f"tied OK, vocab={s1['vocab_size']}, attn=sdpa, fla=None)")
    ce_data, kl_data, h23_data, wall, n_fwd, s6 = run_forwards(
        m, torch, docs, seqs, mmode)
    # r1.5/M1: «forwards» — ПОСЛЕ run_forwards (в r1 3.19 ч форвардов записались
    # в этап «kl»); отдельного этапа «kl» нет (KL считается внутри run_forwards)
    tstage(tr, t0, "forwards")
    s2_check(ce_data, docs, mmode, {d["name"]: d for d in docs})
    logline(f"S2: полнота стора OK ({len(ce_data)} условий, длины ce, no-NaN)")
    del m
    # r1.5/B3: стор — сразу после S2, ДО статфазы (краш статфазы теряет
    # статистику, не 3.2 ч форвардов); tertiary_q — до стора
    tertiary = _tertiary_q(h23_data, docs)
    store = build_store(docs, pool_report, p2_pick, perm_table, s8, s6, s1,
                        wall, n_fwd, mmode, ce_data, kl_data, tertiary)
    _dump_json_atomic(store, STORE)
    store_sha = sha256_file(STORE)
    store_registered = False
    if os.path.getsize(STORE) > 10 * 1024 * 1024:
        os.makedirs("/data/prism_backups", exist_ok=True)
        shutil.copy2(STORE, "/data/prism_backups/at8_4_store.json")
        reg = json.load(open(os.path.join(ROOT, "artifacts", "registry.json")))
        reg["items"].append(dict(
            name="AT8_4_store",
            local_path="results/AT8/AT8_4_store.json",
            data_copy="/data/prism_backups/at8_4_store.json",
            hf_path="prism-artifacts/AT8/AT8_4_store.json",
            sha256=store_sha, size=os.path.getsize(STORE),
            added=datetime.now(timezone.utc).isoformat(),
            note="AT8_4 стор >10 МБ: реестр + копия /data (TZ §7 S9)"))
        _dump_json_atomic(reg, os.path.join(ROOT, "artifacts", "registry.json"))
        store_registered = True
    logline(f"стор: {os.path.getsize(STORE) / 1048576:.1f} МБ, sha {store_sha[:16]}… "
            f"(registered={store_registered})")
    tstage(tr, t0, "stats")
    stats, margins_art = compute_stats(ce_data, kl_data, h23_data, docs,
                                       tertiary_override=tertiary, mmode=mmode)
    tstage(tr, t0, "machine")

    _man = build_manifest(mmode, s1, store_sha, n_fwd, wall)
    man_sha = sha256_file(MANIFEST)
    claim = build_claim(mmode, stats, store_sha, man_sha, store_registered, s6, s8,
                        wall, n_fwd, p2_pick, docs)
    claim_path_ = claim_path(mmode)
    _dump_json_atomic(claim, claim_path_)
    claim["log_md5"] = _md5_log()
    _dump_json_atomic(claim, claim_path_)
    tstage(tr, t0, "verdict")
    logline(f"verdict r1.5: {stats['verdict']['verdict']} "
            f"(controls: {stats['controls_r15']}); "
            f"r1.4: {stats['verdict_r14']['verdict']} "
            f"(controls: {stats['controls_r14']}); "
            f"r1.3: {stats['verdict_r13']['verdict']} "
            f"(controls: {stats['controls_r13']})")
    logline(f"claim: {claim_path_}")
    logline(f"AT8_4_{ 'SMOKE' if mmode == 'smoke' else REVISION.upper()}_DONE")


def run_reanalysis():
    """disk-only: store → статфаза + машина → claim (перекомпы для ревью)."""
    store = json.load(open(STORE))
    docs = []
    for d in store["config"]["pool"]:
        docs.append(dict(name=d["name"], domain=d["domain"], pin_idx=d["pin_idx"],
                         T=d["T"], cut=d["cut"], D=d["D"], sha=d["sha"],
                         s_base=d.get("s_base")))
    ce_data = {}
    for key, ce in store["conds_ce"].items():
        name, cut, tag, n = key.rsplit("|", 3)
        ce_data[(name, cut, tag, int(n))] = ce
    kl_data = {}
    for key, arr in store["kl"].items():
        ab, n, name, cut = key.split("|")
        a, b = ab.split("-", 1)
        kl_data[(a, b, int(n), name, cut)] = np.asarray(arr, dtype=float)
    stats, _ = compute_stats(ce_data, kl_data, None, docs,
                             tertiary_override=store["tertiary_q"],
                             mmode="reanalysis")
    store_sha = sha256_file(STORE)
    man_sha = sha256_file(MANIFEST)
    claim = build_claim("reanalysis", stats, store_sha, man_sha, False,
                        store["s6"], store["s8"], store["wall_s"],
                        store["n_fwd"], (store["config"]["P2"],
                                         store["config"]["P2_ids"]), docs)
    claim["prev_claim"] = None
    claim["mode"] = "reanalysis"
    _dump_json_atomic(claim, claim_path("full"))
    logline(f"AT8_4 reanalysis: verdict {stats['verdict']['verdict']} "
            f"(store sha {store_sha[:16]}…)")


def main():
    global LOG_FH
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    os.makedirs(os.path.dirname(CLAIM), exist_ok=True)
    log_path = LOG
    if mode == "--calib":
        log_path = CAL_LOG
    elif mode == "--reanalysis":
        log_path = LOG.replace(".log", "_reanalysis.log")
    # r1.5/B3: лог — append + run-шапка (r1.3-лог потерян из-за «w»-режима)
    LOG_FH = open(log_path, "a", buffering=1)
    logline(f"=== AT8_4 run mode={mode} revision={REVISION} machine={MACHINE} "
            f"pid={os.getpid()} started={datetime.now(timezone.utc).isoformat()} ===")
    try:
        if mode == "--calib":
            run_calibration()
            return
        if mode == "--reanalysis":
            run_reanalysis()
            return
        t0 = time.time()
        tr = init_trackio(t0, "smoke" if mode == "--smoke" else "full")
        status = "crash"
        try:
            run_full(mode, tr, t0)
            status = "ok"
        except SystemExit as e:
            logline(f"STOP: {e}")
            status = "interrupted"
            mmode = "smoke" if mode == "--smoke" else "full"
            _dump_json_atomic(dict(
                experiment="AT8_4", machine=MACHINE, mode=mode,
                verdict=None, stop_reason=str(e), status="stop",
                finished_at=datetime.now(timezone.utc).isoformat(),
                wall_s=round(time.time() - t0, 1)), claim_path(mmode))
            raise
        finally:
            finish_trackio(tr, t0, status)
    finally:
        LOG_FH.close()


if __name__ == "__main__":
    main()
