#!/usr/bin/env python3
"""T4.1-4 — data-driven eigen-сплит ковариационного объекта u (disk-only,
TZ_add_4-8.md v1.7 §4.5 T4.1-4 + Erratum v1.7-1 (a)-(k)).

Клетка T4.1 §4.5 — data-driven половина фильтр-нуля: T4.1-2/T4.1-3
null-тестировали model-driven MA-split (W=16 тапы из теории A5_canon).
Вопрос (Запрос 32, дух «инструмент подобран не верно — почему?»):
«меняет ли выбор сплита (model-driven MA vs data-driven из собственной
ковариансы u) вердикт T4.1?» TZ v1.6-2 (d) при исходе (β) T4.1-3
регистрировал: «T4.1-4 — data-driven сплит из собственного ковариационного
объекта u (спектрально-полосной или eigen-сплит эмпирической ковариансы u;
отдельный пре-рег)». Спектрально-полосной вариант degenerat по данным
(S(DC)/median = 418×, «50 %-полоса» = только среднее вектора ⇒ NaN;
прог-замер 21.12) ⇒ инструмент = eigen-сплит.

Определения зафиксированы в TZ v1.7 (до кода) — §4.5 T4.1-4:
  сплит (design (i)): C_u = (1/T)Σ_t u_t u_tᵀ; r*_doc = наименьшее r с
                   суммарной энергией собственных значений ≥ 90 %
                   (константа 0.90 декларирована — статус как у W=16 в MA);
                   P*_doc = проектор на подпространство первых r*_doc
                   собственных векторов (gauge-invariant); s_t = P*·u_t,
                   r_t = u_t − s_t. P* строится из real-данных ЕДИНСТВЕННЫЙ
                   раз и применяется ко всем B=200 суррогатам дока
                   (прямой анаг T4.1-2/T4.1-3: фиксированный инструмент,
                   content-free null).
  объект per-doc : cross_doc_eig(k) = medcos_t(V_u)_k − medcos_t(V_s)_k
                   − medcos_t(V_r)_k; V_X = curve_u(X) (AST из
                   exp62_batt_lib.py), medcos = dcurve (AST из
                   exp64_A5_thread.py) — тот же A5-pipeline, что T4.1-3.
  объект headline: cross_headline_eig(k) = med_ok(dcurve(V_u)[k]) −
                   med_ok(dcurve(V_s)[k]) − med_ok(dcurve(V_r)[k]) —
                   двойная медиана ок-пула (36 доков), сам A5-объект.
  G10-guard      : билинейный C_eig(k) ≡ 0 математически для фиксированного
                   пространственного проектора (TZ §4.3 G10) ⇒ машинная
                   проверка max_k|C_eig(k)| ≤ 1e-9 на всех доках (fail-loud);
                   C_eig(k) публикуется как guard-поле, не статистика.
  G8′            : R(k) = R_s(k) + R_r(k) + C_eig(k) точно (линейность);
                   гейт worst-case относительной невязки < 1e-12.
  null (paired)  : те же B=200 Фурье-суррогатов и то же сид-расписание, что
                   T4.1-2/T4.1-3: default_rng(20261218 + d·200 + b). ТАЖЕ
                   реализации оцениваются и в MA-split (артефакты T4.1-2/3),
                   и в eigen-split (T4.1-4) ⇒ cross-instrument сравнение по
                   реализации. Два null-уровня: per-doc (own B-распределение
                   cross_doc_eig) и headline (B пул-уровневых реализаций:
                   двойная медиана ок-пула по b-му суррогату каждого дока).
  ключевые позиции (пре-рег, headline): K1 = k=1; K2 = k=16 (дескриптор,
                   позиция сопоставимости с MA-краем §4.4 п.8; MA-край в
                   eigen-split НЕ имеет статуса — Erratum v1.7-1 (i));
                   K3 = median(k=9..24) (дескриптор «плато»).
  исходы (пре-рег, K1): (α) sign-flip: real·null_mean < 0; (β) тот же знак И
                   |real|/|null_mean| ∈ [0.9, 1.1]; (γ) тот же знак, вне
                   [0.9, 1.1]; вырожденный случай |null_mean| < 0.01 И (α) не
                   сработало (приоритет (α), Erratum v1.7-1 (a)); исход (δ)
                   — loopy-паттерн (headline (β) И ≥ 50 % loopy-доков со
                   sign-flip per-doc, Erratum v1.7-1 (c)). Скрипт
                   measurement-only (status = NOT_INTERPRETED;
                   интерпретация — после ревью, как в T4.1-2/T4.1-3).
  NaN-политика   : док с вырожденным каналом (тангенцы канала ≈ 0 ⇒ curve_u
                   отбрасывает все строки ⇒ dcurve NaN; структурно —
                   rank-1 P*: все строки s-канала ∝ v₁) ⇒ per-doc статистика
                   = NaN (JSON: null), исключается из медиан loopy-split,
                   счёт исключённых публикуется (Erratum v1.7-1 (g)).

Ядро (RULES_CORE): cross_term_from_split (prism.core.masplit, extracted
TZ v1.7 §4.5 T4.1-4 — второй экземпляр билинейного accounting),
fourier_surrogate (prism.core.surrogates), smooth_ma + sha256_file
(prism.core.field). curve_u/dcurve — AST-сплайсинг из закоммиченных
файлов (G1′).

Измерение-only: исходы (α)–(δ) пре-рега НЕ интерпретируются скриптом.

Изходные файлы — только чтение: gen_layers_qwen.npz (+_meta.json),
t25_ekurve.json, exp64_A5_thread.py, exp62_batt_lib.py, A5_thread.json,
T4_1_FILTER_NULL.json (paired-дизайн-якорь), T4_1_FILTER_NULL_COS.json
(cross-instrument якорь).
"""
import ast
import atexit
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

import numpy as np  # noqa: E402

from prism.infra.explog import ExpLog  # noqa: E402
from prism.core.field import sha256_file, smooth_ma  # noqa: E402
from prism.core.masplit import (cross_term_from_split, g8p_worst,  # noqa: E402
                                ma_cross_term)
from prism.core.surrogates import fourier_surrogate  # noqa: E402

_log = ExpLog()
logline = _log

# ---------------------------------------------------------------------------
# Пины (G1′) — 8 значений из карточек ref-exp.md T4.1-1/T4.1-2/T4.1-3
# ---------------------------------------------------------------------------
NPZ = "/data/prism_kernels/exp62/gen_layers_qwen.npz"
NPZ_SHA = "f142f297ec16209d1520cf6f4ee46fdd2543b0d73f566a69d93c26771349fdd7"
NPZ_META = "/data/prism_kernels/exp62/gen_layers_qwen_meta.json"
NPZ_META_SHA = "375604aa9f65ee647f3423530bb38455a1e535ab32d37206eec2e21c973f8a5d"
T25 = os.path.join(_REPO, "results", "e63", "t25_ekurve.json")
T25_SHA = "b7f865bc74378abcb1637811d7c09bddde246309cc3bcb68fc99f17cca7a5e6a"
A5_SCRIPT = os.path.join(_REPO, "experiments", "e61_70", "exp64_A5_thread.py")
A5_SCRIPT_SHA = "c9ecd4e6c6e5a44239777c26552f9baab652db3b848f89ca72d02106568f94f4"
A5_LIB = os.path.join(_REPO, "experiments", "e61_70", "exp62_batt_lib.py")
A5_LIB_SHA = "f46946f0f35e149b5ed8081a60d64c798c0cb8968ccb1f24eda2f5d9d8a68eec"
A5_ARTIFACT = os.path.join(_REPO, "results", "e64", "A5_thread.json")
A5_ARTIFACT_SHA = "c5a50dd508d4afaa5ac1035c7d53f9d50c15c5f21b530445fefc356676d814ce"
T412_ARTIFACT = os.path.join(_REPO, "results", "e64", "T4_1_FILTER_NULL.json")
T412_ARTIFACT_SHA = "f314e991656be6f4941da644e58b8b4c07b1cfbbc40bc7907967c1e86b0e1f91"
T413_ARTIFACT = os.path.join(_REPO, "results", "e64", "T4_1_FILTER_NULL_COS.json")
T413_ARTIFACT_SHA = "bf926a33b4391e83387b7b1cb022ec5ba081b41bbd3b1293a6c898d7e589d5ec"

OUT = os.path.join(_REPO, "results", "e64", "T4_1_EIGEN_SPLIT.json")
LOG = os.path.join(_REPO, "logs", "e64", "t4_1_eigen_split.log")

MACHINE = "t4_1-eigen-split-r1"
MACHINE_SUBREVISION = "1.0"

KMAX = 24
R90 = 0.90              # энергетический порог r* (объявленная константа, TZ v1.7)
G8_TOL = 1e-12
G10_TOL = 1e-9          # абсолютный порог билинейного C_eig (TZ v1.7 G10-guard)
GAUGE_TOL = 1e-14       # (f): fp-шум реализации (V·D)(V·D)ᵀ vs V Vᵀ
                        # (математически ≡ 0; измеренный max 5.2e-18;
                        # реализация зависит от BLAS-выполнения, NIT-4)
B_SURR = 200            # Фурье-суррогатов на док (то же, что T4.1-2/T4.1-3)
N_SURR = B_SURR         # шаг сид-расписания на док
BASE_SEED = 20261218    # база сид-расписания (то же, что T4.1-2/T4.1-3 — paired)
ANCHOR_TOL = 1e-13
W_ANCHOR = 16           # MA-окно регрессионного якоря (T4.1-3 headline)
# Якорь headline (измерен до прогона T4.1-3, записан в TZ v1.6-2):
HEADLINE_K1_EXPECTED = -0.460602   # full-precision ok36 double-median cross(k=1)
HEADLINE_K16_EXPECTED = 0.535472   # full-precision ok36 double-median cross(k=16)
HEADLINE_TOL = 2e-4
# Константы исходов (TZ v1.7 + Erratum v1.7-1):
DEGENERATE_NULL_TOL = 0.01   # (h): порядок — 2 порядка ниже типичных |null_mean|
BETA_LO, BETA_HI = 0.9, 1.1  # (β)-полоса уровня
DELTA_LOOPY_FRAC = 0.50      # (δ): доля loopy-доков со sign-flip (объявленная)


def check_pins():
    """G1′: все входные файлы на месте, shas совпадают. STOP иначе."""
    for p, sha, label in [
        (NPZ, NPZ_SHA, "gen_layers_qwen.npz"),
        (NPZ_META, NPZ_META_SHA, "gen_layers_qwen_meta.json"),
        (T25, T25_SHA, "t25_ekurve.json"),
        (A5_SCRIPT, A5_SCRIPT_SHA, "exp64_A5_thread.py"),
        (A5_LIB, A5_LIB_SHA, "exp62_batt_lib.py"),
        (A5_ARTIFACT, A5_ARTIFACT_SHA, "A5_thread.json"),
        (T412_ARTIFACT, T412_ARTIFACT_SHA, "T4_1_FILTER_NULL.json"),
        (T413_ARTIFACT, T413_ARTIFACT_SHA, "T4_1_FILTER_NULL_COS.json"),
    ]:
        got = sha256_file(p)
        if got != sha:
            raise SystemExit(f"STOP G1′: {label} sha256 {got[:16]}… != пин {sha[:16]}…")
    logline(f"pins: 8/8 OK (npz {NPZ_SHA[:8]}, meta {NPZ_META_SHA[:8]}, "
            f"t25 {T25_SHA[:8]}, a5_script {A5_SCRIPT_SHA[:8]}, "
            f"a5_lib {A5_LIB_SHA[:8]}, a5_artifact {A5_ARTIFACT_SHA[:8]}, "
            f"t412 {T412_ARTIFACT_SHA[:8]}, t413 {T413_ARTIFACT_SHA[:8]})")


def _splint(path, fn_name):
    """AST-извлечение функции из закоммиченного файла (G1′)."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    code = compile(ast.Module(body=[fn], type_ignores=[]), path, "exec")
    # Глобалы, на которые функции A5 ссылаются из своего модуля:
    # dcurve использует KM=24 (experiments/e61_70/exp64_A5_thread.py),
    # smooth_ma — WIN=16. Значения дословно из закоммиченных скриптов.
    ns = {"np": np, "WIN": 16, "KM": 24}
    exec(code, ns)  # noqa: S102 — pinned file, G1′-якорь
    return ns[fn_name]


def load_a5_functions():
    """curve_u (exp62_batt_lib.py) + dcurve (exp64_A5_thread.py), дословно A5."""
    curve_u = _splint(A5_LIB, "curve_u")
    dcurve = _splint(A5_SCRIPT, "dcurve")
    return curve_u, dcurve


def load_docs():
    """Те же 64 дока, что в T4.1-1/T4.1-2/T4.1-3 (только чтение; row-renorm
    как в A5 и T4.1-1: u_t / max(‖u_t‖, 1e-12))."""
    meta = json.load(open(NPZ_META))
    dom = {n: meta[n]["dom"] for n in meta}
    names = sorted(meta, key=lambda n: (
        ["wiki", "math", "code", "chat"].index(dom[n]),
        int(n.rsplit("_", 1)[-1])))
    z = np.load(NPZ)  # чисто числовые массивы (allow_pickle не нужен)
    docs = {}
    for n in names:
        u = np.asarray(z[f"{n}_L23_u"], dtype=np.float64)
        if u.shape != (384, 1024):
            raise SystemExit(f"STOP: {n} shape {u.shape} != (384, 1024) "
                             f"(TZ v1.6 §4.5: T=384, D=1024)")
        u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        docs[n] = u
    logline(f"docs: {len(names)} (all pool; order fixed)")
    return names, dom, docs


def loopy_flag(names):
    """Loopy-функция дословно из A5 (TZ v1.6 §4.5 «Пул»)."""
    t25 = json.load(open(T25))
    lp = {}
    for n in names:
        lp[n] = bool(max(t25["curves_k1_96"]["real"][n][1:]) > 0.95) \
            or n in ("wiki_0", "wiki_4")
    ok = [n for n in names if not lp[n]]
    logline(f"pool: all={len(names)} ok={len(ok)} loopy={len(names) - len(ok)}")
    return lp, ok


# ---------------------------------------------------------------------------
# Eigen-сплит (data-driven; TZ v1.7 §4.5 T4.1-4 «Сплит»)
# ---------------------------------------------------------------------------
def eigen_split(u, r90=R90):
    """C_u = (1/T)Σ_t u_t u_tᵀ; r* = наименьшее r с суммарной энергией ≥ r90;
    P* = V_r V_rᵀ (gauge-invariant); s = u @ P*, resid = u − s.

    Возвращает (s, resid, Pstar, V_r, w_desc, rstar, gap, lambda1), где
    w_desc — собственные значения по убыванию, gap = λ_{r*} − λ_{r*+1}
    (уникальность подпространства; дескриптор TZ v1.7).
    """
    T = u.shape[0]
    D = u.shape[1]
    Cu = (u.T @ u) / T
    w, V = np.linalg.eigh(Cu)          # по возрастанию
    w_desc = w[::-1]
    V_desc = V[:, ::-1]
    total = float(w_desc.sum())
    if total <= 0.0:
        raise SystemExit("STOP: degenerate C_u (trace = 0) — нулевой ряд")
    cum = np.cumsum(w_desc) / total
    # наименьшее r с cum[r-1] >= r90 (searchsorted side='left' = первый
    # индекс i с cum[i] >= value)
    rstar = int(np.searchsorted(cum, r90, side="left") + 1)
    V_r = V_desc[:, :rstar]
    Pstar = V_r @ V_r.T
    s = u @ Pstar
    resid = u - s
    gap = (float(w_desc[rstar - 1] - w_desc[rstar]) if rstar < D
           else float(w_desc[rstar - 1]))
    return s, resid, Pstar, V_r, w_desc, rstar, gap, float(w_desc[0])


def a5_curves_eig(u, s, r, curve_u, dcurve):
    """A5-pipeline (TZ v1.7 §4.5 T4.1-4 «Статистики») на каналах full/s/r.

    V_X = curve_u(X, ones), k-кривая = dcurve(V_X) (medcos_t, k=1..24).
    Вырожденный канал: curve_u отбрасывает ВСЕ строки (V пустой) ⇒ dcurve =
    NaN (TZ NaN-политика, Erratum v1.7-1 (g)). curve_u нормирует строки
    внутренне (U /= max(‖·‖, 1e-12)) — суррогатные строки НЕ
    пере-ренормируются снаружи (конвенция T4.1-2/T4.1-3).
    """
    T = u.shape[0]
    ones = np.ones(T)
    V_u = curve_u(u, ones)
    V_s = curve_u(s, ones)
    V_r = curve_u(r, ones)
    curves = {"full": dcurve(V_u), "s": dcurve(V_s), "r": dcurve(V_r)}
    deg = []
    for cname, V in (("full", V_u), ("s", V_s), ("r", V_r)):
        if V.shape[0] == 0 or bool(np.any(np.isnan(curves[cname]))):
            deg.append(cname)
    return {
        "full": curves["full"], "s": curves["s"], "r": curves["r"],
        "n_dropped": {
            "full": int(T - 1 - V_u.shape[0]),
            "s": int(T - 1 - V_s.shape[0]),
            "r": int(T - 1 - V_r.shape[0]),
        },
        "degenerate": deg,
    }


def cross_doc_of(curves):
    """cross_doc_eig(k) = medcos_t(Vu)_k − medcos_t(Vs)_k − medcos_t(Vr)_k."""
    return np.array([curves["full"][k] - curves["s"][k] - curves["r"][k]
                     for k in range(KMAX)])


def headline_of(curves_by_doc, pool_names):
    """Pool-level headline (двойная медиана A5_canon) по пулу.

    cross_headline(k) = med_pool(full)_k − med_pool(s)_k − med_pool(r)_k.
    Возвращает (cross_headline [KMAX], med_full [KMAX], med_s [KMAX],
    med_r [KMAX]).
    """
    F = np.median([curves_by_doc[n]["full"] for n in pool_names], axis=0)
    S = np.median([curves_by_doc[n]["s"] for n in pool_names], axis=0)
    R = np.median([curves_by_doc[n]["r"] for n in pool_names], axis=0)
    return F - S - R, F, S, R


# ---------------------------------------------------------------------------
# Self-test (правило 11d, TZ v1.7 §4.5 T4.1-4 self-test (a)-(g)) — отдельная
# функция, падает до SystemExit, ДО чисел. Всегда на ПОЛНОМ пуле.
# ---------------------------------------------------------------------------
def selftest(names, docs, ok, curve_u, dcurve):
    logline("== self-test (правило 11d, TZ v1.7) ==")

    # (a) G10-guard на всех 64 доках: max_k|C_eig(k)| ≤ 1e-9 (тождество;
    #     прог-факт: 4.15e-13 на wiki_0). Violation = STOP (баг счёта).
    g10_worst = 0.0
    for n in names:
        u = docs[n]
        s, r, P, V_r, w_desc, rstar, gap, lam1 = eigen_split(u)
        st = cross_term_from_split(u, s, r, KMAX)
        m = max(abs(st[k]["C"]) for k in range(1, KMAX + 1))
        g10_worst = max(g10_worst, m)
    logline(f"(a) G10-guard all {len(names)} docs: max_k|C_eig(k)| = "
            f"{g10_worst:.3e} (tol {G10_TOL:g})")
    if g10_worst > G10_TOL:
        raise SystemExit(f"SELFTEST FAIL (a): G10-guard worst {g10_worst:.3e} "
                         f"> {G10_TOL:g} — баг счёта (TZ: violation = STOP)")

    # (b) A5-pipeline регрессионный якорь (якорь T4.1-3): full-precision
    #     ok-pool MA-split W16 double-median cross(k=1) = −0.460602,
    #     cross(k=16) = 0.535472 (tol 2e-4). «full» не зависит от сплита —
    #     гейт на общую машину (curve_u + dcurve + smooth_ma).
    cv_by_doc = {}
    for n in ok:
        u = docs[n]
        s_ma = smooth_ma(u, W_ANCHOR)
        r_ma = u - s_ma
        ones = np.ones(u.shape[0])
        cv_by_doc[n] = {
            "full": dcurve(curve_u(u, ones)),
            "s": dcurve(curve_u(s_ma, ones)),
            "r": dcurve(curve_u(r_ma, ones)),
        }
    F = np.median([cv_by_doc[n]["full"] for n in ok], axis=0)
    S = np.median([cv_by_doc[n]["s"] for n in ok], axis=0)
    R = np.median([cv_by_doc[n]["r"] for n in ok], axis=0)
    head = F - S - R
    dev_k1 = abs(head[0] - HEADLINE_K1_EXPECTED)
    dev_k16 = abs(head[15] - HEADLINE_K16_EXPECTED)
    logline(f"(b) A5-headline anchor (MA-split W{W_ANCHOR}, ok{len(ok)}): "
            f"cross(k=1)={head[0]:.6f} (expect {HEADLINE_K1_EXPECTED}, "
            f"|Δ|={dev_k1:.2e}), cross(k=16)={head[15]:.6f} (expect "
            f"{HEADLINE_K16_EXPECTED}, |Δ|={dev_k16:.2e})")
    if dev_k1 >= HEADLINE_TOL or dev_k16 >= HEADLINE_TOL:
        raise SystemExit(f"SELFTEST FAIL (b): A5-headline anchor |Δ| = "
                         f"{dev_k1:.2e}/{dev_k16:.2e} >= {HEADLINE_TOL:g}")

    # (c) Eigen-split known-answer (TZ v1.7 (c)): постоянный ряд u_t = v ∀t
    #     ⇒ C_u = v vᵀ (rank 1), r* = 1, s_t = u_t, r_t ≡ 0 ⇒ resid-канал
    #     пуст (curve_u отбрасывает все строки, ‖Vo‖ = 0) ⇒ cross не
    #     определён — вырожденный вход, задокументирован.
    v0 = np.zeros(8)
    v0[0] = 1.0
    u_const = np.tile(v0, (16, 1))
    s_c, r_c, P_c, V_r_c, w_c, rstar_c, gap_c, lam1_c = eigen_split(u_const)
    max_s_dev = float(np.max(np.abs(s_c - u_const)))
    max_r_dev = float(np.max(np.abs(r_c)))
    V_rc = curve_u(r_c, np.ones(16))
    dropped_const = int(15 - V_rc.shape[0])
    logline(f"(c) eigen known-answer (constant series): r* = {rstar_c} "
            f"(want 1), max|s−u| = {max_s_dev:.3e} (want 0.0), "
            f"max|r| = {max_r_dev:.3e} (want 0.0), resid-channel rows kept = "
            f"{V_rc.shape[0]}/15, dropped = {dropped_const} (want 15 — полная "
            f"вырожденность, статистика не определена)")
    if rstar_c != 1 or max_s_dev != 0.0 or max_r_dev != 0.0 \
            or dropped_const != 15:
        raise SystemExit(f"SELFTEST FAIL (c): r*={rstar_c}, max|s−u|="
                         f"{max_s_dev:.3e}, max|r|={max_r_dev:.3e}, "
                         f"dropped={dropped_const}")

    # (d) Маленький случайный ряд (T=50, R³, default_rng(0)):
    #     векторизованный eigen-сплит vs naive-двойной-цикл (независимый
    #     код) — билинейный C + A5-компоненты совпадают. ЗАМЕТКА
    #     (deviation D-T414-1, self-audit): TZ-литеральный draw
    #     (iid N(0,I³), T=50, rng(0)) даёт r* = 3 = D (тривиальный сплит,
    #     P = I, r ≡ 0 с точностью fp-шума) ⇒ relative-metric на r-канале
    #     ill-defined (отношение двух fp-шумовых величин) ⇒ блок 1
    #     проверяется абсолютной метрикой (noise-floor). Для exercised
    #     non-trivial сплита тот же поток rng(0) продолжает 50×6 iid draw,
    #     масштабированный diag(1.0, 0.5, 0.3, 0.15, 0.08, 0.04) ⇒ r* = 2.
    #     Машина не менялась.
    rng_d = np.random.default_rng(0)
    u_d = rng_d.standard_normal((50, 3))
    # блок 2 (deviation D-T414-1): anisotropic D=6 construction —
    # продолжение того же потока rng(0) (после TZ-литерального draw):
    # u_d6 = (50×6 iid N(0,1)) · diag(1.0, 0.5, 0.3, 0.15, 0.08, 0.04)
    # ⇒ энергии ~(0.71, 0.20, 0.06, …) ⇒ r* = 2 (non-trivial сплит,
    # r-канал ≠ 0 сверх fp-шума; фиксированный draw, проверяемо).
    u_d6_raw = rng_d.standard_normal((50, 6))
    diag6 = np.array([1.0, 0.5, 0.3, 0.15, 0.08, 0.04])
    u_d6 = u_d6_raw * diag6

    def _vec_vs_naive(u_in, tag):
        T_x, D_x = u_in.shape
        # naive C_u double-loop
        Cu_naive = np.zeros((D_x, D_x))
        for t in range(T_x):
            for i in range(D_x):
                for j in range(D_x):
                    Cu_naive[i, j] += u_in[t, i] * u_in[t, j]
        Cu_naive /= T_x
        cu_dev = float(np.max(np.abs(Cu_naive - (u_in.T @ u_in) / T_x)))
        w_n, V_n = np.linalg.eigh(Cu_naive)
        w_desc_n = w_n[::-1]
        V_desc_n = V_n[:, ::-1]
        cum_n = np.cumsum(w_desc_n) / float(w_desc_n.sum())
        rstar_n = int(np.searchsorted(cum_n, R90, side="left") + 1)
        V_r_n = V_desc_n[:, :rstar_n]
        s_naive = np.zeros((T_x, D_x))
        for t in range(T_x):
            for i in range(D_x):
                acc = 0.0
                for m in range(rstar_n):
                    acc += V_r_n[i, m] * float(V_r_n[:, m] @ u_in[t])
                s_naive[t, i] = acc
        r_naive = u_in - s_naive
        s_v, r_v, P_v, V_r_v, w_desc_v, rstar_v, gap_v, lam1_v = eigen_split(u_in)
        abs_s_dev_arr = float(np.max(np.abs(s_naive - s_v)))
        abs_r_dev = float(np.max(np.abs(r_naive - r_v)))
        # абсолютный шумовой пол: 8·eps·max|u|·sqrt(T) — порог, ниже
        # которого величина считается fp-шумом (relative-metric на ней
        # ill-defined: отношение двух шумовых величин O(1))
        noise_floor = 8.0 * np.finfo(np.float64).eps * float(
            np.max(np.abs(u_in))) * float(np.sqrt(T_x))
        max_r_v = float(np.max(np.abs(r_v)))
        r_trivial = bool(max_r_v <= noise_floor)
        # absolute check (всегда): обе реализации обязаны совпадать
        # с точностью noise-floor
        abs_ok = (abs_r_dev <= 2.0 * noise_floor) and \
                 (abs_s_dev_arr <= 2.0 * noise_floor)
        # relative check: только если r-канал ≠ 0 сверх fp-шума
        if not r_trivial:
            r_dev = abs_r_dev / max_r_v
        else:
            r_dev = float("nan")  # ill-defined в trivial-режиме
        rel_s_dev = abs_s_dev_arr / max(float(np.max(np.abs(s_v))), 1e-30)
        st_v = cross_term_from_split(u_in, s_v, r_v, 5)
        # C(k) для eigen-сплита ≡ 0 математически (G10-тождество:
        # фиксированный пространственный проектор P ⇒ P(I−P) ≡ 0) ⇒
        # обе реализации дают значения уровня fp-шума и relative-metric
        # ill-defined (отношение двух шумовых величин). Проверка —
        # абсолютная, в стиле G10-guard: |C(k)|_vec и |vec_C − naive_C|
        # ≤ C_tol = 1e-12 · R_scale, где R_scale = max_k|R(k)| —
        # «важный» уровень (та же нормизация, что G10-guard прогона).
        R_scale = max(abs(st_v[k]["R"]) for k in range(1, 6))
        C_tol = 1e-12 * max(R_scale, 1.0)
        max_c_abs = 0.0
        max_c_dev = 0.0
        for k in range(1, 6):
            tot = 0.0
            for t in range(T_x - k):
                for i in range(D_x):
                    tot += s_v[t, i] * r_v[t + k, i] + r_v[t, i] * s_v[t + k, i]
            vec_C = st_v[k]["C"]
            naive_C = tot
            max_c_abs = max(max_c_abs, abs(vec_C))
            max_c_dev = max(max_c_dev, abs(vec_C - naive_C))
        c_ok = (max_c_abs <= C_tol) and (max_c_dev <= C_tol)
        ones_x = np.ones(T_x)
        V_s_v = curve_u(s_v, ones_x)
        dcurve_v = dcurve(V_s_v)
        max_a5_dev = 0.0
        for k in range(1, 6):
            cos_vals = []
            for t in range(V_s_v.shape[0] - k):
                dot = float(V_s_v[t] @ V_s_v[t + k])
                nrm = float(np.linalg.norm(V_s_v[t])
                            * np.linalg.norm(V_s_v[t + k]))
                cos_vals.append(dot / nrm if nrm > 0 else 0.0)
            naive_med = float(np.median(cos_vals))
            vec_med = float(dcurve_v[k - 1])
            max_a5_dev = max(max_a5_dev,
                             abs(vec_med - naive_med)
                             / max(abs(vec_med), abs(naive_med), 1e-30))
        return dict(tag=tag, cu_dev=cu_dev, rel_s_dev=rel_s_dev,
                    s_max_abs_dev=abs_s_dev_arr, r_dev=r_dev,
                    r_trivial=r_trivial, abs_ok=bool(abs_ok),
                    noise_floor=noise_floor, max_r_v=max_r_v,
                    c_max_abs=float(max_c_abs), c_max_dev=float(max_c_dev),
                    c_tol=float(C_tol), c_ok=bool(c_ok),
                    max_a5_dev=max_a5_dev,
                    rstar_v=int(rstar_v), rstar_n=int(rstar_n))

    blk1 = _vec_vs_naive(u_d, "block1 T=50 D=3 (TZ-литеральный)")
    blk2 = _vec_vs_naive(u_d6, "block2 T=50 D=6 (deviation D-T414-1)")
    for blk in (blk1, blk2):
        if blk["r_trivial"]:
            rdesc = ("r-канал ≡ 0 с точностью fp-шума (trivial режим: relative "
                     "metric ill-defined; absolute check ниже)")
        else:
            rdesc = "rel dev r = " + format(blk["r_dev"], ".3e")
        logline(f"(d) {blk['tag']}: max|ΔC_u| = {blk['cu_dev']:.3e}, "
                f"rel dev s = {blk['rel_s_dev']:.3e} (max|Δs| = "
                f"{blk['s_max_abs_dev']:.3e}), {rdesc} "
                f"(max|r_v| = {blk['max_r_v']:.3e}), max|C(k=1..5)|_vec = "
                f"{blk['c_max_abs']:.3e} vs naive max|ΔC| = "
                f"{blk['c_max_dev']:.3e} (C_tol = {blk['c_tol']:.3e}, "
                f"c_ok = {blk['c_ok']} — G10-тождество: C ≡ 0), "
                f"max rel dev A5 medcos (k=1..5) = {blk['max_a5_dev']:.3e}, "
                f"r* = {blk['rstar_v']} (naive {blk['rstar_n']}), "
                f"abs_ok = {blk['abs_ok']} (noise_floor = "
                f"{blk['noise_floor']:.3e})")
    worst_d = max(blk1["cu_dev"], blk1["rel_s_dev"], blk1["max_a5_dev"],
                  blk2["cu_dev"], blk2["rel_s_dev"], blk2["max_a5_dev"],
                  blk2["r_dev"] if not blk2["r_trivial"] else 0.0)
    if (worst_d >= 1e-13 or not blk1["abs_ok"] or not blk2["abs_ok"]
            or not blk1["c_ok"] or not blk2["c_ok"]
            or blk1["rstar_v"] != blk1["rstar_n"]
            or blk2["rstar_v"] != blk2["rstar_n"]):
        raise SystemExit(f"SELFTEST FAIL (d): worst rel dev {worst_d:.3e} "
                         f">= 1e-13 или absolute checks (abs_ok blk1 = "
                         f"{blk1['abs_ok']}, blk2 = {blk2['abs_ok']}; c_ok "
                         f"blk1 = {blk1['c_ok']}, blk2 = {blk2['c_ok']}) или "
                         f"r* расхождение (block1 {blk1['rstar_v']} vs "
                         f"{blk1['rstar_n']}, block2 {blk2['rstar_v']} vs "
                         f"{blk2['rstar_n']})")

    # (e) Surrogate-детерминизм (два вызова с тем же seed бит-идентичны) +
    #     paired-реализации: суррогат b дока wiki_0 (d=0) воспроизводит
    #     T4.1-2 dot-статистику (ma_cross_term, W∈{4,16}, k=1..24)
    #     бит-в-точности на агрегатах (mean/std/p05/p95) — «те же
    #     реализации» между инструментами (прецедент self-test (c2) T4.1-3).
    u0 = docs[names[0]]
    s1 = fourier_surrogate(u0, seed=BASE_SEED)
    s2 = fourier_surrogate(u0, seed=BASE_SEED)
    det_dev = float(np.max(np.abs(s1 - s2)))
    logline(f"(e1) surrogate determinism ({names[0]}, seed={BASE_SEED}): "
            f"max|Δ| = {det_dev:.3e} (want 0.0)")
    if det_dev != 0.0:
        raise SystemExit(f"SELFTEST FAIL (e1): surrogate не детерминирован "
                         f"({det_dev})")
    art412 = json.load(open(T412_ARTIFACT))
    samples = {W: {k: [] for k in range(1, KMAX + 1)} for W in (4, 16)}
    for b in range(B_SURR):
        seed_b = BASE_SEED + 0 * N_SURR + b
        u_s = fourier_surrogate(u0, seed=seed_b)
        for W in (4, 16):
            st_s = ma_cross_term(u_s, W, KMAX)
            for k in range(1, KMAX + 1):
                samples[W][k].append(float(st_s[k]["C"]))
    worst_paired = 0.0
    for W in (4, 16):
        ref_row = art412["per_doc"][names[0]][f"W{W}"]["null"]
        for k in range(1, KMAX + 1):
            arr = np.array(samples[W][k])
            ref = ref_row[str(k)]
            for fld, val in (("mean", float(arr.mean())),
                             ("std", float(arr.std(ddof=1))),
                             ("p05", float(np.percentile(arr, 5))),
                             ("p95", float(np.percentile(arr, 95)))):
                worst_paired = max(worst_paired, abs(val - ref[fld]))
    logline(f"(e2) paired realizations ({names[0]}, B={B_SURR}, W∈{{4,16}}, "
            f"k=1..24): max|Δ| dot-null агрегатов vs T4_1_FILTER_NULL.json = "
            f"{worst_paired:.3e} (want 0.0)")
    if worst_paired >= ANCHOR_TOL:
        raise SystemExit(f"SELFTEST FAIL (e2): paired realizations dev "
                         f"{worst_paired:.3e} >= {ANCHOR_TOL:g} — сид-расписание "
                         f"или суррогаты расходятся с T4.1-2")

    # (f) Eigen-гаже-инвариантность: знаковые перевороты собственных
    #     векторов ⇒ P_r не меняется (математически ≡ 0; в fp реализация
    #     произведения (V·D)(V·D)ᵀ отличается от V Vᵀ на ulp-уровне в
    #     зависимости от BLAS-выполнения — измеренный max 5.2e-18).
    u_f = docs[names[1]]
    _, _, P_f1, V_r_f, _, rstar_f, _, _ = eigen_split(u_f)
    V_flip = V_r_f.copy()
    V_flip[:, :max(1, V_r_f.shape[1] // 2)] *= -1.0
    P_f2 = V_flip @ V_flip.T
    p_dev = float(np.max(np.abs(P_f1 - P_f2)))
    logline(f"(f) eigen-gauge invariance ({names[1]}, r*={rstar_f}): "
            f"max|ΔP| after sign flips = {p_dev:.3e} (tol {GAUGE_TOL:g})")
    if p_dev > GAUGE_TOL:
        raise SystemExit(f"SELFTEST FAIL (f): P_r изменился на {p_dev:.3e} "
                         f"после знаковых переворотов")

    # (g) r*-known-answer (Erratum v1.7-1 (f)): собственные значения C_u =
    #     diag(0.5, 0.3, 0.15, 0.05) (энергии уже нормированы) ⇒
    #     кумулятивная энергия 0.5 / 0.8 / 0.95 ⇒ r* = 3 при пороге 0.90.
    #     u так, что (1/T)Σ u_t u_tᵀ = diag(0.5, 0.3, 0.15, 0.05):
    #     T=4, строка t = √(4·λ_t)·e_t.
    eig_target = np.array([0.5, 0.3, 0.15, 0.05])
    u_g = np.zeros((4, 4))
    for i in range(4):
        u_g[i, i] = np.sqrt(4.0 * eig_target[i])
    _, _, _, _, w_g, rstar_g, gap_g, lam1_g = eigen_split(u_g)
    logline(f"(g) r*-known-answer: w_desc = {np.round(w_g, 4).tolist()} "
            f"(want {[0.5, 0.3, 0.15, 0.05]}), r* = {rstar_g} (want 3)")
    if rstar_g != 3 or not np.allclose(w_g, eig_target, atol=1e-12):
        raise SystemExit(f"SELFTEST FAIL (g): r*={rstar_g} (want 3), "
                         f"w={w_g.tolist()}")

    # (h) Полностью вырожденный путь (ревью R1 MINOR-1; wiki_4 = names[4]
    #     — единственный док, достигающий этот путь в full-прогоне: r* = 1
    #     ⇒ rank-1 P* ⇒ все строки s ∝ v₁ ⇒ curve_u отбрасывает ВСЕ строки
    #     ⇒ real per-doc = null, и все B суррогатов вырождены ⇒ null =
    #     null без STOP (TZ NaN-политика, Erratum v1.7-1 (g))). Known
    #     answers: r* = 1, "s" ∈ degenerate в real-канале и в суррогате
    #     b=0 (структура fully_degenerate). Покрывает также dcurve на
    #     пустом V (NIT-6).
    n4 = names[4]
    u4 = docs[n4]
    s4, r4, P4, _Vr4, _w4, rstar4, _gap4, _lam14 = eigen_split(u4)
    cv4 = a5_curves_eig(u4, s4, r4, curve_u, dcurve)
    u_sb4 = fourier_surrogate(u4, seed=BASE_SEED + 4 * N_SURR + 0)
    s_sb4 = u_sb4 @ P4
    cv_sb4 = a5_curves_eig(u_sb4, s_sb4, u_sb4 - s_sb4, curve_u, dcurve)
    logline(f"(h) fully-degenerate path ({n4}): r* = {rstar4} (want 1), "
            f"real degenerate={cv4['degenerate']} (want ['s']), surrogate "
            f"b=0 degenerate={cv_sb4['degenerate']} (want ['s'])")
    if rstar4 != 1 or "s" not in cv4["degenerate"] \
            or "s" not in cv_sb4["degenerate"]:
        raise SystemExit(f"SELFTEST FAIL (h): {n4} r*={rstar4} (want 1), "
                         f"real degenerate={cv4['degenerate']} (want "
                         f"['s']), surrogate b=0 degenerate="
                         f"{cv_sb4['degenerate']}")

    logline("== self-test PASS ==")
    return dict(
        g10_guard=dict(worst_max_abs_C=float(g10_worst), tol=G10_TOL,
                       criterion="max_k|C_eig(k)| ≤ tol на всех 64 доках "
                                 "(TZ v1.7: violation = STOP)"),
        a5_headline_anchor=dict(cross_k1=float(head[0]),
                                cross_k16=float(head[15]),
                                expected_k1=HEADLINE_K1_EXPECTED,
                                expected_k16=HEADLINE_K16_EXPECTED,
                                tol=HEADLINE_TOL,
                                note="«full» не зависит от сплита — гейт на "
                                     "общую машину (curve_u + dcurve + smooth_ma)"),
        eigen_known_answer_constant_series=dict(rstar=int(rstar_c),
                                                max_abs_s_minus_u=float(max_s_dev),
                                                max_abs_r=float(max_r_dev),
                                                rows_dropped=int(dropped_const),
                                                note="статистика на полностью "
                                                     "вырожденном входе не "
                                                     "определена (V пустой ⇒ "
                                                     "dcurve NaN)"),
        fully_degenerate_path=dict(doc=n4, rstar=int(rstar4),
                                   real_degenerate=list(cv4["degenerate"]),
                                   surrogate_b0_degenerate=list(
                                       cv_sb4["degenerate"]),
                                   note="review R1 MINOR-1: known-answer на "
                                        "полностью вырожденном доке (rank-1 "
                                        "P* ⇒ s-канал пуст ⇒ per-doc/null = "
                                        "null без STOP); dcurve на пустом V "
                                        "вызывается через a5_curves_eig"),
        vectorized_vs_naive=dict(
            block1_T50_D3=dict(cu_max_abs_dev=float(blk1["cu_dev"]),
                               s_max_rel_dev=float(blk1["rel_s_dev"]),
                               s_max_abs_dev=float(blk1["s_max_abs_dev"]),
                               r_dev=(float(blk1["r_dev"])
                                      if not blk1["r_trivial"] else None),
                               r_trivial=bool(blk1["r_trivial"]),
                               abs_ok=bool(blk1["abs_ok"]),
                               noise_floor=float(blk1["noise_floor"]),
                               max_abs_r_v=float(blk1["max_r_v"]),
                               c_max_abs=float(blk1["c_max_abs"]),
                               c_max_dev_vs_naive=float(blk1["c_max_dev"]),
                               c_tol=float(blk1["c_tol"]),
                               c_ok=bool(blk1["c_ok"]),
                               a5_medcos_max_rel_dev=float(blk1["max_a5_dev"]),
                               rstar=int(blk1["rstar_v"]),
                               naive_rstar=int(blk1["rstar_n"])),
            block2_T50_D6_deviation_D_T414_1=dict(
                cu_max_abs_dev=float(blk2["cu_dev"]),
                s_max_rel_dev=float(blk2["rel_s_dev"]),
                s_max_abs_dev=float(blk2["s_max_abs_dev"]),
                r_dev=(float(blk2["r_dev"]) if not blk2["r_trivial"]
                       else None),
                r_trivial=bool(blk2["r_trivial"]),
                abs_ok=bool(blk2["abs_ok"]),
                noise_floor=float(blk2["noise_floor"]),
                max_abs_r_v=float(blk2["max_r_v"]),
                c_max_abs=float(blk2["c_max_abs"]),
                c_max_dev_vs_naive=float(blk2["c_max_dev"]),
                c_tol=float(blk2["c_tol"]),
                c_ok=bool(blk2["c_ok"]),
                a5_medcos_max_rel_dev=float(blk2["max_a5_dev"]),
                rstar=int(blk2["rstar_v"]),
                naive_rstar=int(blk2["rstar_n"])),
            tol="1e-13 (relative) + absolute noise-floor check",
            note="TZ-литеральный draw (iid N(0,I³), T=50, rng(0)) даёт r* = D "
                 "(тривиальный сплит, r ≡ 0 с точностью fp-шума) ⇒ "
                 "relative-metric на r-канале ill-defined ⇒ absolute check "
                 "(noise_floor = 8·eps·max|u|·√T); блок 2 (D=6, iid из того же "
                 "потока rng(0) × diag(1.0,0.5,0.3,0.15,0.08,0.04) ⇒ r* = 2) "
                 "exercised non-trivial сплит (deviation D-T414-1, self-audit; "
                 "машина не менялась)"),
        paired_realizations=dict(doc=names[0], B=B_SURR, W_list=[4, 16],
                                 k_range="1..24",
                                 max_abs_dev_vs_t412=float(worst_paired),
                                 criterion="бит-идентичность агрегатов "
                                           "mean/std/p05/p95 (want 0.0; tol "
                                           f"{ANCHOR_TOL:g}) — «те же "
                                           "реализации» между инструментами"),
        gauge_invariance=dict(doc=names[1], rstar=int(rstar_f),
                              max_abs_dev_P=float(p_dev),
                              criterion="знаковые перевороты собственных "
                                        "векторов ⇒ P_r не меняется (want 0.0)"),
        rstar_known_answer=dict(w_desc=[float(x) for x in w_g],
                                rstar=int(rstar_g), want_rstar=3,
                                threshold=R90),
    )


# ---------------------------------------------------------------------------
# trackio (формат T4.1-2/T4.1-3)
# ---------------------------------------------------------------------------
_TR = {"tr": None, "t0": None, "active": False}


def init_trackio(t0, smoke: bool = False):
    try:
        import trackio
    except Exception as e:  # noqa: BLE001
        logline(f"trackio: недоступен ({e}) — прогон без трекинга")
        return None
    run_name = "expT4_1eigspl_r1_smoke" if smoke else "expT4_1eigspl_r1"
    try:
        trackio.init(project="prism", name=run_name,
                     config=dict(device="cpu", model="none(disk-only)",
                                 log=LOG,
                                 md5=hashlib.md5(open(LOG, "rb").read()
                                                  ).hexdigest()
                                 if os.path.exists(LOG) else "",
                                 revision="r1",
                                 script_sha=sha256_file(__file__),
                                 seed=BASE_SEED,
                                 machine=MACHINE,
                                 machine_subrevision=MACHINE_SUBREVISION,
                                 npz_sha256=NPZ_SHA,
                                 t412_artifact_sha256=T412_ARTIFACT_SHA,
                                 t413_artifact_sha256=T413_ARTIFACT_SHA,
                                 B_surr=B_SURR,
                                 r90_threshold=R90,
                                 started_at=datetime.now(timezone.utc).isoformat()))
        _TR["tr"] = trackio
        _TR["active"] = True
        _TR["t0"] = t0
        trackio.log({"stage": "start", "stage_s": 0.0}, step=0)
        return trackio
    except Exception as e:  # noqa: BLE001
        logline(f"trackio: init упал ({e}) — прогон без трекинга")
        return None


def tstage(name):
    if not _TR["active"]:
        return
    try:
        _TR["tr"].log({"stage": name, "stage_s": round(time.time() - _TR["t0"], 1)},
                      step=int(time.time() - _TR["t0"]))
    except Exception:  # noqa: BLE001
        pass


def finish_trackio(status):
    if not _TR["active"]:
        return
    try:
        tr, t0 = _TR["tr"], _TR["t0"]
        dur = time.time() - t0
        tr.log({"status": status, "finished_at": datetime.now(timezone.utc).isoformat(),
                "duration_s": round(dur, 1)}, step=int(dur))
        tr.finish()
        _TR["active"] = False
    except Exception:  # noqa: BLE001
        pass


def _crash_handler():
    if _TR["active"]:
        logline("!! прогон оборван до финиша — trackio status=crash")
        finish_trackio("crash")


atexit.register(_crash_handler)


# ---------------------------------------------------------------------------
# Основной цикл
# ---------------------------------------------------------------------------
def _null_agg(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return dict(mean=float(arr.mean()), std=float(arr.std(ddof=1)),
                p05=float(np.percentile(arr, 5)), p95=float(np.percentile(arr, 95)),
                median=float(np.median(arr)))


def run_doc(n, u, d_idx, B, store_headline, curve_u, dcurve):
    """Per-doc: real (eigen-split channels) + B Фурье-суррогатов → null-распределения.

    Те же сиды, что T4.1-2/T4.1-3: seed_b = BASE_SEED + d_idx*N_SURR + b.
    Design (i): P*_doc строится из real u единственный раз и применяется к
    каждому суррогату (s^b = P*·u^b, r^b = u^b − s^b). Суррогатные строки
    НЕ пере-ренормируются (конвенция T4.1-2/T4.1-3: curve_u нормирует
    внутренне; билинейный accounting — на строках как дано).
    Возвращает (row, head_curves), где head_curves = [B][KMAX]×3 (только для
    ok-доков — headline-null) или None.
    """
    # --- real channels ---
    s, r, P, V_r, w_desc, rstar, gap, lam1 = eigen_split(u)
    st = cross_term_from_split(u, s, r, KMAX)
    g8_worst, _ = g8p_worst(u, st)
    g10_max = max(abs(st[k]["C"]) for k in range(1, KMAX + 1))
    cv = a5_curves_eig(u, s, r, curve_u, dcurve)
    deg = cv["degenerate"]
    row = {
        "rstar": int(rstar), "gap": float(gap), "lambda1": float(lam1),
        "real_R": {str(k): float(st[k]["R"]) for k in range(1, KMAX + 1)},
        "real_R_s": {str(k): float(st[k]["R_s"]) for k in range(1, KMAX + 1)},
        "real_R_r": {str(k): float(st[k]["R_r"]) for k in range(1, KMAX + 1)},
        "real_C": {str(k): float(st[k]["C"]) for k in range(1, KMAX + 1)},
        "g8p_worst": float(g8_worst),
        "g10_max_abs_C": float(g10_max),
        "degenerate_channels": deg,
        "n_dropped_tangents": cv["n_dropped"],
        "real_curves": {
            c: ([float(x) for x in cv[c]] if c not in deg else None)
            for c in ("full", "s", "r")},
    }
    if deg:
        row["real_cross_doc"] = None  # TZ NaN-политика: per-doc = NaN (null)
    else:
        row["real_cross_doc"] = {str(k): float(x) for k, x in
                                 enumerate(cross_doc_of(cv), start=1)}

    # --- null (B surrogates, design (i)) ---
    null_samples = {k: [] for k in range(1, KMAX + 1)}
    head_curves = None if not store_headline else {"full": [], "s": [], "r": []}
    n_deg_realizations = 0
    for b in range(B):
        seed_b = BASE_SEED + d_idx * N_SURR + b
        u_sb = fourier_surrogate(u, seed=seed_b)
        s_sb = u_sb @ P          # design (i): P* из real данных
        r_sb = u_sb - s_sb
        cv_b = a5_curves_eig(u_sb, s_sb, r_sb, curve_u, dcurve)
        if cv_b["degenerate"]:
            # Структурно возможно ТОЛЬКО для rank-1 P* (s-канал: все строки
            # ∝ v₁ ⇒ Vo ≡ 0 ⇒ все B реализаций NaN). Считаем все B;
            # частичная дегенерация (0 < n_deg < B) проверяется в конце.
            n_deg_realizations += 1
            continue
        xd = cross_doc_of(cv_b)
        for k in range(1, KMAX + 1):
            null_samples[k].append(float(xd[k - 1]))
        if head_curves is not None:
            head_curves["full"].append([float(x) for x in cv_b["full"]])
            head_curves["s"].append([float(x) for x in cv_b["s"]])
            head_curves["r"].append([float(x) for x in cv_b["r"]])
    fully_degenerate = (n_deg_realizations == B)
    if fully_degenerate:
        # Все реализации NaN ⇒ per-doc null не определён (JSON: null).
        row["null"] = None
        row["n_degenerate_realizations"] = int(n_deg_realizations)
        if head_curves is not None:
            # ok-док с полностью вырожденным каналом ⇒ headline невозможен.
            raise SystemExit(f"STOP: ok-док {n} с полностью вырожденным "
                             f"каналом — TZ NaN-политика предписывает loopy-only; "
                             f"fail-loud (нужен erratum)")
        return row, None
    if n_deg_realizations > 0:
        raise SystemExit(f"STOP: {n}: частичная дегенерация среди суррогатов "
                         f"({n_deg_realizations}/{B}) — TZ молчит; fail-loud")
    null_agg_out = {}
    real_cd = row["real_cross_doc"]
    for k in range(1, KMAX + 1):
        arr = np.array(null_samples[k])
        a = _null_agg(arr)
        real_v = real_cd[str(k)] if real_cd is not None else None
        m = a["mean"]
        null_agg_out[str(k)] = dict(
            cross_doc=a,
            cross_doc_z=(float(real_v - m) / a["std"] if (real_v is not None and a["std"] > 0) else None),
            cross_doc_ratio=(float(real_v / m) if (real_v is not None and m != 0) else None),
        )
    row["null"] = null_agg_out
    row["n_degenerate_realizations"] = int(n_deg_realizations)
    return row, (head_curves if head_curves is not None else None)


def _finite_check(obj, path="art"):
    """NaN/inf-скан всех числовых полей артефакта (до записи). null (None)
    — допустимый статус «статистика не определена» (TZ NaN-политика)."""
    bad = []

    def rec(o, p):
        if isinstance(o, dict):
            for k, v in o.items():
                rec(v, f"{p}.{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                rec(v, f"{p}[{i}]")
        elif isinstance(o, float):
            if not np.isfinite(o):
                bad.append(p)
    rec(obj, path)
    if bad:
        raise SystemExit(f"STOP: NaN/inf в артефакте: {bad[:10]}")


def main(smoke: bool = False):
    t0 = time.time()
    STARTED_AT_ISO = datetime.now(timezone.utc).isoformat()  # в момент СТАРТА
    global OUT, LOG
    if smoke:
        OUT = "/tmp/t414_smoke/T4_1_EIGEN_SPLIT_smoke.json"
        LOG = "/tmp/t414_smoke/t4_1_eigen_split_smoke.log"
        os.makedirs("/tmp/t414_smoke", exist_ok=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    logline(f"=== T4.1-4 data-driven eigen-сплит start "
            f"{datetime.now(timezone.utc).isoformat()} machine={MACHINE} "
            f"smoke={smoke} ===")
    init_trackio(t0, smoke=smoke)

    check_pins()
    tstage("pins")

    names_all, dom, docs = load_docs()
    lp, ok_full = loopy_flag(names_all)
    tstage("load")
    names = names_all
    smoke_headline_fallback = False
    if smoke:
        names = names[:2]  # 2 дока, B=20 — проверить цикл на малом
        ok_run = [n for n in ok_full if n in names]
        if not ok_run:  # оба smoke-дока loopy ⇒ headline по 1 доку (механика)
            ok_run = [names[0]]
            smoke_headline_fallback = True
    else:
        ok_run = ok_full
    B = 20 if smoke else B_SURR
    logline(f"{'smoke' if smoke else 'full'}: docs={len(names)} B={B} "
            f"ok_pool={len(ok_run)}")

    curve_u, dcurve = load_a5_functions()
    # Self-test — всегда на полном пуле, независимо от smoke-сужения.
    st = selftest(names_all, docs, ok_full, curve_u, dcurve)
    tstage("selftest")

    per_doc = {}
    head_curves_by_doc = {}   # ok-доки: [B][KMAX]×3
    g8_worst_overall = 0.0
    g10_worst_overall = 0.0
    for d_idx, n in enumerate(names):
        store_headline = (n in ok_run)
        row, hc = run_doc(n, docs[n], d_idx, B, store_headline,
                          curve_u, dcurve)
        row = {"dom": dom[n], "loopy": lp[n], **row}
        per_doc[n] = row
        if hc is not None:
            head_curves_by_doc[n] = hc
        logline(f"doc {n} (d={d_idx}): r*={row['rstar']} lambda1={row['lambda1']:.4f} "
                f"G8′={row['g8p_worst']:.2e} G10 max|C|={row['g10_max_abs_C']:.2e} "
                f"deg={row['degenerate_channels'] or '-'}")
        g8_worst_overall = max(g8_worst_overall, row["g8p_worst"])
        g10_worst_overall = max(g10_worst_overall, row["g10_max_abs_C"])
    tstage("per_doc_nulls")
    logline(f"G8′: max relative residual over {len(names)} docs = "
            f"{g8_worst_overall:.3e} (tol {G8_TOL})")
    if g8_worst_overall >= G8_TOL:
        raise SystemExit(f"STOP G8′: {g8_worst_overall:.3e} >= {G8_TOL} — баг счёта")
    logline(f"G10-guard: max_k|C_eig(k)| over {len(names)} docs = "
            f"{g10_worst_overall:.3e} (tol {G10_TOL})")
    if g10_worst_overall > G10_TOL:
        raise SystemExit(f"STOP G10-guard: {g10_worst_overall:.3e} > {G10_TOL} "
                         f"— баг счёта (TZ: violation = STOP)")

    # ------------------------------------------------------------------
    # Headline-уровень (ок-пул, двойная медиана A5_canon)
    # ------------------------------------------------------------------
    # ok-док с вырожденным real-каналом ⇒ headline невозможен (TZ NaN-
    # политика предписывает loopy-only; fail-loud).
    for n in ok_run:
        if per_doc[n]["degenerate_channels"]:
            raise SystemExit(f"STOP: ok-док {n} с вырожденным каналом "
                             f"{per_doc[n]['degenerate_channels']} — TZ NaN-политика "
                             f"предписывает loopy-only; fail-loud (нужен erratum)")
    real_cv = {n: {c: np.array(per_doc[n]["real_curves"][c])
                   for c in ("full", "s", "r")} for n in ok_run}
    head_real, Fm, Sm, Rm = headline_of(real_cv, ok_run)

    # B пул-уровневых реализаций: для b = 0..B-1 — двойная медиана ок-пула
    # по b-му суррогату каждого дока (то же сид-расписание, design (i)).
    head_b = []
    for b in range(B):
        cv_b = {n: {"full": np.array(head_curves_by_doc[n]["full"][b]),
                    "s": np.array(head_curves_by_doc[n]["s"][b]),
                    "r": np.array(head_curves_by_doc[n]["r"][b])}
                for n in ok_run}
        hb, _, _, _ = headline_of(cv_b, ok_run)
        head_b.append(hb)
    head_b = np.array(head_b)      # [B][KMAX]
    tstage("headline")

    def _pos_block(real_k, null_col):
        """Ключевая позиция: real vs null-распределение (mean/p05/p95/z/ratio)."""
        null_col = np.asarray(null_col, dtype=np.float64)
        mean_null = float(null_col.mean())
        std_null = float(null_col.std(ddof=1))
        return dict(real=float(real_k), null_mean=mean_null,
                    null_std=std_null,
                    null_p05=float(np.percentile(null_col, 5)),
                    null_p95=float(np.percentile(null_col, 95)),
                    null_median=float(np.median(null_col)),
                    z=(float(real_k) - mean_null) / std_null if std_null > 0 else None,
                    ratio=(float(real_k) / mean_null if mean_null != 0 else None))

    # Inputs для определения исходов K1 (TZ v1.7 + Erratum v1.7-1 (a));
    # интерпретация — ПОСЛЕ ревью (скрипт measurement-only).
    k1_real = float(head_real[0])
    k1_null = head_b[:, 0]
    k1_null_mean = float(k1_null.mean())
    sign_product = ("negative" if k1_real * k1_null_mean < 0
                    else "positive" if k1_real * k1_null_mean > 0 else "zero")
    branch_inputs = dict(
        real=k1_real, null_mean=k1_null_mean, sign_product=sign_product,
        abs_ratio=(abs(k1_real / k1_null_mean) if k1_null_mean != 0 else None),
        degenerate_null_mean=bool(abs(k1_null_mean) < DEGENERATE_NULL_TOL),
        note="исходы (α)/(β)/(γ)+вырожденный — по TZ v1.7 §4.5 T4.1-4 "
             "(приоритет (α), Erratum v1.7-1 (a)); определение — после "
             "ревью, скрипт measurement-only")

    summary = {
        "headline_ok_pool": {
            "pool": ("ok (non-loopy, A5_canon)"
                     if not smoke_headline_fallback
                     else f"smoke-fallback: {ok_run[0]} (loopy-док) — НЕ "
                          f"ok-pool; smoke-числа не интерпретируются"),
            "n_docs": len(ok_run),
            "cross_headline_k1_24": [float(x) for x in head_real],
            "medcos_full_k1_24": [float(x) for x in Fm],
            "medcos_s_k1_24": [float(x) for x in Sm],
            "medcos_r_k1_24": [float(x) for x in Rm],
            "null_k1_24": {str(k): _null_agg(head_b[:, k - 1])
                           for k in range(1, KMAX + 1)},
            "K1_k1": _pos_block(head_real[0], head_b[:, 0]),
            # K2 — дескриптор (позиция сопоставимости; Erratum v1.7-1 (i))
            "K2_k16_descriptor": _pos_block(head_real[15], head_b[:, 15]),
            # K3 — дескриптор «плато»
            "K3_band_k9_24_descriptor": dict(
                real_median=float(np.median(head_real[8:24])),
                null_median_per_b_mean=float(np.mean([np.median(head_b[b, 8:24])
                                                      for b in range(B)])),
                note="real: медиана по k=9..24 одной headline-кривой; null: "
                     "медиана по k для каждого b, затем mean по b — дескриптор"),
            "branch_inputs_K1": branch_inputs,
        },
        "per_doc_aggregates": {},
    }
    for pool, pool_names in (("ok", [n for n in names if not lp[n]]),
                             ("full", list(names))):
        pool_names = [n for n in pool_names if n in names]
        pool_names = [n for n in pool_names if per_doc[n]["real_cross_doc"] is not None]
        if not pool_names:
            continue
        # n_degenerate_excluded: для пула "ok" — вырожденные non-loopy доки;
        # для пула "full" — ВСЕ вырожденные доки (loopy + non-loopy)
        n_excl = (sum(1 for m in names
                      if per_doc[m]["real_cross_doc"] is None)
                  if pool == "full" else
                  sum(1 for m in names
                      if (not lp[m])
                      and per_doc[m]["real_cross_doc"] is None))
        ratios_k1 = [per_doc[n]["null"]["1"]["cross_doc_ratio"]
                     for n in pool_names
                     if per_doc[n]["null"]["1"]["cross_doc_ratio"] is not None]
        z_k1 = [per_doc[n]["null"]["1"]["cross_doc_z"] for n in pool_names
                if per_doc[n]["null"]["1"]["cross_doc_z"] is not None]
        n_out = 0
        for n in pool_names:
            nk = per_doc[n]["null"]["1"]["cross_doc"]
            rv = per_doc[n]["real_cross_doc"]["1"]
            n_out += (rv < nk["p05"] or rv > nk["p95"])
        summary["per_doc_aggregates"][pool] = dict(
            n_docs=len(pool_names),
            n_degenerate_excluded=int(n_excl),
            cross_doc_k1_ratio_median=(float(np.median(ratios_k1))
                                       if ratios_k1 else None),
            cross_doc_k1_z_median=float(np.median(z_k1)),
            cross_doc_k1_frac_docs_outside_p05_p95=float(n_out / len(pool_names)))
    # Secondary (пре-рег): loopy-сплит K1, per-doc level + sign_flip_frac
    # (вход для исхода (δ), Erratum v1.7-1 (c)).
    lsplit = {}
    for pool, sel in (("loopy", [n for n in names if lp[n]]),
                      ("non_loopy", [n for n in names if not lp[n]])):
        sel_defined = [n for n in sel
                       if per_doc[n]["real_cross_doc"] is not None
                       and per_doc[n]["null"] is not None]
        n_excl = len(sel) - len(sel_defined)
        if not sel_defined:
            lsplit[pool] = dict(n_docs=len(sel), n_degenerate_excluded=n_excl,
                                note="нет доков с определённой статистикой "
                                     "(пусто или все вырождены) — статистика "
                                     "не определена")
            continue
        ratios_k1 = [per_doc[n]["null"]["1"]["cross_doc_ratio"]
                     for n in sel_defined
                     if per_doc[n]["null"]["1"]["cross_doc_ratio"] is not None]
        z_k1 = [per_doc[n]["null"]["1"]["cross_doc_z"] for n in sel_defined
                if per_doc[n]["null"]["1"]["cross_doc_z"] is not None]
        real_k1 = [per_doc[n]["real_cross_doc"]["1"] for n in sel_defined]
        # sign-flip per-doc: real·null_mean_doc(k=1) < 0
        n_flip = sum(1 for n in sel_defined
                     if per_doc[n]["real_cross_doc"]["1"]
                     * per_doc[n]["null"]["1"]["cross_doc"]["mean"] < 0)
        lsplit[pool] = dict(
            n_docs=len(sel_defined),
            n_degenerate_excluded=n_excl,
            cross_doc_k1_median=float(np.median(real_k1)),
            cross_doc_k1_ratio_median=(float(np.median(ratios_k1))
                                       if ratios_k1 else None),
            cross_doc_k1_z_median=(float(np.median(z_k1)) if z_k1 else None),
            sign_flip_frac_k1=float(n_flip / len(sel_defined)))
    summary["loopy_split_K1"] = lsplit

    # Degenerate docs (TZ NaN-политика, Erratum v1.7-1 (g)): счёт публикуется.
    deg_docs = [{"name": n, "channels": per_doc[n]["degenerate_channels"],
                 "null_defined": per_doc[n]["null"] is not None}
                for n in names if per_doc[n]["degenerate_channels"]]
    summary["degenerate_docs"] = {"n": len(deg_docs), "docs": deg_docs}

    # Дескрипторы (пре-рег): r*_doc, gap, λ₁ — per-doc + распределение.
    rstars = [per_doc[n]["rstar"] for n in names]
    gaps = [per_doc[n]["gap"] for n in names]
    lam1s = [per_doc[n]["lambda1"] for n in names]
    summary["descriptors"] = {
        "rstar": {"per_doc": {n: per_doc[n]["rstar"] for n in names},
                  "median": float(np.median(rstars)),
                  "min": int(min(rstars)), "max": int(max(rstars))},
        "gap": {"per_doc": {n: per_doc[n]["gap"] for n in names},
                "median": float(np.median(gaps)),
                "min": float(min(gaps)), "max": float(max(gaps))},
        "lambda1": {"per_doc": {n: per_doc[n]["lambda1"] for n in names},
                    "median": float(np.median(lam1s)),
                    "min": float(min(lam1s)), "max": float(max(lam1s))},
    }
    tstage("summary")

    meta = dict(
        experiment="T4.1-4", machine=MACHINE, machine_subrevision=MACHINE_SUBREVISION,
        tz="docs/TZ_add_4-8.md (v1.7 §4.5 T4.1-4 + Erratum v1.7-1 (a)-(k))",
        mode="disk-only",
        script=os.path.abspath(__file__), script_sha=sha256_file(__file__),
        git_commit=os.popen("git rev-parse HEAD").read().strip(),
        pins=dict(npz_sha256=NPZ_SHA, npz_meta_sha256=NPZ_META_SHA,
                  t25_sha256=T25_SHA, a5_script_sha256=A5_SCRIPT_SHA,
                  a5_lib_sha256=A5_LIB_SHA, a5_artifact_sha256=A5_ARTIFACT_SHA,
                  t412_artifact_sha256=T412_ARTIFACT_SHA,
                  t413_artifact_sha256=T413_ARTIFACT_SHA),
        definition=dict(
            object="u_unit L23 (row-renorm, то же, что T4.1-1)",
            split="data-driven eigen-сплит: C_u = (1/T)Σ_t u_t u_tᵀ; r*_doc = "
                  "наименьшее r с суммарной энергией собственных значений ≥ 90 %; "
                  "P*_doc = проектор на подпространство первых r*_doc собственных "
                  "векторов (gauge-invariant); s_t = P*·u_t, r_t = u_t − s_t. "
                  "Design (i): P* из real данных единственный раз, применяется "
                  "ко всем B=200 суррогатам дока",
            statistics="cross_doc_eig(k) = medcos_t(Vu)_k − medcos_t(Vs)_k − "
                       "medcos_t(Vr)_k (per-doc); cross_headline_eig(k) = "
                       "двойная медиана по ок-пулу (36 доков); V_X = curve_u(X) "
                       "(AST из exp62_batt_lib.py), medcos = dcurve (AST из "
                       "exp64_A5_thread.py) — тот же A5-pipeline, что T4.1-3",
            machine_bilinear="cross_term_from_split (prism.core.masplit): "
                             "R/R_s/R_r/C per k; C_eig(k) публикуется как "
                             "guard-поле (G10-guard), не статистика",
            k_range="1..24",
            key_positions="K1=k1 (primary); K2=k16 дескриптор (позиция "
                          "сопоставимости, MA-край §4.4 п.8 в eigen-split не "
                          "имеет статуса); K3=median(k=9..24) дескриптор",
            primary_null="fourier_surrogate (prism.core.surrogates), per-doc "
                         "content-matched, те же B и сид-расписание, что "
                         "T4.1-2/T4.1-3 (paired-дизайн; cross-instrument)",
            headline_null="B пул-уровневых реализаций: двойная медиана ок-пула "
                          "по b-му суррогату каждого дока (то же сид-расписание)",
            degenerate_policy="док с вырожденным каналом ⇒ per-doc статистика = "
                              "NaN (JSON null), исключается из медиан "
                              "loopy-split, счёт публикуется (Erratum v1.7-1 (g)); "
                              "ok-док с вырожденным каналом = STOP (TZ "
                              "предписывает loopy-only)",
            surrogate_curves_not_stored="канал-кривые суррогатов не "
                                        "сериализуются (детерминированная "
                                        "регенерация: fourier_surrogate(u_n, "
                                        "seed=BASE_SEED + d*200 + b) + P*_n + "
                                        "A5 pipeline)"),
            outcome_thresholds=(f"пороги исходов (TZ v1.7 §4.5 T4.1-4 + "
                                f"Erratum v1.7-1 (a)): вырожденный = "
                                f"|null_mean(K1)| < {DEGENERATE_NULL_TOL}; "
                                f"(α) sign_product = 'negative'; (β) тот же "
                                f"знак и |real|/|null_mean| ∈ "
                                f"[{BETA_LO}, {BETA_HI}]; (γ) тот же знак, "
                                f"вне полосы; (δ) headline (β) и loopy "
                                f"sign_flip_frac_k1 >= {DELTA_LOOPY_FRAC}"),
        B_surr=B, smoke=bool(smoke), seed_base=BASE_SEED,
        seed_schedule=f"default_rng({BASE_SEED} + d*{N_SURR} + b), b=0..{B - 1} "
                      "(идентично T4.1-2/T4.1-3)",
        r90_threshold=R90,
        g8_prime=dict(tol=G8_TOL, worst_relative_resid=float(g8_worst_overall),
                      status="pass"),
        g10_guard=dict(tol=G10_TOL, worst_max_abs_C=float(g10_worst_overall),
                       status="pass",
                       note="max_k|C_eig(k)| ≤ tol на всех доках; violation = STOP"),
        selftest=st,
        started_at=STARTED_AT_ISO,
        finished_at=None, wall_s=None, status="ok",
        interpretation="NOT_INTERPRETED (исходы (α)-(δ) — после ревью)",
        multiplicity="Ключевая позиция K1 = 1 пре-регированный тест "
                     "(headline, primary-критерий знака+уровня TZ v1.7); "
                     "K2/K3 — дескрипторы; per-doc, loopy-split и остальные "
                     "k — дескрипторы/secondary, multiple-testing по ним не "
                     "заявляется (TZ v1.7)",
        done_marker="T4_1_EIGEN_SPLIT_DONE",
    )
    art = dict(meta=meta, summary=summary, per_doc=per_doc)
    meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    meta["wall_s"] = round(time.time() - t0, 1)

    # правило 19: положительный контроль _finite_check — посаженный NaN
    # обязан пойматься (иначе диагностика = декорация)
    try:
        _finite_check({"probe": [float("nan")]})
    except SystemExit:
        pass  # поймано — правильно
    else:
        raise SystemExit("STOP: _finite_check не поймал посаженный NaN")

    _finite_check(art)
    from prism.infra.artifact_io import dump_json_atomic
    dump_json_atomic(art, OUT)
    logline(f"артефакт: {OUT} (sha256 {sha256_file(OUT)[:16]}…)")
    _log.write_to(LOG)
    logline("T4_1_EIGEN_SPLIT_DONE")
    finish_trackio("ok")


if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv)
