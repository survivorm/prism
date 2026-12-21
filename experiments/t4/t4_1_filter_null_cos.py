#!/usr/bin/env python3
"""T4.1-3 — cos-space фильтр-нуль кросс-члена MA-split (disk-only,
TZ_add_4-8.md v1.6-2 §4.5 T4.1-3 + Erratum v1.6-2 (a)-(e)).

Клетка T4.1 §4.5 — cos-space половина фильтр-нуля. T4.1-2 null-тестировал
алгебраический C(k) («C_dot» §4.3); A5-headline `cross_med_resid` (двойные
медианы косинусов тангенциальных направлений) и машинный `C_cos` никогда не
null-тестировались, хотя доказательство T4 (−0.461, «плато k≥9», MA-край k=16
§4.4 п.8) живёт именно в A5-объекте (TZ v1.6-2, механизм 2).

Определения зафиксированы в TZ v1.6-2 (до кода) — §4.5 T4.1-3:
  объект per-doc : cross_doc(k,W) = medcos_t(V_u)_k − medcos_t(V_s)_k
                   − medcos_t(V_r)_k; medcos_t(X)_k = median_t cos(X_t, X_{t+k})
                   (dcurve A5); V_X = curve_u(X) (AST из exp62_batt_lib.py).
  объект headline: cross_headline(k,W) = med_ok(full)_k − med_ok(smooth)_k
                   − med_ok(resid)_k — двойная медиана A5_canon (ок-пул 36).
  машинный      : C_cos(k,W) (поле prism.masplit.ma_cross_term), per-doc.
  null (paired)  : те же B=200 Фурье-суррогатов и то же сид-расписание, что
                   T4.1-2: default_rng(20261218 + d·200 + b). Та же реализация
                   оценивается в dot-space (ma_cross_term; сверка бит-идентичности
                   real C(k) с артефактом T4.1-2) и в cos-space.
                   Два null-уровня: per-doc (own B-распределение cross_doc/C_cos)
                   и headline (B пул-уровневых реализаций: двойная медиана
                   ок-пула по b-му суррогату каждого дока, то же сид-расписание).
  ключевые позиции (пре-рег, headline, W=16): K1 = k=1, K2 = k=16 (+ dip
  smooth-канала), K3 = median(k=9..24); остальные — дескрипторы.
  исходы (α)/(β)/(γ) для K1 — критерии Erratum v1.6-2 (a); скрипт
  measurement-only (поле status = NOT_INTERPRETED; интерпретация — после
  ревью, как в T4.1-2).

Ядро (RULES_CORE): smooth_ma (prism.core.field, якорен к A5 в T4.1-2),
ma_cross_term (prism.core.masplit), fourier_surrogate (prism.core.surrogates).
curve_u/dcurve — AST-сплайсинг из закоммиченных файлов (G1′).

Измерение-only: исходы (α)-(γ) пре-рега НЕ интерпретируются скриптом.

Исходные файлы — только чтение: gen_layers_qwen.npz (+_meta.json),
t25_ekurve.json, exp64_A5_thread.py, exp62_batt_lib.py, A5_thread.json,
T4_1_FILTER_NULL.json (paired-дизайн-якорь).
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
from prism.core.masplit import g8p_worst, ma_cross_term  # noqa: E402
from prism.core.surrogates import fourier_surrogate  # noqa: E402

_log = ExpLog()
logline = _log

# ---------------------------------------------------------------------------
# Пины (G1′) — значения из T4.1-0/T4.1-1/T4.1-2 (карточки ref-exp.md), не из прозы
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

OUT = os.path.join(_REPO, "results", "e64", "T4_1_FILTER_NULL_COS.json")
LOG = os.path.join(_REPO, "logs", "e64", "t4_1_filter_null_cos.log")

MACHINE = "t4_1-cos-filter-null-r1"
MACHINE_SUBREVISION = "1.0"

W_LIST = [4, 16]
W_PRIMARY = 16          # ключевые позиции K1..K3 — на W=16 (TZ v1.6-2)
KMAX = 24
G8_TOL = 1e-12
B_SURR = 200            # Фурье-суррогатов на док (то же, что T4.1-2)
N_SURR = B_SURR         # шаг сид-расписания на док
BASE_SEED = 20261218    # база сид-расписания (то же, что T4.1-2 — paired-дизайн)
ANCHOR_TOL = 1e-13
# Якорь headline (измерен до прогона, 21.12, записан в TZ v1.6-2):
HEADLINE_K1_EXPECTED = -0.460602   # full-precision ok36 double-median cross(k=1)
HEADLINE_K16_EXPECTED = 0.535472   # full-precision ok36 double-median cross(k=16)
HEADLINE_TOL = 2e-4
# А5-артефактные (4-знаково округлённые) значения для round-репликации:
A5_ART_K1 = -0.4607
A5_ART_K16 = 0.5355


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
    ]:
        got = sha256_file(p)
        if got != sha:
            raise SystemExit(f"STOP G1′: {label} sha256 {got[:16]}… != пин {sha[:16]}…")
    logline(f"pins: 7/7 OK (npz {NPZ_SHA[:8]}, meta {NPZ_META_SHA[:8]}, "
            f"t25 {T25_SHA[:8]}, a5_script {A5_SCRIPT_SHA[:8]}, a5_lib {A5_LIB_SHA[:8]}, "
            f"a5_artifact {A5_ARTIFACT_SHA[:8]}, t412_artifact {T412_ARTIFACT_SHA[:8]})")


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
    """Те же 64 дока, что в T4.1-1/T4.1-2 (только чтение; row-renorm как в A5)."""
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
# A5 pipeline (cos-space)
# ---------------------------------------------------------------------------
def a5_curves(u, W, curve_u, dcurve):
    """Per-doc cos-space curves на окне W: full/smooth/resid (dcurve A5).

    Возвращает dict: curves {"full","smooth","resid"} [KMAX] +
    n_dropped по компонентам (G11: строки curve_u с ‖Vo‖ ≤ 1e-6).
    """
    s = smooth_ma(u, W)
    r = u - s
    ones = np.ones(u.shape[0])
    V_u = curve_u(u, ones)
    V_s = curve_u(s, ones)
    V_r = curve_u(r, ones)
    return {
        "full": dcurve(V_u),
        "smooth": dcurve(V_s),
        "resid": dcurve(V_r),
        "n_dropped": {
            "full": int(u.shape[0] - 1 - V_u.shape[0]),
            "smooth": int(u.shape[0] - 1 - V_s.shape[0]),
            "resid": int(u.shape[0] - 1 - V_r.shape[0]),
        },
    }


def cross_doc_of(curves):
    """cross_doc(k) = medcos(full)_k − medcos(smooth)_k − medcos(resid)_k."""
    f, sm, rs = curves["full"], curves["smooth"], curves["resid"]
    return np.array([f[k] - sm[k] - rs[k] for k in range(KMAX)])


def headline_of(curves_by_doc, pool_names):
    """Pool-level headline (двойная медиана A5_canon) по пулу.

    cross_headline(k) = med_pool(full)_k − med_pool(smooth)_k − med_pool(resid)_k.
    Возвращает (cross_headline [KMAX], med_full [KMAX], med_smooth [KMAX],
    med_resid [KMAX]).
    """
    F = np.median([curves_by_doc[n]["full"] for n in pool_names], axis=0)
    S = np.median([curves_by_doc[n]["smooth"] for n in pool_names], axis=0)
    R = np.median([curves_by_doc[n]["resid"] for n in pool_names], axis=0)
    return F - S - R, F, S, R


# ---------------------------------------------------------------------------
# Self-test (правило 11d) — отдельная функция, падает до SystemExit, ДО чисел
# ---------------------------------------------------------------------------
def selftest(all_names, docs, ok, curve_u, dcurve):
    """Self-test всегда на ПОЛНОМ пуле (all_names/ok из всех 64 доков):
    якорь (a) = ok36 double-median, (f) = все 64 дока. Smoke-режим прогона
    трогает только основной цикл, не self-test."""
    logline("== self-test (правило 11d) ==")
    names = all_names

    # (a) A5-headline якорь (TZ v1.6-2): full-precision ok36 double-median
    #     cross(k=1) = −0.460602 ± 2e-4, cross(k=16) = 0.535472 ± 2e-4.
    #     Round-репликация (дословно A5): per-doc значения округляются до 4
    #     знаков, медиана по ок-пулу на КАЖДЫЙ канал отдельно, затем разность
    #     (НЕ медиана по-доковых разностей) ⇒ A5_thread.json −0.4607/0.5355.
    real_cv = {}
    for n in ok:
        real_cv[n] = a5_curves(docs[n], W_PRIMARY, curve_u, dcurve)
    head, Fm, Sm, Rm = headline_of(real_cv, ok)
    dev_k1 = abs(head[0] - HEADLINE_K1_EXPECTED)
    dev_k16 = abs(head[15] - HEADLINE_K16_EXPECTED)
    logline(f"(a) A5-headline anchor: cross(k=1)={head[0]:.6f} "
            f"(expect {HEADLINE_K1_EXPECTED}, |Δ|={dev_k1:.2e}), "
            f"cross(k=16)={head[15]:.6f} (expect {HEADLINE_K16_EXPECTED}, |Δ|={dev_k16:.2e})")
    if dev_k1 >= HEADLINE_TOL or dev_k16 >= HEADLINE_TOL:
        raise SystemExit(f"SELFTEST FAIL (a): A5-headline anchor |Δ| = "
                         f"{dev_k1:.2e}/{dev_k16:.2e} >= {HEADLINE_TOL:g}")
    # round-репликация: медиана по каналу от округлённых per-doc значений
    def _med_c_rounded(cv_list, k):
        return round(float(np.median([round(float(cv_list[i][k]), 4)
                                      for i in range(len(cv_list))])), 4)
    med_f1 = _med_c_rounded([real_cv[n]["full"] for n in ok], 0)
    med_s1 = _med_c_rounded([real_cv[n]["smooth"] for n in ok], 0)
    med_r1 = _med_c_rounded([real_cv[n]["resid"] for n in ok], 0)
    med_f16 = _med_c_rounded([real_cv[n]["full"] for n in ok], 15)
    med_s16 = _med_c_rounded([real_cv[n]["smooth"] for n in ok], 15)
    med_r16 = _med_c_rounded([real_cv[n]["resid"] for n in ok], 15)
    cross_r_k1 = round(med_f1 - med_s1 - med_r1, 4)
    cross_r_k16 = round(med_f16 - med_s16 - med_r16, 4)
    logline(f"(a) round-репликация (A5-style): med_c full/sm/res k1 = "
            f"{med_f1}/{med_s1}/{med_r1} → cross(k=1)={cross_r_k1} (want {A5_ART_K1}); "
            f"k16 = {med_f16}/{med_s16}/{med_r16} → cross(k=16)={cross_r_k16} "
            f"(want {A5_ART_K16})")
    if cross_r_k1 != A5_ART_K1 or cross_r_k16 != A5_ART_K16:
        raise SystemExit(f"SELFTEST FAIL (a): round-репликация "
                         f"{cross_r_k1}/{cross_r_k16} != {A5_ART_K1}/{A5_ART_K16}")

    # (b) anchor D1: core smooth_ma ≡ A5-функция (AST из exp64_A5_thread.py)
    a5_smooth_ma = _splint(A5_SCRIPT, "smooth_ma")
    rng_a = np.random.default_rng(42)
    xa = rng_a.standard_normal((64, 32))
    d1_dev = max(float(np.max(np.abs(smooth_ma(xa, W) - a5_smooth_ma(xa, W))))
                 for W in (4, 16))
    logline(f"(b) anchor D1: core smooth_ma vs A5 (AST): max|Δ| = {d1_dev:.3e} "
            f"(tol {ANCHOR_TOL})")
    if d1_dev >= ANCHOR_TOL:
        raise SystemExit(f"SELFTEST FAIL (b): anchor D1 max|Δ|={d1_dev} >= {ANCHOR_TOL}")

    # (c) paired-дизайн: (1) fourier_surrogate детерминирован (два вызова с
    #     тем же сидом бит-идентичны); (2) real C(k) всех 64 доков × W ∈ {4,16}
    #     × k=1..24 совпадает с артефактом T4.1-2 (та же машина ma_cross_term,
    #     тот же u; ожидаем бит-идентичность, tol — ULP-шум).
    u0 = docs[names[0]]
    s1 = fourier_surrogate(u0, seed=BASE_SEED)
    s2 = fourier_surrogate(u0, seed=BASE_SEED)
    det_dev = float(np.max(np.abs(s1 - s2)))
    logline(f"(c1) surrogate determinism (wiki_0, seed={BASE_SEED}): "
            f"max|Δ| = {det_dev:.3e} (want 0.0)")
    if det_dev != 0.0:
        raise SystemExit(f"SELFTEST FAIL (c1): surrogate не детерминирован ({det_dev})")
    art412 = json.load(open(T412_ARTIFACT))
    worst = 0.0
    for n in names:
        for W in W_LIST:
            st = ma_cross_term(docs[n], W, KMAX)
            rc412 = art412["per_doc"][n][f"W{W}"]["real_C"]
            for k in range(1, KMAX + 1):
                worst = max(worst, abs(st[k]["C"] - rc412[str(k)]))
    logline(f"(c2) paired-design real C(k) vs T4_1_FILTER_NULL.json: max|Δ| over "
            f"64 docs × W{{4,16}} × k=1..24 = {worst:.3e} (want 0.0)")
    if worst >= ANCHOR_TOL:
        raise SystemExit(f"SELFTEST FAIL (c2): paired-design dev {worst}")

    # (d) fourier_surrogate known-answer (как в T4.1-2 (d)): S_x точно +
    #     фазы перемешаны + DC сохраняется.
    U0 = np.abs(np.fft.rfft(u0, axis=0)) ** 2
    U1 = np.abs(np.fft.rfft(s1, axis=0)) ** 2
    sx_abs_dev = float(np.max(np.abs(U1 - U0)))
    sx_rel = sx_abs_dev / float(np.max(U0))
    dc_dev = float(np.max(np.abs(np.fft.rfft(s1, axis=0)[0]
                                 - np.fft.rfft(u0, axis=0)[0])))
    shuffle_dev = float(np.max(np.abs(s1 - u0)))
    logline(f"(d) fourier_surrogate known-answer: max|Δ|U|²| = {sx_abs_dev:.3e}, "
            f"rel vs max-bin = {sx_rel:.3e} (want < 1e-9), DC max|Δ| = {dc_dev:.3e}, "
            f"max|Δ| surrogate-input = {shuffle_dev:.4f} (want > 0)")
    if sx_rel >= 1e-9 or dc_dev >= 1e-12 or shuffle_dev <= 0.0:
        raise SystemExit(f"SELFTEST FAIL (d): S_x/DC/shuffle: {sx_rel}/{dc_dev}/{shuffle_dev}")

    # (e) G8′ на случайном входе (тождество проверяет счёт, не данные)
    rng_e = np.random.default_rng(0)
    u_e = rng_e.standard_normal((64, 8))
    u_e = u_e / np.linalg.norm(u_e, axis=1, keepdims=True)
    st_e = ma_cross_term(u_e, 16, KMAX)
    worst_e, _ = g8p_worst(u_e, st_e)
    logline(f"(e) G8' on random input: worst = {worst_e:.3e} (tol {G8_TOL})")
    if worst_e >= G8_TOL:
        raise SystemExit(f"SELFTEST FAIL (e): G8' worst={worst_e}")

    # (f) G11: n_dropped_tangents на реальных доках (curve_u) = 0 во всех
    #     компонентах (измерено до прогона: все 64 дока без дропа).
    max_drop = 0
    for n in names:
        for W in W_LIST:
            cv = a5_curves(docs[n], W, curve_u, dcurve)
            max_drop = max(max_drop, max(cv["n_dropped"].values()))
    logline(f"(f) G11 n_dropped_tangents max over 64 docs × W{{4,16}} × 3 комп. = {max_drop}")
    if max_drop > 0:
        raise SystemExit(f"STOP G11: n_dropped_tangents = {max_drop} > 0 — "
                         f"лаги не определены (TZ §0 G11)")

    # (h) C_cos known-answer (N2, ревью R1): наивная Python-цикловая реализация
    #     формулы C_cos(k) = (1/(T−k))·Σ_t [cos(s_t,r_{t+k}) + cos(s_{t+k},r_t)]
    #     vs ma_cross_term (ядро) на малом случайном входе (T=50, D=3,
    #     default_rng(0), W∈{4,16}, k=1..10). Допуск — относительная разность
    #     < 1e-13 (порядок сложения = ULP-шум; обоснование — ревизия v1.6-1.1).
    #     s_t берётся из smooth_ma (якорен в (b) бит-идентичностью к A5).
    rng_h = np.random.default_rng(0)
    u_h = rng_h.standard_normal((50, 3))
    max_dev_h = 0.0
    for W_h in (4, 16):
        st_h = ma_cross_term(u_h, W_h, 10)
        s_h = smooth_ma(u_h, W_h)
        r_h = u_h - s_h
        for k in range(1, 11):
            tot = 0.0
            for t in range(50 - k):
                a, b = s_h[t], r_h[t + k]
                nab = float(np.linalg.norm(a) * np.linalg.norm(b))
                tot += (float(a @ b) / nab) if nab > 0.0 else 0.0
                c, d = r_h[t], s_h[t + k]
                ncd = float(np.linalg.norm(c) * np.linalg.norm(d))
                tot += (float(c @ d) / ncd) if ncd > 0.0 else 0.0
            naive_ccos = tot / (50 - k)
            vec_ccos = st_h[k]["C_cos"]
            max_dev_h = max(max_dev_h,
                            abs(vec_ccos - naive_ccos)
                            / max(abs(vec_ccos), abs(naive_ccos), 1e-30))
    logline(f"(h) C_cos known-answer (naive vs ma_cross_term, T=50 D=3 "
            f"W∈{{4,16}} k=1..10): max rel dev = {max_dev_h:.3e} (want < 1e-13)")
    if max_dev_h > 1e-13:
        raise SystemExit(f"SELFTEST FAIL (h): C_cos max rel dev = "
                         f"{max_dev_h:.3e} > 1e-13")

    # (g) Вырожденный вход (11d): постоянный ряд ⇒ все строки U параллельны ⇒
    #     curve_u отбрасывает ВСЕ Vo (‖Vo‖ = 0) ⇒ V пустой ⇒ dcurve = NaN
    #     (np.median пустого среза). Машина НЕ определяет статистику на
    #     полностью вырожденном входе — это задокументировано, а не молча;
    #     на реальных доках G11-гейт (f) гарантирует, что случай не возникает.
    u_const = np.ones((32, 8))
    Vc = curve_u(u_const, np.ones(32))
    dropped_const = int(31 - Vc.shape[0])
    logline(f"(g) degenerate constant series: curve_u rows kept = {Vc.shape[0]}/31, "
            f"dropped = {dropped_const} (want 31 — полная вырожденность отловлена "
            f"G11-счётом, статистика на входе не определена)")
    if dropped_const != 31:
        raise SystemExit(f"SELFTEST FAIL (g): constant series dropped = "
                         f"{dropped_const} != 31")

    logline("== self-test PASS ==")
    return dict(a5_headline_anchor=dict(
        cross_k1=float(head[0]), cross_k16=float(head[15]),
        expected_k1=HEADLINE_K1_EXPECTED, expected_k16=HEADLINE_K16_EXPECTED,
        tol=HEADLINE_TOL,
        round_reproduction=dict(med_c_full_k1=med_f1, med_c_smooth_k1=med_s1,
                                med_c_resid_k1=med_r1, cross_k1=cross_r_k1,
                                med_c_full_k16=med_f16, med_c_smooth_k16=med_s16,
                                med_c_resid_k16=med_r16, cross_k16=cross_r_k16)),
        anchor_D1_max_abs_dev=float(d1_dev),
        paired_design=dict(surrogate_determinism_max_abs_dev=float(det_dev),
                           t412_real_C_max_abs_dev=float(worst),
                           criterion="бит-идентичность (want 0.0); tol "
                           f"{ANCHOR_TOL:g} — ULP-шум"),
        fourier=dict(sx_max_abs_dev=sx_abs_dev, sx_max_rel_dev_vs_maxbin=sx_rel,
                     dc_max_abs_dev=float(dc_dev)),
        g8p_worst_random=float(worst_e),
        g11_max_dropped_tangents=int(max_drop),
        ccos_known_answer_max_rel_dev=float(max_dev_h),
        degenerate_constant_series=dict(rows_kept=int(Vc.shape[0]),
                                        rows_dropped=dropped_const,
                                        note="статистика на полностью вырожденном "
                                             "входе не определена (V пустой ⇒ dcurve NaN); "
                                             "на реальных доках G11-гейт (f) = 0"))


# ---------------------------------------------------------------------------
# trackio (формат T4.1-2)
# ---------------------------------------------------------------------------
_TR = {"tr": None, "t0": None, "active": False}


def init_trackio(t0, smoke: bool = False):
    try:
        import trackio
    except Exception as e:  # noqa: BLE001
        logline(f"trackio: недоступен ({e}) — прогон без трекинга")
        return None
    run_name = "expT4_1cosnull_r1_smoke" if smoke else "expT4_1cosnull_r1"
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
                                 B_surr=B_SURR,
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


def run_doc(u, d_idx, B, curve_u, dcurve):
    """Per-doc: real (dot + cos spaces) + B Фурье-суррогатов → null-распределения.

    Те же сиды, что T4.1-2: seed_b = BASE_SEED + d_idx*N_SURR + b.
    На каждом суррогате: ma_cross_term (dot-space, оба W) + A5 pipeline
    (cos-space, оба W). Возвращает (row, extra), где extra — транзитные
    массивы (не сериализуются): W16-канал-кривые суррогатов [B][KMAX] ×3
    (для headline-null) и dot-выборки C (для paired-null сверки с T4.1-2).
    """
    row = {}
    for W in W_LIST:
        st_real = ma_cross_term(u, W, KMAX)
        g8_worst, _ = g8p_worst(u, st_real)
        cv_real = a5_curves(u, W, curve_u, dcurve)
        row[f"W{W}"] = {
            "real_C": {str(k): float(st_real[k]["C"]) for k in range(1, KMAX + 1)},
            "real_C_dot": {str(k): float(st_real[k]["C_dot"]) for k in range(1, KMAX + 1)},
            "real_C_cos": {str(k): float(st_real[k]["C_cos"]) for k in range(1, KMAX + 1)},
            "real_R": {str(k): float(st_real[k]["R"]) for k in range(1, KMAX + 1)},
            "real_R_s": {str(k): float(st_real[k]["R_s"]) for k in range(1, KMAX + 1)},
            "real_R_r": {str(k): float(st_real[k]["R_r"]) for k in range(1, KMAX + 1)},
            "g8p_worst": float(g8_worst),
            "real_cross_doc": {str(k): float(x) for k, x in
                               enumerate(cross_doc_of(cv_real), start=1)},
            "real_curves": {c: [float(x) for x in cv_real[c]]
                            for c in ("full", "smooth", "resid")},
            "n_dropped_tangents": cv_real["n_dropped"],
            "null": {},
        }
    null = {W: {k: {"cross_doc": [], "C_cos": [], "C": []} for k in range(1, KMAX + 1)}
            for W in W_LIST}
    head_full = []   # [B][KMAX] medcos(V_u) W16
    head_smooth = []
    head_resid = []
    for b in range(B):
        seed_b = BASE_SEED + d_idx * N_SURR + b
        u_s = fourier_surrogate(u, seed=seed_b)
        for W in W_LIST:
            st_s = ma_cross_term(u_s, W, KMAX)
            cv_s = a5_curves(u_s, W, curve_u, dcurve)
            xd = cross_doc_of(cv_s)
            for k in range(1, KMAX + 1):
                null[W][k]["cross_doc"].append(float(xd[k - 1]))
                null[W][k]["C_cos"].append(float(st_s[k]["C_cos"]))
                null[W][k]["C"].append(float(st_s[k]["C"]))
            if W == W_PRIMARY:
                head_full.append(cv_s["full"])
                head_smooth.append(cv_s["smooth"])
                head_resid.append(cv_s["resid"])
    for W in W_LIST:
        agg = {}
        for k in range(1, KMAX + 1):
            cd = np.array(null[W][k]["cross_doc"])
            cc = np.array(null[W][k]["C_cos"])
            real_cd = row[f"W{W}"]["real_cross_doc"][str(k)]
            real_cc = row[f"W{W}"]["real_C_cos"][str(k)]
            a1 = _null_agg(cd)
            a2 = _null_agg(cc)
            m1, m2 = a1["mean"], a2["mean"]
            agg[str(k)] = dict(
                cross_doc=a1,
                cross_doc_z=(real_cd - m1) / a1["std"] if a1["std"] > 0 else 0.0,
                cross_doc_ratio=(real_cd / m1 if m1 != 0 else None),
                C_cos=a2,
                C_cos_z=(real_cc - m2) / a2["std"] if a2["std"] > 0 else 0.0,
                C_cos_ratio=(real_cc / m2 if m2 != 0 else None),
            )
        row[f"W{W}"]["null"] = agg
    extra = {
        "surr_w16_channel_curves": (np.array(head_full), np.array(head_smooth),
                                    np.array(head_resid)),
        "surr_C_samples": {W: {k: np.array(null[W][k]["C"]) for k in range(1, KMAX + 1)}
                           for W in W_LIST},
    }
    return row, extra


def _finite_check(obj, path="art"):
    """NaN/inf-скан всех числовых полей артефакта (до записи)."""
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
        OUT = "/tmp/t413_smoke/T4_1_FILTER_NULL_COS_smoke.json"
        LOG = "/tmp/t413_smoke/t4_1_filter_null_cos_smoke.log"
        os.makedirs("/tmp/t413_smoke", exist_ok=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    logline(f"=== T4.1-3 cos-space фильтр-нуль start "
            f"{datetime.now(timezone.utc).isoformat()} machine={MACHINE} "
            f"smoke={smoke} ===")
    init_trackio(t0, smoke=smoke)

    check_pins()
    tstage("pins")

    names_all, dom, docs = load_docs()
    lp, ok_full = loopy_flag(names_all)
    tstage("load")
    names = names_all
    if smoke:
        names = names[:2]  # 2 дока, B=20 — проверить цикл на малом
        ok_run = [n for n in ok_full if n in names]
        if not ok_run:  # оба smoke-дока loopy ⇒ headline по 1 доку (механика, не число)
            ok_run = [names[0]]
    else:
        ok_run = ok_full
    B = 20 if smoke else B_SURR
    logline(f"{'smoke' if smoke else 'full'}: docs={len(names)} B={B} ok_pool={len(ok_run)}")

    curve_u, dcurve = load_a5_functions()
    # Self-test — всегда на полном пуле (якорь (a) = ok36, G11 = 64 дока),
    # независимо от smoke-сужения основного цикла.
    st = selftest(names_all, docs, ok_full, curve_u, dcurve)
    tstage("selftest")

    per_doc = {}
    extras = {}
    g8_worst_overall = 0.0
    for d_idx, n in enumerate(names):
        row, extra = run_doc(docs[n], d_idx, B, curve_u, dcurve)
        row = {"dom": dom[n], "loopy": lp[n], **row}
        per_doc[n] = row
        extras[n] = extra
        logline(f"doc {n} (d={d_idx}): G8′ worst W16={row['W16']['g8p_worst']:.2e}, "
                f"cross_doc(k=1,W16) real={row['W16']['real_cross_doc']['1']:.4f} "
                f"null_mean={row['W16']['null']['1']['cross_doc']['mean']:.4f}")
        g8_worst_overall = max(g8_worst_overall, row["W16"]["g8p_worst"],
                               row["W4"]["g8p_worst"])
    tstage("per_doc_nulls")
    logline(f"G8′: max relative residual over all docs = {g8_worst_overall:.3e} "
            f"(tol {G8_TOL})")
    if g8_worst_overall >= G8_TOL:
        raise SystemExit(f"STOP G8′: {g8_worst_overall:.3e} >= {G8_TOL} — баг счёта")

    # paired-null сверка (M1, ревью R1 — расширено на все 64 дока): dot-выборки
    # C на наших суррогатах vs агрегаты артефакта T4.1-2 (те же сиды ⇒ те же
    # реализации; верифицировано до прогона: B=200 wiki_0 max|Δ| = 0.0 побитово).
    # Только в full-режиме: smoke B=20 — подмножество B=200 ⇒ агрегаты
    # различаются (эффект подмножества, не рассхождение сидов).
    art412 = json.load(open(T412_ARTIFACT))
    if B != B_SURR:
        logline(f"paired-null check: SKIPPED (B={B} < {B_SURR} — подмножество "
                f"выборок T4.1-2, агрегаты не сравнимы)")
        paired_worst = None
    else:
        paired_worst = 0.0
        n_combos = 0
        for n in names:  # все доки (extras[n]["surr_C_samples"] хранятся для всех)
            for W in W_LIST:
                for k in range(1, KMAX + 1):
                    ours = extras[n]["surr_C_samples"][W][k]
                    theirs = art412["per_doc"][n][f"W{W}"]["null"][str(k)]
                    for fld in ("mean", "std", "p05", "p95"):
                        our_val = (float(ours.mean()) if fld == "mean"
                                   else float(ours.std(ddof=1)) if fld == "std"
                                   else float(np.percentile(ours,
                                                             {"p05": 5, "p95": 95}[fld])))
                        paired_worst = max(paired_worst, abs(our_val - theirs[fld]))
                    n_combos += 1
        logline(f"paired-null check ({len(names)} дока × W{{4,16}} × k=1..24, "
                f"{n_combos} комбинаций): max|Δ| dot-null агрегатов vs "
                f"T4_1_FILTER_NULL.json = {paired_worst:.3e} "
                f"(want 0.0; tol {ANCHOR_TOL:g})")
        if paired_worst >= ANCHOR_TOL:
            raise SystemExit(f"STOP paired-null: {paired_worst:.3e} >= "
                             f"{ANCHOR_TOL:g} — сид-расписание или суррогаты "
                             f"расходятся с T4.1-2")
    tstage("paired_null_check")

    # ------------------------------------------------------------------
    # Headline-уровень (ок-пул, двойная медиана A5_canon)
    # ------------------------------------------------------------------
    real_cv = {n: {"full": np.array(per_doc[n]["W16"]["real_curves"]["full"]),
                   "smooth": np.array(per_doc[n]["W16"]["real_curves"]["smooth"]),
                   "resid": np.array(per_doc[n]["W16"]["real_curves"]["resid"])}
               for n in ok_run}
    head_real, Fm, Sm, Rm = headline_of(real_cv, ok_run)

    # B пул-уровневых реализаций: для b = 0..B-1 — двойная медиана ок-пула
    # по b-му суррогату каждого дока (то же сид-расписание).
    head_b = []
    smooth_b_k16 = []
    for b in range(B):
        cv_b = {}
        for n in ok_run:
            Fb, Sb, Rb = extras[n]["surr_w16_channel_curves"]
            cv_b[n] = {"full": np.array(Fb[b]), "smooth": np.array(Sb[b]),
                       "resid": np.array(Rb[b])}
        hb, _, _, _ = headline_of(cv_b, ok_run)
        head_b.append(hb)
        smooth_b_k16.append(float(np.median([cv_b[n]["smooth"][15] for n in ok_run])))
    head_b = np.array(head_b)      # [B][KMAX]
    smooth_b_k16 = np.array(smooth_b_k16)  # [B]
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
                    z=(float(real_k) - mean_null) / std_null if std_null > 0 else 0.0,
                    ratio=(float(real_k) / mean_null if mean_null != 0 else None))

    summary = {
        "headline_W16_ok_pool": {
            "pool": "ok (non-loopy, A5_canon)", "n_docs": len(ok_run),
            "cross_headline_k1_24": [float(x) for x in head_real],
            "medcos_full_k1_24": [float(x) for x in Fm],
            "medcos_smooth_k1_24": [float(x) for x in Sm],
            "medcos_resid_k1_24": [float(x) for x in Rm],
            "null_k1_24": {str(k): _null_agg(head_b[:, k - 1])
                           for k in range(1, KMAX + 1)},
            "K1_k1": _pos_block(head_real[0], head_b[:, 0]),
            "K2_k16": _pos_block(head_real[15], head_b[:, 15]),
            "K2_smooth_dip_k16": _pos_block(Sm[15], smooth_b_k16),
            "K3_band_k9_24": dict(
                real_median=float(np.median(head_real[8:24])),
                null_median_per_b_mean=float(np.mean([np.median(head_b[b, 8:24])
                                                      for b in range(B)])),
                note="real: медиана по k=9..24 одной headline-кривой; null: "
                     "медиана по k для каждого b, затем mean по b — дескриптор"),
            "velik_relative_to_channels_k1": dict(
                cross_abs=float(abs(head_real[0])),
                smooth_abs=float(abs(Sm[0])), resid_abs=float(abs(Rm[0])),
                note="критерий «велик» (a) Erratum v1.6-2: |cross(k)| > "
                     "max(|smooth(k)|, |resid(k)|)"),
        },
        "per_doc_aggregates": {},
    }
    for W in W_LIST:
        for pool, pool_names in (("ok", [n for n in names if not lp[n]]),
                                 ("full", list(names))):
            pool_names = [n for n in pool_names if n in names]
            if not pool_names:  # smoke: пул может быть пуст (все smoke-доки loopy)
                continue
            ratios_k1 = [per_doc[n][f"W{W}"]["null"]["1"]["cross_doc_ratio"]
                         for n in pool_names
                         if per_doc[n][f"W{W}"]["null"]["1"]["cross_doc_ratio"] is not None]
            z_k1 = [per_doc[n][f"W{W}"]["null"]["1"]["cross_doc_z"] for n in pool_names]
            n_out = 0
            for n in pool_names:
                nk = per_doc[n][f"W{W}"]["null"]["1"]["cross_doc"]
                rv = per_doc[n][f"W{W}"]["real_cross_doc"]["1"]
                n_out += (rv < nk["p05"] or rv > nk["p95"])
            summary["per_doc_aggregates"][f"W{W}_{pool}"] = dict(
                n_docs=len(pool_names),
                cross_doc_k1_ratio_median=(float(np.median(ratios_k1))
                                           if ratios_k1 else None),
                cross_doc_k1_z_median=float(np.median(z_k1)),
                cross_doc_k1_frac_docs_outside_p05_p95=float(n_out / len(pool_names)))
    # Secondary (пре-рег): loopy-сплит K1, per-doc level, W16
    lsplit = {}
    for pool, sel in (("loopy", [n for n in names if lp[n]]),
                      ("non_loopy", [n for n in names if not lp[n]])):
        if not sel:
            continue
        ratios_k1 = [per_doc[n]["W16"]["null"]["1"]["cross_doc_ratio"]
                     for n in sel
                     if per_doc[n]["W16"]["null"]["1"]["cross_doc_ratio"] is not None]
        z_k1 = [per_doc[n]["W16"]["null"]["1"]["cross_doc_z"] for n in sel]
        real_k1 = [per_doc[n]["W16"]["real_cross_doc"]["1"] for n in sel]
        lsplit[pool] = dict(
            n_docs=len(sel),
            cross_doc_k1_median=float(np.median(real_k1)),
            cross_doc_k1_ratio_median=(float(np.median(ratios_k1))
                                       if ratios_k1 else None),
            cross_doc_k1_z_median=float(np.median(z_k1)))
    summary["loopy_split_K1_W16"] = lsplit
    tstage("summary")

    meta = dict(
        experiment="T4.1-3", machine=MACHINE, machine_subrevision=MACHINE_SUBREVISION,
        tz="docs/TZ_add_4-8.md (v1.6-2 §4.5 T4.1-3 + Erratum v1.6-2)",
        mode="disk-only",
        script=os.path.abspath(__file__), script_sha=sha256_file(__file__),
        git_commit=os.popen("git rev-parse HEAD").read().strip(),
        pins=dict(npz_sha256=NPZ_SHA, npz_meta_sha256=NPZ_META_SHA,
                  t25_sha256=T25_SHA, a5_script_sha256=A5_SCRIPT_SHA,
                  a5_lib_sha256=A5_LIB_SHA, a5_artifact_sha256=A5_ARTIFACT_SHA,
                  t412_artifact_sha256=T412_ARTIFACT_SHA),
        definition=dict(
            object="u_unit L23 (row-renorm)",
            cos_space="cross_doc(k,W) = medcos_t(Vu)_k − medcos_t(Vs)_k − medcos_t(Vr)_k; "
                     "cross_headline(k,W) = двойная медиана по ок-пулу (A5_canon); "
                     "V_X = curve_u(X) (AST из exp62_batt_lib.py), medcos = dcurve (AST)",
            machine_cos="C_cos(k,W) — поле ma_cross_term",
            k_range="1..24", W_list=W_LIST, W_primary=W_PRIMARY,
            key_positions="K1=k1, K2=k16(+smooth dip), K3=median(k=9..24) — headline W16",
            primary_null="fourier_surrogate (D2), per-doc content-matched, "
                         "те же B и сид-расписание, что T4.1-2 (paired-дизайн)",
            headline_null="B пул-уровневых реализаций: двойная медиана ок-пула "
                          "по b-му суррогату каждого дока (то же сид-расписание)",
            surrogate_curves_not_stored="канал-кривые суррогатов и dot-выборки C не "
                                        "сериализуются (детерминированная регенерация: "
                                        "fourier_surrogate(u_n, seed=BASE_SEED + d*200 + b) "
                                        "+ A5 pipeline / ma_cross_term)"),
        B_surr=B, seed_base=BASE_SEED,
        seed_schedule=f"default_rng({BASE_SEED} + d*{N_SURR} + b), b=0..{B - 1} "
                      "(идентично T4.1-2)",
        g8_prime=dict(tol=G8_TOL, worst_relative_resid=float(g8_worst_overall),
                      status="pass"),
        paired_null_check=dict(docs=len(names),  # M1 (review R1): все доки
                               max_abs_dev_vs_t412=(float(paired_worst)
                                                    if paired_worst is not None
                                                    else None),
                               fields="mean/std/p05/p95 C-null, W∈{4,16}, k=1..24",
                               criterion="want 0.0; tol "
                                         f"{ANCHOR_TOL:g}; smoke (B<200) — "
                                         "skipped, подмножество выборок"),
        selftest=st,
        started_at=STARTED_AT_ISO,
        finished_at=None, wall_s=None, status="ok",
        interpretation="NOT_INTERPRETED (исходы (α)-(γ) — после ревью)",
        multiplicity="Ключевые позиции K1/K2/K3 = 3 пре-регированных теста "
                     "(headline, W16); per-doc и остальные k/W — дескрипторы, "
                     "multiple-testing по ним не заявляется (TZ v1.6-2)",
        done_marker="T4_1_FILTER_NULL_COS_DONE",
    )
    art = dict(meta=meta, summary=summary, per_doc=per_doc)
    meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    meta["wall_s"] = round(time.time() - t0, 1)

    _finite_check(art)
    from prism.infra.artifact_io import dump_json_atomic
    dump_json_atomic(art, OUT)
    logline(f"артефакт: {OUT} (sha256 {sha256_file(OUT)[:16]}…)")
    _log.write_to(LOG)
    logline("T4_1_FILTER_NULL_COS_DONE")
    finish_trackio("ok")


if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv)
