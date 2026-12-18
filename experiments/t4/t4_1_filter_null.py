#!/usr/bin/env python3
"""T4.1-2 — фильтр-нуль кросс-члена MA-split (disk-only, TZ_add_4-8.md v1.6 §4.5 T4.1-2 + §4.3 G4-3).

Клетка T4.1 §4.5 «Кросс-член: три клетки (disk-only)» — третья подклетка:
  T4.1-2: тот же сплит на Фурье-суррогате + blk/AR; профиль при фиксированной ΣC.

Определения зафиксированы в TZ v1.6 (до кода) — §4.5 T4.1-2 + §4.3 «Фильтр-нуль
ОБЯЗАТЕЛЕН (G4-3)»:
  объект   : u_unit L23 = строки gen_layers_qwen.npz[f"{doc}_L23_u"], row-renorm
             `/max(‖·‖,1e-12)` (как в T4.1-1); T=384, D=1024, 64 дока
  сплит    : s_t = smooth_ma(u, W) (prism.field.smooth_ma = D1, A5_canon дословно,
             эффективные тапы −(w//2−1)..+(w//2), erratum v1.6-1.4), r_t = u_t − s_t
  C(k,W)   = Σ_t [⟨s_t,r_{t+k}⟩ + ⟨s_{t+k},r_t⟩] (prism.masplit.ma_cross_term = D3)
  G8′      : R = R_s + R_r + C (prism.masplit.g8p_worst, tol 1e-12)
  primary null    : fourier_surrogate (prism.surrogates = D2) B=200/док,
                    сид-расписание default_rng(BASE + d*N_SURR + b)
  secondary null  : block_bootstrap(block_len=16) + ar_surrogate(p_order=2)
                    (выбор параметров — выбор эксперимента, TZ r2 §2.3)
  unit-test       : белый вход T=200000 ≫ W=16, C(k)/σ² vs closed form
                    (формула TZ v1.3: k=8 = 0 — erratum v1.6-1.5 снят v1.6-1.6;
                    TZ v1.3 цветные значения k=1/7/9/15 воспроизводятся)
  ΣC (G4-1)       : Σ_{k≥1} C(k) = (‖Σx‖²−‖Σs‖²−‖Σr‖²)/2 − Σ_t⟨s_t,r_t⟩;
                    инвариантна к СОВМЕСТНОЙ перестановке пар (s_t,r_t) (G4-2)
                    ⇒ НЕ тестовая статистика; тест только на ПРОФИЛЬ (per-k форма)
  сравнение       : per-k профиль real vs per-doc null-распределение
                    (percentile/z), а не сумма (TZ r2 §3.4: ΣC — как check)

Измерение-only: исходы (i)-(iv) пре-рега НЕ интерпретируются скриптом
(поле status = NOT_INTERPRETED; интерпретация — после ревью).

Ядро (RULES_CORE п.1/§В): D1/D2/D3 + loopy_flag перенесены в prism/ в этом же
раунде (TZ T4_1_2_arch.md r2). T4.1-1 артефакт (results/e64/T4_1_CROSS.json)
и скрипт t4_1_cross.py — только чтение (behavioral-якорь D3).

Исходные файлы — только чтение: gen_layers_qwen.npz (+_meta.json),
t25_ekurve.json, exp64_A5_thread.py (AST-сплайн для якоря), A5_thread.json.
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
from prism.core.surrogates import ar_surrogate, block_bootstrap, fourier_surrogate  # noqa: E402

_log = ExpLog()
logline = _log

# ---------------------------------------------------------------------------
# Пины (G1′) — значения из T4.1-1 (manifests/доски), не из прозы
# ---------------------------------------------------------------------------
NPZ = "/data/prism_kernels/exp62/gen_layers_qwen.npz"
NPZ_SHA = "f142f297ec16209d1520cf6f4ee46fdd2543b0d73f566a69d93c26771349fdd7"
NPZ_META = NPZ.replace(".npz", "_meta.json")
T25 = os.path.join(_REPO, "results", "e63", "t25_ekurve.json")
T25_SHA = "b7f865bc74378abcb1637811d7c09bddde246309cc3bcb68fc99f17cca7a5e6a"
A5_SCRIPT = os.path.join(_REPO, "experiments", "e61_70", "exp64_A5_thread.py")
A5_SCRIPT_SHA = "c9ecd4e6c6e5a44239777c26552f9baab652db3b848f89ca72d02106568f94f4"
A5_ARTIFACT = os.path.join(_REPO, "results", "e64", "A5_thread.json")
A5_ARTIFACT_SHA = "c5a50dd508d4afaa5ac1035c7d53f9d50c15c5f21b530445fefc356676d814ce"
T411_SCRIPT = os.path.join(_REPO, "experiments", "t4", "t4_1_cross.py")
T411_ARTIFACT = os.path.join(_REPO, "results", "e64", "T4_1_CROSS.json")
T411_ARTIFACT_SHA = "33cb5dafca59b0dc"  # [:16], карточка ref-exp.md (запрос 31)

OUT = os.path.join(_REPO, "results", "e64", "T4_1_FILTER_NULL.json")
LOG = os.path.join(_REPO, "logs", "e64", "t4_1_filter_null.log")

MACHINE = "t4_1-filter-null-r1"
MACHINE_SUBREVISION = "1.1"
# 1.0: первый прогон по TZ_T4_1_2_arch.md r2 (ядро D1-D3 + loopy_flag в том же раунде).
# 1.1: фикс meta.started_at (в r1 записывался в момент сборки meta на финале,
#      started_at == finished_at; фактическое начало = finished_at − wall_s).
#      Математика и сид-расписание не менялись.

W_LIST = [4, 16]
KMAX = 24
G8_TOL = 1e-12
B_SURR = 200          # Фурье-суррогатов на док (TZ r2 §5 Q3: разумный нижний порог)
N_SURR = B_SURR       # шаг сид-расписания на док
BASE_SEED = 20261218  # база сид-расписания (фиксирована, не глобальный сид)
AR_ORDER = 2          # secondary-null: выбор эксперимента (TZ r2 §2.3)
BLOCK_LEN = 16        # secondary-null: выбор эксперимента (TZ r2 §2.3)
WHITE_T = 200000      # unit-test: T ≫ W (TZ §4.3 D8)
WHITE_D = 8
WHITE_SEED = 20261218
ANCHOR_TOL = 1e-13    # behavioral-якоря D1/D3 (TZ r2 §2.1)
UNIT_TOL = 1e-3       # unit-test (a): абсолютный допуск (≈12 SE при T·D=1.6e6;
                      # девиация от «3-го знака» TZ §4.3 G4-3 — см. selftest)


def check_pins():
    """G1′: все входные файлы на месте, shas совпадают. STOP иначе."""
    for p, sha, label in [
        (NPZ, NPZ_SHA, "gen_layers_qwen.npz"),
        (T25, T25_SHA, "t25_ekurve.json"),
        (A5_SCRIPT, A5_SCRIPT_SHA, "exp64_A5_thread.py"),
        (A5_ARTIFACT, A5_ARTIFACT_SHA, "A5_thread.json"),
    ]:
        got = sha256_file(p)
        if got != sha:
            raise SystemExit(f"STOP G1′: {label} sha256 {got[:16]}… != пин {sha[:16]}…")
    t411_sha16 = sha256_file(T411_ARTIFACT)[:16]
    if t411_sha16 != T411_ARTIFACT_SHA:
        raise SystemExit(f"STOP G1′: T4_1_CROSS.json sha256 {t411_sha16} != пин "
                         f"{T411_ARTIFACT_SHA} (артефакт T4.1-1 не тронут)")
    logline(f"pins: 5/5 OK (npz {NPZ_SHA[:8]}, t25 {T25_SHA[:8]}, "
            f"a5_script {A5_SCRIPT_SHA[:8]}, a5_artifact {A5_ARTIFACT_SHA[:8]}, "
            f"t4_1_cross {t411_sha16[:8]})")


def load_docs():
    """Те же 64 дока, что в T4.1-1 (только чтение; row-renorm как в T4.1-1)."""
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


def load_pair_stats_ast():
    """Behavioral-якорь D3: pair_stats из t4_1_cross.py через AST (не импорт —
    модуль исполняемый; схема splin_smooth_ma из T4.1-1)."""
    src = open(T411_SCRIPT, encoding="utf-8").read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "pair_stats")
    code = compile(ast.Module(body=[fn], type_ignores=[]), T411_SCRIPT, "exec")
    ns = {"np": np, "KMAX": KMAX}
    exec(code, ns)  # noqa: S102 — pinned file, G1′-якорь
    return ns["pair_stats"]


# ---------------------------------------------------------------------------
# Self-test (правило 11d) — отдельная функция, падает до SystemExit, ДО чисел
# ---------------------------------------------------------------------------
def _closed_form_w16(k):
    """Closed form белого входа W=16 (тапы A5 −7..+8), TZ v1.3:
    C(k)/σ² на единицу T·D = 2[1{k≤7}/16 − (16−k)/256] + 1{k=8}/16 (k=1..15),
    0 при k≥16. При k=8 формула даёт 2[−8/256] + 1/16 = 0 — это ВЕРНО
    (erratum v1.6-1.5, утверждавший k=8 = +1/16, снят v1.6-1.6: его зонд
    измерял прямой член Σ_t<s_t,u_{t+8}> ≈ σ²/W без вычитания overlap
    <s_t,s_{t+8}> = 8/W²; полный C(8) ≈ 0, симуляция seed 20261218).
    """
    if 1 <= k <= 15:
        direct = 1.0 / 16.0 if k <= 7 else 0.0
        return 2.0 * (direct - (16 - k) / 256.0) + (1.0 / 16.0 if k == 8 else 0.0)
    return 0.0


def selftest(names, docs):
    logline("== self-test (правило 11d) ==")

    # (a) unit-test (TZ §4.3 D8): белый вход, T ≫ W, C(k)/σ² vs closed form
    #     (формула v1.3; v1.6-1.5 снят v1.6-1.6). Критерий: абсолютный допуск
    #     UNIT_TOL = 1e-3 ≈ 12 SE при T·D = 1.6e6 (замер: per-column разброс
    #     k=8 ≈ 2.3e-4 (D=1) / ≈8e-5 (D=8)). ДЕВИАЦИЯ от TZ §4.3 G4-3
    #     «совпадение до 3-го знака»: при T=200k, D=8 разрешение 3-го знака
    #     ≈ 1e-5, а SE ≈ 8e-5..2.3e-4 — «3-й знак» недостижим статистически
    #     (прохождение erratum v1.6-1.5 на k=1 (+0.00778 → round3 = 0.0078)
    #     было удачной выборкой, не гарантией). Допуск 1e-3 всё равно
    #     на 62× меньше ошибки снятого erratum (0.0625).
    rng_w = np.random.default_rng(WHITE_SEED)
    u_w = rng_w.standard_normal((WHITE_T, WHITE_D))
    sigma2 = float(u_w.var())  # population variance (ddof=0)
    st_w = ma_cross_term(u_w, 16, KMAX)
    td = float(WHITE_T * WHITE_D)
    unit_rows = []
    n_ok = 0
    for k in range(1, KMAX + 1):
        m = st_w[k]["C"] / sigma2 / td
        e = _closed_form_w16(k)
        ok = abs(m - e) < UNIT_TOL
        n_ok += ok
        unit_rows.append(dict(k=k, measured=float(m), closed_form=float(e),
                              within_tol=bool(ok)))
    logline(f"(a) unit-test white T={WHITE_T} D={WHITE_D} σ²={sigma2:.6f}: "
            f"within |tol|={UNIT_TOL:g} {n_ok}/24")
    logline(f"    k=1 {unit_rows[0]['measured']:+.6f} (want {unit_rows[0]['closed_form']:+.6f}), "
            f"k=8 {unit_rows[7]['measured']:+.6f} (want {unit_rows[7]['closed_form']:+.6f}, "
            f"формула v1.3; снятый v1.6-1.5 утверждал +0.0625), "
            f"k=9 {unit_rows[8]['measured']:+.6f} (want {unit_rows[8]['closed_form']:+.6f})")
    if n_ok != KMAX:
        bad = [r for r in unit_rows if not r["within_tol"]]
        raise SystemExit(f"SELFTEST FAIL (a): unit-test closed form, расхождения: {bad}")
    maxbeyond = max(abs(st_w[k]["C"]) / sigma2 / td for k in range(16, KMAX + 1))
    logline(f"    k≥16: max|C(k)/σ²/(T·D)| = {maxbeyond:.3e} (want < 1e-3, MC-уровень)")
    if maxbeyond >= 1e-3:
        raise SystemExit(f"SELFTEST FAIL (a): k≥16 не ~0: {maxbeyond}")

    # (b) behavioral-якорь D1: core smooth_ma ≡ A5-функция (AST из exp64_A5_thread.py)
    src = open(A5_SCRIPT, encoding="utf-8").read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "smooth_ma")
    code = compile(ast.Module(body=[fn], type_ignores=[]), A5_SCRIPT, "exec")
    ns = {"np": np, "WIN": 16}
    exec(code, ns)  # noqa: S102 — pinned file, G1′
    a5_smooth_ma = ns["smooth_ma"]
    rng_a = np.random.default_rng(42)
    xa = rng_a.standard_normal((64, 32))
    d1_dev = max(float(np.max(np.abs(smooth_ma(xa, W) - a5_smooth_ma(xa, W))))
                 for W in (4, 16))
    logline(f"(b) anchor D1: core smooth_ma vs A5 (AST): max|Δ| = {d1_dev:.3e} "
            f"(tol {ANCHOR_TOL})")
    if d1_dev >= ANCHOR_TOL:
        raise SystemExit(f"SELFTEST FAIL (b): anchor D1 max|Δ|={d1_dev} >= {ANCHOR_TOL}")

    # (c) behavioral-якорь D3: core ma_cross_term(wiki_0) ≡ pair_stats T4.1-1
    #     (TZ r2 §2.1 D3: один фиксированный вход — wiki_0 L23_u row-renorm,
    #     W=16, k=1..24; max|Δ| < 1e-13 по всем 6 полям)
    pair_stats = load_pair_stats_ast()
    u0 = docs[names[0]]  # wiki_0 (fixed order)
    s0 = smooth_ma(u0, 16)
    r0 = u0 - s0
    st_core = ma_cross_term(u0, 16, KMAX)
    st_old = pair_stats(u0, s0, r0, kmax=KMAX)
    d3_dev = max(abs(st_core[k][f] - st_old[k][f])
                 for k in range(1, KMAX + 1)
                 for f in ("R", "R_s", "R_r", "C", "C_dot", "C_cos"))
    logline(f"(c) anchor D3: core ma_cross_term vs pair_stats T4.1-1 (wiki_0, W=16): "
            f"max|Δ| = {d3_dev:.3e} (tol {ANCHOR_TOL})")
    if d3_dev >= ANCHOR_TOL:
        raise SystemExit(f"SELFTEST FAIL (c): anchor D3 max|Δ|={d3_dev} >= {ANCHOR_TOL}")

    # (d) D2 known-answer (TZ r2 §2.1 D2): S_x точно + фазы перемешаны + DC сохраняется.
    #     Относительная погрешность — от МАКСИМАЛЬНОГО бина: per-bin relative c
    #     floor 1e-30 на ультра-малых бинах амплифицирует fp64 FFT round-trip шум
    #     (~1e-13 abs) до ~4.4e-11 — недостижимо tol 1e-12 на реальных данных.
    u_d = docs[names[0]]
    surr = fourier_surrogate(u_d, seed=BASE_SEED)
    U0 = np.abs(np.fft.rfft(u_d, axis=0)) ** 2
    U1 = np.abs(np.fft.rfft(surr, axis=0)) ** 2
    sx_abs_dev = float(np.max(np.abs(U1 - U0)))
    sx_rel = sx_abs_dev / float(np.max(U0))
    dc_dev = float(np.max(np.abs(np.fft.rfft(surr, axis=0)[0]
                                 - np.fft.rfft(u_d, axis=0)[0])))
    shuffle_dev = float(np.max(np.abs(surr - u_d)))
    logline(f"(d) fourier_surrogate known-answer: max|Δ|U|²| = {sx_abs_dev:.3e}, "
            f"rel vs max-bin = {sx_rel:.3e} (want < 1e-9), DC max|Δ| = {dc_dev:.3e}, "
            f"max|Δ| surrogate-input = {shuffle_dev:.4f} (want > 0)")
    if sx_rel >= 1e-9 or dc_dev >= 1e-12 or shuffle_dev <= 0.0:
        raise SystemExit(f"SELFTEST FAIL (d): S_x/DC/shuffle: {sx_rel}/{dc_dev}/{shuffle_dev}")

    # (e) G8′ на случайном входе (тождество проверяет счёт, не данные)
    rng_e = np.random.default_rng(0)
    u_e = rng_e.standard_normal((64, 8))
    u_e = u_e / np.linalg.norm(u_e, axis=1, keepdims=True)
    st_e = ma_cross_term(u_e, 16, 24)
    worst_e, _ = g8p_worst(u_e, st_e)
    logline(f"(e) G8' on random input: worst = {worst_e:.3e} (tol {G8_TOL})")
    if worst_e >= G8_TOL:
        raise SystemExit(f"SELFTEST FAIL (e): G8' worst={worst_e}")

    # (f) ΣC-инвариантность (TZ §4.3 G4-2): Σ_{k≥1} C(k) инвариантна к СОВМЕСТНОЙ
    #     перестановке пар (s_t, r_t); независимые перестановки меняют её.
    #     Идентичность G4-1: ΣC = (‖Σx‖²−‖Σs‖²−‖Σr‖²)/2 − Σ_t⟨s_t,r_t⟩.
    u_f = rng_e.standard_normal((100, 16))
    s_f = smooth_ma(u_f, 4)
    r_f = u_f - s_f
    T_f = u_f.shape[0]

    def sC_of(s, r, T):
        return sum(
            float(np.sum(s[:-k] * r[k:]) + np.sum(r[:-k] * s[k:]))
            for k in range(1, T))

    sC_machine = sC_of(s_f, r_f, T_f)
    sum_x2 = float(np.sum((u_f.sum(axis=0)) ** 2))
    sum_s2 = float(np.sum((s_f.sum(axis=0)) ** 2))
    sum_r2 = float(np.sum((r_f.sum(axis=0)) ** 2))
    gram = (sum_x2 - sum_s2 - sum_r2) / 2.0 - float(np.sum(s_f * r_f))
    g41_resid = abs(sC_machine - gram) / max(abs(sC_machine), abs(gram), 1e-30)
    logline(f"(f) G4-1 identity ΣC == gram-budget: rel resid = {g41_resid:.3e} (want < 1e-12)")
    if g41_resid >= 1e-12:
        raise SystemExit(f"SELFTEST FAIL (f): G4-1 identity resid {g41_resid}")

    rng_f = np.random.default_rng(7)
    joint_ok = True
    for i in range(3):  # «проверено: идентично на трёх перестановках»
        p = rng_f.permutation(T_f)
        v = sC_of(s_f[p], r_f[p], T_f)
        if abs(v - sC_machine) / max(abs(sC_machine), 1e-30) >= 1e-9:
            joint_ok = False
            logline(f"    joint permutation {i}: ΣC deviates")
    logline(f"(f) joint permutations (3): ΣC invariant = {joint_ok}")
    if not joint_ok:
        raise SystemExit("SELFTEST FAIL (f): ΣC не инвариантна к совместной перестановке")
    p1 = rng_f.permutation(T_f)
    p2 = rng_f.permutation(T_f)
    v_ind = sC_of(s_f[p1], r_f[p2], T_f)
    ind_dev = abs(v_ind - sC_machine) / max(abs(sC_machine), 1e-30)
    logline(f"(f) independent permutations: ΣC changed by rel {ind_dev:.3e} (want > 1e-6)")
    if ind_dev <= 1e-6:
        raise SystemExit(f"SELFTEST FAIL (f): независимые перестановки НЕ изменили ΣC ({ind_dev})")

    logline("== self-test PASS ==")
    return dict(unit_test=dict(sigma2=sigma2, T=WHITE_T, D=WHITE_D,
                               tol=UNIT_TOL,
                               tol_deviation="абсолютный допуск вместо «3-го знака» "
                               "TZ §4.3 G4-3: SE ≈ 8e-5..2.3e-4 >> разрешение 1e-5 "
                               "при T=200k D=8 (см. selftest-комментарий скрипта)",
                               colored_control=dict(
                                   source="TZ v1.3 D8: AR .985, одна реализация",
                                   values={"C(1)": 1.22, "C(9)": 0.32, "C(16)": -0.14,
                                            "C(48)": -0.09, "C(96)": -0.04},
                                   note="цветной положительный контроль: ОДНА "
                                        "реализация, НЕ ожидание (D8); AR(.985) в этом "
                                        "скрипте не гоняется — числа уже измерены в TZ "
                                        "(TZ arch r2 §3.1 п.1, ревью R1 F3)"),
                               rows=unit_rows,
                               erratum="v1.6-1.6 (снят v1.6-1.5: k=8 = 0, формула v1.3)"),
                anchor_D1_max_abs_dev=float(d1_dev),
                anchor_D3_max_abs_dev=float(d3_dev),
                fourier=dict(sx_max_abs_dev=sx_abs_dev, sx_max_rel_dev_vs_maxbin=sx_rel,
                             dc_max_abs_dev=float(dc_dev),
                             criterion="rel vs max-bin, tol 1e-9 (девиация: per-bin "
                             "relative c floor 1e-30 недостижим — fp64 FFT round-trip "
                             "~1e-13 abs амплифицируется на ультра-малых бинах; ревью "
                             "R1 F2)",
                             nyquist_note="fourier_surrogate сохраняет ЗНАК Nyquist-бина "
                             "в дополнение к DC (TZ r2 фиксирует только DC; docstring "
                             "surrogates.py; ревью R1 F7 — зафиксировано в карточке)"),
                g8p_worst_random=float(worst_e),
                sC=dict(g41_rel_resid=float(g41_resid),
                        joint_permutation_invariant=True,
                        independent_permutation_changed=float(ind_dev)))


# ---------------------------------------------------------------------------
# trackio (формат T4.1-1)
# ---------------------------------------------------------------------------
_TR = {"tr": None, "t0": None, "active": False}


def init_trackio(t0, smoke: bool = False):
    try:
        import trackio
    except Exception as e:  # noqa: BLE001
        logline(f"trackio: недоступен ({e}) — прогон без трекинга")
        return None
    run_name = "expT4_1filternull_r1_smoke" if smoke else "expT4_1filternull_r1"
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
def run_doc_nulls(u, dom_idx, W, B):
    """Per-doc: real-профиль + B Фурье-суррогатов → per-k null-распределение + z."""
    st_real = ma_cross_term(u, W, KMAX)
    g8_worst, _ = g8p_worst(u, st_real)
    null_C = {k: [] for k in range(1, KMAX + 1)}
    null_sC = []
    for b in range(B):
        seed_b = BASE_SEED + dom_idx * N_SURR + b
        u_s = fourier_surrogate(u, seed=seed_b)
        st_s = ma_cross_term(u_s, W, KMAX)
        for k in range(1, KMAX + 1):
            null_C[k].append(st_s[k]["C"])
        null_sC.append(sum(st_s[k]["C"] for k in range(1, KMAX + 1)))
    null_C = {k: np.array(v) for k, v in null_C.items()}
    out = {
        "real_C": {str(k): float(st_real[k]["C"]) for k in range(1, KMAX + 1)},
        "real_C_dot": {str(k): float(st_real[k]["C_dot"]) for k in range(1, KMAX + 1)},
        "real_C_cos": {str(k): float(st_real[k]["C_cos"]) for k in range(1, KMAX + 1)},
        "real_sC_k1_24": float(sum(st_real[k]["C"] for k in range(1, KMAX + 1))),
        "g8p_worst": float(g8_worst),
        "null": {},
    }
    for k in range(1, KMAX + 1):
        arr = null_C[k]
        mean_null = float(arr.mean())
        std_null = float(arr.std(ddof=1))
        p05, p95 = (float(v) for v in np.percentile(arr, [5, 95]))
        obs = float(st_real[k]["C"])
        z = (obs - mean_null) / std_null if std_null > 0 else 0.0
        out["null"][str(k)] = dict(mean=mean_null, std=std_null,
                                   p05=p05, p95=p95, z=float(z))
    out["null_sC_mean"] = float(np.mean(null_sC))
    out["null_sC_std"] = float(np.std(null_sC, ddof=1))
    out["B"] = B
    return out


def run_doc_secondary(u, W, dom_idx):
    """Secondary-нули: block_bootstrap + ar_surrogate (по одному суррогату на
    метод; параметры — выбор эксперимента, TZ r2 §2.3)."""
    u_blk = block_bootstrap(u, BLOCK_LEN, seed=BASE_SEED + 10_000_000 + dom_idx)
    u_ar = ar_surrogate(u, AR_ORDER, seed=BASE_SEED + 20_000_000 + dom_idx)
    st_blk = ma_cross_term(u_blk, W, KMAX)
    st_ar = ma_cross_term(u_ar, W, KMAX)
    return {
        "block_bootstrap": dict(block_len=BLOCK_LEN,
                                C_dot={str(k): float(st_blk[k]["C_dot"])
                                       for k in range(1, KMAX + 1)}),
        "ar_surrogate": dict(p_order=AR_ORDER,
                             C_dot={str(k): float(st_ar[k]["C_dot"])
                                    for k in range(1, KMAX + 1)}),
    }


def main(smoke: bool = False):
    t0 = time.time()
    STARTED_AT_ISO = datetime.now(timezone.utc).isoformat()  # в момент СТАРТА процесса,
    # не в момент сборки meta (дефект r1: started_at == finished_at)
    global OUT, LOG
    if smoke:
        OUT = "/tmp/t412_smoke/T4_1_FILTER_NULL_smoke.json"
        LOG = "/tmp/t412_smoke/t4_1_filter_null_smoke.log"
        os.makedirs("/tmp/t412_smoke", exist_ok=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    logline(f"=== T4.1-2 фильтр-нуль start {datetime.now(timezone.utc).isoformat()} "
            f"machine={MACHINE} smoke={smoke} ===")
    init_trackio(t0, smoke=smoke)

    check_pins()
    tstage("pins")

    names, dom, docs = load_docs()
    tstage("load")
    if smoke:
        names = names[:2]  # 2 дока, B=20 — проверить цикл на малом
    B = 20 if smoke else B_SURR
    if smoke:
        logline(f"smoke: docs={len(names)} B={B}")
    else:
        logline(f"full: docs={len(names)} B={B}")

    st = selftest(names, docs)
    tstage("selftest")

    per_doc = {}
    g8_worst_overall = 0.0
    for d_idx, n in enumerate(names):
        u = docs[n]
        row = {"dom": dom[n]}
        for W in W_LIST:
            row[f"W{W}"] = run_doc_nulls(u, d_idx, W, B)
            g8_worst_overall = max(g8_worst_overall, row[f"W{W}"]["g8p_worst"])
        row["secondary"] = run_doc_secondary(u, W_LIST[1], d_idx)  # W=16
        per_doc[n] = row
        logline(f"doc {n} (d={d_idx}): G8′ worst W16={row['W16']['g8p_worst']:.2e}, "
                f"z(k=1,W=16)={row['W16']['null']['1']['z']:.3f}")
    tstage("per_doc_nulls")
    logline(f"G8′: max relative residual over all docs = {g8_worst_overall:.3e} "
            f"(tol {G8_TOL})")
    if g8_worst_overall >= G8_TOL:
        raise SystemExit(f"STOP G8′: {g8_worst_overall:.3e} >= {G8_TOL} — баг счёта")

    # Агрегат по докам: медианы per-k + paired_bootstrap CI (TZ r2 §2.2А F2)
    from prism.core.nulls_and_stats import paired_bootstrap
    summary = {}
    for W in W_LIST:
        z_mat = np.array([[per_doc[n][f"W{W}"]["null"][str(k)]["z"]
                           for k in range(1, KMAX + 1)] for n in names])
        sC_real = np.array([per_doc[n][f"W{W}"]["real_sC_k1_24"] for n in names])
        sC_null = np.array([per_doc[n][f"W{W}"]["null_sC_mean"] for n in names])
        z_doc_median_ci = paired_bootstrap(
            z_mat, stat_fn=lambda m: np.median(m), B=1000, seed=BASE_SEED)
        agg = dict(
            z_median_per_k=[float(np.median(z_mat[:, k - 1])) for k in range(1, KMAX + 1)],
            n_docs=len(names),
            # CI на агрегированную по докам статистику (медиана z по k=1..24 на док)
            z_doc_median_ci=z_doc_median_ci,
            sC_real_median=float(np.median(sC_real)),
            sC_null_median=float(np.median(sC_null)),
            sC_scale_check=dict(real_median=float(np.median(sC_real)),
                                null_median=float(np.median(sC_null)),
                                note="scale-matching check (TZ r2 §3.4), не условие"),
        )
        summary[f"W{W}"] = agg
        logline(f"summary W{W}: median z(k=1)={agg['z_median_per_k'][0]:.3f}, "
                f"ΣC real_med={agg['sC_real_median']:.4f} vs null_med={agg['sC_null_median']:.4f}")
    tstage("summary")

    meta = dict(
        experiment="T4.1-2", machine=MACHINE, machine_subrevision=MACHINE_SUBREVISION,
        tz="docs/TZ_add_4-8.md (v1.6 §4.5 T4.1-2 + §4.3 G4-3; erratum v1.6-1.6)",
        arch_tz="docs/TZ_T4_1_2_arch.md (r2)",
        mode="disk-only",
        script=os.path.abspath(__file__), script_sha=sha256_file(__file__),
        git_commit=os.popen("git rev-parse HEAD").read().strip(),
        pins=dict(npz_sha256=NPZ_SHA, t25_sha256=T25_SHA,
                  a5_script_sha256=A5_SCRIPT_SHA, a5_artifact_sha256=A5_ARTIFACT_SHA,
                  t4_1_cross_artifact_sha256_16=T411_ARTIFACT_SHA),
        definition=dict(object="u_unit L23 (row-renorm)", split="smooth_ma(W) core (D1)",
                        k_range="1..24", W_list=W_LIST,
                        k_primary=[k for k in range(1, KMAX + 1) if k not in W_LIST],
                        k_descriptor=sorted(set(W_LIST) & set(range(1, KMAX + 1))),
                        primary_null="fourier_surrogate (D2), per-doc content-matched",
                        secondary_null=f"block_bootstrap(len={BLOCK_LEN}) + ar_surrogate(p={AR_ORDER})",
                        seed_schedule=f"default_rng({BASE_SEED} + d*{N_SURR} + b), b=0..{B - 1}",
                        comparison="per-k profile real vs per-doc null distribution "
                                   "(percentile/z), NOT the sum (ΣC — G4-2 invariant)"),
        B_surr=B, seed_base=BASE_SEED,
        g8_prime=dict(tol=G8_TOL, worst_relative_resid=float(g8_worst_overall),
                      status="pass"),
        selftest=st,
        started_at=STARTED_AT_ISO,
        finished_at=None, wall_s=None, status="ok",
        interpretation="NOT_INTERPRETED (исходы (i)-(iv) — после ревью)",
        multiplicity="НЕ скорректировано: raw-z K=24 × W 2 × 64 дока = 3072; "
                    "поправка на множественность — на этапе интерпретации "
                    "(клетка measurement-only; ревью R1 F4)",
        done_marker="T4_1_FILTER_NULL_DONE",
    )
    art = dict(meta=meta, summary=summary, per_doc=per_doc)
    meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    meta["wall_s"] = round(time.time() - t0, 1)

    from prism.infra.artifact_io import dump_json_atomic
    dump_json_atomic(art, OUT)
    logline(f"артефакт: {OUT} (sha256 {sha256_file(OUT)[:16]}…)")
    _log.write_to(LOG)
    logline("T4_1_FILTER_NULL_DONE")
    finish_trackio("ok")


if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv)
