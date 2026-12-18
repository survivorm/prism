"""Known-answer тесты для prism/dose.py (оценщики дозы линии E16s).

Источник требований: docs/TZ_E16S_SB9_TRAJREPAIR.md §4 (G1 known-answers)
и §7 («known-answer тесты в tests/»). Все ответы зафиксированы ДО данных —
синтетические объекты конструируются тестом, не читаются из сторов.

Источники формул (побайтовое портирование, см. docstring prism/dose.py):
  - bias/diag/rankK known-answers — `e16s_universal_metrics.py` G3–G5
    (исполнены в SB9 r1, артефакт results/E16s/sb9_trajrepair_gen_r1.json
    ключ `gates.G1_synthetic_known`);
  - dense-ридж — `e16s_sb8_cand1.py` L375-419;
  - double-fit детерминизм — SB9 r1 гейт G2 (`gates.G2_fix_verification.
    double_fit_seeded_max_diff` = 0.0 в артефакте).
"""

import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]

from prism.model import dose  # noqa: E402


# ---------------- fixtures (seeded, float64 — как в опубликованных прогонах) ----------------

def _seeded_xy(seed=20261216, n=500, D=64):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, D, generator=g).double()
    # «доза» — детерминированная функция x + шумовая компонента
    A = torch.randn(D, D, generator=g).double()
    u = x @ A + torch.randn(n, D, generator=g).double()
    return x, u


# ---------------- known-answers (ответы зафиксированы ДО данных) ----------------

def test_bias_known_answer():
    """G3 (universal-линия): u = const c ⇒ c_est == c точно."""
    rng = torch.Generator().manual_seed(0)
    xsyn = torch.randn(800, 32, generator=rng).double()
    c_true = torch.full((32,), 5.0, dtype=torch.float64)
    m = dose.Bias().fit(xsyn, torch.stack([c_true] * 800, 0))
    assert float((m.c - c_true).abs().max()) == 0.0, \
        f"bias known-answer: max|c-c0|={float((m.c - c_true).abs().max())} != 0"
    # выход на ЛЮБОМ x равен c (оценщик константен)
    xq = torch.randn(10, 32, generator=rng).double()
    assert float((m(xq) - c_true.unsqueeze(0)).abs().max()) == 0.0


def test_diag_known_answer():
    """G4 (universal-линия): u = 2*x + 3 (покомпонентно) ⇒ d == 2, c == 3 точно."""
    rng = torch.Generator().manual_seed(0)
    xsyn = torch.randn(500, 64, generator=rng).double()
    m = dose.Diag().fit(xsyn, 2.0 * xsyn + 3.0)
    d_max = float((m.d - 2.0).abs().max())
    c_max = float((m.c - 3.0).abs().max())
    assert d_max < 1e-9 and c_max < 1e-9, f"diag known-answer: d-maxΔ={d_max}, c-maxΔ={c_max}"


def test_rankk_known_answer_capture():
    """G5 (universal-линия, econ2 E6): закон ВРУТИ в top-K снимается, в хвосте — нет.
    Ответы «до данных»: capture_in > 0.9, capture_tail < 0.5.
    (Это исполненная форма G1 SB9 — артефакт gates.G1_synthetic_known:
    rankK_capture_in=0.999, rankK_capture_tail=-0.7632.)"""
    rng = torch.Generator().manual_seed(123)
    nsyn, Dsyn = 400, 16
    xh = torch.randn(nsyn, Dsyn, generator=rng).double()
    u_in = xh[:, 0:3] @ torch.randn(3, Dsyn, generator=rng).double()
    rk = dose.RankK(kmax=6, ridge=1e-10)
    rk.P = torch.eye(Dsyn, dtype=torch.float64)[:, :6]
    rk.K, rk.mx = 6, xh.mean(0)
    xcm = xh - xh.mean(0)
    rk.A = torch.linalg.solve(
        (rk.P.T @ (xcm.T @ xcm / nsyn) @ rk.P) + 1e-12 * torch.eye(6),
        rk.P.T @ (xcm.T @ u_in / nsyn))
    rk.c = torch.zeros(Dsyn, dtype=torch.float64)
    sse0 = float((u_in * u_in).sum())
    c_in = 1.0 - float(((u_in - rk(xh)) ** 2).sum()) / sse0
    u_tail = xh[:, -3:] @ torch.randn(3, Dsyn, generator=rng).double()
    sse_t = float((u_tail * u_tail).sum())
    c_tail = 1.0 - float(((u_tail - rk(xh)) ** 2).sum()) / sse_t
    assert c_in > 0.9 and c_tail < 0.5, \
        f"rankK known-answer: в top-K capture={c_in:.4f}, в хвосте={c_tail:.4f}"


def test_rankk_rank2_exact_recovery():
    """Формулировка TZ §4 G1: U = A2 X (rank 2) ⇒ A_K X == U (rel < 1e-6).
    Гарантированно истинно в режиме полного базиса (K == D):
    D=16, kmax=16, n=200 ⇒ K = max(16, min(16, 16, 25)) = 16 = D, P = весь
    базис eigenvectors. Т.е. полный линейный LS через центр — точный на
    строго линейной u. (При D < 16 оригинальный код выдает K = 16 > D и
    краш — предсуществующее поведение, в проде D=1024; ядро не "чиним" —
    портирование побайтовое.)"""
    rng = torch.Generator().manual_seed(7)
    n, D = 200, 16
    X = torch.randn(n, D, generator=rng).double()
    A2 = torch.randn(2, D, generator=rng).double()
    U = X @ A2.T  # rank <= 2
    rk = dose.RankK(kmax=8, ridge=1e-12).fit(X, U)
    Uhat = rk(X)
    rel = float((Uhat - U).norm() / U.norm())
    assert rel < 1e-6, f"rankK rank-2 exact: rel={rel}"


def test_dense_exact_recovery_lam0():
    """dense-ридж при lam=0 на строго линейных данных восстанавливает (B, b) точно.
    u = x@B_true + b_true, n > D, полный ранг X."""
    rng = torch.Generator().manual_seed(11)
    n, D = 300, 64
    X = torch.randn(n, D, generator=rng).double()
    B_true = torch.randn(D, D, generator=rng).double() * 0.1
    b_true = torch.randn(D, generator=rng).double()
    U = X @ B_true + b_true
    B, b = dose.fit_dense(X, U, lam=0.0)
    rel_B = float((B - B_true).norm() / B_true.norm())
    rel_b = float((b - b_true).norm() / b_true.norm())
    assert rel_B < 1e-9 and rel_b < 1e-9, f"dense lam=0 recovery: rel_B={rel_B}, rel_b={rel_b}"
    # класс-обёртка даёт те же коэффициенты
    m = dose.DenseRidge(lam=0.0).fit(X, U)
    assert float((m.B - B).abs().max()) == 0.0 and float((m.b - b).abs().max()) == 0.0


def test_dense_lam_changes_result_mutation():
    """Мутационная пара (карта prism/review.md §Б2): смена lam обязан менять результат."""
    rng = torch.Generator().manual_seed(11)
    n, D = 300, 64
    X = torch.randn(n, D, generator=rng).double()
    B_true = torch.randn(D, D, generator=rng).double() * 0.1
    b_true = torch.randn(D, generator=rng).double()
    U = X @ B_true + b_true
    B0, b0 = dose.fit_dense(X, U, lam=0.0)
    B10, b10 = dose.fit_dense(X, U, lam=10.0)
    d = float((B10 - B0).norm())
    assert d > 0.0, "ridge lam=10 не изменил решение — гейт-декорация"


# ---------------- double-fit детерминизм (паттерн SB9 G2) ----------------

def test_double_fit_determinism():
    """Независимый второй фит (тот же вход, новые объекты) обязан дать идентичный
    выход на фиксированном seeded-векторе единичной нормы. Ответ SB9 r1:
    double_fit_seeded_max_diff == 0.0 (артефакт gates.G2_fix_verification)."""
    x, u = _seeded_xy(seed=20261216)
    g2 = torch.Generator().manual_seed(20261216)
    v = torch.randn(64, generator=g2).double()
    v = v / v.norm()

    def fit_all():
        mb = dose.Bias().fit(x, u)
        md = dose.Diag().fit(x, u)
        mr = dose.RankK(kmax=256, ridge=1e-6).fit(x, u)
        m4 = dose.DenseRidge(lam=0.1).fit(x, u)
        m5 = dose.DenseRidge(lam=10.0).fit(x, u)
        return mb, md, mr, m4, m5

    a1 = fit_all()
    a2 = fit_all()  # независимый фит: новые объекты, те же входные тензоры
    diff = 0.0
    for e1, e2 in zip(a1, a2):
        diff = max(diff, float((e1(v.unsqueeze(0)) - e2(v.unsqueeze(0))).abs().max()))
    assert diff == 0.0, f"double-fit max diff={diff} != 0.0"


# ---------------- parity с копией в опубликованном SB9-скрипте ----------------

def _load_sb9_script():
    """Импорт опубликованного r1-скрипта как модуля (module-level лёгкий:
    модель не грузится при импорте)."""
    path = REPO / "experiments" / "e16" / "e16s_sb9_trajrepair_gen.py"
    spec = importlib.util.spec_from_file_location("sb9_r1_script", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sb9_r1_script"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parity_with_published_sb9_script():
    """FIX_PROPAGATION-закрытие: поведение ядра == поведение свежайшего
    экземпляра (скрипт SB9 r1) на ОДНОМ и том же входе. Ответ: 0.0 (byte-копия)."""
    sb9 = _load_sb9_script()
    x, u = _seeded_xy(seed=20261216)

    pairs = []
    core_bias, sb9_bias = dose.Bias().fit(x, u), sb9.Bias().fit(x, u)
    pairs.append(("Bias", core_bias(x), sb9_bias(x)))
    core_diag, sb9_diag = dose.Diag().fit(x, u), sb9.Diag().fit(x, u)
    pairs.append(("Diag", core_diag(x), sb9_diag(x)))
    core_rk, sb9_rk = dose.RankK(kmax=256, ridge=1e-6).fit(x, u), sb9.RankK(kmax=256, ridge=1e-6).fit(x, u)
    pairs.append(("RankK", core_rk(x), sb9_rk(x)))
    Bc, bc = dose.fit_dense(x, u, 0.1)
    Bs, bs = sb9.fit_dense(x, u, 0.1)
    pairs.append(("fit_dense B", Bc, Bs))
    pairs.append(("fit_dense b", bc, bs))
    for name, a, b in pairs:
        d = float((a - b).abs().max())
        assert d == 0.0, f"parity {name}: core-vs-script max diff={d}"
    # K-выбор RankK совпадает
    assert core_rk.K == sb9_rk.K
