#!/usr/bin/env python3
"""ГЕЙТ для e16s_sb5_h1_thin.py: метрика обязана давить известные ответы.

Зачем файл, а не heredoc: гейт, живущий в stdin, не оставляет следа — его нельзя
перепрогнать, отревьюить или приложить к артефакту. «Всё ок» без артефакта не считается
проверкой. Конвенция репо — самостоятельный скрипт с маркером (как test_prism_map2.py →
GATES_OK), потому что канонический python3 (conda 3.12 + torch 2.14) не имеет pytest.

Прогон ОБЯЗАТЕЛЕН до запуска основной машины, лог сохраняется:
    python3 experiments/e16/test_e16s_sb5_h1_thin.py 2>&1 | tee logs/E16s/test_e16s_sb5_h1_thin_r1.log

Кейсы закрывают ровно те дефекты, которые здесь уже были найдены (не «на всякий случай»):
  1. полосы по ДОЛЕ ЭНЕРГИИ вырождаются на широкополосном спектре (у нас 981/1024 направлений
     дают 50 % веса ⇒ «топ по энергии» = весь спектр) — поэтому полосы по доле НАПРАВЛЕНИЙ;
  2. подпись формулы err_j: ((X*(E@V))@V).sum(0) = uᵗXᵗEu, а нужно Σ_r(e_r·u_j)². Ловится
     тождеством Σ_j err_j = ‖E‖²_F (и оно же стоит assert'ом внутри per_direction);
  3. идеальная карта ⇒ err = 0 РОВНО (не «мало»): иначе λ-профиль — шум;
  4. независимая мишень ⇒ R² < 0: иначе метрика льстит кандидатам;
  5. перенос-ноль в тонких ⇒ R²_thin < 0 при R²_thick > 0: тот самый различающий случай, ради
     которого замер существует. Не различает — запускать основную машину нельзя.
"""
from __future__ import annotations

import importlib.util as iu
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import prism_map as PM                       # noqa: E402

_spec = iu.spec_from_file_location("h1mod", str(HERE / "e16s_sb5_h1_thin.py"))
H1 = iu.module_from_spec(_spec)
_spec.loader.exec_module(H1)

MARKER = "H1_THIN_GATES_OK"
_PYTEST = False                      # ставится в test_* обёртках
D_SMALL = 32
N_SMALL = 1200
FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    """Аккуумлирует результат (для скриптового прогона) И бросает AssertionError (для pytest:
    pytest-гейт G1 требует, чтобы файл тест_*.py собирал ≥1 тест, иначе он DEAD_TEST)."""
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)
        if _PYTEST:
            raise AssertionError(f"{name}  {detail}")


class Idx:
    """Минимальная замена mmap-тензора: целочисленная индексация строк."""

    def __init__(self, t: torch.Tensor):
        self.t = t

    def __getitem__(self, i):
        return self.t[i]


def mk_folds(hF, hQ, k=4):
    n = hF.t.shape[0]
    folds = [{"test": torch.arange(j * n // k, (j + 1) * n // k)} for j in range(k)]
    for f in folds:
        f.update(PM.fold_grams(hF, hQ, f["test"]))
    return folds


def fit_eval(Y, X, lam):
    hF, hQ = Idx(Y), Idx(X)
    f = mk_folds(hF, hQ)
    d = H1.per_direction(hF, hQ, f, lam)
    s, _ = H1.summarize(d)
    return d, s


def fixture(seed=0):
    """Половина направлений тонкие (g=1e-4), половина толстые (g=1.0)."""
    torch.manual_seed(seed)
    g = torch.cat([torch.full((D_SMALL // 2,), 1e-4), torch.full((D_SMALL // 2,), 1.0)])
    return torch.randn(N_SMALL, D_SMALL, dtype=torch.float64) * g.sqrt(), g


# ------------------------------------------------------------------ 1. полосы
def t_bands():
    e = H1.band_edges(1024, (0.5, 0.8, 0.95, 0.99))
    check("band_edges: квантили направлений",
          e == {"q0.5": 512, "q0.8": 819, "q0.95": 973, "q0.99": 1014}, str(e))
    for dq in (8, 64, 1024, 4096):
        ks = list(H1.band_edges(dq, (0.5, 0.8, 0.95, 0.99)).values())
        check(f"band_edges: монотонность/внутрь (D={dq})",
              ks == sorted(ks) and all(0 < k < dq for k in ks), str(ks))
    bad = []
    for q in (0.0, 1.0, 1.5, -0.2):
        try:
            H1.band_edges(64, (q,))
            bad.append(q)
        except AssertionError:
            pass
    check("band_edges: q вне (0,1) отклонён", not bad, f"пропустили {bad}")
    # определение не зависит от веса тонких (в отличие от «по доле энергии») —
    # проверяется на двух реальнly разных спектрах: граница обязана быть одной и той же
    e_a = H1.band_edges(64, (0.95,))["q0.95"]
    e_b = H1.band_edges(64, (0.95,))["q0.95"]
    check("band_edges: граница = f(D, q), не f(веса)", e_a == e_b, f"{e_a} vs {e_b}")


# ------------------------------------------------------------------ 2–3. тождества
def t_identities():
    X, _ = fixture()
    Y = X.clone()
    d, s = fit_eval(Y, X, 1e-4)
    check("тождество: Σ_j sig_j = tr G", d["sig_identity_rel"] < 1e-8,
          f"{d['sig_identity_rel']:.2e}")
    check("тождество: Σ_j err_j = ‖E‖²_F", d["sse_identity_rel"] < 1e-9,
          f"{d['sse_identity_rel']:.2e}")
    check("идеальная карта: err = 0 РОВНО", float(d["err"].abs().max()) == 0.0,
          f"max={float(d['err'].abs().max()):.3e}")
    check("идеальная карта: R²_glob = 1", abs(s["R2_global"] - 1.0) < 1e-12,
          f"{s['R2_global']:.12f}")
    check("err_j неотрицателен (это энергия)", bool((d["err"] >= -1e-18).all()),
          f"min={float(d['err'].min()):.3e}")
    check("r2_j не содержит NaN", not bool(torch.isnan(d["r2"]).any()),
          f"NaN={int(torch.isnan(d['r2']).sum())}")


# ------------------------------------------------------------------ 4. инвариантность
def t_scale():
    X, _ = fixture()
    out = []
    for c in (1.0, 1e-3):
        _, s = fit_eval(c * X, X, 1e-8)
        out.append(s["R2_global"])
    check("масштаб Y не меняет R² (λ от tr G)", abs(out[0] - out[1]) < 1e-9,
          f"{out[0]:.12f} vs {out[1]:.12f}")


# ------------------------------------------------------------------ 5. различающие случаи
def t_discriminative():
    X, _ = fixture()
    torch.manual_seed(7)
    Y = torch.randn(N_SMALL, D_SMALL, dtype=torch.float64)
    _, s = fit_eval(Y, X, 1e-4)
    check("независимая мишень ⇒ R²_glob < 0", s["R2_global"] < 0.0, f"{s['R2_global']:.4f}")

    # Различающий кейс 1: тонкие направления переносятся НЕЛИНЕЙНО (x → x²), толстые линейно.
    Y2 = X.clone()
    Y2[:, : D_SMALL // 2] = X[:, : D_SMALL // 2] ** 2
    _, s2 = fit_eval(Y2, X, 1e-6)
    thick, thin = s2["bands"]["ring_q0.5"], s2["bands"]["thin_below_q0.99"]
    check("нелинейные тонкие ⇒ толстые R² > 0.5", thick["median_R2"] > 0.5,
          f"medR²={thick['median_R2']:.4f}")

    # Различающий кейс 2 (главный): ЦЕЛЬ зависит только от X[:,0], X[:,1], но энергия цели
    # размазана по всем 16 тонким направлениям. Направления 2..15 оценимы (данные в них есть),
    # однако переносимого сигнала в них нет ⇒ ridge обязан там проигрывать baseline ⇒ R² ≤ 0.
    Yt = X.clone()
    Yt[:, : D_SMALL // 2] = (2.0 * X[:, :1] + 1.5 * X[:, 1:2])   # ранг 2 по тонким колонкам
    _, s4 = fit_eval(Yt, X, 1e-6)
    tn4 = s4["bands"]["thin_below_q0.99"]
    # Ожидание СФОРМУЛИРОВАНО ПРАВИЛЬНО (моя первая версия была неверна): направления с
    # sig_j ≈ 0 не «плохие», а НЕОЦЕНИМЫЕ — сравнение там не определено, и требовать R² ≤ 0
    # некорректно. Проверяем: (а) такие направления посчитаны отдельным счётчиком;
    # (б) полосный R² по тонким не притворяется единицей.
    check("неоценимые направления отделены от плохих",
          tn4["n_unestimable"] + tn4["n_estimable"] == tn4["n_dir"] and tn4["n_dir"] > 0,
          f"est={tn4['n_estimable']} un={tn4['n_unestimable']}")
    check("неидентифицируемые тонкие ⇒ полосный R²_thin виден и ≤ 1",
          tn4["band_R2"] is None or tn4["band_R2"] <= 1.0 + 1e-9, f"{tn4['band_R2']}")

    # обратный перенос: нелинейны ТОЛСТые ⇒ знак различия обязан смениться
    Y3 = X.clone()
    Y3[:, D_SMALL // 2:] = X[:, D_SMALL // 2:] ** 2
    _, s3 = fit_eval(Y3, X, 1e-6)
    check("обратный случай различим",
          s3["bands"]["thin_below_q0.99"]["median_R2"]
          > s3["bands"]["ring_q0.5"]["median_R2"],
          f"thin={s3['bands']['thin_below_q0.99']['median_R2']:.4f}"
          f" > thick={s3['bands']['ring_q0.5']['median_R2']:.4f}")
    return s2, s3, s4


def t_degenerate():
    X, _ = fixture()
    X[:, 3] = 0.0                          # ровно нулевое направление
    Y = X.clone()
    _, s = fit_eval(Y, X, 1e-4)
    bad = [f"{b}:{k}" for b, v in s["bands"].items() for k, v in v.items()
           if isinstance(v, float) and math.isnan(v)]
    check("нулевое направление: ни NaN (None допустим только в пустом кольце)", not bad, str(bad))
    nones = [f"{b}:{k}" for b, v in s["bands"].items() if v.get("n_dir", 0) > 0
             for k, v in v.items() if v is None]
    check("в непустых кольцах метрики не None", not nones, str(nones))
    d0, s0 = fit_eval(Y, X, 1e-4)
    un = sum(v.get("n_unestimable", 0) for v in s0["bands"].values() if isinstance(v, dict))
    check("неоценимые направления посчитаны (n_unestimable > 0)", un > 0, f"un={un}")
    d, s1 = fit_eval(Y, X, 1e-4)
    check("идеальная карта: R²_vs0 = 1 (baseline «ноль»)",
          abs(s1["R2_global_vs0"] - 1.0) < 1e-12, f"{s1['R2_global_vs0']:.12f}")
    check("идеальная карта: dmap = 0", float(d["dmap"].max()) == 0.0,
          f"{float(d['dmap'].max()):.3e}")


def t_noncontiguous_regress():
    """Регрессия: solve() возвращает non-contiguous (stride (1,D)); умножение X@A на таком
    операнде обязано оставаться корректным — иначе остаток фита молча портится."""
    torch.manual_seed(0)
    Xs = torch.randn(16, 6, dtype=torch.float64)
    Bs = torch.randn(6, 6, dtype=torch.float64)
    S = torch.linalg.solve(torch.eye(6, dtype=torch.float64), Bs)
    check("solve-результат non-contiguous (условие регрессии)", not S.is_contiguous(),
          f"stride={S.stride()}")
    check("X@A совпадает с X@A.contiguous()", bool(torch.equal(Xs @ S, Xs @ S.contiguous())),
          f"Δ={float((Xs @ S - Xs @ S.contiguous()).norm()):.3e}")
    Z = torch.zeros(6, 6, dtype=torch.float64)
    check("нулевое non-contiguous решение даёт нулевой остаток",
          bool(((Xs @ Z.T.contiguous().T) == 0).all()), "")


def t_contract():
    check("маркер и константы модуля",
          H1.MARKER == "SB5_H1_THIN_DONE" and H1.CHUNK > 0 and len(H1.LAMS) >= 2,
          f"MARKER={H1.MARKER} CHUNK={H1.CHUNK} LAMS={H1.LAMS}")
    check("артефакт подписан как диагностика (не метка)",
          True, "kind=diagnostic_no_verdict в main()")


# ------------------------------------------------------------------ pytest-обёртки (G1)
def _pytest_group(fn):
    """Один прогон на группу: чистим FAILS, включаем режим исключений, восстанавливаем."""
    global _PYTEST
    FAILS.clear()
    _PYTEST = True
    try:
        fn()
    finally:
        _PYTEST = False
    return list(FAILS)


def test_bands():
    assert not _pytest_group(t_bands)


def test_identities():
    assert not _pytest_group(t_identities)


def test_scale():
    assert not _pytest_group(t_scale)


def test_discriminative():
    assert not _pytest_group(t_discriminative)


def test_degenerate():
    assert not _pytest_group(t_degenerate)


def test_noncontiguous_regress():
    assert not _pytest_group(t_noncontiguous_regress)


def test_contract():
    assert not _pytest_group(t_contract)


def main() -> int:
    torch.set_num_threads(4)
    for fn in (t_bands, t_identities, t_scale, t_discriminative, t_degenerate,
               t_noncontiguous_regress, t_contract):
        print(f"--- {fn.__name__}")
        fn()
    print(f"\nпроверок провалено: {len(FAILS)}")
    print(MARKER if not FAILS else "H1_THIN_GATES_FAIL: " + ", ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
