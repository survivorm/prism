#!/usr/bin/env python
"""Тесты tools/prism_map (один раз оттестировали — переиспользуем вместо heredoc).
Запуск: python3 tools/test_prism_map.py  (or pytest tools/test_prism_map.py).
Пойманные классы багов: абсолютное-vs-дельта решение (ill-conditioned), двойная трансформация
карты в интервенции, oracle-подстановка, off-by-one среза, distance-match null."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import prism_map as PM


def _synthetic(D=1024, n=6000, k=6, seed=0):
    """Ill-conditioned h_Q (1 большой eig + small, как residual stream) с точным Δ_true."""
    g = torch.Generator().manual_seed(seed)
    def rm(*s): return torch.randn(*s, generator=g, dtype=torch.float64)
    base = rm(D) * 1.0
    hQ = rm(n, D) * 1.0 + base  # доминирующее направление base (deff мал)
    delta_true = rm(D, D) * 0.05
    hF = hQ + hQ @ delta_true + rm(n, D) * 1e-3   # малая дельта
    b = [round(i * n / k) for i in range(k + 1)]
    folds = [PM.fold_grams(hF, hQ, torch.arange(b[i], b[i + 1])) for i in range(k)]
    return hQ, hF, folds, delta_true


def test_chord_recovers_heldout():
    hQ, hF, folds, _ = _synthetic()
    A, lam, r2 = PM.chord_fit(folds)
    te = torch.arange(0, len(hQ) // 6)
    rel = float(((hQ[te] @ A[0] - hF[te]).norm()) / hF[te].norm())
    assert r2 > 0.5, f"r2_loo={r2:.3f} ≤ 0.5"
    assert rel < 0.1, f"held-out rel={rel:.3f} ≥ 0.1"


def test_chord_stable_vs_absolute():
    """Дельта-решение стабильно там, где абсолютное (G_tr+λI)⁻¹B_tr крашится на ill-conditioned Gram."""
    hQ, hF, folds, _ = _synthetic()
    G = sum(f["G"] for f in folds); B = sum(f["B"] for f in folds)
    I = torch.eye(G.shape[0], dtype=torch.float64)
    te = torch.arange(0, len(hQ) // 6); f0 = folds[0]
    gtr = G - f0["G"]; btr = B - f0["B"]
    A_abs = PM._solve(gtr, btr, 1e-4)                 # абсолютная (баг)
    A_del = PM._solve(gtr, btr - gtr, 1e-4) + I       # дельта (канон)
    rel_abs = float(((hQ[te] @ A_abs - hF[te]).norm()) / hF[te].norm())
    rel_del = float(((hQ[te] @ A_del - hF[te]).norm()) / hF[te].norm())
    assert rel_del < rel_abs and rel_del < 0.1, f"дельта не стабильнее: rel_del={rel_del:.3f} rel_abs={rel_abs:.3f}"


def test_slice_transform_map():
    z = torch.randn(2, 20, 8, dtype=torch.float64)     # D=8
    A = torch.eye(8, dtype=torch.float64) * 2.0
    out = PM.slice_transform(z, slice(3, 4), A)
    assert out.shape == z.shape
    assert torch.equal(out[:, :3], z[:, :3]) and torch.equal(out[:, 4:], z[:, 4:])  # остальные целы
    assert torch.allclose(out[:, 3], z[:, 3] @ A.T), "срез не умножен на A^T"
    assert not torch.equal(out[:, 3], z[:, 3]), "срез не изменён (двойная/нулевая трансформация)"


def test_chord_orientation():
    """Карта W=h_F@из h_Q ориентирована: ||h@W − h_F|| < ||h@Wᵀ − h_F|| (для G-map гейта SB5)."""
    hQ, hF, folds, _ = _synthetic()
    A, lam, r2 = PM.chord_fit(folds)
    te = torch.arange(len(hQ) // 3, len(hQ) // 3 + len(hQ) // 6)
    rw = float(((hQ[te] @ A[0] - hF[te]).norm()) / hF[te].norm())
    rt = float(((hQ[te] @ A[0].T - hF[te]).norm()) / hF[te].norm())
    assert rw < rt, f"карта перевёрнута? rel_W={rw:.3f} rel_Wᵀ={rt:.3f}"


def test_slice_transform_oracle_single_row():
    z = torch.randn(1, 20, 8, dtype=torch.float64); D = 8
    H = torch.randn(5, D, dtype=torch.float64)         # oracle-векторы для 5 позиций
    out = PM.slice_transform(z, slice(5, 10), H)
    assert out.shape == z.shape
    assert torch.allclose(out[:, 5:10], H.unsqueeze(0)), "oracle-срез не равен h_F"
    assert torch.equal(out[:, :5], z[:, :5]) and torch.equal(out[:, 10:], z[:, 10:])
    # одиночная позиция (SB5 oracle: slice(l,l+1) + [1,D])
    h1 = torch.randn(1, D, dtype=torch.float64)
    o1 = PM.slice_transform(z, slice(7, 8), h1)
    assert torch.allclose(o1[:, 7], h1[0]) and o1.shape == z.shape


def test_slice_transform_rejects_bad_M():
    z = torch.randn(1, 20, 8); ok = False
    try:
        PM.slice_transform(z, slice(0, 3), torch.randn(4, 4))   # не (D,D)=(8,8) и не (n,D)=(3,8)
    except ValueError:
        ok = True
    assert ok, "плохая форма M не отклонена"


def test_distance_matched_null():
    W = torch.eye(16, dtype=torch.float64) * 1.3 + 0.05 * torch.randn(16, 16, dtype=torch.float64)
    Q = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64))[0]
    null = PM.distance_matched_null(W, Q)
    I = torch.eye(16, dtype=torch.float64)
    assert abs(float((null - I).norm()) - float((W - I).norm())) < 1e-9, "distance-match нарушен"
    assert PM.isometric(Q) < 1e-9, "Q не ортогональная"


def _load_sb5():
    """Модуль машины тянет transformers/fla; при отсутствии — пропуск, а не FAIL."""
    import types
    if "fla" not in sys.modules:
        sys.modules.setdefault("fla", None)          # fla нет на CPU-машине
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "e16"))
    try:
        import e16s_sb5 as m
    except Exception as e:                            # нет transformers/веса — тест не про эту машину
        return None
    return m


def test_folds_partition_accepts_global_rejects_local():
    """F2 (R1-ревью): фолды обязаны быть на глобальных строках стора; локальный arange дока
    (старый вызов kfold([arange(T-ROWMIN)…])) обязан ПОВАРИТЬСЯ, а не дать r2_loo=1.0."""
    m = _load_sb5()
    if m is None:
        print("  skip (нет e16s_sb5)"); return
    lens = [64, 64, 64, 64, 64, 64, 64, 64]          # ROWMIN=2 -> 62 строк на док
    good = m.M.kfold(m.M.doc_slices(lens), 4)
    m._assert_folds_partition(good, lens)            # не бросает
    bad = m.M.kfold([torch.arange(T - m.M.ROWMIN) for T in lens], 4)
    try:
        m._assert_folds_partition(bad, lens)
    except AssertionError:
        return
    raise AssertionError("локальные индексы прошли проверку фолдов — F2 не закрыт")


def test_oracle_guard_rejects_partial_rows():
    """F1 (R1-ревью): подстановка <n позиций на срезе из n обязан падать, а не разбавляться."""
    m = _load_sb5()
    if m is None:
        print("  skip (нет e16s_sb5)"); return
    h = m._mk_oracle(slice(2, 10), torch.zeros(1, 4))          # 1 строка на 8 позиций
    try:
        h(None, (torch.zeros(1, 12, 4),)); ok = False
    except RuntimeError:
        ok = True
    assert ok, "oracle молча подставил 1 строку вместо 8 (дилюция)"
    h2 = m._mk_oracle(slice(2, 4), torch.zeros(2, 4))          # ровно 2 строки на 2 позиции
    out = h2(None, (torch.arange(1 * 12 * 4).reshape(1, 12, 4).float(),))[0]
    assert torch.equal(out[0, 2:4], torch.zeros(2, 4)), "oracle не подставил строки"
    assert torch.equal(out[0, 4:], torch.arange(16, 16 + 8 * 4).reshape(8, 4).float()), "oracle тронул другие"


def test_hook_guard_rejects_single_position():
    """F1: карта на slice(l,l+1) = одна позиция из T — падать, а не разбавлять эффект ×~57."""
    m = _load_sb5()
    if m is None:
        print("  skip (нет e16s_sb5)"); return
    h = m._mk_hook(slice(3, 4), torch.eye(4, dtype=torch.float64))
    try:
        h(None, (torch.zeros(1, 12, 4),)); ok = False
    except RuntimeError:
        ok = True
    assert ok, "хук молча трансформировал 1 позицию из 12"
    h2 = m._mk_hook(slice(2, 12), torch.eye(4, dtype=torch.float64) * 2)
    z = torch.arange(1 * 12 * 4).reshape(1, 12, 4).float()
    out = h2(None, (z,))[0]
    assert torch.allclose(out[0, 2:], z[0, 2:] * 2), "карта не легла на весь срез"
    assert torch.equal(out[0, :2], z[0, :2]), "карта тронула позиции вне среза"


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for f in fns:
        try:
            f(); print(f"PASS {f.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL {f.__name__}: {type(e).__name__}: {e}")
    print("PRISM_MAP_TESTS", "PASS" if fails == 0 else f"FAIL({fails})")
    print("PRISM_MAP_TESTS_DONE")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(_run())
