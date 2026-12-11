#!/usr/bin/env python
"""Проверка утверждений внешнего ревью №2 (docs/TZ_E16S_SB5I_REVIEW_2.md) по коду на диске.
Ничего не правим — только фиксируем, что именно не так, числами."""
import sys, math
from pathlib import Path
import torch
HERE = Path('/home/survivor/work/prism')
sys.path.insert(0, str(HERE / 'tools')); sys.path.insert(0, str(HERE / 'experiments/e16'))
import prism_map as PM, prism_map2 as PM2
torch.manual_seed(0)
D, n = 48, 600
X = torch.randn(n, D, dtype=torch.float64) * torch.logspace(-2, 2, D)   # анизотропия
G = X.T @ X
A0 = torch.randn(D, D, dtype=torch.float64)          # несимметричный приор
Astar = torch.randn(D, D, dtype=torch.float64)       # несимметричная истина
Y = X @ Astar
B = X.T @ Y
ev, V = torch.linalg.eigh(G)
lam = 0.1 * float(G.diagonal().mean())
I = torch.eye(D, dtype=torch.float64)

print("=== (3a) лишние/недостающие множители g в solve_generalized_ridge ===")
Ab, w = PM2.solve_generalized_ridge(ev, V.T @ B, V.T @ A0, lam)
A_true = torch.linalg.solve(G + lam * I, B + lam * A0)          # канон: (G+λI)⁻¹(B+λA₀)
A_abs = torch.linalg.solve(G + lam * I, B)                      # A₀=0
ref_del = PM._solve(G, B - G, lam) + I                          # Δ-форма production (prior I)
Ab2, _ = PM2.solve_generalized_ridge(ev, V.T @ B, V.T @ A0, lam)
canon = torch.linalg.solve(G + lam * I, B + lam * A0)
print(f"  ‖PM2.ridge(prior=I) − канон (G+λI)⁻¹(B+λA₀)‖/D = {float((Ab2 @ V.T - canon).norm())/D:.3e}  (ожидалось ~0)")
d_code = float((Ab @ V.T - A_true).norm()) / D
diff_exact = torch.linalg.solve(G + lam * I, (G - I) @ (B - A0))   # канон − код (аналитически)
print(f"  код vs КАНОН (prior=I): {d_code:.4f}; аналит. предсказание разницы "
      f"(G+λI)⁻¹(G−I)(B−A₀): {float(diff_exact.norm())/D:.4f}")
print(f"  ⇒ различие O(1): {d_code > 1e-3}")
# докстринг-«эквивалентность»: (gB̃+λÃ₀)/(g+λ) vs w·B̃/g + (1−w)Ã₀
g = ev.clamp_min(0.0); ww = g / (g + lam)
lhs = (g.unsqueeze(1) * (V.T @ B) + lam * (V.T @ A0)) / (g + lam).unsqueeze(1)
rhs = ww.unsqueeze(1) * ((V.T @ B) / g.unsqueeze(1).clamp_min(1e-30)) + (1 - ww).unsqueeze(1) * (V.T @ A0)
print(f"  докстринг-«равенство» lhs=rhs? ‖lhs−rhs‖/D = {float((lhs-rhs).norm())/D:.4f} "
      f"⇒ утверждение в докстринге НЕВЕРНО (правая часть = канон, левая = то, что в коде)")

print("\n=== разрыв λ→0⁺ vs λ=0 ===")
a_pos, _ = PM2.solve_generalized_ridge(ev, V.T @ B, V.T @ A0, 1e-12)
a_zero, _ = PM2.solve_generalized_ridge(ev, V.T @ B, V.T @ A0, 0.0)
print(f"  ‖A(λ=1e-12) − A(λ=0)‖/D = {float((a_pos-a_zero).norm())/D:.4f}  (непрерывность нарушена: "
      f"{float((a_pos-a_zero).norm())/D > 1e-6})")

print("\n=== (3b) κ мёртв: whit при κ=1e-4 и κ=1e+6 ===")
w1, ww1 = PM2._solve_in_basis("whit", ev, V.T @ B, V.T @ A0, 1e-4, n)
w2, ww2 = PM2._solve_in_basis("whit", ev, V.T @ B, V.T @ A0, 1e6, n)
print(f"  побитово идентичны: {torch.equal(w1, w2)};  w ≡ 1: {bool(torch.all(ww1 == 1.0))}; "
      f"число направлений с w=1: {int((ww1==1).sum())}/{D}")
print(f"  ‖whit − МНК(B/g)‖/D = {float((w1 - (V.T@B)/ev.clamp_min(1e-30).unsqueeze(1)).norm())/D:.2e} "
      f"⇒ M3 сейчас = голый МНК")

print("\n=== (3c) обнаружитель: масштаб λ для ridge vs ridge_abs ===")
for method in ("ridge", "ridge_abs"):
    p = 1e-4
    lam_used = p * float(G.diagonal().mean()) if method == "ridge" else p
    print(f"  method={method:<10} p={p:g} → lam_abs={lam_used:.6g}  (относительно mean diag "
          f"= {lam_used/float(G.diagonal().mean()):.3e})")

print("\n=== (2) docstring prism_map: «A_del == A_abs» ? ===")
A_del = PM._solve(G, B - G, lam) + I
A_abs2 = PM._solve(G, B, lam)
diff = A_del - A_abs2
pred = torch.linalg.solve(G + lam * I, I)            # λM⁻¹ при том же lam
print(f"  ‖A_del − A_abs‖/D = {float(diff.norm())/D:.4f};  предск. λM⁻¹: {float(pred.norm())/D:.4f}; "
      f"невязка {float((diff - pred).norm())/D:.2e}")
print(f"  в тонкой полосе (g≪λ): min собств. λM⁻¹ = {float(pred.diagonal().min()):.4f} ⇒ разница O(1)")
# что тест test_chord_stable_vs_absolute мерит на СВОЕЙ синтетике
hQ, hF, folds, _ = None, None, None, None
import importlib.util
spec = importlib.util.spec_from_file_location("tpm", str(HERE / 'tools/test_prism_map.py'))
tpm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tpm)
hq, hf, fdl, _ = tpm._synthetic()
Gt = sum(f["G"] for f in fdl)
print(f"  синтетика теста: cond(G) = {float(torch.linalg.cond(Gt)):.3e}, "
      f"min eig = {float(torch.linalg.eigvalsh(Gt).min()):.3e} ⇒ «fp64-нестабильность» там "
      f"не из чего возникать")

print("\n=== λ пересчитывается per fold (T3 мерит параметризацию) ===")
st = torch.load('/data/e16s_sb3a/sb3a_layers.pt', map_location='cpu', mmap=True)
import e16s_sb2_sweep as M
mf = M.kfold(M.doc_slices(st['T_d']), 8)
hQ11 = st['h_Q'][11].double()
fg = [PM.fold_grams(hQ11, hQ11, f['test']) for f in mf]
Gf = sum(f['G'] for f in fg)
lams = [PM._lam_abs(Gf - f['G'], 0.1) for f in fg]
print(f"  λ_abs по фолдам (train-граммы): {[round(v,3) for v in lams]}; разброс max/min = "
      f"{max(lams)/min(lams):.3f}")

print("\n=== distance-matched null: формула и различимость ===")
src = open(HERE / 'tools/prism_map.py', encoding='utf-8').read()
i = src.index('def distance_matched_null'); print(src[i:i+380])

print("\n=== GCV vs SURE при df≈8, n=30748 ===")
n_, df = 30748, 8.0
gcv_den = (1 - df / n_) ** 2
print(f"  GCV = SSE/(1−df/n)² = SSE/{gcv_den:.10f};  SURE = SSE − nσ² + 2dfσ² ⇒ "
      f"различие множителей {1/gcv_den:.10f} vs 1 ⇒ совпадают до {abs(1/gcv_den-1):.2e}")
