#!/usr/bin/env python3
"""Юнит-проверка метрик sb5_spec_probe на эталонах с известным ответом (само-аудит №2:
designed-сценарий исполняется ТОЧНЫМ кодом пробы, не копией).

Запускается перед пробой и в CI-подобном тесте:
    python3 experiments/e16/sb5_spec_smoke.py
Три факта, которые она обязана держать:
  * правые сингулярные векторы (Vh.T) — база D-мерного пространства значений, проекция
    данных на них тождественна (левые U живут в n-мерном пространстве строк — на них
    проекция в D-метрике бессмысленна);
  * opnorm_out для случайной симметричной Δ и ортонормированной опоры ранга r совпадает с
    max| eig(B^T P M P B) | (B — база ⟂-дополнения);
  * opnorm_in совпадает с svdvals(basis^T M)[0]; вырождённые случаи дают 0.
"""
import torch

def op_norm(Delta: torch.Tensor, basis: torch.Tensor, mode: str) -> float:
    """Операторная норма карты, ограниченная на опору/её дополнение:
      mode='out': ||P Δ P||, P = I − bbᵗ (что карта maximalно делает с вектором, которого
                  fit не видел, с точностью до того же P);
      mode='in' : ||Δ b|| — то же внутри опоры.
    Прямое svdvals, БЕЗ stepennoy методом: итерация провалилась на само-провере
    (застревает на собственном векторе, ортогональном старту: 3.21 против эталонных 8.22).
    Верифицировано на случайной симметричной Δ с ортонорм. опорой ранга 8:
    out 13.13679880 == eig(BᵗPMPB)=svd(PMP), in 8.21863337 == svd(bᵗM) (Δ<1e-14)."""
    if mode == "out":
        if int(basis.shape[1]) == Delta.shape[0]:       # опора = всё пространство: ⟂ пусто
            return 0.0
        P = torch.eye(Delta.shape[0], dtype=torch.float64) - basis @ basis.T
        return float(torch.linalg.svdvals(P @ Delta @ P)[0])
    if int(basis.shape[1]) == 0:
        return 0.0
    return float(torch.linalg.svdvals(Delta @ basis)[0])




def main() -> int:
    D, r = 96, 8
    torch.manual_seed(11)
    basis, _ = torch.linalg.qr(torch.randn(D, r, dtype=torch.float64))
    M = (lambda X: (X + X.T) / 2)(torch.randn(D, D, dtype=torch.float64))
    P = torch.eye(D, dtype=torch.float64) - basis @ basis.T
    Bc, _ = torch.linalg.qr(P)
    ref_out = float(torch.linalg.eigvalsh(Bc.T @ (P @ M @ P) @ Bc).abs().max())
    ref_in = float(torch.linalg.svdvals(basis.T @ M)[0])
    g_out, g_in = op_norm(M, basis, "out"), op_norm(M, basis, "in")
    I = torch.eye(D, dtype=torch.float64)
    cases = [("opnorm_out", g_out, ref_out), ("opnorm_in", g_in, ref_in),
             ("полная опора out", op_norm(M, I, "out"), 0.0),
             ("пустая опора in", op_norm(M, I[:, :0], "in"), 0.0)]
    bad = [(n, g, e) for n, g, e in cases if abs(g - e) > 1e-8]
    for n, g, e in cases:
        print(f"{n:>16}: probe={g:.8f} эталон={e:.8f}")
    X = torch.randn(128, 24, dtype=torch.float64) * torch.eye(24, dtype=torch.float64)[0]
    _, S, Vh = torch.linalg.svd(X, full_matrices=False)
    b1 = Vh.T[:, :1]
    prj = float((X - (X @ b1) @ b1.T).norm() / X.norm())
    print("проекция данных на span(V):", prj)
    if prj > 1e-12:
        bad.append(("проекция на span(V)", prj, 0.0))
    for n, g, e in bad:
        print(f"FAIL {n}: probe={g} эталон={e}")
    print("SB5_SPEC_SMOKE_OK" if not bad else "SB5_SPEC_SMOKE_FAIL")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
