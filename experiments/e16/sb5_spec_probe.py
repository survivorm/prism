#!/usr/bin/env python3
"""Диагностика «гладкости/усиления» карты (НЕ метка; вердиктов нет).

Постановка ревьюера: регулируем ли мы гладкость рельефа карты, и что происходит при
интерполяции туда, где нет опорных точек.

Что делает машина: A = I + Δ, Δ = (G_tr + λ·tr(G)/D·I)⁻¹ (B_tr − G_tr), λ по pooled LOO.
Это ridge ПО НАПРАВЛЕНИЮ ОТ ЕДИНИЦЫ: штраф ‖Δ‖² изотропен, он ограничивает норму Δ,
но (а) не ранг/анизотропию Δ, (б) не усиление в направлениях, где данных нет. При
n=30748 строк и D²=1 048 576 параметрах вне span(h_Q) остаётся ~99.97% размерностей —
вся они задаются одним лишь штрафом. Отсюда метрики:

  1. спектр Δ (‖Δ‖/√D, λ_max, eff.rank, dofs_by_95pct_energy, концентрация энергии в топ-k);
  2. УСИЛЕНИЕ вне опорного подпространства: r_out = ||vΔ||/||v|| на единичных v ⟂ span(fit-строк)
     и операторная норма opnorm_out = ||PΔP|| (P = I−bbᵗ) — «максимум того, что карта сделает
     там, где опорных точек нет»; opnorm_in = ||Δb|| — то же внутри опоры;
  3. устойчивость карты между фолдами: ||Δ_i − Δ_j||_F/||Δ||_F (шум карты);
  4. что штраф ИСТИНАИТ: ||hΔ||/||h|| на test-данных (из coarse_probe).

Перед пробой обязана пройти метрическая проверка sb5_spec_smoke.py (она и вызывается).
Запуск: ./run_one.sh sb5_spec "python3 experiments/e16/sb5_spec_probe.py"
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import e16s_sb2_sweep as M            # noqa: E402
import e16s_sb5 as SB5                 # noqa: E402
import prism_map as PM                 # noqa: E402
from artifact_io import dump_json_atomic  # noqa: E402

STORE = os.environ.get("SB5_STORE", "/data/e16s_sb3a/sb3a_layers.pt")
OUT = HERE.parents[1] / "results/E16s/sb5_spec_probe.json"
N_RAND = 256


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


def eff_rank(lam_v: torch.Tensor) -> float:
    """Эффективный ранг спектра: (Σλ)²/Σλ² (участия, не «число ненулевых»)."""
    return float(lam_v.sum() ** 2 / (lam_v ** 2).sum()) if float((lam_v ** 2).sum()) else 0.0


def dofs_by_energy(lam_v: torch.Tensor, q: float = 0.95) -> int:
    """Сколько собственных направлений нужно, чтобы набрать q энергии Δ."""
    w = lam_v ** 2
    c = torch.cumsum(w.flip(0), 0) / w.sum()
    return int(torch.searchsorted(c, torch.tensor(q, dtype=c.dtype)) + 1)


def main() -> int:
    import subprocess
    sm = subprocess.run([sys.executable, str(HERE / "sb5_spec_smoke.py")],
                        capture_output=True, text=True, timeout=600)
    if sm.returncode != 0 or "SB5_SPEC_SMOKE_OK" not in sm.stdout:
        print("FAIL метрическая проверка не пройдена:", (sm.stdout + sm.stderr).strip()[-400:])
        return 1
    print("metric smoke OK")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    st = torch.load(STORE, map_location="cpu", mmap=True)
    mf = M.kfold(M.doc_slices(st["T_d"]), SB5.K_FOLDS)
    I64 = torch.eye(SB5.D, dtype=torch.float64)
    rng = torch.Generator().manual_seed(SB5.SEED + 7)
    rep = {}
    for l in SB5.A_TRIO:
        hF, hQ = st["h_F"][l], st["h_Q"][l]
        fg = [PM.fold_grams(hF, hQ, f["test"]) for f in mf]
        Al, lam, r2 = PM.chord_fit(fg)
        G = sum(f["G"] for f in fg)
        B = sum(f["B"] for f in fg)
        n_pos = int(sum(len(f["test"]) for f in mf))
        # собственное базис данных (по полной грамме fit-строк)
        gval = torch.linalg.eigvalsh(G / n_pos).clamp_min(0.0)   # без векторов: экономит 8 МБ×слои
        # УСИЛЕНИЕ: «опора» = span самих fit-строк (то, что fit реально видел), а не
        # направления граммы с крошечным весом — их fit не использовал.
        nb = min(4096, n_pos)
        X = st["h_Q"][l][:nb].double() - st["h_Q"][l][:nb].double().mean(0)
        _, S, Vh = torch.linalg.svd(X, full_matrices=False)
        del X
        thr = float(S.max()) * 1e-3
        idx = torch.nonzero(S > thr).flatten()                    # ранг опорного подпространства
        # ПРАВЫЕ сингулярные векторы = базис D-мерного пространства значений (левые U живут
        # в пространстве строк, размерности n: проекция на них в D-метрике бессмысленна).
        basis = Vh.T.index_select(1, idx)                         # [D, r_sup] ортонорм. базис
        assert basis.shape == (SB5.D, int(idx.numel())), basis.shape
        deltas = [A - I64 for A in Al]
        Dm = sum(deltas) / len(deltas)                            # средняя карта
        dval, _ = torch.linalg.eigh(Dm.T @ Dm)                     # сингулярные числа Δ (квадраты)
        sv = dval.clamp_min(0.0).sqrt()
        P = torch.randn(min(N_RAND, 512), SB5.D, dtype=torch.float64, generator=rng)
        P = P / P.norm(dim=1, keepdim=True)
        Pc = P - P.mean(0)                                        # как данные: без средней константы
        out_v = Pc - (Pc @ basis) @ basis.T                       # компонента ⟂ span(fit-строк)
        r_out = (out_v / out_v.norm(dim=1, keepdim=True).clamp_min(1e-12) @ Dm).norm(dim=1)
        r_in = (Pc @ basis) @ basis.T                             # в-опоре: проекция probes на span
        r_in = (r_in / r_in.norm(dim=1, keepdim=True).clamp_min(1e-12) @ Dm).norm(dim=1)
        # худший случай вне опоры (реальная метрика «что карта делает там, где опорных точек нет»)
        w_out = op_norm(Dm, basis, "out")
        w_in = op_norm(Dm, basis, "in")
        del Vh, P, Pc, out_v
        # 3) межфолдовая неустойчивость карты
        pairs = [float((deltas[i] - deltas[i + 1]).norm() / Dm.norm()) for i in range(len(deltas) - 1)]
        # 4) что штраф истинает на данных
        en = math.sqrt(max(PM.sse_gramm(Dm, G, torch.zeros_like(B), 0.0), 0.0) / float(G.trace()))
        rep[l] = {
            "lam": lam, "r2_loo": r2, "n_fit_rows": n_pos, "d_params": SB5.D ** 2,
            "fit_dofs_used": round(n_pos * SB5.D / (SB5.D ** 2), 5),
            "rel_delta_norm_per_sqrtD": round(float(Dm.norm() / math.sqrt(SB5.D)), 4),
            "delta_max_sigma": round(float(sv.max()), 4),
            "delta_median_sigma": round(float(sv.median()), 4),
            "delta_eff_rank": round(eff_rank(sv), 1),
            "delta_dofs_95pct_energy": dofs_by_energy(sv),
            "delta_energy_top32pct": round(float((sv[:32] ** 2).sum() / (sv ** 2).sum()), 4),
            "data_visible_dofs": int(idx.numel()),
            "data_top_eig": round(float(gval.max()), 3), "data_eig_median": round(float(gval.median()), 5),
            "support_rank_from_rows": int(idx.numel()),
            "ampl_out_of_support_q50_q90_max": [round(float(x), 4) for x in
                                                torch.quantile(r_out, torch.tensor([.5, .9, 1.0], dtype=r_out.dtype))],
            "opnorm_out_of_support": round(w_out, 4),
            "opnorm_in_support": round(w_in, 4),
            "ampl_in_support_q50": round(float(torch.quantile(r_in, 0.5)), 4),
            "ampl_ratio_out_over_in": round(float(torch.median(r_out) / torch.median(r_in)), 3),
            "fold_pairwise_rel_delta": [round(x, 3) for x in pairs],
            "energy_ratio_hdelta_on_data": round(en, 4),
        }
        r = rep[l]
        print(f"l={l:>2} r2={r['r2_loo']:.4f} ||Δ||/√D={r['rel_delta_norm_per_sqrtD']} "
              f"σ_max={r['delta_max_sigma']} eff.rank={r['delta_eff_rank']} "
              f"dofs@95%={r['delta_dofs_95pct_energy']} видимых_данными={r['data_visible_dofs']} "
              f"усиление вне опоры med={r['ampl_out_of_support_q50_q90_max'][0]} "
              f"max={r['ampl_out_of_support_q50_q90_max'][2]} (в опоре {r['ampl_in_support_q50']})")
    out = {"kind": "diagnostic_no_verdict", "store": STORE,
           "store_sha256": SB5.sha256_file(Path(STORE)), "n_folds": SB5.K_FOLDS, "D": SB5.D,
           "lam_grid": list(PM.LAM_REL), "per_layer": rep,
           "readout": ("ridge стоит на Δ=A−I, т.е. гладкость = малость ||Δ||; ранг/анизотропию Δ "
                       "и усиление вне span(h_fit) он не ограничивает. Ключевая метрика — "
                       "ampl_out_of_support: во сколько раз карта множит вектор, которого fit не видел.")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    dump_json_atomic(out, OUT)
    print("SB5_SPEC_OK", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
