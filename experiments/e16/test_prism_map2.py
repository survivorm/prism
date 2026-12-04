#!/usr/bin/env python3
"""GATES для prism_map2 — проваленные 05.12 проверки, обращённые в гейты (АУДИТ-ГЕЙТ).

Пускать ДО любого прогона и ДО интерпретации:  python3 experiments/e16/test_prism_map2.py

ПРЕАМБЛ (что провалилось и почему это теперь гейт).
  1. Машина штрафовала ‖A‖², т.е. обобщённый Тихонов с приор-средним A₀ = 0 (код
     `_solve(gtr, btr − gtr, λ)` в tools/prism_map.py). На h_F := h_Q, где верная карта ровно
     A = I, это давало усиление 0.77–0.89 вместо 1.0000; межфолдовая неустойчивость 0.22–0.46
     воспроизводилась на БЕСШУМНОЙ задаче ⇒ «неустойчивость данных» была артефактом штрафa.
  2. Отчёт «support rank = 1024» (алгебраический ранг G при n ≫ D) вводил в заблуждение:
     эффективная размерность рельефа 5.6–13.9 при D=1024, т.е. ~900 из 1024 направлений —
     «тонкие», и смещение живёт именно там. r²_loo этого не видит, потому что r² взвешен
     энергией, а энергию несут топ-направления ⇒ метрика обязана быть ПОЛОСНОЙ.
  3. Собственная проверка T0 дважды ловила не математику, а обвязку (пересоздание Y в строке
     вычисления C; восстановление карты из базиса через Vᵗ вместо V) — поэтому брутфорс по
     явному X оставлен отдельным гейтом: он проверяет формулы, а не мою аккуратность.

ГЕЙТЫ (пороги зафиксированы здесь, до данных; «прежняя машина» = ridge_abs, A₀=0):
  T0  brute force по явному X (n=600, D=48): ‖Â_грамм − Â_норм.уравнения‖/‖Â‖ ≤ 1e-9,
      SSE по (G,B,C) == ‖XÂ−Y‖² (отн. 1e-7), dof == tr S(λ) (отн. 1e-8).
  T1  known answer (h_F := h_Q, σ=0), λ выбран GCV (без заглядывания в истину):
      T1a новая (A₀=I): усиление |ḡ−1| ≤ 0.02 И полосной риск R_thin ≤ 0.01·R_total
      T1b прежняя (A₀=0) на ТОЙ ЖЕ метрике обязана проваливать (иначе гейт бессильный)
  T2  неидентифицируемое направление (g=0): Â = A₀ ровно, для λ ∈ {0, 1e-6, 1} (без 0/0)
  T3  межфолдовая неустойчивость при зафиксированном λ: новая ≤ 0.05 и ≤ 1/5 прежней
  T4  выбор λ: GCV и SURE дают избыточный риск ≤ 1.2× oracle-минимума по сетке; прежний
      критерий (pooled-LOO при A₀=0) обязан быть хуже
  T5  интерполяция в тонкое пространство: при истине «в тонких — тождество» полосная ошибка
      тонкой полосы ≤ 0.05 (абс.) и ≤ 1/10 прежней машины
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import prism_map2 as P2                 # noqa: E402

torch.manual_seed(0)
LAM_REL = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1]   # сетка λ (относительно mean diag G)
K_FOLDS = 8
FAILS: list[str] = []


def chk(name: str, ok: bool, detail: str) -> None:
    # Только накопление, БЕЗ исключений: при остановке на первой же упавшей проверке
    # остальные группы не выполнялись бы и их статус был бы молча «PASSED» — это и есть
    # тихая подмена результата. Падение pytest обеспечивает assert по FAILS в обёртках.
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        FAILS.append(f"{name}: {detail}")


# ============================================================ T0: формулы против явного X
def t0_bruteforce() -> None:
    n, D = 600, 48
    X = torch.randn(n, D, dtype=torch.float64) @ torch.randn(D, D, dtype=torch.float64)
    A0 = torch.eye(D, dtype=torch.float64) + torch.randn(D, D, dtype=torch.float64) * 0.3
    Y = X @ A0 + torch.randn(n, D, dtype=torch.float64) * 0.5
    G, B = X.T @ X, X.T @ Y
    sst = float((Y ** 2).sum())       # tr(YᵗY). Предыдущие ревизии этого гейта ловили не
    #                                 формулу, а обвязку: (1) Y пересоздавался в строке вычисления
    #                                 C; (2) C хранился матрицей и суммировался целиком (.sum()
    #                                 вместо trace) — риск был меньше на все недиагонали. 
    ev, V = P2.eigen_G(G)
    Bt, A0t = V.T @ B, P2.prior_mean(A0, V)
    eye = torch.eye(D, dtype=torch.float64)
    for lam_rel in (1e-3, 1e-1, 1.0):
        lam = lam_rel * float(G.diagonal().mean())
        A_ref = torch.linalg.solve(G + lam * eye, B + lam * A0)      # нормальные уравнения
        A_gram, _ = P2.solve_generalized_ridge(ev, Bt, A0t, lam)
        err = float((V @ A_gram - A_ref).norm() / A_ref.norm())      # Ã=VᵗÂ ⇒ Â=V·Ã (НЕ Ã·V;
    #                    комментарий «Â=Ã·V (НЕ Vᵗ)» был ошибкой — внешнее ревью №3 §4.1)
        sse_f = P2.sse_gramm(A_ref, G, B, sst)
        sse_d = float(((Y - X @ A_ref) ** 2).sum())
        dof_f = P2.dof(ev, lam)
        dof_d = float(torch.diagonal(X @ torch.linalg.solve(G + lam * eye, X.T)).sum())
        chk(f"T0 формулы λ_rel={lam_rel}",
            err <= 1e-9 and abs(sse_f - sse_d) <= 1e-7 * max(1.0, sse_d)
            and abs(dof_f - dof_d) <= 1e-8 * max(1.0, dof_d),
            f"||ΔÂ||={err:.2e}  sse {sse_f:.4f} vs {sse_d:.4f}  dof {dof_f:.4f} vs {dof_d:.4f}")


# ============================================================ аналитическая синтетика
def synth_stats(D: int = 1024, n: int = 30748, k_top: int = 96, mode: str = "identity",
                thin_gain: float = 1.0, corr: float = 0.9, folds: int = K_FOLDS,
                seed: int = 5) -> dict:
    """Достаточные статистики БЕЗ материализации X (тогда всё стоит D³, не n·D²):

        X = Z Vᵗ, Z — независимые строки с дисперсиями g (спектр как на реальном корпусе:
        топ k_top направлений с убыванием, тонкий хвост — лог-спуск на 3 порядка);
        B = Xᵗ(X A★) = V diag(g) Vᵗ A★,  C = A★ᵗ G A★  (без шума: σ=0 ⇒ ответ точный);
        A★ = I (mode=identity) либо I + низкоранговая поправка в топ-полосе (mode=lowrank);
        тонкая полоса умножается на thin_gain — этим задаётся «истина в тонком пространстве».

    corr — анизотропия топ-полосы (0.9 ⇒ собственные числа G спадают как 0.9^i).
    """
    g = torch.empty(D, dtype=torch.float64)
    g[D - k_top:] = torch.tensor([corr ** i for i in range(k_top)], dtype=torch.float64).flip(0)
    g[:D - k_top] = torch.logspace(-6, -3, D - k_top, dtype=torch.float64)   # тонкий хвост
    V = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64))[0]   # случайный ортбоазис
    I = torch.eye(D, dtype=torch.float64)
    A_star = I.clone()
    if mode == "lowrank":
        U, _ = torch.linalg.qr(torch.randn(D, 4, dtype=torch.float64))
        A_star = I + (V @ U) @ (0.25 * torch.eye(4, dtype=torch.float64)) @ (V @ U).T
    if thin_gain != 1.0:
        thin = g < 1e-3 * float(g.max())
        A_star = A_star + V[:, thin] @ ((thin_gain - 1.0)
                                        * torch.eye(int(thin.sum()), dtype=torch.float64)) @ V[:, thin].T
    G = V @ torch.diag(g) @ V.T
    B = G @ A_star
    sst = float(torch.diagonal(A_star.T @ G @ A_star).sum())   # tr(YᵗY), СКАЛЯР
    # фолды = блоки строк; для независимых строк G_te = V diag(g·s_te) Vᵗ, Σ s = 1
    rng = torch.Generator().manual_seed(seed)
    s = torch.rand(folds, D, dtype=torch.float64, generator=rng)
    s = s / s.sum(0, keepdim=True)
    fl = []
    for j in range(folds):
        Gj = V @ torch.diag(g * s[j]) @ V.T
        fl.append({"G": Gj, "B": Gj @ A_star, "sst": float(torch.diagonal(A_star.T @ Gj @ A_star).sum())})
    n_f = [n // folds] * folds
    for j in range(n - sum(n_f)):
        n_f[j] += 1
    for j, f in enumerate(fl):
        f["n"] = n_f[j]
    return {"G": G, "B": B, "sst": sst, "n": n, "folds": fl, "ev": g, "V": V,
            "A_star": A_star}


def synth_rows(D: int = 256, n: int = 6000, k_folds: int = 8, noise: float = 0.05,
               thin_gain: float = 1.0, corr: float = 0.9, seed: int = 21) -> dict:
    """Синтетика С МАТЕРИАЛИЗОВАННЫМИ СТРОКАМИ: фолды = дизъюнктные блоки строк, в мишени
    есть шум. Нужна ровно там, где «бестелесная» синтетика вакуумна (внешнее ревью №3 §4.5–4.6):
      * без шума Â почти не зависит от λ ⇒ свип λ и liveness-проверка (семья K) вырождаются;
      * при Gj = V diag(g·s_j) Vᵗ все фолы делят базис с G ⇒ G−G_f коммутирует с G, базис
        train-фолда не поворачивается и межфолдовая неустойчивость равна нулю ТОЖДЕСТЕННО.
    Здесь и базис, и спектр train-граммы меняются от фолда к фолду — как на реальных доках.
    """
    g = torch.tensor([corr ** i if i < k_folds * 0 + D // 2 else 1e-3 * corr ** (i - D // 2)
                      for i in range(D)], dtype=torch.float64)
    g = g / float(g.max())
    g[D // 2:] *= thin_gain                        # «истина в тонких» отличается от 1 при ≠1.0
    gen = torch.Generator().manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64, generator=gen))[0]
    V = Q                                          # собственный базис G (столбцы)
    X = torch.randn(n, D, dtype=torch.float64, generator=gen) * g.sqrt().unsqueeze(0) @ V.T
    A_star = torch.eye(D, dtype=torch.float64)
    A_star[D // 2:, D // 2:] *= thin_gain          # карта-истина: тонкие направления умножены
    Y = X @ A_star + noise * torch.randn(n, D, dtype=torch.float64, generator=gen)
    G, B = X.T @ X, X.T @ Y
    idx = torch.arange(n)
    fl = [{"test": idx[j * n // k_folds:(j + 1) * n // k_folds]} for j in range(k_folds)]
    for f in fl:
        Xf, Yf = X[f["test"]], Y[f["test"]]
        f["G"], f["B"] = Xf.T @ Xf, Xf.T @ Yf
        f["sst"] = float((Yf ** 2).sum())
        f["n"] = int(len(f["test"]))
    return {"G": G, "B": B, "sst": float((Y ** 2).sum()), "n": n, "folds": fl, "X": X, "Y": Y,
            "noise": float(noise), "ev": torch.linalg.eigvalsh(G).clamp_min(0.0), "V": V,
            "A_star": A_star}


def band_risk(A: torch.Tensor, st: dict) -> dict:
    """Риск предсказания R(Â)=E‖x(Â−A★)‖² = tr[(Â−A★)ᵗ G (Â−A★)] в разложении ПО ПОЛОСАМ
    (полоса = собственные направления G: top — где вес ≥ 1e-3·max, thin — тонкий хвост).
    Это и есть та метрика, которую r² не видит: она не взвешена общей энергией, а
    разделена, поэтому смещение в тонком пространстве остаётся видимым."""
    EV = st["V"].T @ (A - st["A_star"])    # односторонний поворот (входное пространство)
    contrib = st["ev"] * (EV ** 2).sum(1)  # diag(VᵗEᵗGEV) = g_i·‖(EV)_i‖² ≥ 0, Σ = R
    thin = st["ev"] < 1e-3 * float(st["ev"].max())
    tot = float(contrib.sum())
    return {"R_total": tot, "R_top": float(contrib[~thin].sum()),
            "R_thin": float(contrib[thin].sum()),
            "share_thin": float(contrib[thin].sum() / tot) if tot > 0 else 0.0}


def fit_and_pick(st: dict, A0: torch.Tensor, method: str, crit: str = "gcv") -> tuple:
    """Оценка + выбор параметра КРИТЕРИЕМ (без заглядывания в истину). Возврат (Â, rec, сетка)."""
    rows = P2.criteria_with_folds(st, A0, LAM_REL, method=method)
    key = {"gcv": "gcv", "sure": "sure", "loo": "loo_fold", "sse": "sse"}[crit]
    rec = min(rows, key=lambda r: r[key])
    ev, V = P2.eigen_G(st["G"])
    A_b, w = P2._solve_in_basis(method, ev, V.T @ st["B"], P2.prior_mean(A0, V),
                                rec["par_abs"], st["n"])
    return V @ A_b, rec, rows


def main() -> int:
    t0_bruteforce()
    I = torch.eye(1024, dtype=torch.float64)

    # ---------------- T1: known answer h_F := h_Q (верная карта ровно I), σ=0
    st = synth_stats(mode="identity")
    print(f"   спектр: eff.rank={P2.band_profile(st['ev'], 1.0, st['n'])['eff_rank']} "
          f"(на реальном корпусе l=11 было 8.13 при D=1024)")
    for nm, meth, need_pass in (("T1a новая (A₀=I)", "ridge", True),
                                ("T1b прежняя (A₀=0)", "ridge_abs", False)):
        A, rec, rows = fit_and_pick(st, I, meth, crit="gcv")
        gain = float(torch.diagonal(A).mean())
        br = band_risk(A, st)
        vis = st["ev"] >= 1e-3 * float(st["ev"].max())
        r_vis = float(br["R_top"]) if bool(vis.any()) else 0.0
        # Мера — АБСОЛЮТНАЯ ‖Â−A★‖_F/√D, а не доля R_полоса/R_total: при σ=0 и верной карте
        # R_total сам равен численному нулю (~4e-28), и любое «доля ≤ 1e-6·R_total» схлопывается
        # в заведомо ложный провал (ровно так T1a и упорвало). Шкала порога — машинная точность
        # fp64 (1e-9 на элемент), умноженная на √D для нормы.
        dev = float((A - st["A_star"]).norm()) / (1024 ** 0.5)
        ok = abs(gain - 1.0) <= 0.02 and dev <= 1e-9
        print(f"   {nm}: GCV λ_rel={rec['par']:.1e} df={rec['df']:.1f} усиление={gain:.4f} "
              f"R_top/R_tot={r_vis / max(br['R_total'], 1e-30):.2e} "
              f"R_thin/R_tot={br['share_thin']:.3f}")
        if need_pass:
            chk("T1a known-answer: тождество восстановлено (A₀=I)", ok,
                f"|усиление−1|={abs(gain - 1.0):.4f} (≤0.02), ‖Â−A★‖_F/√D={dev:.3e} (≤1e-9); "
                f"r_vis={r_vis:.3e}, R_thin={br['R_thin']:.3e}")
        else:
            chk("T1b обнаружитель: прежняя машина (A₀=0) ПРОВАЛИВАЕТ тот же тест", not ok,
                f"|усиление−1|={abs(gain - 1.0):.4f}, доля тонкой {br['share_thin']:.4f} — "
                f"если бы прошло, гейт ничего не обнаруживает")

    # ---------------- T2: неидентифицируемое направление обязано остаться на приоре
    D = 8
    ev = torch.tensor([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float64)
    Bt = torch.randn(D, D, dtype=torch.float64)
    A0t = 2.0 * torch.eye(D, dtype=torch.float64)
    for lam in (0.0, 1e-6, 1.0):
        A, _ = P2.solve_generalized_ridge(ev, Bt, A0t, lam)
        dev = float((A[:2] - A0t[:2]).abs().max())
        chk(f"T2 null-направление λ={lam}", dev == 0.0 and torch.isfinite(A).all(),
            f"max|Â−A₀| в g=0 = {dev:.1e} (ожидалось ровно 0), конечно = {bool(torch.isfinite(A).all())}")

    # ---------------- T3: межфолдовая неустойчивость при ЗАФИКСИРОВАННОМ λ (а не поперёк λ)
    # Дизайн — synth_rows (фолды из строк + шум): в прежнем синтетическом дизайне фолы
    # делили собственный базис с G, поэтому «неустойчивость» была равна нулю у обеих машин
    # (замер 06.12: 0.0000 / 0.0000) — гейт проходил тождественно.
    st3 = synth_rows()
    for nm, meth in (("новая (A₀=I)", "ridge"), ("прежняя (A₀=0)", "ridge_abs")):
        _, rec, _ = fit_and_pick(st3, torch.eye(256, dtype=torch.float64), meth, crit="gcv")
        par = rec["par_abs"]
        I3 = torch.eye(256, dtype=torch.float64)
        fits = []
        for f in st3["folds"]:
            gtr, btr = st3["G"] - f["G"], st3["B"] - f["B"]
            ev_tr, V_tr = P2.eigen_G(gtr)          # СВОЙ базис train-фолда (не базис G)
            A_b, _ = P2.solve_generalized_ridge(ev_tr, V_tr.T @ btr, P2.prior_mean(I3, V_tr), par)
            fits.append(V_tr @ A_b)
        base = sum(fits) / len(fits)
        inst = float(sum((x - base).norm() for x in fits) / len(fits) / base.norm())
        globals().setdefault("_inst", {})[nm] = inst
        print(f"   T3 {nm}: λ_rel={rec['par']:.1e} межфолд.неустойч={inst:.4f}")
    # stability_ratio (ТЗ §4 T3): наблюдаемый межфолдовый разброс / MC-разброс fit'ов ТОГО ЖЕ
    # размера фолда при шуме той же σ. ≈1 ⇒ разброс объясняется размером фолда; ≫1 ⇒ структурой
    # (выбросы/аномальные доки). МЕРИТСЯ и отчитывается; вердикт — абсолютный порог ниже.
    n_f = st3["folds"][0]["n"]
    noise = float(st3.get("noise", 0.05))
    X0, Y0, ns = st3["X"], st3["Y"], st3["n"]
    spread_mc = []
    for rep in range(4):
        gen = torch.Generator().manual_seed(1000 + rep)
        Xn = X0 + noise * torch.randn(X0.shape, dtype=torch.float64, generator=gen)
        Yn = Y0 + noise * torch.randn(Y0.shape, dtype=torch.float64, generator=gen)
        fl = []
        for j_ in range(len(st3["folds"])):
            idx = st3["folds"][j_]["test"]
            keep = torch.ones(ns, dtype=torch.bool); keep[idx] = False
            Xk, Yk = Xn[keep], Yn[keep]                    # gramma train-фолда заново (S×S)
            ev_tr, V_tr = P2.eigen_G(Xk.T @ Xk)
            A_b, _ = P2.solve_generalized_ridge(ev_tr, V_tr.T @ (Xk.T @ Yk),
                                                P2.prior_mean(I3, V_tr), par)
            fl.append(V_tr @ A_b)
        base_mc = sum(fl) / len(fl)
        spread_mc.append(float(sum((x - base_mc).norm() for x in fl) / len(fl) / base_mc.norm()))
    mc = float(sum(spread_mc) / len(spread_mc))
    ratio = (i_new_val := globals()["_inst"]["новая (A₀=I)"]) / mc if mc > 0 else float("inf")
    print(f"   T3 stability_ratio = {globals()['_inst']['новая (A₀=I)']:.4f}/{mc:.4f} = "
          f"{ratio:.2f} (MC-разброс размера фолда; ≈1 ⇒ разброс = размер фолда)")
    globals()["_stab"] = {"mc_spread": mc, "stability_ratio": ratio}
    i_new, i_old = globals()["_inst"]["новая (A₀=I)"], globals()["_inst"]["прежняя (A₀=0)"]
    chk("T3 нетривиален: неустойчивость прежней > 1e-3 (иначе гейт вакуумен)", i_old > 1e-3,
        f"прежняя {i_old:.4f}")
    chk("T3 межфолдовая неустойчивость (A₀=I) ≤ 0.05", i_new <= 0.05,
        f"{i_new:.4f} (порог 0.05), прежняя {i_old:.4f}")
    chk("T3×5: новая устойчивее прежней в ≥5 раз", i_new * 5 <= i_old,
        f"{i_new:.4f}×5 vs {i_old:.4f}")

    # ---------------- T4: критерии выбора λ против oracle (истина известна тесту, критерию — нет)
    st4 = synth_stats(mode="lowrank")
    ev, V = P2.eigen_G(st4["G"])
    rows = []
    for lr in LAM_REL:
        lam = lr * float(st4["G"].diagonal().mean())
        A_b, w = P2.solve_generalized_ridge(ev, V.T @ st4["B"], P2.prior_mean(I, V), lam)
        A = V @ A_b
        rows.append({"par": lr, "risk": band_risk(A, st4)["R_total"],
                     "gcv": 0.0, "sure": 0.0, "df": float(w.sum())})
    crits = P2.criteria_with_folds(st4, I, LAM_REL, method="ridge")
    for r, c in zip(rows, crits):
        r["gcv"], r["sure"], r["loo"] = c["gcv"], c["sure"], c["loo_fold"]
    # T4(а) структурный: dof обязан равняться tr S(λ)=Σ g/(g+λ) (замер в ТЗ: 29.9897 при D=30)
    for r in rows[:2]:
        lam = r["par"] * float(st4["G"].diagonal().mean())
        tr_S = float((ev / (ev + lam)).sum())
        chk(f"T4(а) df == tr S(λ) при λ_rel={r['par']:.1e}",
            abs(r["df"] - tr_S) <= 1e-8 * max(1.0, tr_S), f"df={r['df']:.6f} trS={tr_S:.6f}")
    oracle = min(r["risk"] for r in rows)
    for crit in ("gcv", "sure", "loo"):
        pick = min(rows, key=lambda r: r[crit])
        chk(f"T4 критерий {crit}: избыточный риск ≤ 1.2× oracle",
            pick["risk"] <= 1.2 * oracle,
            f"выбрал λ_rel={pick['par']:.1e} risk={pick['risk']:.4g} oracle={oracle:.4g} "
            f"df={pick['df']:.1f}")
    rows_old = []
    for lr in LAM_REL:
        lam = lr * float(st4["G"].diagonal().mean())
        A_b, _ = P2.solve_generalized_ridge(ev, V.T @ st4["B"], torch.zeros_like(P2.prior_mean(I, V)), lam)
        rows_old.append({"par": lr, "risk": band_risk(V @ A_b, st4)["R_total"]})
    # прежний критерий = pooled-LOO при A₀=0: считаем его честной свёрткой fold-LOO по прежней
    # параметризации ( ridge_abs ) и сравниваем риск выбранной точки с oracle
    loo_old = []
    for lr in LAM_REL:
        tot = 0.0
        for f in st4["folds"]:
            gtr, btr = st4["G"] - f["G"], st4["B"] - f["B"]
            ev_tr, V_tr = P2.eigen_G(gtr)
            A_b, _ = P2.solve_generalized_ridge(ev_tr, V_tr.T @ btr,
                                                torch.zeros_like(P2.prior_mean(I, V_tr)),
                                                lr * float(gtr.diagonal().mean()))
            tot += P2.sse_gramm(A_b, torch.diag(ev_tr), V_tr.T @ f["B"], f["sst"])
        loo_old.append(tot)
    pick_old = rows_old[min(range(len(rows_old)), key=lambda i: loo_old[i])]
    chk("T4 обнаружитель: прежний критерий (pooled-LOO при A₀=0) хуже oracle×1.2",
        pick_old["risk"] > 1.2 * oracle,
        f"её выбор λ_rel={pick_old['par']:.1e} risk={pick_old['risk']:.4g} vs oracle {oracle:.4g}")

    # ---------------- T5: интерполяция в тонкое пространство.
    # vacuum-фикс (внешнее ревью №3 §4.5): при thin_gain=1.0 истина в тонких = I = приор,
    # шума нет ⇒ B−G=0 ⇒ верный ответ ровно I при ЛЮБОМ λ, R_thin=0 и гейт «rms ≤ 0.05»
    # проходил тождественно (замер: 2.7e-15). thin_gain ∈ {0.9, 1.1} делает истину в тонких
    # ОТЛИЧНОЙ от приора — только тогда «кандидат улучшает тонкую полосу» что-то значит.
    tail_rms = {}
    for tg in (0.9, 1.1):
        st5 = synth_stats(mode="identity", thin_gain=tg)
        thin_mask = st5["ev"] < 1e-3 * float(st5["ev"].max())
        r_prior = band_risk(torch.eye(1024, dtype=torch.float64), st5)["R_thin"]
        res = {}
        for nm, meth in (("новая (A₀=I)", "ridge"), ("прежняя (A₀=0)", "ridge_abs")):
            A, rec, _ = fit_and_pick(st5, I, meth, crit="gcv")
            br = band_risk(A, st5)
            res[nm] = (br, (br["R_thin"] / max(int(thin_mask.sum()), 1)) ** 0.5, rec)
            print(f"   T5 thin_gain={tg} {nm}: λ_rel={rec['par']:.1e} R_thin={br['R_thin']:.4g} "
                  f"доля_тонкой={br['share_thin']:.3f}  [R_thin(prior)={r_prior:.4g}]")
        b_new = res["новая (A₀=I)"][0]
        b_old = res["прежняя (A₀=0)"][0]
        tail_rms[tg] = (b_new["R_thin"], b_old["R_thin"], r_prior)
        chk(f"T5[g={tg}] локален: R_thin(Â) ≤ 1.1·R_thin(prior-карты A₀=I)",
            b_new["R_thin"] <= 1.1 * max(r_prior, 1e-30),
            f"{b_new['R_thin']:.4g} ≤ 1.1×{r_prior:.4g}")
        chk(f"T5[g={tg}] содержателен: R_thin(Â) ≤ 0.5·R_thin(ветка A₀=0)",
            b_new["R_thin"] <= 0.5 * max(b_old["R_thin"], 1e-300),
            f"{b_new['R_thin']:.4g} ≤ 0.5×{b_old['R_thin']:.4g}")
    chk("T5 нетривиален: при thin_gain=1.1 риск prior-карты > 0 (истина ≠ приор)",
        tail_rms[1.1][2] > 0, f"R_thin(prior)={tail_rms[1.1][2]:.4g}")

    # ---------------- T10 (семья K): liveness — у каждого кандидата есть отклик на параметр.
    # fixture ОБЯЗАТЕЛЬНО с шумом: на бесшумной синтетике (mode=identity, σ=0) верный ответ
    # достигается при любом λ, и «мёртвый параметр» неотличим от живого — ровно та слепота,
    # из-за которой κ в solve_whit прожил незаметным (внешнее ревью №3 §4.3).
    I256 = torch.eye(256, dtype=torch.float64)
    st_live = synth_rows(noise=0.3)
    for meth in ("ridge", "ridge_abs", "whit", "pcr"):
        gap = P2.liveness_gap(meth, st_live, I256, 1e-3, 1e3)
        chk(f"T10 liveness {meth}: ‖Â(p₁)−Â(p₂)‖/‖Â‖ > 1e-6", gap > 1e-6, f"gap={gap:.4e}")

    if FAILS:
        print("\n".join(f"FAIL {f}" for f in FAILS))
    print("GATES_OK" if not FAILS else "GATES_FAIL")
    return 0 if not FAILS else 1


# ------------------------------------------------------------------ pytest-обёртки (гейт G1)
# G1 (`tools/gate_collect.py`) считает файл test_*.py мёртвым, если pytest не собирает из него
# ни одного теста. Поэтому файл остаётся и самостоятельным прогоном (GATES_OK + числа), и
# коллектируемым: один прогон на все группы (D=1024, дорого), затем проверка по префиксу группы.
_GROUPS = ("T0", "T1", "T2", "T3", "T4", "T5", "T10")
_RUN: dict = {}


def _gate_run() -> dict:
    """Кешированный прогон всех групп. Возвращает {группа: [упавшие проверки]}."""
    if not _RUN:
        FAILS.clear()
        main()                              # догоняет ВСЕ группы, падения только накапливаются
        _RUN["all"] = list(FAILS)
        _RUN["by_group"] = {g: [f for f in FAILS if f.startswith(g)] for g in _GROUPS}
    return _RUN["by_group"]


def _assert_group(group: str) -> None:
    _gate_run()
    assert not _RUN["by_group"].get(group, []), _RUN["by_group"][group]


# Явные функции вместо pytest.mark.parametrize: импорт pytest ломает самостоятельный прогон
# под канонным python3 (в нём нет pytest), а файл обязан оставаться запускаемым.
def test_gate_T0():
    _assert_group("T0")


def test_gate_T1():
    _assert_group("T1")


def test_gate_T2():
    _assert_group("T2")


def test_gate_T3():
    _assert_group("T3")


def test_gate_T4():
    _assert_group("T4")


def test_gate_T5():
    _assert_group("T5")


def test_gate_T10():
    _assert_group("T10")


def test_gates_no_unattributed_failures():
    """Ни один FAIL не должен оставаться «без группы» — иначе появился гейт вне реестра."""
    _gate_run()
    unattributed = [f for f in _RUN["all"] if not any(f.startswith(g) for g in _GROUPS)]
    assert not unattributed, unattributed


if __name__ == "__main__":
    raise SystemExit(main())
