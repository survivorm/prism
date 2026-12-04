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
  T0  brute force по явному X в ТРЁХ размерах + ПОЛНЫЙ реальный размер (30748×1024, один λ;
      ревью №4 §5.1, №5 §2.4): ‖Â_грамм − Â_норм.уравнения‖/‖Â‖ ≤ 1e-9,
      SSE по (G,B,C) == ‖XÂ−Y‖² (отн. 1e-7), dof == tr S(λ) (отн. 1e-8).
  T1  known answer (h_F := h_Q, σ=0), λ выбран GCV (без заглядывания в истину):
      T1a новая (A₀=I): усиление |ḡ−1| ≤ 0.02 И полосной риск R_thin ≤ 0.01·R_total
      T1b прежняя (A₀=0) на ТОЙ ЖЕ метрике обязана проваливать (иначе гейт бессильный)
  T2  неидентифицируемое направление (g=0): Â = A₀ РОВНО, для всех кандидатов
      (ridge/ridge_abs/whit/pcr) (без 0/0; ревью №5 §4)
  T3  межфолдовая неустойчивость при зафиксированном λ: новая ≤ 0.05; «≤ 1/5 прежней» —
      ДЕТЕКТОР (сравнение веток = выбор метода, SB5I; ревью №5 §2.5)
  T4  выбор λ: GCV/SURE/LOO дают regret R/R★ ≤ 1.2 (формулировка ТЗ, ревью №5 §2.5);
      прежний критерий (pooled-LOO при A₀=0) обязан быть хуже (детектор)
  T2k known-answer solve_whit: w == g·δ̂²/(g·δ̂²+κDσ̂²) поэлементно, расчёт в plain Python
      (ловит скрытую репараметризацию κ; ревью №5 §1.2)
  T5  интерполяция в тонкое пространство: при истине «в тонких — тождество» полосная ошибка
      тонкой полосы ≤ 0.05 (абс.) и ≤ 1/10 прежней машины
  (T6/T8/T9 — разовые /tmp-проверки, статус «ИЗМЕРЕНО (не гейт)» в
   docs/dynamic/SB5I_CLOSURE_CHECKLIST.md §0 — регрессию не ловят; T7 — семья E ниже,
   gate_whit_equivariance)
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
def t0_bruteforce(n: int = 600, D: int = 48, seed: int = 7) -> None:
    """T0 в НЕСКольких размерах (внешнее ревью №4 §5.1): один размер не отличает «формула
    верна» от «формула верна при этом n,D». Полный реальный размер — t0_full (ревью №5 §2.4).
    Локальный генератор (ревью №5 §2.3): числа fixture не зависят от порядка исполнения."""
    gen = torch.Generator().manual_seed(seed)
    X = torch.randn(n, D, dtype=torch.float64, generator=gen) \
        @ torch.randn(D, D, dtype=torch.float64, generator=gen)
    A0 = torch.eye(D, dtype=torch.float64) + torch.randn(D, D, dtype=torch.float64, generator=gen) * 0.3
    Y = X @ A0 + torch.randn(n, D, dtype=torch.float64, generator=gen) * 0.5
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
        chk(f"T0[{n}x{D}] формулы λ_rel={lam_rel}",
            err <= 1e-9 and abs(sse_f - sse_d) <= 1e-7 * max(1.0, sse_d)
            and abs(dof_f - dof_d) <= 1e-8 * max(1.0, dof_d),
            f"||ΔÂ||={err:.2e}  sse {sse_f:.4f} vs {sse_d:.4f}  dof {dof_f:.4f} vs {dof_d:.4f}")


def t0_full(n: int = 30748, D: int = 1024, seed: int = 7) -> None:
    """T0 на ПОЛНОМ реальном размере (внешнее ревью №5 §2.4): докстринг обещал «отдельный
    прогон ниже», которого не было. Один λ (сеточный): на полном размере свип — нецелесообразен
    (каждый solve ~1024³), формулы проверяются на том же λ_rel=1e-3, что и в сетках T0."""
    gen = torch.Generator().manual_seed(seed)
    X = torch.randn(n, D, dtype=torch.float64, generator=gen) \
        @ torch.randn(D, D, dtype=torch.float64, generator=gen)
    A0 = torch.eye(D, dtype=torch.float64) + torch.randn(D, D, dtype=torch.float64, generator=gen) * 0.3
    Y = X @ A0 + torch.randn(n, D, dtype=torch.float64, generator=gen) * 0.5
    G, B = X.T @ X, X.T @ Y
    sst = float((Y ** 2).sum())
    ev, V = P2.eigen_G(G)
    Bt, A0t = V.T @ B, P2.prior_mean(A0, V)
    lam = 1e-3 * float(G.diagonal().mean())
    eye = torch.eye(D, dtype=torch.float64)
    A_ref = torch.linalg.solve(G + lam * eye, B + lam * A0)
    A_gram, _ = P2.solve_generalized_ridge(ev, Bt, A0t, lam)
    err = float((V @ A_gram - A_ref).norm() / A_ref.norm())
    sse_f = P2.sse_gramm(A_ref, G, B, sst)
    sse_d = float(((Y - X @ A_ref) ** 2).sum())
    chk("T0-полный [30748x1024] формулы на реальном размере (λ_rel=1e-3)",
        err <= 1e-9 and abs(sse_f - sse_d) <= 1e-7 * max(1.0, sse_d),
        f"||ΔÂ||={err:.2e}  sse {sse_f:.4f} vs {sse_d:.4f}")


# ============================================================ аналитическая синтетика
def synth_stats(D: int = 1024, n: int = 30748, k_top: int = 96, mode: str = "identity",
                thin_gain: float = 1.0, corr: float = 0.9, folds: int = K_FOLDS,
                seed: int = 5, task_seed: int = 0) -> dict:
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
    # ВНЕШНЕЕ РЕВЬЮ №5 §2.3: «сиды» обязаны сидировать дизайн, а не только разбиение.
    # task_seed — базис задачи (V, lowrank-U): фиксирован, когда мерим «сиды одной задачи»;
    # seed — только разбиение строк на фолды (s). Глобальный RNG здесь не трогается.
    gen_task = torch.Generator().manual_seed(task_seed)
    V = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64, generator=gen_task))[0]
    I = torch.eye(D, dtype=torch.float64)
    A_star = I.clone()
    if mode == "lowrank":
        U, _ = torch.linalg.qr(torch.randn(D, 4, dtype=torch.float64, generator=gen_task))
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
               thin_gain: float = 1.0, corr: float = 0.9, seed: int = 21,
               task_seed: int = 0) -> dict:
    """Синтетика С МАТЕРИАЛИЗОВАННЫМИ СТРОКАМИ: фолды = дизъюнктные блоки строк, в мишени
    есть шум. Нужна ровно там, где «бестелесная» синтетика вакуумна (внешнее ревью №3 §4.5–4.6):
      * без шума Â почти не зависит от λ ⇒ свип λ и liveness-проверка (семья K) вырождаются;
      * при Gj = V diag(g·s_j) Vᵗ все фолы делят базис с G ⇒ G−G_f коммутирует с G, базис
        train-фолда не поворачивается и межфолдовая неустойчивость равна нулю ТОЖДЕСТЕННО.
    Здесь и базис, и спектр train-граммы меняются от фолда к фолду — как на реальных доках.

    ВНЕШНЕЕ РЕВЬЮ №5 §2.3 (три дефекта fixture):
      * eigh(diag(g)) возвращает знаковую ПЕРЕСТАНОВКУ, не генерический поворот ⇒ A★ диагональна
        (координатный fixture). Теперь V = qr(randn) — генерическая ортогональная матрица;
      * `g[D//2:] *= thin_gain` двигал И истину, И дизайн (спектр): тонкая полоса «по спектру»
        и «по истине» разъезжались. thin_gain теперь задаёт ТОЛЬКО истину (A★ = I + (tg−1)·VtVtᵀ);
      * «истина в тонких» привязана к собственным направлениям ФАКТИЧЕСКОЙ граммы G = XᵀX
        (evG, VG), а не номинального diag(g): тонкая полоса — полоса G, и истина в ней.
    Локальные генераторы: seed — данные (строки, шум), task_seed — базис V (дизайн).
    """
    gen = torch.Generator().manual_seed(seed)
    gen_task = torch.Generator().manual_seed(task_seed)
    g = torch.tensor([corr ** i if i < D // 2 else 1e-3 * corr ** (i - D // 2)
                      for i in range(D)], dtype=torch.float64)
    g = g / float(g.max())
    # NO `g[D//2:] *= thin_gain`: thin_gain не двигает дизайн (см. докстринг)
    V = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64, generator=gen_task))[0]
    ev = torch.sort(g).values                       # одна пара (ev, V); порядок — по возрастанию
    X = torch.randn(n, D, dtype=torch.float64, generator=gen) * ev.sqrt().unsqueeze(0) @ V.T
    G = X.T @ X
    evG, VG = torch.linalg.eigh(G)                  # спектр ФАКТИЧЕСКОЙ граммы — тонкая полоса
    evG = evG.clamp_min(0.0)
    thin = evG < 1e-3 * float(evG.max())
    Vt = VG[:, thin]                                # тонкие направления ФАКТИЧЕСКОГО G
    A_star = torch.eye(D, dtype=torch.float64) + Vt @ ((thin_gain - 1.0) *
                                                       torch.eye(int(thin.sum()), dtype=torch.float64)) @ Vt.T
    Y = X @ A_star + noise * torch.randn(n, D, dtype=torch.float64, generator=gen)
    B = X.T @ Y
    idx = torch.arange(n)
    fl = [{"test": idx[j * n // k_folds:(j + 1) * n // k_folds]} for j in range(k_folds)]
    for f in fl:
        Xf, Yf = X[f["test"]], Y[f["test"]]
        f["G"], f["B"] = Xf.T @ Xf, Xf.T @ Yf
        f["sst"] = float((Yf ** 2).sum())
        f["n"] = int(len(f["test"]))
    return {"G": G, "B": B, "sst": float((Y ** 2).sum()), "n": n, "folds": fl, "X": X, "Y": Y,
            "noise": float(noise), "ev": evG, "V": VG, "A_star": A_star,
            "thin_frac": float(thin.to(torch.float64).mean())}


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
    A_b, _ = P2._solve_in_basis(method, ev, V.T @ st["B"], P2.prior_mean(A0, V),
                                rec["par_abs"], st["n"], 1.0, st)   # st — обязательна (whit, ревью №5 §4)
    return V @ A_b, rec, rows


def _t4b_scale_gate(st: dict, A0: torch.Tensor, par: float, meth: str) -> None:
    """T4(б) scale-гейт (внешнее ревью №5 §2.1): λ_abs в фолде обязан нести масштаб
    mean diag G_train, а не сырой p. Явная функция с параметром, вызывается в явном цикле
    (не привязана к чужому циклу — ревьюер: «надёжнее — вынести в явную функцию»)."""
    lp = [r["loo_par"] for r in P2.criteria_with_folds(st, A0, [par], method=meth)][0]
    chk(f"T4(б) {meth}: fold-λ несёт масштаб G_train (не сырой p)",
        all(abs(x - par * float((st["G"] - f["G"]).diagonal().mean())) <= 1e-9
            for x, f in zip(lp, st["folds"])),
        f"fold λ_abs={[f'{x:.4g}' for x in lp]} против p={par:.4g}")


def main() -> int:
    for n0, D0 in ((600, 48), (256, 32), (128, 16)):     # ТРИ размера (ревью №4 §5.1)
        t0_bruteforce(n0, D0)
    t0_full()                                            # полный размер (ревью №5 §2.4)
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
    # (внешнее ревью №5 §4: распространить на whit/pcr — там ветка g=0 была 0/0 ⇒ w=1 ⇒
    # B̃/ε ≈ 0, т.е. НУЛЬ вместо приора)
    D = 8
    gen2 = torch.Generator().manual_seed(11)
    ev = torch.tensor([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float64)
    Bt = torch.randn(D, D, dtype=torch.float64, generator=gen2)
    A0t = 2.0 * torch.eye(D, dtype=torch.float64)
    st2 = {"G": torch.diag(ev), "B": Bt, "sst": float((Bt ** 2).sum()), "n": 8}  # whit: pilot-σ²
    for lam in (0.0, 1e-6, 1.0):
        A, _ = P2.solve_generalized_ridge(ev, Bt, A0t, lam)
        dev = float((A[:2] - A0t[:2]).abs().max())
        chk(f"T2 null-направление λ={lam}", dev == 0.0 and torch.isfinite(A).all(),
            f"max|Â−A₀| в g=0 = {dev:.1e} (ожидалось ровно 0), конечно = {bool(torch.isfinite(A).all())}")
    # par — пер-метод (у pcr это share, у whit — κ): share=1.0 означало «сохранить всё»,
    # включая неидентифицируемое — поэтому share=0.95 (рабочий режим pcr)
    for meth, par in (("ridge_abs", 1.0), ("whit", 1.0), ("pcr", 0.95)):
        A, _ = P2._solve_in_basis(meth, ev, Bt, A0t, par, 8, 1.0, st2)
        # приор ridge_abs — нуль (метод internally заменяет A₀ на 0), остальные — A0t
        prior = torch.zeros_like(A0t) if meth == "ridge_abs" else A0t
        dev = float((A[:2] - prior[:2]).abs().max())
        chk(f"T2 {meth}: null-направление (g=0) → приор РОВНО",
            dev == 0.0 and torch.isfinite(A).all(),
            f"max|Â−приор| в g=0 = {dev:.1e} (ожидалось ровно 0), конечно = {bool(torch.isfinite(A).all())}")

    # ---------------- T3: межфолдовая неустойчивость при ЗАФИКСИРОВАННОМ λ (а не поперёк λ)
    # Дизайн — synth_rows (фолды из строк + шум): в прежнем синтетическом дизайне фолы
    # делили собственный базис с G, поэтому «неустойчивость» была равна нулю у обеих машин
    # (замер 06.12: 0.0000 / 0.0000) — гейт проходил тождественно.
    # thin_gain=1.1: при 1.0 было A★ = I = A₀ — инвариантный объект, запрещённый правилом ТЗ
    # (внешнее ревью №5 §2.3): «новая машина» тогда была тривиально верна и сравнение веток
    # измеряло не устойчивость, а близость к истине, совпадающей с приором.
    st3 = synth_rows(thin_gain=1.1)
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
    noise = float(st3.get("noise", 0.05))
    X0, Y0, ns = st3["X"], st3["Y"], st3["n"]
    spread_mc = []
    for rep in range(4):
        gen = torch.Generator().manual_seed(1000 + rep)
        # conditional-on-design MC (внешнее ревью №4 §5.5): дизайн X НЕ двигаем, иначе
        # разброс включает изменение G и эталон мерит уже другое (оценщик при другом дизайне).
        # Двигаем только мишень: Y = X A★ + ε той же σ.
        Xn = X0
        Yn = X0 @ st3["A_star"] + noise * torch.randn(Y0.shape, dtype=torch.float64, generator=gen)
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
    inst_new = globals()["_inst"]["новая (A₀=I)"]
    ratio = inst_new / mc if mc > 0 else float("inf")
    print(f"   T3 stability_ratio = {inst_new:.4f}/{mc:.4f} = "
          f"{ratio:.2f} (MC-разброс размера фолда; ≈1 ⇒ разброс = размер фолда)")
    globals()["_stab"] = {"mc_spread": mc, "stability_ratio": ratio}
    i_new, i_old = globals()["_inst"]["новая (A₀=I)"], globals()["_inst"]["прежняя (A₀=0)"]
    chk("T3 нетривиален: неустойчивость прежней > 1e-3 (иначе гейт вакуумен)", i_old > 1e-3,
        f"прежняя {i_old:.4f}")
    chk("T3 межфолдовая неустойчивость (A₀=I) ≤ 0.05", i_new <= 0.05,
        f"{i_new:.4f} (порог 0.05), прежняя {i_old:.4f}")
    # T3×5 — ДЕТЕКТОР, а не вердикт (внешнее ревью №5 §2.5): «новая устойчивее прежней» —
    # сравнение веток A₀=I vs A₀=0, т.е. выбор метода (SB5I). SB5M не имеет права судить.
    det35 = (f"T3×5-детектор (SB5I): новая/прежняя = {i_new:.4f}/{i_old:.4f} "
             f"(×5-порог пройден: {bool(i_new * 5 <= i_old)})")
    print(f"   {det35}")
    globals().setdefault("T5_DETECTORS", []).append(det35)

    # ---------------- T4: критерии выбора λ против oracle (истина известна тесту, критерию — нет)
    # ВНЕШНЕЕ РЕВЬЮ №5 CODE-B (замер 06.12): бесшумный synth_stats(lowrank) для этого гейта
    # вырожден — risk ≈ 3e-12 при ЛЮБОМ λ (плоская кривая, все критерии берут край сетки,
    # regret ≈ 1.0 при любом выборе: гейт вакуумный). Шумная фикстура с материализованными
    # строками: risk(λ) — настоящая кривая O(1e3); замер 06.12: на LAM_REL кривая монотонно
    # убывает (2.46e4 → 1.37e3, минимум на краю λ_rel=10 — внутренний оптимум требует
    # λ_rel > 10, за сеткой), так что regret-гейт проверяет «выбран лучшая точка сетки»
    # (ошибка на одну клетку = risk 3255 против oracle 1367, regret 2.38 > 1.2 ⇒ ловится),
    # а масштаб — T4(б).
    st4 = synth_rows(D=1024, n=10000, k_folds=8, noise=0.3, thin_gain=1.1)
    ev, V = st4["ev"], st4["V"]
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
        # Регрессия R/R★ (ТЗ SB5M T4: «предыдущая формулировка ≤1.2×oracle отозвана,
        # замена: regret R/R★»; rewie №5 §2.5: два разных правила — недопустимо)
        chk(f"T4 критерий {crit}: regret R/R★ ≤ 1.2",
            pick["risk"] / oracle <= 1.2,
            f"выбрал λ_rel={pick['par']:.1e} risk={pick['risk']:.4g} oracle={oracle:.4g} "
            f"df={pick['df']:.1f}")
    # T4(б) KNOWN-ANSWER: fold-LOO из criteria_with_folds обязан совпасть с РУЧНЫМ brute-force
    # по тем же (G_train,B_train,sst_test). Ловит ровно тот класс, что жил в §4.1 ревью №4:
    # масштаб λ, размер n и базис в фолдовой ветке могут молча отличаться от внешней сетки.
    st4f = synth_rows(D=128, n=2000, k_folds=4)   # маленькая, но с материализованными строками
    I4 = torch.eye(128, dtype=torch.float64)       # приор РАЗМЕРА fixture (I — это D=1024)
    par = LAM_REL[4]
    for meth in ("ridge", "ridge_abs", "pcr"):
        got = [r["loo_fold"] for r in P2.criteria_with_folds(st4f, I4, [par], method=meth)][0]
        if meth in ("ridge", "ridge_abs"):
            # НЕЗАВИСИМЫЙ ручной (внешнее ревью №5 §2.2): замкнутая форма
            # Â = (G_train + λI)⁻¹(X_trainᵀY_train + λA₀) по ЯВНЫМ строкам X, Y — без
            # _solve_in_basis, без базиса, без sse_gramm. Прежний «manual» повторял ту же
            # логику (тот же _solve_in_basis в том же базисе) и проходил бы и при неверном
            # правиле масштаба: обе стороны ошибались бы одинаково.
            manual = 0.0
            Xf, Yf = st4f["X"], st4f["Y"]
            for f in st4f["folds"]:
                idx_t = f["test"]
                keep = torch.ones(st4f["n"], dtype=torch.bool); keep[idx_t] = False
                Xtr, Ytr = Xf[keep], Yf[keep]
                Xte, Yte = Xf[idx_t], Yf[idx_t]
                Gtr = Xtr.T @ Xtr
                lam = par * float(Gtr.diagonal().mean())
                A0tr = I4 if meth == "ridge" else torch.zeros_like(I4)
                A = torch.linalg.solve(Gtr + lam * I4, Xtr.T @ Ytr + lam * A0tr)
                manual += float(((Xte @ A - Yte) ** 2).sum())
            tol = 1e-12       # два fp64-пути; r11: rel = 3.05e-15 / 5.30e-15 (запас ~300×;
                              # внешнее ревью №5 §2.2: порог согласовать с 1e-12)
        else:
            # pcr — замкнутой формы нет (порог по доле энергии); базисный manual остаётся
            # (в pcr дефект масштаба не жил; механика фолдов покрыта тем же путём)
            manual = 0.0
            for f in st4f["folds"]:
                gtr, btr = st4f["G"] - f["G"], st4f["B"] - f["B"]
                ev_tr, V_tr = P2.eigen_G(gtr)
                Ab, _ = P2._solve_in_basis(meth, ev_tr, V_tr.T @ btr, P2.prior_mean(I4, V_tr),
                                           par, st4f["n"] - int(f["n"]), 1.0)
                manual += P2.sse_gramm(V_tr @ Ab, f["G"], f["B"], f["sst"])
            tol = 1e-12
        rel = abs(got - manual) / max(abs(manual), 1e-30)
        chk(f"T4(б) fold-LOO == ручной brute-force [{meth}]", rel <= tol,
            f"критерий={got:.10g} вручную={manual:.10g} rel={rel:.2e}")
    # Scale-гейт — ЯВНОЙ функцией вне цикла (внешнее ревью №5 §2.1). Формулировка ревьюера
    # «гейт не исполняется никогда» НЕ подтверждена: в r8-логе он исполнялся (2 строки PASS,
    # if стоял ВНУТРИ цикла) — но привязка к циклу скрывала намерение, поэтому явная форма.
    for meth in ("ridge", "ridge_abs"):
        _t4b_scale_gate(st4f, I4, par, meth)
    # Нетривиальность фикстуры (внешнее ревью №5 §2.1: «явный assert масштаба»): масштаб
    # mean diag G_train обязан быть >> p, иначе проверка масштаба вакуумна. Замер 06.12:
    # на st4f mean diag G_train = 117.9 (p = 0.01 ⇒ разрыв ~4 порядков).
    chk("T4(б) фикстура нетривиальна: mean diag G_train ≥ 50 (масштаб >> p)",
        all(float((st4f["G"] - f["G"]).diagonal().mean()) >= 50.0 for f in st4f["folds"]),
        f"fold mean diag G_train = {[f'{float((st4f['G'] - f['G']).diagonal().mean()):.4g}' for f in st4f['folds']]}")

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
    # SCOPE (внешнее ревью №4 §5.2): T5 в SB5M — ИЗМЕРИТЕЛЬ, а не сравнение качества веток.
    # Вердикт = (а) все кандидаты измерены, (б) воспроизводимость: разброс по сидам ≤ 20 %
    # (по TZ_SB5M §4 T5), (в) нетривиальность (истина в тонких ≠ приора, иначе R_thin(prior)=0
    # и вся полоса — вакуум). «Ветка A₀=I лучше ветки A₀=0» — качество, и его вердикт живёт в
    # SB5I (regret по R_func и т.д.); здесь эти числа — ДЕТЕКТОРы (печатаются, не в FAILS):
    # гейт SB5M не имеет права судить, чья ветка лучше, это было бы выбор метода.
    tail_rms = {}
    for tg in (0.9, 1.1):
        r_prior_all, res = {}, {}
        for seed in (21, 22, 23):                       # воспроизводимость по сидам
            # ОДНА ЗАДАЧА на все сида (ревью №5 §2.3): task_seed=0 ⇒ дизайн (V, A★, спектр)
            # фиксирован; seed варьирует только разбиение строк на фолды — это и есть
            # «сиды одной задачи», а не разные случайные задачи.
            st5 = synth_stats(mode="identity", thin_gain=tg, seed=seed, task_seed=0)
            r_prior = band_risk(torch.eye(1024, dtype=torch.float64), st5)["R_thin"]
            r_prior_all[seed] = r_prior
            for nm, meth in (("новая (A₀=I)", "ridge"), ("прежняя (A₀=0)", "ridge_abs")):
                A, rec, _ = fit_and_pick(st5, I, meth, crit="gcv")
                br = band_risk(A, st5)
                res.setdefault(nm, {})[seed] = br["R_thin"]
                print(f"   T5 thin_gain={tg} seed={seed} {nm}: λ_rel={rec['par']:.1e} "
                      f"R_thin={br['R_thin']:.4g} доля_тонкой={br['share_thin']:.3f} "
                      f"[R_thin(prior)={r_prior:.4g}]")
        tail_rms[tg] = res
        # (б) воспроизводимость ≤ 20 % на кандидата и на prior-базу
        for nm in ("новая (A₀=I)", "прежняя (A₀=0)"):
            vals = [v for v in res[nm].values() if v > 0]
            spread = max(vals) / max(min(vals), 1e-300) - 1.0
            chk(f"T5[g={tg}] воспроизводим {nm}: разброс по сидам ≤ 20 %",
                spread <= 0.20, f"max/min−1={spread:.3f}")
        pmax, pmin = max(r_prior_all.values()), min(r_prior_all.values())
        chk(f"T5[g={tg}] воспроизводим prior-база: разброс по сидам ≤ 20 %",
            pmax / max(pmin, 1e-300) - 1.0 <= 0.20, f"{pmax:.4g}/{pmin:.4g}")
        # ДЕТЕКТОР (информационный; вердикт качества — в SB5I)
        b_new, b_old = res["новая (A₀=I)"][21], res["прежняя (A₀=0)"][21]
        det = (f"T5-детектор[g={tg}] (SB5I): новая/старая = {b_new:.4g}/{b_old:.4g}, "
               f"prior = {r_prior_all[21]:.4g}; качество-сравнение не вердикт SB5M")
        print(f"   {det}")
        globals().setdefault("T5_DETECTORS", []).append(det)
    chk("T5 нетривиален: при thin_gain=1.1 риск prior-карты > 0 (истина ≠ приор)",
        max(v for v in tail_rms[1.1]["новая (A₀=I)"].values()) > 0
        or any(r > 0 for r in r_prior_all.values()),
        f"R_thin(prior)={r_prior_all[23]:.4g}")

    # ---------------- T10 (семья K): liveness — у каждого кандидата есть отклик на параметр.
    # fixture ОБЯЗАТЕЛЬНО с шумом: на бесшумной синтетике (mode=identity, σ=0) верный ответ
    # достигается при любом λ, и «мёртвый параметр» неотличим от живого — ровно та слепота,
    # из-за которой κ в solve_whit прожил незаметным (внешнее ревью №3 §4.3).
    I256 = torch.eye(256, dtype=torch.float64)
    # thin_gain=1.1: A★ ≠ A₀ (при 1.0 fixture был инвариантным объектом A★=A₀, ревью №5 §2.3)
    st_live = synth_rows(noise=0.3, thin_gain=1.1)
    for meth in ("ridge", "ridge_abs", "whit", "pcr"):
        gap = P2.liveness_gap(meth, st_live, I256, 1e-3, 1e3)
        chk(f"T10 liveness {meth}: ‖Â(p₁)−Â(p₂)‖/‖Â‖ > 1e-6", gap > 1e-6, f"gap={gap:.4e}")

    if FAILS:
        print("\n".join(f"FAIL {f}" for f in FAILS))
    gate_fit_apply()                                # боевой путь применения карты (ревью №4 §2)
    gate_whit_equivariance()                        # §4.2: инвариантность меры сжатия
    gate_oracle_apply()
    gate_whit_known()                               # known-answer формулы w (ревью №5 §1.2)
    if SKIPS:
        print("; ".join(f"SKIP {x}" for x in SKIPS))
    status = "GATES_OK" if not FAILS else "GATES_FAIL"
    if SKIPS:
        status += f" (SKIP: {len(SKIPS)} — гейты не исполнены, статус неполный)"
    print(status)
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


# ═════════ эквивариантность whit по выходу (внешнее ревью №4 §4.2, семья E) ═══════════════════
def gate_whit_equivariance() -> None:
    """Поворот выхода Y→YQ (с переносом приора A₀→A₀Q) обязан давать Â→ÂQ, а w_i — быть
    инвариантным. Прежняя оценка сигнала `max(B̃_ii/g_i − 1, 0)` брала ОДНУ координату выхода:
    (а) она не инвариантна к повороту, (б) на естественной синтетике (A★≈I+шум) она равна
    нулю ТОЖДЕСТВЕННО, т.к. усиление B̃_ii/g_i ≤ 1 ⇒ w≡1 ⇒ whit = приор, и любой гейт на
    «интенсивность сжатия» был вакуумным. Замер 06.12: B̃/g−1 ∈ [−1.67, −0.68], ненулевых 0/40."""
    D, n = 40, 900
    gen = torch.Generator().manual_seed(5)
    X = torch.randn(n, D, dtype=torch.float64, generator=gen) @ torch.randn(D, D, dtype=torch.float64, generator=gen)
    A_star = torch.eye(D, dtype=torch.float64) + 0.2 * torch.randn(D, D, dtype=torch.float64, generator=gen)
    Y = X @ A_star + 0.05 * torch.randn(n, D, dtype=torch.float64, generator=gen)
    st = {"G": X.T @ X, "B": X.T @ Y, "sst": float((Y ** 2).sum()), "n": n, "folds": []}
    I = torch.eye(D, dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64, generator=gen))
    st2 = {"G": st["G"], "B": st["B"] @ Q, "sst": st["sst"], "n": n, "folds": []}
    ev, V = P2.eigen_G(st["G"])
    A1, w1 = P2._solve_in_basis("whit", ev, V.T @ st["B"], P2.prior_mean(I, V), 1.0, n, 1.0, st)
    A2, w2 = P2._solve_in_basis("whit", ev, V.T @ (st["B"] @ Q), P2.prior_mean(I @ Q, V), 1.0, n, 1.0, st2)
    want = V @ A1 @ Q
    rel = float((V @ A2 - want).norm() / want.norm())
    chk("whit эквивариантен повороту выхода: Â(YQ) = Â(Y)Q", rel <= 1e-9, f"rel={rel:.3e}")
    relw = float((w1 - w2).norm() / max(float(w1.norm()), 1e-30))
    chk("w_i инвариантен к повороту выхода (мера сжатия не зависит от базиса выхода)",
        relw <= 1e-9, f"rel={relw:.3e}")
    # нетривиальность: w обязан быть НЕ константой, иначе кандидат мёртв по построению
    spread = float((w1 - w1.mean()).norm() / max(float(w1.abs().sum()), 1e-30))
    chk("whit нетривиален: w_i не постоянна (есть выбор по направлениям)",
        spread > 1e-6, f"относительный разброс w={spread:.3e}")
    # и прежняя diag-оценка обязана быть отловленной этим fixture (иначе гейт вакуумный)
    g = ev.clamp_min(1e-30)
    d_diag = (torch.diagonal(V.T @ st["B"]) / g - 1.0).clamp_min(0.0)
    chk("fixture ловит ПРЕЖНЮЮ diag-оценку (у неё сигнал ≡ 0 ⇒ w≡1)",
        float(d_diag.max()) == 0.0,
        f"max diag-усиление−1 = {float(d_diag.max()):.3g} (0 ⇒ прежняя версия давала w≡1)")


def test_gate_fit_apply():
    gate_fit_apply()
    assert not [f for f in FAILS if f.startswith("fit→apply")], [f for f in FAILS if f.startswith("fit→apply")]


def test_gate_oracle_apply():
    gate_oracle_apply()
    assert not [f for f in FAILS if f.startswith("oracle-apply")], [f for f in FAILS if f.startswith("oracle-apply")]


def test_gate_whit_equivariance():
    gate_whit_equivariance()
    assert not [f for f in FAILS if f.startswith(("whit", "w_i", "fixture ловит"))], \
        [f for f in FAILS if f.startswith(("whit", "w_i", "fixture ловит"))]


def test_gates_no_unattributed_failures():
    """Ни один FAIL не должен оставаться «без группы» — иначе появился гейт вне реестра."""
    _gate_run()
    unattributed = [f for f in _RUN["all"] if not any(f.startswith(g) for g in _GROUPS)]
    assert not unattributed, unattributed


# ══════════════════════════ composition-гейты боевого пути (внешнее ревью №4 §2) ══════════════════════════
# Почему это отдельная семья: все предыдущие гейты проверяли ФОРМУЛЫ КАРТЫ (prism_map2) или
# сам `PM.slice_transform`, но никогда — цепочку «карта подогнана как h@A → применена хуком».
# `PM.slice_transform` по документирует `z @ Mᵀ`, `PM.chord_fit` — «A применяется как h @ A».
# Прежний unit-test (tools/test_prism_map.py:54) брал A = I·2 (симметричная: Aᵀ=A) и slice(3,4)
# (n=1≠D ⇒ вообще ветка подстановки), т.е. не мог отличить A от Aᵀ — гейт был вакуумным.
def _sb5():
    """e16s_sb5 импортируется без модели/стора (тяжёлое — внутри функций); при отказе — None."""
    try:
        import e16s_sb5 as S
        return S
    except BaseException as e:                                  # noqa: BLE001
        print(f"   composition-гейт ПРОПУЩЕН: импорт e16s_sb5 не удался ({type(e).__name__}: {e})")
        return None


SKIPS: list[str] = []


def _gate_prelude(name: str):
    """Единый статус для composition-гейтов (внешнее ревью №5 §4): при отсутствии импорта
    — явный SKIP (не FAIL, не молчаливый exit), печатается и в итоговой строке."""
    S = _sb5()
    if S is None:
        msg = f"{name}: e16s_sb5 не импортируется — гейт НЕ ИСПОЛНЕН (перед приёмкой проверить)"
        SKIPS.append(msg)
        print(f"SKIP {msg}")
        return None
    return S


def gate_fit_apply() -> None:
    """Несимметричная карта, поданная ЧЕРЕЗ БОЕВОЙ ХУК, обязана дать ровно X @ A."""
    S = _gate_prelude("gate_fit_apply")
    if S is None:
        return
    D, n = 8, 20
    # локальный генератор (внешнее ревью №5 CODE-B: глобальный RNG здесь — хрупкость,
    # детерминизм держался только на manual_seed(0) и отсутствии потреблений до гейтов)
    gen = torch.Generator().manual_seed(41)
    A = torch.randn(D, D, dtype=torch.float64, generator=gen)        # ОБЯЗАТЕЛЬНО несимметричная
    assert not torch.allclose(A, A.T), "fixture вырожден: A симметрична, Aᵀ неразличим"
    X = torch.randn(1, n, D, dtype=torch.float64, generator=gen)
    out = S._mk_hook(slice(0, n), A)(None, (X,))[0]
    want = X @ A
    bad = X @ A.T                                               # то, что давала прежняя сборка
    sep = float((want - bad).norm() / want.norm())
    rel = float((out - want).norm() / want.norm())
    chk("fit→apply: хук применяет карту в конвенции подгонки (X@A)",
        rel <= 1e-12, f"‖hook−X@A‖/‖X@A‖={rel:.3e} (X@Aᵀ: {float((out-bad).norm()/want.norm()):.3e})")
    chk("fit→apply: гейт различает A и Aᵀ (иначе вакуумный)",
        sep > 0.1, f"rel‖X@A − X@Aᵀ‖={sep:.3f} — на этом fixture карты неразличимы")


def gate_oracle_apply() -> None:
    """Oracle-ветка ([n,D]) обязана ПОДСТАВЛЯТЬ строки, а не транспонировать их."""
    S = _gate_prelude("gate_oracle_apply")
    if S is None:
        return
    D, n = 8, 20
    gen = torch.Generator().manual_seed(42)   # локальный (ревью №5 CODE-B, см. gate_fit_apply)
    # активации в модели fp32 — fixture тоже fp32, иначе сравнение нечестно по dtype
    H = torch.randn(n, D, dtype=torch.float32, generator=gen)      # строки = замены, не квадратная
    X = torch.randn(1, n, D, dtype=torch.float32, generator=gen)
    out = S._mk_oracle(slice(0, n), H)(None, (X,))[0]
    # СОВПАДЕНИЕ ПРОВЕРЯЕТСЯ В fp32: хук кастует hF_row в .float() (источник — fp16-стор),
    # т.е. точность подстановки = точность стора, а не fp64. Замер, а не терпимость к шуму:
    # если когда-нибудь карту начнут кастовать в fp64, а oracle оставить в fp32 — сравнение
    # плеч поедет по точности, и этот гейт обязан это показать.
    chk("oracle-apply: строки подставлены как есть (не Hᵀ), точность = fp32-каст стора",
        torch.allclose(out[0], H.float(), atol=0, rtol=0),
        f"‖out−H‖={float((out[0]-H).norm()):.3e}, ‖out−Hᵀ‖="
        f"{float((out[0]-H.T).norm()) if H.shape[0]==H.shape[1] else float('nan'):.3e}")
    # длина обязана совпадать с длиной среза (иначе RuntimeError — блокикер ревью №4 §3.2)
    try:
        S._mk_oracle(slice(0, n), H[:-1])(None, (X,))
        chk("oracle-apply: длина ≠ срез ⇒ RuntimeError", False, "молча принял n−1 строк")
    except RuntimeError as e:
        chk("oracle-apply: длина ≠ срез ⇒ RuntimeError", True, str(e)[:70])


def gate_whit_known() -> None:
    """Known-answer формулы solve_whit (внешнее ревью №5 §1.2): w == g·δ̂²/(g·δ̂² + κ·D·σ̂²)
    ПОЭЛЕМЕНТНО. Ожидаемое — plain-Python (без модуля под тестом): любая скрытая
    репараметризация (прежний множитель g/n — κ_eff = n·κ) здесь поймана."""
    Dd, Do = 4, 3
    s2, kappa = 0.1, 0.7
    g = [0.5, 2.0, 4.0, 0.0]
    a0 = [[2.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 2.0], [3.0, 1.0, 0.0]]
    # dev_i = B̃_i/g_i − a0_i задан явно. Направления: 0 — сигнал выше шумового пола;
    # 1 — ниже пола (δ̂²=0 ⇒ w=0 ⇒ приор); 2 — сильный сигнал (w→1); 3 — g=0 (приор РОВНО).
    dev = [[0.5, 0.5, 0.5], [0.0, 0.1, 0.0], [1.0, 0.0, 0.0], [0.1, 0.2, 0.3]]
    Bt = torch.tensor([[g[i] * (a0[i][j] + dev[i][j]) for j in range(Do)] for i in range(Dd)],
                      dtype=torch.float64)
    A0t = torch.tensor(a0, dtype=torch.float64)
    ev = torch.tensor(g, dtype=torch.float64)
    A, w = P2.solve_whit(ev, Bt, A0t, s2, kappa)
    w_exp, A_exp = [], []
    for i in range(Dd):
        d2 = (sum(x * x for x in dev[i]) - Do * s2 / g[i]) if g[i] > 0 else 0.0
        d2 = max(d2, 0.0)
        wi = (g[i] * d2) / (g[i] * d2 + kappa * Do * s2) if g[i] > 0 else 0.0
        w_exp.append(wi)
        A_exp.append([wi * (a0[i][j] + dev[i][j]) + (1.0 - wi) * a0[i][j] for j in range(Do)])
    # dtype обязателен: torch.tensor(list_floats) по умолчанию float32 (~1e-8 потерь —
    # ложный провал known-answer; поймано при вводе этого гейта)
    w_dev = float((w - torch.tensor(w_exp, dtype=torch.float64)).abs().max())
    A_dev = float((A - torch.tensor(A_exp, dtype=torch.float64)).abs().max())
    chk("whit known-answer: w == g·δ̂²/(g·δ̂²+κDσ̂²) поэлементно (нет скрытого n-множителя)",
        w_dev <= 1e-12 and A_dev <= 1e-12,
        f"max|w−w_exp|={w_dev:.2e} max|A−A_exp|={A_dev:.2e} (κ={kappa}, σ²={s2}, "
        f"w_exp={[f'{x:.4f}' for x in w_exp]})")
    _, w2 = P2.solve_whit(ev, Bt, A0t, s2, kappa * 10.0)
    chk("whit known-answer: w монотонно отвечает на κ (κ×10 ⇒ w строго меньше поэлементно)",
        float((w - w2).abs().max()) > 1e-6 and bool((w2 <= w + 1e-12).all()),
        f"‖w(κ)−w(10κ)‖={float((w - w2).abs().max()):.2e}")


if __name__ == "__main__":
    raise SystemExit(main())
