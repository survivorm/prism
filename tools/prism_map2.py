#!/usr/bin/env python
"""prism_map2 — каноническая матана оценки переноса Q→F при вырожденной Gram-матрице.

ЗАЧЕМ (протокол само-аудита, прецедент 05.12). В prism_map стоял штраф ‖A‖², т.е.
обобщённый Тихонов с приор-средним A₀ = 0. На задаче с ИЗВЕСТНЫМ ответом (h_F := h_Q ⇒
верная карта ровно A = I) это давало потерю усиления 10–23% и отклонение от истины
0.22–0.40 при D=1024, а межфолдовая неустойчивость 0.22–0.46 воспроизводилась НА БОССШУМНОЙ
задаче ⇒ «неустойчивость данных» была артефактом регуляризатора. Гейты этого файла
(known-answer-тесты) обязаны были поймать это до прогона — они и есть проваленные сегодня
проверки, обращённые в гейты.

МЕТОДЫ — стандартные, из литературы, ничего не изобретаем:
  (1) обобщённый Тихонов с нетривиальным приор-средним
        Â(λ) = argmin ‖XA − Y‖² + λ‖A − A₀‖²  =  (G+λI)⁻¹(B+λA₀)
      — каноническая форма (Tikhonov;/generalized Tikhonov, см. Engl-Hanke-Neubauer
      1996; A₀=0 даёт обычный ridge, A₀=I — «не трогать» как априорную догадку).
  (2) спектральные методы: усечение по собственным числам G (principal components
      regression, Massy 1965; Frank & Kalal 1993) и эмпирико-байесовское сжатие
      w_i = g_i/(g_i+τ) (James-Stein 1961; Oman 1984 — EB-интерпретация ridge;
      Hoerl-Kennard 1970).
  (3) выбор λ: GCV (Golub-Heath-Wahba 1979), SURE/mallows-type (Li 1986),
      effective dof = tr S(λ) (Hastie-Tibshirani-Friedman 2009, §3.4).
  (4) оценность: при ранге G < D оценима только часть на range(G); недостающее
      заполняется приором осознанно (Searle 1971, estimability).

ВСЁ считается по достаточным статистикам G=Σhhᵗ, B=Σh hᵗ', C=Σh'h', не касаясь X, —
иными словами ни одна формула здесь не требует материализовать дизайн-матрицу.
Формулы риска сверены с брутфорсом по X в test_prism_map2.py (GATES_OK).
"""
from __future__ import annotations

import torch

D_DEFAULT = 1024
_EPS = 1e-30


# ---------------------------------------------------------------- статистика
def suff_stats(h_q: torch.Tensor, h_f: torch.Tensor,
               folds: list[dict] | None = None) -> dict:
    r"""Достаточные статистики G=XᵗX, B=XᵗY, sst=‖Y‖²_F (fp64) + per-fold для fold-LOO/GCV.

    sst — СКАЛЯР tr(YᵗY) = Σᵢ‖yᵢ‖², а не матрица YᵗY. Причина (прецедент 05.12): Риск
    формуле нужно tr C; первый вариант хранил матрицу C и звал `.sum()` — получил сумму
    ВСЕХ элементов YᵗY (=‖Σᵢyᵢ‖²), т.е. неверный риск на величину всех недиагоналей.
    Скаляр в API делает такую ошибку невозможной.

    folds: [{"test": idx}]; gramмы фолда = Σ по его строкам, «train» = total − fold
    (как в prism_map.chord_fit).
    """
    hq = h_q.double()
    hf = h_f.double()
    G = hq.T @ hq
    B = hq.T @ hf
    out = {"G": G, "B": B, "sst": float((hf ** 2).sum()), "n": int(hq.shape[0]), "folds": []}
    if folds is not None:
        for f in folds:
            te = f["test"]
            gq, gf = hq[te], hf[te]
            out["folds"].append({"G": gq.T @ gq, "B": gq.T @ gf,
                                 "sst": float((gf ** 2).sum()), "n": int(gq.shape[0])})
    return out


# ---------------------------------------------------------------- спектр G
def eigen_G(G: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Собственные числа/векторы симметричной G по возрастанию (fp64)."""
    gs = G + G.T
    gs = gs / 2.0
    val, V = torch.linalg.eigh(gs)
    return val.clamp_min(0.0), V


def prior_mean(A0: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    r"""Приор-среднее в базисе G: Ã₀ = Vᵗ A₀ (ПОВОРОТ ОДНОСТОРОННИЙ).

    Разбор на пальцах (и это была моя ошибка, пойманная гейтом T0 до прогонов): карта
    действует как h ↦ hA, т.е. базис меняется только по ВХОДУ (столбцам). Из нормальных
    уравнений (G+λI)A = B+λA₀, домножая слева на Vᵗ:
        (diag(g)+λI)·(VᵗA) = VᵗB + λ·(VᵗA₀)   ⇒   Ã = VᵗA,  B̃ = VᵗB,  Ã₀ = VᵗA₀,
    и обратно A = ṼÃ (V·Ã), поскольку VᵗV=I. Поворот VᵗA₀V («с двух сторон») был неверен:
    он доворачивает выходное пространство, которого в задаче нет. Отсюда же
    R(Â)=tr[(Â−A★)ᵗG(Â−A★)] = Σ_i g_i‖(Vᵗ(Â−A★))_i‖² — односторонне же."""
    return V.T @ A0


# ---------------------------------------------------------------- оценки
def solve_generalized_ridge(ev: torch.Tensor, Bt: torch.Tensor, a0t: torch.Tensor,
                            lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Обобщённый Тихонов с приор-средним A₀ (в собственном базисе G).

    Задача:   Â = argmin_A ‖XA − Y‖² + λ‖A − A₀‖²,
    решение:  Â = (G + λI)⁻¹ (B + λA₀).                       (Engl–Hanke–Neubauer 1996,
    §4; Tikhonov 1963). A₀=0 — обычный ridge (Hoerl–Kennard 1970), A₀=I — «ничего не менять"
    как априорная догадка; λ→∞ даёт Â=A₀, λ→0 даёт МНК на range(G).

    В базисе G (G̃=diag(g), Ã=VᵗÂ, B̃=VᵗB, Ã₀=VᵗA₀ — односторонний поворот, см. prior_mean)
    задача распадается на D независимых
    скалярных оценок — это и есть «интерполяция по направлениям рельефа":
        Ã_i = (B̃_i + λ·Ã₀_i) / (g_i + λ) = w_i·B̃_i/g_i + (1−w_i)·Ã₀_i   (односторонний
                поворот: Ã = VᵗÂ, Ã₀ = VᵗA₀, B̃ = VᵗB — тогда g_i·Ã_i = B̃_i + λÃ₀_i ровно;
                вариант с g_i·B̃_i в числителе НЕ является решением поставленной задачи),
        w_i = g_i/(g_i+λ) ∈ [0,1]   — «доля данных» в i-м направлении.
    При g_i=0 решение обязано быть РОВНО Ã₀_i — неидентифицируемое направление отдаётся
    приору осознанно (Searle 1971: за пределами range(G) нет ни одной оценной линейной
    функции; Moore–Penrose + приор = канон). Форма w·B̃/g при g→0 даёт 0/0 — поэтому в коде
    явная ветка `seen`; «две эквивалентные формы» (с g·B̃ в числителе) не эквивалентны — это
    ловит known-answer T0/T2, а не докстринг (внешнее ревью №5 §4).

    Возврат: (Ã [D,D] в базисе G, w [D]). ОБРАТНЫЙ ПЕРЕХОД: Â = V·Ã (НЕ Ã·V и НЕ Ã·Vᵗ):
    из Ã = VᵗÂ и VᵗV = I следует Â = VÃ. (В test_prism_map2.py стояло Â = Ã·V с комментарием
    «НЕ Vᵗ» — это третья форма, не равная ни одной правильной; на генерической карте
    рассогласование ~1e5 относительно эталона. Внешнее ревью №3 §4.1.)
    """
    g = ev.clamp_min(0.0)
    if lam > 0:
        denom = g + lam
        # Ã_i = (B̃_i + λÃ₀_i)/(g_i+λ). ЗДЕСЬ БЫЛА ОШИБКА: числитель (g_i·B̃_i + λÃ₀_i) —
        # «две эквивалентные формы» из докстринга не эквивалентны. Проверка известным
        # ответом (B=G, A₀=I ⇒ Â=I ровно): неверная форма даёт ‖Â−I‖/√D = 141, верная — 0.
        # При g_i = 0 направление НЕ идентифицируемо и обязано быть равноприорным РОВНО
        # (не «≈»: (B̃+λÃ₀)/(0+λ) = Ã₀ + B̃/λ ≠ Ã₀ при B̃≠0, т.е. формула верна, но
        # 0·Ã₀ + 1·Ã₀ — единственная форма, дающая побитовую точность. Гейт T2.)
        seen = g > 0
        d_safe = torch.where(seen, denom, torch.ones_like(denom))
        cont = (Bt + lam * a0t) / d_safe.unsqueeze(1)
        A = torch.where(seen.unsqueeze(1), cont, a0t)
        w = g / denom
    else:
        # λ=0: МНК там, где направление видно, приор — где g=0 (псевдо-решение)
        seen = g > 0
        denom = torch.where(seen, g, torch.ones_like(g))
        A = torch.where(seen.unsqueeze(1), Bt / denom.unsqueeze(1), a0t)
        w = seen.to(g.dtype)
    return A, w


def solve_whit(ev: torch.Tensor, Bt: torch.Tensor, a0t: torch.Tensor,
               s2: float, kappa: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Винеровское/эмпирико-байесовское сжатие по направлениям (интерполяция в тонкое
    пространство ЯВНО управляется одним числом κ). КОНВЕНЦИЯ σ̂² (единая, внешнее ревью №5
    §3г): σ̂² — на ЭЛЕМЕНТ выхода (D скаляров на направление), δ̂² — по ДИРЕКЦИИ целиком:
        δ̂_i² = max(‖B̃_i/g_i − Ã₀_i‖² − D·σ̂²/g_i, 0)      (энергия отклонения СТРОКОЙ)
        w_i  = g_i·δ̂_i² / (g_i·δ̂_i² + κ·D·σ̂²),  Ã_i = w_i·B̃_i/g_i + (1−w_i)·Ã₀_i
    (δ̂²/D = ĝ_i — дисперсия на элемент; при κ=1 это post-mean модели
    y_i = u_i + a₀_i + e_i, u_i~N(0,ĝ_i I_D), e_i~N(0,(σ̂²/g_i)I_D): w_i = g_iĝ_i/(g_iĝ_i+σ̂²).)
    Основа: James–Stein 1961; Oman 1984 (EB-интерпретация ridge); Hoerl–Kennard 1970;
    сводка спектральных методов — Frank–Kalal 1993 / Naes–Isaksson–Kowalski 1990.
    Пределы: σ̂²→0 ⇒ w→1 (весь рельеф из данных); κ→∞ ⇒ w→0 (полное доверие приорy=I).
    g_i=0 — неидентифицируемое направление ⇒ w=0 ⇒ Â_i = Ã₀_i РОВНО (явная ветка `seen`,
    как в ridge; ветка «num=denom=0 ⇒ w=1 ⇒ B̃/ε≈0» давала нуль вместо приора — ревью №5 §4).

    ПОЧЕМУ num = g·δ̂², а не (g/n)·δ̂² (внешнее ревью №5 §1.2): с g_mean = g/n формула
    сворачивается в w = gδ̂²/(gδ̂² + n·κ·Dσ̂²), т.е. κ_eff = n·κ — необъявленная
    репараметризация: точка «κ=1» лежит на κ_code ≈ n⁻¹, и сетка κ=1e-6..1e6 сдвигается
    на n. Чинится одной строкой; known-answer — гейтом в test_prism_map2 (T2).
    ПОЧЕМУ НЕ diag(B̃) (внешнее ревью №4 §4.2): прежняя оценка сигнала была
    `max(B̃_ii/g_i − 1, 0)`, т.е. брала ОДНУ координату выхода. При повороте выхода Y→YR
    диагональ меняется полностью, значит интенсивность сжатия w_i зависела бы от произвольного
    базиса выхода — нарушение эквивариантности (семья E в TZ_E16S_SB5M). Норма строки
    инвариантна: ‖(B̃/g − Ã₀)R‖_row = ‖B̃/g − Ã₀‖_row при ортогональном R.
    Вычитаемое D·σ̂²/g_i — вычитание шума (иначе δ̂² завышено ровно на шумовую энергию).
    """
    g = ev.clamp_min(0.0)
    D = float(Bt.shape[1])
    s2 = max(float(s2), 0.0)
    seen = g > 0                                             # g=0 — неидентифицируемо: приор
    dev = Bt / torch.where(seen, g, torch.ones_like(g)).unsqueeze(1) - a0t
    delta2 = (dev.pow(2).sum(1) - D * s2 / torch.where(seen, g, torch.ones_like(g))).clamp_min(0.0)
    delta2 = torch.where(seen, delta2, torch.zeros_like(delta2))
    num = g * delta2                                         # НЕ (g/n): иначе κ_eff = n·κ
    denom = num + kappa * D * s2
    w = torch.where(seen, num / denom.clamp_min(_EPS), torch.zeros_like(g))
    A = w.unsqueeze(1) * Bt / torch.where(seen, g, torch.ones_like(g)).unsqueeze(1)         + (1.0 - w).unsqueeze(1) * a0t
    return A, w


def liveness_gap(method: str, st: dict, A0: torch.Tensor, par_lo: float, par_hi: float,
                 kappa: float = 1.0) -> float:
    """‖Â(par_lo) − Â(par_hi)‖/‖Â(par_hi)‖: обязан быть > 0 для всякого кандидата, иначе
    «параметр» мёртв и свип по нему — самообман (семья K, внешнее ревью №3 §4.3)."""
    ev, V = eigen_G(st["G"])
    Bt, A0t = V.T @ st["B"], prior_mean(A0, V)
    md = float(st["G"].diagonal().mean())
    scale = md if method in ("ridge", "ridge_abs") else 1.0
    a_lo, _ = _solve_in_basis(method, ev, Bt, A0t, par_lo * scale, st["n"], kappa, st)
    a_hi, _ = _solve_in_basis(method, ev, Bt, A0t, par_hi * scale, st["n"], kappa, st)
    na = float((V @ a_hi).norm())
    return float((V @ (a_lo - a_hi)).norm()) / na if na > 0 else 0.0


def solve_pcr(ev: torch.Tensor, Bt: torch.Tensor, a0t: torch.Tensor, share: float = 0.95,
              lam: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Спектральное усечение (principal components regression, Massy 1965; Young 1969;
    сводка Frank–Kalal 1993): направления, не входящие в накопленную долю энергии `share`,
    отдаются приорy. w_i ∈ {0,1} — жёсткая версия той же интерполяции, что у solve_whit.
    Отличие от Тихонова: обнуляет целиком, а не сжимает непрерывно — поэтому используется
    как отдельная ветка сравнения, а не как замена."""
    g = ev.clamp_min(0.0)
    seen = g > 0   # g=0 — неидентифицируемо ⇒ приор РОВНО, при ЛЮБОМ share (внешнее ревью
    # №5 §4: ветка «w·B̃/ε + (1−w)·A₀» при share=1.0 и g=0 давала B̃/1e-30 ~ 1e30 вместо приора
    # — гейт T2(pcr) поймал это)
    tot = float(g.sum())
    if tot <= 0:
        w = torch.zeros_like(g)
    else:
        cum = torch.cumsum(g.flip(0), 0) / tot
        w = torch.flip(cum <= share, [0]).to(g.dtype)
    w = w * seen.to(g.dtype)
    A = w.unsqueeze(1) * (Bt / torch.where(seen, g, torch.ones_like(g)).unsqueeze(1)) + \
        (1.0 - w).unsqueeze(1) * a0t
    return A, w


# ---------------------------------------------------------------- критерии (только G,B,C)
def sse_gramm(A: torch.Tensor, G: torch.Tensor, B: torch.Tensor, sst: float) -> float:
    r"""‖XA − Y‖²_F = tr(YᵗY) − 2⟨A,B⟩ + ⟨A,GA⟩ = sst − 2⟨A,B⟩ + ⟨A,GA⟩.

    Тождество (не приближение): ⟨A,B⟩ = ⟨XA,Y⟩, ⟨A,GA⟩ = ‖XA‖²_F. Позволяет считать любой
    риск по достаточным статистикам, не материализуя X (n~3e4 × D=1024). СВЕРЕНО С ПРЯМЫМ
    вычислением по X — гейт T0 (там же поймал tr-vs-sum дефект: sst обязан быть СКАЛЯРОМ).
    """
    return float(sst) - 2.0 * float((A * B).sum()) + float((A.T * (G @ A).T).sum())


def dof(ev: torch.Tensor, lam: float) -> float:
    """Эффективные степени свободы tr S(λ) = Σ g_i/(g_i+λ) (Hastie–Tibshirani–Friedman 2009,
    §3.4; без них GCV/SURE не определить)."""
    return float((ev / (ev + lam)).sum()) if lam > 0 else float((ev > 0).sum())


def band_profile(ev: torch.Tensor, lam: float, n: int) -> dict:
    """ПРОФИЛЬ РЕЛЬЕФА по направлениям — то, чего в отчёте 05.12 не было (вместо него я
    показал алгебраический ранг G = 1024, тривиальный при n ≫ D, и это вводило в заблуждение).
      eff_rank   = (Σg)²/Σg² — реальная размерность рельефа (на корпусе: 5.6–13.9 при D=1024);
      df_data    = Σ w_i — сколько направлений реально взято из данных при данном λ;
      n_prior_dom = #направлений с w_i < 0.5 — сколько задано приором (интерполяция);
      share_{data,prior} — доля ЭНЕРГИИ (веса g) в этих двух группах.
    Ключевой момент для диагностики: доли энергии и доли НАПРАВЛЕНИЙ различаются на порядки,
    поэтому r² (взвешен энергией) не видит смещения в тонком хвосте."""
    g = ev.clamp_min(0.0)
    w = g / (g + lam) if lam > 0 else (g > 0).to(g.dtype)
    e = g / g.sum().clamp_min(_EPS)
    prior_dom = w < 0.5
    return {"eff_rank": round(float(g.sum() ** 2 / (g ** 2).sum().clamp_min(_EPS)), 2),
            "df_data": round(float(w.sum()), 2),
            "n_prior_dom": int(prior_dom.sum()),
            "share_energy_data": round(float(e[~prior_dom].sum()), 4),
            "share_energy_prior": round(float(e[prior_dom].sum()), 6),
            "w_min": round(float(w.min()), 6), "w_median": round(float(w.median()), 4)}


def criteria_with_folds(st: dict, A0: torch.Tensor, lam_grid: list[float],
                        method: str = "ridge", kappa: float = 1.0) -> list[dict]:
    r"""Критерии выбора λ/κ по достаточным статистикам. Для каждого λ считаются:
      sse_total = ‖XÂ−Y‖² (обучающая невязка — монотонна по λ, выбирать ей НЕЛЬЗЯ),
      gcv  = SSE/(1 − df/n)²                 (Golub–Heath–Wahba 1979),
      sure = SSE − n·σ̂²_p + 2·df·σ̂²_p       (Li 1986: GCV выводится из SURE; σ̂²_p — пилот,
             λ-независимый: ridge при λ_rel=1e-6, тот же пилот, что в whit. Форма
             σ̂²(λ) = SSE(λ)/(n−df(λ)) НЕ классическая: она сворачивается в SSE·df/(n−df) —
             деградированный ранжер, минимизированный на краю сетки (замер 06.12:
             sure/gcv = 0.004…0.06 и → 0 при λ→∞; классическая форма совпадает с GCV/LOO
             в выборе λ на замеренной фиксуре)),
      loo_fold = Σ_фолд SSE(Â_{−фолд}; фолд)  — сгруппированный LOO (фолд = документ),
                 это НЕ одно-строчный LOO, поэтому с GCV совпадать не обязан; сравнение
                 трёх критериев и есть гейт T4.
    Для method='whit' роль «λ» играет κ, для 'pcr' — доля энергии (ср. solve_*).
    """
    ev, V = eigen_G(st["G"])
    Bt = V.T @ st["B"]
    A0t = prior_mean(A0, V)
    n = st["n"]
    out = []
    md = float(st["G"].diagonal().mean())          # масштаб λ_rel → λ_abs (ОДИН на все ветки)
    # пилотный σ̂² для SURE (Li 1986): λ-независимый, ridge при фиксированном λ_rel=1e-6 —
    # тот же пилот, что в _solve_in_basis("whit"). Метод-независимый: σ² — свойство данных.
    A_p, w_p = solve_generalized_ridge(ev, Bt, A0t, 1e-6 * md)
    s2_pilot = sse_gramm(V @ A_p, st["G"], st["B"], st["sst"]) / max(n - float(w_p.sum()), 1.0)
    for p in lam_grid:
        # ВНЕШНЯЯ сетка всегда относительная; масштаб применяется к ЛЮБОЙ ветке. Раньше
        # масштаб стоял только в ветке "ridge" (`... if method == "ridge" else p`), из-за чего
        # ridge_abs получал λ_abs = λ_rel (в ~1e2 раз сильнее штрафа) и «обнаружитель»
        # проваливался из-за параметризации, а не из-за приора (внешнее ревью №3 §4.4).
        par_abs = p * md if method in ("ridge", "ridge_abs") else p
        A_b, w = _solve_in_basis(method, ev, Bt, A0t, par_abs, n, kappa, st)
        A_hat = V @ A_b                                # Â = VÃ (односторонний поворот)
        sse = sse_gramm(A_hat, st["G"], st["B"], st["sst"])
        d = float(w.sum())
        rec = {"method": method, "par": p, "par_abs": par_abs, "lam_abs": par_abs,
               "sse": sse, "df": d,
               "gcv": sse / max((1.0 - d / n) ** 2, 1e-12) if d < n else float("inf"),
               "sure": sse - n * s2_pilot + 2.0 * d * s2_pilot,   # σ̂²_p — пилот (см. выше)
               "w_mean": float(w.mean())}
        if st.get("folds"):
            loo = 0.0
            for f in st["folds"]:
                gtr = st["G"] - f["G"]
                btr = st["B"] - f["B"]
                sst_tr = st["sst"] - f["sst"]      # tr(trainᵗtrain) аддитивен по фолдам
                ev_tr, V_tr = eigen_G(gtr)
                # масштаб λ — ОТНОСИТЕЛЬНЫЙ и в фолде, как во внешней сетке: `p * mean diag
                # G_train`. Раньше условие было `method == "ridge"`, из-за чего ridge_abs в
                # fold-LOO получал λ_abs = p (в ~1e2 раз сильнее штрафа) — тот же дефект, что
                # уже был починен в full-grid, но не здесь (внешнее ревью №4 §4.1). Из-за него
                # «прежняя машина» в T3/T4 проваливалась из-за параметризации, а не из-за приора.
                md_tr = float(gtr.diagonal().mean())
                par_tr = p * md_tr if method in ("ridge", "ridge_abs") else p
                # whit обязан знать РАЗМЕР TRAIN-фолда, а не полного n: df и σ̂² на полном n
                # в фолде завышены (внешнее ревью №4 §4.1)
                n_tr = n - int(f.get("n", 0))
                Ab_tr, _ = _solve_in_basis(method, ev_tr, V_tr.T @ btr, prior_mean(A0, V_tr),
                                           par_tr, n_tr, kappa,
                                           {"G": gtr, "B": btr, "sst": sst_tr, "n": n_tr})
                # карта в исходное пространство (Â = VÃ) и ГРАММА ТОГО ЖЕ фолда:
                # перемешивание базисов train-фолда с граммой test-фолда молча портит LOO
                loo += sse_gramm(V_tr @ Ab_tr, f["G"], f["B"], f["sst"])
            rec["loo_fold"] = loo
            rec["loo_par"] = [p * float((st["G"] - f["G"]).diagonal().mean())
                              if method in ("ridge", "ridge_abs") else p for f in st["folds"]]
        out.append(rec)
    return out


def _solve_in_basis(method: str, ev: torch.Tensor, Bt: torch.Tensor, a0t: torch.Tensor,
                    par: float, n: int, kappa: float = 1.0,
                    st: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if method == "ridge":
        return solve_generalized_ridge(ev, Bt, a0t, par)
    if method == "ridge_abs":          # прежняя машина: приор-среднее = 0 (для гейтов-обнаружитей)
        return solve_generalized_ridge(ev, Bt, torch.zeros_like(a0t), par)
    if method == "whit":
        # σ̂² = SSE_pilot/(D(n−df_pilot)) — пилотный ridge с тем же λ (pilot-схема, а не
        # «энергия B−GA₀»: та есть смесь сигнала и шума и к σ̂² отношения не имеет, ревью №4 §4.2).
        # Без sst честная σ̂² недоступна ⇒ отказ, а не догадка (st=None — легальный только для
        # archived-скриптов, которым нужен прежний diag-вариант).
        if st is None:
            raise ValueError("whit требует st с G/B/sst для pilot-σ̂² (внешнее ревью №4 §4.2)")
        # пилотный λ — фиксированная малая риджизация, НЕ κ: κ — множитель при Dσ̂² в w_i и
        # не обязан быть приемлемым λ (сетка κ = 1e-6..1e6); σ̂² обязана быть функцией ДАННЫХ.
        lam_pilot = 1e-6 * float(st["G"].diagonal().mean())
        A_pilot_b, w_pilot = solve_generalized_ridge(ev, Bt, a0t, lam_pilot)
        # SSE в БАЗИСЕ V: sst − 2⟨Ã,B̃⟩ + ⟨Ã·(diag(ev)·Ã)⟩. Не sse_gramm(A_pilot_b, …) —
        # она ждёт исходное пространство (ловля T10 liveness: ошибка в базисе давала σ̂²≫σ²,
        # отчего δ̂²≡0 и w≡0 — битово мёртвый кандидат при любом κ)
        sse_p = (float(st["sst"]) - 2.0 * float((A_pilot_b * Bt).sum())
                 + float((A_pilot_b * (ev.unsqueeze(1) * A_pilot_b)).sum()))
        df_p = float(w_pilot.sum())
        s2 = sse_p / max(float(st["n"]) - df_p, 1.0) / float(a0t.shape[1])
        return solve_whit(ev, Bt, a0t, s2, par)
    if method == "pcr":
        return solve_pcr(ev, Bt, a0t, share=par)
    raise ValueError(method)
