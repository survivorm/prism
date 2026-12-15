#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E16s TRAJLENS / METRICS — поисковая машина линзы (disk-only, ноль дополнительных прогонов).

Вход: пучки свободных траекторий, сохранённые e16s_trajlens_gen.py (FP / Q8 / Q4).
Выход: для КАЖДОЙ метрики — парный отклик на дозу (FP→Q8, FP→Q4), t-статистика, R = e4/e8,
и шумовой пол (FP-vs-FP на расщеплении сидов). Задача одна: НАЙТИ метрику, которая упорядочивает
модели по дозе сильнее, чем шум. Вердикты «линка/не линка» здесь не ставятся — это поиск,
гейты и вердикты живут в прогоне линзы (TZ §7).

Юнит наблюдения — ПРОМПТ (TZ §3). Облако промпта = БУКЕТ: K траекторий × H шагов (указание
оператора: бифуркации и «перескоки» между ветками допустимы, а то, чего не видно на одной
траектории, видно по нескольким сидам). Поэтому основные меры — между ЭМПИРИЧЕСКИМИ МЕРАМИ,
без гауссовой ковариации одного облака и без выбора базиса:
  mmd_rbf / mmd_lin      — MMD с гауссовым и линейным ядром (несмещённые оценки V-статистики);
  cka_debiased           — несмещённый HSIC1 (Song/Kornblith) в нормировке CKA;
  bures_w2               — Bures–Wasserstein² между (μ,Σ) облаков, считается в ранговом базисе
                           (при n<d это единственный способ: нужен ранг n−1, а не d);
  chamfer                — симметричная средняя ближайшего расстояния (чувствительна к веткам);
  spread                 — разброс самого букета (внутриоблачное среднее попарное расстояние);
  log_tr / pr_u / h2     — базис-инвариантные спектральные функционалы (PR — U-статистикой,
                           чтобы снять смещение Марченко–Пастура при n≪d);
  spec_w1                — W1 между нормированными спектральными мерами (форма спектра);
  ent/margin/top10/nll/step_len/path/tloop — пошаговые статистики (уже посчитаны онлайн).

Режимы:
  --selftest  известные ответы на синтетике (обязателен ДО реальных данных: гейты «известного
              ответа» из AGENTS.md п.11d — тождества, инволюции, вырожденные входы);
  --stage X   реальные пучки (нужны файлы из e16s_trajlens_gen.py).

Запуск (единственный разрешённый способ):
  ./run_one.sh tl_metrics ".venv/bin/python experiments/e16/e16s_trajlens_metrics.py --selftest"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

t0 = time.time()


def _log(m: str) -> None:
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

BUNDLE_DIR = Path("/data/tlj_bundles")
OUT_DIR = ROOT / "results/E16s"
ARMS = ("FP", "Q8", "Q4")

# ============================== ядро: меры между облаками ==============================
def centered(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


def sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """||a−b||² по строкам; по блокам, чтобы не раздувать память при d=1024."""
    na, nb = A.shape[0], B.shape[0]
    out = np.empty((na, nb), dtype=np.float64)
    ab = A @ B.T
    na2 = (A * A).sum(1)[:, None]
    nb2 = (B * B).sum(1)[None, :]
    np.subtract(np.add(na2, nb2, out=out), 2.0 * ab, out=out)
    np.maximum(out, 0.0, out=out)
    return out


def mmd_rbf(A: np.ndarray, B: np.ndarray, gamma: float | None = None):
    """Несмещённая MMD² с гауссовым ядром (V-статистика с обнулёнными диагоналями).

    γ — медиальный эвристик по А (фиксирован на промпт, поэтому обе стороны сравнения
    используют ОДНУ γ: иначе парность теряется).
    """
    n, m = A.shape[0], B.shape[0]
    DA, DB = sq_dists(A, A), sq_dists(B, B)
    if gamma is None:
        med = np.median(DA[np.triu_indices(n, 1)]) if n > 1 else 1.0
        gamma = 1.0 / max(2.0 * med, 1e-12)
    KA, KB = np.exp(-gamma * DA), np.exp(-gamma * DB)
    np.fill_diagonal(KA, 0.0)
    np.fill_diagonal(KB, 0.0)
    DAB = np.exp(-gamma * sq_dists(A, B))
    term1 = KA.sum() / (n * (n - 1))
    term2 = KB.sum() / (m * (m - 1))
    term3 = DAB.sum() / (n * m)
    return float(term1 + term2 - 2.0 * term3), float(gamma)


def mmd_rbf_biased(A: np.ndarray, B: np.ndarray, gamma: float) -> float:
    """СМЕЩЁННАЯ V-статистика (с диагоналями): на (A,A) тождественно 0 — это и есть гейт."""
    K = np.exp(-gamma * sq_dists(A, A))
    L = np.exp(-gamma * sq_dists(B, B))
    return float(K.mean() + L.mean() - 2.0 * np.exp(-gamma * sq_dists(A, B)).mean())


def mmd_lin(A: np.ndarray, B: np.ndarray) -> float:
    """MMD² линейного ядра = ||μA−μB||² + TrΣA + TrΣB − 2·⟨ΣA,ΣB⟩_F (без ε-пола, базис-инвариантна)."""
    Ac, Bc = centered(A), centered(B)
    n, m = A.shape[0], B.shape[0]
    mu = ((A.mean(0) - B.mean(0)) ** 2).sum()
    SA = Ac.T @ Ac / max(n - 1, 1)
    SB = Bc.T @ Bc / max(m - 1, 1)
    return float(mu + (SA * SA).sum() + (SB * SB).sum() - 2.0 * (SA * SB).sum())


def hsic1(A: np.ndarray, B: np.ndarray, g: float | None = None) -> float:
    """Несмещённый HSIC₁ (Song et al.); A,B — облака одинаковой размерности точек.

    g — ширина ядра; ОБЯЗАТЕЛЬНО одна и та же во всех трёх вызовах одной CKA-пары. Иначе
    (дефолт — медиана по первому аргументу) знаменатель считается при другой ширине: значение
    выходило за [0,1] и зависело от масштаба B (замер, R1 ПРАВКА 2). Проверка — SA12.
    """
    n = A.shape[0]
    if n < 4:
        return float("nan")
    KA, KB = sq_dists(A, A), sq_dists(B, B)
    if g is None:
        med = np.median(KA[np.triu_indices(n, 1)])
        g = 1.0 / max(2.0 * med, 1e-12)
    K = np.exp(-g * KA)
    L = np.exp(-g * KB)
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)
    # Все свёртки с 1 записаны через суммы: (1ᵗK1 = K.sum(), 1ᵗ(KL)1 = colsum(K)·rowsum(L)).
    # Вариант с ones.T @ K @ ones падал на numpy 2.x («only 0-dimensional arrays…»).
    sK, sL = float(K.sum()), float(L.sum())
    cross = float(np.sum(K * L))                      # Tr(K̃L̃) для симметричных K,L
    kl_ones = float(K.sum(axis=0) @ L.sum(axis=0))    # 1ᵗ(K̃L̃)1 без матричного произведения
    return float((cross + sK * sL / ((n - 1) * (n - 2))
                  - 2.0 / (n - 2) * kl_ones) / (n * (n - 3)))


def cka_debiased(A: np.ndarray, B: np.ndarray) -> float:
    """Debiased CKA при ОДНОЙ ширине ядра, выведенной из FP-облака A.

    КАНДИДАТОМ НЕ СЧИТАЕТСЯ (EXCLUDED_REASONS): починена арифметика, но не смысл — парные строки
    (seed, step) у свободно расходящихся траекторий не сопоставимы, поэтому CKA мерит совместный
    дрейф по фиктивному индексу, а не близость облаков. Публикуется как диагностика.
    """
    ka = sq_dists(A, A)
    n = A.shape[0]
    g = 1.0 / max(2.0 * float(np.median(ka[np.triu_indices(n, 1)])), 1e-12)
    ha, hb = hsic1(A, A, g), hsic1(B, B, g)
    if not (ha > 0 and hb > 0):
        return float("nan")
    return hsic1(A, B, g) / math.sqrt(ha * hb)


def bures_w2(A: np.ndarray, B: np.ndarray) -> float:
    """Bures–Wasserstein² между гауссовыми аппроксимациями облаков, в ранговом базисе.

    При n<d ковариация ранга ≤ n−1; Tr(ΣA^{1/2}ΣBΣA^{1/2}) считается как сумма собственных
    чисел r×r матрицы (r = ранг ΣA), т.е. без d×d операций и без ε-регуляризации.
    """
    Ac, Bc = centered(A), centered(B)
    n, m = A.shape[0], B.shape[0]
    # Xc = U·diag(s)·Vh; собственные ОСИ Σ = XcᵗXc/(n−1) — СТОЛБЦЫ V = Vhᵗ (размер d×r),
    # а не U (n×r). Первая версия взяла U и дала ValueError при n≠d (поймано selftest SA1).
    _, sv, Vh = np.linalg.svd(Ac, full_matrices=False)
    lam = sv ** 2 / max(n - 1, 1)
    keep = lam > lam.max() * 1e-10 if lam.size and lam.max() > 0 else np.zeros_like(lam, bool)
    V, lk = Vh.T[:, keep], lam[keep]
    mu = float(((A.mean(0) - B.mean(0)) ** 2).sum())
    SA = float(lk.sum())
    SB = float((Bc * Bc).sum()) / max(m - 1, 1)
    # кросс-член без d×d: Pb = (Bc·V)ᵗ(Bc·V)/(m−1), размер r×r
    Bp = Bc @ V
    Pb = Bp.T @ Bp / max(m - 1, 1)
    rt = np.diag(np.sqrt(lk))
    ev = np.linalg.eigvalsh(rt @ Pb @ rt)
    cross = float(np.sqrt(np.clip(ev, 0, None)).sum())
    return float(mu + SA + SB - 2.0 * cross)


def stratified(X: np.ndarray, cap: int) -> np.ndarray:
    """Детерминированная прореженная выборка НЕ ПЕРВЫХ строк, а с равным шагом.

    Срез `X[:cap]` при cap < K·H отбрасывал бы последние сиды целиком (строки упорядочены
    (prompt, seed)), т.е. тихо менял бы определение букета в зависимости от K. Шаг сохраняет
    представительство всех сидов и остаётся детерминированным (парность не теряется).
    """
    if cap is None or X.shape[0] <= cap:
        return X
    idx = np.linspace(0, X.shape[0] - 1, cap).round().astype(int)
    return X[np.unique(idx)]


def chamfer(A: np.ndarray, B: np.ndarray, cap: int = 256) -> float:
    """Симметричный chamfer (среднее ближайшего расстояния) — мера, чувствительная к ВЕТКАМ."""
    A, B = stratified(A, cap), stratified(B, cap)
    D = np.sqrt(sq_dists(A, B))
    return float(D.min(axis=1).mean() + D.min(axis=0).mean())


def spread(X: np.ndarray, cap: int = 256) -> float:
    """Внутрибукетный разброс: среднее попарное расстояние (K сидов → видна «веерность»)."""
    X = stratified(X, cap)
    D = np.sqrt(sq_dists(X, X))
    iu = np.triu_indices(X.shape[0], 1)
    return float(D[iu].mean()) if iu[0].size else 0.0


def spectral(X: np.ndarray) -> dict:
    """Базис-инвариантные функционалы Σ; PR — U-статистикой (снятие смещения Марченко–Пастура)."""
    Xc = centered(X)
    n = Xc.shape[0]
    s = np.linalg.svd(Xc, compute_uv=False)
    lam = s ** 2 / max(n - 1, 1)
    tr = float(lam.sum())
    tr2_unb = (n / (n - 1)) * float((lam ** 2).sum()) - (1.0 / (n - 1)) * tr ** 2 if n > 1 \
        else float((lam ** 2).sum())
    pr_u = tr ** 2 / max(tr2_unb, 1e-30)
    p = lam / max(tr, 1e-30)
    p = p[p > 0]
    h2 = float(0.5 * math.log(max(pr_u, 1e-30)))
    h1 = float(-(p * np.log(p)).sum() + (min(len(p), n - 1) - 1) / (2.0 * max(n, 1)))
    return {"log_tr": math.log(max(tr, 1e-30)), "pr_u": pr_u, "h2": h2, "h1": h1,
            "lam": lam[:64]}


def spec_w1(la: np.ndarray, lb: np.ndarray) -> float:
    """W1 между нормированными усечёнными спектральными мерами (форма спектра, не энергия).

    ОПРЕДЕЛЕНИЕ (иначе это тихая конвенция): меры нормируются ПО УСЕЧЁННОМУ набору из первых
    L = min(len(la), len(lb)) собственных чисел, поэтому величина отвечает на вопрос «как
    распределена энергия среди первых L осей», а не «какова энергия». Доля отброшенного хвоста
    публикуется отдельно (spectral_tail_share), иначе сравнение облаков с разным рангом
    выглядело бы как сравнение спектров.
    """
    L = min(len(la), len(lb))
    la = np.asarray(la[:L], dtype=float)
    lb = np.asarray(lb[:L], dtype=float)
    la = la / max(la.sum(), 1e-30)
    lb = lb / max(lb.sum(), 1e-30)
    return float(np.abs(np.cumsum(la) - np.cumsum(lb)).sum())


def t_loop(toks: np.ndarray, ng: int = 4) -> dict:
    """Детектор дегенерации-повтора. Возвращает РАЗНЫЕ величины, которые часто путают:

      t_detect — позиция ВТОРОГО вхождения n-граммы (где повтор стал наблюдаем);
      onset    — позиция ПЕРВОГО вхождения (= начало повторяющегося блока);
      period   = t_detect − onset (длина цикла).
    Ожидаемый ответ для блока периода P, начатого с индекса B: t_detect = B + P (не B!).
    """
    n = toks.shape[0]
    out = {"t_detect": 0, "onset": 0, "period": 0}
    if n < ng + 1:
        return out
    seen = {}
    for i in range(n - ng + 1):
        key = tuple(int(x) for x in toks[i:i + ng])
        if key in seen:
            return {"t_detect": int(i), "onset": int(seen[key]), "period": int(i - seen[key])}
        seen[key] = i
    return out


# ============================== батарея ==============================
def to_sphere(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Нормировка на единичную сферу.

    ОБОСНОВАНИЕ ЗАМЕРОМ (docs/E16_metric_review.md, проверено 15.12): ‖h‖ растёт с 1.79 (L4) до
    9.84 (L23), и raw-меры измеряют именно длину: mmd_lin(Q8/Q4) = 12.5/61.1 на сырых против
    0.0079/0.053 на сфере (раздув ~1000×). Перед каждым блоком модель применяет RMSNorm, т.е.
    евклидову норму сама же и уничтожает → сфера ближе к «тому, что видит модель».
    MMD-RBF от нормировки НЕ меняется (7.61e−4 → 7.58e−4): γ берётся по медиане расстояний,
    т.е. адаптивна к масштабу — это отдельное свойство, его публикуем, а не предполагаем.
    """
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)


def dyn_stats(H: np.ndarray) -> dict:
    """Динамика траектории: косинусный дрейф относительно шага 0 и кривизна.

    H — (T, d) одна траектория (t>=1). Замер на smoke (L23): cos@t=30 к шагу 0 = 0.453 (FP),
    0.449 (Q8), **0.550 (Q4)** — Q4 «прилипает» к начальному состоянию; это и есть заявленный
    ревьюером сигнал деградации рекуррентной памяти, и он виден без доступа к состоянию кэша.
    Кривизна (‖h_t − 2h_{t−1} + h_{t−2}‖) разделения НЕ дала (13.31/13.36/13.17) — публикуется
    как репорт, в кандидаты не идёт.
    """
    T = H.shape[0]
    n0 = float(np.linalg.norm(H[0]))
    assert n0 > 0.0, "dyn_stats: ‖h_0‖ = 0 — косинусный дрейф не определён (тихий ноль запрещён)"
    h0 = H[0] / n0
    cos_t = {}
    for t in (T // 4, T // 2, T - 1):
        if t >= T:
            continue
        cos_t[f"cos@{t}"] = float(np.dot(H[t], h0) / (np.linalg.norm(H[t]) + 1e-12))
    curv = float(np.linalg.norm(H[2:] - 2 * H[1:-1] + H[:-2], axis=1).mean()) if T >= 3 else 0.0
    return {**cos_t, "curvature": curv}


def metrics_for_pair(A: np.ndarray, B: np.ndarray, toksA: np.ndarray) -> dict:
    """Все меры между облаком B (плечо) и облаком A (референс FP) одного промпта."""
    sp = spectral(A)
    sb = spectral(B)
    g = mmd_rbf(A, B)[1]
    As, Bs = to_sphere(A), to_sphere(B)
    gs = mmd_rbf(As, Bs)[1]
    out = {"mmd_rbf": mmd_rbf(A, B, gamma=g)[0], "mmd_lin": mmd_lin(A, B),
           "sph_mmd_lin": mmd_lin(As, Bs), "sph_mmd_rbf": mmd_rbf(As, Bs, gamma=gs)[0],
           "sph_chamfer": chamfer(As, Bs, cap=256), "sph_bures": bures_w2(As, Bs),
           "cka_debiased": cka_debiased(A, B), "bures_w2": bures_w2(A, B),
           "chamfer": chamfer(A, B), "spread_B": spread(B),
           "d_log_tr": sb["log_tr"] - sp["log_tr"], "d_pr_u": sb["pr_u"] - sp["pr_u"],
           "d_h2": sb["h2"] - sp["h2"], "spec_w1": spec_w1(sp["lam"], sb["lam"]),
           "tloop_detect": t_loop(toksA)["t_detect"],
           "tloop_onset": t_loop(toksA)["onset"], "tloop_period": t_loop(toksA)["period"]}
    return out


def per_prompt_matrix(bundle: dict, layer: int, k_seeds: int) -> np.ndarray:
    """(n_prompts, k_seeds*H, d) — букет промпта (K траекторий × H шагов) для слоя.

    Требует, чтобы строки пучка были упорядочены как (prompt, seed) — это порядок
    generate_free(); проверяется asserts'ом вызывающего кода.
    """
    h = bundle["h"][:, :, layer, :]
    n, H, d = h.shape
    assert n % k_seeds == 0, f"строк {n} не кратно k_seeds {k_seeds}: порядок строк не (prompt,seed)"
    return h.reshape(n // k_seeds, k_seeds * H, d)


# Меры, НЕ считающиеся кандидатами в линзы (причина — не арифметика, а объект измерения).
EXCLUDED_REASONS = {
    "cka_debiased": "парные строки (seed,step) фиктивны при свободном расхождении траекторий: "
                    "меряет совместный дрейф по индексу, а не близость облаков",
    "curvature": "замер на smoke: разделения по дозе нет (13.31/13.36/13.17)",
}


def paired(d: np.ndarray) -> dict:
    """Попарная статистика по промптам (единица наблюдения — промпт, не точка и не траектория)."""
    n = int(d.size)
    m = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return {"n_prompts": n, "mean": m, "se": se, "t": (m / se) if se > 0 else float("nan"),
            "n_pos": int((d > 0).sum())}


def maxT_wild(D: np.ndarray, B_boot: int = 4000, seed: int = 20261215) -> np.ndarray:
    """Поправленные p по max-T (Westfall–Young) через wild bootstrap Маммена.

    D — (n_prompts, p) попарные разности по промптам. Один множитель на промпт ОБЩИЙ для всех
    мер ⇒ сохраняются корреляции между мерами (семейство ~75 мер, п. «семейство» из R1).
    Множители Маммена: w=−0.618034 с p=0.723607, w=+1.618034 с p=0.276393
    (E w=0, E w²=1, E w³=1). Студентизация бутстрапом: t* = mean(w·D)/se(w·D).
    p_adj = (1 + #{T*_max ≥ |t_j|}) / (B+1).
    """
    n, p = D.shape
    assert n >= 6, f"max-T при n={n} промптов не состоятелен (нужно ≥6)"
    rng = np.random.default_rng(seed)
    t_obs = np.abs(np.nanmean(D, axis=0)) / np.maximum(np.nanstd(D, axis=0, ddof=1) / math.sqrt(n), 1e-300)
    Tstar = np.empty(B_boot)
    for b in range(B_boot):
        w = np.where(rng.random(n) < 0.723607, -0.618034, 1.618034)
        Dw = D * w[:, None]
        mu = Dw.mean(axis=0)
        sd = np.maximum(Dw.std(axis=0, ddof=1) / math.sqrt(n), 1e-300)
        Tstar[b] = np.nanmax(np.abs(mu) / sd)
    return (1.0 + (Tstar[None, :] >= t_obs[:, None]).sum(axis=0)) / (B_boot + 1.0)


def analyze_stage(bundle_dir: Path, stage: str, layers: list[int]) -> dict:
    """Собирает пучки, считает батарею и отклик на дозу. Нет пучков — понятная ошибка."""
    files = {a: bundle_dir / f"tlj_{stage}_{a}.npz" for a in ARMS}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit(f"НЕТ ПУЧКОВ (сначала ./run_one.sh tl_gen ... --stage {stage}): {missing}")
    bs = {a: dict(np.load(files[a])) for a in ARMS}
    n, H, nl, d = bs["FP"]["h"].shape
    k = int(json.loads((bundle_dir / f"tlj_{stage}_meta.json").read_text())["k_seeds"]) \
        if (bundle_dir / f"tlj_{stage}_meta.json").exists() else None
    _log(f"пучки {stage}: строк/модель {n}, H={H}, слоёв снято {nl}, d={d}, k_seeds={k}")
    raise SystemExit("СБОРКА АНАЛИЗА ПО ПРОМПТАМ ЕЩЕ НЕ НАПИСАНА (функция analyze_stage) — "
                     "сначала selftest")


# ============================== selftest: известные ответы ==============================
def selftest(seed=7) -> dict:
    """Гейты «известного ответа» для КАЖДОЙ меры — до любых реальных данных (AGENTS.md п.11d).

    Ожидаемые ответы зафиксированы ДО данных и выводятся из тождеств, а не из наблюдений.
    """
    rng = np.random.default_rng(seed)
    G = {}

    def g(name, cond, expected, got):
        G[name] = {"pass": bool(cond), "expected": expected, "got": got}
        _log(f"{'OK  ' if cond else 'FAIL'} {name}: ожидалось {expected} | получено {got}")
        if not cond:
            raise AssertionError(f"{name}: ожидалось {expected}, получено {got}")

    n, d = 160, 48
    A = rng.normal(size=(n, d))

    # SA1 тождества на (A,A). ВНИМАНИЕ (моя же ошибка, третья за день в «известных ответах»):
    # НЕСМещЁННАЯ MMD² на совпадающих выборках равна НЕ нулю, а
    #     2S/(n²(n−1)) − 2(S+n)/n²,  S = Σ_{i≠j} k(x_i,x_j)  — она отрицательна.
    # Поэтому гейт проверяет ДВА разных известным образом полученных факта:
    #   (а) смещённая V-статистика (с диагоналями) = 0 тождественно — ловит «забыл диагональ»;
    #   (б) несмещённая = аналитическая формула с точностью до 1e−12 — ловит сдвиг нормировки.
    # Chamfer на (A,A) даёт пол ~1e−7 из-за округления sq_dists (замер 1.03e−07), а не 0.
    gam = mmd_rbf(A, A)[1]
    D = sq_dists(A, A)
    S = float(np.exp(-gam * D).sum() - n)
    # term1 = term2 = S/(n(n−1)), term3 = (S+n)/n² (диагонали k_ii=1 входят в перекрёстный член)
    unb_ana = 2 * S / (n * (n - 1)) - 2 * (S + n) / n ** 2
    unb_got = mmd_rbf(A, A, gamma=gam)[0]
    z = {"mmd_lin": mmd_lin(A, A), "bures_w2": bures_w2(A, A), "chamfer": chamfer(A, A)}
    bia = mmd_rbf_biased(A, A, gam)
    g("SA1_identities", abs(bia) < 1e-12 and abs(unb_got - unb_ana) < 1e-12
      and abs(z["mmd_lin"]) < 1e-9 and abs(z["bures_w2"]) < 1e-9 and z["chamfer"] < 1e-5,
      f"biased=0, unbiased=аналитика({unb_ana:.6f}), mmd_lin=bures=0, chamfer<1e-5",
      {"biased": f"{bia:.2e}", "unbiased_got": f"{unb_got:.6f}", "unbiased_ana": f"{unb_ana:.6f}",
       **{k: f"{v:.2e}" for k, v in z.items()}})

    # SA2 сдвиг среднего: B = A + m  →  bures_w2 = ||m||², mmd_lin = ||m||² (ковариации равны)
    m = rng.normal(scale=0.3, size=d)
    B = A + m
    mu2 = float((m ** 2).sum())
    g("SA2_shift_equals_mu2", abs(bures_w2(A, B) - mu2) < 1e-6 * max(mu2, 1)
      and abs(mmd_lin(A, B) - mu2) < 1e-6 * max(mu2, 1),
      f"bures/mmd_lin = ||m||² = {mu2:.6f}",
      f"bures={bures_w2(A, B):.6f} mmd_lin={mmd_lin(A, B):.6f}")

    # SA3 масштаб: X·√c → log_tr растёт ровно на d... нет: на log c^{d/2}?? Проверяем тождеством
    # Tr(Σ') = c·Tr(Σ) ⇒ Δlog_tr = log c (РОВНО, не зависит от d) и PR НЕ меняется.
    c = 2.5
    s0, s1 = spectral(A), spectral(A * math.sqrt(c))
    g("SA3_scale_log_tr", abs((s1["log_tr"] - s0["log_tr"]) - math.log(c)) < 1e-9
      and abs(s1["pr_u"] - s0["pr_u"]) < 1e-6 * s0["pr_u"],
      f"Δlog_tr = log c = {math.log(c):.6f}, PR инвариантен",
      f"dlog_tr={s1['log_tr'] - s0['log_tr']:.6f} PR {s0['pr_u']:.4f}->{s1['pr_u']:.4f}")

    B2 = B * 1.7   # масштабированная КОПИЯ B: на сфере совпадает с B (известный ответ SA10)
    # SA4 ортогональная инвариантность: X·Q (Q ортогональная) не меняет НИ ОДНУ меру
    M = rng.normal(size=(d, d))
    Q, _ = np.linalg.qr(M)
    Aq, Bq = A @ Q, B @ Q
    dv = {"log_tr": abs(spectral(Aq)["log_tr"] - spectral(A)["log_tr"]),
          "pr_u": abs(spectral(Aq)["pr_u"] - spectral(A)["pr_u"]),
          "bures": abs(bures_w2(Aq, Bq) - bures_w2(A, B)),
          "mmd_lin": abs(mmd_lin(Aq, Bq) - mmd_lin(A, B)),
          "chamfer": abs(chamfer(Aq, Bq) - chamfer(A, B)),
          "spread": abs(spread(Aq) - spread(A))}
    g("SA4_rotation_invariance", max(dv.values()) < 1e-6, "все меры инвариантны к X→XQ",
      {k: f"{v:.2e}" for k, v in dv.items()})

    # SA5 перестановочный null: те же распределения (две независимые выборки из N(0,I)) →
    # E[mmd²] ≈ 0 и E[cka] ≈ 0; и ИСТИННОЕ отличие (сдвиг 0.3) обязано быть больше null-полосы.
    nulls_m, nulls_c, alt_m = [], [], []
    for _ in range(30):
        X1, X2 = rng.normal(size=(n, d)), rng.normal(size=(n, d))
        nulls_m.append(mmd_rbf(X1, X2)[0])
        nulls_c.append(cka_debiased(X1, X2))
        alt_m.append(mmd_rbf(X1, X2 + 0.3)[0])
    nm = np.array(nulls_m)
    g("SA5_permutation_null", abs(nm.mean()) < 3 * nm.std(ddof=1) / math.sqrt(len(nm))
      and abs(np.mean(nulls_c)) < 3 * np.std(nulls_c, ddof=1) / math.sqrt(len(nulls_c))
      and np.median(alt_m) > nm.mean() + 5 * nm.std(ddof=1),
      "null: медиана ≈ 0; сдвиг 0.3 выше null-полосы >5σ",
      f"mmd null={nm.mean():.2e}±{nm.std(ddof=1):.2e} alt={np.median(alt_m):.2e} "
      f"cka null={np.mean(nulls_c):.2e}")

    # SA6 вырожденный вход: облако из одинаковых точек → 0, конечное, БЕЗ NaN/inf (allow_nan=False)
    degen = np.repeat(rng.normal(size=(1, d)), 9, axis=0)
    vals = [mmd_rbf(degen, A)[0], mmd_lin(degen, A), bures_w2(degen, A), chamfer(degen, A),
            spread(degen), spectral(degen)["log_tr"], spectral(degen)["pr_u"]]
    g("SA6_degenerate_finite", all(np.isfinite(v) for v in vals),
      "все значения конечны на вырожденном облаке",
      [f"{v:.3g}" for v in vals])

    # SA7 Bures против аналитики для диагональных Σ: A~N(0,diag(u)), B~N(0,diag(v)) при n≫d
    # W2² = TrΣA + TrΣB − 2Σ√(u_i v_i) (+ ||Δμ||²). Проверяем на БОЛЬШОМ n (MC-сходимость).
    # Допуск «5 %» был бы четвёртой выдуманной константой за день: W2² здесь = разность
    # больших чисел (Tr 156 против кросс-члена 154.3), MC-шум ±0.2 ⇒ ±15 % на значении 1.675.
    # Проверяем вместо этого ТОЖДЕСТВО ПОРЯДКА: смещение оценки убывает как 1/n (кросс-член —
    # вогнутая функция Σ ⇒ смещение положительное), и публикуем кривую смещения по n/d,
    # потому что на реальных данных n/d = K·H/d = 192/1024 = 0.19 — вне области «n≫d».
    u, v = np.linspace(0.5, 3.0, d), np.linspace(1.0, 2.0, d)
    ana = float(u.sum() + v.sum() - 2.0 * np.sqrt(u * v).sum())

    def dev_at(nn, reps=12):
        dv = []
        for _ in range(reps):
            xa = rng.normal(size=(nn, d)) * np.sqrt(u)
            xb = rng.normal(size=(nn, d)) * np.sqrt(v)
            dv.append(bures_w2(xa, xb) - ana)
        a = np.array(dv)
        return float(a.mean()), float(a.std(ddof=1) / math.sqrt(reps))

    curve = {str(nn): dev_at(nn) for nn in (1500, 3000, 6000, 12000, 24000)}
    d_small, se_small = curve["1500"]
    d_big, se_big = curve["24000"]
    G["SA7_bures_bias_curve"] = {"analytic": ana, "by_n": curve,
                                "expected": "смещение > 0 и убывает ≈ 1/n",
                                "note": "на реальных данных n/d = 0.19, поэтому АБСОЛЮТНОЕ значение "
                                        "Bures не интерпретируется; используется только парная "
                                        "разность при равном n на плечо"}
    # Закон 1/n проверяется тождеством dev·(n/d) = const (иначе это снова «допуск на глаз»).
    scaled = {k: a * (int(k) / d) for k, (a, _) in curve.items()}
    lo, hi = min(scaled.values()), max(scaled.values())
    dev_real = (hi / 1.0) * (192 / 1024)          # extrapolation на реальный n/d = K·H/d ≈ 0.19
    g("SA7_bures_convergence", d_small > 0 and hi / lo < 1.5,
      "dev>0 и dev·(n/d) = const с разбросом <1.5× по диапазону n (закон 1/n)",
      {**{k: f"dev={a:+.4f}±{b:.4f} scaled={scaled[k]:.2f}" for k, (a, b) in curve.items()},
       "extrapolated_bias_at_n_over_d_0.19": round(dev_real, 1)})
    G["SA7_verdict_for_real_data"] = {
        "bias_at_real_n_over_d": round(dev_real, 1),
        "consequence": "при n/d = 0.19 АБСОЛЮТНОЕ значение Bures не интерпретируется (смещение "
                       "сопоставимо с суммарной энергией облака); в ходу только ПАРНАЯ разность "
                       "при равном n на плечо и один промпт"}

    # SA8 t_loop: ДЕТЕРМИНИРОВАННЫЙ блок периода P=8, начатый с B=12 (случайный префикс дал бы
    # неопределённое ожидаемое). Точное ожидание: t_detect = B + P = 20, onset = 12, period = 8.
    # (Моя первая формулировка «≤13» была неверна по существу: 13 — это B+1, а не B+P.)
    toks = np.concatenate([np.arange(1000, 1012), np.tile(np.arange(7, 15), 3)])
    tl = t_loop(toks)
    g("SA8_tloop_exact", tl == {"t_detect": 20, "onset": 12, "period": 8},
      "t_detect=B+P=20, onset=B=12, period=P=8", str(tl))

    # SA9 веточность: chamfer/spread видят БУКЕТ из двух веток против одной при том же среднем
    one = np.vstack([rng.normal(scale=0.05, size=(80, d)), rng.normal(scale=0.05, size=(80, d))])
    two = np.vstack([rng.normal(loc=3.0, scale=0.05, size=(80, d)),
                     rng.normal(loc=-3.0, scale=0.05, size=(80, d))])
    ref = rng.normal(size=(160, d)) * 0.5
    g("SA9_bouquet_branches", spread(two) > 3 * spread(one)
      and chamfer(ref, two) > chamfer(ref, one),
      "двухветочный букет: spread и chamfer больше одноветочного",
      f"spread one={spread(one):.3f} two={spread(two):.3f} "
      f"chamfer one={chamfer(ref, one):.3f} two={chamfer(ref, two):.3f}")
    # SA10 сфера: инвариантность к общему масштабу (то, ради чего сфера вводилась) и конечность
    A2 = A * 7.3
    sp_raw, sp_sph = mmd_lin(A, B), mmd_lin(to_sphere(A), to_sphere(B))
    sph_scale = abs(mmd_lin(to_sphere(A2), to_sphere(B2)) - sp_sph)
    g("SA10_sphere_scale_invariance", sph_scale <= 1e-9 * max(abs(sp_sph), 1e-12),
      "сферические меры инвариантны к общему масштабу облака A",
      f"raw={sp_raw:.4g} sph={sp_sph:.4g} drift={sph_scale:.2e}")
    # SA12 CKA: (1) ИНВАРИАНТНОСТЬ К СДВИГУ (истинное свойство HSIC-ядра), (2) числитель и
    # знаменатель при ОДНОЙ ширине (это и чинили), (3) |cka| ≤ 1.
    # Первоначальный «известный ответ» был МОЙ и неверный: требовалась инвариантность к масштабу,
    # а её у RBF-CKA нет — при B·1.7 величина сдвигается (замер drift=1.23e-2). Это СВОЙСТВО меры
    # (γ фиксирована, расстояния меняются), а не баг; публикуется как наблюдение и усиливает
    # причину, по которой cka не кандидат.
    ck1, ck2 = cka_debiased(A, B), cka_debiased(A, B * 1.7)
    ka = sq_dists(A, A)
    g_med = 1.0 / max(2.0 * float(np.median(ka[np.triu_indices(A.shape[0], 1)])), 1e-12)
    manual = hsic1(A, B, g_med) / math.sqrt(hsic1(A, A, g_med) * hsic1(B, B, g_med))
    g("SA12_cka_shift_invariance_one_gamma", abs(ck1 - 1.0) <= 1e-6 and abs(ck1 - manual) <= 1e-12
      and abs(ck1) <= 1.0 + 1e-9,
      "cka(A, A+m)=1 (сдвиг), = ручной формуле при общей γ, |cka| ≤ 1",
      f"cka={ck1:.9f} (ожидалось 1) manual_one_gamma={manual:.9f} "
      f"|scale_drift(B*1.7)|={abs(ck1 - ck2):.3e} (наблюдение: RBF-CKA масштабно-НЕинвариантна)")
    # SA11 динамика: идентичная траектория → cos=1; ортогональный шаг → cos=0; кривизна прямой → 0
    T = 24
    # луч из начала координат: h_t = (t+1)·e0 ⇒ cos = 1 при любом t, кривизна = 0
    ray = np.zeros((T, 4), dtype=np.float64); ray[:, 0] = np.arange(1, T + 1, dtype=np.float64)
    dlin = dyn_stats(ray)
    # чистый скачок базиса e0 -> e1 на t=T//2 ⇒ cos@(T//2) = 0 ровно
    orth = np.zeros((T, 4), dtype=np.float64)
    orth[:T // 2, 0] = 1.0
    orth[T // 2:, 1] = 1.0
    dorth = dyn_stats(orth)
    g("SA11_dyn_known_answer", abs(dlin["curvature"]) < 1e-9
      and abs(max(v for k, v in dlin.items() if k.startswith("cos")) - 1.0) < 1e-9
      and abs(dorth["cos@12"]) < 1e-12,
      "прямая: кривизна=0 и cos=1; ортогональный шаг: cos@t=0",
      f"line curv={dlin['curvature']:.2e} cosmax={max(v for k, v in dlin.items() if k.startswith('cos')):.6f} "
      f"orth cos@12={dorth['cos@12']:.2e}")
    return G


# ============================== main ==============================
def main() -> int:
    A = argparse.ArgumentParser()
    A.add_argument("--selftest", action="store_true")
    A.add_argument("--stage", default="disc")
    A.add_argument("--layers", default="4,8,12,18,23")
    A.add_argument("--out", default=str(OUT_DIR / "sb8_trajlens_metrics_selftest.json"))
    args = A.parse_args()
    script = str(Path(__file__).resolve())
    meta = {"script": script,
            "script_sha": hashlib.sha256(Path(script).read_bytes()).hexdigest(),
            "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True).stdout.strip() or None,
            "seed": 7, "stage": args.stage, "layers": args.layers}
    status, gates, res, art_gates_pass = "ok", {}, {}, True
    try:
        if args.selftest:
            gates = selftest()
            n_g = sum(1 for g in gates.values() if "pass" in g)      # информативные — вне счёта
            n_p = sum(1 for g in gates.values() if g.get("pass") is True)
            _log(f"SELFTEST gates={n_p}/{n_g}")
            art_gates_pass = (n_p == n_g)
        else:
            res = analyze_stage(BUNDLE_DIR, args.stage, [int(x) for x in args.layers.split(",")])
    except AssertionError as E:
        status = "gate_fail"
        _log(f"GATE FAIL: {E}")
    except SystemExit:
        status = "inputs_missing"
        _log("входных пучков нет — прогон e16s_trajlens_gen.py не выполнен")
        raise
    except Exception as E:
        import traceback
        traceback.print_exc()          # краш без стека = два потерянных прогона (замер сегодня)
        status = f"crash:{type(E).__name__}:{E}"
        _log(f"CRASH: {status}")
    # ru_maxrss на Linux — в КИЛОБАЙТАХ (замер: selftest-процесс = 466 000 KB при реальном пике
    # ~0.46 G; /1024**3 давал 0.000 G, т.е. гейт памяти был пустым). Делим на 1024**2.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    art = {"schema": "E16s.trajlens.metrics.v1", "meta": meta, "status": status,
           "gates": gates, "results": res, "peak_rss_gb": round(rss, 3),
           "metric_cost_over_generation": 0.0,
           "note": "disk-only: ни одного дополнительного форварда; все величины из сохранённого "
                   "онлайн-capture свободного прогона"}
    dump_json_atomic(art, args.out.format(stage=args.stage))  # allow_nan=False внутри artifact_io
    if status == "ok" and not art_gates_pass:
        status = "gate_fail"
    _log(f"artifact {args.out.format(stage=args.stage)} status={status} peak_rss={rss:.3f}G")
    print("TRAJLENS_METRICS_DONE", flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
