В чём физическая разница между сигналом \(S\) и шумом квантования \(E\) в Qwen3.5-0.8B

Ты прав: я не знаю точного аналитического вида \(S\) и \(E\) заранее, но из архитектуры Qwen3.5 и ваших же замеров мы знаем их различимые физические свойства, на которых строятся адаптивные фильтры (без обучения статических карт):
1. Пространственно-спектральная анизотропия vs изотропия (разделение по пространству):
   • Сигнал \(S\) жёстко привязан к геометрии весов \(W_{U}\) и RMSNorm: в любой конкретный момент \(t\) активна только узкая полоса направлений (функциональный ранг \(r_{KL} \le 4\text{–}8\), как вы показали в E-11a!).
   • Шум квантования \(E\) (RTN b=4 g128) вносит локально почти некоррелированный, широкополосный (белый/розовый) шум по всем 1024 каналам. Когда \(h_{t}\) проходит через нелинейности (SiLU в MLP и exp в Softmax), этот широкополосный шум детектируется (выпрямляется) и сдвигает среднее, либо забивает слабые моды.
2. Временная (межшаговая) когерентность vs джиттер (разделение по времени \(t\)):
   • Сигнал \(S(t)\) эволюционирует по гладкой/кусочно-гладкой траектории (вдоль документа когерентность \(C_{a}\) в 8–41× выше пола, E-27.6), прерываясь только на редких синтаксических границах (E-28).
   • Ошибка квантования \(E(t)\) зависит от микроскопического попадания текущих активаций на сетку квантования весов — при переходе от токена \(t\) к \(t+1\) эта фаза округления скачет хаотично (высокочастотный фазовый джиттер), даже если смысл текста не менялся.
3. Устойчивость к малому возмущению / локальная липшицевость (тест на «живость»):
   • Если взять текущее состояние \(h_{t}\) и добавить к нему микроскопический зондирующий шум \(\delta \) (вдоль разных направлений), истинный сигнал \(S\) лежит в долине аттрактора (система сжимает \(\delta \), возвращая траекторию в русло), а шум квантования \(E\) выталкивает \(h_{t}\) на гребень/седловину, где малейший сдвиг \(\delta \) вызывает лавинообразный разлёт траекторий (desync).

Какие приёмы вычмата могут вырезать часть шума \(E(t)\) прямо на лету (онлайн-фильтры без статических карт)

Если смотреть на задачу как на очистку динамического сигнала \(x_t = S_t + E_t\) в реальном времени, есть 4 классических математических приёма, которые не требуют обучения статической карты \(A_{\ell }\) и подстраиваются под текущий контекст:
1. Адаптивный фильтр Винера / Тихонова в локальном базисе \(J_{t}^{(p)}\) (или \(W_{U}\)):
   Вместо того чтобы править \(h_{t}\) во всех 1024 координатах, мы проектируем \(h_{t}\) на актуальное подпространство принятия решений (например, топ-32 правых сингулярных векторов \(W_{U}\) для текущих топ-кандидатов токенов) и жёстко обнуляем (или демпфируем в \(\alpha \approx 0.1\) раз) ортогональное дополнение перед подачей в следующий слой. Физический смысл: убираем из residual stream всю энергию шума \(E_{t}\), которая в данный момент не относится к активным гипотезам модели, не давая ей мутировать KV-кэш и состояние Gated DeltaNet.
2. Низкочастотная / Калмановская фильтрация траектории во времени (Exponential Moving Average / Kalman Smoother в транспортном фрейме):
   Если шум \(E_{t}\) — это высокочастотный джиттер от шага к шагу, то фильтр Калмана (или экспоненциальное сглаживание приращений \(\Delta h_t = h_t - h_{t-1}\) с адаптивным коэффициентом, зависящим от энтропии текущего шага: на предсказуемых токенах сглаживаем сильнее, на резких логических развилках отпускаем) срежет фазовую болтанку округления, не ломая резкие переходы.
3. Спектральная обрезка / вейвлет-пороговая фильтрация (Soft-Thresholding / Donoho–Johnstone) по каналам после отбеливания:
   Классический приём вычмата для разделения «разреженного сигнала + белого шума». Переводим \(h_{t}\) в отбеленный базис \(\tilde{h}_t = \Sigma_{\text{calib}}^{-1/2}(h_t - \mu_{\text{calib}})\), где шум \(E_{t}\) становится изотропным \(\mathcal{N}(0, \sigma_E^2 I)\), и применяем мягкое порогование (soft-thresholding):
   \(\^{s}_{j}=\text{sign}(\~{h}_{t,j})\max (0,|{}\~{h}_{t,j}|{}-\tau )\)
   Это математически оптимальный (минимаксный) нелинейный фильтр, который не трогает крупные полезные компоненты сигнала, но вырезает в ноль мелкий «шумовой пол» квантования во всех остальных каналах.
4. Проекция на аттрактор через одношаговую релаксацию (Denoising Score / Self-Consistency Step):
   Вместо поправки по внешней карте \(A_{\ell }\), можно использовать саму квантованную модель как оператор: пропустить \(h_t + \xi_k\) (\(k=1\dots 4\) микро-возмущений) через один блок и усреднить — это локальное сглаживание по Вейерштрассу, которое подавляет высокочастотные «зазубрины» квантованной функции перехода.


Что именно делает этот код (и почему так)

1. Исправляет баг с осями в maxT_wild (sum(axis=1) вместо axis=0).
2. Проверяет стыковку слоёв (LAYERS vs tlj_basis.npz):
   • Если сохранён слой 24 (hidden_states = выход последнего блока) — применяет final_norm из tlj_basis.npz.
   • Если в старом дампе лежит слой 23 (hidden_states) — берёт in_ln_23 (вход в последний блок) и пишет явное предупреждение в артефакт, что это предпоследний слой, а не final_norm.
3. Дедуплицирует t=0 в букете: на шаге t=0 все K сидов одного промпта имеют идентичный h (проверяется явным assert), поэтому в облако промпта t=0 включается 1 раз, а t=1..H-1 — по всем K сидам (1 + K*(H-1) точек на промпт вместо K*H с 8-кратным дублем t=0).
4. Считает 3 физически разных семейства линз на каждом слое:
   • rms_*: после реального RMSNorm модели ((x / rms(x)) * (1 + weight) — внимание: в Qwen3.5 weight инициализирован нулями, поэтому множитель равен 1.0 + w! Если в basis сохранен сырой weight, код проверяет его среднее: если mean(w) < 0.5, добавляет 1.0!).
   • wu_*: в проекции на топ-64 сингулярных вектора W_U (после RMSNorm на последнем слое) — рабочее подпространство логитов.
   • dyn_* и geo_*: внутритраекторная динамика без схлопывания в облако — матрица геодезических углов между шагами t₁, t₂ (эффективный ранг траектории) и косинусный дрейф cos@t.
5. Добавляет калибровку прибора (alpha_sensitivity): на реальных данных Q4 строит синтетический «идеальный ремонт» \(h_{\text{mix}} = (1 - \alpha) h_{Q4} + \alpha h_{FP}\) для \(\alpha \in \{0.05, 0.10, 0.25\}\) и измеряет, при каком минимальном α метрика пересекает порог t > 3.0 и n_pos >= 0.75 * N.
6. Считает честный шумовой пол (split_half_noise): делит K сидов в FP пополам (K//2 vs K//2) для каждого промпта и измеряет ложный сдвиг на том же масштабе агрегации (N промптов).

Код для вставки в e16s_trajlens_metrics.py

Замени maxT_wild и analyze_stage (и добавь вспомогательные функции перед analyze_stage):
python
def maxT_wild(D: np.ndarray, B_boot: int = 4000, seed: int = 20261215) -> np.ndarray:
"""Поправленные p по max-T (Westfall–Young) через wild bootstrap Маммена.
D — (n_prompts, p) попарные разности по промптам.
"""
n, p = D.shape
assert n >= 6, f"max-T при n={n} промптов не состоятелен (нужно ≥6)"
rng = np.random.default_rng(seed)
se_obs = np.nanstd(D, axis=0, ddof=1) / math.sqrt(n)
t_obs = np.where(se_obs > 1e-30, np.abs(np.nanmean(D, axis=0)) / se_obs, 0.0)
Tstar = np.empty(B_boot, dtype=np.float64)
for b in range(B_boot):
w = np.where(rng.random(n) < 0.723607, -0.618034, 1.618034)
Dw = D * w[:, None]
mu = np.nanmean(Dw, axis=0)
sd = np.nanstd(Dw, axis=0, ddof=1) / math.sqrt(n)
Tstar[b] = np.nanmax(np.where(sd > 1e-30, np.abs(mu) / sd, 0.0))
# ИСПРАВЛЕНО: axis=1 (суммируем по B_boot итерациям, возвращаем вектор длины p)
p_adj = (1.0 + (Tstar[None, :] >= t_obs[:, None]).sum(axis=1)) / (B_boot + 1.0)
assert p_adj.shape == (p,), f"maxT_wild shape bug: {p_adj.shape} != {(p,)}"
return p_adj


def apply_qwen_rmsnorm(X: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
"""Точный Qwen3.5 RMSNorm: (x / rms(x)) * (1 + w).
В Qwen3.5 weight инициализируется нулями, поэтому эффективный масштаб = 1 + w.
"""
rms = np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + eps)
scale = (1.0 + w) if float(np.mean(w)) < 0.5 else w
return (X / rms) * scale


def build_prompt_bouquet(h_arm: np.ndarray, k_seeds: int) -> np.ndarray:
"""Собирает букет промпта из (n_prompts * k_seeds, H, d) -> (n_prompts, 1 + k_seeds*(H-1), d).
Дедуплицирует t=0 (где все K сидов идентичны из-за детерминизма prefill).
"""
n_tot, H, d = h_arm.shape
assert n_tot % k_seeds == 0, f"n_tot={n_tot} не кратно k_seeds={k_seeds}"
n_p = n_tot // k_seeds
h_reshaped = h_arm.reshape(n_p, k_seeds, H, d)
# Гейт: проверяем, что t=0 действительно идентичен по сидам (иначе порядок строк не (prompt, seed))
t0_spread = float(np.max(np.abs(h_reshaped[:, :, 0, :] - h_reshaped[:, :1, 0, :])))
assert t0_spread < 1e-5, (
f"На t=0 сиды различаются (max_diff={t0_spread:.3e}) — нарушен порядок (prompt, seed) или детерминизм"
)
t0_unique = h_reshaped[:, :1, 0, :]                      # (n_p, 1, d)
t_rest = h_reshaped[:, :, 1:, :].reshape(n_p, -1, d)     # (n_p, k_seeds*(H-1), d)
return np.concatenate([t0_unique, t_rest], axis=1)


def traj_geo_metrics(h_arm: np.ndarray, k_seeds: int) -> np.ndarray:
"""Внутритраекторные метрики без схлопывания в облако: возврат (n_prompts, 3).
Колонки: [cos_stick_end, geo_eff_rank, step_cos_mean]
"""
n_tot, H, d = h_arm.shape
n_p = n_tot // k_seeds
hr = h_arm.reshape(n_p, k_seeds, H, d)
out = np.zeros((n_p, 3), dtype=np.float64)
for pi in range(n_p):
sticks, ranks, steps = [], [], []
for si in range(k_seeds):
traj = hr[pi, si]  # (H, d)
u = to_sphere(traj)
# 1. Залипание относительно префилла t=0 на последней четверти генерации
sticks.append(float(np.mean(u[int(0.75 * H):] @ u[0])))
# 2. Эффективный ранг матрицы косинусного сходства траектории (H x H)
G = np.clip(u @ u.T, -1.0, 1.0)
ev = np.linalg.eigvalsh(G)
ev = ev[ev > 1e-9]
p = ev / np.sum(ev)
ranks.append(float(np.exp(-np.sum(p * np.log(p)))))
# 3. Средний косинус соседних шагов (гладкость траектории)
steps.append(float(np.mean(np.sum(u[1:] * u[:-1], axis=1))))
out[pi] = [np.mean(sticks), np.mean(ranks), np.mean(steps)]
return out


def compute_lens_battery(A: np.ndarray, B: np.ndarray, w_norm: np.ndarray | None = None,
wu_proj: np.ndarray | None = None) -> dict[str, float]:
"""Набор метрик между букетами A (ref) и B (target) одного промпта."""
res = {}
# 1. Сферические (без весов RMSNorm)
As, Bs = to_sphere(A), to_sphere(B)
res["sph_mmd_lin"] = mmd_lin(As, Bs)
res["sph_chamfer"] = chamfer(As, Bs, cap=256)
res["sph_bures"] = bures_w2(As, Bs)
sp_a, sp_b = spectral(As), spectral(Bs)
res["sph_d_pr_u"] = sp_b["pr_u"] - sp_a["pr_u"]
res["sph_spec_w1"] = spec_w1(sp_a["lam"], sp_b["lam"])

    # 2. В пространстве реального RMSNorm модели (то, что видят веса следующего слоя)
    if w_norm is not None:
        Ar = apply_qwen_rmsnorm(A, w_norm)
        Br = apply_qwen_rmsnorm(B, w_norm)
        res["rms_mmd_lin"] = mmd_lin(Ar, Br)
        res["rms_chamfer"] = chamfer(Ar, Br, cap=256)
        res["rms_bures"] = bures_w2(Ar, Br)

        # 3. В подпространстве топ-64 сингулярных векторов W_U (проекция в логиты)
        if wu_proj is not None:
            Aw = Ar @ wu_proj.T  # (n_pts, 64)
            Bw = Br @ wu_proj.T
            res["wu64_mmd_lin"] = mmd_lin(Aw, Bw)
            res["wu64_chamfer"] = chamfer(Aw, Bw, cap=256)
            res["wu64_bures"] = bures_w2(Aw, Bw)
    return res


def analyze_stage(bundle_dir: Path, stage: str, layers: list[int]) -> dict:
"""Полный анализ букетов FP / Q8 / Q4 с шумовым полом и калибровкой чувствительности α."""
files = {a: bundle_dir / f"tlj_{stage}_{a}.npz" for a in ARMS}
missing = [str(p) for p in files.values() if not p.exists()]
if missing:
raise SystemExit(f"НЕТ ПУЧКОВ (сначала ./run_one.sh tl_gen ... --stage {stage}): {missing}")

    bs = {a: dict(np.load(files[a])) for a in ARMS}
    n_tot, H, nl, d = bs["FP"]["h"].shape

    # Определяем k_seeds и список снятых слоёв из артефакта gen или метаданных
    gen_art_candidates = [
        OUT_DIR / f"sb8_trajlens_gen_{stage}.json",
        bundle_dir / f"tlj_{stage}_meta.json",
    ]
    gen_meta = None
    for cand in gen_art_candidates:
        if cand.exists():
            gen_meta = json.loads(cand.read_text())
            break
    assert gen_meta is not None, f"Не найден JSON-артефакт генерации ни в одном из: {gen_art_candidates}"
    k_seeds = int(gen_meta["k_seeds"])
    saved_layers = [int(x) for x in gen_meta["layers"]]
    assert len(saved_layers) == nl, f"layers в meta ({saved_layers}) != shape[2] ({nl})"
    assert n_tot % k_seeds == 0, f"n_tot={n_tot} не делится на k_seeds={k_seeds}"
    n_prompts = n_tot // k_seeds

    # Загружаем базис (веса RMSNorm и SVD W_U), если он построен
    basis_path = bundle_dir / "tlj_basis.npz"
    basis = dict(np.load(basis_path)) if basis_path.exists() else {}
    wu_vh64 = basis["w_u_vh"][:64].astype(np.float64) if "w_u_vh" in basis else None

    _log(f"analyze_stage({stage}): N={n_prompts}, K={k_seeds}, H={H}, d={d}, "
         f"saved_layers={saved_layers}, basis={'yes' if basis else 'no'}")

    results_by_layer = {}
    all_diff_keys = []
    all_q4_diffs = []  # (n_prompts, total_metrics) для единого maxT_wild по всему семейству

    for L in layers:
        assert L in saved_layers, f"Запрошен слой L={L}, но в бандле есть только {saved_layers}"
        li = saved_layers.index(L)

        # Подбираем правильный вектор весов RMSNorm для слоя L
        w_norm = None
        norm_tag = "none"
        if basis:
            if L == 24 and "final_norm" in basis:
                w_norm = basis["final_norm"].astype(np.float64)
                norm_tag = "final_norm"
            elif f"in_ln_{L}" in basis:
                w_norm = basis[f"in_ln_{L}"].astype(np.float64)
                norm_tag = f"in_ln_{L}"
                if L == 23:
                    _log("WARN: L=23 — это выход предпоследнего слоя (используется in_ln_23, а не final_norm)")

        wu_here = wu_vh64 if (L in (23, 24) and wu_vh64 is not None) else None

        # Собираем дедуплицированные букеты (n_prompts, 1 + K*(H-1), d)
        bq = {a: build_prompt_bouquet(bs[a]["h"][:, :, li, :].astype(np.float64), k_seeds) for a in ARMS}

        # Внутритраекторные метрики (n_prompts, 3)
        geo = {a: traj_geo_metrics(bs[a]["h"][:, :, li, :].astype(np.float64), k_seeds) for a in ARMS}

        # Считаем парные значения по промптам: e8 = M(FP, Q8), e4 = M(FP, Q4), noise = M(FP_half1, FP_half2)
        per_prompt_e8, per_prompt_e4, per_prompt_noise = {}, {}, {}
        half_k = k_seeds // 2
        assert half_k >= 2, f"k_seeds={k_seeds} слишком мало для split-half шумового пола"

        for pi in range(n_prompts):
            m8 = compute_lens_battery(bq["FP"][pi], bq["Q8"][pi], w_norm=w_norm, wu_proj=wu_here)
            m4 = compute_lens_battery(bq["FP"][pi], bq["Q4"][pi], w_norm=w_norm, wu_proj=wu_here)

            # Шумовой пол: расщепление сидов внутри FP (сохраняем дедуплицированный t=0 + по half_k сидов)
            h_fp_pi = bs["FP"]["h"][pi * k_seeds:(pi + 1) * k_seeds, :, li, :].astype(np.float64)
            fp_h1 = np.concatenate([h_fp_pi[:1, 0, :], h_fp_pi[:half_k, 1:, :].reshape(-1, d)], axis=0)
            fp_h2 = np.concatenate([h_fp_pi[:1, 0, :], h_fp_pi[half_k:2 * half_k, 1:, :].reshape(-1, d)], axis=0)
            mn = compute_lens_battery(fp_h1, fp_h2, w_norm=w_norm, wu_proj=wu_here)

            # Добавляем траекторные метрики (разность относительно FP)
            for idx_g, gname in enumerate(("traj_cos_stick", "traj_geo_eff_rank", "traj_step_cos")):
                m8[gname] = float(geo["Q8"][pi, idx_g] - geo["FP"][pi, idx_g])
                m4[gname] = float(geo["Q4"][pi, idx_g] - geo["FP"][pi, idx_g])
                # Для шумового пола траекторных метрик — разность между половинами сидов FP
                g_h1 = traj_geo_metrics(h_fp_pi[:half_k], half_k)[0, idx_g]
                g_h2 = traj_geo_metrics(h_fp_pi[half_k:2 * half_k], half_k)[0, idx_g]
                mn[gname] = float(g_h2 - g_h1)

            for k_m in m4:
                per_prompt_e8.setdefault(k_m, []).append(m8[k_m])
                per_prompt_e4.setdefault(k_m, []).append(m4[k_m])
                per_prompt_noise.setdefault(k_m, []).append(mn[k_m])

Используйте код с осторожностью.
# Калибровка чувствительности α ∈ {0.05, 0.10, 0.25} на реальном Q4 (только для расстояний)
alphas = (0.05, 0.10, 0.25)
alpha_calib = {m_name: {} for m_name in per_prompt_e4}
for alpha in alphas:
bq_mix = (1.0 - alpha) * bq["Q4"] + alpha * bq["FP"]
gain_by_m = {m_name: [] for m_name in per_prompt_e4 if not m_name.startswith("traj_")}
for pi in range(n_prompts):
mmix = compute_lens_battery(bq["FP"][pi], bq_mix[pi], w_norm=w_norm, wu_proj=wu_here)
for m_name in gain_by_m:
# Положительный gain = расстояние до FP уменьшилось при подмешивании alpha*FP
gain_by_m[m_name].append(per_prompt_e4[m_name][pi] - mmix[m_name])
for m_name, gains in gain_by_m.items():
st = paired(np.asarray(gains, dtype=np.float64))
alpha_calib[m_name][f"alpha_{alpha:.2f}"] = {
"t": round(st["t"], 3),
"n_pos": st["n_pos"],
"detectable": bool(st["t"] > 3.0 and st["n_pos"] >= math.ceil(0.75 * n_prompts)),
}
layer_summary = {}
for m_name in per_prompt_e4:
v8 = np.asarray(per_prompt_e8[m_name], dtype=np.float64)
v4 = np.asarray(per_prompt_e4[m_name], dtype=np.float64)
vn = np.asarray(per_prompt_noise[m_name], dtype=np.float64)
d48 = v4 - v8  # прирост искажения при переходе Q8 -> Q4
st4 = paired(v4)
st8 = paired(v8)
st48 = paired(d48)
stn = paired(vn)
# Отношение сигнала Q4 к шумовому полу FP-vs-FP
snr_vs_floor = abs(st4["mean"]) / max(abs(stn["mean"]) + 2.0 * stn["se"], 1e-12)
# Монотонность по дозе: |mean(Q4)| > |mean(Q8)| и большинство промптов сдвинуты в одну сторону
monotone = bool(abs(st4["mean"]) > abs(st8["mean"]) and st48["n_pos"] >= math.ceil(0.70 * n_prompts))
layer_summary[m_name] = {
"norm_tag": norm_tag,
"Q8": st8,
"Q4": st4,
"Q4_minus_Q8": st48,
"noise_floor_fp_split": stn,
"snr_vs_floor": round(float(snr_vs_floor), 3),
"monotone_dose": monotone,
"alpha_sensitivity": alpha_calib.get(m_name, {}),
}
all_diff_keys.append(f"L{L}:{m_name}")
all_q4_diffs.append(v4)
results_by_layer[f"L{L}"] = layer_summary
# Единая поправка max-T (Westfall–Young) по всему семейству проверенных (слой × метрика)
D_mat = np.column_stack(all_q4_diffs)  # (n_prompts, M_total)
p_adj_all = maxT_wild(D_mat, B_boot=4000)
ranking = []
for idx, full_key in enumerate(all_diff_keys):
l_key, m_name = full_key.split(":", 1)
entry = results_by_layer[l_key][m_name]
entry["p_maxT_wild"] = round(float(p_adj_all[idx]), 5)
ranking.append({
"metric": full_key,
"t_Q4": round(float(entry["Q4"]["t"]), 3),
"t_Q4_vs_Q8": round(float(entry["Q4_minus_Q8"]["t"]), 3),
"snr_vs_floor": entry["snr_vs_floor"],
"p_maxT_wild": entry["p_maxT_wild"],
"monotone": entry["monotone_dose"],
"alpha10_ok": entry["alpha_sensitivity"].get("alpha_0.10", {}).get("detectable", None),
})
# Сортируем кандидатов по t-статистике разделения Q4 vs Q8 (именно способность различать дозы!)
ranking.sort(key=lambda x: abs(x["t_Q4_vs_Q8"]) if np.isfinite(x["t_Q4_vs_Q8"]) else -1.0, reverse=True)
return {
"stage": stage,
"n_prompts": n_prompts,
"k_seeds": k_seeds,
"H": H,
"ranking_by_dose_separation": ranking[:25],
"by_layer": results_by_layer,
}

---

### Три контрольных вопроса, на которые этот прогон сразу ответит на `disc` (`N=32`)

После того как агент прогонит этот код на `disc`, посмотрите всего на три столбца в `ranking_by_dose_separation`:

1.  **`alpha10_ok == True`:** какие метрики реально видят **10% подмешивания чистого сигнала FP в Q4** (`alpha_0.10`). Всё, где `False`, можно сразу выкинуть из дальнейших экспериментов с фильтрами — этот прибор слишком грубый для тонкой динамической фильтрации.
2.  **`snr_vs_floor > 3.0`:** где расхождение `Q4` против `FP` хотя бы в 3 раза выше естественного разброса сидов `FP` (`noise_floor_fp_split`).
3.  **Сравнение `wu64_*` vs `rms_*` vs `traj_*`:** если наверху таблицы окажутся `wu64_*` (проекция в пространство `W_U`) или `traj_cos_stick`, значит ваша гипотеза о частотно-динамическом разделении сигнала и шума подтверждается на уровне измерительного прибора, и можно переходить к тестированию онлайн-фильтра (например, пороговой фильтрации в базисе `W_U` или Калмана по шагам) на `hold` (`N=24`).

<FollowUp>
Нужно ли добавить аналогичный **`selftest` для новых функций** (`apply_qwen_rmsnorm`, `build_prompt_bouquet`, `traj_geo_metrics` и проверка оси `maxT_wild` на несимметричных данных), чтобы закрыть всё по вашему протоколу `AGENTS.md п.11d`?
</FollowUp>
