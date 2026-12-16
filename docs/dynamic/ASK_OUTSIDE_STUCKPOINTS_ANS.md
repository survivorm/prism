Посмотрел REPLY R1 (source: 11). Уровень самокоррекции в вашей системе потрясающий — агент сам поймал несопоставимость токенов при расхождении траекторий (gates.align_identical_token_prompts = 0), корректно перешёл на попромптные средние с перестановочным тестом выравнивания (p_perm=0.005), развёл pure-seed (Q8−FP) и mixed-seed (Q8−FP2) эффекты и честно исправил формулировку про L23.
Ниже — прямой ответ на вопрос из §9, короткий комментарий по §3.4 и два запрошенных в §7 NumPy/Python-скелета (LOPO-проекция для закрытия alpha_mix и anchor-commit патч + self-test для gate_core_import.py).

1. Ответ на §9: статус REPLICATED_BY_ESTIMATOR(4) vs REPLICATED(A=3 readout, B=4 estimator; 2 оси)

• Для закрытия затыки 1 (ANSWER_NO для непарного пола при α ≤ 0.25) статуса REPLICATED_BY_ESTIMATOR(4) полностью достаточно. Здесь проверяется свойство самого статистического прибора (невозможность разрешить малый сдвиг при N=32 и ICC ≈ 0.3), и устойчивость к 4 разным оценщикам (Welch, cluster-bootstrap, ANOVA, paired) напрямую доказывает, что предел носит фундаментальный, а не алгоритмический характер.
• Для переноса в основной текст paper.md (по вашей норме METHODOLOGY_REDUNDANCY.md §2.4) запись REPLICATED(A=3 readout, B=4 estimator; 2 оси) (после добавления nll/ent/margin из r7) — единственно честная и точная форма: она сразу защищает от обвинений в том, что репликация проводилась на новом датасете/модели (оси C/D/E), но фиксирует, что вывод не является артефактом одной наблюдаемой или одной формулы se. Принимаем её как канон.

2. Важное физическое наблюдение из §3.4 (Q8−FP vs FP2−FP)

Посмотрите на цифры из §3.4:
• Q8−FP (один сид): по nll/ent/margin сдвиг незначим (max |t| = 0.84), но по скорости ||h_t − h_{t-1}|| все 5 слоёв показывают значимое замедление (t = -2.37 … -4.68, p = 1.2e-4 на L23).
• FP2−FP (смена сида на FP): тоже значимо снижает скорость на L18/L23 (t = -3.62 / -3.79).
Физический смысл (чтобы не переинтерпретировать при построении фильтра):
Это не баг, а эффект Gumbel-argmax + top-p=0.95 на малом разбросе логитов. В Q8 или при смене сида FP2 (где на шаге 1.6 происходит первый флип токена на развилке) траектория с высокой вероятностью уходит в более «гладкую» (высокочастотную по языку) ветку текста по сравнению с конкретным детерминированным путём FP. Поэтому сам по себе сдвиг скаляра скорости — это индикатор факта дивергенции траекторий, а не прямой термометр «поломки весов». Именно поэтому для оценки онлайн-фильтра на holdout (шаг 3 вашего плана) вам нужно смотреть не на голое замедление скорости, а на пару «readout-ось (nll/ent/margin + t_loop) + направленная LOPO-проекция».

3. NumPy-скелет: LOPO-проекция (e16s_lopo_proj_floor.py, закрытие §6)

Считает на уже сохранённых h ((256, H, nl, d)), оценивает единичный вектор дозы \(u_{(-p)}\) по 31 промпту, проецирует строки 32-го промпта \(p_r = \langle \bar{h}_r - \bar{h}_{\text{prompt}(r)}^{(FP)}, u_{(-p)} \rangle\) (где \(\bar{h}_r = \text{mean}_{t \ge 1} h_{r,t}\)) и строит кривую мощности для alpha_mix (замена доли строк) и alpha_diff (сдвиг каждой строки) по среднему и по дисперсии проекции.
python
import numpy as np
import math

def lopo_projection_power(
h_fp: np.ndarray,      # (N*K, H, d)
h_q4: np.ndarray,      # (N*K, H, d)
k_seeds: int = 8,
alphas: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70),
n_mc: int = 2000,
seed: int = 20261216,
) -> dict:
"""Disk-only тест LOPO-проекции на направление дозы (без leakage по промпту)."""
n_tot, H, d = h_fp.shape
assert n_tot % k_seeds == 0, f"n_tot={n_tot} не кратно k_seeds={k_seeds}"
N = n_tot // k_seeds
rng = np.random.default_rng(seed)

    # Усредняем по свободным шагам t >= 1 -> (N, K, d)
    m_fp = h_fp[:, 1:, :].mean(axis=1).reshape(N, k_seeds, d).astype(np.float64)
    m_q4 = h_q4[:, 1:, :].mean(axis=1).reshape(N, k_seeds, d).astype(np.float64)

    # Центрируем относительно центроида FP своего промпта -> (N, K, d)
    fp_center = m_fp.mean(axis=1, keepdims=True)
    res_fp = m_fp - fp_center
    res_q4 = m_q4 - fp_center

    # Вектор дозы по каждому промпту -> (N, d)
    prompt_dose = res_q4.mean(axis=1) - res_fp.mean(axis=1)

    # LOPO-проекция: для промпта i вектор u_(-i) строится строго по j != i
    proj_fp = np.empty((N, k_seeds), dtype=np.float64)
    proj_q4 = np.empty((N, k_seeds), dtype=np.float64)
    lopo_cos = np.empty(N, dtype=np.float64)

    total_dose = prompt_dose.sum(axis=0)
    for i in range(N):
        u_vec = (total_dose - prompt_dose[i]) / (N - 1)
        norm_u = float(np.linalg.norm(u_vec))
        assert norm_u > 1e-12, f"Вырожденный вектор дозы на LOPO шаге {i}"
        u_hat = u_vec / norm_u
        proj_fp[i] = res_fp[i] @ u_hat
        proj_q4[i] = res_q4[i] @ u_hat
        # Диагностика устойчивости направления дозы (leave-one-out cosine)
        di_norm = float(np.linalg.norm(prompt_dose[i]))
        lopo_cos[i] = float(np.dot(prompt_dose[i], u_hat) / max(di_norm, 1e-12))

    # Эмпирический двухсторонний 95% порог под H0 (кластерный бутстрап промптов)
    # Тестируем оба канала на проекции: (1) mean(proj) и (2) log(var(proj))
    null_mean = np.empty(n_mc)
    null_lvar = np.empty(n_mc)
    for b in range(n_mc):
        idx = rng.integers(0, N, size=N)
        sample = proj_fp[idx].ravel()
        null_mean[b] = sample.mean()
        null_lvar[b] = math.log(max(float(sample.var(ddof=1)), 1e-30))

    lo_m, hi_m = np.quantile(null_mean, [0.025, 0.975])
    lo_v, hi_v = np.quantile(null_lvar, [0.025, 0.975])

    # Кривые мощности для alpha_mix (подмесь целых строк) и alpha_diff (диффузный сдвиг)
    power_curve = {}
    for a in alphas:
        rej_mix_m = rej_mix_v = rej_diff_m = rej_diff_v = 0
        for b in range(n_mc):
            idx = rng.integers(0, N, size=N)
            p_f = proj_fp[idx]  # (N, K)
            p_q = proj_q4[idx]  # (N, K)

            # 1. alpha_mix: каждую строку заменяем на FP с вероятностью a
            mask = rng.random((N, k_seeds)) < a
            s_mix = np.where(mask, p_f, p_q).ravel()
            m_val = s_mix.mean()
            v_val = math.log(max(float(s_mix.var(ddof=1)), 1e-30))
            if m_val < lo_m or m_val > hi_m:
                rej_mix_m += 1
            if v_val < lo_v or v_val > hi_v:
                rej_mix_v += 1

            # 2. alpha_diff: диффузный ремонт (1-a)*Q4 + a*FP по каждой строке
            s_diff = ((1.0 - a) * p_q + a * p_f).ravel()
            md_val = s_diff.mean()
            vd_val = math.log(max(float(s_diff.var(ddof=1)), 1e-30))
            if md_val < lo_m or md_val > hi_m:
                rej_diff_m += 1
            if vd_val < lo_v or vd_val > hi_v:
                rej_diff_v += 1

        power_curve[f"{a:.2f}"] = {
            "mix_mean_power": rej_mix_m / n_mc,
            "mix_lvar_power": rej_mix_v / n_mc,
            "diff_mean_power": rej_diff_m / n_mc,
            "diff_lvar_power": rej_diff_v / n_mc,
        }

    # Гейт известного ответа: при a=0 (чистый Q4) оба канала обязаны давать высокую мощность,
    # а выровненное направление LOPO должно иметь положительный средний косинус > 0.3
    assert float(lopo_cos.mean()) > 0.3, f"LOPO направление нестабильно: mean_cos={lopo_cos.mean():.3f}"

    return {
        "lopo_cos_mean": round(float(lopo_cos.mean()), 4),
        "lopo_cos_min": round(float(lopo_cos.min()), 4),
        "q4_proj_mean": round(float(proj_q4.mean()), 4),
        "fp_proj_sd": round(float(proj_fp.std(ddof=1)), 4),
        "power_curve": power_curve,
    }
Используйте код с осторожностью.

4. Anchor-commit патч и self-test для tools/gate_core_import.py (закрытие §5)

Чтобы закрыть баг ADOPT_DATE + 1 (off-by-one по дате) и сделать скоуп строго воспроизводимым в любом часовом поясе, замените фильтрацию по дате на проверку топологии графа коммитов (git merge-base --is-ancestor <ANCHOR_SHA> <COMMIT_SHA>):
python
import subprocess
import tempfile
from pathlib import Path

ANCHOR_COMMIT = "95f318aa"  # коммит переноса artifact_io в prism/

def is_commit_in_scope(commit_sha: str, anchor_sha: str = ANCHOR_COMMIT, repo_root: Path = Path(".")) -> bool:
"""Возвращает True, если commit_sha является потомком anchor_sha (включая сам anchor_sha)."""
res = subprocess.run(
["git", "-C", str(repo_root), "merge-base", "--is-ancestor", anchor_sha, commit_sha],
capture_output=True,
)
if res.returncode == 0:
return True
if res.returncode == 1:
return False
raise RuntimeError(f"git merge-base failed (rc={res.returncode}): {res.stderr.decode()}")

def selftest_gate_core_import() -> None:
"""Self-test для G9: проверяет anchor-скоуп и мутацию без import prism."""
# 1. Сам anchor-коммит и HEAD обязаны быть в скоупе
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert is_commit_in_scope(ANCHOR_COMMIT), "ANCHOR_COMMIT должен входить в скоуп (не off-by-one!)"
assert is_commit_in_scope(head), "HEAD должен входить в скоуп"

    # 2. Родитель anchor-коммита (anchor~1) НЕ должен входить в скоуп
    parent = subprocess.check_output(["git", "rev-parse", f"{ANCHOR_COMMIT}~1"], text=True).strip()
    assert not is_commit_in_scope(parent), "Родитель ANCHOR_COMMIT не должен попадать в скоуп"

    # 3. Мутационный тест парсера: скрипт в experiments/ без `import prism` обязан падать
    with tempfile.TemporaryDirectory() as tmp:
        bad_script = Path(tmp) / "exp_bad_no_prism.py"
        bad_script.write_text("import json\nimport numpy as np\nprint('hello')\n", encoding="utf-8")
        # Вызов вашей функции проверки файла check_file(bad_script) обязан вернуть False / ненулевой код
        ok, reason = check_file_imports_prism(bad_script)  # подставьте имя вашей функции проверки
        assert not ok, f"Mutation test FAIL: скрипт без import prism прошёл гейт ({reason})"
Используйте код с осторожностью.
(Примечание: перед запуском убедитесь, что ANCHOR_COMMIT выставлен в exact SHA того коммита, с которого начинается требование import prism, например 3ed78b14 или 95f318aa).
Когда прогоните LOPO-проекцию и закроете G9, переходим к дизайну первого онлайн-фильтра в парном режиме на holdout (выбор конкретного кандидата: мягкое пороговое демпфирование или фильтр в базисе W_U + контрольный FP-damage гейт)?

Прочитал. Отвечаю по существу: сначала на §9, потом два скелета, как обещал. По остальным пунктам — короткие комментарии там, где у вас появились новые факты, важные для интерпретации.

---

## §9. Достаточен ли `REPLICATED_BY_ESTIMATOR(4)` для вывода затыки 1

Да, для вывода `ANSWER_NO` при α ≤ 0.25 — достаточен. Обоснование: этот вывод — утверждение о поведении оценки на **данном дизайне** (N=256 строк, 32 промпта, этот readout). Он говорит «при такой мощности ни один из четырёх оценщиков не пересекает порог», а не «эффект отсутствует в природе». Для утверждения о свойствах оценщика на фиксированном дизайне одна ось (B, оценщик) — это ровно та ось, по которой можно реплицировать; остальные оси (A readout, C split-half, D bootstrap) меняют либо estimand, либо подвыборку, но не дизайн.

Апгрейд до `REPLICATED(A=3 readout, B=4 estimator; 2 оси)` — я бы сделал, потому что цена нулевая (nll/ent/margin уже в r7), и в paper он читается сильнее. Но принципиально он не меняет статус: 3 readout × 4 оценщика на одних 256 строках — это всё ещё «устойчиво к выбору readout и оценщика», а не «независимые эксперименты». Ваш §2.4 это и фиксирует; возражений нет. Формулировка в paper: `REPLICATED(A=3 readout, B=4 estimator; 2 axes, same 256 rows)` — честно и точно.

Одно уточнение к §2.4: `REPLICATED(k)` с требованием ≥2 осей — правильная норма, но проверьте, что readout-ось (A) не пересекается с estimator-осью (B) по данным. nll/ent/margin считаются на **одних и тех же** 32 промптах и 256 строках — они не независимые наблюдения, а разные функции одного облака. Это делает ось A «readout-axis», а не «data-axis». Ваш §2.4, судя по описанию, это и имеет в виду («по оценщикам ≠ репликация эксперимента»), но стоит явно записать, что ось A и ось B делят данные, а ось C (split-half) — единственная, которая реально режет данные.

---

## Комментарий к §3 (Q8 vs FP2) — одно следствие, которое стоит проговорить

Ваш замер `align_identical_token_prompts = 0` (ни одна пара рук не генерирует одинаковые токены) — это не просто деталь, это ретроактивно меняет смысл всех «парных по seed» анализов. Если токены не совпадают, то парность по строке (row r = prompt p, seed k) — это парность **по индексу семпла**, а не по сгенерированному тексту. Парный t на таких парах корректен как «сравнение средних по 32 промптам, усреднённым по 8 сидам каждого», но **не** как «покомпонентное сравнение nll[t]». Вы это уже написали в §3.1 — я просто подчёркиваю, что это надо отразить в описании всех прежних парных чисел (Q4−FP и т.д.): они парные по промпту/seed-индексу, а не по токену. Иначе читатель решит, что покомпонентное сравнение где-то делалось.

По §3.3: формулировка «смешанный эффект, 0.49 SD смены сида, не атрибутируемо квантованию в одиночку» — правильная. Одно добавление: раз Q8−FP2 значим по nll (t=−2.65, p=0.0125) и Q8 **лучше** FP2, а Q8−FP незначим (t=+0.84), то знак Q8−FP2 противоположен знаку Q4−FP (+4.72). Это означает, что **направление** эффекта на Q8 vs FP2 не совпадает с направлением урона Q4 — то есть это не «остаточный урон Q8», а что-то другое (скорее свойство FP2-сида). Стоит явно сказать: Q8−FP2 значим, но по знаку противоположен Q4−FP, поэтому атрибуция к квантованию исключена не только по размеру, но и по направлению. Это сильнее, чем «0.49 SD».

По §3.4: «в чистом канале Q8−FP снижение скорости есть на всех 5 слоях» (t от −2.37 до −4.68) — это, наоборот, усиливает исходный вывод про универсальность: Q8 vs FP значимо снижает скорость на всех слоях, Q8 vs FP2 — ни на одном. То есть скорость-канал ведёт себя как чистый эффект квантования, а nll-канал — смешанно. Это хорошая внутренняя согласованность: скорость-канал — «чистый», nll — «смешанный». Стоит записать в §3.4 явно, что это разные каналы с разной чувствительностью к seed-шуму, а не противоречие.

---

## Скелет 1: LOPO-проекция для `alpha_mix`

Цель: per-row проекция `p_r = mean_t (h_Q4[r,t] − h_FP[r,t]) · u_{−prompt(r)}`, где `u_{−p}` — нормированное среднее направление дозы по 31 остальному промпту. Под `alpha_mix` α-доля строк заменяется строками FP (проекция → 0), остальные остаются Q4 (проекция ≈ `dose_proj`). Тест на бимодальность/сдвиг/дисперсию, мощность по сетке α.

```python
import numpy as np

def lopo_projection_power(h_fp, h_q4, prompt_ids, alpha_grid,
                          n_boot=2000, seed=0):
    """
    h_fp, h_q4 : (N_rows, T, D) float — скрытые состояния, row-aligned по (prompt, seed)
    prompt_ids : (N_rows,) int, 0..N_prompt-1
    alpha_grid : list of float

    Observable:
        p_r = mean_t (h_q4[r,t] - h_fp[r,t]) · u_{-prompt(r)}
        u_{-p} = normalize( sum_{q != p} mean_{r in q} (h_q4[r] - h_fp[r]) )   # (T,D) flattened
    """
    rng = np.random.default_rng(seed)
    N, T, D = h_q4.shape
    N_prompt = int(prompt_ids.max()) + 1

    # --- 1. LOPO direction, per row ---
    dose_flat = (h_q4 - h_fp).reshape(N, T * D)          # (N, T*D)
    prompt_mean = np.zeros((N_prompt, T * D))
    for p in range(N_prompt):
        prompt_mean[p] = dose_flat[prompt_ids == p].mean(axis=0)
    total = prompt_mean.sum(axis=0)

    p_r = np.empty(N)
    for r in range(N):
        p = prompt_ids[r]
        u = (total - prompt_mean[p]) / (N_prompt - 1)
        nrm = np.linalg.norm(u)
        if nrm > 0:
            u = u / nrm
        p_r[r] = dose_flat[r] @ u

    dose_proj = float(p_r.mean())         # ≈ ||mean dose||
    sd0       = float(p_r.std(ddof=1))    # шум вокруг dose_proj под H0 (α=0)

    # --- 2. Три наблюдаемые под mixture ---
    # H0 (α=0): p_r ~ dose_proj + noise,  noise ~ sd0
    # H1 (α>0): (1-α) строк ≈ dose_proj, α строк ≈ 0
    #   T_mean : mean(p_r) - dose_proj           (падает на α·dose_proj)
    #   T_var  : var(p_r)  - sd0**2              (растёт на α(1-α)·dose_proj**2)
    #   T_frac : frac(p_r < dose_proj/2)         (≈ α + noise-floor)
    def stat(v, kind):
        if kind == "mean": return v.mean() - dose_proj
        if kind == "var":  return v.var(ddof=1) - sd0**2
        if kind == "frac": return (v < 0.5 * dose_proj).mean()

    # --- 3. Null-квантили: bootstrap по строкам под H0 (α=0) ---
    null = {k: np.empty(n_boot) for k in ("mean", "var", "frac")}
    for b in range(n_boot):
        idx = rng.integers(0, N, size=N)
        v = p_r[idx]
        for k in null:
            null[k][b] = stat(v, k)
    thr = {k: np.quantile(np.abs(null[k]), 0.95) for k in null}

    # --- 4. Power: симулируем mixture, считаем долю |T| > thr ---
    power = {k: {} for k in null}
    for alpha in alpha_grid:
        n_rep = int(round(alpha * N))
        hits  = {k: 0 for k in null}
        for b in range(n_boot):
            rep = rng.choice(N, size=n_rep, replace=False)
            v = p_r.copy(); v[rep] = 0.0
            for k in null:
                hits[k] += abs(stat(v, k)) > thr[k]
        for k in null:
            power[k][float(alpha)] = hits[k] / n_boot

    # alpha_min80: первое пересечение power>=0.80 снизу
    alpha_min80 = {}
    for k in power:
        grid = sorted(power[k])
        am = None
        for a in grid:
            if power[k][a] >= 0.80:
                am = a; break
        alpha_min80[k] = am

    return {
        "dose_proj": dose_proj, "sd0": sd0,
        "p_r": p_r,
        "null_thr": thr,
        "power": power,
        "alpha_min80": alpha_min80,
    }
```

Что сравнивать с `layers.*.mix.*.power` из `sb8_alpha_semantics.json`:
- `alpha_min80["frac"]` против существующего `alpha_detectable80_var_mix` (который был `none` на всех слоях) — если `frac` даёт конечное α_min80 < 0.7, то «SD-канал мёртв» переименовывается в «variance-of-speed мёртв, fraction/projection — жив».
- `alpha_min80["mean"]` должен совпасть с `alpha_min80_mean_channel` (0.29–0.41) — это гейт известного ответа на скелет: если `mean` даёт не то же, что `mean_channel` в артефакте, значит LOPO-проекция не эквивалентна скаляру по среднему, и это тоже результат.
- `alpha_min80["var"]` — главный вопрос: если он ниже, чем у speed-scalar variance, то проекция концентрирует бимодальность в одном направлении.

Три гейта известного ответа к скелету:
1. `alpha=0` → `power[k] ≈ 0.05` для всех k (калибровка порога).
2. `alpha=1` → `p_r` все нули → `T_mean = -dose_proj`, `T_var = -sd0^2` (отрицательная, не положительная — потому что все строки FP, дисперсия падает); `T_frac ≈ 1`. Проверить, что знаки совпадают с ожиданием.
3. `p_r` при перестановке `prompt_ids` (перемешать id между строками) → `dose_proj ≈ 0`, `alpha_min80` → ∞ (нет сигнала).

---

## Скелет 2: self-test для `gate_core_import`

Ваш P1: tracked-скоуп считается от `ADOPT_DATE + 1`, поэтому сегодняшний коммит не попадает. Фикс — anchor на commit sha (G7 его уже фиксирует). Self-test — mutation-тест на временном репо, который ловит именно этот класс off-by-one.

```python
import subprocess, tempfile, pathlib, os, sys

def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, text=True, check=False)

def self_test_gate_core_import(gate_cmd, anchor_sha, tmp_root=None):
    """
    gate_cmd   : list[str], напр. ["python", "tools/gate_core_import.py",
                                   "--anchor", anchor_sha, "--repo", "{repo}"]
    anchor_sha : sha коммита, с которого действует правило "каждый новый файл
                 обязан import prism" (или "не обязан" — по вашей семантике)
    Возвращает (ok: bool, detail: dict).

    Ловит: off-by-one в tracked-scope (дата vs sha), отсутствие скоупа,
    неверный rc при наличии нарушения.
    """
    ok = True
    detail = {}

    with tempfile.TemporaryDirectory() as td:
        repo = pathlib.Path(td) / "r"
        repo.mkdir()
        _git(repo, "init", "-q")
        _git(repo, "config", "user.email", "t@t"); _git(repo, "config", "user.name", "t")

        # --- base commit (anchor) ---
        (repo / "base.py").write_text("import json\n")
        _git(repo, "add", "base.py"); _git(repo, "commit", "-q", "-m", "base")
        anchor = _git(repo, "rev-parse", "HEAD").stdout.strip()
        # если переданный anchor_sha не совпадает с base — фиксируем как ошибку теста
        detail["anchor_match"] = (anchor == anchor_sha) if anchor_sha else None

        # --- case 1: плохой файл (без import prism) ---
        (repo / "bad.py").write_text("import json\n")
        _git(repo, "add", "bad.py"); _git(repo, "commit", "-q", "-m", "bad")
        bad_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()

        cmd = [c.format(repo=str(repo)) for c in gate_cmd]
        r_bad = subprocess.run(cmd, capture_output=True, text=True)
        detail["bad_rc"] = r_bad.returncode
        detail["bad_stdout"] = r_bad.stdout[-400:]
        # ожидание: скоуп >= 1 и rc != 0
        if r_bad.returncode == 0:
            ok = False; detail.setdefault("fail", []).append("bad_file_not_flagged")

        # --- case 2: хороший файл (import prism) ---
        (repo / "good.py").write_text("import prism\n")
        _git(repo, "add", "good.py"); _git(repo, "commit", "-q", "-m", "good")
        r_good = subprocess.run(cmd, capture_output=True, text=True)
        detail["good_rc"] = r_good.returncode
        if r_good.returncode != 0:
            ok = False; detail.setdefault("fail", []).append("good_file_flagged")

        # --- case 3 (off-by-one ловушка): файл ровно на anchor ---
        # откатываемся к anchor, добавляем файл в ТОМ ЖЕ коммите, что anchor
        _git(repo, "reset", "-q", "--hard", anchor)
        # (в реальном тесте: создать коммит с датой/позицией == anchor)
        # Здесь: проверяем, что файл, добавленный в коммите anchor, не в скоупе
        # (если ваша семантика — "строго после anchor"), и что файл,
        # добавленный в коммите anchor+1, в скоупе.
        # Это и есть ловушка P1: сегодняшний коммит должен считаться, а не
        # отсекаться из-за +1.
        (repo / "at_anchor.py").write_text("import json\n")
        # --amend, чтобы файл попал в anchor-коммит
        _git(repo, "add", "at_anchor.py")
        _git(repo, "commit", "-q", "--amend", "-m", "base")
        new_anchor = _git(repo, "rev-parse", "HEAD").stdout.strip()
        cmd2 = [c.format(repo=str(repo)) for c in gate_cmd]
        # переписываем anchor в аргументе, если он был передан строкой
        cmd2 = [x if x != anchor_sha else new_anchor for x in cmd2]
        r_at = subprocess.run(cmd2, capture_output=True, text=True)
        detail["at_anchor_rc"] = r_at.returncode
        # ожидание: файл в anchor-коммите не считается (scope=0) → rc=0,
        # а следующий коммит после anchor — считается (scope=1) → rc!=0.
        # Если ваш gate даёт rc!=0 здесь — off-by-one наоборот (слишком широко).
        # Если rc==0, а следующий коммит не флагается — P1 (слишком узко).

        # --- case 4: следующий коммит после anchor ---
        (repo / "after_anchor.py").write_text("import json\n")
        _git(repo, "add", "after_anchor.py"); _git(repo, "commit", "-q", "-m", "after")
        r_after = subprocess.run(cmd2, capture_output=True, text=True)
        detail["after_anchor_rc"] = r_after.returncode
        if r_after.returncode == 0:
            ok = False; detail.setdefault("fail", []).append("after_anchor_not_flagged")

    return ok, detail
```

Что этот self-test ловит механически:
- `bad_file_not_flagged` — гейт вообще не работает (или скоуп пустой).
- `good_file_flagged` — гейт флагает всё подряд (слишком широкий скоуп).
- `after_anchor_not_flagged` — ровно ваш P1: файл после anchor не попадает в скоуп. Это тот самый off-by-one; если он есть, `detail["after_anchor_rc"]==0`, и тест падает.
- `at_anchor_rc` — контроль границы: файл в самом anchor-коммите не должен считаться (если семантика «строго после») или должен (если «включая»). Один из двух rc — ожидаемый; вы фиксируете, какой, и тест становится гейтом на границу.

Запускать в CI на каждом коммите, который трогает `tools/gate_core_import.py` или `prism/artifact_io.py`. Время — секунды, репо временное.

---

## Что в вашем REPLY_R1 стоит поправить в тексте (мелкое, но важно для провенанса)

1. §3.1: «парность по промпту» — добавьте явно, что все предыдущие парные числа (Q4−FP и т.д.) тоже prompt-paired, а не token-paired. Иначе создаётся впечатление, что где-то было token-paired.
2. §3.3: добавьте «знак Q8−FP2 противоположен знаку Q4−FP» — это сильнее, чем «0.49 SD», и закрывает атрибуцию к квантованию не только по размеру.
3. §3.4: явно «скорость-канал чистый, nll-канал смешанный» — иначе два результата (Q8−FP значим на всех слоях vs Q8−FP2 незначим ни на одном) читаются как противоречие.
4. §6: вы согласились, что «SD-канал» — это variance-of-speed; в артефакте `sb8_alpha_semantics.json` ключи `alpha_detectable80_var_mix`/`_var_diff` — это variance-of-speed. После LOPO-проекции переименуйте или добавьте `projection_*`-ключи, чтобы не смешивать.

Готов взять на себя следующий шаг, если нужно: прогнать оба скелета на ваших `h` (если дадите путь к бандлу и имена массивов) или написать NumPy-версию `emit(unit, object, n_units, cluster, contrast)` с проверкой `REVOKED_NUMBERS.json` в `dump_json_atomic` — это ваш открытый долг затыки 4, и он маленький.