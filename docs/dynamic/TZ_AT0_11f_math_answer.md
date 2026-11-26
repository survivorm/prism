# ТЗ AT0_11f — math: «приход к ответу» — CE истинного продолжения по окнам (условие → решение)

**Машина:** AT0_11f (новый эксперимент, не ревизия). **Данные:** 8 math-доков пула
(`data/pool_exp27b_20261006.json`, 256 токенов каждый). **Исполнитель:** одна модель, один
скрипт, один прогон.

**Идея (мемо WHERE_NEXT §5):** math — самый «ответоподобный» домен (AT0_11 E: CE 1.27–1.55
против 2.3–3.7 у chat/wiki). Для math-дока «истинное продолжение» ближе всего к «ответу
задачи». Структура дока (декодировано): **условие в первой половине (позиции 0–127),
решение/ответ во второй (128–255)** (math:0: «Solution:» ~позиция 140, ответ «34 = r²» —
хвост). Вопрос: **насколько модель увереннее в решении (ответе), чем в условии, и это
дискретный readout (только L23) или накопление по глубине?**

**Важно (проверено в смоук-разведке):** модель 24 слоя, `hidden_states` — 25 элементов.
jcache «L23» = `hidden_states[24]` = **final-normed последний слой = собственный выход
модели** (raw lens @ Eᵀ = logits, CE 0.46). jcache «L22» = `hs[23]` (предпоследний,
near-uniform ~11.2). Поэтому raw lens с правильной картой (L → hs[L+1]) сам по себе даёт
профиль «дискретный readout»: near-uniform на L6–L22, confident на L23.

## 1. Наблюдаемые

- **Forward:** `Qwen/Qwen3.5-0.8B`, eager, **f32**, `output_hidden_states=True`, 256 токенов
  (весь док). 8 math-доков.
- **Readout (raw lens, как AT0_11/AT0_11b):** `CE_raw(L, p) = -log softmax(hs[L+1](p) @ Eᵀ)[ids[p+1]]`
  для p=0..254, L ∈ {6,12,18,19,22,23} (карта L → hidden_states[L+1]). На L23 это собственный
  выход модели. E = `model.language_model.embed_tokens.weight` (lm_head связан с embed).
- **Окна (a priori, фиксированное позиционное деление, без парсинга контента):**
  **condition = позиции [0,128)** (128), **solution = позиции [128,255)** (127).
- **Ключевая статистика:** `Δ(L) = mean_{docs, p∈cond} CE_raw(L,p) − mean_{docs, p∈sol} CE_raw(L,p)`
  (пул по 8 math-докам). **Δ > 0 = модель увереннее в решении, чем в условии.**

## 2. Нуль (D1 — нуль того же масштаба, что статистика = среднее по докам)

Перестановка позиций внутри дока (сиды `1100 + doc_idx`, doc_idx 0..7, **B=200**): на каждом
розыгрыше b переставляем 255 значений CE-ряда дока, condition = первые 128, solution =
последние 127, `Δ_i(b) = mean_cond(i,b) − mean_sol(i,b)`, пул `Δ_pooled(b) = mean_i Δ_i(b)`.
- `null_mean_sd` = sd(Δ_pooled, ddof=1) — **правильная шкала (sd среднего)**.
- `null_mean_p99_abs` = 99-й перцентиль |Δ_pooled|.
- Контроль масштаба (C5): `null_perdoc_sd / null_mean_sd ≈ √8` (0.75..1.30).

## 3. Блоки и a priori правила (вердикт на L23, профиль по слоям)

- **A (SOLUTION_EASIER):** `SOLUTION_EASIER` если `Δ(L23) > null_mean_p99_abs(L23)`, иначе
  `NO_SOLUTION_EDGE`. (Модель увереннее в решении, чем в условии, на readout.)
- **B (L23_ONLY vs EARLY_AVAILABLE):** `EARLY_AVAILABLE` если ∃ L ∈ {6,12,18,19,22} с
  `z(L) > 1` (Δ(L) значимо **положительно** — модель увереннее в решении уже на
  промежуточном слое); иначе `L23_ONLY` (дискретный readout, как AT0_11 A: преимущество
  решения только на L23). **Отрицательный z (решение СЛОЖНЕЕ условия) НЕ считается
  «доступным»** (это свойство ранних слоёв, а не «решение доступно»). Публикуются per-layer
  Δ(L), z(L) + `early_positive_z_layers`.
- **C (отчёт):** per-layer `Δ(L)`, `z(L)`, `CE_cond(L)`, `CE_sol(L)` (raw lens), + `n_docs=8`.

## 4. Контроли (гейты; нарушение = ABORT, вердиктов нет)

- **C1 (пул):** 8 math-доков, каждый 256 токенов; `pool_fp`-контроль — md5 первых 16 токенов
  каждого math-дока (сверить с записанными в артефакте; детерминизм пула).
- **C2 (структура):** 8 доков, S=256, 6 слоёв, все CE конечны (no NaN/Inf), `CE ≥ 0`.
  `max_ce` сообщается для прозрачности, **без верхней границы**: CE = −log P(true) не
  ограничен ln(V) — если raw readout уверенно ошибается (P(true) ≪ 1/V), CE > ln(V)
  (наблюдено max_ce ≈ 16 на средних слоях — свойство плохого readout, не дефект).
- **C3 (провенанс readout):** raw lens на L23 (`hs[24] @ Eᵀ`) == собственные logits модели
  (`out.logits`), max|diff| ≤ 1e-4 (доказывает, что readout корректен: raw lens на L23 —
  это и есть выход модели).
- **C5 (масштаб нуля):** для каждого слоя `null_perdoc_sd / null_mean_sd ∈ [0.75, 1.30]`.

## 5. Проведение

- Скрипт: `experiments/_audit_checks/at0_11f_math_answer.py` (forward ~45 с + нули, всего
  ~1–2 мин; ~4 ГБ RAM).
- Запуск ТОЛЬКО: `setsid nohup ./run_one.sh at0_11f ".venv/bin/python -u experiments/_audit_checks/at0_11f_math_answer.py" < /dev/null &`
  (лог `/tmp/at0_11f.log`, в конце `RUN_RC`; BUSY = читать лог, не перезапускать).
- trackio: run name `at0_11f_r1`, group EXPERIMENT, import в try/except (trackio сломан
  `ImportError httpx`), поле `trackio {ok, error}` в артефакт.
- Смоук: `AT0_11F_MAXDOCS=2` — C3/C5 report-only, `status: SMOKE`, вердиктов нет.

## 6. Артефакт

`results/_audit_checks/at0_11f_math_answer.json` (`dump_json_atomic`, маркер
`AT0_11F_DONE`). Обязательные поля:
- `status: ok`, `machine: AT0_11f`, `subrevision: r1`, `nd: 8`, `B: 200`,
  `fa_layers: [6,12,18,19,22,23]`, `S: 256`, `windows: {condition: [0,128], solution: [128,255]}`,
  `controls` (C1–C3, C5 + `gates` bool-карта).
- `block_A`: `delta_L23`, `null_mean_p99_abs_L23`, `z_L23`, `verdict` (SOLUTION_EASIER /
  NO_SOLUTION_EDGE), `rule`.
- `block_B`: per-layer `{delta, z, null_mean_sd, null_mean_p99_abs}`, `verdict`
  (L23_ONLY / EARLY_AVAILABLE), `rule`.
- `block_C` (отчёт): per-layer `{delta, z, CE_cond, CE_sol}` (raw lens).
- `verdicts`: `{A_solution: <>, B_depth: <>}`.
- `prereg` (путь+sha ТЗ), `sources` (model, embed sha, pool, script sha), `note`
  (a priori окна, raw lens, карта L→hs[L+1], L23 = выход модели), `trackio {ok, error}`,
  `started_at`, `finished_at`, `duration_s`, `script_sha256`, `marker`.

## 7. После прогона (в том же коммите)

- `docs/dynamic/AT0_11_WHERE_NEXT.md`: §5 (AT0_11f) — выполнено + вердикты; «Далее: AT0_12».
- `docs/dynamic/AT0_10_11_METHOD_AUDIT.md` — НЕ трогать (AT0_11f вне аудита; отдельный
  эксперимент).
- CJK-гейт; `tools/gate_all.sh` rc=0; коммит явными путями.

**Маркер ТЗ:** `AT0_11F_TZ_DONE`
