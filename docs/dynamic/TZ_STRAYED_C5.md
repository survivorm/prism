# TZ STRAYED C5 — E-11a: численный ранг J^(p) при K=32
> **v1.1 (2026-11-28):** TZ-ревью R1 REVISE (2 MAJOR + 4 MINOR + 3 NIT) — применено:
> MAJOR-1 (имя артефакта `results/exp11a_rank_recalc.json` в §4), MAJOR-2
> (`PRISM_CALIB_REQUIRE_PIN` — имя из calibration.py:23), MINOR-1 (пин уже
> сгенерирован 2026-11-28 — закоммитить, не перегенерировать), MINOR-2 (171/324:
> оба счётчика — pre-run фикс), MINOR-4 (память ~4–5 GB), NIT-1 (sorted(topk)).
> **ВОЗРАЖЕНИЕ по MINOR-3 (trackio под .venv):** системный python3 на этой машине
> ИМЕЕТ trackio 0.45.1 (`python3 -c "import trackio"` → OK; докстринг
> trackio_run.py предписывает системный python3); живой C4-r2-лог (запущен
> `python3 experiments/trackio_run.py ...`) содержит `Created new run` —
> обёртка работает. Оставлено `python3`.
> Ревью: docs/dynamic/TZ_STRAYED_C5_REVIEW.md.


## 0. Контекст
Runbook `docs/dynamic/STRAYED_RUNBOOK.md`, задача C5 (очередь №9).

Карточка E-11a (docs/ref-exp.md:1208, вывод 2): «KL(dr4) = KL(dr32) **bitwise** на всех
слоях/направлениях: численный ранг J^(p) при K=32 ≤ 4 (float32)».
Запись strayds (docs/strayed_experiments.md:2333): «опровергнуто своим артефактом (171 из
324 записей расходятся, max|Δ| = 0.082 = ×2.9)» — «bitwise» ложно.

Вопрос C5: какой у J^(p) численный ранг на самом деле? Правило (runbook): если ранг = K
(32) почти везде (≥90 %) при обоих порогах (1e-8·σ_max и 1e-10·σ_max) — вывод 2 снимается
как тривиальный и переформулируется: «KL(dr4) = KL(dr32) на уровне численного шума при
полном ранге».

## 1. Проверенные факты (до TZ)
1. **J^(p) в кэше/артефакте НЕТ.** `results/exp11a_defrag_fidelity.json` (211 КБ, tracked,
   mtime Nov 10) содержит только скаляры per (layer, sample, perturbation, scale):
   KL_true_{raw,gf,dr4,dr8,dr16,dr32}, TV, cos, top1/5. Полей J^(p)/SVD/σ/ранг — 0
   (проверено: grep-подсчёт "Jp"/"rank"/"sigma"/"svd" = 0; структура записей выдана).
2. **Оригинальные 4 сэмпла НЕ воспроизводимы.** Пин
   `data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n4__min24__max48__plain.json` отсутствует
   (оригинальный прогон 2026-11-05 с max_length=48, min_length=24, n=4, K=32 — pin не
   закоммичен; `load_calibration_data` без пина читает поток Hub — недетерминированно).
   **Статус на 2026-11-28 (pre-run):** пин сгенерирован локально (fp пула
   0e5ad41d648c83bd, 4 wiki-текста S=48/48/42/48), untracked — закоммитить как есть,
   НЕ удалять/перегенерировать (поток Hub недетерминирован).
   ⇒ точная верификация «этих 4 сэмплов» невозможна — фиксируется как ограничение;
   структурный вопрос (ранг J^(p) как свойство (слой, контекст)) проверяется на новом
   детерминированном пуле.
3. **Скрипт оригинала** `experiments/e11_20/exp11a_defrag_fidelity.py` (tracked):
   J = `compute_jacobian_for_tokens(m, layer, ids, attn, token_set)` [K,D] (один
   batched-backward, grad_outputs=eye(K), is_grads_batched — `prism/jacobian.py:432`),
   p_tokens = softmax(logits[token_set]), **J_p = `softmax_jacobian(J, p_tokens)` =
   p[:,None]·(J − J̄_p)** (`prism/jacobian.py:457`); token_set = top-K(logits последнего
   токена sample 0); слои {6,12,18}; fp32, torch, seed 42.
4. **Аудит-факт для части 1**: 171/324 записей JSON с KL(dr4) ≠ KL(dr32), max|Δ| = 0.082
   (из strayds; перепроверяется частью 1 дословно). **Выявлено C5 (pre-run):**
   171 — это count при порге |Δ| > 1e-6 (ровно 171); строгий счёт (Δ ≠ 0.0) даёт
   324/324 (все записи отличаются на уровне fp32-шума), max|Δ| = 0.082077 (совпадает
   с 0.082). Часть 1 публикует оба счёта + распределение порогов.

## 2. Данные (sources)
- `results/exp11a_defrag_fidelity.json` (tracked) — часть 1 (disk-only).
- `data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n4__min24__max48__plain.json` — **пин**
  (сгенерирован 2026-11-28 pre-run, fp 0e5ad41d648c83bd; коммит в том же коммите —
  правило
  docstring `load_calibration_data`: «Сгенерируйте пин с PIN_WRITE_ENV=1 один раз и
  закоммитьте его»). 4 текста wiki, min 24 / max 48 токенов — те же параметры, что
  оригинал.
  Генерация идемпотентна (write под `if texts is None`) — существующий пин
  НЕ перезаписывается.
- `/data/Qwen/Qwen3.5-0.8B` (локальная HF-копия, 1.7 GB, mtime Aug 21).
- `experiments/e11_20/exp11a_defrag_fidelity.py` + `prism/jacobian.py` (tracked) —
  функции дословно.

## 3. Алгоритм (скрипт `experiments/_audit_checks/c5_exp11a_rank.py`)
### Часть 1 — disk-only верификация «bitwise» (из JSON):
- per запись (324 = 3 слоя × 108): Δ = KL_true_dr4 − KL_true_dr32;
  n_diff_nonzero (строго, Δ ≠ 0.0); n_diff_above_1e6 (порог 1e-6 — критерий аудита,
  выявлен C5: даёт ровно 171); распределение порогов |Δ| > 1e-8..1e-2;
  max|Δ|; top-5 по |Δ| (layer, perturbation, scale, Δ); ratio = KL(dr4)/KL(dr32)
  (где > 0); медиана |Δ|.
- Сверка с аудитом: n_diff_above_1e6 = 171 (ровно) и max|Δ| = 0.082 (± 5 %);
  расхождение → запись в сводку, не STOP.
### Часть 2 — пересчёт J^(p) и ранг (CPU-прогон):
1. `samples = load_calibration_data(model, max_length=48, min_length=24, n_samples=4)`
   (пин из §2; fail-loud если пин не найден — `PRISM_CALIB_REQUIRE_PIN=1`
   (имя в коде: prism/calibration.py:23)).
2. `m = AutoModelForCausalLM.from_pretrained(..., torch.float32, eager).eval()`;
   `torch.manual_seed(42)`; `torch.set_num_threads(12)`.
3. token_set = sorted(topk-32(logits последнего токена samples[0])) — дословно
   оригинал (sorted важен: порядок строк J).
4. per layer ∈ {6,12,18} × sample ∈ 4:
   - `J = compute_jacobian_for_tokens(m, layer, ids, attn, token_set)` [32, 1024] f32;
   - `p_tokens = softmax(logits[0,-1,token_set])`;
   - `J_p = softmax_jacobian(J, p_tokens)` [32, 1024] f32;
   - **SVD (fp64 upcast)**: σ_1..σ_32 = svd(J_p) (np.linalg.svd на f64-копии —
     rank-вопрос не должен зависеть от f32-rounding SVD-алгоритма; σ_max f32 и f64
     совпадают в пределах ~1e-6 — зафиксировать оба);
   - ранг: `rank_1e8` = count(σ > 1e-8·σ_max), `rank_1e10` = count(σ > 1e-10·σ_max)
     (pороги runbook'а); контекст: `rank_1e4` = count(σ > 1e-4·σ_max) (смысловой
     f32-уровень) — публикуется, но НЕ входит в verdict-правило;
   - σ-спектр: все 32 значения (полные float) в артефакт; σ_tail = σ_5..σ_32;
     ratio σ_5/σ_1, min σ/σ_max.
5. **Вердикт (пре-рег, правило runbook дословно)**: доля пар (layer, sample) с
   rank_1e8 = 32 И rank_1e10 = 32 (из 12): ≥ 90 % (т.е. ≥ 11 из 12; 10 из 12 = 83 % < 90)
   → **`full_rank_trivial`** (вывод 2 тривиален: переформулировка runbook'а);
   иначе → **`rank_structure`** (ранг-структура подтверждена — вывод 2 жив в своей
   формулировке «ранг ≤ 4»).
6. Сводка `docs/dynamic/STRAYED_C5_RESULT.md`: таблица части 1 (171/324, max|Δ|, top-5),
   таблица части 2 (12 пар: σ_1, σ_4, σ_5, σ_32, rank_1e8/1e10/1e4), вердикт + правило,
   ограничение (новый пул, не оригинальные 4 сэмпла — пин отсутствует), trackio,
   provenance.

## 4. Приёмка (runbook C5)
- **Артефакт: `results/exp11a_rank_recalc.json`** (имя дословно runbook C5;
  dump_json_atomic, allow_nan=False).
- ранг по слоям и (sample-)«направлениям» при обоих порогах + распределение — в
  артефакте;
- правило ≥90 % применено числом (X из 12 пар);
- STOP-ветка runbook'а: «если J^(p) в кэше нет — зафиксировать и предложить вариант
  «снять вывод 2» (решение заказчика)» — фиксируется (§1.1) и НЕ является стопом:
  J^(p) вычислима (оригинальный пайплайн + детерминированный пин) — вопрос решается
  пересчётом; решение заказчика требуется только если заказчик хочет верификацию
  ИМЕННО оригинальных 4 сэмплов (те невоспроизводимы — §1.2).

## 5. Провенанс (meta)
script_sha256, sources (json + пин + sha256 каждого; модель — путь + mtime), git_head,
started_at/finished_at, status, machine = `exp11a_rank_recalc` r1, machine_note
(r1 — первый прогон; часть 2 — пересчёт J^(p): в кэше нет (проверено); оригинальные
сэмплы не пиннованы ⇒ новый пин n4/min24/max48 — структурная проверка), model,
K=32, D=1024, слои, seed=42, device cpu, n_threads=12, torch версия, part1 (171/324
сверка), part2 (12 пар σ/ранги), verdict + rule.
json через `tools/artifact_io.dump_json_atomic` (allow_nan=False).

## 6. Запуск (ТОЛЬКО run_one.sh + trackio-обёртка — урок C1)
- Пин: уже сгенерирован (2026-11-28, fp 0e5ad41d648c83bd) — **закоммитить существующий
  файл как есть ДО запуска прогона** (детерминизм); НЕ удалять/перегенерировать.
- `setsid nohup ./run_one.sh exp11a_rank_r1 "python3 experiments/trackio_run.py exp11a_rank_r1 --rev r1 --seed 42 --model Qwen/Qwen3.5-0.8B -- .venv/bin/python experiments/_audit_checks/c5_exp11a_rank.py" &`
- Trackio: run name `exp11a_rank_r1`; stage-маркеры `[C5] STAGE <имя> t=<wall_s>`
  в лог (per слой+sample: jac, svd; лог = source of truth, DB — backfill); finish —
  обёртка.
- Ожидаемая длительность: ~5–15 мин (12 × (prefix + forward + batched-backward [32,1024])
  на S=24–48, 12 cores; SVD 32×1024 — мс). Память: пик ~4–5 GB (fp32-веса 0.8B ≈ 3.2 GB + графы/активации backward).
- Лог: /tmp/exp11a_rank_r1.log. В конце — `C5_DONE`.
- Память до лонча: avail ≥ 10 GB (гейт run_one.sh); ОДИН CPU-прогон за раз — C4
  должен завершиться до лонча C5 (проверять ps/лог).

## 7. Стоп-критерии
1. Пин не сгенерирован/не найден при PRISM_CALIB_REQUIRE_PIN=1 → STOP.
2. Сбой Jacobian (ошибка batched-backward, NaN) → STOP (записать).
3. Часть 1: n_diff@1e-6 ≠ 171 (± 5 %) или max|Δ| > 0.086 → не STOP, но запись в
   сводку как расхождение источников (pre-run: оба совпали — 171 ровно, 0.082077).
4. Если verdict = rank_structure — решение по переформулировке вывода 2 — за
   заказчиком (сводка публикует оба варианта).

## 8. Правила
- AGENTS.md: self-audit ДО запуска (чек-лист), run_one.sh только, trackio (7.2),
  p.6 (эффект-size: σ_5/σ_1 — величина, не механизм), p.10 (машина r1; store = json +
  пин — mtime до прогона), CJK-гейт.
- Канон (paper.md, ref-exp.md, strayeds) не трогать.

## 9. Чистка
После коммита: TZ-ревью/промт-файлы C5 — sweep >48 ч.
