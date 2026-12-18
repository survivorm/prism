# PROMPT TZ_T41_2_ARCH_REVIEW_R1 — ревью архитектурного ТЗ T4.1-2 (фокус: оптимальность использования ядра)

## ШАГ 0 (страховка от пустой доставки)
Первым действием выполни:
```
cat /home/survivor/work/prism/docs/dynamic/PROMPT_TZ_T41_2_ARCH_REVIEW_R1.md
```
Если файл пустой или отсутствует — СТОП, ничего не пиши, выведи STOP_EMPTY_PROMPT.

## Задача
ОТКРЫТОЕ ревью `docs/TZ_T4_1_2_arch.md` (архитектурное ТЗ клетки T4.1-2 — фильтр-нуль
кросс-члена MA-split). Фокус ревью по требованию оператора: **оптимальность
использования ядра `prism/`** — что правильно унесено в ядро (D1–D3), что должно
быть в ядре, но не унесено, что унесено избыточно (over-extraction), что
переиспользуется из существующего ядра (§2.2 — реально ли всё это есть и
зовётся без дублирования), и **обвязка** (§3 — known-answer тесты, гейты,
trackio): нет ли over/under-engineering. НЕ ревью чисел (числа в TZ v1.6
зафиксированы и не трогаются) и НЕ ревью физики T4 (пре-рег исходов (i)–(iv)
не обсуждается).

## Содержимое того, о чём речь (RULES_CORE §7 — не угадывай, сверяй)

### Модули ядра (ls prism/, по состоянию на 18.12)
```
artifact_io.py backend.py behavior.py bridge.py cache_io.py cache.py
calibration.py cheap_invariants.py docs_number_gate.py dose.py esg.py
exp38_hi_common.py explog.py field.py holonomy.py __init__.py
interventions.py invariants.py jacobian.py json_utils.py jstruct.py
kinetic.py layer_selection.py lopo.py noise.py nulls_and_stats.py
operator_checks.py p_algebra.py permutation.py pipeline.py profiles.py
review.md spectral.py svd_bundle.py tag.py topology.py transport.py
```

### Функции затронутых модулей (grep "^def ", 18.12)
```
prism/field.py:      vpath(u,hn)  _unit(P)  rho_t(P,k)  dcurve(P,kk,stat)
                     acf_moments(x,K)  f_dc(x)  ra_split(u,hn)
                     cross_acf(a,b,K)  degen(vcurve,toks)  jclean(o)
                     sha256_file(path)  _selfcheck()
prism/nulls_and_stats.py:  spearman(a,b)  binom_sf(k,n,p)  u_curve(Om,grid)
                     operator_null(Om,X,kind,rng)  mp_upper_edge(p,n)
                     mp_lambda_max_mc(p,n,B,rng)  reduction_control(...)
                     paired_bootstrap(docs,stat_fn,B,seed,ci)
                     permutation_test(observed,null_values,alternative)
                     resolution_floor(metric_fn,docs,subsamples,reps,seed)
prism/permutation.py:  permutation_max_statistic(...)  generate_null(
                     base_values, edit_values, metric_fn, n_permutations, seed)
                     cluster_based_permutation(...)
prism/explog.py:       class ExpLog
prism/artifact_io.py:  dump_json_atomic(obj, path, indent=1)
prism/invariants.py:   dataclass Invariant(identity, modules, check, status, note)
                     registry INVARIANTS; run_invariants(seed)
```

### Правила ядра (docs/RULES_CORE.md + prism/review.md — выжимка)
- **П.1 «Повторяемое уносится в ядро»:** одна и та же логика во **втором**
  скрипте = перенос в `prism/` в том же коммите, а не третий экземпляр.
- **§В review.md «Если нужной функции нет»:** добавить в `prism/` (не в скрипт):
  чистые функции без путей и модели. Обязательны: docstring с источником (ТЗ/§),
  known-answer-кейс с ответом, зафиксированным ДО данных, строка в карте.
- **§Б review.md п.2:** каждая переносимая функция получает known-answer-кейс
  и мутационную пару; реестр — `invariants.py::INVARIANTS`.
- **§Б review.md п.3:** опубликовавший артефакт скрипт не правится (перенос —
  в новую ревизию).
- **П.2 «Ядро обязано быть свежее скриптов»:** при миграции — сравнить
  поведение с самым свежим экземпляром, а не с докстрингом ядра.
- **П.6:** общий код пишется в ядре; починка в скрипте = детектор долга.

### Ключевые факты задачи (чтобы ревью не угадывало контекст)
- T4.1-1 (завершена, артефакт опубликован) считает `C(k,W)` = кросс-член
  MA-split `s=smooth_ma(u,W), r=u−s` на 64 доках. Её `pair_stats` живёт в
  `experiments/t4/t4_1_cross.py` (не в ядре); её `smooth_ma` — AST-сплайн из
  `experiments/e61_70/exp64_A5_thread.py` (не в ядре).
- T4.1-2 должна: тот же сплит на Фурье-суррогате того же ряда (первичный
  фильтр-нуль, сохраняет периодограмму S_x), blk/AR (вторичный), unit-test
  белого входа с closed form; сравнение per-k профиля `C(k)` (ΣC инвариантна
  к совместной перестановке пар ⇒ не тестовая статистика).
- `prism/permutation.py::generate_null` — paired label-swap null (другой
  объект, не Фурье-суррогат). Фурье-суррогата в ядре НЕТ (проверено 18.12).
- В ядре нет ни `smooth_ma`, ни FFT-времени-ряду суррогата, ни `C(k,W)`-машины.

## Что проверить (обязательный минимум)
1. **D1 `smooth_ma` → field.py:** обоснован ли перенос правилом (второй
   экземпляр)? Не дублирует ли что-то уже в `field.py` (vpath/dcurve/acf_moments
   — нет, но проверь)? Правильно ли выбран модуль (field.py vs новый)?
2. **D2 `fourier_surrogate` → новый prism/surrogates.py:** один экземпляр
   (T4.1-2) — ядро сейчас или ждать второго (rule 1 строгий)? Новый модуль на
   одну функцию — уместен или втиснуть в существующий (field.py? noise.py —
   там torch+noise-floor, другой объект)? Есть ли в ядре что-то, чем можно
   собрать Фурье-суррогат без нового кода (spectral.py — спектр Якобианов,
   не временного ряда; проверь)?
3. **D3 `ma_cross_term` → новый prism/masplit.py:** T4-специфично — не
   over-extraction? Альтернатива: оставить в скрипте T4.1-2 (копия pair_stats
   T4.1-1)? Что оптимальнее по правилам?
4. **§2.2 переиспользование:** сверить каждое имя с реальными сигнатурами выше.
   Есть ли в ядре функция, которую ТЗ НЕ зовёт, хотя должна (например,
   `paired_bootstrap` для CI профилей, `resolution_floor`, `permutation_test`)?
   Есть ли в списке то, чего в ядре НЕТ (галлюцинация ТЗ)?
5. **§3 обвязка:** known-answer тесты (3.1) — полные? (в частности: есть ли
   тест на то, что Фурье-суррогат сохраняет S_x ТОЧНО, и мутационная пара по
   §Б review.md п.2?) Гейты (3.2) — всё ли обязанное AGENTS.md на месте?
   trackio (3.3) — соответствует ли формату AGENTS.md (run name, t=0 config,
   stage-точки, finished_at+status, atexit crash)?
6. **Вопросы Q1–Q7** в конце ТЗ — ответь на каждый (принял/спорю с аргументом).
7. **Всё остальное**, что видишь в ТЗ как нарушение правил ядра/обвязки —
   замечание [MAJOR|MINOR|NIT].

## Формат вывода (КРИТИЧЕСКИ ВАЖНО)
Файл `docs/dynamic/TZ_T41_2_ARCH_REVIEW_R1.md`:
1. **Первый записывающий вызов** создаёт файл: заголовок, строка
   `VERDICT: PROVISIONAL`.
2. Каждое замечание — отдельный append. Формат: `F<N> [MAJOR|MINOR|NIT]
   <объект> — <ожидалось / что есть> → <фикс или вопрос к автору>`.
3. Секция «Ответы на Q1–Q7» (коротко, по одному пункту).
4. Итог: финальная `VERDICT: PASS|REVISE|FAIL`.
5. **Последняя строка файла** = маркер `T41_2_ARCH_REVIEW_R1_DONE`.
6. Файл ≤ 180 строк. В stdout — только 3–5 строк итога + маркер.
   Широкие таблицы ЗАПРЕЩЕНЫ (прогрессия смертей на лимите вывода, AGENTS.md).

## Разрешённые действия
- Чтение файлов репо (prism/*, docs/TZ_T4_1_2_arch.md, docs/TZ_add_4-8.md
  §4.3/§4.5, docs/RULES_CORE.md, prism/review.md, experiments/t4/t4_1_cross.py,
  AGENTS.md).
- `grep`, `wc -l`, `sha256sum`. Короткие read-only python-однострочники
  (импорт модулей ядра, вызов функций на малых входах) — только для проверки
  сигнатур/поведения, НЕ гонять эксперименты.
- Ничего в репо кроме `docs/dynamic/TZ_T41_2_ARCH_REVIEW_R1.md` НЕ менять.
- Бюджет: ≤ 18 tool-вызовов суммарно (каждый bash/read/write = 1).
  Перебор → пиши файл с тем, что есть + VERDICT + маркер.

## Критерии STOP
- Не можешь прочитать ТЗ → STOP_READ.
- Сомнение в определении, не зафиксированном в TZ v1.6 → F? [MINOR] «TZ молчит».
