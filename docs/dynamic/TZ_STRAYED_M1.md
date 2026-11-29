# TZ STRAYED M1 — гейт CL3 (`n_samples` и friends, `tools/strayed_params_check.py`)

**Ревизия v1.1** (2026-11-29): TZ-ревью REVISE (1 MAJOR, 5 MINOR, 7 NIT) —
все применены: MAJOR-1 (layers: строгий префикс L + стрелка; голые числовые
ключи — НЕ слои, exec-подтверждено ложным RC=1 на e2_argmin_stability.json),
MINOR-2 (AST: +Constant-str/keyword.arg — уже в скрипте), MINOR-3 (run name
без expNN — зафиксированное допущение), MINOR-4 (зависимости: hashlib/
subprocess/dump_json_atomic), MINOR-5 (лимит ≤300 строк), MINOR-6 (spot-check:
конкретные артефакты), NIT-7–13 (token_set-тип, RC-приоритет, знаменатель RC=2,
K/k-политика, n_samples-приоритет имён, +K-отклонение, --model none).

**Ревизия v1.0** (2026-11-29). Ранбук: `docs/dynamic/STRAYED_RUNBOOK.md`
(задача M1, табл. №27; закрывает класс CL3). Протокол: AGENTS.md (само-аудит,
run_one.sh, trackio, ревью-лупы).

## 0. Цель
Класс CL3: «параметр в `params` артефакта ≠ реально использованному». Инструмент
сканирует strayed-артефакты, чьи `params` содержат `n_samples`/`layers`/
`token_set`/`K`, и сверяет: (i) заявленное, (ii) фактическое (длина массивов /
ключи слоёв / размерности), (iii) AST-оценку использования в продюсерском
скрипте. RC=1 только при расхождении заявленного и фактического;
inconclusive (не удалось вычислить фактическое) — в отчёт, не в RC.

**Отклонение от ранбука (NIT-12):** ранбук называет 3 поля (n_samples и
friends); TZ проверяет 4: `+K` — расширение (K — самое частое поле params в
стрейд-артефактах, 33 из 57 релевантных).

## 1. Входы (disk-only)
- Артефакты: `results/*.json` + `results/_audit_checks/*.json` (recursively нет —
  два уровня), читаются как dict; без `params` (dict, непустой) — пропускаются.
- Поля в `params` для проверки: ровно `{n_samples, layers, token_set, K}`;
  остальные поля params не трогаем.
- Продюсерский скрипт: из `provenance.script_path` (отн. путь от ROOT) если
  существует; иначе из `provenance.script_sha256` — поиск по
  `experiments/**/*.py` и `tools/*.py` (sha256-матч, ≤60 с); не найден →
  AST-чек = `inconclusive` (в отчёт, не в RC).

## 2. Правила «фактического» (по полю; всё, что не вычислилось — `inconclusive`)
- **layers** (list[int] или list[str]): фактическое = множество номеров слоёв
  из ключей вложенных dict-секций артефакта (рекурсия ≤4 уровня, ключи str),
  **строго по паттернам**: `L(\d+)` (с префиксом L) и `L?\d+->L?\d+` (стрелка,
  напр. "6->12"). **Голые одиночные числовые ключи НЕ слои** (MAJOR-1): в
  реальных артефактах голые числа — K/step-значения (exec: e2_argmin_stability
  имеет ключи 8/32/64/128 в /per_k_layer; exp6_l18_snr — 4/8/16/32/64 — K);
  паттерн `L?(\d+)` (L опционален) дал ложный RC=1 на e2_argmin_stability.json.
  Для DECLARED-значений голые числа/`6`/`6->12` принимаются (это declaration);
  observed — только строгие. Расхождение = симметричная разница declared vs
  observed непустая И observed непустой; observed пуст — inconclusive.
- **K** (int): фактическое — в порядке приоритета: (a) поле верху
  `K`/`k` в том же dict-уровне, где `params`; (b) длина списка в поле
  `token_set`/`tokens`/`top_k`; (c) `n_positions`/`n_draws`. Первое вычисленное
  берём; совпало с declared → pass; несовпало → mismatch. (K/k-политика,
  NIT-10: фактическое принимает и `k` нижнего регистра — это проверка
  СОДЕРЖИМОГО; AST-использование считает только точный `K` (см. §3) —
  алиас `k` может дать dead_param_candidate при pass, это сигнал, не RC.)
- **n_samples** (int): фактическое — (a) **точные имена** (приоритет, NIT-11):
  `n_docs`/`n_positions`/`n_draws` (int верху); top-level list'ы с точными
  именами `samples`/`docs`/`positions` (len); (b) **fallback** — top-level
  list, чьё имя содержит `sample`/`doc`/`position` (первое в порядке dict;
  риск: `sample_weights`-класс — на текущих 72 артефактах ложных mismatch 0,
  зафиксировано в ревью). Не вычислилось → inconclusive.
- **token_set**: declaration как list; фактическое = len топ-уровневого
  `token_set`/`tokens`, если он существует как list; **не list (string) →
  inconclusive** (NIT-7; на текущих данных 3 из 57 релевантных артефактов —
  string: exp27_noise_floor/exp38e_MK_diagnostic/exp17_fd_gate_v2 — поле
  проверяется только на наличие в params). params.token_set сам по себе не
  проверяется на длину — это и есть declaration.
- Пороги: exact match только; никаких tol (целые).

## 3. AST-оценка использования (в продюсерском скрипте)
- `ast.parse`; собираем по четырём типам узлов (MINOR-2, exec-подтверждено,
  что ast.Name НЕ видит строки-ключи): `ast.Name` (id), `ast.Attribute`
  (attr), `ast.keyword` (arg — именованные аргументы, напр.
  `n_samples=N_SAMPLES`), `ast.Constant` со str-значением из FIELDS
  (dict-ключи, напр. `'layers': LAYERS`, `params.get("K")`).
- `used = true` если имя встречается ≥1 раза в любом из этих узлов.
- `used = false` (dead-param кандидат) → помечаем `dead_param_candidate: true`
  (не RC: false-positives возможны; сигнал для человека). К-политика (NIT-10):
  `k` нижнего регистра НЕ считается использованием `K` (регистра точная).
  Если скрипт не найден → `ast: inconclusive`.

## 4. Артефакт
`results/_audit_checks/params_check.json` (dump_json_atomic):
- `machine = "strayed_params_check"`, `machine_subrevision = "r1"`;
- `scanned`: int (артефактов с params), `with_relevant_fields`: int;
- `checks`: list по каждому (артефакт, поле):
  `{artifact, field, declared, actual, status: pass|mismatch|inconclusive,
  ast_used: true|false|inconclusive, dead_param_candidate: bool}`;
- `mismatches`: list (те, где status=mismatch) — коротко;
- `dead_param_candidates`: list;
- `provenance`: script_path, script_sha256, git_commit, started_at/
  finished_at, duration_s; device "cpu (disk-only)" (B6-образец, _at-суффикс).
- **Стоп-критерий:** если mismatches > 0 — НЕ «чинить» артефакты; зафиксировать
  в сводке (правки артефактов = решение заказчика, CL3-политика).

## 5. Скрипт `tools/strayed_params_check.py`
- CLI: `python3 tools/strayed_params_check.py [--out PATH] [--root PATH]`;
  дефолт ROOT = parent(tools/); **приоритет RC (NIT-8)**: RC=2 (parse-ошибок
  > 10%) проверяется ПЕРВЫМ (даже если mismatches > 0); затем RC=1 —
  mismatches > 0; иначе RC=0.
- **Знаменатель RC=2 (NIT-9)**: доля от ВСЕХ сканированных .json-файлов
  (2 уровня, без кэшей), не только «с params».
- Зависимости (MINOR-4, полный список): stdlib `json, ast, re, os, sys, time,
  argparse, hashlib` (sha256-поиск скрипта) + `subprocess` (git_commit) +
  `tools/artifact_io.dump_json_atomic` (ранбук-правило 2, обязателен).
  Без numpy/torch.
- Размер: ≤300 строк (MINOR-5; исходные ≤150 нереалистичны — референс-реализация
  ~250).
- trackio: НЕ в самом скрипте (инструмент, не эксперимент) — trackio-обёртка
  на запуске (run_one.sh + trackio_run.py, как у B6).

## 6. Запуск (официальный)
`./run_one.sh m1_params_check "python3 experiments/trackio_run.py
strayed_params_check_r2 --rev r2 --seed 0 --device cpu --model none --
.venv/bin/python tools/strayed_params_check.py --out
results/_audit_checks/params_check.json"`

- **Run name без префикса expNN (MINOR-3, зафиксированное допущение):** M1 —
  гейт-инструмент (disk-only, без CPU-forward), не эксперимент; AGENTS
  `expNN_<имя>_r{rev}` — для экспериментов. Ревизия в имени: trackio 0.45.1
  при повторном init с тем же именем создаёт дубль — перепуск после
  правки скрипта = `strayed_params_check_r2` (r1 — промежуточный прогон
  пре-ревью скриптом, не засчитывается; зафиксировано в сводке).
- `--model none` (NIT-13): disk-only инструмент, модель не используется.

## 7. Сводка `docs/dynamic/STRAYED_M1_RESULT.md`
- Вердикт: `params_check_{pass|fail}_{N}mismatches`;
- Таблица: mismatch (артефакт, поле, declared, actual) + dead-param кандидаты;
- Строки для заказчика (артефакты, требующие правки params — если есть);
- Провенанс + git-блок; маркер `M1_DONE` в конце.

## 8. Приёмка
1. `params_check.json` на диске; machine r1; все поля §4.
2. RC и `mismatches` согласованы (RC=1 ⇔ mismatches > 0, при RC=2 ≠ 0).
3. Spot-check (конкретные артефакты, MINOR-6, оба существуют — exec-проверено):
   (a) `results/e2_argmin_stability.json` — `layers` (declared [6,12,18,22,23];
   фактическое по строгим L-ключам); (b) `results/exp01_coherence_v6.pinned.json`
   — `n_samples` (declared 8). Пересчитать вручную — совпадает с артефактом.
4. Скрипт: CJK-гейт, зависимости §5 (без numpy/torch), ≤300 строк, assert на
   RC-логику (приоритет RC=2).
5. Канон (paper/ref-exp/strayed_experiments/strayed_TZ) не тронут.
6. Trackio-run `strayed_params_check_r2` (status ok, config с revision/
   script_sha; `--model none`).

## 9. Запреты
- Не править params в артефактах (только фиксировать mismatch).
- Не вводить tol/округления (exact).
- Не сканировать кэши (`*_jcache*`, `*.npz`, `results/archive/`).
- Sомнение в правиле «фактического» → `inconclusive` + запись в сводку,
  не «как-нибудь».

## 10. Провенанс
TZ-файл, скрипт, артефакт, сводка — свои; git_commit на момент запуска;
script_sha256; started/finished.
