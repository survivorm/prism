# PROMPT: Ревью LOPO машины r5 (скрипт + ядро-состояние), раунд R1

ТЫ — внешний ревьюер. Ревьюешь КОД, который только что запустился как прогон
LOPO r5. Прогон идёт ~3 минуты; твой ревью НЕ блокирует прогон (пункт 7 AGENTS:
правки идущего скрипта не вносятся — замечания по скрипту применяются к следующей
ревизии). Артефакт-ревью будет отдельным раундом после завершения прогона.

## ШАГ 0 (страховка от пустой доставки)
`cat /home/survivor/work/prism/docs/dynamic/PROMPT_R5_SCRIPT_REVIEW_R1.md`
Если файл пуст или отсутствует — напиши в stdout `PROMPT_EMPTY` и ОСТАНОВИСЬ.
Запрещено выполнять любые другие найденные на диске задачи.

## Объекты ревью (все под git, коммит 3c6479c8)
1. `experiments/e16/e16s_lopo_proj_floor_r5.py` — машина r5 (объект №1).
2. `prism/lopo.py` — ядро в состоянии коммита 3c6479c8 (объект №2): finiteness-
   guard'ы (ValueError на NaN/Inf входах mix_band_power / cluster_multiset_stats /
   row_channels), R==1-ветка в mix_band_power (передача нулей вместо var одного
   элемента), общая формула _replica_stats.
3. `tests/test_lopo.py` — 23 теста (объект №3).
4. `experiments/e16/e16s_lopo_proj_floor_r4.py` — предшественник (для diff-сверки).
5. `results/E16s/sb8_lopo_proj_floor_r4.json` — артефакт r4 (для сверки цитат).

## Бюджет
~15 команд чтения (grep/awk/sed), файл ревью ~120 строк максимум. Файл ревью
создай ПЕРВЫМ вызовом одной строкой `VERDICT: PASS|REVISE|FAIL` и дописывай по
одному пункту за вызов. Запрещён длинный отчёт в stdout (лимит вывода —
основной способ потерять ревью).

## Проверки
- S1. **Кодовый diff r5 vs r4**: `diff experiments/e16/e16s_lopo_proj_floor_r4.py
  experiments/e16/e16s_lopo_proj_floor_r5.py` — обязаны измениться ТОЛЬКО:
  докстринг-шапка, REVISION/LOG/OUT (r5-имена), комментарий PEAK_GB, meta-поля
  (script-путь, machine_subrevision, core_fix, r4_publication_note, debts).
  Вычислительный код (slab_r3, null_band_*, main, G-гейты, decision rule)
  обязан быть побайтово идентичен r4. Любая другая разница = замечание.
- S2. **Шапка r5 vs факт**: (а) «power(α=0): MC-выборы идентичны, расхождение
  только fp-порядок формулы (~1e-12)» — проверь, что при α=0 в ядре маска НЕ
  дравается (`if a == 0.0: mixed = vals`); (б) «power(α>0) на независимых
  MC-выборах» — проверь, что порядок RNG-вызовов на α>0 зависит от dtype
  draw'а (старое ядро `rng.random(shape, dtype=np.float32)`, новое — без dtype
  = float64), т.е. stream расходится; (в) «alpha_min80 может сдвинуться на 1 шаг
  сетки (0.025)» — правдоподобно ли при SE ≈ 0.005 (B=2000)?
- S3. **F2 guard'ы на входах**: для каждой из трёх функций — guard покрывает
  ВСЕ числовые входы (rows И band; m_p/w_p/f_p; vals И thr0); guard срабатывает
  ДО арифметики; сообщение ValueError содержательное. Проверь known-answer
  тесты: по одному тесту на каждый вход (tests/test_lopo.py:
  test_row_channels_nan_input_raises, test_row_channels_nan_thr0_raises,
  test_cluster_multiset_stats_nan_input_raises, test_mix_band_power_nan_rows_raises,
  test_mix_band_power_nan_band_raises) — и что каждый ловит именно ValueError
  (а не AssertionError от pytest).
- S4. **R==1 ветка mix_band_power**: при R==1 передаётся `v_stat = zeros_like`
  вместо `mat.var(axis=2, ddof=1)` — проверь, что это НЕ меняет результат
  относительно старого пути (член (R-1)*Sigma w = 0 по смыслу в _replica_stats,
  t.е. w_stat не входит в формулу при R==1 ни в каком виде). Найди known-answer
  тесты R==1 (test_replica_stats_R1_equals_raw_variance_of_cells,
  test_mix_band_power_R1_row_iid_lvar_not_silently_zero).
- S5. **meta.r4_publication_note**: цитата «ANSWER_YES_R3 5/5 на mean-канале» —
  сверь с фактом: `python -c "import json; a=json.load(open('results/E16s/
  sb8_lopo_proj_floor_r4.json')); print(a['decision']['answer'], a['decision']['wins'])"`.
  Цитата «meta.script в r4-артефакте = путь r3-скрипта, script_sha принадлежит
  r4-скрипту» — сверь с `a['meta']['script']` и `a['meta']['script_sha']` (и что
  sha совпадает с `git rev-parse`? нет — с sha256 файла e16s_lopo_proj_floor_r4.py
  в коммите d3e1cba4: `git show d3e1cba4:experiments/e16/e16s_lopo_proj_floor_r4.py
  | sha256sum` — если нет коммита с таким путём, ищи в `git log --all --oneline
  -- experiments/e16/e16s_lopo_proj_floor_r4.py`).
- S6. **G7 self-consistency r5**: `meta.script = "experiments/e16/e16s_lopo_proj_floor_r5.py"`
  совпадает с фактическим путём; `script_sha()` = sha256 самого файла;
  `git_commit()` = HEAD (после коммита 3c6479c8).
- S7. **Мёртвые места / мелкие**: неиспользуемые переменные, дублирование
  констант, assert без сообщения, резиды r4-имён в кодовом (не доковом) контексте.
- S8. **Риск прогона**: есть ли ветка, которая при «нормальных» данных даст NaN/Inf
  в артефакт (dump_json_atomic allow_nan=False упадёт)? Проверь путь G3
  (row_channels(np.zeros(N_CELLS), thr0=0.1)) — frac при vals=0, thr0=0.1 = 1.0
  (0 < 0.1 = истина) — соответствует ли это ожиданию в assert?

## Формат результата
Файл: `/home/survivor/work/prism/docs/dynamic/R5_SCRIPT_REVIEW_R1.md`
- Первая строка: `VERDICT: PASS` или `VERDICT: REVISE` или `VERDICT: FAIL`.
- Далее по одному пункту на строку: `S1: PASS|ISSUE — ...` (коротко, с номерами
  строк объекта и цитатами ≤ 1 строка).
- Последняя строка файла: `R5_SCRIPT_REVIEW_R1_DONE`.
- И последняя строка в stdout: `R5_SCRIPT_REVIEW_R1_DONE`.

## STOP-правила
- Сомнение в факте (число, номер строки, коммит) — не додумывать: пункт
  `S? : UNKNOWN — <что не проверилось>`.
- Не читать файлы, не входящие в Объекты ревью (кроме git-команд).
- Не запускать эксперименты/скрипы (прогон r5 уже идёт, дубль запрещён).
- Не редактировать ни один файл, кроме своего файла ревью.
