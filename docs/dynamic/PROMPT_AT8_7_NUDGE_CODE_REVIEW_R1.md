# PROMPT: AT8_7_nudge.py — code review R1 (до полного прогона)

## ШАГ 0 (обязательно, первое действие)
`cat docs/dynamic/PROMPT_AT8_7_NUDGE_CODE_REVIEW_R1.md` — проверь, что прочитал
именно этот файл (страховка от пустой доставки). Если текст пуст/чужой —
СТОП, пиши в файл-ответ одну строку `VERDICT: FAIL (prompt empty)` и маркер.

## Задача
Код-ревью ОДНОГО файла: `experiments/at8/AT8_7_nudge.py` (финальная версия,
закоммичена 0086fdb). Это НОВЫЙ скрипт (ещё не было полного прогона), прогон
на Kaggle запускается ТОЛЬКО после PASS твоего ревью. Числовой результат не
мерялся — ревью КОДА на соответствие пре-регистрации и симметрию определений
с уже принятыми скриптами линии AT8_7.

## Канон-файлы (sha256, сверь перед цитированием)
- `experiments/at8/AT8_7_nudge.py`  sha256 1bb99260d2c5eb1eab85dd22804c009cacad30e8221cf94cfb80c46c7772ca0c
- `experiments/at8/AT8_7_corr.py`   sha256 43effa93f1387d56f0828b2156e340f2942c1ec1bf357d719f076ad1c0a4dc63  (симметрия SC/SCf break-определения)
- `experiments/at8/at8_7_feas.py`   sha256 d9ee7b83c4e8ce6115e33940a1d4d04555059cb84b7f67a58435425fc5defcf1  (parse_answer/ANS_DONE_RE/AnswerStop — readout)
- `results/AT8/AT8_7_main.json`     sha256 dc01ed4f8dbf827cf6dce969135acb14b0fc208032eb80d71c78128478e42b2a  (стор, disk-only источник; ключи: records[].{i,q,gold,q0,q_var,greedy.{ok,ans,pos_rule,pos_char,out},conds.before_site_C5/C1/C7.flip_correct})
- `PLAN.md` § «Запрос 17 (08.12): AT8_7-nudge» — пре-рег (условия N0-N4+C5, H1-H4, гейты 11d, семена, мощность)
- `kaggle_kernel/kernel-at8-7-nudge/kernel.ipynb` — собранный кернел (11 клеток; env PRISM_EXP_SCRIPT_SHA=1bb99260… в script-клетке; runner: main_AT87nudge(model=SMALL, results_dir=RES, device=device_S))

## Что проверять (3–4 вопроса, проза, БЕЗ широких таблиц)
1. **Пре-рег-фидельность**: условия (тексты N0-N4, cut=pos_char, T=0.7, K=8,
   max_new=192, AnswerStop, наборы задач 17 error bad_chain/before_answer +
   34 correct before_answer, C5 из стора без регенерации) и чтения H1-H4
   совпадают с PLAN §17 слово в слово по смыслу? Перестановочный тест —
   unit=task, B=2000, seed 0, alt=greater?
2. **Симметрия readout с линией**: flip_correct = (ans==gold AND
   via.startswith("answer-statement")) — как в main/corr? break на correct =
   (ans is not None AND ans != g) с parse_answer (ПЕРВЫЙ answer-statement,
   AnswerStop останавливает на первом) — ровно как SCf в corr? Есть ли путь,
   где ответ посчитывается дважды или теряется (nudge-текст, cut-регион,
   ответ ДО pos_char)?
3. **Гейты 11d — правильный объект** (правило 11e): каждый гейт измеряет то,
   что утверждает проверяемое предложение? (Известно: тексты N0-N4 не
   содержат цифр — гейт 1 тогда регрессионный guard на текст, а не замер;
   оценено ли это корректно?)
4. **Корректность Kaggle-пути и провенанс**: M=SimpleNamespace(globals)
   fallback — все имена M.* (parse_answer, ANS_DONE_RE, AnswerStop,
   init/tstage/finish_trackio) есть в инлайн-клетке at8_7_feas? Store-путь
   /kaggle/input/prism-at8-7-store/AT8_7_main.json корректен? Seed-блоки
   800k-1.2M (err, i≤60) / 1.3M-1.7M (correct, j≤33) не пересекаются между
   собой и с блоками corr (300k-700k)? Артефакт несёт machine + store_sha256
   + script_sha + git_commit (G7)?

## Разрешённые действия
- read/grep/sed по канон-файлам; `.venv/bin/python` one-liner'ы для чтения
  JSON-стора (только чтение); проверка sha256sum канон-файлов.
- Писать: ТОЛЬКО файл-ответ `docs/dynamic/AT8_7_nudge_CODE_REVIEW_R1.md`.
- Запрещено: править любые файлы кроме ответа; git; запуск моделей/прогонов;
  сеть.

## Критерии STOP
Сомнение в чём-либо → STOP, запись в раздел «Notes» файла-ответа с точкой,
где застрял. Не угадывать. Не перепроверять то, что уже закоммичено и
принято (main/corr — не ревьюировать заново).

## Формат ответа (обязательно)
- Файл создай ПЕРВЫМ вызовом с одной строкой `VERDICT: PASS|REVISE|FAIL`
  и дописывай по одному замечанию за вызов.
- Потолок ~150 строк. Проза, 3–4 вопроса; НИКАКИХ широких таблиц.
- Замечания: MAJOR / MINOR / NOTE + файл:строка + что именно + почему.
- Последняя строка файла: `AT8_7_NUDGE_CODE_REVIEW_R1_DONE`.
- В stdout — не отчёт: максимум 3 строки (verdict + путь файла + маркер).
- Финальный маркер: `AT8_7_NUDGE_CODE_REVIEW_R1_DONE` — в конце вывода И в
  конце файла. RC=0 без маркера = задача не выполнена.
