# S11 r6 — внешнее ревью, завершающая сессия R1c (разделы 2–5)

Контекст: предыдущий ревьюер (сессия R1) умер на сетевой ошибке провайдера, успев дописать
разделы 0–1 в `docs/dynamic/S11_R6_REVIEW.md` (полный разбор кода vs ТЗ + sha-блок; там же его замечания
MINOR-1/MINOR-2/NOTE-1/NOTE-2). Разделы 2–5 остались плейсхолдерами «(заполняется)».
Твоя задача — НЕ переписывая разделы 0–1, заполнить разделы 2–5 и вынести вердикт.

Порядок работы (инкрементально: после КАЖДОГО раздела перезаписывай файл целиком с
готовыми разделами — молчаливая смерть не должна съедать работу):

## 0. Стоп-гейт sha

`sha256sum` в /home/survivor/work/prism: скрипт `experiments/_audit_checks/s11_v3_probe_r6.py`
должен быть `69548278db66ef6d...`, артефакт `results/local_probe/s11_v3_probe_r6.json` —
`9758d2d1126c3524...`, лог `logs/S11/s11_v3_probe_r6.log` md5 `98b81bc9b8495be2`, ТЗ
`docs/TZ_S11_R6_IMPCLOSE.md` — `b2cbec62015cab5b...`, стор `results/local_probe/s11_v3_probe_16s.json`
— `ca6719818e5e2128...`, zoo `results/local_probe/s11_v3_probe_zoo.json` — `d99e2c1645ace89b81...`,
пул `data/calib_pins/wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json` —
`251ea70a8c6925a2...`. Расхождение = STOP: впиши в раздел 5 `VERDICT: REVISE` (провал sha-блока)
и финальную строку `S11_R6_REVIEW_R1_DONE`, больше ничего не делай.

## 1. Спот-чек разделов 0–1 (не доверять вслепую)

Выбери НЕ МЕНЕЕ 8 строк таблицы «Код vs ТЗ» (разные: 1, 4, 7, 8, 11, 12, 14, 15 — или свои)
и проверь указанные строки кода фактическим чтением. Расхождение с тем, что написал
предшественник = MAJOR против раздела 1 (так и запиши). Его замечания MINOR-1/MINOR-2/NOTE-1/NOTE-2
перенеси в итоговый список замечаний (своими словами, с проверкой).

## 2. Пересчёт чисел артефакта (независимо, .venv/bin/python, модель НЕ запускать)

Вход — БЛОКИ АРТЕФАКТА (measure.positions, selection.pairs/pairs_q_a, contrasts, verdict,
selection.support), НЕ стор/модель:
1. Для каждой принятой пары: `R_a − R_b` из `cej[] − ce0` (R = mean_k(cej − ce0));
   `delta_doc[d]` = среднее по парам дока; `mean` = среднее по докам (n_used — доки с парами).
   (В этом артефакте приняты 0 пар у обоих вопросов — проверь, что `contrasts.*` все null,
   `n_used=0`, `pairs_used=[]`, и что support-числа пересчитываются из `selection.support`.)
2. Поддержки: пересчитай из артефакта что можно (n_pairs=22 Q_D wide — из `selection.pairs`
   accepted=True; n_docs=10; Q_A n_pairs=3/3 дока; narrow_precheck 2/2, ratio_gt=14 —
   пересчитай ratio по `scan.A_mean`: min A по s∈[2,4] / max A по s∈[24,48] > 1.5 по 16 докум).
3. Статусы по таблице: apply rules к null-контрастам (проверь, что YES/NO/SUB_FLOOR
   арифметически неприменимы); приоритет S0 → S1a/S1b.
4. closure: таблица 4×4 + суффиксы (NO_CARRIER до таблицы ⇒ ось UNKNOWN + `_Q_A_UNTESTABLE`).
5. Гейты из артефакта: G6-1 (diff 0.0, n_anchor 20), G6-2 (0.0, n=96), G6-3 (384/384,
   n_mismatch 0), G6-4 (0.0), G6-6 (`meta.n_forwards=332 ≤ 4000`, оценка 332 напечатана до
   измерения — проверь по логу тайм-метки), арифметика форвардов 16+16+50·6.
6. ce0 из блока scan vs стор: посчитай max abs diff по 16 докум сам (ожидание 0.0).
Все расхождения > 1e-12 (или > 1e-6 где допуск) = MAJOR.

## 3. Провенанс и лог

meta-согласованность с логом (started/finished/wall, sha16 строки лога, n_forwards, маркер
`S11_V3_PROBE_R6_DONE` первая/последняя строка лога, near_band=wide ⇒ D-9 в deviations,
D-1/D-2 на месте); attempt-1 (`results/local_probe/s11_v3_probe_r6_attempt1.json`, скрипт
`8bbf3ea4...`) vs финал: блоки verdict/contrasts/scan/measure побайтово идентичны (проверь
json-сравнением с sort_keys), разница только selection (+narrow_precheck)/meta.script/timing;
`.reanalyze.json` (`artifact_sha256` = sha финала): verdict побайтово == verdict артефакта,
G6_8 ok, max_abs_diff 0.0; trackio run `expS11_probe_r6_r2` (`.trackio/prism.db`, config
хранится BLOB-ом байтами — декодируй json.loads(cfg); два дубля имени: 6c204390 attempt-1 и
9aac7ee5 финальный со script_sha 69548278 — финальный обязан совпадать с meta скрипта;
точки scan/support/measure/analyze + финал status ok).

## 4. Отчёт и формулировки

`docs/dynamic/S11_R6_REPORT.md` существует, разделы выводы/числа/провенанс есть; §5-список
запрещённых подстрок (возьми литеральный список из `docs/TZ_S11_R6_IMPCLOSE.md` §5) по
артефакту И отчёту: `hits=[]`; CJK-гейт (`grep -P '[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]'`)
чист по обоим; отчёт не закрывает T31/T35 (формулировка «исходный вопрос не переоткрывался»
есть); спот-чек ≥ 10 чисел отчёт == артефакт.

## 5. Выход

В файле `docs/dynamic/S11_R6_REVIEW.md` (полная перезапись, разделы 0–1 предшественника —
как были, без правок): добавь разделы 2–5 (числа/строки), сводку замечаний
(MAJOR/MINOR/NOTE, включая перенесённые 0–1), строку `VERDICT: PASS|REVISE|FAIL`
(PASS только при 0 MAJOR), ПОСЛЕДНЯЯ строка файла — `S11_R6_REVIEW_R1_DONE`.
В stdout в конце — `VERDICT: …` и `S11_R6_REVIEW_R1_DONE`.

Канон для правил: `docs/TZ_S11_R6_IMPCLOSE.md` v2.1 (разделы 2.2–2.5, 3.2–3.5).
Код: `experiments/_audit_checks/s11_v3_probe_r6.py` (читать через read/grep).
Не меняй НИ ОДНОГО файла кроме `docs/dynamic/S11_R6_REVIEW.md`.
Сомнение в трактовке ТЗ → STOP + `VERDICT: REVISE` (не додумывать).
Бюджет: 30 минут / ≤ 60 tool-вызовов.
