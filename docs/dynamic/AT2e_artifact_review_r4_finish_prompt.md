# AT2e artifact review r4 — ФИНИШНЫЙ ПРОХОД (разделы 5–6 + VERDICT)

Продолжение ревью `/home/survivor/work/prism/docs/dynamic/AT2e_artifact_review_r4.md`.
Первый проход (разделы 1–4) завершён и написан в файл — НЕ перечитывай и не пересчитывай
его находки. Твоя задача ТОЛЬКО:
(а) выполнить раздел 5 (сверка со сводкой), (б) раздел 6 (числа в логе), (в) дописать
в тот же файл разделы 5, 6, NOTES (если есть) и финальный VERDICT + маркер.

## Раздел 5 — Согласованность со сводкой (at2e_s1_r4_summary.json)
Возьми из `/home/survivor/work/prism/results/AT2e_t4_main_r4_pulled/` артефакт
(at2e_s1_r4.json) и сводку (at2e_s1_r4_summary.json). Выбери ≥6 величин и сверь
ПОБайтово (не «порядком»):
1. run_summary.n_found / n_sho / n_found_sho / n_not_testable vs per-cell вердикты артефакта;
2. run_summary.per_cell (16 строк) vs verdicts.per_cell артефакта;
3. ascent_table.lambda_v0_t (c0) vs cells[c0].ascent.v0_lambda_obj;
4. ascent_table gap_1d (c0, c7) vs cells[...].stage1d.gap;
5. run_summary.tprime_gain_margin и компоненты (min_full_gain_tprime + cells/docs);
6. linear_gate_decomp по c13 (decisive_k=[8], blocked_in_window=true) и c1 (decisive=[],
   noise_unresolved_k=[7,8]) vs verify в артефакте;
7. global_under_r6_tree vs verdicts.global_under_r6_tree артефакта.
Для каждой: СОВПАДЕЛО / РАСХОДИТСЯ (+значения).

## Раздел 6 — Числа в логе
Лог: `/home/survivor/work/prism/results/AT2e_t4_main_r4_pulled/at2e_s1_r4.log`.
Гrep-сверь ≥6 строк с артефактом:
1. `floor_global=` vs gates.G_floor.floor_global;
2. `baseline wiki: md5=` vs det_main baseline prefix;
3. `eps0=` клетки c8 (wiki L12 t32) vs cells[c8].eps0;
4. `gap=` c0 (первая 1d-строка) vs stage1d.c0.gap;
5. `stage 1b verdict:` vs stage1b.verdict;
6. `global verdict:` (строка r6-tree) vs verdicts.global + global_under_r6_tree;
7. `AT2E_MAIN_DONE` — последняя строка.
Для каждой: совпадение по значению (округление лога допустимо до 4 значащих цифр).

## Вердикт
По итогам ВСЕХ 6 разделов (1–4 — уже в файле; 5–6 — твои):
`VERDICT: PASS|REVISE|FAIL` (PASS — нет MAJOR; известные MINOR из раздела 2 не меняют).
Последняя строка файла: `ARTIFACT_REVIEW_R4_DONE`.
Добавь в конец файла блок «Финальный проход (5–6)» с твоими находками, NOTES,
VERDICT и маркером. Не трогай разделы 1–4 (инкремент: дописывай В КОНЕЦ файла).

## Ограничения
БЕЗ модели. grep/чтение/json-пересчёты. Бюджет: ≤15 tool-вызовов.
Сомнение → NOTES. Финальный маркер в stdout: ARTIFACT_REVIEW_R4_DONE.
