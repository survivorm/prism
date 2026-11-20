# AT2e code review r5b — код r4 после фиксов (TZ r6)

Ты — внешний ревьюер. Это ПРОВЕРЯЮЩАЯ ПРОВЕРКА: первый проход ревью (таймаут,
вывод в thinking) нашёл 4 дефекта; они проверены и исправлены. Твоя задача:
(а) верифицировать каждый фикс (сверка с TZ + чтение кода), (б) проверить
ОСТАВШИЕСЯ разделы, которые первый проход не добрал (п.5–7), (в) вынести
VERDICT на актуальный код.

## Файлы (сверь sha ДО и В КОНЦЕ)
- `/home/survivor/work/prism/experiments/at2/AT2e.py`
- `/home/survivor/work/prism/experiments/at2/at2e_artifact_summary.py`
- TZ (канон): `/home/survivor/work/prism/docs/AT2e_prereg.md`

## Фиксы, которые надо верифицировать (где/что/сверка с TZ)
**F1 (MAJOR, схема TZ §13):** в артефакте не хватало r6-полей. Фикс в AT2e.py main:
блок `gverdict = global_verdict(cells_p)` + новый блок (r6-дерево: SCRATCHPAD →
SUB_THRESHOLD_FOUND → PG → RED → DEAD_WEIGHT → NFISS → NOT_RESOLVED, primary-only) +
`verdicts`: `global_under_r5_2_tree` (=gverdict), `global_under_r6_tree` (g_r6),
`verdict_detail` {n_found, n_sho, n_found_sho, n_pg, n_red, n_not_testable,
n_not_found, n_ok8, docs_found, gaps_to_labels, split{primary,recovery}};
`header.measured_constants` {cpu_iter_s=28.1, cpu_iter_fe=6.5, trial_fe=2,
t4_iter_s=1.48, t4_fwd_s=0.20, t4_fe_per_min=170}; run_revision = "r4 (TZ r6)".
Сверь: TZ §5 (приоритет r6 — DEAD_WEIGHT ЕСТЬ в дереве, порядок веток), TZ §13
(header measured_constants; verdict_detail: счётчики, gaps, split, оба дерева
primary-only r9 N3). Проверь: (1) порядок веток r6-дерева в коде = TZ §5;
(2) counters/gaps — те же формулы, что в summary (сверь с at2e_artifact_summary.py
run_summary); (3) resume-ветка: verdicts/verdict_detail считаются ДО
stage_done-проверок и пишутся в артефакт при любом resume (нет ветки, где
g_r6 не определён); (4) None/NaN в verdict_detail (docs_found — list, gaps — int).

**F2 (MINOR, TZ §3.5 R1-гард):** `s_floor_guard` не учитывал p_max,k. Фикс:
`per_k[k] = 2.0 * (ULP32 * zmax_k) ** 2 * pmax_k / floor_q`, pmax_k =
max(pwin[t+k]); сигнатура (per_k, z0, pwin, t, floor_q); вызов в measure_s_floor
проходит cell["pwin"]; S16d-смок: pwin_syn = 0.5, exp_d = 2·(ULP32·4)²·0.5.
Сверь с TZ §3.5: q_quant,k = (2⁻²³·max|z_{t+k}|)²·p_max,k. Проверь: все вызовы
s_floor_guard обновлены (grep), pwin в measure_s_floor существует (cellctx),
S16d-тест проверяет ровно TZ-формулу.

**F3 (MINOR, summary-робастность):** краши на мёртвых клетках (rec_min: нет
"ascent", per_amp без "kappa", linear без L1_num, нет fallback_grid_triggered):
- run_summary: mono-loop `a = c.get("ascent")` + continue; ascent_not_converged_n —
  guard; tprime: gap=None → не в needed; lam_v0_tp>0 guard; min_full/max_needed/tpm —
  None при пустых списках.
- linear_gate_decomp: companion_ok/fallback_grid_triggered через .get; stats — {}
  если "kappa" not in per; pre_u1 — None-guard на L1/L2.
- _verdict_m2: L1_num/L2_num через .get (dead_response — вернёт NOT_TESTABLE).
- ascent_table: skip если "ascent" not in c.
Проверь: (1) нет ПРОВАЛОВ (false negatives) — живая клетка (с ascent) обрабатывается
как раньше (сверь ветки); (2) rec_min-клетка (структура — AT2e.py ~строка 1271)
проходит summary без краха (можно exec-проверкой на синтетике БЕЗ модели:
импортируй summary-функции, дай ей rec_min-структуру); (3) json-санитизация:
tpm=None, stats={} — валидный JSON.

**F4 (MINOR, TZ §5):** в summary g_r6 не было DEAD_WEIGHT-ветки. Фикс: n_dw
(та же формула, что в AT2e.py global_verdict) + ветка `n_found_sho==0 and n_dw>=8`
между REDUNDANT_DOMINANT и NOT_FOUND_IN_SUBSPACE. Сверь с TZ §5 приоритетом r6.

## Оставшиеся разделы (первый проход их не добрал)
**5. Амплитуды:** verify_vstar берёт a_lo/a_hi из cellctx (не пересчёт от
A_LO_REL/A_HI_REL); L2-знаменатель log(a_hi/a_lo) — первичная log(1e-3/3e-4),
recovery log(3) (сетка {1e-4, 3e-4} — отношение 3). Проверь, что recovery-клетка
получает a_lo=1e-4·‖h‖, a_hi=3e-4·‖h‖ и L2-знаменатель = log(3).
**6. Сводка r4-поля:** s_floor (per_k + degenerate_k), decisive/noise,
kappa_blocked, a_prime, ascent_stop, v0_lambda_obj; kappa_rule/
n_sfloor_degenerate_cells; _verdict_m2 контрфактуал (r3: flags=все; r4:
decisive∪noise). r3-совместимость: артефакт без s_floor — старая форма (проверено
регрессией: только аддитивные поля).
**7. Гигиена (AGENTS.md):** None-каскад (линей.get("L1") is None...), json
sanitize всех НОВЫХ полей (verdict_detail, measured_constants, s_floor, g_r6),
дубли ключей, мёртвые параметры, S16-смок (4 подтеста + R1).

## Ограничения
- НЕ запускать AT2e.py/модель. Разрешено: py_compile, grep, чтение,
  exec-проверки на синтетике БЕЗ torch-модели (summary-функции + s_floor_guard).
- Сомнение → в NOTES как сомнение, не как дефект.
- Каждое замечание: MAJOR (краш/неверная формула/разрыв с TZ) | MINOR | NIT.

## Формат результата (ОБЯЗАТЕЛЬНО)
Файл `/home/survivor/work/prism/docs/dynamic/AT2e_code_review_r5.md`:
- шапка: дата, sha256 обоих файлов ДО и В КОНЦЕ (должны совпасть — код не менялся);
- раздел «Верификация фиксов F1–F4»: по каждому — PASS/FAIL с цитатами кода и TZ;
- разделы 5–7: что проверено + замечания;
- NOTES;
- в конце: `VERDICT: PASS|REVISE|FAIL` (PASS — нет MAJOR) и последняя строка
  `REVIEW_R5_DONE`.
Пиши файл ИНКРЕМЕНТАЛЬНО (после каждого раздела — перезапись файла; молчаливая
смерть с RC=0 уже случалась — не повторяй). Бюджет: ≤30 tool-вызовов.
STOP: если файла TZ или кода нет/бит — запиши в файл и выйди.
Финальный маркер в stdout: REVIEW_R5_DONE.
