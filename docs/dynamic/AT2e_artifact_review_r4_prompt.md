# AT2e artifact review r4 — T4-main (TZ r6)

Ты — внешний ревьюер РЕЗУЛЬТАТА (артефакта), не кода. Задача: проверить, что
артефакт T4-main r4 согласован с TZ r6 и с самим кодом (схема, вердикты,
контроли, provenance). НЕ переписывать, НЕ запускать модель.

## Файлы
- Артефакт: `/home/survivor/work/prism/results/AT2e_t4_main_r4_pulled/at2e_s1_r4.json`
- Манифест: `/home/survivor/work/prism/results/AT2e_t4_main_r4_pulled/at2e_s1_r4.manifest.json`
- Лог: `/home/survivor/work/prism/results/AT2e_t4_main_r4_pulled/at2e_s1_r4.log`
- Сводка (derived): `/home/survivor/work/prism/results/AT2e_t4_main_r4_pulled/at2e_s1_r4_summary.json`
- TZ (канон): `/home/survivor/work/prism/docs/AT2e_prereg.md` (TZ r6)
- Код: `/home/survivor/work/prism/experiments/at2/AT2e.py` (только для сверки схемы/полей)

## Что проверять
1. **Provenance/интегральность**:
   - manifest.script_sha = 657a1b9d4a569d3345a6f23bc3838b06018206fc7323cb7bb4816d8aa279f5a8
     = sha256(AT2e.py) — ПЕРЕСЧИТАЙ сам (sha256sum).
   - artifact_sha = sha256(at2e_s1_r4.json) — пересчитай; log_sha = sha256(лога) — пересчитай.
   - marker AT2E_MAIN_DONE в лог-файле (grep); header.status = ok; started/finished/
     duration согласованы (finished−started ≈ duration_s).
   - header.measured_constants, run_revision = "r4 (TZ r6)" (TZ §13).
2. **Схема (TZ §13)**: header/gates/config/cells/secondary_k2/nonlin_probe/cext_ref/
   det_main/verdicts/stage1b/invariants/manifest — блоки на месте; новые r4-поля
   (s_floor per_k+degenerate_k, kappa_noise_unresolved_k, kappa_blocked,
   ascent_stop, v0_lambda_obj, a_prime, amplitude_grid, global_under_r5_2_tree,
   global_under_r6_tree, verdict_detail, measured_constants) — в артефакте.
   ИЗВЕСТНЫЙ ПРОПУСК (уже зафиксирован, не MAJOR): stage1b-блок по TZ должен нести
   hnorm, response_floor_check, relative{lambda_ratio_trained_vs_null,
   eps_scale_factor, split_half_rho} — в артефакте их нет (только cells/n_cells/
   seed_null/verdict). Подтверди отсутствие и оцени: влияет ли на вердикт?
3. **Вердикты (TZ §5)**:
   - per-cell: 16 primary (c0/c8/c4/c14 FOUND; c1/c9/c2/c10/c5/c12/c7/c15
     SHORT_HORIZON_ONLY; c3/c11 NOT_TESTABLE denom_below_floor; c13 NOT_TESTABLE
     kappa_blocked; c6 NOT_TESTABLE L2-fail) + 2 recovery (c13, c6 — NOT_TESTABLE).
     Перепроверь КАЖДЫЙ пер-клеточный вердикт по данным клетки (гейты: denom,
     companion, linear L1/L2, κ-флаги решательные в окне, rank, ρ, pos-spec, 1d
     gap ≤ 0.3).
   - global = global_under_r5_2_tree = global_under_r6_tree = SCRATCHPAD_CANDIDATE:
     n_found_sho=12 ≥ 4, n_found=4 ≥ 2, docs_found ≥ 2 (chat/code/math/wiki) —
     пересчитай из cells.
   - verdict_detail: счётчики, gaps, split {16, 2}.
   - recovery: c13 — решательный k=8 персистентен на 1/3 дозы (genuine); c6 —
     L1/L2 fail на обеих сетках (linear_fail_both_grids). Проверь по данным.
4. **Статистика/контроли**:
   - S_floor: degenerate_k=[] для всех клеток (R1-гард не сработал) — перепроверь,
     что ни у одной клетки S_floor,k == 0 (иначе гард обязан был сработать).
   - ascent: 16/16 power_limit (conv=False), mono (λ неубывает по траектории) —
     перепроверь по traj.
   - 1d: все gaps ≤ 0.3 (pass) — пересчитай несколько.
   - det_main (md5-сверки), G_* гейты (b0_ortho, denom, floor, vjp_fd, pos_spec_ref,
     S1_sha) — ok?
   - stage 1b: verdict=ARCHITECTURE — правило: ≥1 null-клетки FOUND/SHO (все 4
     FOUND). Перепроверь null-клетки: eps0 ~2e-4 (выше пола?), rank/1d/скрин
     идентичны primary-критериям.
5. **Согласованность со сводкой** (at2e_s1_r4_summary.json): run_summary,
   linear_gate_decomp, ascent_table — числа совпадают с артефактом (выбери 5–8
   величин наобум).
6. **Числа в логе**: несколько key-строк лога (floor_global, eps0 c8, gap c0,
   stage1b verdict, duration) совпадают с артефактом.

## Ограничения
- БЕЗ модели. py_compile/grep/чтение/json-пересчёты — разрешено.
- Сомнение → NOTES, не дефект. MAJOR (разрыв с TZ/крах схемы/неверный вердикт) |
  MINOR | NIT.

## Формат результата (ОБЯЗАТЕЛЬНО)
Файл `/home/survivor/work/prism/docs/dynamic/AT2e_artifact_review_r4.md`:
- шапка: дата, sha256 артефакта/manifest/AT2e.py (пересчитанные);
- разделы 1–6: что проверено + замечания (с цитатами TZ и строчками/ключами);
- NOTES;
- в конце: `VERDICT: PASS|REVISE|FAIL` (PASS — нет MAJOR; изв. пропуск stage1b-
  relative = MINOR) и последняя строка `ARTIFACT_REVIEW_R4_DONE`.
Пиши ИНКРЕМЕНТАЛЬНО (перезапись после каждого раздела). Бюджет: ≤35 tool-вызовов.
Финальный маркер в stdout: ARTIFACT_REVIEW_R4_DONE.
