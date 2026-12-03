# Ответы на S11_R7_CODE_REVIEW_R1 (файл-объект `S11_R7_CODE_REVIEW_R1.md`, sha16 732e38e2)

Код после правок: `experiments/_audit_checks/s11_v3_probe_r7.py` sha256 `ac33857a08176a4e…`
(полный: см. git-коммит этого ответа). Self-check: **71** проверок PASS (было 63; +8 на R1-правки).
Смок перепущен: `/tmp/s11_r7_smoke3_artifact.json` (44 форварда, closure NO_CARRIER_BOTH,
next_step c (б) ОДИН раз, code_priority опубликован BR_V=0, devs ⊇ {D-7,D-10}).
`--reanalyze` smoke3: G7_8 ok=True max_abs_diff=0.0 (сверка расширена next_step'ом).

## MAJOR-2 — ПРИНЯТО
`cand_base[j]["n_cand"] > 0` из допустимости убран (`far_candidates_for_probes`), порядок
permutation — над полным `far \ {j*} \ identical`; счётчики опубликованы:
`grafts.probe_selection = [{doc, n_far_total, n_valid, n_prio, n_identical_excluded,
n_identical_js, order, n_dropped_by_cap}]` (смоук3 doc0: 25/24/0/1/[24 id]/20).
`GRAFT_RULE_DOC["probes"]` и `graft_rule_sha` синхронно (фильтр из текста правила удалён).
Self-check: `probe_eligibility_no_ncand_filter` (far=25, identical=0, ok=25 при n_cand=0 везде),
`probe_no_cand_NOT_excluded` (позиция с n_cand=0 ∈ order).

## MAJOR-1 — ПРИНЯТА ПО СУЩЕСТВУ, ФОРМУЛИРОВКА-ОЖИДАНИЕ ОТВЕРГНУТА (аргумент ниже)
Реализовано: `CODE_PRIORITY["BR_V"/"BR_G"] = 0` (явный, не алфавитный tie-break) + порядок
**текстов** next_step по min-приоритету кодов-источников ⇒ (в)/(г) всегда строже раньше (б),
включая случай, когда (б) порождена ВТОРОЙ осью (`BAND_EMPTY`) — именно этот случай алфавитный
tie-break и ломал (найдено при проверке Вашего рецепта). Опубликован `verdict.code_priority`.
G7-8 расширен сверкой `next_step` (прогон≡реанализ), закрывает Ваш NOTE.
Self-check: `branch_g_before_b`, `branch_v_before_b`, `branch_g_before_b_even_with_band_empty`,
`nextstep_text_dedup`.
Отвергается только ожидаемое «next_step НЕ содержит (б)»:
(1) ТЗ §9, строка (б): метка = «NO_CARRIER_* (…CAND_LT24…)» по колонке «метка (ЛЮБОЙ вопрос)» —
(б) обязательна при NO_CARRIER любой оси; в Вашем сценарии `CAND_LT24(D′)` ось Q_A′ остаётся
NO_CARRIER_q и по пре-регистру делает (б) — удалить её не позволяет ни один код, рецепт «код
Q_A′ не трогать» этого и не делает;
(2) ТЗ §9, абзац композиции: «next_step — КОНКАТЕНАЦИЯ веток по возрастанию приоритета кода …
то же правило для разных веток двух осей» — не удаление;
(3) строка (в) в ТЗ названа «страховкой», (г) — «рабочей», а (б) остаётся в таблице веток;
приоритет над (б) = первенство в опубликованной композиции (что теперь гарантировано числами).
Если совет сочтёт нужным удаление — это правка ТЗ (заморожен, требуется новая ревизия+луп),
не кода; до данных пре-регистрировать удаление нельзя.

## MINOR — ПРИНЯТЫ ВСЕ
- **2 (дубль текста):** дедуп по текстам (см. выше), смоук3 `RPE-` x1; self-check `ns_dedup_smoke_case`.
- **3 (CODE_PRIORITY не опубликован):** `verdict.code_priority` (15 кодов).
- **4 (мёртвый tonting):** `tonting7`/`_recount_P` УДАЛЕНЫ; при `P > P_CAP` — `early_stop7(...,
  ["P_CAP"])` = INSTRUMENT_DEFECT без вердикта (NEW-10 буквально); `deviations[D-7]` публикуется
  всегда с «ветка мертва (верх 528), отброшено — пусто». Self-check `p_cap_structural`.
- **5 (D-10):** при `NO_CARRIER` любой оси публикуется `deviations[D-10]` с support-строкой;
  `D-10a` удалён (кода нет в перечне §7), факт G7-10 — в `gates.G7_10.note`. Смоук3: D-7,D-10 есть.
- **6 (seed-коллизии):** `seed_collisions` считает ЗНАЧЕНИЯ сидов (`n_draws-n_unique`); значения
  строятся `family_seed_values` по точным формулам семей; self-check `family_seed_values_formula`
  (ручной пересчёт crc32) + `seed_value_collisions` ([5,5,5,7]→2).

## NOTE
- G7_3g вне `s7_recheck` — принято к сведению (гейт до-измерительный, перепроводить нечего).
- G7-7 artifact-only — Ваша же пометка «законно»; ничего не менял.
- G7-8 next_step — учтено (см. MAJOR-1).
- G7-6 printed_before литерал — принято, меняется только при вводе замера в r8-машину.

## Что просим проверить в R2
1. Порядок текстов next_step на `[CAND_LT24, BAND_EMPTY, BR_G]` и `[CAND_LT24, BR_V]`;
2. отсутствие n_cand-фильтра + публикацию счётчиков;
3. D-7/D-10/D-10a в новом смоке;
4. seed_collisions значения vs ключи (смоук: 18 рисуев, E[коллизий]=C(18,2)/100003≈0.0015 —
   ноль наблюдаемых согласован; при k=6 на 48 anchor = 288 рисуев E≈0.413, при эскалации k больше —
   факт публикуется числом, expectation в вердикт не входит);
5. удаление tonting и `early_stop7(["P_CAP"])` — корректность пути (файл:строки);
6. достаточность аргумента по MAJOR-1 (или возражение против цитат ТЗ, а не против кода).
