# AT2e r4 (TZ r6): сводка раунда — код, ревью, T4-прогон

Раунд = реализация TZ r6 (ревью r10: R1–R4 + нитки применены в TZ) + код r4 +
внешнее ревью кода + T4-прогон (по решению — сразу на T4, не CPU).

## 1. Код r4 (TZ r6) — что реализовано

- **κ-гейт (TZ §3.5)**: S_floor,k — самокалибруемый шумовой запас
  (b0[0] floor-замер 0 доп. forward + проба v* при a_floor, 2 ф.-э.);
  правило решательный/шумовой: s_k > 0.5 И s_k > 3·S_floor,k·floor/max(q_k,floor);
  блокирует только решательный при k ∈ {1,2,4,8} (M2); шумовой и внеоконный —
  report-only (`kappa_noise_unresolved_k`); R1-гард (S_floor,k == 0 → 2·q_quant,k/floor
  + `S_floor_degenerate_k`); below_floor-режим — r3-правило не изменён.
- **Подъём (TZ §3.4)**: одна функция `ascent` для обоих подъёмов (K1 primary +
  K2 secondary); backtracking (η=max(η/2,0.01), отклонённый trial = 2 ф.-э.,
  градиент переиспользуется); рост η=min(0.5,1.5·η) при успехе; η-floor
  (trial при η=0.01 ухудшает → break, converged=False — ложная сходимость
  запрещена); относительный стоп ‖g‖ ≤ 1e-6·g_scale (g_scale — TZ-формула);
  FD-pair reuse (пробное состояние итерации i = FD-пара принятого trial'а i−1 —
  0 доп. forward); v* = последняя принятая (траектория монотонно неубывающая);
  `ascent_stop ∈ {rel_stop, eta_floor, power_limit}` + rel_gn в записях.
- **Recovery-ветка (TZ §3.13)**: триггер = primary NOT_TESTABLE, mode=normal,
  (L1/L2 fail ИЛИ kappa_blocked); сетка {1e-4, 3e-4}·‖h‖; полный перепуск
  run_cell; fallback-правило только primary (r9 N1); t96-recovery: 16 ref-направлений
  перемеряются при t'=32; ≤5 клеток (бюджет); recovery-исход — exploratory
  (`per_cell_recovery`/`global_recovery`), НЕ входит в глобальный вердикт.
- **Схема артефакта (TZ §13)**: r6-дерево (r5.2 + SUB_THRESHOLD_FOUND + DEAD_WEIGHT)
  — `global_under_r5_2_tree` + `global_under_r6_tree` (оба primary-only, r9 N3);
  `verdict_detail` (счётчики, docs_found, gaps_to_labels, split);
  `header.measured_constants` (cpu_iter_s=28.1, cpu_iter_fe=6.5, trial_fe=2,
  t4_iter_s=1.48, t4_fwd_s=0.20, t4_fe_per_min=170); run_revision "r4 (TZ r6)".
- **Стадия 1d**: a_p = a_hi_rel·‖h_t'‖ (recovery-клетка — 3e-4·‖h_t'‖, не хардкод);
  L2-знаменатель log(a_hi/a_lo) (recovery: log 3).

## 2. Смок r4 (CPU, pre-fix) — PASS 18/18

`results/AT2e/at2e_smoke_r4.json` (запуск 17:58–18:27, RUN_RC=0):
S1–S16 все PASS (включая S16a–d — κ-правило, noise, внеоконный, R1-гард);
c8 = SHORT_HORIZON_ONLY (как r3); baseline md5 = 83d92e415bf2 (как r3 —
детерминизм сквозь ревизию кода); S_floor per_k = O(1–14), degenerate_k = []
(v*-проба при a_floor не вырождается); ascent: power-лимит за 2 ит.
(rel-stop не достигнут — ограничение мощности, не расходимость, как в r3).

## 3. Внешнее ревью кода r5 (два прохода)

Первый проход (headless, таймаут, вывод в thinking) — 4 дефекта, все верифицированы
мной и исправлены (фиксы F1–F4, коммит 2ef5e1c):
- **F1 (MAJOR, TZ §13)**: в артефакте не было r6-полей — добавлены r6-дерево,
  verdict_detail, measured_constants;
- **F2 (MINOR, TZ §3.5)**: R1-гард не учитывал p_max,k — формула
  2·(2⁻²³·max|z|)²·p_max,k/floor (S16d-тест обновлён);
- **F3 (MINOR)**: summary-краши на мёртвых клетках (rec_min: нет ascent,
  per_amp без kappa, dead_response без L1_num) — guard'ы, tpm=None, stats={};
- **F4 (MINOR, TZ §5)**: в summary g_r6 не было DEAD_WEIGHT-ветки — добавлена.

Второй проход (проверяющий, `docs/dynamic/AT2e_code_review_r5.md`):
**VERDICT: PASS** — F1–F4 верифицированы (сверка с TZ §5/§13/§3.5/§3.13 +
exec-проверки rec_min и живой r4-клетки БЕЗ модели), разделы 5–7 PASS
(recovery amp_ratio=3 → L2 log(3); r4-поля на месте; r3-совместимость аддитивна;
_san покрывает все новые поля). sha256 кода ДО=В КОНЦЕ (3e6d4a1184b7 /
dc779b4ad4af). NOTES: gaps_to_labels — 4/7 меток (не дефект: счёт-сценарии,
кодекс и summary консистентны).

## 4. T4 (по решению — сразу, не ждать CPU)

- **Canary (v3)**: PASS. script_sha=3e6d4a1184b7 (post-fix код, идентичен
  ревью), det=True, cells_ok=True, vram_peak=4.71GB, 347 s.
  Артефакт: `results/AT2e_t4_canary_r4_pulled/`.
- **Main v2 (657a1b9d, без stage1b-fix)**: 67 мин → **краш** в stage 1b:
  `TypeError: 'NoneType' object is not callable` — лок. переменная
  `stage1b_verdict = None` (строка 2135) затирала имя ФУНКЦИИ
  `stage1b_verdict` (1174); вызов на 2139 → None. Смок не покрыл (1b —
  main-only, требует SCRATCHPAD_CANDIDATE). Краш случился ровно тогда, когда
  глобальный вердикт впервые за всю серию стал SCRATCHPAD_CANDIDATE — т.е.
  прогон сделал науку, но не написал артефакт.
  **Partial v2** (все 16+2 клетки) — в `results/AT2e_t4_main_r4_pulled/`.
- **Fix** (8eb2cd9): rename лок. переменных `s1b_res`/`s1b_verdict`;
  exec-тест ТОЧНОГО фрагмента (4 сценария: fresh CANDIDATE / resume /
  NOT_RESOLVED / callable-после-блока) — все PASS.
- **Main v3 (657a1b9d4a56, post-fix)**: **COMPLETE**, 62.3 мин
  (18:16:13→19:18:30 UTC), AT2E_MAIN_DONE, manifest (script_sha/log_sha/
  artifact_sha) валиден. Детерминизм: 16/16 primary + 2/2 recovery клетки
  BIT-ИДЕНТИЧНЫ partial v2 (фикс не тронул upstream; T4-детерминизм).

## 4b. Результаты T4-main r4 (научный итог раунда)

**Пер-клетка (primary, 16):** 4 FOUND (c0 wiki, c4 code, c8 wiki, c14 chat) +
8 SHORT_HORIZON_ONLY (c1,c2,c5,c7,c9,c10,c12,c15) + 4 NOT_TESTABLE
(c3/c11 — denom_below_floor, c13 — κ-решательный в окне, c6 — L2-fail).

**r3 → r4: 9/16 клеток изменились — все в положительную сторону:**
NOT_TESTABLE→SHO (c1: κ k=8 разрешён S_floor как шумовой; c9, c12 — новый v*
без решательных флагов), PG→SHO (c2, c7, c10), PG→FOUND (c4), NOT_FOUND→SHO
(c5), NOT_FOUND→FOUND (c14). Стабильны: c0/c8 FOUND, c3/c11 (пол), c6/c13
(не тестируемы на обеих сетках), c15 SHO.

**Global: NOT_RESOLVED (r3) → SCRATCHPAD_CANDIDATE (r4)** — r5.2 и r6 дерево
совпадают (n_found=4, n_sho=8, docs=chat/code/math/wiki). Это и есть
«лестница атрибуции» r10: k-скоуп безопасен на r3, двигает только фикс подъёма
(монотонность + backtracking) + S_floor-разрешение шума.

**Recovery (exploratory, 2 клетки):**
- c13 (code L12 t96): решательный k=8 (s=0.975, S_floor=0.52) **персистентен
  на 1/3 дозы** (recovery: k=5,8 решательные) — genuine-нелинейность,
  не шум (подтверждает r10-readout: исход recovery различает природу флага);
- c6 (chat L11 t32): L1=0.476/L2=0.813 fail на обеих сетках
  (linear_fail_both_grids; κ-флаги внеоконные — report-only).

**Stage 1b (null-контроль): verdict = ARCHITECTURE.** Reinit-веса (seed_null
1234), 4 клетки L12/t32 по 4 докам: все 4 — FOUND (eps0 ~2e-4, выше пола).
Т.е. канал с высоким O/C **воспроизводится в не обученных весах тем же
усилием** (rank/λ/1d/скрин) — это свойство архитектуры модели, не обученная
функция. **Final: ARCHITECTURE.**

**Машинные поля r4 (из артефакта):**
- S_floor: degenerate_k=[] во всех 18 клетках (R1-гард не сработал);
  c1: S_floor,7=2.65/S_floor,8=2.73 → s_7=0.742, s_8=0.606 ≤ порога → шумовые
  (report-only); c13: S_floor,8=0.52, s_8=0.975 → решательный.
- ascent: 16/16 power_limit (rel-stop не достигнут — ограничение мощности,
  не расходимость), траектории монотонно неубывающие (r3: 4 шага вниз).
- 1d: все 16 gap ≤ 0.055 (pass ≤ 0.3) — transfer-тест проходит у всех
  клеток с v*.
- tprime_gain_margin = 30.06; kappa_scope_counterfactual: без M2-окна c1
  был бы NOT_TESTABLE (SHO→NT).

## 5. Открытые

- [x] main-артефакт: self-review (r4-поля, r6-дерево, recovery, stage1b) —
  выполнено (раздел 4b); внешнее ревью АРТЕФАКТА — **PASS**
  (`docs/dynamic/AT2e_artifact_review_r4.md`, sha 88b50026, маркер
  ARTIFACT_REVIEW_R4_DONE). §1–4 — внешний ревьюер (все 18 per-cell + global
  + stage1b пересчитаны, 0 расхождений; целостность/схема/контроли ✓); §5–6 —
  финишный проход parent (сводка 13/13 точное совпадение, лог 7/7). MINOR:
  stage1b-relative (known) + config-тонкость; NIT: log_sha=md5, invariants
  10/18, below_floor-метка — **зафиксирован и исправлен** (summary: r3-правило
  в below_floor-режиме — r3_rule_flagged_k, kappa.ok=false, совпадает с
  артефактом; регрессия r3/r4 чистая).
- [ ] **stage1b-блок неполный по TZ §13**: нет hnorm, response_floor_check,
  relative{lambda_ratio_trained_vs_null, eps_scale_factor, split_half_rho}.
  На вердикт ARCHITECTURE не влияет (правило — ≥1 null FOUND/SHO); follow-up
  ревизия (перепуск T4 ~1 ч, только для отчётных полей).
- [ ] CPU-smoke post-fix (r4.1) — не критичен (T4-canary + детерминизм
  v2/v3 покрывают); при возможности.
- [x] trackio-бэкфилл T4-прогона: все AT2e-логи зарегистрированы в реестре
  trackio_migration.py (CPU smokes r1–r4 + pre-study r1–r4; T4 canary/main r3
  + canary/main r4 v2/v3; в-run-логи — MD5_DUPES; r3 kernel-логи восстановлены
  из git — kaggle_run.sh перезаписал kaggle_out-копии r4/v3-прогонами).
  **Запуск миграции заблокирован** ~28 uncovered-логами других workstream'ов
  (AT0_8, AT8, AT2c, AT2d, phi-*, sycl — реестр all-or-nothing); прогон на
  интеграции после их регистрации.
