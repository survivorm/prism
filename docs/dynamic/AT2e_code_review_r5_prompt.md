# AT2e code review r5 — код r4 (TZ r6)

Ты — внешний ревьюер экспериментального кода. Задача: найти РЕАЛЬНЫЕ дефекты
(краш, неверная формула, разрыв с TZ, мёртвая/дублирующая ветка, None-каскад,
несоответствие схемы артефакта). НЕ переписывать код, НЕ запускать модель.

## Файлы (читай АКТУАЛЬНЫЕ, сверь sha до начала и в вердикте)
- Код: `/home/survivor/work/prism/experiments/at2/AT2e.py` (~2400 строк; ключевые
  функции: `kappa_gate_r6`, `s_floor_guard`, `measure_s_floor`, `measure_floor`,
  `ascent`, `secondary_k2`, `verify_vstar`, `pos_spec`, `stage_1d`, `run_cell`,
  `main` (реcovery-ветка, gates, verdicts, S16-смок), `reanalysis_mode`)
- Функция сводки: `/home/survivor/work/prism/experiments/at2/at2e_artifact_summary.py`
- TZ (канон): `/home/survivor/work/prism/docs/AT2e_prereg.md` — секции:
  §3.4 (подъём: rel-stop g_scale, backtracking, η-floor, power-лимит, FD-pair
  reuse, v* = последняя принятая), §3.5 (κ-гейт: S_floor, правило
  решательный/шумовой, k-окно M2 {1,2,4,8}, R1-гард), §3.13 (recovery: триггер,
  сетка {1e-4,3e-4}, refs перемеряются, fallback не действует, ≤5 клеток,
  global_recovery exploratory), §3.9 (a_floor), §4/§5 (вердикты, recovery-строка),
  §11 (S16-смок), §13 (схема артефакта: S_floor per_k + degenerate_k,
  kappa_noise_unresolved_k, ascent_stop, amplitude_grid).

## Что проверяется (r4-изменения против TZ r6)
1. **ascent** (новая, общая для K1/K2):
   - backtracking: откат η=max(η/2,0.01) с того же v и g; trial принимается при
     λ_trial >= λ_cur; рост η=min(0.5,1.5·η) при λ_trial > λ_cur;
   - η-floor: trial при η=0.01 всё ещё ухудшает → break, converged=False;
   - rel-stop: ‖g‖ <= 1e-6·max(g_scale,1e-300), g_scale = (q0+a²τ ε0)·‖Ov‖ +
     2·q̄_window·(‖Cv‖+τ ε0) — сверь формулу с TZ §3.4 ПОСЛОВО;
   - FD-pair reuse: i>=2 — проба состояния = проба принятого trial'а (0 доп.
     forward); v0 — 1 проба; дет-сверка v0 с B0-батчем сохранена;
   - v* = последняя принятая; argmax по траектории — страховка;
   - поля: ascent_stop ∈ {rel_stop, eta_floor, power_limit}, rel_gn в записях,
     v0_recheck.lambda_obj;
   - вторичный подъём (K2) — та же функция (window-параметр, lam_key).
2. **κ-гейт** (`kappa_gate_r6` + `verify_vstar`):
   - s_k = |2κ_k − q_k|/max(q_k, floor) при a_hi;
   - решательный: s_k > 0.5 И s_k > 3·S_floor,k·floor/max(q_k, floor) — сверь
     формулу порога с TZ §3.5 (3·S_floor,k·floor/max(q_k,floor));
   - блокирует ТОЛЬКО решательный при k ∈ {1,2,4,8}; шумовой и внеоконный —
     report-only;
   - below_floor-режим: r3-правило (любой флаг s_k>0.5) — НЕ изменён r6;
   - normal-режим: linear_ok = L1+L2+не-blocked;
   - поля: verify.s_floor {per_k[9], degenerate_k}, verify.kappa_flags
     (decisive), verify.kappa_noise_unresolved_k, verify.kappa_blocked,
     linear.kappa_flags, linear.kappa_blocked.
3. **S_floor** (`measure_s_floor` + `s_floor_guard` + `measure_floor`):
   - S_floor,k := max(|2κ_k−q_k|/floor по 2 направлениям): b0[0] floor-замер
     (бесплатно, per_k из measure_floor) + проба v* при a_floor (2 ф.-э.);
   - R1-гард: S_floor,k == 0 → 2·(2⁻²³·max|z_{t+k}|)²/floor + degenerate_k;
   - floor pre-pass: per_k {q[9], kappa[9]} сохраняется в floor dict.
4. **recovery-ветка** (`run_cell` grid-параметры + `main`):
   - триггер: primary NOT_TESTABLE, mode=normal, (L1/L2 fail ИЛИ kappa_blocked);
     below_floor и fallback — вне;
   - сетка {a_lo=1e-4, a_hi=3e-4}·‖h‖; полный перепуск run_cell;
   - fallback-правило (median q_t(a_lo)/floor < 100) — ТОЛЬКО primary (r9 N1);
   - pos_spec/stage_1d: a_p = a_hi_rel·‖h_t'‖ (не хардкод A_HI_REL);
   - t96 recovery (sibling=None): 16 ref-направлений ПЕРЕМЕРЯЮТСЯ в t'=32 на
     recovery-амплитуде (ветка `if cell["t"] == 32 or sibling_refs is None`);
   - ≤5 клеток (budget), stage_done["recovery"] (resume), чекпойнт после каждой;
   - verdicts: per_cell — primary; per_cell_recovery/global_recovery — отдельно;
     global_verdict — по primary; linear_fail_both_grids (обе сетки normal +
     linear-fail);
   - gates-блок — primary-only (G_kappa_r6 добавлен);
   - secondary/s1c/cext — только primary; reanalysis_mode — primary + recovery.
5. **амплитуды**: verify_vstar берёт a_lo/a_hi из cellctx (не пересчёт от
   A_LO_REL/A_HI_REL); L2-знаменатель log(a_hi/a_lo) (первичная: log(1e-3/3e-4),
   recovery: log 3).
6. **сводка** (at2e_artifact_summary.py): r4-поля (s_floor, decisive/noise,
   kappa_blocked, a_prime, ascent_stop, v0_lambda_obj) + r3-совместимость
   (artefакт без s_floor — старая форма); kappa_rule/n_sfloor_degenerate_cells;
   _verdict_m2: контрфактуал «все флаги в окне» (r3: flags=все; r4: decisive∪noise).
7. **гигиена** (AGENTS.md): None-каскад (линей.get("L1") is None...), json
   sanitize (все новые поля — python-типы), дублирующиеся поля/ключи,
   мёртвые параметры, дет-сверки (v0_recheck), S16-смок (4 подтеста + R1).

## Ограничения
- НЕ запускать AT2e.py/модель (CPU-занят). Разрешено: python3 -m py_compile,
  grep, чтение файлов, небольшие python-однострочники на синтетических данных
  (без torch-модели).
- Сомнение → НЕ додумывать: пиши в NOTES как сомнение, не как дефект.
- Каждое замечание: MAJOR (краш/неверная формула/разрыв с TZ) | MINOR | NIT.

## Формат результата (ОБЯЗАТЕЛЬНО)
Файл `/home/survivor/work/prism/docs/dynamic/AT2e_code_review_r5.md`:
- шапка: дата, sha256 AT2e.py и at2e_artifact_summary.py на момент ревью;
- по пунктам 1-7: что проверено, найденные замечания (MAJOR/MINOR/NIT) с
  строчками кода и цитатой TZ;
- NOTES (сомнения без вердикта);
- в конце: `VERDICT: PASS|REVISE|FAIL` (PASS — нет MAJOR; REVISE — есть MAJOR;
  FAIL — код неработоспособен) и маркер `REVIEW_R5_DONE` (последняя строка).

Критерий STOP: если файла TZ или кода нет/бит — STOP, запиши в файл и выйди.
Финальный маркер в stdout: REVIEW_R5_DONE.
