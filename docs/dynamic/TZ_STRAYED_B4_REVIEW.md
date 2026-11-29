# TZ-РЕВЬЮ STRAYED B4 (v1.0)

Ревьюер: prism-reviewer (внешний)
Объект: docs/dynamic/TZ_STRAYED_B4.md (v1.0, 2026-11-29; файл untracked)
Ранбук: docs/dynamic/STRAYED_RUNBOOK.md — «### B4 — E-17: FD-гейт починить» (строка 279;
таблица: B4 = строка 23, строка 75). Карточка: docs/strayed_experiments.md
«E-17 — Q5 (+Q1)» (строка 1598). Все exec-проверки read-only; числа — с диска.

VERDICT: PASS

## Состояние на момент ревью (критично для N1)
Фикс ядра из TZ §1.1 УЖЕ применён в working tree (uncommitted):
`M experiments/e11_20/exp17_lora_distill.py` (+17/−8) — центральная разность,
eps 1e-2, WARN вместо os._exit(3), комментарии «B4/E-17». Прогон НЕ выполнен:
results/exp17_fd_gate_v2.json, experiments/_audit_checks/b4_exp17_fd_gate_v2.py,
docs/dynamic/STRAYED_B4_RESULT.md — отсутствуют. mtime: TZ 2026-11-29 08:08,
фикс 08:11 — TZ описывает уже выполненное действие 1 как будущее.

## Чек-лист (10 пунктов)

1. ✓ Соответствие ранбуку/карточке. Шаги ранбука B4 («центральная разность
   (eps 1e-2), WARN вместо os._exit, прогон на живом графе; записать результат
   в артефакт (карточки в ref-exp нет — заводит заказчик)») покрыты TZ §0/§1
   без пропусков: действие 1 = фикс, действие 2 = прогон, артефакт =
   results/exp17_fd_gate_v2.json (имя совпадает с ранбуком). «НЕ в scope»:
   Q1-часть карточки — в ранбуке B4 отсутствует; ref-exp — «заводит заказчик»
   (ранбук, TZ §0); другие os._exit — не FD (п.3). Противоречий нет.
2. ✓ Цифры прошлого прогона (TZ §0). Сверка с карточкой (строки 1607–1610)
   И с фактическим логом /tmp/e17_fd_check.log (на диске, 795 B):
   fd_fwd=-7.640815e-02, fd_central=-8.018722e-02, analytic=-9.138116e-02,
   rel_fwd=1.639e-01, rel_central=1.225e-01, MISMATCH (threshold 1e-02),
   RUN_RC=3, total 324.9 s, l_S=3, seq=64, Qwen3.5-0.8B, CPU — все бит-в-бит
   по TZ, карточке и логу.
3. ✓ Фикс ядра (TZ §1.1). В HEAD (до фикса): `if fd_check > 0:` = строка 373,
   `os._exit(3)` = строка 406 (hunk @@ -402,8 +406,13; print «[FATAL]
   finite-diff spot check failed» строка 405); в HEAD-версии 5× os._exit(3)
   (322/337/366/406/604). В WT фикс уже применён, diff точно по TZ §1.1:
   eps 1e-4→1e-2, (pert−base)/eps → (pert_plus−pert_minus)/(2·eps),
   FATAL+os._exit(3) → print «[WARN] finite-diff spot check failed
   (rel >= 1e-2) — FD gate: WARN, no FATAL (B4/E-17)» без exit. Analytic-ветка
   не тронута (compute_hidden_jacobian, analytic=(W0 @ J_norm_d[:, 0]).item(),
   rel, порог 1e-2 — в diff нет изменений). Остальные 4× os._exit(3) в WT
   (322/337/366/613) — другие гейты: 322 = probe «no target sample»,
   337 = probe OOM, 366 = dead graph (dL/dA_attn/dL/dB_attn = 0),
   613 = v23 refresh OOM — ни один не FD. py_compile: OK.
4. ✓ WARN-семантика (TZ §1.2/§1.3). Внутри TZ непротиворечиво: §1.2 «сбой =
   WARN (rc 0)», §1.3 «даже False НЕ является ошибкой прогона (rc=0)»,
   §4.2 «прогон завершён rc=0 (даже если gate_passed=False)». trackio status
   механически: experiments/trackio_run.py `status = "ok" if rc == 0 else
   "crash"` → WARN ⇒ rc 0 ⇒ status «ok», не «crash». Противоречий нет.
5. ✓ Сигнатуры (TZ §5 STOP). prism/jacobian.py: `_extract_hidden_state(model,
   input_ids, attention_mask, layer_idx)` (строка 165); `compute_hidden_jacobian
   (model, layer_idx, input_ids, attention_mask, create_graph=False, verbose=
   False, h=None)` (строка 520); `h_norm_at_perturbed_h(model, layer_idx,
   input_ids, attention_mask, h)` (строка 759). Совпадают с TZ §5 дословно и
   с вызовами в exp17_fd_local.py (докстринг: «(model, ids, attn, layer) /
   (model, layer, ids, attn, h) / (model, layer, ids, attn)») и с текущими
   вызовами в exp17_lora_distill.py (строки 381/384/392/396). STOP-условие
   не сработало.
6. ✓ Провенанс (TZ §2). Набор полный: machine/machine_subrevision
   («exp17_fd_gate_v2»/«r1» — AGENTS p.10), script_sha256 (ядра ПОСЛЕ фикса +
   нового скрипта), git_commit, started_at/finished_at, trackio-run
   (exp17_fd_gate_v2_r1 — паттерн expNN_*_r{rev}, AGENTS trackio).
   trackio_run.py автоматически пишет в config: started_at, revision, seed,
   device, model, log, script_sha, git_commit; в finish: finished_at, status,
   rc, duration, log_md5. Числа прошлого прогона — из карточки с assert-сверкой
   строкой docs/strayed_experiments.md (AGENTS p.10: факт из источника);
   источник-лог на диске и бит-в-бит (п.2). Противоречий с p.10 нет
   (источник sha_before — N1).
7. ✓ Приёмка (TZ §4) воспроизводима. 4.1 — py_compile (OK) + grep:
   os._exit(3) в блоке fd_check отсутствует (проверено: NO_EXIT_IN_BLOCK по
   строкам 373–420), остальные 4 на месте. 4.2 — rc=0 + артефакт на диске.
   4.3 — сводка STRAYED_B4_RESULT.md с маркером B4_DONE, числа = артефакту
   (spot-check 5), строки для заказчика, git diff --numstat по своим файлам —
   ранбук п.10 существует (строка 36: «Отчёт о диффе: git diff --numstat по
   своим файлам в конце сводки. Правок канона быть не должно»). 4.4 — канон
   не тронут зафиксирован TZ §0 («канон править НЕЛЬЗЯ») и §4.4
   (git status чист по paper/ref-exp/strayed_experiments/strayed_TZ).
8. ✓ Защита от rel_central ≥ 1e-2 при eps 1e-2. WARN-семантика и есть защита:
   прогон не умирает, число фиксируется (gate_passed=False, rel_central в
   артефакте), вердикт в сводке — по фактическому rel_central (TZ §1.3).
   Диагностика докстринга процитирована верно: «rel~1.6e-1 is FD TRUNCATION
   amplified by the ~1000x decoder-tail gain … central barely helps (1.2e-1)
   … use a LARGER central eps (1e-2) or compare at the h_norm level» —
   совпадает с TZ §0.
9. ✓ Скрипт b4_exp17_fd_gate_v2.py (TZ §1.2). Спецификация достаточна:
   код-путь = exp17_fd_local.py — все параметры совпадают с дефолтами
   fd_local: Qwen/Qwen3.5-0.8B, CPU, torch.float32, attn_implementation=
   «eager», load_calibration_data(n_samples=1), l_S=3 (--layer), seq 64
   (--max-length), torch.manual_seed(42) — «как прошлый прогон» (лог:
   l_S=3, seq=64). Новые настройки гейта (центральная, eps 1e-2, порог 1e-2,
   WARN rc 0), вторичные (односторонняя eps 1e-2; h_norm-уровень (0,0) vs
   J_norm[0,0]), self-test, выход — определены. Self-test проверяем: для
   линейного a·x+b центральная FD тождественна аналитике в точной арифметике,
   в float — на уровне шума; поле self_test.rel в артефакте. Команда запуска
   совместима с интерфейсами: run_one.sh <name> <cmd...> — один плоский
   аргумент без вложенных кавычек (безопасен при re-join $* в bash -c; это не
   «inline bash -c '<цитата>'» из AGENTS p.6) + trackio_run.py (run_name,
   --rev/--seed/--device/--model, -- cmd) — как в docstring-примере обёртки.
10. ✓ Формат артефакта (TZ §3) покрывает ранбук («записать результат в
    артефакт (+ лог)»): results/exp17_fd_gate_v2.json через
    tools/artifact_io.dump_json_atomic (AGENTS G6) + лог (run_one.sh
    /tmp/b4_exp17_fd.log; trackio: config.log + finish.log_md5). Поля полные:
    gate {method, eps, threshold, on_fail, fd_fwd_eps1e2, fd_central,
    analytic, rel_fwd, rel_central, gate_passed}, secondary_h_norm_level
    {fd_central_hnorm, analytic_hnorm (J_norm[0,0]), rel, note: не гейт},
    kernel_fix {file, block_lines, eps_old/new, exit_old/new, sha_before,
    sha_after}, self_test, previous_run (assert-сверка с карточкой),
    provenance.

## Замечания

N1. [MINOR] TZ §1.1/§3: фикс уже в working tree (uncommitted; mtime 08:11 >
    TZ 08:08), TZ об этом молчит. (a) Исполнитель, «применяющий» фикс повторно,
    рискует испортить уже верный блок; (b) kernel_fix.sha_before — «sha
    exp17_lora_distill.py ПОСЛЕ фикса» есть, но «sha_before» из working tree
    окажется равен sha_after (WT-sha 0fca4db7… = уже с фиксом), и провенанс
    самопротиворечив (AGENTS p.10). Чинить: строка в §1.1 — «если блок уже
    зафиксирован (grep), НЕ применять повторно — сверить и зафиксировать;
    sha_before = `git show HEAD:experiments/e11_20/exp17_lora_distill.py |
    sha256sum` (HEAD-sha e417574c… ≠ WT)». На результат прогона не влияет —
    только провенанс артефакта.
N2. [NIT] Заголовок TZ: «задача B4 (№22)» — в таблице ранбука B4 = строка 23
    (строка 22 = B3/E-8, строка 75). Цитата указывает на чужой номер;
    содержание однознач («### B4 — E-17», строка 279). Исправить номер.
N3. [NIT] TZ §0: «Q1-часть карточки … — отдельная задача» — в ранбуке задачи,
    покрывающей её, НЕТ (E-17 упомянут только в B4, строки 75/279; Q1-задача
    ранбука — E-33r, строка 29). Фактически — задача заказчика (карточка
    «Что делать» (2)(3): канон правит заказчик). Переформулировать: «вне scope
    B4 (ранбук); в ранбуке не назначена — заказчик». Иначе исполнитель может
    ждать «отдельную задачу», которой не существует.
N4. [NIT] TZ §1.2: self-test «с точностью ~1e-7..1e-9» — полоса специфична
    float32 (шум f32 ~1.2e-7); в float64 у линейного элемента rel ~1e-16,
    т.е. «лучше полосы» — исполнитель, проверяющий полосу, увидит
    «несоответствие». Чинить: «rel ≤ 1e-6 (f32) / ≤ 1e-12 (f64)» либо
    зафиксировать dtype.
N5. [NIT] Для run-vs-run сравнения с прошлым прогоном: в старом логе
    отпечаток пула калибровки `pool_fp=58d0612d6a2f3b27` ([calib] строка).
    Добавить поле pool_fp (или всю [calib]-строку) в артефакт — тогда
    rel_central(v2) и rel_central(v1) сравнимы на одном и том же сэмпле
    (seed 42 + тот же pool = тот же сэмпл).

MAJOR: нет. TZ исполним как есть (без правок, влияющих на результат);
все 10 пунктов закрыты, числа свёрены с файлами на диске (карточка 1598–1610,
лог /tmp/e17_fd_check.log, код HEAD/WT, ранбук 75/279/36, jacobian.py
165/520/759, trackio_run.py, run_one.sh).

TZ_B4_REVIEW_DONE
