# АРТЕФАКТ-РЕВЬЮ STRAYED B4 — E-17: FD-гейт v2 (machine exp17_fd_gate_v2 r3)

Ревьюер: prism-reviewer (внешний). Объекты: results/exp17_fd_gate_v2.json,
experiments/_audit_checks/b4_exp17_fd_gate_v2.py, experiments/e11_20/exp17_lora_distill.py
(working tree), docs/dynamic/STRAYED_B4_RESULT.md. TZ: docs/dynamic/TZ_STRAYED_B4.md (v1.1 +
заметка о машине r3). Метод: чтение + быстрые exec (пересчёт rel, sha-сверки, git, sqlite).

## VERDICT: PASS

Блокеров нет. Все 10 пунктов чек-листа подтверждены exec-числами. 2 MINOR (процесс/гейт
само-теста), 3 NIT. Данные артефакта корректны и воспроизведены пересчётом.

## Чек-лист

1. **Gate-числа (артефакт) — ✓.**
   results/exp17_fd_gate_v2.json: method=central, eps=0.01, threshold=0.01,
   on_fail="warn (rc=0, no os._exit)", fd_fwd_eps1e2=-0.09112784173339605,
   fd_central=-0.09136079461313784, analytic=-0.09138116240501404, gate_passed=true.
   Пересчёт (exec): rel_central = |fd−analytic|/|analytic| = 0.00022288829929656585 —
   БИТ-в-БИТ с артефактом (0.00022288829929656585); rel_fwd = 0.002772132296755345 —
   БИТ-в-БИТ. Числа лога прогона (/tmp/b4_exp17_fd.log): fd_central=-9.136079e-02,
   analytic=-9.138116e-02, rel_central=2.229e-04 → совпадают с артефактом.

2. **Сравнимость с прошлым прогоном — ✓ (не MAJOR).**
   pool_fp = 58d0612d6a2f3b27 = pool_fp_previous_run (артефакт + [calib]-строка в логе:
   "[calib] wiki: поток с Hub, строк=1, pool_fp=58d0612d6a2f3b27").
   Аналитика: прошлый analytic (карточка E-17, docs/strayed_experiments.md:1598) =
   -9.138116e-02; analytic r3 = -0.09138116240501404 ≡ -9.138116e-02 на 8 значащих цифрах —
   совпадение (проверка `== -0.09138116` ложна только из-за float-разряда, не расхождения).
   Пересчёт rel прошлого прогона из чисел карточки: |−0.07640815+0.09138116|/0.09138116 =
   0.16385 → 1.639e-01 ✓; |−0.08018722+0.09138116|/0.09138116 = 0.12250 → 1.225e-01 ✓.
   previous_run в артефакте (fd_fwd −0.07640815, fd_central −0.08018722, analytic −0.09138116,
   run_rc 3, duration 324.9 s) = числам карточки; скрипт assert-ит точные строки карточки
   (card_numbers): все строки в карточке проверены вручную (строка 1598-я карточка E-17:
   «fd_fwd=-7.640815e-02 fd_central=-8.018722e-02 analytic=-9.138116e-02», «RUN_RC=3»,
   «324.9 s» — присутствуют).

3. **Фикс ядра — ✓ (python-проверка; shell-grep в этой сессии — сломанный алиас:
   ответил «0 matches» при наличии совпадений, перепроверено через python).**
   experiments/e11_20/exp17_lora_distill.py: блок `if fd_check > 0:` начинается на строке 373
   (как в артефакте), заканчивается маркером «J refresh: 2nd-order» (строка 417 — маркер
   существует, split в скрипте корректен). В блоке: `eps = 1e-2  # B4/E-17: central`,
   центральная разность `(pert_plus - pert_minus) @ W0 ... / (2.0 * eps)` (h+eps и h−eps),
   строка «FD gate: WARN, no FATAL (B4/E-17)». `os._exit(3)` в блоке — НЕТ. Остальные
   `os._exit(3)` — ровно на строках 322, 337, 366, 613 (OOM/probe-гейты, на месте, как в
   чек-листе). Аналитическая часть не тронута: `analytic = (W0 @ J_norm_d[:, 0])` — формула
   TZ §1 «W0 @ J_norm[:, 0]».

4. **Провенанс — ✓.**
   script_sha256: sha256sum на диске = 3afd17cd955f088ab2f646ed2bd9dc34e6a2fafe576a28d46caa2098afff88f5
   = артефакт provenance.script_sha256. kernel_fix.sha_before: `git show
   HEAD:experiments/e11_20/exp17_lora_distill.py | sha256sum` = e417574c2b960c5168901b9bc35b5e34b3501ff64938ec636d7a24f723dac9d6
   = артефакт. sha_after: sha256sum working tree = 0fca4db7481e1a9cc837d9b30fc84e71ecbf2381f80c1708be5d9e403ecb9496
   = артефакт kernel_fix.sha_after = provenance.kernel_sha256_after. git rev-parse HEAD =
   257842e09cd53e1596f41c62111c58d30777a192 = артефакт git_commit. started_at 2026-11-29T09:06:10+0300
   ≠ finished_at 2026-11-29T09:09:27+0300; Δ = 197 s ≈ duration_s 197.39 (frac — время
   до dump). Trackio (AGENTS 7.2): в .trackio/prism.db метрики прогонов exp17_fd_gate_v2_r1,
   _r2, _r3; лог r3: «Created new run: exp17_fd_gate_v2_r3», RUN_PROVENANCE {revision r3,
   seed 42, device cpu, model 0.8B, status ok, rc 0}, RUN_RC=0. (started_at trackio 06:05:58Z
   vs артефакта 06:06:10Z — разные границы: wrapper vs t0 в main(); не расхождение.)

5. **Self-test — ✓ (из артефакта).**
   self_test: worst_rel = 2.357722136768647e-13 ≤ 1e-12 (ф64-требование TZ N4), n_trials=50,
   ok=true, note «1D-элемент f(x)=a·x+b, 50 trials, seed 42». Лог: «[B4] self-test (1D):
   worst_rel = 2.36e-13 OK». (Внутренний порог скрипта слабее требуемого — см. MINOR-2.)

6. **Вторично — ✓.**
   secondary_h_norm_level.rel = 0.00013350906976399203 = 1.335e-4; пересчёт:
   |−0.023351609706878662+0.023354727774858475|/0.023354727774858475 = БИТ-в-БИТ.
   note = «не гейт; альтернативный путь из карточки E-17» — «не гейт» на месте.

7. **Сводка — ✓ (с оговоркой по numstat, см. MINOR-1).**
   docs/dynamic/STRAYED_B4_RESULT.md: маркер B4_DONE — последняя строка ✓. Spot-check 5/5
   чисел = артефакт: fd_central -9.136079e-02 ✓, analytic -9.138116e-02 ✓,
   rel_central 2.229e-04 ✓, rel_fwd(1e-2) 2.772e-03 ✓, secondary rel 1.335e-04 ✓
   (+ pool_fp 58d0612d6a2f3b27 ✓, worst_rel 2.36e-13 ✓). «Строки для заказчика»: карточка
   E-17 «Что делать» п.1 (центральная + eps 1e-2, либо убрать os._exit и писать WARN) —
   закрыт: фикс сделал И центральную+1e-2, И WARN ✓; ref-exp — «карточки нет — заводит
   заказчик» (соответствует TZ v1.1/N3: канон править НЕЛЬЗЯ; в git status ref-exp чист) ✓;
   paper — «не трогать», git status чист ✓. git diff --numstat — НЕ в сводке, «дописать при
   коммите» → MINOR-1.

8. **Канон не тронут — ✓.**
   git status --short по docs/paper.md, docs/ref-exp.md, docs/strayed_experiments.md — пусто.
   docs/dynamic/TZ_STRAYED_B4.md — untracked (??), не модифицирован.
   experiments/e11_20/exp17_lora_distill.py — M, ожидаемое исключение (fix-файл).

9. **Скрипт — ✓.**
   CJK-гейт по 4 файлам правки (b4_exp17_fd_gate_v2.py, exp17_lora_distill.py,
   STRAYED_B4_RESULT.md, exp17_fd_gate_v2.json): 0 совпадений (rc=1) ✓.
   dump_json_atomic — импорт из tools/artifact_io + вызов для артефакта ✓. Assert-ы:
   фикс-ядра — 4 (eps=1e-2 в блоке; pert_plus - pert_minus; WARN, no FATAL (B4/E-17);
   os._exit(3) не в блоке) + assert sha_kernel != sha_kernel_head (фикс применён);
   card_numbers — 5 строк карточки + RUN_RC=3 + 324.9 s; assert pool_fp; assert st['ok']
   (self-test) — все на месте и соответствуют TZ §2.

10. **TZ-соответствие — ✓.**
    Поля TZ §3 в артефакте: gate (все 9 полей) ✓, secondary_h_norm_level (4 поля,
    analytic_horm_Jnorm_00 — расширенное имя, допустимо) ✓, kernel_fix (file/block/eps_old/
    eps_new/exit_old/exit_new/sha_before/sha_after; см. NIT-3 по block_lines) ✓,
    pool_fp + calib_line (полная [calib]-строка) ✓, self_test ✓, previous_run (числа
    карточки, assert-сверка) ✓, provenance ✓. WARN-семантика: gate_passed=true; on_fail
    «warn (rc=0, no os._exit)»; лог RUN_RC=0, status ok — даже False не убил бы прогон
    (в ядре ветка `if not ok_fd:` — только print WARN).

## Замечания

1. **MINOR (правка, процесс)** — docs/dynamic/STRAYED_B4_RESULT.md, секция «Отчёт о диффе
   (runbook п.10)». Где: последняя секция сводки. Что: нет `git diff --numstat` по своим
   файлам; ранбук п.10 требует numstat «в конце сводки» (docs/dynamic/STRAYED_RUNBOOK.md:36),
   прецедент B1_artifact_review.md, замечание 1, поставил ровно этот пробел как «правка».
   Почему: процесс-требование; на данные не влияет (канон чист — проверено, п.8). Смягчающее:
   3 из 4 файлов B4 untracked (??) — numstat по ним пуст до коммита, а working tree грязен
   неродственными изменениями (AT0/tools), поэтому «дописать при коммите» по сути оправдано —
   но цитата, обосновывающая откладывание, несостоятельна (NIT-2). Чинить: после коммита
   дописать вывод `git diff --numstat -- experiments/e11_20/exp17_lora_distill.py
   experiments/_audit_checks/b4_exp17_fd_gate_v2.py docs/dynamic/STRAYED_B4_RESULT.md`
   (results/exp17_fd_gate_v2.json gitignored: .gitignore:47 `results/*.json` — в numstat не
   попадает). Серьёзность: правка (процесс), не блокер.

2. **MINOR (правка)** — experiments/_audit_checks/b4_exp17_fd_gate_v2.py, `selftest_fd()`
   (~строка 117): `ok: bool(worst < 1e-6)`. Где: само-тест процедуры. Что: внутренний порог
   1e-6 — это f32-значок TZ N4, а наш прогон f64/numpy, для которого TZ N4 требует ≤ 1e-12.
   Почему важно: фактический worst_rel = 2.36e-13 соответствует более строгому требованию,
   т.е. на числа артефакта это НЕ влияет; но внутренний гейт пропустит f64-регресс
   точности процедуры вплоть до 1e-6 (в 1000× слабее заданного). Чинить: `worst < 1e-12`
   (или выбор порога по dtype). Серьёзность: правка.

3. **NIT (косметика)** — experiments/_audit_checks/b4_exp17_fd_gate_v2.py, docstring:
   «Артефакт: … (machine exp17_fd_gate_v2 r1)» и «задача B4 (№22)», тогда как код
   MACHINE_SUBREV='r3', а TZ v1.1 (N2) — №23. Протухший docstring после r1→r3. Чинить:
   поправить строки в docstring при коммите (само-аудит п.9). Серьёзность: косметика.

4. **NIT (косметика)** — docs/dynamic/STRAYED_B4_RESULT.md: «(B2 MINOR-2 конвенция)» как
   обоснование откладывания numstat. Где: строка 34 сводки. Что: ссылок не существует —
   B2_artifact_review.md на диске нет (только B2_artifact_review_prompt.md; ревью-файл,
   вероятно, удалён по docs-hygiene), в STRAYED_B2_RESULT.md ни одного MINOR-пункта,
   «дописать при коммите» встречается только в самой сводке B4. Несостоятельная цитата
   правила (AGENTS п.11: обоснование без источника ведёт ревью в сторону). Чинить: убрать
   цитату, оставить фактическое обоснование (untracked-файлы → numstat при коммите).
   Серьёзность: косметика.

5. **NIT (косметика)** — results/exp17_fd_gate_v2.json, kernel_fix: поле `block:
   "if fd_check > 0: (строка 373)"` — только новая строка; TZ §3 просил block_lines
   (старые/новые). Старый диапазон — 373–402 (карточка E-17). Данные не пострадали.
   Чинить: в r-ревизии/доке привести оба диапазона. Серьёзность: косметика.

## Резикуальные риски

- Фикс ядра не закоммичен: sha_after = working tree; при сбросе/чистке дерева fix теряется.
  До коммита «P2-прогон с fd_check» воспроизводится только из этого дерева.
- Working tree грязен неродственными изменениями (AT0, tools/*) — numstat при коммите
  обязан быть с pathspec по файлам B4 (см. MINOR-1).
- Лог прошлого прогона /tmp/e17_fd_check.log — источник чисел previous_run; в /tmp, может
  быть вычищен. Покрытие: строки карточки зафиксированы assert-ами в скрипте и перепроверены
  в этом ревью (п.2).

B4_REVIEW_DONE
