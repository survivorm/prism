# Ревью AT2e r6.7 артефакта (внешнее, независимое)

REVIEW_R67_ARTIFACT: PASS

## MAJOR (нарушают протокол/числа/вердикт)

Нет. Числа, логика вердикта, провенанс и регрессия r6.5-машины сходятся при
независимом пересчёте (см. «Проверено»). Ни один MAJOR-пункт не найден.

## MINOR (неточности, требующие правки)

- **M-1. M1 не исполнялся в T4-main, хотя TZ §6 планировал `AT2E_R67_M1=1`.**
  Лог строка 2: `R67_M1=False`; артефакт `r6_7.m1_enabled: false`, `X_M1: null`.
  Причина: T4-bootstrap (`experiments/kaggle_at2e/at2e_t4_main.py:25-31`) не
  экспортирует `AT2E_R67_M1` → кодовый дефолт 0 (`AT2e.py:121`). TZ §6 допускает
  split-путь («M0 в первом ядре, M1 отдельным ядром ТОЙ ЖЕ ревизии»), правило
  решения (прерг) M0-only и не зависит от M1 (X_M1 вторичен, значим только при
  X ≥ 9; здесь X = 2), отклонение задокументировано в карточке
  (ref-exp.md:2090-2095). Тем не менее вторичный предикат `X_M1`
  «публикуется всегда» (TZ §3 / прерг) — фактически опубликован как `null` с
  объяснением. Не меняет вердикт; требует либо явного follow-up (M1-ядро той же
  ревизии), либо пометки в прерге/карточке, что split-путь закрыт нулём.
- **M-2. Маркера `POSTHOC_R67_DONE` НЕТ в файле** `results/AT2e_r67_posthoc_gates.json`
  (ключи: check/gates/failures; файл целиком прочитан). Скрипт пишет маркер только
  в stdout (`experiments/at2/at2e_r67_posthoc.py:349`: `print(f"POSTHOC_R67_…")`).
  Карточка утверждает обратное: ref-exp.md:2103
  («`results/AT2e_r67_posthoc_gates.json`, `POSTHOC_R67_DONE`») и ref-exp.md:2261
  («`at2e_r67_posthoc_gates.json` (POSTHOC_R67_DONE)») — фактическая ошибка в
  durable-доке. Прецедент проекта — маркер ВНУТРИ файла
  (`results/_audit_checks/at2e_r65_selfcheck.json` → `"marker":
  "AT2E_R65_SELFCHECK_DONE"`). Перед коммитом: добавить `"marker":
  "POSTHOC_R67_DONE"` в репорт (переписать JSON, sha файла изменится — пересчитать)
  либо исправить формулировки в карточке.
- **M-3. Имя финального маркера лога расходится с TZ.** Лог завершается
  `AT2E_MAIN_DONE` (at2e_s1_r6_7.log:578 — repo-конвенция, как в r6.5:
  at2e_s1_r6_5.log:335), а TZ r6.7 §0.6/§7 предписывали `AT2E_R67_DONE`
  (и `MARKER: AT2E_R67_DONE` в лог И артефакт); в артефакте маркерного поля нет.
  Завершённость прогона не вызывает сомнений (финальная строка + `header.status:
  "ok"` + AT2E_MAIN_DONE), поэтому не MAJOR; перед коммитом — либо поправить TZ/
  карточку на фактическое имя, либо добавить маркер в артефакт.
- **M-4. Манифест без `prereg_sha256`.** TZ §7 перечисляет в манифесте
  `prereg_sha256`; `at2e_s1_r6_7.manifest.json` его не содержит (как и манифест
  r6.5 — repo-конвенция). В артефакте поле `prereg_sha256: null` (T4: файла в
  ядре нет — задокументированный путь кода, `AT2e.py:3004-3005`, лог строка 575).
  Эффективная провенанс-связь на месте: post-hoc C1 (file == pre-run константа
  `610bb893863f…`, `at2e_r67_posthoc.py:50-53,148-156`) + смок-артефакт с тем же
  sha (`results/AT2e/at2e_smoke_r6_7.json` → `r6_7.prereg_sha256`). Перед коммитом —
  дописать `prereg_sha256` в манифест (null + источник сверки) или поправить TZ §7.

## NIT (стиль/формулировки)

- **N-1.** ref-exp.md цитирует «TZ §11» 5 раз (строки 2090, 2091, 2107, 2945, 2953),
  но в `docs/dynamic/TZ_AT2e_r6_7.md` раздела §11 НЕТ (разделы 0–10): план
  `AT2E_R67_M1=1` и смета 2.9–3.2 ч — в §6. Сами описания верны, неверен только
  номер раздела.
- **N-2.** ref-exp.md:2107/2953 — «main 159.8 мин»; факт: `header.duration_s =
  9574.5` = 159.57 мин (20:00:58.84 → 22:40:33.33). Правильно ≈ 159.6.
- **N-3.** ref-exp.md:2949 — опечатка «Verдикты» (латинская V в кириллическом слове).
- **N-4.** Строки лога в формате TZ §7 (`RUN_RC`, `VERDICT_R67:`, `GATES: C0..C7`,
  `MARKER:`) не воспроизведены дословно: фактически — `r6.7: X=…` (строка 576),
  `r6.7 in-run gates: C2 ok=…, C3 ok=… (C0/C1/C4/C7 — post-hoc)` (строка 577).
  Вся требуемая информация присутствует; формат — repo-конвенция, не ошибка.
- **N-5.** Подпись `matched_shams()` (AT2e.py:1162) не совпадает с TZ §4.2
  формально: в TZ параметры `n_sham, n_ascent` и `cell_tp`, в коде — константы
  `N_SHAM`/`N_ASCENT` и флаг `m1` (cell_p собран как в stage_1d). Поведение
  идентично, новых гиперпараметров нет (TZ §2) — косметика.

## Проверено (что конкретно и как — файл:строка)

**Провенанс (sha256/md5 пересчитаны мной, не по памяти):**
- `at2e_s1_r6_7.json`: sha256 = `89b8d6744bd804c373aaf75a32c2310f829430d4177fe114c4944edf0ac04794`
  == `manifest.artifact_sha` == `posthoc C7.artifact_sha`. ✓
- `at2e_s1_r6_7.log`: md5 = `eb7e48fa96c744d3342d50a53442acd6` == `manifest.log_sha`
  == `header.log_md5` (конвенция md5 подтверждена r6.5: TZ §1 «log md5 c69b63cd…» ==
  manifest r6.5 `log_sha` c69b63cd…; md5 r6.5-лога пересчитан — совпадает). ✓
- `docs/AT2e_prereg.md`: sha256 = `610bb893863f0aede79e2f3758842ff70e152fc32f4ad49bd97840063ee59a2e`
  == `PRE_RUN_PREREG_SHA` (`at2e_r67_posthoc.py:50-53`) == `r6_7.prereg_sha256`
  смок-артефакта (`results/AT2e/at2e_smoke_r6_7.json`). ✓ (артефакт r6.7 — null, T4-путь, лог:575)
- `docs/dynamic/TZ_AT2e_r6_7.md`: sha256 = `3ac7af001dd46630ec3e3b220646a2b41513b4256a4d39868a6ba7e23f75de4b`
  == финальный sha в прерге (prereg.md:1823) и в карточке (ref-exp.md:2935). ✓
- `script_sha` = `20f240dd2f9d…` одинаков в: лог:1-2 (T4 env), артефакт header/
  r6_7, манифест, T4-bootstrap (`at2e_t4_main.py:29`), пост-хок C7 (sha256
  `experiments/at2/AT2e.py` == script_sha артефакта, body-diff пуст, полный diff =
  1 строка — `at2e_t4_main.py:30` argv "main" vs "--canary"). ✓

**Арифметика (независимый пересчёт по всем 20 клеткам, не «по памяти»):**
- `A_Q_M0 = 100·#{A_sham_M0 < A_real}/3` — все 16 primary + 4 null: расчёт ==
  артефакт (до 1e-9). Примеры: c0: [0.5428, 0.4300, 0.4849] vs A_real=0.44063 →
  1 ниже → 33.33 ✓; c6/c7: 3 из 3 → 100.0 ✓.
- `strict_max ⇔ #{A_sham_M0 < A_real} == 3`: все 20 клеток — расчёт == артефакт;
  strict_max=True только c6, c7. ✓
- `X = #{strict_max=True} по 16 primary = 2` == артефакт `r6_7.X`; null-клетки
  (c100–c103) в X НЕ входят (пересчитано отдельно; post-hoc C5: n_primary=16). ✓
- `X_rand = 0` (matched_rand пересчёт: ни в одной клетке 3/3 ниже A_real). ✓
- `strict_max_rand` сверен по всем клеткам. ✓
- Биномиальное (p=0.25, n=16, пересчитано вручную): P(X≥9)=0.00747,
  P(X≥10)=0.00164, P(X≥8)=0.02713, P(X≤5)=0.81035 — точное совпадение с
  `r6_7.binom` (и с прергом 0.007470/0.001644/0.027130/0.810345 в округлении). ✓
- Правило вердикта: X=2 ≤ 5 → `NOT_SPECIFIC_TRANSFER`; `verdict_reason`
  «X=2/16 ≤ 5 (P(H₀) = 0.81035)» корректен; порог 9/5/6..8 не сдвинут
  (прерг 1821-1885: «§2 и §3 не менялись ни в одной ревизии» — сверено с кодом
  `AT2e.py:3022-3035` и с TZ §3). ✓
- `n_cells_ratio_lt09 = 14`: семантика `any(lam_t_ratio < 0.9)` (AT2e.py:3038-3040)
  пересчитана по 16 клеткам → 14. ✓
- `transfer_only_advantage = false`: условие (R67_M1 и X≥9 и X_M1≤5) не выполнено —
  корректно. ✓

**r6.5-регрессия (независимо от post-hoc скрипта, моя проверка):**
- По всем 16 primary + 4 null: `A_transfer`, `b0max_lam_tprime`, `gap`,
  `lambda_vstar_at_tprime`, `ascent.cand_lam[33]`, `sham_fpr.A_Q` (все = 0.0 в
  обоих артефактах), `sham_fpr.cos_Q`, `A_sham[3]`, `ascent_tprime.traj` v_sha256,
  per-cell verdict — 0 mismatches (r6.5-артефакт vs r6.7-артефакт). ✓
- `r6_5`-блок в артефакте r6.7 == r6.5-артефакту: `cos_gate_r65 =
  0.24865531420989737`, `cos_sham_n = 60`, qfut 14/14 — побайтово (единственное
  отличие — `cos_sham_note`: «60 значений (3 sham × 20 клеток)» — это и есть
  требуемая TZ §4.5 косметика; в r6.5 было «~63 коррелированные»). ✓
- `A_Q_r65_report_only = 0.0` во всех 16 primary; `nonspecific_by_construction:
  true` во всех 20 r6_7-блоках (16 primary + 4 null). ✓
- Null-клетки: r6_7-блоки present, A_Q_M0 опубликованы (c100/c101=33.33,
  c102/c103=66.67) в `r6_7_null` (4 записи). ✓

**Post-hoc гейты (`results/AT2e_r67_posthoc_gates.json`, прочитан целиком):**
- ВСЕ ok=True: C0 (mismatches=[], 16+4), C1 (file==pre-run, log_na_marker=true),
  C2 (inrun+независимый пересчёт, mismatches=[]), C3 (inrun+per-cell,
  mismatches=[]), C4 (n_real_is_min=17 из 20, per-cell на месте), C5 (4 null,
  n_primary=16), C6 (strict-парсинг обоих артефактов — NaN/Infinity отклоняются),
  C7 (src_sha==script_sha, body_diff_lines=[], full_diff=1 argv-строка,
  manifest==sha256(art7)), X_recompute (X=2/X_M1=None/X_rand=0/
  NOT_SPECIFIC_TRANSFER == артефакт). `failures: []`. ✓
- Логика C1 (at2e_r67_posthoc.py:148-156) — корректный T4-путь: file-ша ==
  pre-run константа + (артефакт null + log-маркер N/A). Не ослабляет проверку:
  pre-run константа зафиксирована ДО прогона (смок-артефакт того же дня несёт тот
  же sha).

**Лог (`at2e_s1_r6_7.log`, 578 строк):**
- Строка 1: `T4-режим: script_sha=20f240dd2f9d… из env (локальный AT2e.py)`;
  строка 2: `machine=r6.7/r6.7, script_sha=20f240dd2f9d, smoke=False, …
  R67_M1=False`. ✓
- Строка 574: `r6.5: cos_gate_r65=0.24865531420989737 (n=60); qfut pass=14/14` ==
  артефакту `r6_5`-блоку. ✓
- Строка 575: `r6.7: prereg_sha256=N/A (T4: файла в ядре нет; сверка post-hoc C1)`. ✓
- Строка 576: `r6.7: X=2/16 X_M1=None X_rand=0 verdict=NOT_SPECIFIC_TRANSFER
  (n_ratio_lt09=14)` == артефакту. ✓
- Строка 577: `r6.7 in-run gates: C2 ok=True, C3 ok=True (C0/C1/C4/C7 — post-hoc)`;
  в артефакте `gates.r67_C2.ok = gates.r67_C3.ok = true` (per_cell — 20 клеток). ✓
- Строка 578: `AT2E_MAIN_DONE`; ABORT-строк в логе нет. ✓

**Прерг (`docs/AT2e_prereg.md:1821-1885`, прочитан целиком):**
- Правило решения не изменено задним числом: пороги 9/5/6..8, M0-предикат
  (строгий максимум пула {real, 3×S_sel} по 16 primary), M1-флаг
  (`AT2E_R67_M1=1`), binom-числа, оговорка ratio<0.9 — как в TZ §3;
  явно зафиксировано, что §2/§3 TZ не менялись в ревизиях. ✓

**TZ → код (`experiments/at2/AT2e.py`):**
- §4.0: `REVISION/MACHINE/MACHINE_SUBREV/TZ_LABEL = "r6.7"` (строки 87-93),
  `RUN_NAME = "at2e_s1_r6_7"` (88) — артефакт не перезаписал r6.5. ✓
- §4.1: `ascent(…, v_start=None)` (549-550); assert взаимоисключаемости
  v_start/start_idx (556-557); `‖v‖−1 > 1e-6 → SystemExit` (595-601);
  `v0_no_certificate = v0_explicit or v0_pencil_used` (604); `v0_source` —
  третья ветвь `"explicit"`, `v0_idx = None` (756-758); все ключи return сохранены. ✓
- §4.2: `matched_shams` (1162-1226): top-3 по λ при t из `asc_t["cand_lam"][:32]`
  (pencil [32] не в отборе), исключение победителя если `v0_idx < 32`
  (факт прогона: v0_idx=32 во всех 20 клетках — ветка-исключение не срабатывала,
  как зафиксировано в TZ §2); подъём при t `v_start=b0[j]`, N_ASCENT=16;
  M0-проба при t′ (2 forward, тот же приём pos_spec); M1 — флаг; знаменатель
  общий `b0max_lam_tp`; новых гиперпараметров нет. ✓
- §4.3: `sham_ascents(history_at_t=True)` (1112-1155): тот же детерминированный
  отбор r6.5 (top-3 по λ при t′, без start_idx-параметра) + подъём при t +
  λ при t′ (M0-стиль); ветка `history_at_t=False` (старое r6.5-поведение) не
  изменена. ✓
- §4.4: r6_7-блоки в `cells[i].stage1d` (16) И `stage1b.cells[i].stage1d` (4)
  (1325-1400, ключ в dict — 1455); корневой `r6_7` (3043-3065); `header`
  `run_revision: "r6.7 (TZ r6.7)"`, machine/machine_subrevision = r6.7. ✓
- §4.5: `cos_sham_note` (3000-3002) = «60 значений (3 sham × 20 клеток)»;
  комментарий `# A_real = A_transfer (перенос v*(t) в t′, 0 шагов)` (1317). ✓
- §4.6: `build_kernel.py:62-75` — ASSERT sha встроенного тела == sha256
  локального AT2e.py; T4-bootstrap несёт `AT2E_SCRIPT_SHA` (at2e_t4_main.py:29);
  в ядре `script_sha` — только из env (лог строка 1). ✓
- §5 in-run C2/C3 (3083-3135): C2(а) бюджеты/stop-коды (+power_limit ⇒
  n_iters_used == N_ASCENT вне смока), C2(б) ‖v‖−1 ≤ 1e-6, C2(в) sel_idx — 3
  разных, без v0_idx при <32; C3 — A_sham_M0 ≠ A_real до 1e-12; fail →
  SystemExit (вердикт не публикуется). В артефакте оба ok=True. ✓
- §4.5/C6: `allow_nan=False` во всех dump'ах (AT2e.py:3248, 3292, 3303;
  posthoc.py:346); strict-парсинг артефакта без NaN (C6). ✓

**Сводка (`at2e_s1_r6_7_summary.json`):** `run_summary.r6_7` побайтово согласован
с корневым `r6_7` артефакта (X=2, X_M1=null, X_rand=0, n_primary=16,
n_cells_ratio_lt09=14, verdict+reason, binom, r6_7_null, per_cell-значения c0/c1/
c8 сверены). r6.5-часть сводки (10F+4SHO+2NT, SCRATCHPAD_CANDIDATE,
ARCHITECTURE) == артефакту. ✓

**Карточка (`docs/ref-exp.md:2068-2135, 2914-2956`):** числа == артефакт/лог
(X=2/16, NOT_SPECIFIC_TRANSFER, P(H₀)=0.81035, n_ratio_lt09=14/16, machine
r6.7/r6.7, script_sha 20f240dd2f9d, post-hoc ВСЕ PASS, C0 0 mismatches, смок
S15: sel_idx=[22,13,28] / A_Q_M0=33.3 / A_Q_M1=66.7 / starts=[1,6,3] — сверено с
`results/AT2e/at2e_smoke_r6_7.json`: совпадает). Оба вердикта на месте: r6.7
(NOT_SPECIFIC_TRANSFER) и r6.5 (10F+4SHO+2NT, SCRATCHPAD_CANDIDATE,
ARCHITECTURE — не пересматривается, «Вердикты r6.5/r6.6 не меняются»). ✓
(Несходства — в MINOR/NIT: M-2, N-1, N-2, N-3.)

**Мелочи:** CJK-гейт (`grep -P "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"`) — 0
строк во всех 12 затронутых файлах (артефакт, лог, summary, manifest, posthoc-
JSON, AT2e.py, at2e_r67_posthoc.py, at2e_t4_main.py, at2e_t4_canary.py,
ref-exp.md, AT2e_prereg.md, TZ_AT2e_r6_7.md). `header.status: "ok"`,
`finished_at`/`started_at` в артефакте == манифесту; duration_s=9574.5.
Canary-артефакт r6.7 в pulled-каталоге отсутствует — его числa (15.6 мин,
4.83GB) проверке не подлежали (вне списка ревью; не влияют на вердикт).

## Вердикт и обоснование

PASS. Независимый пересчёт (не по памяти, по файлам) подтверждает: (1) вся
арифметика r6.7 — A_Q_M0 по 20 клеткам, strict_max, X=2/16, X_rand=0,
binom-p-значения, n_ratio_lt09=14 — сходится с артефактом; (2) вердикт
NOT_SPECIFIC_TRANSFER выведен ровно по пре-регистрированному правилу (X=2 ≤ 5),
правило не менялось задним числом (прерг sha `610bb893863f…` == константа
post-hoc == file == смок-артефакт); (3) r6.5-машина воспроизведена
побайтово (моя независимая сверка 16+4 клеток: 0 mismatches; post-hoc C0
подтверждает) — вердикты r6.5/r6.6 не тронуты; (4) провенанс замкнут:
artifact_sha/log_md5/script_sha в артефакте, логе, манифесте, T4-bootstrap и
локальном исходнике совпадают; post-hoc C0–C7+X все PASS, `failures: []`.
MINOR (M-1…M-4) — отклонения от формулировок TZ (M1-флаг в main, маркер
post-hoc в файле, имя лога-маркера, prereg_sha256 в манифесте) — не влияют ни
на числа, ни на вердикт, ни на провенанс; все они задокументированы и
исправляются правкой дока/досылкой поля без перепуска прогона (правило 10:
store не перепускается ради смены вердикта; вердикт здесь не меняется).
NIT — цитата «TZ §11» (нет такого раздела; имется в виду §6), 159.8→159.6 мин,
опечатка «Verдикты».

REVIEW_R67_ARTIFACT_DONE
