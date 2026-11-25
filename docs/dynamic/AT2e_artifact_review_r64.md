# Внешнее ревью АРТЕФАКТА r6.4 (AT2e T4 main)

Ревьюер: независимый (headless), disk-only (0 запусков модели).
Объект: `results/AT2e_t4_main_r64_pulled/at2e_s1_r6_4.json` (sha256 `6c47df838c1d…`, 8 329 033 B),
`.log`, `.manifest.json`, `at2e_s1_r6_4_summary.json`; TZ `docs/AT2e_prereg.md` (блок r6.4);
код `experiments/at2/AT2e.py`; верификатор `experiments/at2/at2e_r64_disk_verify.py` (выполнен);
сверка — `results/AT2e_t4_main_r63_pulled/at2e_s1_r6_3.json` (sha `815a7d53…`, manifest r6.3),
`docs/dynamic/AT2e_artifact_review_r63.md` (MAJOR-1), смок `results/AT2e/at2e_smoke_r6_4.*`,
canary `results/kaggle_out/at2e-t4-canary/results/AT2e/at2e_t4_canary.*`, T4-ядро
`experiments/kaggle_at2e/at2e_t4_main.py`.

Метод: exec верификатора (21/21 PASS, RC=0) + собственный disk-only пересчёт (JSON/NumPy,
0 форвардов): m11-идентичность r6.3→r6.4 (рекурсивный diff), pos_robustness (21 cos),
effort_test (21/21), pencil-пересчёт (33-й кандидат), summary-сверки, log/manifest-sha,
размерности. Все числа — из артефактов/логов/кода.

---

## Найденные проблемы

### MINOR-1 (TZ (а), чек-лист 4 — `vstar_tprime_is_start` и декларация в отчёте)

**Факт.** Для c3 и c11 t′-подъём: `ascent_stop="eta_floor"`, `early_stop_iter=1`,
`len(traj)=0` — принятых шагов НЕТ, следовательно v*(t′) — сам СТАРТ. Проверено disk-only:
`min‖vstar_tprime ± pencil_v0‖ = 0.00e+00` (c3: v0_idx=32, pencil_val=141.12; c11: v0_idx=32,
pencil_val=74.62 — оба pencil-старта). При этом `pos_robustness.vstar_tprime_is_start = false`
во ВСЕХ 21 записи.

**Проблема.** (1) Код: `vstar_tprime_is_start = bool(ascent_converged and len(traj)==0)`
(AT2e.py, stage_1d) — True только при rel-stop на i=1 (в прогоне таких 0 — флаг мёртвый:
False/False/…/False), а для ровно того исхода, который описывает TZ (а) («v*(t′) не сдвинулся
(ascent_stop=eta_floor, i=1, нет принятых шагов)»), флаг ложно: по имени он обязан быть True.
(2) TZ (а) требует для таких клеток: «интерпретация = "выровнено с лучшим t′-кандидатом"
(декларировать в отчёте)» — summary-блок `pos_robustness` такой per-cell декларации не содержит
(только общий PROVISIONAL-текст; claims-строки всех 13 — унифицированные «направление подъёма»).

**Не затронуто.** cos вычислен против СТАРТА автоматически (v = v0 при 0 шагов) — требование
TZ (а) по значению выполнено; `ascent_stop`/`early_stop_iter` в артефакте (есть); cos-значения
верны (пересчёт 21/21, д ≤ 2.8e-17); гейт — report-only, вердикт не драйвится.

**Фикс.** Флаг переопределить как «нет принятых шагов» (`len(traj)==0`) или переименовать
(сейчас он означает «rel-stop на i=1»); в summary для клеток с eta_floor i=1 (c3, c11)
декларировать «выровнено с лучшим t′-кандидатом (pencil v0, v0_idx=32)». → r6.5 (отчётный слой,
ре-ран не обязателен).

### MINOR-2 (TZ (з) m10, чек-лист 8 — порядок: смок ПОСЛЕ main)

**Факт.** main: started 2026-11-25T10:08:40, finished 11:19:01 (manifest, лог). Смок r6.4:
started 11:55:51, finished 12:24:35 (manifest `at2e_smoke_r6_4`), т.е. через ~37 мин ПОСЛЕ
окончания main. TZ (з): «Смок r6.4 (m10): S13 force_1d — pos_robustness/effort_test вычислимы
на смок-клетке + disk-only пересчёт 33-го кандидата с нового смок-артефакта — **ДО main** (m10)».

**Не затронуто.** (1) T4-canary был ДО main (09:59:42–10:06:30, 408.4 s, script_sha тот же
655b8f7b, gpu_det=True, vram 4.71 GB ≤ 12, `AT2E_T4_CANARY_DONE`). (2) Смысл m10 выполнен:
смок PASS (S1–S13, S16a–k, `AT2E_SMOKE_DONE`, script_sha=655b8f7b, machine r6.4/r6.4),
смок-артефакт содержит r6.4-поля (vecs_b64 174764, pos_robustness, cand_lam 33),
disk-верификатор на смок-артефакте: 1/1 PASS (RC=0). (3) Вердикты/данные main не зависят от
смока (report-only поля).

**Проблема.** Порядок нарушен: T4-бюджет main-прогона потрачен до превалидации нового
хранения (срок m10 — страховка от «сломанного dump на T4»). Фактически поломки не было
(compact-dump-решение и 10.04MB-indent-факт были сняты до main — TZ (в) «Факт r6.4»).

**Фикс.** Зафиксировать в карточке r6.4: «m10-смок исполнен post-hoc (11:55), canary pre-main
(09:59); превалидация r6.5-Sham — строго до main». → r6.5-процесс.

### NIT-1 (TZ (в)/(з) — проза о размерах и смете)

(a) **Размер compact-артефакта**: TZ «компактный dump = **8.13MB**»; факт — 8 329 033 B =
8.33 MB (десятик.) = 7.95 MiB = 8133 KiB («8.13» — KiB/1000, единица-сдвиг). `indent=1 =
10.04MB` — точно (`.json.tmp` = 10 042 339 B). Порог 10 MB git соблюдён (8.33 ≤ 10).
(b) **Смета**: TZ «≈ 72–80 мин main»; факт duration_s = 4220.1 s = 70.34 мин — на ~2 мин
ниже нижней границы «≈» (база r6.3 = 71.8 мин, 0 доп. ф.-э.; это смета, не гейт).

**Фикс.** Попапка: 8.33MB (compact) / 10.04MB (indent); смета — факт 70.3 мин.

### NIT-2 (гигиена — leftover `.tmp`)

`at2e_s1_r6_4.json.tmp` (10 042 339 B, indent=1-версия) остался в
`results/AT2e_t4_main_r64_pulled/` И в `results/kaggle_out/at2e-t4-main/results/AT2e/`.
Проверено: deep-compare `.tmp` == compact-артефакт (100% совпадение значений — «Факт r6.4»
TZ (в) подтверждён). >10MB → попадёт под pre-commit-gate при staged. **Фикс:** удалить `.tmp`
до коммита.

---

## Проверенные OK-пункты (с числами)

**1. Машина/провенанс (p.10) — OK.**
- `machine`/`machine_subrevision` = r6.4 в header, config, manifest; `header.run` =
  `at2e_s1_r6_4`; `manifest.trackio_run` = `at2e_s1_r6_4`; `config.tz/revision` = r6.4.
- Invariants: `r6_kappa_rdisc=true`, `r6_4_pos_robustness=true` (+ 12 остальных, как в r6.3).
- `manifest.artifact_sha` = пересчитанный sha256 файла (`6c47df838c1d…`); `manifest.log_sha` =
  `header.log_md5` = пересчитанный md5 лога (`d6951b22f0f2…`); T4-копии (kaggle_out)
  byte-идентичны pulled (sha/md5 совпали).
- **script_sha**: manifest/config/header = `655b8f7bd30f…` = sha256 ВСТРОЕННОГО текста AT2e.py
  в `experiments/kaggle_at2e/at2e_t4_main.py` (пересчитано — совпало; механизм builder-inject
  как в r6.3-ревью). Локальный `experiments/at2/AT2e.py` (sha `9a1e803a…`, mtime 25.11 14:31 —
  ПОСЛЕ прогона) отличается от исполненного ровно на 3 строки (2746/2789/2922: `indent=1` →
  компактный `separators`) — ровно TZ-(в) решение «r6.5+ — компактный dump». Исполненный
  скрипт recoverable с диска; лог: «T4-режим: script_sha=655b8f7bd30f… из env».
- Wall: `duration_s` = 4220.1 s; started→finished = 4220.10 s (точно); `status=ok`;
  маркер `AT2E_MAIN_DONE` — последняя строка лога.
- Canary: ДО main (408.4 s, тот же script_sha, VRAM 4.71 GB, gpu_det True, `AT2E_T4_CANARY_DONE`).
- S1: pool sha OK; jcache L12 SKIP (T4, `AT2E_NO_JCACHE=1`, `gates.S1_sha.jcache_l12=null` —
  согласовано с логом и r6.3); fla guard True.

**2. m11-идентичность r6.3→r6.4 (TZ (а): «ЛЮБОЕ расхождение = численный баг») — 0 расхождений.**
Рекурсивный diff 16 primary + 1 recovery + 4 null: единственные отличия — 11 НОВЫХ r6.4-полей
(`b0.vecs_b64`, `ascent.cand_lam`, `stage1d.probe_b0_tprime_C/O1`,
`ascent_tprime.{v0_idx, v0_pencil_used, pencil_v0, pencil_val, v0_recheck, cand_lam_tprime,
pos_robustness}`); все r6.3-значения — идентичны. Явные сверки по клеткам (17×14 полей):
verdict, det_md5, ascent.traj (v_sha256 + lambda_K1), ascent.v, lambda_vstar, v0_sha256,
stage1d.{gap, A_transfer, gain_tprime, b0max_lam_tprime, lambda_vstar_at_tprime, gate.pass,
vstar_tprime, t_prime} — mismatch 0. Вердикты: **9F+4SHO+3NT** (как r6.3); global =
SCRATCHPAD_CANDIDATE (`global_under_r6_tree` — то же); stage1b = ARCHITECTURE (null 4/4 FOUND,
seed 1234 — идентично r6.3). Top-level: verdicts/gates/det_main/audit_nonfinite/secondary_k2/
gzero — «same»; config/header — только метаданные ревизии.

**3. A3-хранение (MAJOR-1 r6.3 — ЗАКРЫТ) — OK.**
- `b0.vecs_b64`: 21/21 записей, каждая 174764 симв. → decode 32×1024 f32; unit-нормы
  (max dev < 1e-6); `sha256(b0_f32→f64)` == `b0.sha256` (21/21).
- `stage1d.probe_b0_tprime_C/O1`: 32×32 × 21.
- `ascent_tprime.{v0_idx, v0_pencil_used, pencil_v0, pencil_val, v0_recheck,
  cand_lam_tprime}`: 21/21; cand_lam — 33 кандидата; `argmax(cand_lam) == v0_idx` (21/21,
  во всех v0_idx=32 — pencil-старт, v0_pencil_used=True).
- **Disk-верификатор**: `21 PASS / 0 FAIL (из 21), RC=0` (pencil_val rel, pencil_v0
  sign-invariant, cand_lam-argmax, pos_robustness cos+pass-bit, b0-unit/sha, effort_test).
- Точности (пересчёт disk-only): λ rel = **0…8.3e-14** (≤ 1e-9; TZ «факт r6.4: 2e-16…9e-12» —
  BLAS-jitter машинозависим, вырожд. NT-клетки c3/c11 хуже: 6.2e-14/8.3e-14 — как заявлено);
  v0 sign-invariant = **5.1e-16…2.2e-13** (≤ 1e-9); **flip на c8 — подтверждён**
  (‖v−v_st‖ > ‖v+v_st‖). 33-й кандидат t′-подъёма теперь пересчитывается disk-only
  (G_p = b0@b0ᵀ; pencil_v0(O1_p, C_p, G_p, eps_fixed, b0_f64)) — MAJOR-1 r6.3 закрыт.

**4. pos_robustness (TZ (а)) — OK (кроме MINOR-1).**
- cos = |ascent.vᵀvstar_tprime| пересчитан для всех 21: д ≤ 2.8e-17 (bit-exact/1 ulp);
  max cos = 0.298767 (c9) < 0.95 ⇒ pass=False 21/21; pass-бит согласован 21/21.
- Gate: `cos_gate=0.95` 21/21; `gate_status` = «PROVISIONAL до r6.5-Sham-калибровки (m6)» —
  униформ (m6 исполнен).
- Клеймы: только 13 primary FOUND/SHO (c0,c1,c2,c4,c5,c6,c7,c8,c9,c10,c12,c13,c15),
  `n_pass=0`; null/recovery — вне клеймов (report) — как TZ.
- M5-early-exit (eps0 ≤ 0): таких клеток в прогоне НЕТ (min eps0 = 1.49e-3, c3) — все 16
  primary + recovery + 4 null имеют stage1d; ветка кода (pencil_v0=None, 1656 стр.) не
  срабатывала — проверять не на чем (засчитано как coverage-примечание).
- Summary per_record = round(артефакт cos, 6) — 21/21; pass/is_start — точно.

**5. effort_test (TZ (б)) — OK.**
- Пересчёт `gap < gap_null.p50`: **21/21 True** (16 primary + 1 recovery + 4 null) — как
  «ожидаемый исход (m7): 21/21 True — подтверждение, не дискриминатор».
- **min gap_null.p10 = 0.132239 (c11) > max gap = 0.054478 (null c100)** — как TZ (0.132 >
  0.0545); по primary+recovery max gap = 0.037024 (c5) ⇒ True при ЛЮБОМ перцентиле (R2-N3).
- Summary per_record (gap/p50/p10/ascent_reduced_gap) — точное совпадение 21/21.

**6. Согласованность summary — OK.**
- per_cell 16/16 (doc/L/t/verdict); global/final = SCRATCHPAD_CANDIDATE/ARCHITECTURE;
  n_found/n_sho/n_found_sho = 9/4/13.
- `tprime_fix_monotonicity` (r6.3 MINOR-2 фикс — data-driven): robust_found_sho = 13 клеток
  (совпадает с пересчётом: FOUND/SHO ∧ gate.pass ∧ ¬near); «t'-подъёмы: 0/16 converged»
  (rel_stop t′ — 0); «eta_floor-стоп: 6 (c2,c3,c10,c11,c5,c13)» — совпадает с артефактом
  (power_limit 15 + eta_floor 6 по 21 записям); `ascent_not_converged_n=16`,
  `tprime_early_stop_n=0` — совпадает; текст теперь согласован с данными (не r3-шаблон).
- `tprime_gain_margin` = 86.6571 = 10.694619 (c5, min gain) / 0.1234131 (c5, max needed) —
  пересчёт точный; `na=true` (все gap ≤ 0.3 = GAP_MARGIN, config) — согласовано.
- `recovery_block.c14`: L1=0.03632837/L2=1.96692889 — точное совпадение с
  `verify.linear` recovery-клетки; margin_median 49.7807 = 6.6357e-10/1.333e-11;
  verdicts/mode/fail_cause — совпадают (NOT_TESTABLE, denom_below_floor, kappa_r3_rule).
- `null_stage1b`: 4/4 FOUND, seed_null=1234, eps0/mode/verdict — точное совпадение;
  floor_global null = 4.220e-12 (лог).
- `t_ascent_n_traj`: 16/16 (primary c14 = 16 power_limit; recovery c14 = 13 — вне блока,
  как primary-only).
- **r6.3-summary**: пересгенерирован r6.4-генератором (mtime 25.11 11:29) — идентичен r6.4-
  summary за вычетом поля `artifact` (1 diff). Это исполненный TZ m2 («cos УЖЕ вычислимо из
  r6.3-стора — r6.3-значения посчитаны сейчас (report)»); r6.3-STORE не тронут
  (sha256 `815a7d53…` == manifest r6.3; log sha `743f9043…` — не менялся).
- `kappa_s_per_k_all`/`verify_blocks`/counterfactuals CF1/CF2 — byte-идентичны r6.3 summary
  (κ-механизм сверен r6.3-ревьюем; данные κ bit-идентичны — рекурсивный diff).

**7. audit_nonfinite / det_main / gates / canary (лог) — OK.**
- `audit_nonfinite = []` + независимый скан артефакта: **0 не-finite** (и в r6.3 — 0).
- `det_main`: 8 forward, `all_ok=True` (лог: «det_main (8 forward): all_ok=True»); baseline/b0j0/
  b0j1/verify_hi/floor md5 в артефакте = md5 в логе (af9f6341/6f95c0e5/6e5d4cae/0efd26de/
  69ba7ffc).
- `G_vjp_fd.ok=True` (rel_ov=1.110e-02 ≤ 0.05, rel_cv=7.588e-04 — лог); `G-zero L23:
  max_dz_fut=0.000e+00 gate=True`; S1 pool sha OK.
- Лог: 21 строка «1d gap=…» (16 primary + 1 recovery + 4 null) — gap-значения совпадают с
  артефактом ТОЧНО (д ≤ 1e-12), bound — в пределах 4-значного дисплея; all pass=True,
  near=False; порядок строк = порядок записей артефакта.
- Перестановка-null: «null: permutation 320 параметр-тензоров (seed=1234, r6.3
  content-matched…)» — как r6.3 (TZ (е): «не меняется»).

**8. Размеры/новое — OK.**
- Артефакт 8 329 033 B ≤ 10MB git-порога (см. NIT-1 о «8.13MB»).
- TZ (е) «не меняется»: κ r_D / permutation-null / A3-pencil / 0.3-гейт / сиды (SEED=0,
  SEED_NULL=1234) — подтверждено m11-diff (0 расхождений) + config (seed 0/1234,
  gap_margin 0.3, rel_stop 1e-6, n_ascent 16 — как r6.3).
- TZ (г)/(д): Sham-асцент и gQR (doc,L) — НЕ r6.4 — в коде/артефакте отсутствуют (правильно).
- Пinned-пути (R2-N2): `cells.*.b0.vecs_b64`, `cells.*.stage1d.ascent_tprime.pos_robustness` —
  совпадают с кодом и артефактом.

---

## Вердикт

Артефакт r6.4 самодостаточен (disk-only): 21/21 PASS верификатором; 33-й кандидат t′-подъёма
пересчитывается с диска (λ rel ≤ 8.3e-14, v0 sign-inv ≤ 2.2e-13, flip c8) — **MAJOR-1 r6.3
закрыт**. m11-идентичность r6.3→r6.4 — точная (0 расхождений по 17 клеткам; вердикты
9F+4SHO+3NT, SCRATCHPAD_CANDIDATE → ARCHITECTURE — не изменились, как пререг). Все TZ-r6.4
report-поля (pos_robustness/effort_test/A3-хранение) присутствуют, пересчитаны и согласованы
с summary/логом; effort_test 21/21 True (min p10 0.132239 > max gap 0.054478); cos-максимум
0.29877 (PROVISIONAL, n_pass=0). Провенанс-цепочка замкнута (sha артефакта/лога/script_sha —
пересчитаны; исполненный скрипт recoverable из T4-ядра). Находки — 2 MINOR (semантика
`vstar_tprime_is_start` + недостающая per-cell декларация в отчёте для c3/c11; смок m10
выполнен post-hoc вместо pre-main) и 2 NIT (прора: 8.33MB вместо «8.13MB» и смета 70.3 мин
вместо «≈72–80»; leftover `.tmp` 10MB) — ни одна не затрагивает вердикт, disk-only свойства
или числа; все — отчётный/процессный слой, фикс в r6.5/до коммита.

VERDICT: PASS

AT2E_ARTIFACT_REVIEW_R64_DONE
