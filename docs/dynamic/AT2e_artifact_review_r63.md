# Внешнее ревью АРТЕФАКТА r6.3 (AT2e T4 main)

Ревьюер: независимый (headless), disk-only (0 запусков модели).
Объект: `results/AT2e_t4_main_r63_pulled/at2e_s1_r6_3.json` (sha256 `815a7d53f0a8…`),
`.log`, `.manifest.json`, `at2e_s1_r6_3_summary.json`; код-машина `experiments/at2/AT2e.py`;
ТЗ `docs/AT2e_prereg.md` (блок r6.3); ссылки: r6-артефакт (заморожен),
`reanalysis_r6_audit.json`, смок `results/AT2e/at2e_smoke_r6_3.*`.

Метод: exec фактического кода (`import AT2e` из дерева HEAD — только константы и
чистые функции, `main()` под `__main__`), пересчёт вердиктов/флагов/полей по
сохранённым метрикам, сверки sha/md5, лог-верификация. Все численные сверки —
bit-exact или ≤1e-9 относит. (указано).

---

## 1. Провенанс-цепочка — PASS

- **script_sha**: `206bdd5c183c64ded801d9f0aa51a1533db9c24803fdf9c2c9d4be10a943dd57` в
  `artifact.header` == `git show HEAD:experiments/at2/AT2e.py | sha256sum` (HEAD c15a0b7;
  AT2e.py последний раз менялся в 9b0ba76 — sha того коммита тот же). Механизм подтверждён:
  `experiments/kaggle_at2e/build_kernel.py` инжектит `AT2E_SCRIPT_SHA = sha256(локальный
  AT2e.py на момент билда)` в T4-bootstrap (+ assert целостности встроенного текста);
  лог: «T4-режим: script_sha=206bdd5c183c… из env». Canary r6.3 — тот же script_sha.
- **Машина**: `machine`/`machine_subrevision` = r6.3/r6.3 в header, config, manifest;
  `config.tz = r6.3`, `config.revision = r6.3`.
- **RUN_NAME** = `at2e_s1_r6_3`, `smoke=false` (config). **r6 не перезаписан**: sha256
  `results/AT2e_t4_main_r6_pulled/at2e_s1_r6.json` = `def89af952d8…` ==
  `artifact_sha` в r6-манифесте; r6 header: machine r6.2/r6, seed 0, dur 4786.3 s — не изменён.
- **Invariants**: `r5_sfloor_18dirs=false`, `r5_kappa_dual_threshold=false`,
  `r6_kappa_rdisc=true` — все три по чек-листу (+ 12 остальных true).
- **Сиды**: `SEED=0` (header.seed, config.seed), `SEED_NULL=1234` (config.seed_null,
  stage1b.seed_null, лог «seed=1234»).
- **Манифест**: `artifact_sha` == sha256 файла; `log_sha` == `header.log_md5` == md5(.log)
  (пересчитано). `manifest.script_sha` == header. `manifest.trackio_run = at2e_s1_r6_3`.
- **S1-гейты в артефакте**: pool sha True, jcache_l12 = None (T4-skip, `AT2E_NO_JCACHE=1` —
  согласовано с логом), fla guard True; `S1b_pool_fp = None` (T4-skip, r5.2.1 E-m1).
- **det_main**: 8 forward, `all_ok=True` (baseline/b0j0/b0j1/verify_hi/floor md5).
- **G_vjp_fd**: ok=True (rel_ov=1.11e-2 ≤ 0.05) — подъёмы валидны.

## 2. Вердикты = функция сохранённых метрик — PASS

- `AT2e.cell_verdict` (фактический код, exec) по 16 primary-клеткам == saved: **16/16**
  (mismatch=0). Recovery c14 (NOT_TESTABLE) — тоже совпадает.
- `AT2e.global_verdict(cells_p)` = **SCRATCHPAD_CANDIDATE** (9 FOUND + 4 SHO, 4 дока;
  saved `global` и `global_under_r5_2_tree` — те же); `global_verdict_r6` == saved
  `global_under_r6_tree` = SCRATCHPAD_CANDIDATE.
- `AT2e.stage1b_verdict(null_cells, "SCRATCHPAD_CANDIDATE", cells)` = **ARCHITECTURE**:
  reproduced = 4 (c100–c103 все FOUND); trained L12/t32 primary: c8 FOUND, c10 FOUND,
  c12 SHO, c14 NT → tr_found = 3/4; rate: null 1.0 ≥ trained 0.75 → ARCHITECTURE
  (не LEARNING: reproduced ≥ 1 И null_rate ≥ tr_rate). `verdicts.final` = ARCHITECTURE.
  Прим. NIT(2): в чек-листе «trained 2/4 (c8/c10 FOUND, c12 SHO, c14 NT)» — числа r6
  (там c12 NT → 2/4) и r6.3 (c12 SHO → 3/4) перемешаны; фактический пересчёт — 4/4 vs 3/4,
  исход ARCHITECTURE в обоих случаях.
- **κ-флаги (r_D-гейт)**: пересчёт `D_k(a)=|2κ_k−q_k|` (обе амплитуды), `r_d_per_k`,
  `s_vals` и `AT2e.kappa_gate_r63` по 14 normal-клеткам — saved `D_lo/D_hi/r_d_per_k/
  kappa_flags/kappa_blocked/kappa_noise_*` совпадают **bit-exact** (diff=0.0) и по правилу
  (s_hi>0.5 И r_D≥6.75 И k∈{1,2,4,8}):
  - c14: **blocked=True**, k=4 решательный: s_hi=1.831, r_D=18.62 (a²-систематика —
    совпадает с r6-реанализом, r_D=18.6); k=7: s_hi=0.563, r_D=2.60 → шумовой, вне окна;
    k=8: s_hi=0.025 (≤0.5) → флаг не поднимается при r_D=6.91 (S16k-логика).
  - c1: s_hi>0.5: k7 (s=0.683, r_D=1.71, вне окна), k8 (s=0.918, r_D=1.18, в окне) →
    **blocked=False**, noise_window=[8] (шумовой, не блокирует).
  - c4: k7 (s=0.661, r_D=6.20 < 6.75 → шумовой), k8 (s=0.651, r_D=1.06) → blocked=False,
    noise_window=[8].
  - c12: k8 (s=0.553, r_D=0.736) → blocked=False, noise_window=[8].
  - c3/c11 (denom_below_floor): r3-правило, fail_cause=kappa_r3_rule — NT (denom), не κ.
- **Recovery — exploratory**: `per_cell` — ровно 16 primary; `per_cell_recovery =
  {c14: NOT_TESTABLE}`; глобальный — primary-only (13/16; recovery не входит).
  Прим. NIT(2): чек-лист ожидает recovery-клетки 1/4/12/14; факт — только c14
  (c1/c4/c12 под r6.3-κ больше не NT ⇒ не цели recovery; лог «recovery: целей = 1 [c14]»)
  — согласовано с правилом (TZ r6 §3.13), чек-лист устарел.

## 3. Новые r6.3-поля — присутствие и корректность — PASS c 2 MAJOR-находками

- **A-разложение (TZ (д))**: для всех 16 клеток со stage1d:
  - `A_transfer = gap × gain_tprime` — точно (≤1e-12); `gap = λ(v*;t′)/λ(v*_t′;t′)`,
    `gain_tprime = λ(v*_t′;t′)/λ(B0max;t′)`, `A_transfer = λ(v*;t′)/λ(B0max;t′)` — все
    алгебраически согласованы.
  - `b0max_lam_tprime` = max по 32 B0-направлениям `2·mean(q_K1)/(q0 + a_p²·τ·ε0)` из
    `probe_b0_tprime` — пересчёт c0/c6/…/c15 совпадает (≤1e-12). (TZ (м): база A —
    «НЕОПТИМИЗИРОВАННЫЙ B0-максимум» — 32 столбца B0; 33-й кандидат (pencil) — старт
    подъёма, не знаменатель A. Формулировка чек-листа «против 33 кандидатов» — неточна,
    код соответствует TZ.)
  - **λ(v*;t′) = gap·λ(v*_t′;t′)** (`lambda_vstar_at_tprime`): пересчёт 16/16 точный;
    источник значения = `pos_spec.lambda_K1_tprime_vstar` (совпадает 16/16).
  - A_transfer r6.3: медиана 0.418 (16), диапазон [0.0024, 0.9668]; 13 FOUND/SHO:
    медиана 0.498; counterfactual (A≤0.3) — только c9 (A=0.251) — совпадает с TZ (м).
- **A2 (TZ (б))**: 16/16: `v0_recheck.certificate == pencil_v0.value`;
  `v0_lambda_obj == v0_recheck.lambda_obj` (измеренный λ(v0), i=1-проба);
  измеренный ≠ pencil_val **16/16** (в целом — да); монотонность λ(v*) ≥ λ_measured(v0)
  16/16; `ascent_below_pencil = False` во всех (по построению); `v0_pencil_used=True` 16/16.
  Лог сверен с артефактом (pencil-строка t-подъёма: измер./сертификат ==
  v0_recheck/pencil_v0, 16/16).
- **A3 (TZ (в))**:
  - `probe_b0_tprime` = 32 × {k=0..8: q} — структура OK; **dz НЕ сохранены** → MAJOR-1.
  - `ascent_tprime`: 16/16 имеют `early_stop_iter` + `rel_gn_last` (None при stop на i=1:
    c3, c11 — легитимно); stop: 10× power_limit (16 ит.), 6× eta_floor (c2 i=8, c3 i=1,
    c5 i=5, c10 i=13, c11 i=1, c13 i=3); **v0_idx/v0_pencil_used/pencil_val для t′-подъёма
    не сохранены** → MAJOR-1. Механизм 33-го кандидата отработал — лог-верификация:
    у каждой из 16 клеток ДВЕ строки «ascent: pencil v0: измер. λ=… vs сертификат …»
    (t и t′) — строка печатается только при `v0_pencil_used`; monotonicity от старта
    (λ(traj[0]) ≥ измер. pencil λ в t′) — 16/16.
  - `gap_null {p10, p50, jbest_t, rule}` — пересчёт из `b0_q_hi` + `probe_b0_tprime`
    (ламбда-объекты 2·mean(q_K1)/(q0+a²·eps_fixed)) — 16/16 совпадает (jbest, p10, p50).
    Report-only (rule: «гейдом — след. ревизия»), в гейт не входит — подтверждено.
- **Permutation-null (TZ (к))**: лог: «null: permutation 320 параметр-тензоров
  (seed=1234, r6.3 content-matched, CPU-perm+chunked-device)» — 320 тензоров, seed 1234;
  null-клетки c100–c103 (wiki/math/code/chat L12 t32): полный пайплайн (verify normal,
  linear_ok=True, rank 3/3, stage1d gate.pass=True, b3/b2 присутствуют), **все 4 FOUND**;
  floor_global null = 4.22e-12 (8 замеров).
- **B3 (TZ (е))**: `per_amp.{a_lo,a_hi}.b3[k]` для всех 17 записей (16 primary + recovery)
  × 2 амплитуды × k=1..8: `top_dz` = 5 пар [idx, val], `argmax_flip` (int), `proj_self`,
  `proj_next` (finite) — структура полная, 272 блока.
- **B2 (TZ (д))**: `b2.qfut_pct/lam_gain/lam_v0_over_ref` — пересчёт 16/16 совпадает
  (qbar_fut(a_hi) vs 64 ref'а; λ(v*)/λ(v0); λ(v0)/median(ref λ_K1, τ=1e-2)).
- **Hygiene (TZ (ж))**: `audit_nonfinite = []` (пустой список — нет NaN-молчания);
  независимый скан артефакта: 0 не-finite; `det_main.all_ok=True`; `G_vjp_fd.ok=True`.
- **Смок**: `at2e_smoke_r6_3` — 25/25 OK, в т.ч. **S16a–S16k 11/11** (κ r_D: decisive /
  noise-window / out-of-window / a² / a³-синтетика / floor-noise regression (r6 c1 k8:
  не блокирует) / a²-in-window regression (r6 c14 k4: блокирует) / D_lo=0 edge /
  sub-threshold / analytic A' / degenerate-гард); status=smoke, machine=r6.3.

## 4. Сверка с r6 (преемственность) — PASS c MAJOR-находкой (прогноз TZ)

- **r6-реанализ** (`reanalysis_r6_audit.json`, disk-only, генератор
  `experiments/at2/reanalysis_r6_audit.py`): `verdicts_new` = **9F+4SHO+3NT**,
  `per_cell` == r6.3 `per_cell`: **mismatch 0/16 — прогноз подтверждён** (c1/c4 → FOUND,
  c12 → SHO, c14 NT). `global_r6_tree` = SCRATCHPAD_CANDIDATE; stage1b = ARCHITECTURE
  (rate 1.0 ≥ 0.75, под r6.3-перестановкой re-run — исполнен).
- **κ (что изменилось)**: `kappa_old_blocked [1,4,12,14]` → `kappa_new_blocked [14]`:
  c1 (r_D=1.182), c4 (r_D=1.064), c12 (r_D=0.736) сняты (шум, r_D 0.74–1.18 как в TZ),
  c14 держится (r_D=18.62 — a²-систематика). В r6.3-прогоне те же подписи (разд. 2).
- **1d / A3 (что изменилось)**: A3-фикс исполнен (33 кандидата в t′, лог 16/16), но
  **количественный прогноз TZ (в) НЕ подтверждён** → MAJOR-2. TZ (в): «знаменатель gap
  падает ~в 5–6 раз ⇒ gap r6.3 ≈ 4–6× выше r6 (c6 0.011→0.20, c2 0.013→0.15,
  c13 0.024→0.18, c10 0.007→0.13)». Факт (r6 → r6.3, gap):
  c6 0.0115→0.0136 (×1.2), c2 0.0127→0.0127 (×1.0), c13 0.0241→0.0268 (×1.1),
  c10 0.0066→0.0065 (×1.0). Знаменатель λ(v*_t′;t′): ×0.58–1.5 (не 5–6× ниже).
  Механизм: t′-подъём от pencil-старта всё ещё извлекает большой мультипликативный gain
  (gain_tprime 10.7–233.9× от B0max, медиана 35.2) ⇒ знаменатель не обвалился.
  **Вердикт не затронут**: гейт gap≤0.3 не менялся в r6.3 (TZ (в): «ГЕЙТ В r6.3 НЕ
  МЕНЯЕТСЯ»); все 16 stage1d gate.pass=True, max gap = 0.037 (c5) — запас 8.1×,
  min gap = 1.3e-5 (c11). robust_found_sho пересчитан после прогона (summary: 13/13) —
  как TZ и предписал. Прогноз «4–6×» — помечен в TZ как «проекция», но зафиксирован в
  препреге и коммит-сообщениях — обязательна поправка в дoku перед публикацией.
- **Что не изменилось**: c3/c11 NT (denom_below_floor, kappa_r3_rule); c0/c2/c5/c6/c7/
  c8/c9/c10/c13/c15 — те же вердикты; c14 NT (κ k4) в обоих.
- **floor_global**: r6 = 1.3328599e-11, r6.3 = 1.3329877e-11 — Δ=9.6e-5 относит.
  (0.0096% ≤ 0.021% границы TZ (г)) — согласованно (A4: q_quant без p_max).
- **A (reanalysis, r6-данные)**: медиана 16 = 0.418; old-10-set (r6 FOUND/SHO):
  A ∈ [0.251, 0.967], медиана 0.5206; new-13-set: медиана 0.4984; counterfactual
  (B0max без подъёма, A≤0.3) — только c9 (0.2507) — все числа TZ (м) воспроизведены.

## 5. Смета/тайминг — PASS

- **duration_s = 4309.6 s = 71.8 мин** ≤ TZ (н) «≈80 мин main» (бюджет-верхняя граница;
  r6 был 4786.3 s = 79.8 мин — Δ −477 s). wall(started_at→finished_at) = 4309.6 s ==
  duration_s точно. Canary: 448.8 s ≈ 7.5 мин ≤ «canary ~10 мин».
- **fwd_s/vjp_s** в header = 4.33/8.41 — провенанс-константы pre-study r1 (TZ §6),
  идентичны r6; измеренные T4-значения canary r6.3: fwd 0.213 s, vjp 0.755 s
  (зафиксировано в canary-артефакте).
- **vram_peak = 4.71 GB ≤ 12 GB** — canary r6.3 (тот же script_sha 206bdd5c, 2026-11-24
  19:59, до main): GPU-det True, cells_ok, «AT2E_T4_CANARY_DONE», status=ok.
- **status = ok**; маркер «AT2E_MAIN_DONE» в конце лога; T4-обёртка: bootstrap →
  MAIN_DONE за 4370.8 s wall (wrapper log, results/kaggle_out/at2e-t4-main).
- **trackio — T4 (не пишет локально)**: bootstrap ставит `AT2E_TRACKIO=0` (TZ §6b);
  в `results/kaggle_out/at2e-t4-main/` нет `.trackio` — зафиксировано: **source of truth
  = лог** (`header.log`, `log_md5`); бэкилл migration-скриптом при необходимости.
  (`manifest.trackio_run` — имя, а не запись в БД.)
- **Summary = чистая функция**: `at2e_artifact_summary.py` (HEAD, последний фикс 68141a1 —
  та же ревизия, что и при генерации) детерминирован: двойная регенерация byte-identical,
  сохранённый summary == выход генератора на этом артефакте.

---

## Находки

**MAJOR-1 (чек-лист 3, A3).** Препрег-спека хранения TZ r6.3 (в) не исполнена:
«в probe_b0_tprime сохранять dz (0 доп. форвардов)» — `probe_b0_tprime` содержит только
q (32×9); `ascent_tprime` не содержит `v0_idx`/`v0_pencil_used`/pencil-значения (для
t-подъёма эти поля есть — асимметрия). Последствие: 33-й кандидат в t′ (A3-фикс,
«идентичное усилие 32+8») **не пересчитывается с диска** — только лог-верифицирован
(16/16 «ascent: pencil v0»-строк для t′ + монотонность от старта). Вердикт не затрагивает
(гейт не менялся; запас 8.1×), но AGENTS p.10 (store — единственный источник; disk-only
реанализ) нарушена для A3-части. Фикс: сохранить Zp (dz) + v0-поля t′-подъёма в stage_1d
→ новая ревизия машины (r6.3b) + re-run + публикация обоих вердиктов; либо задокументированное
отступление с пометкой «A3 disk-верификация — по логам».

**MAJOR-2 (чек-лист 4, 1d).** Количественный прогноз TZ r6.3 (в) («gap r6.3 ≈ 4–6× выше r6;
c6→0.20, c2→0.15, c13→0.18, c10→0.13») опровергнут данными прогона: факт ×1.0–1.2
(c6 0.0136, c2 0.0127, c13 0.0268, c10 0.0065). Вердикты не затронуты (гейт 0.3 не менялся;
reanalysis-прогноз 9F+4SHO+3NT/ARCHITECTURE подтверждён 16/16). Обязательна поправка
преpreg-текста/карточки до публикации: «4–6×» не может повторяться в paper (числа — из
артефакта, не из прозы); факт: знаменатель не обвалился, т.к. gain от pencil-старта
оставался большим (10.7–233.9× от B0max).

**MINOR-1 (чек-лист 4, reanalysis).** `reanalysis_r6_audit.json`, note stage1b:
«permutation-null r6.2-era data» — самопротиворечиво: null в r6 был **Gaussian**
(лог r6: «null: reinit 320 параметр-тензоров (seed=1234)», r6.2-механика); permutation
введён в r6.3. По смыслу ясна (данные null из r6-стоура; под r6.3-перестановкой re-run —
исполнен в самом r6.3-прогоне), но формулировка вводит в заблуждение.

**MINOR-2 (чек-лист 3, summary).** `summary.run_summary.tprime_fix_monotonicity.property`
(фиксированная шаблонная строка генератора, написанная на r3-данных): «t'-подъёмы —
бюджет исчерпан, принятых n_traj … нет early-stop». Для r6.3 неверно «бюджет исчерпан»
у 6 клеток (c2/c3/c5/c10/c11/c13 — eta_floor, traj 0–12 из 16); «нет early-stop»
корректно только в смысле генератора (rel-stop на i=1: 0 случаев — `tprime_early_stop_n=0`
с артефактом согласован). Числа summary верны; текст — устаревший шаблон.

**NIT-1 (чек-лист 2).** Чек-лист перемешал r6/r6.3 rate-сравнение (2/4 vs 3/4) —
фактический пересчёт: null 4/4 vs trained 3/4 (c8 F, c10 F, c12 SHO, c14 NT) → ARCHITECTURE.

**NIT-2 (чек-лист 2, recovery).** Чек-лист ожидает recovery-клетки 1/4/12/14; факт — c14
(единственная NT с mode=normal и κ-блока). Согласовано с правилом TZ r6 §3.13;
уточнить чек-лист.

**Положительные факты** (для карточки): 16/16 вердикты = чистая функция сохранённых
метрик; κ-флаги bit-exact по правилу; A/gap/gain алгебра точно; A2 — траектория целиком в
измерениях (16/16, pencil ≠ измер. 16/16); permutation-null 320 тензоров, null 4/4 FOUND;
B3/B2 полные; audit_nonfinite пуст; det_main + G_vjp_fd + canary (VRAM 4.71 GB) +
smoke S16a–k 11/11 — все PASS; 71.8 мин ≤ 80-минный бюджет.

---

## Вердикт

Результат r6.3 (9F+4SHO+3NT, SCRATCHPAD_CANDIDATE → ARCHITECTURE) полностью
верифицирован по диску и совпадает с пререг-прогнозом реанализа 16/16. Однако артефакт
не исполняет препрег-спеку хранения TZ r6.3 (в) (MAJOR-1: A3 не disk-only
реверифицируема) и препрег-прогноз (в) опровергнут данными прогона (MAJOR-2) — оба
требуют фиксации до публикации (re-run с сохранением dz + v0-полей либо задокументированное
отступление; поправка препрег-текста).

VERDICT: REVISE

AT2E_ARTIFACT_REVIEW_R63_DONE
