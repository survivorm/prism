# TZ r6.3 DIFF-ревью (повторный чек после MINOR-фиксов)

**Статус протокола (честно):** внешний ревьюер НЕ смог быть запущен — VPN-туннель ngenix
умер (100% packet loss, 24.11 ~21:20); headless-воркер (job 205650, model ngenix-llm:low)
завис на первом API-вызове (0 CPU за 37 мин, убит). Это diff-проверка выполнена **само-
аудитом** по тому же чек-листу (`AT2e_r63_tz_diff_review_prompt.md`), с пересчётами на диске
(0 запусков модели). Внешний ревьюер перезапущен при восстановлении сети ДО T4-прогона
(проверка перед коммитом).

**Как проверял.** Чтение блока r6.3 в `docs/AT2e_prereg.md` + `experiments/at2/AT2e.py`
(r6.3-рабочее дерево, commit 68141a1) + `results/AT2e_t4_main_r6_pulled/at2e_s1_r6.json`
(sha def89af9) + `reanalysis_r6_audit.json` + `docs/AT2e_review_response.md` (R1–R6) +
`results/AT2e/at2e_smoke_r6.log` (смок r63b, 20.11–20.42). Пересчёты — `.venv/bin/python`.

## 1. MINOR-фиксы предыдущего ревью — 6/6 применены

- **MINOR-1 (`_finite_derived`)**: реализован — `AT2e.py` L164 (`_finite_derived(o, path, out)`,
  fail-loud, дот-путь), вызов в дампе L2677 (`artifact["audit_nonfinite"] = _finite_derived(artifact)`). ✓
- **MINOR-2 (смета (н))**: единая база — wall 79.8 мин (4786.3 s из лога); «≈ 80 мин main +
  canary ~10 ≈ 90»; объяснение расхождения 62.3+936/115=70.4 vs wall (overhead null/trackio). ✓
- **MINOR-3/4/5/6 (cited-числа (м))**: S_floor 1e-6…9.9e-3 (max c2 k1 — пересчитано: 0.009923);
  rel_dev main 5.9e-4…2.3e-2; margin 0.0001…0.3887; measured>quant 13/16; floor_global Δ ≤ +0.021%;
  gap_null p50 = 0.545…3.404 (пересчитано по TZ-формуле из артефакта: min 0.545 c5, max 3.404 c10). ✓
- **MINOR-7 (тело TZ §3.10 + комментарий)**: B4-декларация «фильтр, не свидетельство» +
  «Граница вывода» (eff-N≈8) добавлены в §3.10 (3 совпадения); константа R_D_SYS (S_FLOOR_NOISE
  удалён из гейта — только note L122), комментарий «TZ r6.3 (а)». ✓
- **MINOR-8 (Fisher)**: (к) — «rate-сравнение (null_rate ≥ trained_rate); Fisher exact — опция,
  не машина (p_one-sided = 0.214, декоративен)». ✓

## 2. Новый (а) κ r_D-дискриминатор

**TZ↔код — идентично.** TZ: «решательный ⟺ s_hi,k > 0.5 И r_D,k = D_hi,k/max(D_lo,k, floor_q)
≥ 6.75, D_k(a) = |2κ_k(a)−q_k(a)|». Код `kappa_gate_r63` (L1186): `r_d = D_hi[k]/max(D_lo[k],
floor_q)`; `sk > KAPPA_ABS and r_d >= R_D_SYS` → flags; внутриоконный решательный → blocked.
Wiring в `verify_vstar` (L816–819): D_lo/D_hi из сохранённых `per_amp.a_lo/a_hi` (0 доп.
форвардов), `s_vals = D_hi/max(q_hi, floor)` — тот же s_k, что r6.2. S_FLOOR_NOISE из гейта
удалён (S_floor — report-only). Аналитический диагностик — PРАВИЛЬНОЕ сравнение:
`d_over_bound = D_hi/(A'_k·floor)` (абс. vs абс.). ✓

**Теоретические полосы — численно:** (a_hi/a_lo) = 10/3; (10/3)² = 11.111 (a²); (10/3)³ = 37.04
(a³); 6.75 = sqrt(4.1 × 11.111) = sqrt(45.556) = 6.7495 ≈ 6.75 (геом. середина шум/a²). ✓

**S16a–k (смок r63b, 20:41:58) — 11/11 PASS:** a_kappa_decisive (blocked), b_kappa_noise_window
(noise 0–8, window 1,2,4,8), c_kappa_out_of_window (flag7), d_decisive_plus_noise (blocked),
e_noise_window_no_block, h_floor_noise_no_block (q≫floor: noise_window, blocked=False —
r6-регрессия, слепое пятно S16 закрыто), i_a2_in_window_block (blocked), j_dlo_zero_edge
(blocked — floor-гард), k_subthreshold_no_flag (s=0.4 < 0.5 → не флаг), f_analytic
(A'[0] = 5·(ULP32·4)²/floor=1 → 1.1369e-12 ✓), g_sfloor_degenerate (A' + флаг). ✓

**r6-реанализ — r_D пересчитано по артефакту (floor = cell.floor.at_t.used):**

| клетка | D_lo | D_hi | r_D (пересчёт) | r_D (реанализ) | s_hi | класс |
|---|---|---|---|---|---|---|
| c1 k8 | 6.515e-11 | 7.702e-11 | 1.1822 | 1.18 | 0.9180 | шум → снята |
| c4 k8 | 8.491e-10 | 9.031e-10 | 1.0636 | 1.06 | 0.6515 | шум → снята |
| c12 k8 | 4.291e-10 | 3.157e-10 | 0.7358 | 0.74 | 0.5530 | шум → снята |
| c14 k4 | 4.316e-11 | 8.037e-10 | 18.6222 | 18.6 | 1.8312 | a² → держится |
| c9 k8 | 7.725e-13 | 2.406e-11 | 4.9448 | 4.94* | 0.4944 | шум (s<0.5, не флаг) |

*Коррекция к ответке: «c9 r_D=31.1 (a³-класс)» было D_hi/D_lo БЕЗ floor-гарда (floor c9 =
4.9e-12 > D_lo 7.7e-13); под r6.3-правилом r_D = 4.94 (шумовой класс). Вывод не меняется
(s₈ = 0.4944 < 0.5 → не флаг; c9 остаётся SHO). Исправлено в ответке.

**Вердикты — пересчитаны через ФАКТИЧЕСКОЕ дерево** `cell_verdict` (experiments/at2/AT2e.py,
чистая функция) с new-κ (linear.ok = L1≤0.10 ∧ 1.9≤L2≤2.1 ∧ ¬blocked_new):

- c1: NT→**FOUND** (L1=0.0058, L2=2.0026 — оба в пределах; rank/1d пройдены в r6-прогоне);
- c4: NT→**FOUND** (L1=0.0277, L2=1.9508);
- c12: NT→**SHORT_HORIZON_ONLY** (rank1_k2 < 2);
- c14: **NT** (r_D=18.62 — a²-систематика, истинная κ-блока);
- c3/c11: NT (denom_below_floor — q0(a_lo) = 0.1×floor, гейт не тронут);
- итог: **9 FOUND + 4 SHO + 3 NT** (записано в reanalysis_r6_audit.json: verdicts_new);
- global r6-tree: **SCRATCHPAD_CANDIDATE**;
- stage1b: null-клетки c100–103 — под new-κ **не блокируются** (нет s>0.5 в окне у всех 4)
  → null 4/4 FOUND; trained 3/4 (c12 → SHO); rate 1.0 ≥ 0.75 → **ARCHITECTURE** сохраняется.

**Опаска, проверена:** recovery-клетки в артефакте имеют ТЕ ЖЕ cell_id, что primary
(1/4/12/14) — при диск-реанализе по cell_id первичные/реcovery-клетки путаются. Пересчёт
выполнен по primary (amplitude_grid='primary') только; в reanalysis-файле verdicts_new
записаны для primary.

## 3. (в) не-нейтральность A3 — сверено

TZ: median gain t(pencil) = 4.04 vs t′(B0max) = 24.88 (6.2×); проекция P=1.3: c6 0.011→0.20,
c2 0.013→0.15, c13 0.024→0.18, c10 0.007→0.13; «0 флипов» на r6.3 НЕ переносится.
Ответка R1 — таблица 10/10, те же числа (A-таблица 10/10 совпала с въедливым аудитором:
c0 0.441, c8 0.597, c9 0.251, c2 0.967, c10 0.341, c5 0.396, c13 0.852, c6 0.645, c7 0.498,
c15 0.543). ✓

## 4. (м) — сверено с reanalysis-файлом

- gap_null p50 = 0.545…3.404 ✓ (пересчёт, п.1);
- A (r6 FOUND/SHO, 10 кл.): range [0.2507, 0.9668] ≈ [0.25, 0.97], median 0.5205 ≈ 0.52 ✓;
- контрфактуал A ≤ 0.3: **только c9** (0.2507) ✓;
- 9F+4SHO+3NT ✓ (пересчёт, п.2).

## 5. Контрактность TZ↔код

Каждая «r6.3:»-декларация блока в коде: (а) r_D — kappa_gate_r63/verify_vstar ✓; (б) A2 —
lam_cur=lam_probe + v0_recheck.certificate ✓; (в) A3 — dz в probe_b0_tprime + pencil 33-й +
gap_null report ✓; (г) q_quant без p_max + A' ✓; (е) b3-поля ✓; (ж) _finite_derived ✓;
(к) permutation-null (CPU-perm + chunked copy) + rate-сравнение ✓; (л) machine r6.3 +
RUN_NAME at2e_s1_r6_3 + invariants r5_sfloor_18dirs=False, r5_kappa_dual_threshold=False,
r6_kappa_rdisc=True ✓; (н) смета ✓.

## Находки

- **NIT-1:** в `kappa_gate_r63` docstring и 3 комментария было «TZ r6.3 (к)» вместо «(а)»
  — исправлено в том же прогоне (commit после этого файла).
- **NIT-2:** c9 r_D=31.1 в ответке → 4.94 (floor-гард) — исправлено.
- **NIT-3:** reanalysis_r6_audit.json содержал только СТАРЫЕ verdict (carry-over из артефакта);
  verdicts_new (9F+4SHO+3NT + global + stage1b) добавлены в файл — claim из TZ/ответки теперь
  провенанс-подкреплён диском.
- **ПРОЦЕСС (не находка, декларация):** внешний diff-ревьюер не запущен (VPN down).
  Перезапуск — при восстановлении сети, ДО T4-canary; если сеть не восстановится — решение
  оператора (self-check + canary как дополнительная валидация T4-пути).

MAJOR/BLOCKER: **нет.** Формулы (а)–(г) — идентичны коду; robustness-числа — пересчитаны
по диску; провенанс — корректен.

## VERDICT: PASS (self-audit; внешний ревьюер — при восстановлении VPN)

AT2E_R63_TZ_DIFF_REVIEW_DONE
