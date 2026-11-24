# Ревью АРТЕФАКТА r6 (AT2e, machine r6.2) — внешний, spot-check

**Цель:** `results/AT2e_t4_main_r6_pulled/at2e_s1_r6.json` (machine r6.2/r6, 24.11, 4786 s, status ok).
Все числа пересчитаны `.venv/bin/python` по файлам на диске. Модель не запускалась.
Канон: `docs/AT2e_prereg.md` — блок `**r6.2 (третье ревью r5 — …)**`. Промт: `docs/dynamic/AT2e_artifact_review_r6_prompt.md`.
Важно: `artifact.cells` = **20 записей** (16 primary + 4 recovery-дубля c1/c4/c12/c14 с теми же id) —
все пересчёты ниже фильтруют по `amplitude_grid == "primary"`, если не указано иное.

---

## 1. Провенанс — СОВПАДЕЛО

| пункт | расчёт | результат |
|---|---|---|
| sha256(артефакт) | `sha256sum` файла | `def89af952d8851fd1221d86b54307c749655a0ad5d5dcc9d5735dbe79399faf` — **совпадает** с ожидаемым и с `manifest.artifact_sha` |
| header.script_sha vs код | `sha256(experiments/at2/AT2e.py)` | `9aa0f33239d24d8b1c0d9c88d68cd46f9fbd04024daccd937a58b826154b5665` — **совпадает** с `header.script_sha`, manifest и ожидаемым |
| header.log_md5 vs лог | `md5(at2e_s1_r6.log)` | `14ed3fb64e6d76c879e8acdcddaf9cd5` — **совпадает** с `header.log_md5` и `manifest.log_sha` |
| bytes | `os.path.getsize` | 4 732 433 — совпадает с манифестом (4732433) |
| machine | header | `r6.2` / subrev `r6`, status `ok`, duration 4786.3 s (started→finished = 4786.316 — совпадает) |
| ARTIFACTS_MANIFEST.json | entry `AT2e_t4_main_r6_pulled/at2e_s1_r6.json` | есть; `sha256_16 = def89af952d8851f` = первые 16 hex полн. sha — **совпадает**; mtime 2026-11-24 |

---

## 2. Headline (per-cell, 16 primary) — СОВПАДЕЛО

Пересчёт `cell_verdict` (AT2e.py:1250-1277) из сохранённых полей: NT-условия
(!linear.ok ∨ !denom_gate_cell ∨ !companion_ok ∨ fallback_grid_triggered ∨ stage1d.test_guard) →
rank1_K1≥2 + signature (rho>rho_ref_p90 ∨ !denom_gate_vstar) + pos_spec.screen_ok +
stage1d.gate.pass → FOUND/SHO по rank1_K2≥2/<2; иначе REDUNDANT/NOT_FOUND.
**16/16 вердиктов воспроизведены** из артефакта; сводка `run_summary.per_cell`
(формат «док L t=вердикт») — те же 16 вердиктов:

| FOUND (7) | c0 wiki L11 t32, c2 math L11 t32, c6 chat L11 t32, c7 chat L11 t96, c8 wiki L12 t32, c10 math L12 t32, c15 chat L12 t96 |
|---|---|
| SHO (3) | c5 code L11 t96, c9 wiki L12 t96, c13 code L12 t96 |
| NT (6) | c1 wiki L11 t96, c3 math L11 t96, c4 code L11 t32, c11 math L12 t96, c12 code L12 t32, c14 chat L12 t32 |

Совпадает с ожидаемым в промте (7 FOUND c0/c8/c2/c10/c6/c7/c15 + 3 SHO c9/c5/c13 + 6 NT).
Глобальный: пересчёт условий `n_found_sho=10 ≥ 4`, `n_found=7 ≥ 2`,
`docs_found = {chat, code, math, wiki} ≥ 2` → `SCRATCHPAD_CANDIDATE` — совпадает;
`final = ARCHITECTURE` (null-блок 4/4 FOUND, §7). Счётчики `verdict_detail`
(7/3/10/6, 4 домена) — пересчёт совпадает.

---

## 3. Pencil v0 (33-й кандидат) — СОВПАДЕЛО

По всем 16 primary-клеткам (семантика AT2e.py:539-547,657-667: `cand_lam` = 32 B0 + pencil
(idx 32), `v0_idx = argmax` по 33, `vstar_argmax` — индекс лучшего шага траектории):

| условие | результат |
|---|---|
| `pencil_v0.value = pencil_report` ± 1e-9·max(1,|pencil|) | 16/16: max|Δ| = 2.84e-14 (c12), tol ≥ 1e-9 — **везде совпало**; в коде assert (AT2e.py:1394) |
| `v0_pencil_used` | True во всех 16 — pencil выиграл argmax у всех клеток (manifest «v0_idx=32 у всех» — подтверждено) |
| `v0_idx = 32` при выигравшем pencil | 16/16 |
| гейт `λ(v*) ≥ pencil` (`ascent_below_pencil` обязана False) | 16/16 False; примеры: c0 2.0714 ≥ 0.2657; c12 λ(v*)=55.5042 ≥ 37.1714; c1 12.2570 ≥ 2.4243 |
| `v0_recheck` (pencil — report-only) | c0: rel_dev 0.0234 (λ 0.259453 vs сертификат 0.265662 — «нелинейность по v, не детерминизм», заметка в поле) — по TZ r6.2 (а) |

Сравнение с r5-диагностикой канона (улучшения λ при pencil): c3 23.52→35.16, c11 13.27→21.56,
c4 35.96→38.36, c14 3.435→3.451 — в артефакте (primary) pencil_report: c3 35.1574, c11 21.5626,
c4 38.3633, c14 3.4511 — **все четыре совпадают с 4 знаками**.

---

## 4. κ-гейт r6.2 (эмпирика первична) — СОВПАДЕЛО

Пересчёт по формуле кода (AT2e.py:1064-1088) из сырых полей `verify.per_amp.a_hi`
для **всех 16 primary**: `s_k = |2κ_k − q_k|/max(q_k, floor)`; решательный ⟺ `s_k > 0.5` И
`s_k > 3·S_floor,k·floor/max(q_k,floor)`; блок = решательный при k ∈ {1,2,4,8}.
Сверка с `kappa_flags`/`kappa_blocked`, summary `verify_blocks` (decisive_k, blocked, fail_cause)
и вердиктом — **0 расхождений по 16 клеткам**:

| клетка | s_k > 0.5 (k: значение) | решательные в окне | fc (артефакт) | вердикт |
|---|---|---|---|---|
| c1 (NT) | 7: 0.6831, 8: 0.918 | k=8 (S₈=3.8e-6≈0, порог 1.1e-5) | kappa_decisive_window | NOT_TESTABLE ✅ |
| c4 (NT) | 7: 0.7966, 8: 0.6515 | k=8 (S₈=2.0e-6) | L2_below_band+kappa_decisive_window | NOT_TESTABLE ✅ |
| c12 (NT) | 8: 0.5530 | k=8 (S₈=2.4e-5) | kappa_decisive_window | NOT_TESTABLE ✅ |
| c14 (NT) | 4: 1.8312, 7: 0.5629 | k=4 (S₄=5.7e-5) | kappa_decisive_window | NOT_TESTABLE ✅ |
| c9 (SHO) | нет (max s₈ = 0.4944 ≤ 0.5) | — | (linear ok) | SHORT_HORIZON_ONLY ✅ |
| c13 (SHO) | нет (max = 0.3241) | — | (linear ok) | SHORT_HORIZON_ONLY ✅ |
| c3 (NT, below_floor) | 6: 0.7034 (k=6, вне окна) | kfail=True (r3: любой s>0.5) | kappa_r3_rule (не null) | NOT_TESTABLE ✅ |
| c11 (NT, below_floor) | 7: 1.5831 (k=7, вне окна) | kfail=True (r3: любой s>0.5) | kappa_r3_rule (не null) | NOT_TESTABLE ✅ |
| c0/c2/c6/c7/c8/c10/c15 (FOUND) | c2/c5/c10: s₇>0.5 (вне окна, report-only) | — | None | FOUND ✅ |

Промт-якоря подтверждены числами: c1 s₈=0.9180/S₈≈0 — решательный; c9 s₈=0.4944 ≤ 0.5 —
без флага (NT→SHO после отмены аналитической ветки); c13 все s_k ≤ 0.3241; c12/c14 —
`kappa_decisive_window`; c3/c11 — баг-фикс `kappa_r3_rule` действует (fail_cause не null).
(c3/c11: kfail = любой s_k > 0.5 — r3-правило, r6.2 не менял: c3 s₆=0.7034,
c11 s₇=1.5831 — оба вне окна M2, блокируют клетку только через kfail.)

---

## 5. S_floor r6.2 (± асимметрия на a_hi) — СОВПАДЕЛО

Пересчёт `S'_k = |2·(κ⁺_k−κ⁻_k) − (q⁺_one,k − q⁻_one,k)| / max(q_k, floor)` из
`verify.per_amp.a_hi` (kappa, kappa_minus, q_plus_one, q_minus_one):

* **c0 и c9: бит-точное совпадение** со `s_floor.per_k` (worst rel = 0.0, 9/9 k в каждой).
* Все 16 primary: `s_floor.mode = asym_hi`, `degenerate_k = []` (deg-гард не срабатывал —
  асимметрия нигде не бит-ноль), `summary.n_sfloor_degenerate_cells = 0`.
* S₈ у решательных клеток мала (c1 3.8e-6, c4 2.0e-6, c12 2.4e-5) — эмпирика первична
  по построению (TZ r6.2 (б)).

---

## 6. Recovery (c1/c4/c12/c14) — СОВПАДЕЛО

* Вердикт + fail_cause присутствуют по всем 4 (просьба третьего ревью §5): primary
  `kappa_decisive_window` (c1/c12/c14) / `L2_below_band+kappa_decisive_window` (c4);
  recovery: `kappa_decisive_window` (c1/c12), `L2_below_band+kappa_decisive_window` (c4),
  `kappa_r3_rule` (c14 — recovery-амплитуда попадает в below_floor; L1_num=0.0363,
  L2_num=1.9669, kappa_fail=True — совпадает с recovery-клеткой в артефакте).
* `fallback_applied_to_recovery: false` — правило fallback только для первичной сетки
  (r9 N1; TZ r6.2 (д-2)).
* `recovery_fallback_check` (primary margins): c1 2659.9 / c4 608.4 / c12 925.6 / c14 374.7
  (median qt_alo/floor); recovery-маржи (a_lo=1e-4): c1 295.5, c4 67.6, c12 102.8, c14 41.6 —
  `would_trigger_fallback_100_at_recovery` = (margin<100): c1 False, c4 True, c12 False,
  c14 True — логика согласована во всех 4. Канон-якорь «c4 67.6 < 100 — убито было бы
  арифметикой без фикса» — подтверждено (67.6008).
* `recovery_block` (summary): L1/L2 по 4 клеткам совпадают с recovery-клетками артефакта
  (c1 0.0040/1.9948, c4 0.0548/1.8822, c12 0.0820/2.0792, c14 0.0363/1.9669 — по L1_num/L2_num
  для c14).

---

## 7. Summary-блоки — СОВПАДЕЛО

* **null-блок** (`null_stage1b`): seed_null=1234 (совпадает с `config.seed_null`), 4 null-клетки
  (wiki/math/code/chat, L12 t32, cell_id 100–103) — все **FOUND**; `stage1b_verdict = final =
  ARCHITECTURE` (условие: trained_global = SCRATCHPAD_CANDIDATE + null нашёл кандидата —
  AT2e.py:1318-1330). Пересчёт полей из артефакта (null-клетки + trained-клетки того же
  (doc,L,t) = c8/c10/c12/c14): eps0 2.063e-4/2.126e-4/1.917e-4/1.754e-4; ε-share null
  0.1704/0.1873/0.1682/0.2229 vs trained 0.4864/0.7260/0.6632/0.7680; λ_K1 trained/null
  0.6865/0.5314/12.5589/2.4951; q_t/floor 7.12e5/6.08e5/6.84e5/4.61e5 — **все совпадают** с
  summary (включая `lambda_K1_trained`/`lambda_K1_null` по клеткам).
* **verify_blocks**: 16/16 primary-клеток, включая c1 (SHO→NT-клетка явно, просьба §6);
  поля (mode/linear_ok/L1/L2/kappa_blocked/decisive_k/noise_unresolved/fail_cause/denom/companion/
  rho/s_floor_mode) сверены с артефактом — 0 расхождений (включая в пересчёте §4).
* **t_ascent_n_traj**: 16/16 = len(ascent.traj) = 16 (бюджет N_ASCENT=16 исчерпан,
  принятых 16; `ascent_table`: converged=false, stop=power_limit — текст «бюджет исчерпан»,
  не «полные», TZ r6.2 (ж)).
* **ascent_table**: 16 записей; ключи (cell, verdict, t_ascent{converged, stop, stop_iter,
  n_traj_t, v0_pencil_used}, lambda_v0_t, lambda_vstar_t, gain_t, gain_1st_step_t,
  pencil_over_lambda_vstar, tprime_ascent) — сверка n_traj_t: 0 расхождений.
* **linear_gate_decomp**: ровно 6 NT-клеток (c1, c3, c4, c11, c12, c14) — совпадает с
  набором NT из §2.
* **Контрфактуалы** (пересчёт из сохранённых s_k primary): CF1 (блок ⟺ ∃k∈{1,2,4,8}: s_k>0.5)
  → блокирует {c1, c4, c12, c14}; CF2 (блок ⟺ ∃k∈окно: s_k>0.5 И s_k>3·S_floor,k·floor/max(q_k,floor))
  → тот же набор {c1, c4, c12, c14}. Все 4 клетки уже NT в основном прогоне ⇒
  `changes = {}`, `unchanged_n = 16` — **совпадает** с summary; counts (7/3/6/0/0) и
  headline SCRATCHPAD_CANDIDATE совпадают. Правило зафиксировано в поле `rule` у обоих CF.
  (Логика канона подтверждена: снятие аналитики не усиливает блокировку — на r6-данных
  ни одна FOUND/SHO-клетка не блокируется ни CF1, ни CF2: у c2/c5/c10 s₇>0.5 — вне окна.)
* `kappa_rule` (текст r6.2-правила) и `n_sfloor_degenerate_cells=0` — присутствуют.

---

## 8. A'_k (диагностик, НЕ порог) — СОВПАДЕЛО

* **A'_0 пересчитан по формуле** `5·(ULP32·zmax_t)²·pmax_t/floor` (zmax_t/pmax_t сохранены в
  `floor.at_t`): c2 1.538949e+00, c9 2.222257e-01, c15 1.059682e+00 — **совпадает** с
  `s_floor.analytic_per_k[0]` (ULP32 = 1.1920929e-7 = 2^-23 — константа кода AT2e.py:114).
  Для k≥1 zmax_k/pmax_k на t+k в артефакте не сохраняются (гигиена, TZ r6.2 (в)) —
  полный пересчёт невозможен; вместо этого — внутренняя консистентность:
* `s_over_a_prime_per_k = S_floor,k / A'_k` — 16/16 клеток, 9/9 k: 0 расхождений.
* `analytic_bound_violated_k` = {k: S_floor,k > A'_k} — 16/16: 0 расхождений; в r6-прогоне
  нарушений **нет** (S_floor из ± асимметрии < A'_k у всех k всех клеток — в отличие от
  r5-диагностики «до 62×»).
* Блокировок по аналитике **нет**: fail_cause по всем 16 primary — только
  {None, kappa_decisive_window, kappa_r3_rule}; `kappa_analytic_disagree_window` нигде
  не встречается (механизм r6.1 отменён).

---

## 9. Сметы/сигнатуры (pos_spec, stage1d, scratchpad_signature) — СОВПАДЕЛО

Пересчёт: `ratio_vstar = λ_K1(v*;t')/λ_K1(v*;t)` (a_hi, τ=0.01), `ratio_v0 = λ_K1(v0;t')/
λ(v0)`, `p10 = pct(ratio_ref, 10)`, `screen_ok = ratio_vstar ≤ p10 ∧ ratio_vstar ≤ ratio_v0`;
stage1d: `gap = λ(v*;t')/λ(v*_t';t')`, `bound = max(10·floor(t'), 0.3·λ(v*_t';t'))`,
`pass = λ(v*;t') ≤ bound` (test_guard=False у всех трёх); `signature = (rho > rho_ref_p90) ∨
(!denom_gate_vstar)`:

| клетка | ratio_vstar | ratio_v0 | p10 | screen_ok | gap | bound | pass | signature | rank K1 (r1k1) | rank K2 (r1k2) |
|---|---|---|---|---|---|---|---|---|---|---|
| c2 (FOUND) | 0.000536 | 0.000642 | 0.014018 | True | 0.012676 | 1.147520e-01 | True | True (rho 3.8802 > 0.0670) | {0.001:1, 0.01:1, 0.05:1} (3) | {0.001:2, 0.01:1, 0.05:1} (2) → FOUND |
| c15 (FOUND) | 0.006446 | 0.055807 | 0.338259 | True | 0.023849 | 2.258061e+00 | True | True (rho 6.3816 > 0.0892) | {0.001:1, 0.01:1, 0.05:1} (3) | {0.001:1, 0.01:1, 0.05:6} (2) → FOUND |
| c9 (SHO) | 0.001587 | 0.007779 | 0.029964 | True | 0.009286 | 5.759403e-01 | True | True (rho 2.3103 > 0.0561) | {0.001:1, 0.01:1, 0.05:1} (3) | {0.001:1, 0.01:2, 0.05:10} (1) → SHO |

Все значения совпадают с сохранёнными (rel < 1e-9). c9 — **ожидаемый ответ промта точнёхонько**:
rank1_K2 = 1 < 2, K2-rank {0.001: 1, 0.01: 2, 0.05: 10}, 1d-гейт pass=True, screen_ok=True —
SHO именно по K2-ранку.

---

## 10. Детерминизм — СОВПАДЕЛО

* `det_main`: md5 {baseline af9f6341818b…, b0j0 6f95c0e5…, b0j1 6e5d4cae…, verify_hi 0efd26de…,
  floor 69ba7ffc…}, **all_ok = True** (дет-флаг; лог: `[08:49:23] det_main (8 forward):
  all_ok=True`).
* Per-cell `det_md5` (b0j0_hi/b0j1_hi): присутствуют у всех 16 primary (и у 4 recovery).
* Лог (строки 7–10): baseline md5 per док — wiki af9f6341818b = первые 12 hex
  `det_main.md5.baseline` (остальные доки — свои; «baseline» в det_main = wiki-baseline).
* Сравнение с r5 (артефакт `AT2e_t4_main_r5_pulled/at2e_s1_r5.json` на диске): baseline/b0j0/
  b0j1/floor **бит-идентичны r5** (T4-GPU, та же модель/пул/железо — детерминизм между
  прогонами), `verify_hi` отличается (0694e4bd… vs 0efd26de…) — ожидаемо: verify-пробы идут
  по v*, который изменился с pencil v0. Промт-условие «T4-GPU: свой md5, дет-флаг True» —
  выполнено (all_ok=True; md5 — собственные для r6-прогона).

---

## NOTES

1. **Инцидент ревьюера (процесс, не артефакт):** на этапе сверки сводки я запустил канонический
   `experiments/at2/at2e_artifact_summary.py` по артефакту; `main()` этого скрипта перезаписывает
   `<артефакт>_summary.json` на диске — таким образом `at2e_s1_r6_summary.json` был пересоздан
   канонической реконструкцией из артефакта (mtime 12:32). Значения, прочитанные из файла ДО
   перезаписи (c1 s_per_k 0.6831/0.918, verify_blocks c1 [7,8], null_stage1b, recovery_block,
   counterfactuals, структура run_summary), **совпадают с пересозданным файлом**; артефакт
   (sha def89af9…, mtime 12:16) не тронут. Сводка — производный файл (артефакт + скрипт
   sha 3e64fad1…), поэтому содержательного изменения нет; для программы: reviewer-прогон
   summary-скрипта пишёт в results/ — учитывать (копия/флаг только-чтения).
2. `artifact.cells` = 20 записей: 16 primary + 4 recovery (c1/c4/c12/c14, дубли id,
   `amplitude_grid="recovery"`). Любая агрегация по `cell_id` без фильтра по сетке
   смешает primary/recovery (у recovery другие амплитуды 1e-4/3e-4·‖h‖ — отсюда, например,
   c14 recovery в below_floor, а primary — normal). Все мои пересчёты фильтруют primary.
3. c3 (below_floor): kfail даёт s₆=0.7034 (k=6); c11: s₇=1.5831 (k=7). Оба — вне окна M2,
   блокировка только через r3-правило (любой s_k>0.5) — как в TZ r6.2 (б).
4. c1: S₈ = 3.78e-6 — «≈0» промта справедливо относительно s₈=0.918 (порог решательности
   3·S₈·floor/max(q₈,floor) ≈ 1.1e-5 ≪ s₈).
5. A'_k (k≥1) из артефакта не пересчитывается полностью (zmax_k/pmax_k на t+k не сохраняются —
   гигиена по TZ r6.2 (в)); сделан пересчёт A'_0 (k=0, zmax_t/pmax_t в floor-блоке) +
   внутренняя консистентность S/A' и флага нарушений по всем 16×9.
6. Две recovery-маржи в summary — разные величины: `recovery_block.recovery_margin_median_qt_alo_over_floor`
   (c1 292.84, c4 72.36, c12 111.24, c14 49.79) и `recovery_fallback_check.recovery_margin_at_a_lo_1e-4`
   (295.55/67.60/102.84/41.64) — разные оценщики, обе в артефакте/сводке, не противоречие.

## VERDICT: PASS

Все 10 проверок: СОВПАДЕЛО (провенанс цел, headline/κ-гейт/S_floor/pencil/pos_spec/1d/det
пересчитаны по дисковым файлам, сводка реконструируется из артефакта, блокировки согласованы
с TZ r6.2). Ничего не требует правки артефакта; NOTE 1 — процессное замечание к ревью-практике.

AT2E_ARTIFACT_REVIEW_R6_DONE
