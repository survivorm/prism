# AT2e artifact review r4 — T4-main (TZ r6)

- Дата: 2026-11-20
- Ревьюер: внешний (артефакт, не код; модель не запускалась)
- Пересчитанные sha256:
  - AT2e.py: `657a1b9d4a569d3345a6f23bc3838b06018206fc7323cb7bb4816d8aa279f5a8`
  - at2e_s1_r4.json: `cd3ad73898ddca09f2df43aa615714aa200d1dbc6b37c30e6d35df63adb79be5`
  - at2e_s1_r4.manifest.json: `5c812bc7499e728c415b078d59359cb2523454aa1c199c2fcaeb3fa8b4233bf9`
  - at2e_s1_r4.log (sha256): `6c787bb403292f64ecf488eabe57f7295d6c5ea54ca4377caa2fbf455d3c4afd`
  - at2e_s1_r4.log (md5): `8aa15cdb006ab9eebb55a38e6823f921`

## 1. Provenance/интегральность

- **script_sha**: пересчитан `sha256sum experiments/at2/AT2e.py` = `657a1b9d…279f5a8` — совпадает с
  `manifest.script_sha`, `header.script_sha`, `config.script_sha` и строчкой лога
  `[18:16:13] T4-режим: script_sha=657a1b9d4a56…`. **OK.**
- **artifact_sha**: пересчитан sha256 артефакта = `cd3ad738…db79be5` = `manifest.artifact_sha`. **OK.**
- **log_sha**: `manifest.log_sha = 8aa15cdb006ab9eebb55a38e6823f921` — это **md5** полного
  лог-файла (пересчитан: `md5sum` = совпадение; `header.log_md5` — то же значение; код:
  `AT2e.py:2271 "log_md5": hashlib.md5(log_content…)`, `:2278 "log_sha": artifact["header"]["log_md5"]`).
  sha256 лога (`6c787bb4…`) в артефакте/манифесте не хранится. TZ §13 фиксирует только имя поля
  `log_sha`, алгоритм не запинен → с кодом согласовано; пометка **NIT** (имя «sha» на деле md5;
  предположение промпта «log_sha = sha256(лога)» не соответствует кодовой конвенции, но не дефект).
- **Маркер**: `AT2E_MAIN_DONE` — ровно 1 вхождение, последняя строка лога (237-я). **OK.**
  md5 лога считается ПОСЛЕ маркера (полный файл совпадает) → цеплянка честная.
- **header**: `status=ok` (дет-гейт: `det_main.all_ok=true` → «ok» корректен, не `ok_det_warn`),
  `run_revision="r4 (TZ r6)"` ✓ (TZ §13), `seed=0`, `model=/data/Qwen/Qwen3.5-0.8B`,
  `transformers_version=5.15.1`, `canary=null` (T4 main; T4-canary — только в обёртке, TZ §6b — OK),
  `forward_s=4.33`, `vjp_s=8.41` — ровно пины TZ §13 (провенанс pre-study r1) ✓.
- **Время**: started `2026-11-20T18:16:13.490435`, finished `2026-11-20T19:18:30.146174`
  → finished−started = **3736.6557 s** ≈ `duration_s = 3736.7` (расхождение 0.04 с — округление). **OK.**
  Лог: первая строка 18:16:13, последняя 19:18:30 — согласовано.
- **measured_constants**: `{cpu_iter_s: 28.1, cpu_iter_fe: 6.5, trial_fe: 2, t4_iter_s: 1.48,
  t4_fwd_s: 0.2, t4_fe_per_min: 170}` — покомпонентно = TZ §13 (28.1/6.5/2/1.48/0.20/170). **OK.**
- manifest-пары started_at/finished_at = header (бит-в-бит). **OK.**

**Вывод §1: целостность артефакта/манифеста/лога не нарушена; все пины провенанса на месте.**
Единственная пометка: NIT про «log_sha»=md5.

## 2. Схема (TZ §13)

Топ-уровневые блоки: `header, config, smoke, gates, gzero_L23, cells, secondary_k2,
nonlin_probe, cext_ref, det_main, verdicts, stage1b, invariants` — все блоки TZ §13 на месте
(+`smoke`=null, `gzero_L23` — §3.8, в явном списке TZ нет, но гейт §3.8 обязателен; manifest —
отдельным файлом, как «двухпроходный артефакт» TZ §13). **OK.**

Новые r4-поля (промпт) — проверены по ключам:
- `s_floor` per_k + degenerate_k: `cells[i].verify.s_floor = {per_k[9], degenerate_k, vstar_probe_md5}` ✓
- `kappa_noise_unresolved_k`: `verify.kappa_noise_unresolved_k` ✓ (c1: [7,8]; c6r: [2,4]; остальные [])
- `kappa_blocked`: `verify.kappa_blocked` (bool; True только c13 primary/recovery) ✓
- `ascent_stop`: `ascent.ascent_stop` (18/18 = "power_limit") ✓
- `v0_lambda_obj`: `ascent.v0_lambda_obj` ✓ (c0: 0.05984189712861687 = сводка `lambda_v0_t`, точное совпадение)
- `a_prime`: `pos_spec.a_prime` и `stage1d.a_prime` ✓
- `amplitude_grid`: per cell ("primary"×16, "recovery"×2) ✓
- `global_under_r5_2_tree`, `global_under_r6_tree`: `verdicts.*` ✓
- `verdict_detail`: `verdicts.verdict_detail` (счётчики + gaps_to_labels + split) ✓
- `measured_constants`: `header.measured_constants` ✓ (значения — §1)

**ИЗВЕСТНЫЙ ПРОПУСК (подтверждён)**: `stage1b` = `{seed_null, n_cells, cells, verdict}` — в
блоке НЕТ `hnorm` (блочного), `response_floor_check` и `relative{lambda_ratio_trained_vs_null,
eps_scale_factor, split_half_rho}` (TZ §13: «null (если 1b): {seed_null, hnorm,
response_floor_check, per cell: как cells, relative: {...}, verdict}»). Пер-клеточные записи
stage1b полные (hnorm есть per cell: 176.96/181.06 и т.д.), verdict на месте.
Оценка влияния на вердикт: **нет** — правило stage1b (TZ §5/§4, код `stage1b_verdict`):
ARCHITECTURE ⇔ ≥1 null-клетки с verdict ∈ {FOUND, SHORT_HORIZON_ONLY} по **идентичному
пер-клеточному пайплайну** (rank/λ + 1d + weak-скрин); все данные этого пайплайна в артефакте
(§4 ниже). Пропущенные `relative`-поля — отчётные (отношения trained/null λ, масштаб ε,
split-half ρ), в правило решения не входят. → **MINOR** (уже зафиксирован как известный;
вердикт не искажается).

Прочие отклонения схемы:
- **MINOR**: `config` тоньше списка TZ §13. Есть (в иных именах): `n_random=64`, `tau_primary=0.01`,
  `gap_margin=0.3`, `a_lo_rel=3e-4`, `a_hi_rel=1e-3`, `a_lo_recovery=1e-4`, `a_hi_recovery=3e-4`,
  `kappa_window=[1,2,4,8]`, `kappa_abs=0.5`, `s_floor_noise=3.0`, `n_ascent=8`, `eta0=0.2`,
  `eta_min=0.01`, `rel_stop=1e-6`, `a_floor_rel=1e-9`, `recovery_max_cells=5`, `seed_null=1234` —
  все значения совпадают с TZ §3/§6. Нет в config: `cell_ids`-список (derivable из cells),
  `pool_sha`/`jcache_sha` (значения — только в логе: «S1: pool sha OK (ded634f7d16c…)»;
  гейт `S1_sha.pool=true`), `layers/positions/docs`-списки, `H_windows`, явный `taus`, gqr-seed,
  блоки `pos_spec`/`stage1d`/`rho_gates`/`gqr`. Провенанс воспроизводимости несколько беднее
  декларированного, но не влияет на вердикты.
- **NIT**: `invariants` — 10 записей из 18 TZ §7 (1,2,4,12,14,15,16,18 + r4_s_floor_kappa,
  r4_monotone_ascent), все true. TZ §13 блок `invariants` без детального списка; остальные
  инварианты, видимо, считаются выполненными по построению и не фиксируются.
- `cext_ref = None` — **не дефект**: TZ §14 «T4: cext_ref не в T4-main, §6b»; лог:
  «S1: jcache L12 SKIP (T4: cext_ref — CPU-follow-up, TZ §6b; AT2E_NO_JCACHE=1)».
- `gates`: `S1_sha{pool:true, jcache_l12:null, fla_guard:true}`, `S1b_pool_fp=null` (T4 — jcache
  не грузится), `G_floor{16, floor_global=1.3328599113450012e-11, per_cell=глобальный для всех 16}`
  (r3 M3: floor_q = max по 16), `G_b0_ortho` (отклонения ортогональности ≤2.23e-15 (f64),
  norm_f32 ≤5.73e-9), `G_denom`/`G_linear` per cell, `G_kappa_r6`, `G_vjp_fd{rel_ov=0.0111,
  rel_cv=7.59e-4, ok=true}`, `G_pos_spec_ref` (per cell n_ref=16, n_ref_finite=16, ratios_finite).
  Все гейт-блоки на месте. **OK.**
- `secondary_k2` (4 ключа: wiki/math × L11/L12 t32 — §3.7) и `nonlin_probe` (те же 4 — TZ §13)
  на месте. **OK.**

**Вывод §2: схема согласована; MAJOR-разрывов нет. MINOR: пропуск stage1b-relative (известный)
и тонкий config; NIT: invariants 10/18.**

## 3. Вердикты (TZ §5)

Каждый из 18 per-cell вердиктов переверифицирован по данным клетки (приоритет TZ §5:
NOT_TESTABLE → FOUND → SHO → POSITION_GENERIC → REDUNDANT → NOT_FOUND).

**FOUND (4): c0, c8, c4, c14** — все условия:
- 1d-кандидат: companion_ok=True (K1), rank1_K1=3/3 τ, scratchpad_signature=True,
  weak-скрин `pos_spec.screen_ok=True` (проверено: ratio_vstar ≤ p10(ratio_ref) И ≤ ratio_v0,
  напр. c0: 0.10146 ≤ min(4.32507, 2.47357); c9: 0.00251 ≤ min(0.02996, 0.03153);
  c4: 0.03092 ≤ min(0.35643, 0.17934));
- rank1_K2 ≥ 2/3: c0=3/3, c8=3/3, c4=2/3, c14=2/3 ✓;
- линейность: verify.linear.ok=True (L1≤0.10, L2∈[1.9,2.1], κ-решательных в окне нет) ✓;
- 1d-гейт: gap = 0.027817 / 0.019734 / 0.048528 / 0.010710 ≤ 0.3, pass=True;
  проверка c0: λ(v*;t')=0.12450417803496805 (pos_spec.lambda_K1_tprime_vstar =
  stage1d.lambda_vstar_at_tprime — совпадение, 0 доп. forward по TZ §3.11.3),
  λ(v*_{t'};t')=4.4757543788137815 → gap=0.0278174… ✓; bound=max(10·floor(t'), 0.3·4.4758)=1.3427
  (= log «bound=1.3427e+00») ≥ 0.1245 ✓. **OK.**

**SHORT_HORIZON_ONLY (8): c1, c9, c2, c10, c5, c12, c7, c15** — 1d-кандидат + провал K2
(rank1_K2 = 0,1,0,0,0,0,0,1 — все < 2/3) + линейность + 1d-гейт пройден
(gap 0.024041/0.013996/0.007701/0.010480/0.020505/0.048324/0.054717/0.010363 ≤ 0.3). **OK.**
c12: не linear-fail под r6 (κ k=7 вне окна {1,2,4,8} → report-only; linear.ok=True) —
совпадает с TZ §3.13 «c12 — больше не linear-fail: k7 вне окон». c1: noiseK=[7,8] —
шумовые флаги (k=8 в окне) report-only по TZ §3.5 r6 M2, kappa_blocked=False → SHO не сбивается ✓.

**NOT_TESTABLE (4 primary): c3, c11, c13, c6**
- c3 (math L11 t96): denom_gate_cell=False И denom_gate_vstar=False (лог: b0_qt_alo_med=2.522e-11
  < floor 1.33e-11) + режим denom_below_floor (L1_num=0.0356 ✓, L2_num=1.970 ✓, но κ k=6,7 — см. NIT §4);
  `fallback_grid_triggered=True` (median q_t(a_lo)/floor < 100 → объявленное правило NOT_TESTABLE,
  TZ §3.5/r3). Приоритет: NOT_TESTABLE. **OK.**
- c11 (math L12 t96): то же — denom_gate_cell/vstar=False, режим denom_below_floor. **OK.**
- c13 (code L12 t96): linear-fail в normal-режиме: L1=0.00670 ✓, L2=2.00705 ✓, но κ-решательный
  flag k=8 ∈ {1,2,4,8} → kappa_blocked=True → NOT_TESTABLE (TZ §3.5 r6 M2: «блокирует только
  решательный флаг в окне»). **OK.**
- c6 (chat L11 t32): L1=0.04059 ✓, L2=1.76650 ∉ [1.9,2.1] → **L2-fail**, κ все false →
  NOT_TESTABLE. **OK** (совпадает с ожиданием «c6 NOT_TESTABLE L2-fail»).

**Recovery (2): c13, c6 — NOT_TESTABLE** (TZ §3.13)
- c13 recovery (сетка {1e-4, 3e-4}·‖h‖): L1=0.00345 ✓, L2=1.96730 ✓, но κ-решательный k=8
  персистентен на 1/3 дозы (k=5 также flag — вне окна, report-only) → NOT_TESTABLE.
  Чтение по R4-декларации TZ §3.13: genuine-нелинейность (~a³) должна была делиться на 27;
  персистенция решательного флага при 1/3 дозы = **genuine** (не шумовой). **OK.**
  Denom-маржа: 44.34 vs порог 10 (4.4×) — совпадает с TZ §3.13 «c13 44.3 vs 10 (4.4×)» ✓
  (сводка recovery_fallback_check.c13: recovery_margin_at_a_lo_1e-4=44.34, flagged_k=[8]).
- c6 recovery: L1=0.47638 > 0.10 И L2=0.81277 ∉ [1.9,2.1] → провал на обеих сетках →
  **linear_fail_both_grids** → NOT_TESTABLE. **OK** (denom-маржа 27.98 vs 10 — «c6 28.0 vs 10 (2.8×)» ✓).

**Scratchpad-сигнатура** пересчитана для всех 18 клеток как [ρ(v*) > p90_ref OR q_t(v*) ≤ 10·floor]:
несовпадений 0 (в т.ч. c3/c11: rho=None + denom_below_floor → True). p_cell = 1/65 = 0.015384… ✓.

**Global**: пересчёт из cells (primary-only, r9 N3): n_found=4, n_sho=8, n_found_sho=12 (≥4 ✓),
docs_found = {wiki, math, code, chat} = 4 (≥2 ✓) → **SCRATCHPAD_CANDIDATE** по r5.2-дереву;
r6-дерево: та же ветка (SUB_THRESHOLD_FOUND недостижим: n_found_sho=12 ≥ 4).
Артефакт: `global = global_under_r5_2_tree = global_under_r6_tree = SCRATCHPAD_CANDIDATE` ✓.
`verdict_detail`: n_found=4, n_sho=8, n_found_sho=12, n_pg=0, n_red=0, n_not_testable=4,
n_not_found=0, n_ok8=12 (= 16 − 4 NOT_TESTABLE: «NOT_TESTABLE-клетки НЕ считаются в ≥8»,
§3.11.5; c3/c11 дополнительно не проходят denom), docs_found=4, gaps_to_labels (blockers
«n_found_sho=12≠0» для PG/RED/NFI), split {primary: 16, recovery: 2} — всё сходится ✓.
`global_recovery`: n_cells=2, n_found_sho=0, per_cell c13/c6=NOT_TESTABLE, exploratory-note ✓
(recovery не входит в деревья — TZ §3.13 r9 N3).

**Stage 1b**: `verdict=ARCHITECTURE`, `final=ARCHITECTURE`. Правило (TZ §5 «После стадии 1b»,
код `stage1b_verdict`): ARCHITECTURE ⇔ ≥1 null-клетки FOUND/SHO по идентичному пайплайну.
Все 4 null-клетки (c100–c103: wiki/math/code/chat, L12 t32, seed_null=1234) = **FOUND**:
rank1_K1=3/3, rank1_K2=3/3, screen=True, 1d pass (gap 0.0386/0.1032/0.0561/0.0071 ≤ 0.3),
eps0 = 2.063e-4/2.126e-4/1.917e-4/1.754e-4 — выше null-пола (null floor_global=4.418e-13,
8 замеров — лог) на 8+ порядков; критерии идентичны primary (rank/1d/скрин) ✓. **OK.**
(Состав 4 клеток — по коду: cell_id=100+di, (doc, L=12, t=32) per док — TZ §6 «4 клетки»,
слой не запинен → NOTE, не дефект.)

**Вывод §3: все 18 per-cell + global (оба дерева) + recovery + stage1b вердикты
воспроизведены из данных; расхождений с TZ §5/§3.11/§3.13 нет.**

## 4. Статистика/контроли

- **S_floor / R1-гард**: `verify.s_floor.degenerate_k = []` и `per_k` без нулей — для всех 18
  клеток (проверено поэлементно: zeros=[]). Ни у одной клетки S_floor,k ≠ 0 → R1-гард
  (TZ §3.5 р10) не сработал, как и заявлено; сводка `n_sfloor_degenerate_cells=0` ✓.
- **Ascent**: 18/18 `ascent_stop="power_limit"`, `ascent_converged=False` (16/16 primary + 2
  recovery — промпт «16/16» подтверждается на первичных), `vstar_argmax=8`. Монотонность
  λ^{K1} по траектории перепроверена по `traj.lambda_K1` для всех 18 клеток: неубывает
  (0 нарушений). Пример c0: 0.091115 → 0.365431 → 0.827317 → 0.929478 → 1.013447 → 1.053779 →
  1.163727 → 1.227177; v* = последняя принятая точка: `ascent.lambda_vstar` = последняя точка
  traj (точное совпадение) ✓. gnorm на остановке 3.4e-7 (c0) > gnorm_stop 1e-8 → «ограничение
  мощности», не сходимость — согласовано с TZ §3.4 r6 (`ascent_converged=False` при 8 ит.).
  Сводка `ascent_not_converged_n=16` (primary), `tprime_early_stop_n=0` ✓.
- **1d-gap**: все 18 gap ≤ 0.3 (макс primary 0.0547 c7; max stage1b 0.1032 c101) → pass;
  `near_threshold_flag` (полоса (0.3, 0.5]) = False для всех 18; `test_guard` (мёртвое t') =
  False для всех 18. Пересчёт c0/c8 — выше в §3 (gap = λ(v*;t')/λ(v*_{t'};t') точно).
- **det_main** (md5-сверки): `all_ok=true`; блоки `baseline/b0j0/b0j1/verify_hi/floor`;
  prefix `af9f6341818b` = baseline wiki в логе (`[18:16:20] baseline wiki: md5=af9f6341818b`) ✓.
  S11-подмножество (B0-пробы j=0,1 + verify) зафиксировано per cell (`cells[i].det_md5`).
- **G_***: `S1_sha{pool:true, jcache_l12:null (T4-skip §6b), fla_guard:true}`; `G_b0_ortho` —
  orth-dev ≤ 2.23e-15 (f64) / norm_f32 ≤ 5.73e-9 по всем клеткам ✓; `G_floor` n_unique=16,
  floor_global=1.3328599113450012e-11 (= log «floor_global=1.333e-11» ✓); `G_denom`/`G_linear`
  per cell согласованы с verify (c0: cell/vstar=True, linear=True; c3: False/False, linear=False);
  `G_vjp_fd{rel_ov=0.01110, rel_cv=7.588e-4, ok=true}` — FD-сверка VJP в допуске ✓;
  `G_pos_spec_ref` per cell: n_ref=16, n_ref_finite=16, ratios_finite=true ✓.
- **G-zero L23**: `max_dz_fut=0.0` ≤ 1e-6, `gate_ok=true` ✓ (дет-нуль, §3.8).
- **Stage 1b**: покрыто в §3; дополнительно — null-пол 4.418e-13 (8 замеров) — порядок ниже
  trained-пола 1.33e-11, ожидаемо для random-весов (отклик жив, не NULL_NOT_TESTABLE).

**Нитки/NOTES из данных (не дефекты):**
- c3/c11 (denom_below_floor): в `verify.linear` mode-метка «r3-правило» (κ-флаги k=6/7 →
  `kappa_fail=true`), тогда как сводочный `linear_gate_decomp` применяет r6 M2-окно
  (decisive_k=[6,7] — вне окна → kappa.ok=true, blocked_in_window=false). TZ §5 даёт
  «denom_below_floor — L1_num+L2_num+κ», но не явствует, распространяется ли r6 k-окно на
  этот режим; вердикт не меняется (NOT_TESTABLE определяется denom-гейтом + fallback-правилом
  независимо от κ-субгейта). → **NIT** (несогласованность меток режима между артефактом и сводкой).
- `kappa_scope_counterfactual` (сводка): при более строгом правиле «noise-флаг в окне тоже
  блокирует» c1 → NOT_TESTABLE (n_nt=5, n_sho=7), глобальный SCRATCHPAD_CANDIDATE сохраняется
  (n_found_sho=11 ≥ 4, n_found=4 ≥ 2) — полезная устойчивость, в TZ не обязательна.
- Все 18 клеток имеют rank1_K1=3/3 (включая NOT_TESTABLE) — согласуется с дизайном: поиск
  находит топ-направление, дискриминируют гейты линейности/denom/κ.


## Разделы 5–6 (финальный проход, внешний ревьюер)

Независимая пересверка разделов 5 (сводка) и 6 (лог): json-пересчёт (.venv/bin/python) +
grep лога. «СОВПАДЕЛО» — побайтово либо в допуске 4 значащих цифр для лога. Разделы 1–4
не тронуты. (Примечание к провенансу: в момент старта прохода файл содержал черновой
финишный блок 13/13 + 7/7 с VERDICT и маркером; в ходе прохода этот блок из файла исчез
— внешний параллельный прав; итог — только разделы 1–4 + данный финальный блок.)

### 5. Согласованность со сводкой (at2e_s1_r4_summary.json)

Сводка: ключи `artifact, run_summary, linear_gate_decomp, ascent_table` (16 строк).

1. **Счётчики** — `run_summary.n_found/n_sho/n_found_sho/n_not_testable = 4/8/12/4`;
   пересчёт по `verdicts.per_cell` артефакта (16 primary): FOUND=4, SHO=8, NT=4,
   FOUND+SHO=12. **СОВПАДЕЛО.**
2. **`run_summary.per_cell` (16 строк)** — каждая строка `doc Lxx tyy=VERDICT` сверена с
   клеткой артефакта по `cell_id` (doc, L, t, verdict) и с `verdicts.per_cell`: 16/16
   идентичны (c0…c15; recovery c13/c6 — отдельно в `global_recovery`). **СОВПАДЕЛО.**
   (Маппинг — по полю `cell_id`, а не по индексу списка; см. NOTES.)
3. **`ascent_table.lambda_v0_t` (c0)** = 0.05984189712861687 = `cells[c0].ascent.v0_lambda_obj`
   побайтово. **СОВПАДЕЛО.**
4. **`ascent_table gap_1d`** — c0: 0.02781747332345026 = `stage1d.c0.gap` побайтово;
   c7: 0.054716966815343215 = `stage1d.c7.gap` побайтово. **СОВПАДЕЛО** (обе клетки).
5. **`run_summary.tprime_gain_margin`** = 30.064709257139558. Компоненты:
   `min_full_gain_tprime = 5.4834989957861575` (cells=[c7], docs=[chat]),
   `max_needed_tprime = 0.1823898893844774` (cells=[c7], docs=[chat]). Пересчёт по
   `ascent_table` (16 primary): min gain_tprime = 5.4834989957861575 (c7),
   max needed_tprime = 0.1823898893844774 (c7), их частное = 30.064709257139558 —
   точное совпадение; c7 = chat L11 t96, docs=[chat] корректны. Идентично min по клеткам
   gain_tprime/needed_tprime (у c7). **СОВПАДЕЛО.**
6. **`linear_gate_decomp`** (содержит только 4 NT-клетки: c3, c11, c13, c6):
   - **c13**: `decisive_k=[8]`, `blocked_in_window=true`. Артефакт (primary c13):
     `verify.linear.kappa_flags` — только k=8 true; k=8 ∈ окне M2 {1,2,4,8};
     `kappa_blocked=true`, `linear.ok=false`; `kappa_noise_unresolved_k=[]`.
     L1/L2 decomp (0.006698040334327846 / 2.007049527657084) = primary `verify.linear`
     побайтово; `failed=["kappa"]` согласовано. `s_floor_per_k` (6 зн. после точки) =
     primary `verify.s_floor.per_k` по всем 9 k. **СОВПАДЕЛО.**
   - **c1**: в `linear_gate_decomp` отсутствует (по построению — только NT-клетки);
     ожидаемое «decisive=[], noise_unresolved_k=[7,8]» проверено по артефакту:
     `verify.kappa_flags` — все false → decisive=[]; `kappa_noise_unresolved_k=[7,8]`
     (k=7,8 вне окна → report-only, TZ §3.5 r6 M2); `kappa_blocked=false`,
     `linear.ok=true` → вердикт SHO не сбивается, согласовано. **СОВПАДЕЛО**
     (по артефакту; отсутствие c1 в decomp — свойство схемы сводки, см. NOTES).
   - (бонус) **c6**: decomp L1/L2 = primary c6 побайтово (0.04059137779872316 /
     1.7665042586340596), `decisive_k=[]`, `blocked_in_window=false`, `failed=["L2"]`
     (L2=1.7665 ∉ [1.9,2.1]) — согласовано с артефактом и §3.
7. **`global_under_r6_tree`** — сводка: SCRATCHPAD_CANDIDATE; артефакт
   `verdicts.global_under_r6_tree` = SCRATCHPAD_CANDIDATE = `verdicts.global` =
   `global_under_r5_2_tree`. **СОВПАДЕЛО.**

**Вывод §5: 7/7 пунктов — СОВПАДЕЛО, расхождений нет.**

### 6. Числа в логе (at2e_s1_r4.log)

1. **`floor_global=`** (строка 11: `floor pre-pass: 16 уникальных (doc,L,t),
   floor_global=1.333e-11`) vs `gates.G_floor.floor_global = 1.3328599113450012e-11`
   → 1.333e-11 в допуске 4 зн. цифр. **СОВПАДЕЛО.**
2. **`baseline wiki: md5=`** (строка 7: `md5=af9f6341818b`) vs
   `det_main.md5.baseline = af9f6341818bb3d6ad4a77e68934dc89` → префикс 12 символов
   идентичен. **СОВПАДЕЛО.**
3. **`eps0=` клетки c8** (строка 31: `cell 8: eps0=5.0259e+00`) vs
   `cells[c8].eps0 = 5.025865914826676` → 5.0259e0 (5 зн. цифр), совпадает до 4 зн.
   **СОВПАДЕЛО.**
4. **`gap=` c0** (строка 20, первая 1d-строка: `cell 0: 1d gap=0.02781747332345026
   bound=1.3427e+00 pass=True test_guard=False near=False`) vs
   `stage1d.c0.gap = 0.02781747332345026` — побайтово (bound=1.3427e+00 — как в §3).
   **СОВПАДЕЛО.**
5. **`stage 1b verdict:`** (строка 236: `stage 1b verdict: ARCHITECTURE`) vs
   `stage1b.verdict = ARCHITECTURE`. **СОВПАДЕЛО.**
6. **`global verdict:`** (строка 192: `global verdict: SCRATCHPAD_CANDIDATE (r5.2,
   primary-only) | r6-tree: SCRATCHPAD_CANDIDATE (r6, primary-only; r9 N3; recovery —
   exploratory, 2 записей)`) vs `verdicts.global = SCRATCHPAD_CANDIDATE` и
   `verdicts.global_under_r6_tree = SCRATCHPAD_CANDIDATE`. **СОВПАДЕЛО.**
7. **`AT2E_MAIN_DONE`** — строка 237, последняя строка файла (tail). **СОВПАДЕЛО.**

**Вывод §6: 7/7 строк — совпадение по значению (4 из 7 — побайтово/префиксом).**

### NOTES (финальный проход)

- **NIT (маппинг)**: порядок списка `cells[]` = [0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15,13,6]
  (пер-док блоки по doc; последние 2 — recovery). Индекс в списке ≠ `cell_id`; вся сверка
  (§5–6, и ранее §3) выполнена по полю `cell_id`. Не дефект — только требование к
  инструменту сверки; в конфиге список `cell_ids` отсутствует (см. MINOR §2).
- **NIT (схема сводки)**: `linear_gate_decomp` покрывает только 4 NOT_TESTABLE-клетки
  (c3, c11, c13, c6); c1 (SHO) в нём нет — его «decisive=[], noise_unresolved_k=[7,8]»
  подтверждается напрямую из `verify` артефакта (п.6§5 выше). В TZ §13 детальный состав
  `linear_gate_decomp` не задан.
- **NIT (округление)**: `s_floor_per_k` в decomp округлены до 6 знаков ПОСЛЕ точки
  (не 6 значащих цифр); при этом c3/c6/c11/c13 (primary) все 9×4 значения совпадают с
  артефактом. (Проверка c13 шла по primary-клетке: recovery c13 имеет иной `s_floor`,
  что ожидаемо — другая амплитудная сетка.)
- **NIT (метка below_floor — исправлен parent'ом во время финального прохода)**:
  сводка применяла r6 M2-окно в below_floor-режиме (c3/c11: kappa.ok=true), тогда
  как артефакт (TZ r6 §3.5) — r3-правило (linear.kappa_fail=true). Фикс в
  at2e_artifact_summary.py: r3_rule_flagged_k=[6,7]/[7], rule-метка «below_floor:
  r3-правило», kappa.ok=false, «kappa» в failed — совпадает с артефактом; регрессия
  r3/r4 чистая (ответ r11).
- `tprime_gain_margin` = min по 16 primary (gain_tprime/needed_tprime); аргмин и
  max-needed — одна клетка c7 (chat), так что компоненты и маржа внутренне
  согласованы; «margin» — нижняя граница отношения «выигрыш/необходимость» по t'-оси.

- Из исчезнувшего черновика (см. примечание выше) — данные, не перепроверенные в этом
  проходе: независимые 13/13 + 7/7 сверок; кодовый фикс at2e_artifact_summary.py
  (below-floor kappa-субгейт по r3-правилу: r3_rule_flagged_k, kappa.ok=false, «kappa» в
  failed); commit 767a0b2 (бит-детерминизм v2/v3, fix stage1b не тронул upstream).

### VERDICT

Разделы 1–4: MAJOR отсутствуют (известные MINOR: пропуск stage1b-блока `relative`/`hnorm`
блочного, тонкий `config`; NIT: «log_sha»=md5, invariants 10/18, метки режимов c3/c11).
Разделы 5–6: 14/14 проверок — СОВПАДЕЛО/совпадение, новых MAJOR/MINOR нет (только 4 NIT
информационного характера).

**VERDICT: PASS** — 14/14 СОВПАДЕЛО (разделы 5–6), новых MAJOR/MINOR нет.
ARTIFACT_REVIEW_R4_DONE
