# ВНЕШНЕЕ РЕВЬЮ (r5, проверяющий проход): AT2e код r4 после фиксов F1–F4 + разделы 5–7

**Дата:** 2026-11-20 16:44 UTC

**Объект (sha256 ДО / В КОНЦЕ — совпадают, код во время ревью не менялся):**
- `experiments/at2/AT2e.py` — ДО: `3e6d4a1184b7203ad786e09fcb8ea7ab6aeb3b7caa3efa866c9271766bd7854d` / КОНЕЦ: `3e6d4a1184b7203ad786e09fcb8ea7ab6aeb3b7caa3efa866c9271766bd7854d` ✓
- `experiments/at2/at2e_artifact_summary.py` — ДО: `dc779b4ad4af7ea96546269f4166da39f15e82e37ec3df1617117952be18e2c7` / КОНЕЦ: `dc779b4ad4af7ea96546269f4166da39f15e82e37ec3df1617117952be18e2c7` ✓
- TZ (канон): `docs/AT2e_prereg.md` (TZ r6) — `8e1813b6136b2e6e111fbff194eec6264c6aec21d4bd76e13a847ecfa9358131`

Метод: чтение кода (2459 + 547 строк, ключевые блоки дословно) + TZ §5/§13/§3.5/§3.13, grep-сверки,
`py_compile` обоих файлов (OK), исполненные exec-проверки БЕЗ модели: (1) rec_min-клетка (структура
AT2e.py ~1271) через run_summary/linear_gate_decomp/ascent_table/_verdict_m2; (2) живая r4-клетка
(ascent + s_floor + stage1d + FOUND/NOT_TESTABLE) через те же функции + арифметика L2-знаменателя.
AT2e.py/модель НЕ запускались.

---

## Верификация фиксов F1–F4

### F1 (MAJOR, схема TZ §13 — r6-поля в артефакте) — **PASS**

1. **Порядок веток r6-дерева = TZ §5.** Код (AT2e.py 2047–2059):
   `SCRATCHPAD_CANDIDATE → SUB_THRESHOLD_FOUND → POSITION_GENERIC_DOMINANT → REDUNDANT_DOMINANT →
   DEAD_WEIGHT → NOT_FOUND_IN_SUBSPACE → NOT_RESOLVED`. TZ §5: «**Приоритет (r6)**: SCRATCHPAD_CANDIDATE
   → SUB_THRESHOLD_FOUND → POSITION_GENERIC_DOMINANT → REDUNDANT_DOMINANT → DEAD_WEIGHT →
   NOT_FOUND_IN_SUBSPACE → NOT_RESOLVED» — дословно. Условия веток сверены: SCRATCHPAD —
   `n_found_sho_p >= 4 and len(found_p) >= 2 and len(docs_found_p) >= 2` (TZ: «≥4 cells FOUND/SHORT_
   HORIZON_ONLY (FOUND ≥2) И из ≥2 разных доков»); SUB_THRESHOLD_FOUND — `n_found_sho_p >= 1 and
   len(found_p) >= 1 and len(docs_found_p) >= 1` (TZ: «n_found_sho ≥ 1 И n_found ≥ 1 И docs_found ≥ 1
   — после SCRATCHPAD_CANDIDATE, перед n_found_sho=0-ветками»). Остальные 5 веток идентичны
   r5.2-дереву в `global_verdict` (1162–1171) — включая DEAD_WEIGHT-условие (4 конъюнкта ≤ 10·floor_used).
2. **Счётчики/gaps — те же формулы, что в summary.** Поле-в-поле сверено с `run_summary`
   (at2e_artifact_summary.py): `n_found=len(found_p)`, `n_sho=len(sho_p)`, `n_found_sho`, `n_pg`, `n_red`,
   `n_not_testable`, `n_not_found`, `n_ok8` (та же конъюнкция `denom_gate_cell and companion_ok and
   verdict != NOT_TESTABLE`), `docs_found = sorted({...})`, `gaps_to_labels` — тот же 4-ключевой dict
   с теми же `max(0, ·)`-формулами и тем же `_blockers()` (`[f"n_found_sho={n}≠0"] if n > 0`).
   `split: {primary: len(cells_p), recovery: len(cells_r)}` — TZ §13 «split primary/recovery» ✓.
   `verdicts.global_under_r5_2_tree = gverdict` (= `global_verdict(cells_p)`, 2023),
   `global_under_r6_tree = g_r6` — TZ §5: «оба дерева считаются из ОДНОГО артефакта — машинно»;
   оба primary-only (r9 N3) — `cells_p = [c for c in cells if c.get("amplitude_grid", "primary") ==
   "primary"]` (1879), recovery — в `global_recovery` (exploratory, «не входит в глобальный вердикт») ✓.
3. **Resume-ветка: g_r6 определён всегда.** Блок `tstage("verdicts")` (2015) — уровень main,
   БЕЗ какого-либо `stage_done`-guard; стоит ДО stage1b-блока (2135–2142) и записи артефакта
   (~2153); `g_r6` вычисляется безусловным if/elif/else (2047–2059). `stage1b_res, stage1b_verdict
   = None, None` инициализированы ДО (2135) → `"final": stage1b_verdict if stage1b_verdict else gverdict`
   безопасен при любом resume (включая resume, где stage1b уже в stage_done — ветка elif 2138).
   Ни одной ветки, где g_r6/gverdict не определены, нет.
4. **None/NaN в verdict_detail.** `docs_found` — `sorted({c["doc"] ...})` (list строк); значения gaps —
   `max(0, int)` (int); `split` — int; `blockers` — list строк. Никаких float/None в значениях;
   дамп через `json.dump(_san(artifact), ...)` (~2233) — NaN/Inf→None на случай чего-либо. JSON-safe ✓.
5. **header.measured_constants + run_revision.** Код (2153, 2160–2162): `run_revision: f"{REVISION}
   (TZ r6)"` (REVISION = "r4", строка 82 → «r4 (TZ r6)» — TZ §13: «run_revision r4 (TZ r6)» ✓);
   `measured_constants: {cpu_iter_s: 28.1, cpu_iter_fe: 6.5, trial_fe: 2, t4_iter_s: 1.48, t4_fwd_s:
   0.20, t4_fe_per_min: 170}` — дословно TZ §13 («measured_constants: {cpu_iter_s=28.1, cpu_iter_fe=6.5,
   trial_fe=2, t4_iter_s=1.48 (canary r3), t4_fwd_s=0.20, t4_fe_per_min=170 (r3 main)} (r6, р10 нитка)») ✓.

### F2 (MINOR, TZ §3.5 R1-гард — p_max,k в s_floor_guard) — **PASS**

- **Формула = TZ.** `s_floor_guard(per_k, z0, pwin, t, floor_q)` (962): `per_k[k] = 2.0 * (ULP32 *
  zmax_k) ** 2 * pmax_k / floor_q` (975), где `zmax_k = max|z0[t+k]|`, `pmax_k = max(pwin[t+k])`
  (973–974). TZ §3.5 (332–333): «S_floor,k := 2·q_quant,k/floor, q_quant,k = (2⁻²³·max|z_{t+k}|)²·
  p_max,k» — дословно (ULP32 = 1.1920929e-7 = 2⁻²³, строка 108).
- **Все вызовы обновлены (grep):** ровно 2 — (1) `measure_s_floor` (996): `s_floor_guard(per,
  cell["z0"], cell["pwin"], cell["t"], floor_q)`; (2) S16d-смок (1784). Др. вызовов нет.
- **pwin в measure_s_floor существует (cellctx):** cellctx строится в run_cell (1297–1307) и содержит
  `"pwin": pwin` (1299) и `"z0": z0` (1300); `measure_s_floor(fwd, cellctx, ...)` вызывается из
  verify_vstar (639) с этим cellctx ✓.
- **S16d-тест проверяет ровно TZ-формулу:** `z0_syn = torch.full((S_LEN, 8), 4.0)` (max|z|=4),
  `pwin_syn = torch.full((S_LEN, 8), 0.5)` (p_max,k=0.5), `per_k = [0.0]*(H+1)` (вырождение),
  `floor_q = 1.0` → `exp_d = 2.0 * (ULP32 * 4.0) ** 2 * 0.5`; чек: `len(deg_d) == H+1` (все k)
  И все 9 значений per_k совпадают с exp_d в относительной 1e-12 (1784–1789). 0 модельных forward
  (чистая функция) ✓.

### F3 (MINOR, summary-робастность на rec_min) — **PASS** (исполнением)

- (1) **Нет провалов (false negatives).** Exec-проверка на синтетической ЖИВОЙ r4-клетке
  (ascent + verify с s_floor/kappa_blocked + stage1d с test_guard/gap + pos_spec, verdict FOUND):
  `run_summary` — `n_found=1`, `global_under_r6_tree=SUB_THRESHOLD_FOUND`, `gaps[SCRATCHPAD].n_found_sho=3`,
  `tprime_gain_margin=0.2813` (число, не None), `tprime_fix_monotonicity.robust_found_sho=['c1']`,
  `recovery_fallback_check={}` (linear.ok — не цель), `kappa_scope_counterfactual.changes={}`
  (_verdict_m2 воспроизводит вердикт). `linear_gate_decomp` — пуст для FOUND; при forced NOT_TESTABLE
  даёт r4-форму kappa-субгейта (deg=[3], blocked_in_window=False, ok=True, failed=[]).
  `ascent_table` — gain_t=1.1 (по v0_lambda_obj), gain_tprime=lambda_vstar_tprime/λ(v0_t'),
  needed=0.2/0.3=0.667, stop_iter_tprime=2 (n_traj+1 при conv), stop='rel_stop', rel_gn с v0_recheck.
  Mono-loop: `a = c.get("ascent"); if a is None: continue` — живые клетки проходят прежним путём
  (все ветки после continue идентичны).
- (2) **rec_min-клетка (структура AT2e.py 1271–1295: нет "ascent", per_amp без "kappa", linear
  без L1_num, нет fallback_grid_triggered) проходит summary без краха** — проверено исполнением:
  `run_summary` — n_nt=1, tpm=None, min_full/max_needed=None; `linear_gate_decomp` — mode
  denom_below_floor, failed=[L1_num, L2_num, companion_ok, denom_gate_cell, denom_gate_vstar],
  pre_U1=False, stats={}; `ascent_table` — 0 строк (skip); `_verdict_m2(rec_min) = NOT_TESTABLE`
  (L1_num/L2_num через .get → None → l12=False) — как и заявлено.
- (3) **JSON-санитизация:** `json.dumps/loads` roundtrip `{"tpm": null, "stats": {}}` — валиден ✓.
- Все заявленные гарды на месте: ascent_not_converged_n — `c.get("ascent") and not ...`;
  tprime — `if s1d["gap"] is not None: needed.append(...)` и `lam_v0_tp > 0`; min_full/max_needed/tpm
  — `... if ... else None`; companion_ok/fallback_grid_triggered — через `.get`; stats — `{} if
  "kappa" not in per`; pre_u1 — `l1 is not None and ... and l2 is not None and ...`;
  ascent_table — `if "ascent" not in c: continue`.

### F4 (MINOR, TZ §5 — DEAD_WEIGHT-ветка в summary g_r6) — **PASS**

- `run_summary` (summary): `n_dw = sum(...)` — формула ПОБайтово та же, что в `global_verdict`
  AT2e.py (1154–1160): 4 конъюнкта `q["0"] <= FLOOR_FACTOR*used`, `qbar_fut <= ...`,
  `b0_qt_ahi_max <= ...`, `b0_qbar_fut_max <= ...`. Ветка `elif n_found_sho == 0 and n_dw >= 8:
  g_r6 = "DEAD_WEIGHT"` стоит МЕЖДУ REDUNDANT_DOMINANT и NOT_FOUND_IN_SUBSPACE — точно по TZ §5
  приоритету r6 (… → REDUNDANT_DOMINANT → DEAD_WEIGHT → NOT_FOUND_IN_SUBSPACE → …). Теперь AT2e.py
  (g_r6 в main) и summary дают одинаковое r6-дерево ✓.

## Раздел 5. Амплитуды — **PASS**

- `verify_vstar` (602–610): `a_lo = cell["a_lo"]`, `a_hi = cell["a_hi"]` — из cellctx,
  **пересчёта от A_LO_REL/A_HI_REL нет**; `amp_ratio = a_hi / a_lo` (609, комментарий: «первичная:
  1e-3/3e-4; recovery: 3»); L2-знаменатель: `L2 = np.log(hi["q"]["0"] / max(lo["q"]["0"], 1e-30))
  / np.log(amp_ratio)` (656).
- Recovery-клетка: вызов `run_cell(..., a_lo_rel=A_LO_RECOVERY, a_hi_rel=A_HI_RECOVERY,
  grid="recovery")` (1861–1865), константы `A_LO_RECOVERY = 1e-4`, `A_HI_RECOVERY = 3e-4` (118–119)
  → `a_lo = 1e-4·‖h‖`, `a_hi = 3e-4·‖h‖` (run_cell 1214–1215) → **amp_ratio = ровно 3 → L2-
  знаменатель = log(3)** (арифметика исполнена: 3e-4/1e-4 = 3.0). Первичная: 1e-3/3e-4 = 10/3.
  TZ §3.13: «Сетка: {a_lo_r = 1e-4·‖h‖, a_hi_r = 3e-4·‖h‖} (верхняя точка = первичная a_lo)» ✓.

## Раздел 6. Сводка r4-полей — **PASS**

- **s_floor (per_k + degenerate_k):** `measure_s_floor` возвращает `{"per_k": out, "degenerate_k":
  deg, "vstar_probe_md5": ...}` (997) → `out["s_floor"]` в verify (640); summary `linear_gate_decomp`
  r4-ветка (`if "s_floor" in v`): `s_floor_per_k` (round 6), `s_floor_degenerate_k`, `decisive_k`,
  `noise_unresolved_k`, `blocked_in_window`, `ok` ✓.
- **decisive/noise:** `kappa_flags` (решательные, per k), `kappa_noise_unresolved_k` (шумовые,
  report-only), `kappa_blocked` (решательный в окне {1,2,4,8}, M2) — verify-уровень (648–650) ✓;
  `kappa_flags_hi = flags` — r3-совместимость для S10/summary ✓.
- **a_prime:** пишется в stage1d-res (892) и pos_spec (767); summary: `a_p = s1d.get("a_prime") or
  (A_HI_REL * c["hnorm_prime"])` — r4 из артефакта, r3-фоллбек ✓.
- **ascent_stop** (595: rel_stop|eta_floor|power_limit), **v0_lambda_obj** (592) — summary:
  `a.get("v0_lambda_obj", a.get("v0_lambda_K1"))` (r3-фоллбек) ✓.
- **kappa_rule / n_sfloor_degenerate_cells:** `kappa_rule` — r4-строка (с текстом R1-гарда
  «S_floor,k == 0 → 2*q_quant_k/floor») только если `any("s_floor" in c["verify"] for c in cells_p)`,
  иначе r3-строка (флаг s_k > 0.5, все k) ✓; `n_sfloor_degenerate_cells` — по `degenerate_k` ✓.
- **_verdict_m2 контрфактуал:** r3-данные — `unres = {k: f in kfl.items() if f}` по ВСЕМ флагам
  (в r3-артефакте flags = все флаги); r4 — `all_flags = unres | {k for k in noise}` (decisive ∪
  noise), т.е. шумовые флаги в контрфактуале блокируют наравне (правило БЕЗ S_floor) — как заявлено.
  Exec: живая клетка без флагов → вердикт воспроизводится (changes={}) ✓.
- **r3-совместимость (артефакт без s_floor — старая форма):** проверено чтением — все r3-пути
  аддитивны: `if "s_floor" in v: ... else: sub["kappa"] = {"flagged_k": fl_k, "ok": not fl_k}`;
  `v0_lambda_obj` → `v0_lambda_K1`; `a_prime` → `A_HI_REL*hnorm_prime`; `rel_gn` через `.get` → None;
  `kappa_rule` → r3-строка; `kappa_noise_unresolved_k` через `or []`. Только аддитивные поля, старых
  значений ничего не меняет ✓.

## Раздел 7. Гигиена (AGENTS.md) — **PASS**

- **None-каскад:** recovery-триггер (1849–1851): `lin.get("L1") is None or lin["L1"] > 0.10 or
  lin.get("L2") is None or not (1.9 <= lin["L2"] <= 2.1)` — None-безопасен; linear_gate_decomp —
  `l1 is not None and l1 <= L1_MAX` для обоих режимов ✓.
- **JSON-sanitize всех НОВЫХ полей:** единый `_san` (157–172: рекурсия dict/list, ndarray→list,
  np.floating NaN/Inf→None, np.integer→int, np.bool_→bool) применяется к ЦЕЛОМУ артефакту
  (`json.dump(_san(artifact))`, ~2233) → покрывает verdict_detail, measured_constants, s_floor
  (значения кастятся `float(...)` в guard'е), g_r6 (str) — все новые поля под санитизацией ✓.
- **Дубли ключей:** артефакт/header/verdicts/verdict_detail/gaps — просмотрено, дублей нет
  (kappa_flags / kappa_flags_hi — разные ключи-значения, не дубль).
- **Мёртвые параметры:** `s_floor_guard(per_k, z0, pwin, t, floor_q)`, `measure_s_floor(fwd, cell,
  vstar, floor_at_t, floor_q)` — все параметры используются ✓.
- **S16-смок (4 подтеста + R1):** S16a — решательный в окне (k=1, блокирует); S16b — шумовой в окне
  (k=8, report-only, linear не сбивает); S16c — решательный вне окон (k=7, report-only); S16d — R1-
  гард (S16d_sfloor_r1_guard, формула TZ §3.5, см. F2). Все — 0 модельных forward (чистые функции
  kappa_gate_r6 / s_floor_guard) ✓.
- `py_compile` обоих файлов — OK.

## NOTES (сомнения, не дефекты)

1. `gaps_to_labels` (и в AT2e.py, и в summary) покрывает 4 из 7 глобальных меток
   (SCRATCHPAD_CANDIDATE, PG_DOM, RED_DOM, NFISS) — нет записей для SUB_THRESHOLD_FOUND /
   DEAD_WEIGHT / NOT_RESOLVED. TZ §13 формулирует «что не хватает до каждой метки + blockers».
   Сомнение: возможно, подразумевались все 7. Однако код и summary КОНСИСТЕНТНЫ между собой
   (критерий F1 «те же формулы, что в summary» — выполнен), а добор до DW/NFISS-меток машинно
   виден через счётчики n_dw/n_ok8, а SUB_THRESHOLD — тривиален (любой из 3 счётчиков ≥1).
   Не дефект по критериям ревью; на заметку.
2. Первые два exec-запуска падали на KeyError (test_guard / rho_ref_p90 / kappa_blocked в
   СИНТЕТИКЕ) — проверил, что в реальном артефакте эти ключи ВСЕГДА пишутся: test_guard —
   stage1d-res (908), rho_ref_p10/p90/rho_rank — клетка (1375–1376), kappa_blocked — verify (650).
   Данные синтетики, не код.
3. Rec_min-клетка в `recovery_fallback_check` summary исключается ветвью
   `if lin["ok"] or v["mode"] == "denom_below_floor": continue` — корректно (rec_min — не
   recovery-цель по TZ §3.13: «ВНЕ: denom/below_floor-провалы»).

## Итог

| пункт | вердикт |
|---|---|
| F1 — r6-поля в артефакте (TZ §13) | PASS |
| F2 — s_floor_guard p_max,k (TZ §3.5 R1) | PASS |
| F3 — summary-робастность (rec_min) | PASS (exec) |
| F4 — DEAD_WEIGHT в summary g_r6 | PASS |
| 5. Амплитуды (recovery log(3)) | PASS |
| 6. Сводка r4-полей | PASS |
| 7. Гигиена (AGENTS.md) | PASS |

Ни одного MAJOR, ни одного MINOR: все 4 фикса верифицированы (код + TZ + исполнение на синтетике),
разделы 5–7 чисты, sha файлов ДО и В КОНЦЕ совпадают (код не менялся).

VERDICT: PASS

REVIEW_R5_DONE
