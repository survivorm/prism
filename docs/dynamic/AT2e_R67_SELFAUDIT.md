# САМО-АУДИТ кода r6.7 (AGENTS.md чек-лист) — ДО запуска

Объект: `experiments/at2/AT2e.py` (рабочее дерево, после правок §4.0–4.6 TZ r6.7).
Синтаксис: `python -c "import ast; ast.parse(...)"` — OK.

## 1. Одинаковая статистика на обеих сторонах сравнения (главный пункт)
- **M0 (первичный предикат X):**
  - Реал: v*(t) = результат подъёма r6.5 при t (16 ит., 33 кандидата вкл. pencil) →
    перенос в t′ с 0 шагов: λ(v*(t);t′) из probe (тот же приём, что A_transfer/
    `lambda_K1_tprime_vstar` — `pos_spec`), знаменатель = `b0max_lam_tp`.
  - Sham S_sel: b0[j] (top-3 по λ(t) из `asc_t["cand_lam"][:32]`, исключая победителя
    если v0_idx<32) → подъём N_ASCENT при t теми же гиперпараметрами (N_ASCENT,
    ETA0, ETA_MIN, REL_STOP, окно K1, tau=1e-2, eps0(t)) → λ при t′ из probe (тот же
    приём), тот же знаменатель `b0max_lam_tp`, тот же a_p, тот же eps_fixed.
  - Усиление асимметрии УСТРАНЕНО: в r6.5 sham имели 16 шагов при t′, а реал — 0.
    Теперь обе стороны: 16 при t + 0 при t′ (M0). Оставшаяся по-дизайну асимметрия
    (документирована в TZ §2/§3): старты sham = B0-столбцы, старт v* = argmax по
    33 кандидатам (преимущество при t); контроль — `lam_t_ratio` + оговорка
    «ослабленный» при ratio < 0.9; при H₀ ожидание ≤ 25% ⇒ тест консервативен.
- **M1 (вторичный X_M1):** обе стороны получают ещё 16 ит. при t′ (тот же `ascent`
  на том же `cell_p`: a_p, pwin_prime, eps0(t), Dden = a_p²·τ·eps0(t)); реал —
  подъём v*(t) при t′, sham — подъём v_sham_t[j] при t′. Знаменатель тот же.
- **S_rand (вторичный, только связка):** старты = тот же детерминированный отбор
  r6.5 (top-3 по λ при t′, исключая v0_idx t′-подъёма если < 32 — сверка с
  `sham_fpr.ascents[*].start_idx` артефакта r6.5 — post-hoc C0), но с историей
  при t (подъём N_ASCENT) + перенос M0. Сместён против реала (преимущество
  отбора при t′) — тестом НЕ является (пометка в блоке).
- **Fair-версия (C4):** воспроизводится из артефакта r6.7 по формуле без истории
  (A_start = cand_lam_tprime-нормировка) — сверка 17/20 в post-hoc C4.

## 2. Ветки и guard'ы
- `ascent()`: явная ветка вставлена ПОСЛЕ `v = cand_vec[v0_idx].copy()` и
  `lam_cur = cand_lam[v0_idx]` — `cand_lam[None]` нигде не вычисляется;
  `v0_pencil_used` считается до обнуления `v0_idx`.
- i==1: `v0_no_certificate = v0_explicit or v0_pencil_used`:
  - стандартный B0-старт (без pencil, без v_start): False → ОРИГИНАЛЬНАЯ ветка
    с дет-сверкой `raise SystemExit` при rel_dev > 1e-6 — БЕЗ ИЗМЕНЕНИЙ (C0-регрессия);
  - pencil: True (как раньше);
  - explicit: True — `certificate=None`, note «explicit start: no certificate»,
    `lam_cur = lam_probe`, `lam_seq[0] = lam_probe` (v0_lambda_obj = λ(v_start)).
- `assert not (v_start and start_idx)` — все call-сайты проверены:
  - `stage_1d` (asc_p): pencil_vec/pencil_val, без v_start ✓
  - `sham_ascents` (r6.5-механика): start_idx, без v_start ✓
  - `matched_shams`: v_start, без start_idx/pencil ✓
  - `secondary_k2` (window=K2): старые аргументы ✓
  - S_rand-ветка: v_start + SystemExit при cell_t is None ✓
- `‖v_start‖−1 > 1e-6` → `raise SystemExit` (не нормируем молча; лог-строка с
  abort_reason). Вызывают: b0[j] (ортонорм. колонки) и asc["v"] (единичные по
  построению) — нарушение = баг, fail-loud корректно.
- `stage_1d`: `r6_7_block = None` если `cell.get("ascent") is None` или
  `b0max_lam_tp` не > 0 (None-safe); `A_Q_sel_M1`/`strict_max_M1` — None если
  M1 выключен или `A_real_M1 is None`.
- main: `r67_prim`/`r67_null` — фильтр по наличию блока; X-счётчики по `is True`
  (None не считается); `n_ratio_lt09` — `any(... or [])` None-safe; вердикт
  NOT_TESTABLE если SMOKE или n<16 (предикат рассчитан при n=16 — не
  «подкручивать»).
- S15-смок: цепочка `and` с short-circuit — `r67_blk None` → ok15=False без
  IndexError (последующие члены не вычисляются).
- In-run гейты: `for k in range(len(...))` — пустые списки не падают.

## 3. Каскад типов
- `v0_idx = None` → JSON `null`: потребители — `c["ascent"]["v0_idx"]` в C2(в)
  (guard `v0i is not None`), `asc_p["v0_idx"]` (только стандартные ascent — int),
  артефакт-схемы r6.5 (ascent_tprime.v0_idx — стандартный t′-подъём — int).
  Явный ascent (v_start) — только в matched_shams/S_rand; их return-блоки не
  хранят v0_idx.
- `A_sham_M1`/`A_real_M1`/`A_Q_M1` — list/float/None — JSON-safe; `_san` кастит.
- `prereg_sha` — None на T4 (файла нет в ядре) → null; post-hoc C1 сверяет
  pre-run значение (610bb893…, записано в прерге/доке).
- `X_M1` — None если `not R67_M1` (в этом прогоне M1=1 — int).
- `r6_7_null` — dict cell_id → A_Q_M0 (float/None).

## 4. json.dump / артефакт
- `allow_nan=False` добавлен: 2 dump артефакта + dump манифеста (fail-loud на NaN;
  `_san` и так гасит NaN→None — двойной барьер).
- numpy-типы: `float()/int()/bool()` явно в matched_shams/S_rand; ndarray →
  `tolist()` через `_san`.
- Запись — та же механика, что в r6.5 (`open`+`json.dump`), компактный формат.
  TZ «через `tools/artifact_io.dump_json_atomic`» — интерпретировано как C6
  (чистота JSON: allow_nan=False + numpy-касты); замена механизма записи
  изменила бы байты артефакта (регрессия формата r6.5) — НЕ сделано.

## 5. Долгие прогоны
- Смоук: `setsid nohup ./run_one.sh at2e_r67_smoke "..." < /dev/null &` (flock;
  BUSY = читать лог).
- Память до лонча: avail 18G ≥ 10G (гейт run_one.sh); watchdog /tmp/prism_watch.log
  читается до лонча.
- T4: `build_kernel.py main` + `kaggle_run.sh` (по TZ §6; оценка ≈ 2.9–3.2 ч,
  лимит 12 ч).

## 6. Калибровки/контроли — первыми
- C0 (post-hoc): пересчёт A_transfer / lambda_vstar_at_tprime / b0max_lam_tprime /
  sham_fpr.A_Q(=0.0) / cos_Q / A_sham[j] / verdict / det_md5 / v_sha256
  ascent_tprime.traj против артефакта r6.5 (f4099e0c…) с точностью ≤ 1e-9 +
  start_idx S_rand = sham_fpr.ascents[*].start_idx (20/20). Расхождение ⇒ ABORT,
  вердикт r6.7 не публикуется.
- C4 (post-hoc): fair-версия 17/20 из arтефакта r6.7.
- Null-клетки: блоки r6_7 считаются (C5), в X не входят (n=4).

## 7. Числа артефакта vs код
- Код не меняется после старта прогона; правки — только до смока (зафиксировано
  в этом файле + TZ-ша 3ac7af00 + прерг-ша 610bb893 pre-run).

## 8. Ревью — только файлы
- TZ r6.7: раунд 1 `docs/dynamic/AT2e_R67_REVIEW_TZ.md` (REVISE, 2MAJOR+9MINOR+6NIT)
  + раунд 2 `docs/dynamic/AT2e_R67_REVIEW_TZ_R2.md` (PASS, 17/17) — на диске,
  с маркерами и VERDICT.

## 9. Мелочи
- `R67_M1` — используется (stage_1d, matched_shams, main-блок, logline).
- Нет мёртвых параметров: `matched_shams(..., n_sham=3, m1)` — оба передаются явно.
- In-run C2(а) «power_limit и n_iters < N_ASCENT» — machine-visibility guard
  (по построению невозможно: ascent() завершается power_limit'ом ровно после
  n_iters) — оставлен как страховка, не блокирует легитимные ранние остановки
  (rel_stop/eta_floor — публикуются, не ABORT).
- `cand_lam` явного ascent остаётся report-only для 32 B0-столбцов (TZ §4.1.2);
  в артефакт полный ascent-блок sham'ов не пишется (размер); воспроизводимость
  состава S_sel на диске: `ascent.cand_lam` (реал, 33) + `b0.vecs_b64` + `sel_idx`
  — всё в артефакте.
- `cos_sham_note`: «~63 коррелированные» → «60 значений (3 sham × 20 клеток)»
  (§4.5, все 3 файла — T4-файлы пересобираются build_kernel'ом).
- m2-комментарий: «A_real = старт» → «A_real = A_transfer (перенос v*(t) в t′,
  0 шагов)» (§4.5).

## 10. Машина и вердикт
- machine/machine_subrevision = r6.7 в header, корневом r6_7-блоке, манифесте.
- Вердикты r6.5 (10F+4SHO+2NT, SCRATCHPAD_CANDIDATE, stage1b ARCHITECTURE) — НЕ
  пересматриваются; r6.5-машина гоняется параллельно (sham_fpr/qfut — как в r6.5;
  C0 сверяет), старый A_Q помечен `nonspecific_by_construction: true`.
- Правило решения (§3 прерга) — записано ДО прогона; пороги 9/5/6..8 не меняются
  задним числом; любое изменение = r6.8 + реанализ + оба вердикта.

## Смок-проверки (S15_r67): r6_7-блок на смок-клетке: sel_idx (3 разных),
A_Q_M0 ∈ [0,100], lam_t_ratio (3 конечных), n_iters_used ≤ N_ASCENT режима (2),
v_norm_max_dev ≤ 1e-6, matched_rand.A_Q_M0, A_Q_r65_report_only, flag.

SELFAUDIT_R67_DONE
