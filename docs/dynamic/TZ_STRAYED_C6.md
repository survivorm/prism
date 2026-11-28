# TZ STRAYED C6 — E-38g: нуль overlap и порог μ−3σ

## 0. Контекст
Runbook `docs/dynamic/STRAYED_RUNBOOK.md`, задача C6 (очередь №10, «реанализ»).

Карточка E-38g (docs/ref-exp.md:1101, статус-строка 3012): overlap = 0.0596
[0.0587–0.0604] «vs random 0.0996 → **at_random** (не disjoint)». Проблема (аудит,
`experiments/_audit_checks/audit_checks.py:285–311`, чек C7_subspace_overlap_null):
вердикт карточки «at_random» сравнивает наблюдённое со СРЕДНИМ нуля БЕЗ разброса;
с разбросом (sd ≈ 0.0038) наблюдённое 0.0596 лежит в ~10.6σ ниже нуля.

N6 реестра (`results/_audit_checks/null_registry.json`): MC 2000 пар, seed 4242,
D=1024, r1=12, r2=102: null 0.0994948, sd 0.0037699, q01 0.0909688, q99 0.1081671;
note: «порог 'anticorrelated' из этого нуля = q01 = 0.091; предлагаемый C6-порог
mu-3sd пересчитать в C6 (в реестре пока q01/q99, а не mu-3sd)».

## 1. Цель
1. Независимое нулевое распределение overlap для независимых случайных
   подпространств (n = 10 000 пар — 5× N6, seed 0 — НЕ seed 4242 аудита):
   mean/sd/q01/q05/q99/min.
2. `z` наблюдённого 0.0596 (из артефакта, не из карточки).
3. Порог `tails_anticorrelated = μ−3σ` (из ЭТОГО прогона) + «проверить
   достижимость»: наблюдённое vs порог vs окно кода [0.5·r2/D, 3·r2/D].
4. Сверка с N6 (расхождения — явно: seed/n — это РАЗЛИЧИЯ прогонов, а не ошибки).

## 2. Данные (sources)
- `results/exp38g_jlens_link.json` (tracked, 7.2 КБ):
  `metrics.primary_overlap_our_tail_in_lens_tail` {median 0.05959700668851534,
  ci [0.058713649710019425, 0.06040920689702034], ci_note «doc-level: per-doc median,
  bootstrap over 32 docs», random_baseline 0.099609375 = r2/D}, params
  (seed 0, B 1000, layer 22, N_docs 32, S 128, tail_frac 0.1, r_our 12, r_lens 102),
  outcomes.verdict = «at_random,lens_validity_suspect».
- `results/_audit_checks/null_registry.json` (tracked) — N6.
- `results/_audit_checks/audit_checks.json` (tracked) — checks.C7_subspace_overlap_null
  (источник N6; seed 4242, n_draws 2000; observed_overlap 0.05959700668851534;
  z_vs_null −10.5833; below_q01 true; code_window_at_random [0.0498046875,
  0.298828125]).
- Estimator (дословно): `overlap = ‖VᵀW‖_F²/r1`, V = orthonormal (D×r1), W =
  orthonormal (D×r2) (QR стандартного нормального; `audit_checks.py:285–311`);
  тот же estimator в exp38g (`overlap(t) = ‖V_our_tail(t)ᵀ V_lens_tail‖_F²/r_our`,
  r_our = 12 — `experiments/e31_40/exp38g_jlens_link.py:22`).

## 3. Алгоритм (скрипт `experiments/_audit_checks/c6_exp38g_null.py`)
disk-only, без модели/forward (реанализ; прецедент TZ C2/C3: «реанализ, trackio не
обязателен» — прогон секунды, но stage-маркеры в лог — по прецеденту C4).
1. **MC null**: `rng = np.random.default_rng(0)`; n = 10 000 пар:
   V = qr(rng.standard_normal((1024, 12)))[0], W = qr(rng.standard_normal((1024, 102)))[0],
   overlap = float(((V.T @ W) ** 2).sum()) / 12.
   Вывод: mean, sd (ddof=1), q01, q05, q99, min, max.
2. **z наблюдённого**: obs = 0.05959700668851534 (ЧТАТЬ из артефакта
   exp38g_jlens_link.json, НЕ хардкод; assert obs == median из файла);
   z = (obs − mean)/sd; также z_q01-доля: доля MC-выбросов ≤ obs (empirical p-value).
3. **Порог**: `threshold_mu3sigma = mean − 3·sd`; «достижимость»:
   observed_below_threshold = (obs < threshold); сравнение с окном кода
   [0.5·r2/D, 3·r2/D] = [0.0498046875, 0.298828125] (из audit_checks.json — ЧТАТЬ,
   не хардкод) и с N6.q01 = 0.0909688 (из реестра — ЧТАТЬ).
4. **Сверка с N6**: |MC_mean − N6_mean|, |MC_sd − N6_sd| (ожидаемо ~1e-3 — разные
   seed/n); q01: |MC_q01 − N6_q01| (ожидаемо ~1e-2). Зафиксировать РАЗЛИЧИЯ прогонов
   (seed 0 vs 4242; n 10 000 vs 2000) — это не расхождение, а независимость.
5. **Сводка** `docs/dynamic/STRAYED_C6_RESULT.md`: null (mean/sd/q01/q05/q99/min/max),
   z + empirical p, порог μ−3σ + сравнение с окном кода и N6-q01, сверка с N6
   (числа), verdict + правило, «что это значит» (атрибуция карточки «at_random» —
   сравнение со средним без разброса; с разбросом — наблюдённое за порогом),
   provenance.

## 4. Вердикт (пре-рег, правило НЕ менять после вида чисел)
`c6_verdict` ∈ {anti_correlated_at_mu3sigma, at_random}:
- anti_correlated_at_mu3sigma — obs < (mean − 3·sd) И obs ∈ [0.5·r2/D, 3·r2/D]
  (окно кода);
- at_random — иначе (obs ≥ порог).
(Если obs < 0.5·r2/D — записать отдельно как «ниже окна кода» (не в verdict-правиле —
проверить на числах; ожидаемо obs = 0.0596 > 0.0498 ⇒ внутри окна).)

## 5. Приёмка (runbook C6)
- z и новый порог — ИЗ АРТЕФАКТА (не из карточки);
- артефакт `results/exp38g_null_recalc.json` (+ ссылка на N6; расхождения с N6 —
  явно указаны с указанием, чем отличается прогон);
- в сводке: что метка «at_random» карточки — сравнение со средним без разброса.

## 6. Провенанс (meta)
script_sha256, sources (3 файла + sha256 каждого), git_head, started_at/finished_at,
status, machine = `exp38g_null_recalc` r1, machine_note (r1 — первый прогон; disk-only
реанализ, без trackio — прецедент TZ C2/C3), D/r1/r2/n/seed, mc {mean, sd, q01, q05,
q99, min, max}, observed {value (из артефакта), z, empirical_p}, threshold {mu3sigma,
code_window (из audit_checks.json), n6_q01 (из реестра)}, n6_comparison {mean, sd,
q01, note о различиях прогонов}, verdict + rule.
json через `tools/artifact_io.dump_json_atomic` (allow_nan=False).

## 7. Запуск
disk-only, секунды: `./run_one.sh exp38g_null_recalc_r1 ".venv/bin/python
experiments/_audit_checks/c6_exp38g_null.py"` (без trackio-обёртки — прецедент C2/C3;
stage-маркеры `[C6] STAGE` в лог; финал — `C6_DONE`).
Один CPU-прогон за раз (проверять ps/лог C4 до лонча C6 — C4 завершится быстрее,
прогон C6 — секунды).

## 8. Стоп-критерии
1. obs из артефакта ≠ 0.05959700668851534 (assert) → STOP (источник изменился).
2. MC: mean вне [0.09, 0.11] или sd > 0.01 → STOP (estimator сломан).
3. N6 не найден в реестре → STOP.

## 9. Правила
AGENTS.md: self-audit ДО запуска, run_one.sh только, p.6 (интерпретационный гейт:
зачем z = −10.6σ — это ВЕЛИЧИНА отклонения, не «механизм»; вывод карточки
«at_random» ослабляется, не опровергается — disjoint не заявляем), p.10 (машина r1;
store = 3 tracked-файла, mtime до прогона), CJK-гейт.
Канон (paper.md, ref-exp.md, strayeds) не трогать.

## 10. Чистка
После коммита: TZ-ревью/промт-файлы C6 — sweep >48 ч.
