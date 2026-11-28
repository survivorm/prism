# TZ STRAYED C8 — E-13 + E-38d: нули overlap (r/K, r/D), ρ без sentinel с CI, таблица ρ(r)
> **v1.0 (2026-11-28):** первый черновик, на TZ-ревью.

## 0. Контекст
Runbook `docs/dynamic/STRAYED_RUNBOOK.md`, задача C8 (очередь №12):
«E-13 + E-38d: нули и CI. **Шаги:** нули `r/K` и `r/D` для overlap (сверить с
**N5/N6**); ρ без sentinel с CI (bootstrap по документам, N документов указать);
таблица ρ(r) с CI для всех r из уже сохранённых данных.
**Артефакт:** `results/exp13_e38d_null_ci.json`.
**Приёмка:** оба нуля совпали с реестром (или расхождение объяснено); таблица
ρ(r) полная.»

Статус E-13 в `docs/strayed_experiments.md` (волна «E-13 — Q2»): «у overlap нет
нуля, а ρ посчитан с sentinel'ами» — (б) нули r/K = 0.125 (token) и r/D = 0.0078
(hidden), (в) ρ = −0.89 по 5 точкам, 3 из них sentinel (1.000), (г)
`overlap_hidden` — более информативная метрика, не отчитана. C8 — реанализ (disk-only,
без прогонов; trackio run не создаётся — правило 7.2 про прогоны, прецедент C2/C3/C4).

## 1. Проверенные факты (до TZ)
1. **E-13 артефакт:** `results/exp13_domain_esg.json` (tracked): bridge_{wiki,math,
   code,chat} — per layer (0->0, 6->4, 12->9, 18->13, 24->18) per_sample: 8 значений
   (N = 8 документов); слои 0/6/12 — sentinel: 1.000 у всех 8 документов во всех
   4 доменах (проверено: min = max = 1.0); monotonicity (ρ с sentinel) =
   −0.8944271909999157 во всех 4 доменах; overlap_token (16 пар × 5 слоёв, r=8,
   K=64); overlap_hidden (16 пар × 5 слоёв, r=8, D=1024: wikixmath L0 0.0153 /
   L18 0.556 / L23 0.9955 и т.д. — совпадает с Q2-г); shared_token_set_size = 64;
   N = 8 (n_samples в params).
2. **Реестр нулей:** `results/_audit_checks/null_registry.json` (машина M2 v1,
   2026-11-27, 8 нулей):
   - **N5** `overlap_random_subspaces_r8_K64`: null_value = 0.12489893922501748,
     null_sd = 0.01884787232316314, **analytic = 0.125**, params K=64, r=8,
     n_draws=2000; source: audit_checks.json `checks.C3_overlap_null`.
   - **N6** `overlap_random_subspaces_r12_r102`: null_value = 0.09949484730886653,
     null_sd = 0.003769886019997386, **analytic = 0.099609375** (= 102/1024),
     params D=1024, r1=12, r2=102; source: `checks.C7_subspace_overlap_null`.
     N6 — другая пара (tail-подпространство 12×102, E-38g), не применима к r=8
     (note реестра: «не путать с парой (12,102)»).
3. **E-38d артефакт:** `results/exp38d_holonomy_spectrum.json` (60KB, tracked):
   params (seed 0, r_values [16,32,64,128], layers [6,12,18,19,22,23], N_docs=32,
   S=128, cache exp27b_jcache); metrics[layer][r].trH_vs_omega = {rho_median,
   n_positions=32, p_med} — 6×4 = 24 ячейки; per-doc (trH, Ω)-пары в артефакте
   НЕТ (только медиана по 32 документам на позиции) — CI строится из rho_median
   + n (см. §2.3).
4. **overlap-метрика (карточка E-13):** overlap(U1,U2) = ‖U1^T U2‖²_F / r,
   U1,U2 — ортонормированные базисы r-подпространств; для независимых случайных
   r-подпространств E[overlap] = r/K (в K-мерном) или r/D (в D-мерном) —
   формула проверена MC для r/K (N5: 0.1249 ± 0.0188 при 2000 дро).

## 2. Протокол (пре-рег)
Диск-only, seed = 42 (RNG — только для MC/bootstrap), .venv/bin/python.

### 2.1 Нули r/K и r/D (шаг 1)
- Аналитика: r/K = 8/64 = **0.125** (token, K=64, r=8); r/D = 8/1024 =
  **0.0078125** (hidden, D=1024, r=8).
- Сверка с реестром: |0.125 − N5.analytic| = 0; |0.125 − N5.null_value| = 1.01e-4
  — «в пределах MC-ошибки» (критерий: |diff| < null_sd = 0.0188; SD среднего
  MC-дров = null_sd/√2000 ≈ 4.2e-4, diff — в ~240 раз меньше). Для r/D
  реестровой записи НЕТ (N6 — другая пара): MC-проверка
  в C8: **2000 дро** двух независимых случайных ортонормированных 8-фреймов в
  R^1024 (QR гауссова 1024×8, seed 42), overlap = ‖U1^T U2‖²_F/8 → mean ± sd;
  критерий: |mean − 0.0078125| < 3·sd (и mean < 0.02).
- Таблица «×нуля» для E-13 (из артефакта): overlap_token и overlap_hidden,
  пары wikix{math,code,chat}, слои 0/6/12/18 (L23 — readout-контроль, пометить
  «по построению ≈1», не включать в «×нуля» как сигнал), значение/нуль/×нуль.

### 2.2 ρ без sentinel с CI (шаг 2)
- Проверка: пересчитать monotonicity ρ из per_sample (среднее по 8 докам per
  layer, Spearman по 5 слоям) — должно дать −0.8944271909999157 (сверка с
  JSON; расхождение > 1e-6 → STOP).
- ρ sentinel-excluded: слои {18->13, 24->18} (2 точки):
  - per domain: Spearman на 2 точках = ±1 (вырожден) — зафиксировать
    «ρ_2точки = −1.00 (вырождено, 2 точки)» во всех 4 доменах;
  - **bootstrap по документам (N = 8)**, B = 10000, seed 42: ресемплинг 8
    документов с повторением; для каждого bootstrap-резерва: среднее gap per
    слой (2 слоя) → slope = mean(L24) − mean(L18); CI95 percentile на slope;
    дополнительно — доля документов со знаком slope < 0 (bootstrap + точный
    биномиальный Clopper–Pearson для k/8).
  - Честная формулировка (Q2-в): «осталось 2 точки — мало точек, знак совпадает
    во всех 4 доменах и k/8 документах (CI)».

### 2.3 Таблица ρ(r) с CI (шаг 3)
- Из `results/exp38d_holonomy_spectrum.json`: 6 слоёв × 4 r (16/32/64/128) =
  24 ячейки: ρ = rho_median, n = n_positions (= 32 документов на позиции).
- **CI95 (Fisher z, n = 32):** z = atanh(ρ), CI = tanh(z ± 1.96/√(n−3)).
  (Стандартная асимптотика для ранговой/парсонсовской корреляции; per-doc пары
  в артефакте нет — bootstrap по документам невозможен из сохранённых данных,
  фиксировать как ограничение.)
- Полнота: 24/24 ячейки с ρ + CI (нет NaN).

## 3. Правило вердикта (пре-рег)
- `nulls_match_registry` ⟺ (|r/K − N5.analytic| < 1e-12) И
  (MC r/D: |mean − r/D_analytic| < 3·sd MC) И (N5: |N5.analytic − 0.125| < 1e-12).
  Иначе — `null_mismatch` + объяснение расхождения в сводке.
- `rho_sign_consistent` ⟺ доля документов со знаком slope < 0 = 1.00 (8/8) во
  всех 4 доменах.
- Итоговый verdict = конъюнкция: `nulls_match_registry_and_rho_sign_consistent`.

## 4. Артефакт
`results/exp13_e38d_null_ci.json` через `tools/artifact_io.dump_json_atomic`
(allow_nan=False, float-касты):
- `meta`: machine=exp13_e38d_null_ci, machine_subrevision=r1, machine_note
  (r1 = disk-only реанализ; прогонов/trackio нет — правило 7.2 для прогонов),
  seed=42, script_sha256 (sha256 `experiments/_audit_checks/c8_e13_e38d_null_ci.py`),
  git_commit, started_at (ISO), device=cpu;
  sources: exp13_domain_esg.json (sha256), exp38d_holonomy_spectrum.json (sha256),
  null_registry.json (sha256), audit_checks.json (sha256 — источник N5/N6).
- `nulls`: {r_K: {analytic, registry_N5: {null_value, null_sd, analytic, n_draws},
  mc_check: {n_draws, mean, sd, diff, within_3sd}}, r_D: {analytic,
  registry: «нет записи для r=8 (N6 — пара 12×102)», mc: {n_draws, mean, sd,
  diff, within_3sd}}, crosscheck_N6: {analytic: 102/1024, registry_analytic,
  note: «другая пара, не применима»}}.
- `x_null_table`: per (token/hidden) × pair wikix{math,code,chat} × слой
  {0,6,12,18}: {value, null, x_null}; L23 отдельно с пометкой readout_control.
- `rho_no_sentinel`: {verify_rho_with_sentinel: −0.8944..., per_domain: {domain:
  {rho_2pt, bootstrap: {B, slope_mean, ci95}, doc_sign_frac, clopper_pearson_ci95}}},
  n_docs=8, formulation (честная формулировка Q2-в).
- `rho_r_table`: per layer × r: {rho, n, ci95_lower, ci95_upper} (24 ячейки).
- `verdict`: {rule: «TZ §3», nulls: nulls_match_registry|…, rho:
  rho_sign_consistent|…, verdict}.
- Сводка `docs/dynamic/STRAYED_C8_RESULT.md` — скриптом из тех же чисел;
  **C8_DONE — последняя строка сводки** и stdout.

## 5. Запуск
`setsid nohup .venv/bin/python experiments/_audit_checks/c8_e13_e38d_null_ci.py
> /tmp/c8_run.log 2>&1 &` — НЕ через run_one.sh (disk-only реанализ, ~1–2 мин:
MC 2000 дро 1024×8 + bootstrap 10000×8; прецедент C2/C3/C4 — disk-only без
trackio-рана; прогон с моделью не нужен). Лог /tmp/c8_run.log с RUN-подобной
шапкой (script_sha, git, started/finished, rc) — скрипт печатает её сам
(без trackio-обёртки: диск-реанализ, правило 7.2 не создаёт trackio-ранов для
реанализов — прецеденты C2/C3).

## 6. Критерии STOP
- Пересчёт ρ с sentinel ≠ −0.8944271909999157 (±1e-6) → STOP (данные не те).
- MC r/D: mean > 0.02 → STOP (метрика/размерность не та).
- В exp38d < 24 ячеек trH_vs_omega → STOP.
- Нане/missing в per_sample exp13 → STOP.

## 7. Приёмка
- Оба нуля: r/K = N5.analytic (0.125) + r/D MC подтверждён (3·sd) — из артефакта.
- ρ(r)-таблица: 24/24 ячейки с ρ + CI95.
- N документов указан (8 в §2.2, 32 в §2.3).
- Само-ревью: пересчёт x_null из таблицы, пересчёт CI Fisher из ρ — побитово.
- Внешнее ревью артефакта (docs/dynamic/C8_artifact_review.md, VERDICT + маркер).
