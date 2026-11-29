# TZ-ревью: STRAYED A6 (E-38c negative-control синтетика + новый гейт)

ВЕРДИКТ: REVISE

Скоуп: только 8 файлов из промпта + existence-чеки (run_one.sh, tools/artifact_io.py,
MARKERS.md, ls experiments/_audit_checks). Не читал: .trackio, git log, /data, /tmp,
другие results/*, содержимое a6_exp38c_gate_v2.py.

## 1. Целостность vs runbook §A6 — PASS (NIT)
- Шаги: «синтетика с зазором ≥ε ⇒ well_separated=True» — S1, g_j ≡ 0.05263 ≥ всем
  eps ✓; «новый гейт через σ_j²−σ_{j+1}², нормированный на локальную плотность» —
  формула §1.4 ✓; «старый гейт рядом в артефакте» ✓ (layers: min_ratio_t_old +
  fraction_well_separated_old; synthetic: old_ws).
- Приёмка ✓ (§5: контроль на синтетике; на реальных — воспроизведение или объявленное
  расхождение). N4-сравнение ✓ (§2.3, §4 nulls.comparison; runbook «наблюдаемые
  0.071–0.089 ниже q01 0.151» — совпадает с реестром и ref-exp E-38c).
- NIT: финальный маркер полного прогона A6_DONE не зафиксирован явно (runbook правило
  9: «<ID>_DONE — последняя строка вывода и файла»); в ТЗ явны только smoke-маркер и
  stage «finish».

## 2. Формула нового гейта — PASS (MINOR)
- (a) Инвариантность: g(c·σ) = g(σ) — пересчитано численно; old-статистика gap/σ_1²
  инвариантна так же. Раз old/new — в скале, как заявлено ✓.
- (b) Знаменатель σ_j²+σ_{j+1}² > 0, кроме полного вырождения (оба = 0) → маска 0.0 ✓.
  Диапазон строго [0,1]: g = 1 достижим при σ_{j+1} = 0 < σ_j (rank < 16); ТЗ пишет
  [0,1) — NIT.
- (c) min_j — те же 15 зазоров, что у old gap_min ✓.
- (d) 0/0 → 0.0 = конвенция E-38c (P1-4/P2; подтверждено кодом old-скрипта:
  np.where(denom > 0, ..., 0.0)) ✓.
- (e) Тот же EPS = 0.01 и sweep: приемлемо как пре-рег (обе статистики безразмерны;
  sweep 0.005–0.02; N4_local даёт шумовой референс) — НО не сказано: при том же eps
  local-предикат существенно слабее old (1 % от массы пары против 1 % от всей массы
  спектра); бинарный local-гейт, вероятно, недискриминативен на шуме — суть проверки
  несёт именно сравнение с N4_local. MINOR (одна строка в ТЗ снимает).

## 3. Синтетика S1/S2/S3 — ISSUE (MINOR)
Все исходы гейтов верны (пересчёт независимым скриптом):
- S1: local True на всех eps (min g = 0.05263 ≥ 0.02) ✓; old True на всех eps
  (gap_min = 0.02059 ≥ 0.018 даже при eps = 0.02) ✓.
- S2: оба False на всех eps ✓.
- S3: old False И local True (min g_j = 0.333 ≥ всем eps) — истинный дискриминатор,
  не degenerate-случай «оба ложны» ✓.
Ошибки в расчётах ТЗ (не меняют исходов):
- S1: «gap_j/σ_1² = 0.1·0.9^j, min (j=15) = 0.0206» — 0.0206 = сырой gap_min =
  0.1·0.9^15; отношение gap_j/σ_1² = 0.1·0.9^{j−1} (σ_1² = 0.9), min = 0.02288.
  Смешаны сырой зазор и ratio.
- S3: спектр «[1000, 1, 0.5, 0.25, …, 1000·0.5^15]» внутренне несостоетелен:
  halving-паттерн даёт λ_16 = 0.5^14 ≈ 6.1e-5, а не 1000·0.5^15 ≈ 0.0305 (в 500×).
  Все расчёты ТЗ (g_1, g_j≥2 = 0.333, gap_2 = 0.5) следуют halving-паттерну; выводы
  устойчивы к любому чтению. «g_1 = 999/1001 ≈ 0.999» — на деле 0.9980;
  «gap_2/σ_1² = 5e-4» — свидетель False, а не min (истинный min при halving:
  gap_15/σ_1² ≈ 6.1e-8).
- Чинить: S1 — «gap_min = 0.1·0.9^15 = 0.0206 (ratio min = 0.1·0.9^14 = 0.0229)»;
  S3 — «λ_16 = 0.5^14».

## 4. G1 REPRO — PASS
6 значений min_ratio_t в ТЗ совпадают с results/exp38c_degeneracy_preflight.json
побитово (17 цифр): 0.07141890762187204 / 0.08937007731648608 / 0.07181611335989949 /
0.08211000385050184 / 0.07727513846949854 / 0.07796126650782806 (L6/L12/L18/L19/L22/L23).
fraction_well_separated = 0.0 на всех eps ∈ {0.005, 0.01, 0.02} и всех 6 слоёв ✓.
outcomes: aggregate = near_degeneracy, near_degeneracy_layers = [18, 22] ✓.
Registry observed (0.0714/0.0894/0.0718/0.0821/0.0773/0.078) — согласованное
округление ✓. tol 1e-4 реалистичен (float32 SVD, ~5e-7 rel по комментарию old-скрипта).

## 5. G3 NULL — ISSUE (MAJOR)
- N4-значения ТЗ совпадают с реестром ПОБИТОВО: null_value 0.18577283430302605,
  q01 0.15122055209564986, q05 0.16176151922524715, q95 0.20260736277983843,
  q99 0.20843948112632366. Assert 1e-12 G3 пройдёт. ✓
- Протокол n_draws=200 / n_dist=4096 / n_sim=2000, J ~ N(0, I_{128×1024}),
  ресемплинг 64×32, медиана по докам (axis=1), min по t — сверено с
  c5_degeneracy_noise (experiments/_audit_checks/audit_checks.py:194): идентичен. ✓
- **СИД: ТЗ пишет «seed 42» (§1.3 и §2.3); фактический протокол C5 — SEED = 4242
  (audit_checks.py:58), именно с ним посчитан N4 из реестра. «Mirror of C5» не
  зеркало по сиду.** Если скрипт будет по тексту ТЗ (42) — claim артефакта
  «protocol: mirror of audit_checks C5» лже в сиде; если 4242 — противоречие с
  текстом ТЗ. Чинить: заменить 42 → 4242 в обоих местах ДО запуска.
- MINOR: состав пула N4_local не зафиксирован явно — пул C5 держит per-doc ratio
  (min gap/σ_1²/eps); зеркало должно держать per-doc local-статистику (min_j g_j/eps).

## 6. Вердикты — PASS
- 4 пре-рег исхода названы верно и совпадают с логикой old-скрипта
  (non_abelian_not_applicable = min_ratio ≥ 1 на всех слоях; near_degeneracy =
  min_ratio < 1 на L18∪L22; l23_architectural = L23 < 1 и L18/L22 ≥ 1; inconclusive
  — fallback; informative = только L18/L22) ✓.
- Применение к old И local независимо ✓ (§2.2); оба опубликованы (verdicts
  {old, new, changed, note}) ✓; old = published (near_degeneracy) или расхождение
  объявлено ✓ (G4); machine versioned: machine = exp38c_gate_v2, machine_subrevision
  = r1 ✓.
- NIT: агрегация fraction_well_separated_local не зафиксирована явно (ожидается, как
  в old: per (t,doc) ws → mean по докам → медиана по t).

## 7. Стоп-условия/протокол — PASS
- Запуск ТОЛЬКО ./run_one.sh a6_exp38c_gate_v2 "python3 experiments/trackio_run.py
  a6_exp38c_gate_v2_r1 --rev r1 --seed 0 --device cpu --model none --
  .venv/bin/python experiments/_audit_checks/a6_exp38c_gate_v2.py" — совпадает с
  интерфейсом run_one.sh (<name> <cmd>); setsid nohup и ожидание памяти ≥10G
  (RUN_ONE_MIN_MEM=10) вшиты в run_one.sh ✓; 1 CPU-задача за раз (pidfile-flock) ✓.
- Trackio: run a6_exp38c_gate_v2_r1, stage-маркеры [A6] STAGE (start, synthetic,
  per-layer ×6, null_mc, artifact, finish) ✓.
- Само-аудит до запуска: одинаковая статистика old/local per-doc, guard'ы (0/0;
  min(K,D) < R; non-finite J — все три присутствуют в old-скрипте), конечность
  N4_local в json, калибровки первыми (N4 из реестра, published E-38c) ✓.
- Смоук: --smoke = 1 слой L6, 4 дока, stdout, S1–S3 + old-гейт vs published (НЕ
  гейт), маркер A6_DONE ✓.
- Порядок: TZ-ревью → фиксы → скрипт → само-аудит → смоук → run_one → само-ревью
  (независимый пересчёт 1 слоя + MC) → внешнее артефакт-ревью → коммит ✓.
- Стоп-условия: кэш не читается / N4 не найден / old не воспроизводит published →
  STOP + NOTES ✓ (G1: нарушение = STOP + разбор).

## 8. Формат артефакта — PASS
- Полнота: все 7 ключей (params / synthetic / layers / nulls / verdicts / meta /
  verdict) в схеме §4 ✓; fields слоя (min_ratio_t_old/local, fraction_well_separated
  per eps, verdict_old/local) ✓.
- allow_nan=False через tools/artifact_io.dump_json_atomic (файл существует) ✓.
- sources: 6 кэшей (path+sha256) + 5 файлов (exp38c-артефакт, null_registry,
  exp38c-скрипт, _e38_cache, audit_checks.json) — 6+5 ✓.
- nulls.comparison (old_observed_vs_N4 = below_q01 6/6 — published факт;
  local per слой below/above q01) ✓.

## 9. Свободные наблюдения
- ТЗ противоречит фактам: seed 42 vs 4242 (п.5) — единственное MAJOR.
- experiments/_audit_checks/a6_exp38c_gate_v2.py УЖЕ СУЩЕСТВУЕТ (25.2 KB) — TZ-ревью
  идёт после написания скрипта; после фикса ТЗ (сид, S1/S3) проверить соответствие
  сид-константы и спектров синтетики в скрипте.
- N4_local не регистрируется в null_registry.json (у N4 уже applies_to: [E-38c, A6],
  machine M2 v1 — реестр готов к A6), новые статистики (g_j, min_ratio_t_local) без
  записи в MARKERS.md. Соответствует скоупу A6 («second control, не замена»), но
  желательна follow-up-регистрация (policy реестра: «карточка ссылается на id
  записи»).
- Провенанс L19 (оригинал 2026-10-02 / ребилд 2026-10-06, C9) — не проверен в скоупе
  чтения (residual).

Ponytail: ТЗ на 95 % чистое — одна фактическая ошибка (сид 42/4242), два арифметических
скока в пре-рег синтетике (исходы гейтов не пострадают) и пара незаявленных конвенций;
блок-стопов нет. Не читал: сам a6-скрипт (25KB — после фикса ТЗ сверить сид), кэши в
/data, trackio, git log; провенанс L19 не верифицирован.

TZ_A6_REVIEW_DONE
