# TZ STRAYED A6 — E-38c: negative-control синтетика и новый гейт

Runbook: docs/dynamic/STRAYED_RUNBOOK.md §A6. Машина: `exp38c_gate_v2` r1.
Disk-only (кэш exp27b + синтетика + MC-нуль; без модели).

## 1. Факты (входы)

1. **Кэш**: `/data/prism_kernels/exp27b/results/exp27b_jcache_L{6,12,18,19,22,23}.pt`
   через `experiments/e31_40/_e38_cache.load_layer(l, want=("J",))` (J [N=32,
   S=128, K=128, D=1024] fp32). Провенанс (C9): L19 — оригинал 2026-10-02;
   остальные — ребилд 2026-10-06 (метрики на ребилде совпадают с артефактами
   с точностью ~1e-7 — C9).
2. **Опубликованный E-38c** (`results/exp38c_degeneracy_preflight.json`):
   min_ratio_t = 0.07141890762187204 / 0.08937007731648608 / 0.07181611335989949 /
   0.08211000385050184 / 0.07727513846949854 / 0.07796126650782806
   (L6/L12/L18/L19/L22/L23; registry `observed` — округлённые 0.0714/0.0894/…);
   fraction_well_separated = 0.0 на всех слоях (все eps ∈ {0.005, 0.01, 0.02});
   verdict: `near_degeneracy` (near_degeneracy_layers = [18, 22]).
   Гейт (код E-38c, float32 SVD): per (t,doc): lam = top-16 σ² (по убыв.),
   gaps = последовательные разности, gap_min = min(gaps),
   per_doc_ratio = gap_min/(EPS·σ_1²) (маска 0/0 → 0.0 — максимальное
   вырождение, документировано E38_fixes2 P1-4/P2); ratio_t = медиана по докам;
   min_ratio_t = min по t; well_separated = gap_min ≥ EPS·σ_1².
   EPS_MAIN = 0.01, EPS_SWEEP = {0.005, 0.01, 0.02}, R = 16.
3. **Ноль N4** (`results/_audit_checks/null_registry.json`, id
   `N4_degeneracy_min_ratio_t`, читать ПЕРВЫМ, p.6 AGENTS):
   null_value = 0.18577283430302605, q01 = 0.15122055209564986,
   q05 = 0.16176151922524715, q95 = 0.20260736277983843,
   q99 = 0.20843948112632366; statistic: «медиана согласованной статистики по
   2000 симуляциям (min по 64 t, медиана по 32 докам)»; observed = те же 6
   значений; note: «наблюдаемые 0.071–0.089 лежат НИЖЕ q01 нуля => поле
   вырожденнее случайной матрицы той же формы». Протокол MC (audit_checks
   C5, ~153 c): n_draws=200 (per_draw), n_dist=4096 (pool per-position
   статистики), n_sim=2000 (ресемплинг 64×32 из pool, медиана по докам, min
   по t), J ~ N(0, I_{128×1024}), seed 4242 (протокол C5: audit_checks.py:58 SEED = 4242 — именно с ним посчитан N4 в реестре).
4. **Новый гейт (A6, пре-рег формула)**: per (t,doc), j = 1..15 (15 зазоров
   между 16 топ-собственными значениями):
   `g_j = (σ_j² − σ_{j+1}²) / (σ_j² + σ_{j+1}²)`  (∈ [0,1]; локальная
   нормировка на массу пары — «локальная плотность» из runbook; old-гейт
   нормирует на σ_1² — глобальный масштаб),
   `ratio_local = min_j g_j / EPS` (тот же EPS_MAIN = 0.01 и тот же
   sweep; маска σ_j²+σ_{j+1}² = 0 → 0.0 — максимальное вырождение,
   конвенция E-38c), `ratio_t_local = медиана по докам`,
   `min_ratio_t_local = min по t`; `well_separated_local = (min_j g_j) ≥ EPS`;
   агрегация fraction_well_separated_local — как у old: per (t,doc) ws →
   mean по докам → медиана по t.
   Инвариантность: g_j инвариантна к глобальному масштабированию спектра
   (как и old-статистика) — раз old/new — в СКАЛЕ (σ_1² vs локальная пара).
   Диапазон g_j — [0,1] (g = 1 достижима при σ_{j+1} = 0, rank < 16).
   Замечание: при том же EPS local-предикат существенно слабее old (1 % от
   массы пары vs 1 % от всей массы спектра) — бинарный local-гейт на шуме
   вероятно недискриминативен; суть проверки несёт сравнение с N4_local.
5. **Синтетика (пре-рег, без J — прямые спектры; управление гейт-функцией)**:
   - **S1 (separated, приёмка runbook «зазор ≥ε ⇒ True»)**: σ²_j = 0.9^j
     (j=1..16) → g_j ≡ (1−0.9)/(1+0.9) = 0.05263, local_min/EPS = 5.26 ≥ 0.01
     (все sweep-eps) → local = True; old: сырой gap_min = 0.1·0.9^15 =
     0.0206, ratio = gap_min/(EPS·σ_1²) = 2.29 ≥ 1 → True (каноническая
     форма E-38c: well_separated ⟺ ratio ≥ 1; вычислено).
   - **S2 (degenerate tail)**: σ²_j ≡ 1 (16 равных) → gaps ≡ 0 → оба гейта
     False на всех eps.
   - **S3 (локальность, дискриминатор)**: σ² = [1000, 1, 0.5, 0.25, …,
     0.5^14] (первый зазор — 1000× скачок, дальше halving) → old:
     min_j gap_j/(EPS·σ_1²) = gap_15/(EPS·σ_1²) = 0.5^14/10 ≈ 6.1e-6 < 1
     → False (каноническая форма E-38c); local: g_1 = 999/1001 = 0.998,
     g_j (j≥2) = 0.333 → min_j g_j = 0.333, ratio = 33.3 ≥ 1 → True на
     всех eps. Смысл: old-гейт «не видит» локальную
     структуру при огромном σ_1 (масштаб σ_1² подавляет все нижние зазоры);
     local-гейт реагирует на зазор там, где он есть.

## 2. Метод (disk-only)

1. **Синтетика** (S1–S3): гейт-функции (old и local) на прямых спектрах →
   таблица (S, eps): old_ws, local_ws. G2.
2. **Реальные данные**: per слой L ∈ {6,12,18,19,22,23} (load_layer,
   float32 SVD batched по докам, как E-38c): оба гейта per (t,doc) →
   min_ratio_t_old, min_ratio_t_local, fraction_well_separated_{old,local}
   (per eps), verdict по пре-рег логике E-38c (4 исхода:
   non_abelian_not_applicable / near_degeneracy / l23_architectural /
   inconclusive — применить к min_ratio_t_old И к min_ratio_t_local
   независимо). G1 (old vs published).
3. **MC-нуль для нового гейта** (зеркало протокола N4, audit_checks C5):
   n_draws=200 per_draw (J ~ N(0,I_{128×1024}), SVD, local-статистика);
   n_dist=4096 pool; n_sim=2000 ресемплингов 64×32 (медиана по докам, min по
   t); seed 4242 (C5) → N4_local: q01/q05/median/q95/q99. Состав пула: per-позиция local-статистика min_j g_j/EPS (C5 держит per-doc ratio min gap/σ_1²/EPS — зеркало держит local-аналог той же формы). Сравнение: observed
   min_ratio_t_local (6 слоёв) vs N4_local (выше/ниже q01 — факт).
   Старый N4 — из реестра (assert 1e-12), не пересчитывается.
4. **Вердикт**: два вердикта (old = E-38c published, new = A6) + N4-сравнение
   для каждого. Если new ≠ old — расхождение объявлено (это результат, не
   ошибка): публикация обоих (машина versioned).

## 3. Гейты (пре-рег)

- **G1 REPRO_OLD**: per слой |min_ratio_t_old − published| ≤ 1e-4 И
  fraction_well_separated_old == published (0.0, все eps, все слои).
  Нарушение = STOP + разбор (реплика гейта неверна).
- **G2 SYNTHETIC**: S1 → local_ws = True на всех eps (И old_ws = True);
  S2 → оба False на всех eps; S3 → old_ws = False И local_ws = True
  (все eps).
- **G3 NULL**: N4 из реестра, assert |null_value − 0.18577283430302605| < 1e-12
  и |q01 − 0.15122055209564986| < 1e-12; N4_local посчитан (2000 sims),
  0 < q01 < median < q99, все конечны.
- **G4 VERDICTS_PUBLISHED**: оба вердикта (old/new) ∈ 4 пре-рег исходов,
  оба в артефакте; old-вердикт совпадает с published (near_degeneracy) или
  расхождение объявлено.
- **VERDICT** = G1 ∧ G2 ∧ G3 ∧ G4 → «gate_v2_recalculated»; иначе
  «GATE_FAIL: ...» + STOP.

## 4. Формат артефакта

`results/exp38c_gate_v2.json` (`tools/artifact_io.dump_json_atomic`,
allow_nan=False):
```
{
 "params": {layers: [6,12,18,19,22,23], K: 128, D: 1024, R: 16,
   eps_main: 0.01, eps_sweep: [0.005,0.01,0.02],
   new_gate: "g_j=(s_j^2-s_{j+1}^2)/(s_j^2+s_{j+1}^2), ratio=min_j g_j/eps,
              0/0->0.0 (max degeneracy), ratio_t=median_docs, min_t"},
 "synthetic": {S1: {eps: {old_ws, local_ws}}, S2: {...}, S3: {...}},
 "layers": {L: {
   "min_ratio_t_old": x, "min_ratio_t_local": x,
   "fraction_well_separated_old": {eps: x}, "fraction_well_separated_local": {eps: x},
   "verdict_old": str, "verdict_local": str}},
 "nulls": {
   "N4_published": {null_value, q01, q05, q95, q99, source: "registry",
     assert_ok: bool},
   "N4_local_MC": {null_value(median), q01, q05, q95, q99,
     params: {n_draws, n_dist, n_sim, seed, protocol: "mirror of
     audit_checks C5 (resampling 64x32, median docs, min t)"}},
   "comparison": {old_observed_vs_N4: "below_q01" (6/6 слоёв — published
     факт), local_observed_vs_N4_local: per слой "below_q01"/"above_q01"}},
 "verdicts": {"old": str (published E-38c), "new": str,
   "changed": bool, "note": "оба вердикта опубликованы; старый = E-38c r2
   (не отозван — A6 добавляет second control, не заменяет)"} ,
 "meta": {machine: "exp38c_gate_v2", machine_subrevision: "r1", machine_note,
   started_at, finished_at, script_sha256, git_commit,
   sources: {6 кэшей path+sha256, exp38c artifact sha256, null_registry
     sha256, exp38c script sha256, _e38_cache sha256, audit_checks.json
     sha256}},
 "verdict": {G1_repro_old, G2_synthetic, G3_null, G4_verdicts_published, verdict}
}
```
Сводка `docs/dynamic/STRAYED_A6_RESULT.md`: таблицы (слои × гейты × eps),
синтетика, N4_local + сравнение, оба вердикта, ответ на приёмку (контроль
проходит на синтетике; на реальных данных вердикт воспроизведён или
расхождение объявлено).

## 5. Приёмка (runbook)

Контроль проходит на синтетике (G2); на реальных данных вердикт
воспроизводится (old = published) или объявлено расхождение (new vs old —
публикация обоих); строка с id нуля (N4) + N4_local.
Стоп-условия: кэш не читается / N4 не найден / old-гейт не воспроизводит
published → STOP + NOTES.

## 6. Протокол

- Запуск ТОЛЬКО `./run_one.sh a6_exp38c_gate_v2 "python3
  experiments/trackio_run.py a6_exp38c_gate_v2_r1 --rev r1 --seed 0 --device
  cpu --model none -- .venv/bin/python experiments/_audit_checks/
  a6_exp38c_gate_v2.py"` (setsid nohup; память ≥10G до лонча; 1 CPU-задача за
  раз; ~10–15 мин: 6×128 SVD [32,128,1024] fp32 + MC 2000 sims).
- Trackio: run `a6_exp38c_gate_v2_r1`, stage-маркеры [A6] STAGE (start,
  synthetic, per-layer ×6, null_mc, artifact, finish).
- Само-аудит ДО запуска (AGENTS чек-лист): одинаковая статистика old/local
  (per-док, не «mixture»); ветки/guard'ы (маска 0/0; min(K,D) < R; non-finite
  J — из E-38c); json.dump (конечность N4_local); калибровки первыми (N4,
  published E-38c).
- Финальный маркер: A6_DONE — последняя строка вывода полного прогона И
  последней строкой сводки (и смока).
- Смоук: `--smoke` (1 слой L6, 4 дока): stdout, синтетика S1–S3 + old-гейт vs
  published (sanity на малой выборке, НЕ гейт) + маркер A6_DONE.
- Порядок: TZ-ревью → фиксы → скрипт → само-аудит → смоук → run_one.sh →
  само-ревью (независимый пересчёт 1 слоя + MC) → внешнее артефакт-ревью →
  коммит (git add -f артефакт, явные пути).
