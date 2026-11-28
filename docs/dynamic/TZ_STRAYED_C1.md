# TZ STRAYED C1 — E-36: D2/D5-медианы на согласованной популяции + тест u₁

> Задача №5 очереди `docs/dynamic/STRAYED_RUNBOOK.md`. Закрывает **E-36** (Q2/Q5: D2-медианы
> посчитаны на смешанной популяции; код ↔ артефакт противоречат друг другу о sentinel-позициях).
> Само-достаточная спека (у исполнителя нет памяти сессии). Числа — только из артефакта.
> Реанализ по dense-кэшу exp27b (без forward).
> **v1.1** — после 1-го внешнего TZ-ревью (`TZ_STRAYED_C1_REVIEW.md`, VERDICT: REVISE):
> MAJOR (недостижимая ветка `arbitrary_on_sentinel` — переформулирована), 4 MINOR
> (мигатрибуция приёмки, L23 = 3e-08, полная команда, оценка времени + вырожденные края), 3 NIT.
> **v1.2** — после 2-го внешнего TZ-ревью (`TZ_STRAYED_C1_REVIEW_R2.md`, VERDICT: PASS):
> 1 MINOR + 1 NIT (cos-массивы/`min_abs_cos` для позиций с SVD-исключением — null при
> пустом множестве). R2-PASS на v1.1; закрыты как v1.2 (docs-only, по прецеденту TZ S3 v1.2).

## 0. Вопрос и цель
Карточка E-36 (`docs/strayed_experiments.md`, запись E-36): «топ-1 почти uniform»
(`d2_profile` L6/12/18/22/23 = 0.649/0.771/0.808/0.518/0.744) — медиана по **всем** 4096
позициям (sentinel включён), распределение бимодальное (~10 % позиций с uniformity < 0.1 на
L6). Прямое противоречие: `meta.deviation[2]` артефакта — «в sentinel $J_t$ вырожден и
u_1/v_1 численно произволен → медианы разбавлены ~$frac_{sentinel}$ шумом»; закоммиченный скрипт
(`exp36_gauge_anatomy.py:590–594`) — «J_t и h_t на sentinel НЕ вырождены … это не шум, а
валидные точки». C1 разрешает: (1) медианы D2/D5 на трёх популяциях (все / non-sentinel /
sentinel-only) — раздельно; (2) **тест произвольности u₁** (SVD двумя драйверами + возмущение
1e-6): если u₁ произволен — медианы публикуются с пометкой «зависят от выбора вектора», а не
как числа.

## 1. Данные (проверено; точные пути)
- **Модель** `Qwen/Qwen3.5-0.8B`; D=1024; K=128; S=128; 4 домена × 8 документов × 128 t =
  4096 позиций/слой.
- **jcache exp27b** по слоям **6/12/18/22/23**:
  `/data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt` (~2.1 GB, по одному за раз).
  Ключи (проверены): `JR[(dom,doc,t)] = (128,1024)` (gauge-free J), `P128[(dom,doc,t)] = (128,)`
  (нормированный, sum ≡ 1), **`P128_RAW[(dom,doc,t)] = (128,)`** (raw, sum ∈ [0,1] — **источник
  sentinel-маски**), `H[(dom,doc,t)] = (1024,)` (h_t, для D5), `U128` (list int-индексов; в C1
  не используется), `pool_fp`,
  `domains`, `params_raw`.
- **Старый артефакт** (кросс-сверка, диск): `results/exp36_gauge_anatomy.json` (14 MB;
  `per_doc.<doc 0..31>.<L>.d2 = (128, 8)` — per-позиция профиль uniformity u_k, k=1..8;
  `summary.<L>.d2_profile` (медианы по 4096: L6 = 0.6486673355102539),
  `summary.<L>.d5_abs_beta = {median, p10, p90, n, frac_nan}`).
- Старый скрипт (референс формул, **не исполняется**):
  `experiments/e31_40/exp36_gauge_anatomy.py` (`doc_d2` :210, `doc_d5` :252, sentinel :581).

## 2. Sentinel-маска (протокол E-33r)
`sentinel(t) = (Σ_k P128_RAW[t][k]) < 0.5` — per позиция. Доля ~0.507 (проверено по кэшу:
frac = 0.507080 = 2077/4096, **одинаково на всех 5 слоях**; канон E-34, ref-exp.md: «50.7 %
позиций (2077/4096, одинаково по слоям — raw sum не зависит от слоя)»). Три популяции:
`all` (4096), `non_sentinel` (2019), `sentinel_only` (2077) — per слой.

## 3. Метрики (per позиция t; ровно как старый скрипт, но в fp64)
`J_t = JR[(dom,doc,t)]` (K×D). SVD: `U, Σ, Vh = svd(J_t)`, `u_1 = U[:,0]` (K),
`v_1 = Vh[0,:]` (D).
- **D2** — `uniformity(u_1) = ⟨u_1, 1/√K⟩² = (Σ_k u_1[k]/√K)²` (столбец 0 старого профиля;
  полный профиль k=1..8 — для контекста).
- **D5** — `β(t) = ⟨v_1, û_t⟩`, `û_t = H[t]/‖H[t]‖`, `‖H[t]‖` — с `clamp_min(1e-30)` (как
  старый скрипт); публикуется **|β|** (как старый
  `d5_abs_beta`).
- Агрегаты per (слой, популяция): **медиана + IQR (p25–p75) + n + coverage** (n/4096).

## 4. Тест произвольности u₁ (пре-регистрированный)
Per позиция (все 4096, без маски — вопрос именно о sentinel-вырожденности):
- **Драйвер A**: `torch.linalg.svd(J_t, full_matrices=False)` (CPU, fp64).
- **Драйвер B**: `numpy.linalg.svd(J_t)` (отдельный драйвер).
- **Возмущение**: `J'_t = J_t + 1e-6 · ε`, `ε ~ N(0,1)` iid; `np.random.default_rng(0)`,
  порядок извлечения фиксирован (слой, dom, doc, t, затем 128×1024 элементов в row-major/C
  — дефолтный порядок numpy) —
  детерминировано.
- Векторы: u₁ из (A, B, A на J'_t, B на J'_t) = 4 вектора; **все 6 парных |cos|**.
- `stable(t) ⟺ min_{6 пар} |cos| ≥ 0.99` (порог runbook-ревью B п.2).
- **Вырожденные края (пре-рег, не STOP):** (а) SVD не сошёлся (исключение torch/numpy)
  → позиция помечается **нестабильной**, счётчик `n_svd_fail`; позиция с SVD-исключением
  **не вносит пары в cos-массивы и исключается из `min_abs_cos`** (NaN не генерируется);
  (б) `σ₁ < 1e-30` → `smin_s1 = 0.0` для этой позиции (иначе
  0/0 = NaN), счётчик `n_low_sigma1`. Оба счётчика публикуются в `u1_stability`.
- Per (слой, популяция): `n_stable`, `frac_stable`, `min_abs_cos`; плюс контекст
  вырожденности: `smin_s1_median = median(σ_min/σ_1)` (малое отношение = произвольные
  векторы).
- **Правило вердикта (пре-рег):**
  - `u1_stable(L, pop) = (frac_stable == 1.0)`;
  - `verdict_u1`: **stable_all** — все (L, pop) стабильны; **arbitrary_on_sentinel** —
    non_sentinel стабилен для всех L **и** ≥1 (L, sentinel_only) нестабилен (для этих L
    `all` нестабилен автоматически, т.к. all = non_sentinel ∪ sentinel_only);
    **arbitrary** — иначе (т.е. ≥1 (L, non_sentinel) нестабилен).
    (Ветка r1 «стабильно на all и non_sentinel для всех L, ≥1 sentinel_only нестабилен»
    была логически пуста — all стабилен ⇒ sentinel_only стабилен; исправлено в v1.1.
    Полный partition: все 15 (L,pop) стабильны → stable_all; NS ∀L стабилен, SO ∃L
    нестабилен → arbitrary_on_sentinel; ∃L NS нестабилен → arbitrary.)
  - Если `u1_stable(L, pop) = false` — медианы D2/D5 для этого (L, pop) помечаются
    `vector_choice_dependent: true` и в сводке публикуются с пометкой «зависят от выбора
    вектора», а не как числа (число остаётся в JSON — store не искажается).

## 5. Кросс-сверка со старым артефактом (STOP при провале)
1. **D2 (u_1), all-популяция**: per-позиционный массив uniformity(u_1) (драйвер A, fp64) и
   старый `per_doc.*.d2[:,0]` (32 дока × 128 t) — после сортировки обоих массивов
   `max |diff| < 1e-3` (fp64 CPU vs fp32 GPU SVD — допуск).
2. **D2-медианы**: `median(наш all) = summary.<L>.d2_profile[0]` старого с точностью
   `< 1e-3` (L6: 0.6487).
3. **D5**: `median(|β|, our all) = summary.<L>.d5_abs_beta.median` старого с точностью
   `< 1e-3` (L6: 0.0267; L23: 3e-08 (≈0, p10 1e-08 / p90 8e-08 в старом JSON)).
4. **Маска**: `sentinel_frac(L)` публикуется; на L6 ожидаемо ~0.507 (проверено по кэшу) —
   расхождение > 0.01 = STOP (кэш отличается от старого прогона).

## 6. Стоп-условия
- Нет кэша L{L} / нет старого артефакта / NaN/inf в метриках или cos → стоп-сводка
  `C1_STOP` + SystemExit.
- Любой пункт §5 → STOP (провенанс: данные/формула отличаются от старого прогона —
  разбираться до публикации).

## 7. Артефакт — `results/exp36_sentinel_medians.json`
Только `tools/artifact_io.dump_json_atomic` (`allow_nan=False`). Схема (суперсет полей
runbook: model/layer/mask/median/iqr/n/u1_stability/seed/script_sha):
```
meta: {script_sha256, seed (=0), sources: [5 jcache-путей + путь старого артефакта],
       model, D, K, S (=128),
       sentinel_rule: "P128_RAW.sum < 0.5 (E-33r)",
       perturbation: "1e-6·N(0,1), default_rng(0), порядок (L,dom,doc,t)",
       crosscheck_old: {n_pos_compared (=4096/слой), max_abs_diff_d2_pos,
                        max_abs_diff_d2_median (per L), max_abs_diff_d5_median (per L)},
       started_at, finished_at, status, git_head,
       machine: "exp36_sentinel_medians", machine_subrevision: "r1", machine_note}
layers:
  L{L}:
    sentinel_frac: float
    all: {d2_u1: {median, iqr, n}, d2_profile: [8 медиан],
          d5_abs_beta: {median, iqr, n},
          u1_stability: {n, n_stable, frac_stable, min_abs_cos, smin_s1_median,
                        n_svd_fail, n_low_sigma1},  # min_abs_cos = null при пустом множестве
          vector_choice_dependent: bool}
    non_sentinel: {то же}
    sentinel_only: {то же}
verdict_u1: "stable_all" | "arbitrary_on_sentinel" | "arbitrary"
verdict_detail: {stable: ["L6.all", …], unstable: ["L6.sentinel_only", …]}
old_card_ref: {d2_profile: {L6: 0.649, L12: 0.771, L18: 0.808, L22: 0.518, L23: 0.744},
               source: "docs/strayed_experiments.md, E-36"}
```

## 8. Сводка — `docs/dynamic/STRAYED_C1_RESULT.md`
Таблица per слой: три популяции × (D2-u1 median [IQR], D5 |β| median [IQR], n, coverage,
frac_stable); строка «что это значит»: обе медианы (all vs non-sentinel) — разница с числом
(приёмка из старого ТЗ §4.2, `docs/strayed_experiments_TZ.md` строки 198–199; в runbook C1
строки «Приёмка» нет): «обе медианы отличаются от старых на заявленную величину или
совпадают —
тогда «популяция не влияет» с числом»; verdict_u1 + правило; кросс-сверка со старым
(числа); провенанс (git diff --numstat + untracked-список); последняя строка — **C1_DONE**.
RC=0 без маркера = не выполнено. Канон (`docs/paper.md`, `docs/ref-exp.md`) не трогать.

## 9. Машина, trackio, запуск
- Машина `exp36_sentinel_medians` r1 (первый прогон). Правки кода после старта — только если
  ветки не взяты (зафиксировать в machine_note), иначе перепуск с r-архивом.
- Trackio (обязателен — AGENTS 7.2: «обязательно для ВСЕХ новых локальных (CPU)
  экспериментов»; НЕ «как S2» — S2 был реанализом без trackio): `experiments/trackio_run.py`,
  `run name = exp36_sentinel_medians_r1`, `--rev r1 --seed 0 --model Qwen/Qwen3.5-0.8B`
  (run name по AGENTS-конвенции `expNN_<имя>_r{ревизия}` — exp36).
- Скрипт: `experiments/_audit_checks/c1_sentinel_medians.py` (фиксированный путь;
  `script_sha256` в артефакте — от него).
- **Оценка времени (замер в режиме run_one.sh, OMP_NUM_THREADS=6, 50 SVD 128×1024 fp64
  с разгоном BLAS):** torch SVD ~17 мс, numpy SVD ~33 мс (многопоточный OpenBLAS; замер
  одного SVD вне цикла даёт завышенное ~1 с — BLAS-инициализация/деградация, не
  representative). Всего 81 920 SVD (2 драйвера × 2 состояния (J, J′) × 4096 × 5 слоёв):
  torch-часть 40 960 × 17 мс ≈ 12 мин; numpy-часть 40 960 × 33 мс ≈ 23 мин;
  **итого ≈ 35 мин + загрузка 5 × 2.1 GB (~5–10 мин) — прогон обязан закончиться
  < ~1 ч**. Если лог не движется > 2 ч — читать лог `/tmp/exp36_sentinel_medians_r1.log`
  (возможна BLAS-конфликт/память), НЕ перезапускать (BUSY-правило).
- Прогон только через:
  `setsid nohup ./run_one.sh exp36_sentinel_medians_r1 "python3 experiments/trackio_run.py exp36_sentinel_medians_r1 --rev r1 --seed 0 --model Qwen/Qwen3.5-0.8B -- .venv/bin/python experiments/_audit_checks/c1_sentinel_medians.py" &`
  (обёртка — системный `python3` (trackio в `.venv` сломан — ImportError httpx), эксперимент
  — `.venv/bin/python` (torch); разделитель `--` по докстрингу trackio_run.py).
  Память avail ≥ 10G (гейт run_one.sh); один CPU-прогон за раз.

## 10. Итог (2026-11-28, docs-only)
- **r1→r2:** r1 (2026-11-28 01:47–03:11 UTC) запущен БЕЗ trackio-обёртки §9 (нарушение
  AGENTS 7.2 — «прогон без trackio = прогон без засчитанных тайм-меток»). r2 —
  детерминированный перепуск тем же скриптом через обёртку (run name
  `exp36_sentinel_medians_r2`, 5033 s, status ok, RUN_PROVENANCE в
  `/tmp/exp36_sentinel_medians_r2.log`; r1-лог сохранён
  `/tmp/exp36_sentinel_medians_r1.log.no_trackio`). Числа r1/r2 идентичны (seed 0,
  тот же кэш). Машина `exp36_sentinel_medians` r2 (machine_note в артефакте).
- **Результат:** verdict_u1 = stable_all (15/15 (L,pop)); кросс-сверка max|diff| D2
  per-позиция = 2.84e-05 < 1e-3; d2_u1 all совпадает со старой карточкой E-36
  (0.6487/0.7707/0.8080/0.5184/0.7436 vs 0.649/0.771/0.808/0.518/0.744).
- **Внешнее ревью артефакта** (`docs/dynamic/C1_artifact_review.md`): PASS 11/11,
  2 MINOR + 3 NIT. MINOR-1 (r1→r2) — закрыт этим разделом (docs-only; machine_note в артефакте).
  MINOR-2 (trackio-строка в сводке) — закрыт опцией ревьюера: §8 не требует; факт на
  диске (RUN_PROVENANCE). NIT — косметика, не применены (терминальный прогон;
  сводка = выход r2-скрипта, синхронность сохранена).
- Артефакт `results/exp36_sentinel_medians.json` — git add -f (решение заказчика
  2026-11-28; порог 10 MB не нарушен: 15 КБ).
