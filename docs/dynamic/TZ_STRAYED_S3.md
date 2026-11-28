# TZ STRAYED S3 — атрибуция моста по строкам (топ-3)

> Задача №4 очереди `docs/dynamic/STRAYED_RUNBOOK.md` (после S1B → S1 → S2). Закрывает **E-2**
> (атрибуция). Само-достаточная спека (у исполнителя нет памяти сессии). Числа — только из
> артефакта. Реанализ по jcache exp27b (без forward).
> **v1.1** — после 1-го внешнего TZ-ревью (`TZ_STRAYED_S3_REVIEW.md`, VERDICT: REVISE):
> MAJOR-1 (null 3/K перенесён с top3_share на companion-метрику share_sum_top3), 5 MINOR
> (K_m < 4, assert S1B-verdict, trackio-основание, путь/команда, термин «доля»), 7 NIT.
> **v1.2** — после 2-го внешнего TZ-ревью (`TZ_STRAYED_S3_REVIEW_R2.md`, VERDICT: PASS):
> 3 NIT-фикса формулировок (NIT: E[share]=3/K → медиана/область cos ≥ 0; равенство 3/K при
> K_m < K; область STOP для NaN — замаскированные cos/отфильтрованные значения/агрегаты).
> R2-PASS на v1.1; NIT закрыты как v1.2 (docs-only, по прецеденту TZ S1B v3.3).

## 0. Вопрос и цель
Mетрика моста `bridge = 1 − gap`, `gap = Σ_k w_k(1−cos_k)` (E-2; S1: self-bridge floor 0.14–0.995,
primary arm = **uniform** — S1B verdict `weight_path_dead`): насколько мост сосредоточен в
нескольких строках (позициях токенов) Якобиана `J` (K=128 строк × D=1024)? Если топ-3 строки
несут ≥50 % моста — мост **attributed** (несколько «шарнирных» позиций); если мост переживает
их удаление — **distributed** (мост распределён по строкам, вывод runbook: «мост распределён
по строкам»).

## 1. Данные (проверено; точные пути)
- **Одна модель** `Qwen/Qwen3.5-0.8B`; D=1024; K=128 (строк J = позиций токенов в пуле).
- **jcache exp27b** по слоям **6/12/18/22/23**:
  `/data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt` (~2.1 GB, грузить по одному).
  `JR[(dom,doc,t)] = (128, 1024)` — gauge-free J; `P128[(dom,doc,t)] = (128,)` — веса пула
  (в S3 **не используются** — uniform). 4 домена × 8 документов × 128 t = 4096 позиций/слой.
  Пулы пер-доменные: строка k = один токен только внутри домена.
- **E (embeddings)**: `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B`
  (`embed_tokens.weight`, V=248320, D=1024).
- **Артефакт S1** (кросс-сверка): `results/_audit_checks/s1_self_bridge.json`
  (`floor.L{L}.same_doc.bridge_median` — uniform).
- **Артефакт S1B** (вход): `results/_audit_checks/s1b_weight_path.json` (verdict =
  `weight_path_dead` → primary arm = uniform). **Скрипт обязан прочитать его и сделать
  `assert s1b_verdict == "weight_path_dead"`** — иначе STOP (иной verdict ⇒ иной primary arm,
  §1; прецедент `_load_s1b` S1).

## 2. Метрика (ровно как S1, uniform)
Проектор (fp64, как S1 `_step0_projector`): `Ed = E.double(); G = Ed.T @ Ed; P = G @ pinv(G)`;
**assert** `‖P−I‖_max < 1e-9` (identity). Per пара (t1, t2) (t1 — «target», t2 — «source»):
- `M1 = J[t1] @ P` (fp64); строки `M1` и `J[t2]`.
- `cos_k = (M1[k]·J[t2][k]) / (‖M1[k]‖·‖J[t2][k]‖)` — **per-row cos по K строкам** (fp64);
  маска `mask_k = (‖M1[k]‖ > 0) & (‖J[t2][k]‖ > 0)`.
- `bridge = 1 − mean_{masked}(1−cos_k)` (uniform, нормировка на число замаскированных строк K_m).
- **Ограничение K_m ≥ 4 (MINOR-1):** все топ-3-метрики (top3_share, after_removal,
  share_sum_top3, top3_freq) считаются **только для пар с K_m ≥ 4** (K_m = 3 → деление на 0
  в bridge_rm;
  K_m < 3 → topk-мусор через −inf-сентинелы). Пары с K_m < 4 исключаются со счётчиком
  `n_low_mask_pairs`. Медиана bridge (S1-якорь, §6.1) — без изменений, по ВСЕМ парам.
- **Топ-3 строки** пары (K_m ≥ 4): 3 строки с **крупнейшим** `cos_k` среди замаскированных
  (`torch.topk`; незамаскированные — −inf, не участвуют).
- **Удаление топ-3** (тест): `bridge_rm = 1 − (Σ_masked(1−cos) − Σ_top3(1−cos)) / (K_m − 3)`
  (denominator > 0 при K_m ≥ 4).
  Тавтология (проверить assert): top-3 = наименьшие (1−cos) ⇒ `bridge_rm ≤ bridge`.
- **Относительные потери моста** (per пара, K_m ≥ 4): `top3_share = (bridge − bridge_rm) / bridge`
  — величина, **не ограниченная сверху** (может быть > 1 при `bridge_rm < 0`: мост уничтожен
  полностью и с запасом) — в артефакте это «потери», а не «доля» в смысле [0,1]. При
  `bridge ≤ 0` — NaN, пара исключается из top3_share, **считается** в `n_nonpositive_bridge`
  (ожидаемо мало: медиана-пол S1 ≥ 0.14 не исключает отдельные пары с bridge ≤ 0).
- **Компаньон-метрика (носителем null 3/K, MAJOR-1):** `share_sum_top3 = Σ_top3 cos / Σ_masked cos`
  — доля суммы cos, которую несут топ-3 строки. Строго-uniform null: тождественно
  `3/K = 0.0234375` (любые 3 из K строк, при любом уровне bridge); для **случайного** выбора
  3 строк медиана отношения ≈ `3/K` при любом bridge (симметрия; строго `E = 3/K` — только
  при cos ≥ 0; при cos < 0 ожидание отношения может не существовать — публикуется медиана);
  для top-3 выбора всегда
  `share_sum_top3 ≥ 3/K` (равенство с 3/K — строго-uniform по всем K строкам; при
  K_m < K нижняя граница `3/K_m`). При `Σ_masked cos ≤ 0` — NaN, пара
  исключается со счётчиком `n_nonpositive_cossum`.

## 3. Популяции (пре-регистрированные)
- **Primary: `same_doc`** — t1≠t2, тот же (dom, doc), тот же домен (self-bridge, популяция S1):
  128×127 на документ, 8×4×128×127 = **520 192 пар/слой**.
- **Диагностика: `diff_doc`** — разные документы того же домена: 8×7×128×128 = 917 504 на
  домен, 4×917 504 = **3 670 016 пар/слой**.

## 4. Агрегаты и CI (per слой, per популяция)
Бутстрап-канон (все метрики ниже): **юнит = документ** (32), 2000 ресэмплов, **seed = 0**,
пара (a,b) входит с кратностью r[a]·r[b] (канон S1/S2); CI = 2.5/97.5 перцентили;
`se` = std(ddof=1) бутстрап-распределения.
- `top3_share` (median, se, CI95) — по **отфильтрованному** массиву: пары с K_m ≥ 4 **и**
  bridge > 0 (пары с bridge ≤ 0 исключены как NaN, счётчик §2).
- `after_removal` (median, se, CI95, для `bridge_rm`) — по **всем** элижиблным парам
  (K_m ≥ 4), **включая** bridge ≤ 0 (bridge_rm определён; согласовано с assert §6.2).
- `share_sum_top3` (median, se, CI95) — по парам с K_m ≥ 4 и Σ_masked cos > 0.
- `top3_freq[k]` (k = 0..127, только same_doc): доля пар, в которых строка k входит в топ-3 —
  профиль «какие позиции систематически шарнирные» (128 чисел per слой). Знаменатель =
  `n_pairs` (same_doc, 520192). Self-check-инвариант: `Σ_k top3_freq[k] = 3·(n_pairs −
  n_low_mask_pairs)/n_pairs`.
- **Null-ориентировки (аналитические, не из null_registry; фикс MAJOR-1 r1-ревью):**
  - Строго-uniform (все замаскированные cos равны): `top3_share ≡ 0` **тождественно** при
    любом уровне bridge (T = 3S/K ⇒ bridge_rm = bridge); `share_sum_top3 ≡ 3/K = 0.0234375`
    (любые 3 из K строк).
  - Стохастический i.i.d.-null для `top3_share` НЕ равен 3/K и **зависит от уровня bridge**
    (U-модель, K=128, 200 000 trials: bridge ≈ 0.14 → E ≈ 0.163; 0.5 → ≈ 0.023;
    0.9 → ≈ 0.0026). **3/K не является null для top3_share** ни в строгом, ни в
    стохастическом смысле; 3/K — null (нижняя граница) именно для `share_sum_top3`.
  - **Интерпретация:** концентрация — это `top3_share` против uniform-null **0** (тестовый
    порог 0.5, §5). Сравнение `top3_share >> 3/K` — «концентрация» **запрещено** (на L6
    bridge ≈ 0.16: чистый i.i.d.-шум даёт top3_share ≈ 0.16 — 7× ориентира 3/K).

## 5. Тест и вердикт (пре-регистрированное правило)
- `test_pass(L)` (primary = same_doc) ⟺ `top3_share_median(L) ≥ 0.5` (runbook: «мост должен
  потерять ≥50 % величины»).
- `verdict`: **attributed**, если `test_pass` на ≥3 из 5 слоёв; иначе **distributed**.
  Per-слой результаты публикуются независимо от вердикта.
  Агрегация «≥3 из 5» — конкретизация машины r1 (runbook фиксирует только verdict-домен);
  зафиксирована как r1-правило машины — не меняется задним числом (AGENTS p.10).
- Приёмка runbook: «доля по слоям + результат теста; иначе вывод «мост распределён по
  строкам»» — сводка публикует таблицу долей + pass/fail per слой; при distributed — строка
  «мост распределён по строкам».

## 6. Кросс-сверки (STOP при провале)
1. **S1-якорь (главная):** per слой uniform `same_doc` **медиана bridge** (пересчитанная в S3)
   = `s1_self_bridge.json → floor.L{L}.same_doc.bridge_median` с точностью **< 1e-9** (та же
   популяция, та же формула, fp64, детерминировано).
2. **Монотонность:** `bridge_rm ≤ bridge + 1e-12` для всех элижиблных пар (K_m ≥ 4;
   тавтология топ-3 по косинусу).
3. **Прогрев:** max|J[t0]−J[t1]| > 1e-6 (J не константа по сэмплам — как S1).

## 7. Нуль
Пер-строчный векторный косинус → **N2** (`null_registry.json`: `1/√D = 0.03125`), не N1
(матричный) — как в S1. `null_note` обязан это зафиксировать.

## 8. Стоп-условия
- Нет кэша L{L} / нет E / нет артефактов S1/S1B → стоп-файл сводки + `S3_STOP` + SystemExit.
- `assert s1b_verdict == "weight_path_dead"` не выполнен → STOP.
- `‖P−I‖_max ≥ 1e-9`, NaN/inf в **замаскированных** cos, **NaN/inf в bridge_rm /
  share_sum_top3 (отфильтрованные значения) или в опубликованных median/se/CI** (NaN в сыром
  per-pair top3_share при bridge ≤ 0 — механизм исключения §2, не STOP),
  любой пункт §6 → STOP.

## 9. Артефакт — `results/_audit_checks/s3_row_attribution.json`
Только `tools/artifact_io.dump_json_atomic` (`allow_nan=False`). Схема:
```
meta: {script_sha256, seed (=0), n_boot (=2000), sources: [5 jcache-путей + путь HF-кэша +
       путь S1-артефакта + путь S1B-артефакта], model, D, K,
       s1b_verdict, primary_arm (=uniform),
       identity: {p_max_abs_diff, passed},
       crosscheck_s1: {n_layers_checked (=5), max_abs_diff_vs_s1_median},
       crosscheck_monotonicity: {n_violations (=0)},
       started_at, finished_at, status, git_head,
       machine: "s3_row_attribution", machine_subrevision: "r1", machine_note}
layers:
  L{L}:
    same_doc: {n_pairs, n_low_mask_pairs, n_nonpositive_bridge, n_nonpositive_cossum,
               top3_share: {median, se, ci95},
               share_sum_top3: {median, se, ci95},
               after_removal: {median, se, ci95},
               top3_freq: [128 чисел]  # знаменатель n_pairs; Σ_k = 3·(n_pairs−n_low_mask_pairs)/n_pairs
               test_pass (bool),
               nulls: {top3_share_uniform: 0.0,
                       share_sum_top3_random3: 0.0234375  # null для share_sum_top3, НЕ для top3_share}}
    diff_doc: {то же, без top3_freq и test_pass (диагностика)}
verdict: "attributed" | "distributed"
verdict_detail: {pass: ["L…", …], fail: ["L…", …]}
null_registry_refs: ["N2"]
null_note: "per-row cos → N2 (1/√D = 0.03125); N1 (матричный) не применяется (метрика
            построчная). Null-ориентировки (§4): строго-uniform null top3_share = 0;
            3/K = 0.0234375 — null для share_sum_top3 (доля Σcos у 3 СЛУЧАЙНЫХ строк),
            НЕ для top3_share (его i.i.d.-null зависит от уровня bridge)"
```

## 10. Сводка — `docs/dynamic/STRAYED_S3_RESULT.md`
Таблица per слой (same_doc primary): top3_share [CI] (+ uniform-null 0), share_sum_top3 [CI]
(+ null 3/K = 0.0234375), after_removal [CI], test_pass; таблица diff_doc (диагностика);
top3_freq-профиль (топ-10 позиций per слой + max-частота); verdict; нуль; провенанс
(git diff --numstat своих файлов + список untracked, включая r-архивы, если есть);
последняя строка — **S3_DONE**. RC=0 без маркера = не выполнено.
**Запрет (MAJOR-1):** 3/K используется только как null/граница для `share_sum_top3`;
сравнение «top3_share >> 3/K — концентрация» в сводке не публикуется.
Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments.md`,
`docs/strayed_experiments_TZ.md`) не трогать.

## 11. Машина и провенанс
- Машина `s3_row_attribution`, `machine_subrevision` = r1 (первый прогон). Правки кода после
  старта — только если ветки не взяты (зафиксировать в machine_note), иначе перепуск с
  r-архивом (конвенция S1/S1B/S2).
- Trackio (обязателен — AGENTS 7.2: «обязательно для ВСЕХ новых локальных (CPU) экспериментов»;
  runbook §0.7 требует его только для прогонов с forward, S3 берёт более строгое AGENTS-правило;
  НЕ «как S2» — S2 был реанализом без trackio): запуск через `experiments/trackio_run.py`,
  `run name = s3_row_attribution_r1`, `--rev r1 --seed 0 --model Qwen/Qwen3.5-0.8B`.
  Run name: AGENTS-конвенция `expNN_<имя>_r{ревизия}`; у S-серии нет expNN-номера —
  используется `<имя>_r{ревизия}` (S1/S1B/S2) — зафиксировано здесь.
- Скрипт: `experiments/_audit_checks/s3_row_attribution.py` (фиксированный путь;
  `script_sha256` в артефакте — от него).
- Прогон только через:
  `setsid nohup ./run_one.sh s3_row_attribution_r1 "python3 experiments/trackio_run.py s3_row_attribution_r1 --rev r1 --seed 0 --model Qwen/Qwen3.5-0.8B -- .venv/bin/python experiments/_audit_checks/s3_row_attribution.py" &`
  (формат по докстрингу trackio_run.py; дочерний интерпретатор `.venv/bin/python` — torch).
  Память до лонча: avail ≥ 10G (гейт run_one.sh); один CPU-прогон за раз.
