# TZ STRAYED C7 — E-6b: λ-сетка Tikhonov на кросс-модельном мосту (4B → 0.8B)
> **v1.4 (2026-11-28):** NIT pre-run (запуск): команда §5.2 — `env
> PRISM_CALIB_REQUIRE_PIN=1 ...` вместо env-префикса: run_one.sh ре-джойнит `$*`
> в `nice -n 10 $*`, префикс `VAR=1` даёт RC=127 (проверено лончем 2026-11-28,
> эксперимент не стартовал, trackio-рана нет). Протокол/вердикт не менялись.
> **v1.3 (2026-11-28):** TZ-ревью R1 PASS (0 MAJOR; M1, M2 MINOR + N1, N2, N3
> NIT; reвью: docs/dynamic/TZ_STRAYED_C7_REVIEW.md, sha dcbc2934): M1 — обоснование
> планки 0.10 в §3 (identity-gap ~1e-8 → относительные Δ O(1)..O(625); планка
> консервативна, правило не меняется); M2 — статус --smoke (пре-ран само-аудит,
> «не прогон» AGENTS 7.2); N1 — log_md5: null в RUN_PROVENANCE (поведение
> обёртки, учтено, не меняется); N2 — C7_DONE последняя строка сводки; N3 —
> заметка про probs в E-6 (проекция слоя, не full logits). Протокол §2 и правило
> §3 численно неизменны.
> **v1.2 (2026-11-28):** MINOR pre-run (память): смоук-прогон получил SIGKILL
> (OOM, watchdog /tmp/prism_watch.log: 22:20 avail=0G, LA=27 — нагрузка соседей):
> 4B+0.8B fp32 одновременно ≈ 19G + activations. Скрипт грузит модели
> ПОЧЕРЕДНО (0.8B → токен-сетка/E_S/Грамииан/все J_S, unload; 4B → E_L/probs_L/все
> J_L, unload; потом расчёт gap(λ)) — порядок не меняет чисел (Jacobian по слоям
> независим, fp32 eager, тот же prefix-cache-протокол в
> compute_jacobian_for_tokens). Протокол §2 и правило §3 неизменны.
> **v1.1 (2026-11-28):** NIT pre-run: имя пина — slug `re.sub(r"[^0-9A-Za-z.]+",
> "_", "/data/Qwen/Qwen3.5-4B")` = `_data_Qwen_Qwen3.5_4B` (ведущий `/` → `_`),
> значит `wiki___data_Qwen_Qwen3.5_4B__n1__min32__max64__plain.json` (три
> подчёркивания после `wiki__`), сверено по `_pin_path` (calibration.py) и по
> существующим `___data_`-пинам в data/calib_pins/. Протокол и правило вердикта
> неизменны.
> **v1.0 (2026-11-28):** первый черновик.

## 0. Контекст
Runbook `docs/dynamic/STRAYED_RUNBOOK.md`, задача C7 (очередь №11):
«E-6b: λ-сетка на готовой машинерии; **6 пар × λ ∈ {1, 5, 20, 100}; тот же протокол,
что в E-6b**; CPU-прогон; trackio обязателен».

Карточка E-6b (docs/ref-exp.md:524): identity-режим 0.8B — κ(E^T E) = 1684, полный ранг
1024, min eigenvalue 12.5, «λ ≤ 0.01 не меняет результат» (identity). Вывод карточки:
«нужность λ для **моста** (кросс-модель) не проверялась вовсе, поэтому
'регуляризация не нужна' к мосту не относится (λ-сетка 6 пар × {1,5,20,100} — открытый
пункт, пакет C7)».

Вопрос C7: меняет ли Tikhonov-регуляризация Грамиана (λ = 1, 5, 20, 100) значение
моста 4B → 0.8B по сравнению с нерегуляризированным (λ = 0, pinv)?

## 1. Проверенные факты (до TZ)
1. **Машинерия E-6b существует:** `experiments/e01_10/exp6b_condition_number.py`
   (165 строк) — identity-мост 0.8B: 6 диагональных пар (0→0, 4→4, 8→8, 12→12, 16→16,
   20→20), K=8, n_samples=1, max_length=64, min_length=32, wiki; sweep
   λ ∈ {1e-8, 1e-6, 1e-4, 1e-2, 1.0}; артефакт `results/exp6b_condition_number.json`
   (tracked): cond 1.68e+03, min eval 1.25e+01, ridge_sweep avg 3.8e-08 (λ≤1e-4) →
   2.3e-05 (λ=1) — identity устойчив.
2. **Кросс-модельная форма моста существует:** `prism/bridge.jacobian_gap(J_L, J_S, E_L,
   E_S, probs_L, threshold)` — цепочка J_L @ E_L^T @ E_S @ (E_S^T E_S)^{−1}, disk-cache
   pinv в `results/.gramians`; `jacobian_gap_ridge` в exp6b — `(E_S^T E_S + λI)^{−1}`.
   Audit v6 (коммит в exp6b): порог маски у λ=0 и λ>0 был разным (0.0 vs 1e-6) —
   **в C7 порог общий во всех ветках: threshold = 1e-6** (AGENTS чек-лист п.1).
3. **Модели на диске, оба tie_word_embeddings = true** (W = E, extract_embeddings
   корректен): `/data/Qwen/Qwen3.5-4B` (32 слоя, D=2560), `/data/Qwen/Qwen3.5-0.8B`
   (24 слоя, D=1024) — config.json проверены.
4. **Пары кросс-моста.** uniform_layer_mapping(32, 24): mapping[i] = round(i·23/31).
   «6 пар, тот же протокол, что в E-6b» = len(mapping)//5 = 32//5 = 6 → шаг 6:
   i ∈ {0, 6, 12, 18, 24, 30} → **пары (0,0), (6,4), (12,9), (18,13), (24,18), (30,22)**
   (l_L → l_S). Альтернатива «те же индексные позиции E-6b» ((0,0),(4,4),(8,8),(12,12),
   (16,16),(20,20)) — отклоняется: E-6b — identity 24-слойной модели, кросс-аналог
   через канонический uniform-маппинг (протокол E-6, exp6_kl_baseline.py).
5. **Токен-сетка.** E-6b: `build_global_token_set(model_S, samples, K=8)` (n=1 →
   top-8 0.8B на последней позиции). C7 — та же форма: **сетка строится по 0.8B (S)**
   (протокол E-6b, не E-6; E-6 строил по 4B top-K — зафиксировано как выбор).
   Словарь общий (оба Qwen3.5), id валидны для обеих моделей.
6. **Пин пула.** Пин отсутствует в `data/calib_pins/` (есть n8/min32/max64, n4/
   min24/max48 и др. для 0.8B; для 4B — ноль). Имя по `_pin_path` (slug =
   `re.sub(r"[^0-9A-Za-z.]+", "_", model_name)`, model_name =
   `/data/Qwen/Qwen3.5-4B` → `_data_Qwen_Qwen3.5_4B`):
   **`wiki___data_Qwen_Qwen3.5_4B__n1__min32__max64__plain.json`** (три
   подчёркивания после `wiki__` — как у существующих `___data_`-пинов). Без пина
   `load_calibration_data` читает поток Hub — недетерминированно
   (доказательство: docstring PIN-блока calibration.py). **Pre-run фикс:** пин
   сгенерировать (`PRISM_CALIB_PIN_WRITE=1`), закоммитить ДО запуска прогона;
   прогон — с `PRISM_CALIB_REQUIRE_PIN=1` (отказ без пина).
7. **Память.** 62G total (watchdog /tmp/prism_watch.log: avail соседей колеблется
   0–20G; 22:20 — avail=0G, LA=27). 4B fp32 16G + 0.8B fp32 3.2G одновременно ≈ 19G
   + activations — рискованно. **Скрипт грузит модели поочерёдно** (v1.2): пик =
   max(16G, 3.2G) + activations ≈ 19–20G при ОДНОЙ модели. Гейт run_one.sh (avail ≥
   10G) + контроль watchdog до лонча. `torch.set_num_threads(4)` (как в exp6b/exp6
   — воспроизводимость).
8. **Провенанс-машина:** C7 — новый CPU-прогон (не recalc): machine `exp6b_lambda`,
   machine_subrevision r1; trackio run `exp6b_lambda_r1` через
   `experiments/trackio_run.py` (системный python3, обёртка проверена в C4/C5/C6).

## 2. Протокол (пре-рег)
- L = /data/Qwen/Qwen3.5-4B, S = /data/Qwen/Qwen3.5-0.8B; оба torch.float32,
  attn_implementation="eager", eval(); torch.set_num_threads(4).
- Калибровка: domain=wiki, n_samples=1, min_length=32, max_length=64, модель токенизатора
  = L (как в E-6); пин §1.6; REQUIRE_PIN=1.
- Пары (l_L, l_S) = {(0,0), (6,4), (12,9), (18,13), (24,18), (30,22)} — §1.4.
- token_set = build_global_token_set(S, samples, K=8) — §1.5; K=8.
- probs_L = softmax(logits_L[0, token_set]) по последней позиции 4B (как в exp6b,
  но probs — источника L, как в mостовой цепи E-6). Замечание (TZ-ревью N3): в
  самом E-6 (exp6_kl_baseline.py) весами служили softmax проекции слоя l_L, а не
  full logits; формула C7 выше не меняется (явная: full logits 4B, как в exp6b).
- J_L = compute_jacobian_for_tokens(L, l_L, ids, attn, token_set);
  J_S = compute_jacobian_for_tokens(S, l_S, ids, attn, token_set).
- Метрика per (pair, λ): gap(λ) = Σ_k w_k(1−cos_k), w = probs_L[valid]/Σ,
  valid = _valid_mask(J_S, J_target(λ), **1e-6**) — **один порог во всех ветках**
  (audit v6). J_target(λ) = J_L @ E_L^T @ E_S @ G_inv(λ);
  G_inv(0) = (E_S^T E_S)^{−1} (pinv, disk-cache `results/.gramians` — тот же кэш,
  что основной jacobian_gap), G_inv(λ>0) = (E_S^T E_S + λI)^{−1} (прямой linalg.inv).
  При mask.sum() = 0 — gap = 1.0 (конвенция prism.bridge), n_valid = 0.
- λ-сетка: **{0, 1, 5, 20, 100}** (0 = нерегуляризованный базис; сетка карточки
  {1,5,20,100} — сравнение именно с ним).
- Грамиан: G_S = E_S^T E_S (1024×1024, свойство модели, один раз): κ = cond,
  λ_min, λ_max (eigvalsh) — сверка с карточкой E-6b (1684 / 12.5).

## 3. Правило вердикта (пре-рег)
- Δrel(λ, pair) = |gap(λ) − gap(0)| / max(gap(0), 1e-12); Δabs = |gap(λ) − gap(0)|.
- **`bridge_robust_to_lambda`** ⟺ max_{pair, λ>0} Δrel ≤ 0.10. Обоснование
  планки (TZ-ревью M1): identity-gap в E-6b ~1e-8 (шумовой уровень), поэтому
  *относительные* Δ там O(1)..O(625) — цитата «~1e-3 относительные» неверна;
  верна *абсолютная* оценка (≤ 4.6e-5 per-layer / 2.3e-5 avg). Планка 0.10 —
  консервативная: ~3 порядка свободнее identity-абсолютного масштаба против
  кросс-gap 0.4–1.0 (см. смоук).
- Иначе — **`bridge_sensitive_to_lambda`**; в артефакте — полный спектр
  (pair, λ) → {gap, Δabs, Δrel, n_valid}.
- Вторично (информативно, не гейт): monotone ли gap(λ) по λ; при каком λ максимум.

## 4. Артефакт
`results/exp6b_lambda.json` через `tools.artifact_io.dump_json_atomic`
(allow_nan=False, float-касты):
- `meta`: machine=exp6b_lambda, machine_subrevision=r1, machine_note (r1 = первый
  trackio-совместимый прогон по TZ §2; раннего запуска не было), seed=42 (формальный —
  в скрипте нет RNG-вызовов; детерминизм: fp32, eager, пин, тот же .gramians-кэш),
  script_sha256 (sha256 `experiments/_audit_checks/c7_exp6b_lambda.py`), git_commit,
  started_at (ISO), device=cpu, n_threads=4, params (модели, K, n, длины, lams,
  threshold), sources:
  - модель L/S: путь, size_bytes, sha256 config.json, num_hidden_layers, hidden_size;
  - пин: имя, pool_fp (из LAST_POOL_FPS);
  - `results/.gramians`-кэш: sha16-ключ(и) использованных pinv-файлов.
- `gramian`: {cond, lambda_min, lambda_max, d} (сверка с E-6b: 1684 / 12.5).
- `per_pair`: per pair: per λ ∈ {0,1,5,20,100}: {gap, n_valid, Δabs (vs 0), Δrel (vs 0)}.
- `verdict`: {rule: «max Δrel ≤ 0.10 — TZ §3», max_rel, max_abs, argmax_pair,
  argmax_lam, verdict: bridge_robust_to_lambda | bridge_sensitive_to_lambda}.
- `summary_md` НЕ в артефакте: сводка `docs/dynamic/STRAYED_C7_RESULT.md` пишется
  скриптом из тех же чисел (преемственность C4/C5/C6), финальный маркер `C7_DONE`
  в stdout/логе и — **последняя строка STRAYED_C7_RESULT.md** (TZ-ревью N2;
  правило 9 runbook).

## 5. Запуск (только ./run_one.sh, AGENTS)
1. **До:** генерация пина:
   `PRISM_CALIB_PIN_WRITE=1 .venv/bin/python -c "from prism.calibration import load_calibration_data; s=load_calibration_data('/data/Qwen/Qwen3.5-4B', max_length=64, min_length=32, n_samples=1, domain='wiki'); print(len(s))"`
   → пин `data/calib_pins/wiki___data_Qwen_Qwen3.5_4B__n1__min32__max64__plain.json`
   (проверить: строк=1, длина ≥ 32 токенов) → **закоммитить** (паттерн C5-пина
   4d3e06c: до запуска, не удалять/перегенерировать).
2. **Прогон** (память: avail ≥ 10G гейт run_one.sh; LA смотреть до лонча):
   `setsid nohup ./run_one.sh exp6b_lambda "env PRISM_CALIB_REQUIRE_PIN=1 python3 experiments/trackio_run.py exp6b_lambda_r1 --rev r1 --seed 42 --device cpu --model Qwen3.5-4B_to_0.8B -- .venv/bin/python experiments/_audit_checks/c7_exp6b_lambda.py" &`
   (TZ v1.4: `env` вместо env-префикса — run_one.sh ре-джойнит `$*` в
   `nice -n 10 $*`, и префикс `VAR=1` ломается (RC=127, проверено 2026-11-28);
   `env` — реальный бинарь, работает внутри nice).
   (лог /tmp/exp6b_lambda.log; RUN_PROVENANCE — из обёртки; trackio run
   `exp6b_lambda_r1` в .trackio: t=0 config + finish step, rule 7.2).
3. **Оценка длительности:** load 4B ~2–4 мин + 12 forward/backward (6 пар × 2 модели,
   S=64, K=8) ~5–15 мин + 4×inv(1024²) ~секунды → **~10–25 мин**.
4. **Смоук до полного прогона:** `python3 -c`-инлайн НЕ гонять (run_one.sh — только
   путь к скрипту, AGENTS п.6): смоук = `--smoke`-флаг в скрипте (1 пара, λ ∈ {0,1},
   без trackio-обёртки, прямой .venv/bin/python, результат только в stdout) —
   проверяет формы тензоров и отсутствие NaN. **Статус (TZ-ревью M2):** `--smoke` —
   пре-ран проверка само-аудита, «не прогон» в смысле AGENTS 7.2: засчитываемый
   прогон r1 гоняется только через trackio-обёртку в run_one.sh.

## 6. Критерии STOP (сомнение → STOP + запись в сводку)
- Пин дал < 1 строки или < 32 токенов → STOP (не подбирать другой пул).
- memory-гейт run_one.sh не прошёл → ждать, не форсировать (одна CPU-задача).
- mask.sum() = 0 на (pair, λ) с gap(0) < 1.0 → запись в сводку (конвенция 1.0),
  не STOP.
- Расхождение κ(G_S) с карточкой E-6b > 1 % (1684) → STOP: модель/матрица не та.

## 7. Приёмка
- Числа вердикта (max_rel, argmax) — только из артефакта, не из карточки.
- Пересчёт Δrel из per_pair артефакта совпадает с verdict.max_rel (само-ревью).
- trackio run exp6b_lambda_r1 существует (config t=0 + finish step); RUN_PROVENANCE
  в /tmp/exp6b_lambda.log (rc=0, status ok); C7_DONE в логе.
- Сверка: gap(0) per pair — прямой вызов prism.bridge.jacobian_gap (независимая
  пересчитка в само-ревью, disk-only).
- Внешнее ревью артефакта (файл docs/dynamic/C7_artifact_review.md, VERDICT + маркер).
