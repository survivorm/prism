# TZ KAGGLE-B3: ядро `kernel-exp8-svd-tpu` — E-8 полный ранг (свип 5 слоёв × N≥4)

Версия 1.1, 2026-11-30 (v1.1: mask 1e-6, timing-прогноз, бюджет ≤4 TPU-ч — TZ-ревью PASS; v1.0: 2026-11-29). Задаёт: ядро Kaggle TPU для слой-свипа E-8 (нужен ли полный
ранг EᵀE) — локальная часть E-8 закрыта док-правкой (identity-проектор без Якобиана —
граница вывода в карточке); остался вопрос о переносе на multi-layer/multi-doc.

## 0. Связь с ранбуком и бюджет

- Ранбук: «B3 — E-8: sweep 5 слоёв × N≥4 на Kaggle, trackio-лог, status в конце; вывод
  «нужен полный ранг» либо снять, либо оставить с числом». Артефакт:
  `results/e8_rank_sweep.json` + лог; часы — в сводку (заказчик).
- Бюджет B3: **≤4 TPU-часов** (оценка ниже; TZ-ревью M2: 15–25 с/J оптимистично).
- Канон не трогается; строки для заказчика — в RESULT-файле.

## 1. Научный вопрос и пре-рег вердикта

**Вопрос:** сохраняется ли необходимость полного ранга (n_components = D = 1024 в
truncated inverse EᵀE) в multi-layer/multi-doc режиме (5 слоёв, N≥4 док), в отличие от
N=1, K=8, layer 0 (оригинал E-8)?

**Метрика** (дословно `experiments/e01_10/exp8_svd_ablation.py`, identity-режим
J_L=J_S, E_L=E_S, 0.8B):
`J_target = (J @ Eᵀ) @ E @ G_k`, где `G_k = V_k diag(1/λ_k) V_kᵀ` — truncated inverse
top-k по eigh(EᵀE) (λ_k + 1e-12), `gap_k = weighted(1−cos)` (probs-веса, softmax финальных
логитов по token_set — дословно оригиналу E-8, не uniform: сравнимость с таблицей E-8);
**mask: `_valid_mask` с threshold=1e-6 (дословно exp8)** — строки с norm ≤ 1e-6 с обеих
сторон отбрасываются (реальные ‖J‖-строки ≫ 1e-6 → mask непустой; пустой mask → 1.0).
n_components-сетка: {16, 32, 64, 128, 256, 512, 1024} (5 значений оригинала + 32/128).

**Пре-рег вердикта** (зафиксирован до вида чисел):
1. `full_rank_needed_at(l)` = gap(1024) < gap(k) − 0.05 для ВСЕХ k ∈ {16,32,64,128,256,512}
   И CI95(mean gap(1024)) и CI95(mean gap(k)) не перекрываются (bootstrap, unit=док).
2. `verdict` = «нужен полный ранг» (оставить вывод E-8) если full_rank_needed_at на ≥3 из 5
   слоёв; «нужен НЕ полный ранг» (снять вывод) если ≤1 из 5; промежуточное (2 из 5) —
   «зависит от слоя» (с таблицей по слоям).
3. Sanity: gap(1024) на каждом слое < 0.1 (иначе — машина/формула: проверить против
   identity-свойства: G_full = (EᵀE)⁻¹ полный (ранг 1024: V=248320 > D=1024) →
   J_target = (J Eᵀ) E (EᵀE)⁻¹ = J (P_E = проектор на row-space E = I для E с полным
   рангом) → gap(1024) должен быть ≈ 0 как в identity E-3/E-8 (2.4e-8). gap(1024) > 0.1
   → VOID + диагностика.)

## 2. Машина

- Kaggle TPU, transformers==5.15.1 (пин), torch XLA, eager.
- Модель: `Qwen/Qwen3.5-0.8B` (24 слоя, D=1024, vocab 248320), fp16/bf16.
- Ядро: `kaggle_kernel/kernel-exp8-svd-tpu/` (script-ядро); J-механика — ПЕРЕНОС из
  `kernel-exp19-tpu/exp19_destruction.py` (prefix/full/decoder/rows, GDN-кэш).
  Формула truncated inverse — дословно `exp8_svd_ablation.py`.

## 3. Данные (dataset — тот же `voroninmichael/prism-b2-pool`, что и B2)

- `exp27b_pool_ids_L23.pt` (32 док, S=128, pool_fp STOP-гейт — дословно как B2).
- `u128_ids.json`: 128 token-id (jcache U128) — token_set.
- N = 8 док (по 2 первых на домен), P = 4 позиции (p∈{0,1,2,3}, jcache-конвенция p=0 =
  последняя) → 32 (док, pos) на слой.

## 4. Сетка

- 5 слоёв (0.8B): {0, 6, 12, 18, 22} — слой 0 = оригинал E-8 (прямая сравнимость),
  6/12/18/22 — 4 из 5 anchor-слоёв B1/E-2 (23 исключён: верхний, почти копия 22).
- J [128, 1024] на (док, pos, слой): 5 × 8 × 4 = 160 J.
- E = полные эмбеддинги 0.8B [248320, 1024] (из модели); G = EᵀE [1024, 1024] полный
  ранг; G_k — 7 значений.
- На (док, pos, слой): финальные логиты → probs по 128 token (softmax) — один раз
  на (док, pos) (не зависит от слоя? — ВНИМАНИЕ: логиты — финальные (lm_head после всех
  слоёв), НЕ зависящие от слоя-анкора; пересчёт на слой не нужен — зафиксировано в ядре.
  J зависит от слоя (layer_idx в compute_jacobian); probs общие).
- **Timing-прогон (TZ-ревью B3 M2):** после первых 4 (док,pos) ядро считает скорость
  (с/J) и прогноз полного времени; прогноз > 8 ч → STOP + CANCEL (ревизия с P=2,
  записанная в TZ) — вместо «молча ждать».
- Оценка времени (консервативная, TZ-ревью B3 M2: 15–25 с/J оптимистична против якоря
  exp19 TPU 171–494 с на multi-J сценарий): 160 J × 30–90 с ≈ 1.3–4 ч; бюджет **≤4 TPU-ч**
  (было ≤2; стоп §9: >4 ч → CANCEL).

## 5. Агрегация и артефакт

- На (слой, nc): mean gap по 32 (док, pos) + bootstrap CI95 (unit=док, B=2000, seed 0).
- **Артефакт** `results/e8_rank_sweep.json`:
  - `machine: e8_rank_sweep, machine_subrevision: r1`
  - `verdict` + `verdict_rule` (дословно §1)
  - `sweep`: per-layer {per-nc {mean, ci95}}
  - `sanity`: gap(1024) per-layer + ожидание ≈0 (identity)
  - `params`: {model, D, V, layers, N, P, n_components, weights: probs (softmax финальных
    логитов), pool_fp, u128 sha256, seed, dtype, transformers version, device}
  - `provenance`: {script_path, script_sha256, git_commit, started_at, finished_at,
    duration_s, status, dataset sha256s, log_md5 (null + note, если недоступен)}
  - `allow_nan=False`; вытаскивается после прогона.
- **Лог**: маркеры `STARTED_AT=`/`STAGE:`/`FINISHED_AT=`/`STATUS: ok|crash` + баннер
  `[OK]`/`[FAIL]` (backfill trackio; прецедент B2/auto_chain). Крах — не молча (try/except
  → STATUS: crash + traceback + [FAIL]).

## 6. Само-аудит (перед пушем, локально без TPU)

1. Формулы на синтетике (CPU): identity-свойство — E с полным рангом (V>D) → G_full =
   (EᵀE)⁻¹ → (J Eᵀ) E G_full ≈ J → gap(1024) ≈ 0 (1e-6); truncated G_k ≠ G_full (gap_k > 0).
   eigh-порядок: ascending → top-k = последние k (сверить с exp8: idx = [n-k..n)).
2. `λ + 1e-12` (дословно оригиналу) — на синтетике без нулевых λ; если λ=0 (ранг < D) →
   1e12-члены — зафиксировать поведение (не NaN).
3. probs-веса: softmax финальных логитов по 128 token; mask (norm>0) — пустой mask → 1.0.
4. pool_fp STOP-гейт (exec с подменой).
5. CJK-гейт на ядре.
6. Слои {0,6,12,18,22} ≤ 23; J-механика для слоя 0: prefix + decode через ВСЕ слои
   (start = 0+1 = 1) — проверить, что `_run_decoder_pass` корректен для layer_idx=0
   (exp19 использовал глубокие слои; слой 0 — decode через 23 слоя — проверить смоуком
   на синтетике/локальном CPU-прогоне tiny-модели, если доступна).

## 7. Прогон

- `kaggle kernels push kaggle_kernel/kernel-exp8-svd-tpu` (после dataset).
- Мониторинг как B2 (status poll; BUSY = ждать; ERROR — читать лог, не пересматривать
  правило).
- После COMPLETE: лог в git, артефакт → `results/e8_rank_sweep.json`, sanity, hours → сводка.

## 8. Выходные для заказчика (в RESULT-файле)

- Таблица: слой × n_components → gap (mean ± CI95).
- Вердикт: «нужен полный ранг» — оставить/снять/зависит от слоя (с числами).
- Строки канона (правит заказчик): E-8-карточка (ref-exp) — обновление вывода на
  multi-layer/multi-doc; paper §4.1 (E-8) — пометка.

## 9. Стоп-условия

- pool_fp ≠ ожидаемый → STOP до моделей.
- gap(1024) > 0.1 на любом слое → VOID + диагностика (identity-свойство нарушено).
- Время > 4 ч без STAGE-прогресса > 30 мин → CANCEL, ревизия (P=2).
