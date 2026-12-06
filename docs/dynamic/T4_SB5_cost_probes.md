# T4-GPU вопрос по SB5: что можно перенести и сколько это даёт (замеры 06.12)

Статус: ДАННЫЕ ГОТОВЫ (CPU-замеры + T4-замеры, canary v6+v7 COMPLETE, 06.12). v1–v4 — NO_DATASET-баги
canary; v5 — NameError (T/D/n/V не заданы); v6 — COMPLETE; v7 — COMPLETE с sync (точные GPU-замеры).
ВНИМАНИЕ: мой r2-вердикт «t_fwd_gpu — async-артефакт» опровергнут v7 (ошибка на порядок в единицах);
t_z_matmul — реальный артефакт (0.0→8.4ms). Исправлено в §3.
Внешнее ревью: Qwen4-локал (2 прохода) — VERDICT: REVISE; все замечания обработаны в ревизии r2
(диспозиция: docs/dynamic/T4_QWEN4_REVIEW_disposition.md).

## Вопрос
«Даже если часть метрик на CPU — остальное можно на GPU? Проверяй, а не отписывайся.»

## 1. Структурно — ДА, split возможен (код прочитан, не угадано)
Пер-док цикл analyze (e16s_sb5.py, A_TRIO=[3,11,23], ARM=[base,chord,oracle,null_rand,null_wrong]):
- **13 форвардов**: 1 base + 3 слоя × (3 arms + 1 oracle) = 1+12.
- **16 full-матмультов** [n,1024]@[1024,248320], n≈60: 13 z (по одному в каждом _run_fwd: hs24@E_Q_Gᵀ)
  + 1 z_F (h_F[24]@E_F_Gᵀ) + 2 pairing-ref (ref0, ref_m1: h_Q[24]@E_Q_Gᵀ, ≤64 строк).
- **15 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]
  (3 base + 9 arms + 3 oracle; Qwen4-ревью C3: было «12» — ошибка подсчёта, исправлено).

- Форварды: `S3.fwd_hs(mQ_G, ids.to(DEV))` — уже параметризован DEV.
- GDN (18 слоёв, qwen3_5): fallback `torch_chunk_gated_delta_rule` (transformers, read с диска) —
  ВЕКТОРИЗОВАН: chunk-матмульты; Python-цикл идёт ПО ЧАНКАМ (T=64, chunk=64 ⇒ 1 итерация), не по
  позициям. НО: внутри чанка есть цикл `for i in range(1, chunk_size)` (63 итерации) из
  ELEMENT-WISE операций (clone + broadcast-mul + sum — не матмульты, Qwen4-ревью C4) ⇒
  ≈18×63×5 ≈ 5.7k мелких kernel-launch на форвард — реалистичный вклад в t_fwd на GPU
  (порядок десятков ms; canary меряет факт). `causal_conv1d_fn` = один F.conv1d.
  recurrent-ветка (по позициям) — только single-token decode, не наш путь.
- Точки device-mismatch для GPU-режима (5 правок):
  1. `_mk_hook`: Mx → DEV (M.to(z.dtype) держит device; zs@Mᵀ упадёт CUDA/CPU).
  2. `_mk_oracle`: hF_row → DEV.
  3. `_run_fwd`: z → .cpu() перед возвратом (для hybrid-варианта; для full-GPU — метрики на DEV).
  4. pairing-ref: `h_Q[24].float() @ E_Q_G.T` — E_Q_G на DEV ⇒ ref-матмульты в DEV + .cpu().
  5. z_F-матмульти (h_F[24]@E_Fᵀ) — на DEV.
  decide()/boot_ci — по Python-lists (kl_pos.tolist()) — device-независимы, не трогаются.
- Числа: forward на T4 ≠ forward на CPU побитово (другие BLAS-ядра) ⇒ это СМЕНА МАШИНЫ
  (правило 10): новая ревизия, TZ-правка, ревью, пре-рег. fp64-метрики при этом — те же
  (элементарные fp64-опы, device-инвариантны до ~1e-15; сигнал 0.015–0.024, floor 0.045).

## 2. CPU-разложение t/док
### 2.1 Kaggle 2vCPU — ЗАМЕРЫ (canary v6, T4CANARY_DONE)
| операция | Kaggle 2t (факт) |
|---|---|
| metric fp64 [60,248320] | **0.462 s** |
| форвард 0.8B, 64 ток (core(...)) | **0.693 s** |
| z-матмульти (оценка: локально 2t 0.270 × 1.6 — коэффициент из metric) | ~0.43 s |

Сборка (ОЦЕНКА на замерах): 13×0.693 + 16×0.43 + 15×0.462 ≈ **9.0 + 6.9 + 6.9 ≈ 23 s/док**.
**512 доков ≈ 3.2 h — ОДНА сессия Kaggle (SESSION_BUDGET ~11h), не 2–3**.
Предыдущие оценки 70–110 s/док были пессимистичны: локальный t_1doc=1.50s (12t) мерялся под
load 13–30, а Kaggle 2vCPU (Xeon) чище и быстрее на ядро (0.693s < 1.50s).

### 2.2 Локальные замеры (12-core, min-of-5 + warmup, load 12–13) — только для справки
| операция | 1t | 2t | 6t |
|---|---|---|---|
| metric fp64 [60,248320] | 0.469 s | 0.290 s | 0.255 s |
| matmul fp32 [60,1024]@[1024,248320] | 0.401 s | 0.270 s | 0.268 s |

## 3. Что даёт GPU — ЗАМЕРЫ (canary v6+v7, T4CANARY_DONE)
- T4 (TU104): **8.1 TFLOPS FP32** (16 TFLOPS FP16-tensor; bf16-tensor НЕТ — Turing),
  **16 GB GDDR6 @ 320 GB/s**, PCIe 3.0 x16.
- **t_fwd_gpu = 0.058 s** (v7 c sync; v6 без sync = 0.055 s — то же: forward заканчивается
  implicit-sync (reference-GDN-реализация), v6 уже был ФАКТОМ. Моё утверждение r2 «async-артефакт»
  **ОПРОВЕРГНЕНО v7**: я перепутал 0.055 с = 55 ms с <50 µs (ошибка на порядок в единицах);
  1.0e11 FLOP / 55 ms = 1.8 TFLOPS = 22% от 8.1 — правдоподобно (memory-bound:
  3.2 GB весов / 320 GB/s ≈ 10 ms/проход). Сам-аудит-урок (rule 11): причину без замера не писать —
  v7 и опроверг.
- **t_z_matmul_gpu = 8.4 ms** (v7 c sync; v6 без sync = 0.0 — здесь async-артефакт РЕАЛЬНЫЙ:
  чистый GPU-matmul без внутреннего sync). Оценка 1–2 ms была занижена в ~4×.
- **t_metric64_gpu = 17.2 ms** (vs 486 ms на Kaggle 2vCPU — **28×**)
- **t_d2h = 61 ms** (63.6 MB → 1.0 GB/s)
- t_fwd_cpu2t = 0.703 s; t_model_load_gpu = 4.1 s; **vram_peak = 3.54 GB** из 14.56 — запас 4×.
- GDN-fallback подтверждён логом: «chunk_gated_delta_rule falling back to reference PyTorch
  implementation… much slower» (и causal_conv1d).

Варианты (512 доков; ВСЕ — замеры v6/v7, не оценки):
  (a) CPU только (Kaggle 2vCPU): 13×0.703 + 16×0.43* + 15×0.486 ≈ 9.1+6.9+7.3 ≈ **23 s/док**
      ⇒ **~3.2 h, одна сессия** (SESSION_BUDGET ~11 h). (*0.43 = локальный 2t-матмульти 0.270×1.6,
      коэффициент из metric-замера — единственная оценка в этой таблице.)
  (b) HYBRID (fwd+матмульти на T4, D2H z, fp64-метрики на 2vCPU):
      13×0.058 + 16×0.0084 + 16×0.061 + 15×0.486 ≈ 0.75+0.13+0.98+7.3 ≈ **9.2 s/док ⇒ ~1.3 h**.
  (c) FULL GPU (всё на T4, без D2H): 13×0.058 + 16×0.0084 + 15×0.0172
      ≈ 0.75+0.13+0.26 ≈ **1.1 s/док ⇒ ~10–15 мин** (+ load 4 s + IO).
  ⇒ Разрыв (a) vs (c) ≈ 15× (CPU-часть оказалась быстрой — черновик «30–50×» неверен).
  (c) выигрывает ~3 h; (a) — без смены машины (r4-ядро собрано, machine_sha 47801d2a);
  (b)/(c) = TZ-ревизия + ревью + пре-рег (rule 10).

## 4. Побочные находки (важнее GPU-вопроса)
1. **r3 «COMPLETE» Kaggle-ран никогда не исполнял analyze**: ядро упало за 5 s —
   `TypeError: zeros() received an invalid combination of arguments - got (int, int, int, dtype=str)`
   (манифест хранит 'torch.float16' строкой; Kaggle-torch 2.x не принимает str-dtype; локально
   путь не исполнялся — store брался mmap'ом). Лог: /tmp/ksb5_r3/prism-e16s-sb5-restore.log:
   `SB5_SESSION_RC=1 t=5s` + `SB5_KAGGLE_SESSION_DONE` (маркер есть, RC=1 — маркер обёртки,
   не успеха). Фикс в актуальном коде (_get_dtype, line 127–133, docstring зафиксировал
   «ловился только на ядре»); r4-ядро собрано с ним (machine_sha 47801d2a = sha256 текущего
   e16s_sb5.py — перепроверено 06.12).
2. Kaggle-T4 факт (canary v2–v4): `GPU=Tesla T4 vram=14.56, torch=2.11.0+cu130, tf=5.20.2`.
   Модель с Kaggle ещё НЕ грузилась (crash v2–v4 был в find_ds до загрузки) — canary v5 дойдёт
   до загрузки и форвардов.
3. Датасет prism-e16s-sb5 монтируется: /kaggle/input/datasets/voroninmichael/prism-e16s-sb5
   (40 файлов в корне + model_small/ ПАПКОЙ вместо model_small.tar) — canary v5 это обрабатывает.

## 5. Что дальше
- canary v7 COMPLETE: точные GPU-замеры в §3 (t_fwd_gpu=0.058 s, t_z_matmul_gpu=8.4 ms).
- Решение (твой выбор, не единоличничаю): (a) CPU r4 сейчас (~3.2h, одна сессия, машина уже
  зарегистрирована, machine_sha 47801d2a); (b) hybrid r5-машина (~1.3h);
  (c) full-GPU r5-машина (~10–15 мин). Любой из (b)/(c) = TZ-ревизия + ревью + пре-рег (rule 10).
- Инцидент 06.12: запуск локального LLM-ревью (Qwen4 36GB) на машине с 3 GB available
  обрушил машину (OOM-перезагрузка). Предложение в AGENTS.md: гейт памяти распространить на
  локальные LLM-инференсы (avail ≥ 2× модель или не запускать) — на твоё решение.
- /tmp стёрт перезагрузкой: canary-пуш-директория восстановлена pull-ом с Kaggle (v6 → v7),
  логи v6 сохранены в /tmp/t4c6 (указатель: отчёт §3 + disposition).
