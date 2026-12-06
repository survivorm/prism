# T4-GPU вопрос по SB5: что можно перенести и сколько это даёт (замеры 06.12)

Статус: ДАННЫЕ ЧАСТИЧНЫЕ — CPU-разложение замерено локально (чистый замер, min-of-5 + warmup);
T4-замеры ждут canary v5 (prism-sb5-t4canary, в очереди >7ч). v1–v4 — NO_DATASET-баги canary,
не машины; v2–v4 доказали: T4 + torch 2.11.0+cu130 + transformers 5.20.2 работают, датасет монтируется.
Внешнее ревью: Qwen4-локал (2 прохода) — VERDICT: REVISE; все замечания обработаны в этой ревизии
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

## 2. CPU-разложение t/док (локально, 12-core, n=60/doc, V=248320)
Чистый замер 06.12 (min-of-5 + warmup, load записан; предыдущие 1.85/1.47 s/оп — шумные
single-shot под load 30 — 7×-аутляйр 12.74 s на той же операции зафиксирован и отвергнут):
| операция | 1t | 2t | 6t |
|---|---|---|---|
| metric fp64 [60,248320] | 0.469 s | 0.290 s | 0.255 s |
| matmul fp32 [60,1024]@[1024,248320] | 0.401 s | 0.270 s | 0.268 s |

(loadavg 1-мин на момент замеров: 12–13; min-of-5 + warmup)

t_fwd локально: t_1doc=1.50 s (preflight e16s_sb3a_layers_r1.log, 12t).
Сборка: 13×1.5 + 16×0.27 + 15×0.26 ≈ **19.5 + 4.3 + 3.9 ≈ 28 s/док** (локально, 6t).
Kaggle 2vCPU (ОЦЕНКА-экстраполяция, не замер — Qwen4-ревью C8): метрики/матмульты ~×1.1–1.7
(1t→2t: 0.47→0.29, 0.40→0.27 — насыщение), форвард ×~3–5 (12t→2t) ⇒ ~70–110 s/док ⇒
**512 доков ≈ 10–15 ч** (2 сессии по ~11h, SESSION_BUDGET+resume на месте).

## 3. Что даёт GPU (оценки до canary; canary меряет факт)
- T4 (TU104): **8.1 TFLOPS FP32** (16 TFLOPS FP16-tensor; bf16-tensor НЕТ — Turing),
  **16 GB GDDR6 @ 320 GB/s** (НЕ HBM2), PCIe 3.0 x16 (~16 GB/s). [В черновике были числа A100.]
- Форвард 0.8B × 64 токена ≈ 1.0e11 FLOP: чистый compute 8.1T×(0.25–0.5) ≈ 0.03–0.06 s;
  РЕАЛИСТИЧНО 0.3–0.7 s за счёт overhead (≈5.7k мелких kernel-launch из GDN + мелкие опсы)
  (Qwen4-ревью C10: чистый compute ≠ итоговое время, overhead — оговорён явно).
- z-матмульти: 3.0e9 FLOP ⇒ чистый ~0.4 ms; с overhead **~1–2 ms** штучно.
- D2H: z = 60×248320×4B ≈ 59.6 MB × 13 ≈ 775 MB/док ⇒ **~50 ms** (PCIe).
- fp64-метрика НА T4: data-movement ~1.2 GB/метрика / 320 GB/s ≈ 4 ms + fp64-ALU
  (0.25 TFLOPS, ~6e8 ops) ≈ 2.4 ms ⇒ **~6–10 ms** (против ~0.3 s на 2-vCPU CPU — ~40×).
  (1e-15 device-инвариантность fp64 — теоретическая граница, не замер — Qwen4-ревью C6.)
- Варианты (512 доков; ВСЕ — ОЦЕНКИ до canary, not замеры):
  (a) CPU только (Kaggle 2vCPU): ~10–15 h (2 сессии).
  (b) HYBRID (форварды+матмульты на T4, fp64-метрики на 2-vCPU):
      13×0.5 + 0.02 + 0.05 + 15×0.29 ≈ **10.9 s/док** ⇒ **~1.6 h** (ускорение ~6–9×).
  (c) FULL GPU (всё на T4): 13×0.5 + 0.02 + 0.1 ≈ **6.7 s/док** ⇒ **~1 h** (ускорение ~10–15×).
  ⇒ При T4-скоростях (b) и (c) близки; (c) проще по коду (все тензоры на DEV, один D2H не нужен),
  (b) даёт независимую fp64-проверку чисел на CPU. Сигнал 0.015–0.024 vs floor 0.045 —
  fp64-device-инвариантность 1e-15 заведомо безопасна.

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
- canary v5: t_fwd_gpu, t_fwd_cpu2t, t_z_matmul_gpu, t_metric64_gpu, t_metric64_cpu2t, t_d2h
  ⇒ таблица (b)/(c) становится замера, не оценки.
- Решение (твой выбор, не единоличничаю): (a) CPU r4 сейчас; (b) hybrid r5-машина;
  (c) full-GPU r5-машина. Любой из (b)/(c) = TZ-ревизия + ревью + пре-рег (смена машины).
