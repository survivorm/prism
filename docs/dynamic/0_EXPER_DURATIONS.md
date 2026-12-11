# Длительности экспериментов по логам

**Собрано: 2026-11-14; обновлено 2026-11-15. Источник: все `*.log` в репозитории (125 файлов на дату сбора; 126 после AT0_4_rebuild_r3 15:06 14.11; 130 на дату 15.11 04:00: +AT0_4_rebuild_r4/r5, +AT0_2b_run.log, +store/runlog_r5_pre_rerun.log — md5-дубль AT0_1_run.log).**
Коды носителя: **GPU T4** — Kaggle-кернелы (JSON-логи с `time` = секунды от старта кернела; в логах exp17: `GPU: Tesla T4`, e64: `dev cuda`); **iGPU** — SYCL Iris Xe (e93); **CPU** — локальные прогоны.
Продолжительность Kaggle-прогона = время последней строки лога (+несколько секунд на финал).

## 1. Длительность прогонов (от самых долгих)

| # | Эксперимент | Длительность | Носитель | Лог |
|---|---|---|---|---|
| 1 | **E-45** damage_vs_structure | ≥ 6 ч 18 м (старт до 23:00:41, конец 03:19) | CPU | logs/queue_round.log |
| 2 | **E-17** LoRA-distill (2 направления × 9 layer-pairs) | 8 ч 51 м (531 мин) | GPU T4 | prism-exp17-lora-distill.log |
| 3 | **E-16.4.3-v23** single-pair FD-check | 5 ч 33 м (333 мин) | GPU T4 | prism-exp16-4-3-v23-single-pair-fd-check.log |
| 4 | **E-32r3** layer-profile | 5 ч 22 м (322 мин) | GPU T4 | prism-exp32r3-layer-profile.log |
| 5 | **E-50v3** loop-curvature | 3 ч 24 м (204 мин, `DONE 12192.1s`) | GPU T4 | logs/e50v3_out/prism-exp50v3-loop-curvature-qwen.log |
| 6 | **E-52k** scale-curve real-PTQ | 2 ч 35 м (155 мин; голова лога обрезана Kaggle) | GPU T4 | logs/e52k_v7/prism-exp52k-scale-curve-real-ptq.log |
| 7 | **E-27** noise-floor | 2 ч 19 м (139 мин) | GPU T4 | kaggle_kernel/kernel-exp27/out/prism-exp27-noise-floor.log |
| 8 | **E-27** noise-floor (авто-чейн, v9) | 2 ч 17 м (127 мин) | GPU T4 | _auto_chain/exp27_v9/prism-exp27-noise-floor.log |
| 9 | **E-27b** dense-profile | 2 ч 04 м (124 мин) | GPU T4 | kaggle_kernel/prism-exp27b-dense-profile.log |
| 10 | **E-45b** leaf-table (очередь 04:18→06:00) | 1 ч 42 м (102 мин) | CPU | logs/queue_round.log |
| 11 | **E-32r2** hessian (`total 6142s`) | 1 ч 42 м (102 мин) | CPU | logs/exp32r2_hessian.log |
| 12 | **E-39m** flat-carrier vs PTQ (0.8B, L23, 4/3 бит g128) | 1 ч 29 м (89 мин; train 3197s + quant 1837s) | GPU T4 | logs/exp39m/run.log |
| 13 | **E-16** readout-pull | 1 ч 17 м (77 мин; `[OK] 4360s`) | GPU T4 | prism-readout-pull.log |
| 14 | **E-16** stage0-targets | 59 мин (`Total time: 3318s = 55.3 мин`) | GPU T4 | prism-exp16-stage0-targets.log (+2 байт-копии) |
| 15 | **E-4** k-sensitivity | 50 мин | GPU T4 | prism-exp4-k-sensitivity.log |
| 16 | **E-19** destruction-tpu | 45 мин | GPU T4 | kaggle_kernel/kernel-exp19-tpu/prism-exp19-destruction-tpu.log |
| 17 | **E-18** logit-kd | 42 мин | GPU T4 | prism-exp18-logit-kd.log |
| 18 | **E-45c** gauge-null (очередь 03:19→04:18) | 59 мин | CPU | logs/queue_round.log |
| 19 | **E-11c** defrag-bridge | 29 мин | GPU T4 | prism-exp11c-defrag-bridge.log |
| 20 | **E-64** tpu_v8 (P0–P5) | 27 мин | GPU T4 | logs/e64/tpu_v8/prism-e64-gpu.log |
| 21 | **E-19** destruction (ранний прогон) | 23 мин | GPU T4 | prism-exp19-destruction-tpu.log |
| 22 | **E-16** stage0-targets (короткий прогон) | 21 мин | GPU T4 | logs/prism-exp16-stage0-targets_short.log |
| 23 | **E-10b** gauge-bridge | 18 мин | GPU T4 | prism-exp10b-gauge-bridge.log |
| 24 | **E-0.1** coherence | 17 мин | GPU T4 | prism-exp01-coherence.log (+1 байт-копия) |
| 25 | **E-18** logit-kd-tpu | 16 мин | GPU T4 | kaggle_kernel/prism-exp18-logit-kd-tpu.log |
| 26 | **AT16** ceiling (ceil4) | 13 мин | GPU T4 | logs/ceil4_out/prism-at16-ceiling.log |
| 27 | **AT16** ceiling (ceil_out) | 11 мин | GPU T4 | logs/ceil_out/prism-at16-ceiling.log |
| 28 | **E-16** greedy-proto | 7 мин | GPU T4 | logs/proto_out/prism-greedy-proto.log |
| 29 | **R-leaf** random | 6 мин | GPU T4 | logs/rleaf_out/prism-r-leaf-random.log |
| 30 | **AT16** ceiling (ceil3) | 6 мин | GPU T4 | logs/ceil3_out/prism-at16-ceiling.log |
| 31 | **E-32r3.1** tail-recompute | 6 мин | GPU T4 | kaggle_kernel/kernel-exp32r3/output_v7/prism-exp32r31-tail-recompute.log |
| 32 | **E-64** b4-temperature-pool | 6 мин | GPU T4 | logs/e64/kag_out/prism-b4-temperature-pool.log |
| 33 | **E-2** heatmap | 5 мин | GPU T4 | prism-exp2-heatmap.log |
| 34 | **E-27b** (ранний прогон) | 5 мин (289 s) | GPU T4 | prismexp27b.log |
| 35 | **E-6** l18-snr | 5 мин | GPU T4 | prism-exp6-l18-snr.log |
| 36 | **E-19** destruction (короткий) | 4 мин | GPU T4 | prism-exp19-destruction.log |
| 37 | **E-38d** holonomy-spectrum | 3 мин | GPU T4 | prism-exp38d-holonomy-spectrum.log |
| 38 | **E-16** readout-pull-tpu | 2 мин | GPU T4 | prism-exp16-readout-pull-tpu.log |
| 39 | **E-64** gpu (old) | 2 мин | GPU T4 | logs/e64gpu_out_old/prism-e64-gpu.log |
| 40 | **readout-pull-tpu** | 2 мин | GPU T4 | prism-readout-pull-tpu.log |
| 41 | **E-17** 2nd-order-canary-tpu | 2 мин | GPU T4 | kaggle_kernel/kernel-exp17-2nd-canary/out/… |
| 42 | **LFM3** textgen | 1 мин | GPU T4 | logs/lfm3gen_out/prism-lfm3-textgen.log |
| 43 | **probe-input** | <1 мин | GPU T4 | logs/probe_out/prism-probe-input.log |
| 44 | **E-46** лист как носитель (очередь) | 8 с | CPU | logs/queue_round.log |
| 45 | **E-45c** пере-прогон после правки (05:15→05:35) | 20 мин | CPU | logs/tail_round.log |
| 46 | **E-93** SYCL bench (Iris Xe): pp512 280–307 tok/s, tg64 6.2–11.3 tok/s | bench, единого тайма нет | iGPU | results/e93/sycl/bench_all.txt |

## 2. Разбивка по этапам (самые долгие прогоны)

### E-17 LoRA-distill — 8 ч 51 м, GPU T4
18 layer-pairs (late_to_early + early_to_late: 31_23 … 0_0). На pair: **J refresh** (1024 строк Якобиана: 0.7 s для 31_23 → **1470–1644 s при OOM-fallback** на глубоких слоях — самая долгая одиночная операция) + **100 bridge-steps** (1–6 s/step).
Самые долгие pair'ы: **0_0 — 3421 s и 3409 s, 4_3 — 3221 s и 3229 s** (вместе ≈ 42% всего времени). J-refresh с OOM-fallback: 6 × ~1500–1640 s ≈ 29%.
Операции: `J_norm 1024/1024` (1.4k/s на 31_23, 12/s на 24_18), `step k/100: bridge=…, kl=…`, `Layer X done in Ns`.

### E-16.4.3-v23 — 5 ч 33 м, GPU T4
2 раунда **Layer 4_3** (9797 s + 9903 s). Внутри раунда: **smoke_j — 630–638 s** (самый длинный gap), **J refresh matrix-free — 247 s**, **step 1 — 247 s**, шаги 2–300 по ~3 s, **7 eval'ов по ~244 s** (каждые 50 steps), ckpt + финальный eval по 243 s.

### E-32r3 layer-profile — 5 ч 22 м, GPU T4
Равномерная сетка клеток **L{6,18,19,22,23} × T=128 × (домен, i)**: каждая клетка **~98–103 s** (~193 клеток, суммарно ≈ 19300 s). Доминирующего этапа нет — время = число клеток × ~100 s (J/транспорт на клетку).

### E-50v3 loop-curvature — 3 ч 24 м, GPU T4
Цикл по документам: `wiki_0 done` … `math_13 done`, **каждый док ~193–199 s**, 62 дока (`DONE 12192.1s`). Этап = полный проход по документу (loop-curvature на всех слоях).

### E-52k scale-curve real-PTQ — 2 ч 35 м, GPU T4
Голова лога обрезана (первая видимая строка — 8205 s). По таймингам хвоста: **PTQ-свип** (начало, ≈ 0–2648 s ≈ 44 мин — не записан в уцелевшем логе) → **chat-луп s0…s15** (внутренний таймер `[5574s]`, старт ~2648 s → **~94 мин — самый долгий видимый этап**) → `saved. total 5610s` → **q9_int8 FAILED** («No space left on device», 42 s) → **экспорт ноутбука: 661 s** (запись 246 МБ `__notebook__.ipynb`).

### E-27 noise-floor — 2 ч 19 м (и 2 ч 17 м в авто-чейне), GPU T4
**3264 J-строки** (17 на клетку) по клеткам (домен × seed × L6/L23): math/code/chat s0–s7, **~100 s на клетку** (gap-паттерн `17 J done (k/3264)`). Финал: `J-cache checkpoint saved`.

### E-27b dense-profile — 2 ч 04 м, GPU T4
**6 слоёв × 4096 J-строк**: L6 — 31.5 мин, L12 — +25 мин (56.6), L18 — +18 мин (74.7), L19 — +17.5 мин (92.2), L22 — +13.7 мин (105.9), L23 — +13 мин (118.9). Блок 512 J-строк ≈ 237 s. Плюс `Forward cache: 32 forwards` (229 s). Самый долгий единый этап — **L6 (31.5 мин)**.

### E-39m flat-carrier vs PTQ — 1 ч 29 м, GPU T4
Две фазы (пин в ref-exp): **train — 3197 s (53 мин)**: обучение суррогата под PTQ-носитель; **quant — 1837 s (31 мин)**: GPTQ 4/3 бит g128 + floor-метрики (`base/cheat/floor_pearson/floor_pairwise`, ~200 s на конфигурацию g128_b3/b4). Остаток — setup/модель.

### E-16 readout-pull — 1 ч 17 м, GPU T4
**Dose-sweep ‖ΔW‖**: 1219 eval-шагов (`[eval] step k: dose ‖ΔW‖=…, bridge=…, KL=…`) на ~4285 s → **~3.5 s/step**, это весь прогон (`[OK] exp16_readout_pull 4360s`). Setup (модели + pair 31_23, K=256) — первые 5 минут.

### E-16 stage0-targets — 59 мин, GPU T4
**7 pair'ов**: на каждый **J_L (слой 0 или 4) ~112–131 s** + **transport ~115 s** (4 сэмпла × 2 слоя). `Total time: 3318s (55.3 min)`.

### E-4 k-sensitivity — 50 мин, GPU T4
K-sweep: K=4 125 s, K=8 139 s, K=16 170 s, K=32 232 s, K=64 598 s, **K=128 598 s, K=256 — 1090 s (самый долгий этап)**. 6 layer-pairs (4B→0.8B), K=256 = пересчёт по полной матрице.

### E-19 destruction-tpu — 45 мин, GPU T4
5 сценариев разрушения + baseline: **a_random 488 s, b_target_1x 444 s, c_target_10x 453 s, d_gauge 443 s, e_differential 475 s** — каждый ≈ 7.5 мин (применение ΔW/ΔJ + оценка bridge/KL + верификация по шагам).

### E-18 logit-kd — 42 мин, GPU T4
8 дистилляций (по убыванию bridge): каждая **100 steps** + **оценка bridge/KL: 95–375 s** (самый долгий tail — 375 s у последнего, самого сложного). ~3.5–4.5 мин на дистилляцию.

### E-45 damage_vs_structure — ≥ 6 ч 18 м, CPU
Самый долгий локальный прогон. Лог очереди фиксирует только границы (`23:00:41 ждём` → `03:19:06 завершён`); **разбивки по этапам в логе нет** (собственный лог прогона не сохранён — только chain_e45b.log 10 мин и chain_e46.log 8 мин).

## 3. Прогоны, где в логе нет данных о длительности

| Эксперимент | Носитель | Лог |
|---|---|---|
| AT0_1 (T0.1, 199 сидов) | CPU | logs/AT0/AT0_1_run.log |
| AT0_2 (T0.2 FULL, thr=6) | CPU | logs/AT0/AT0_2_run.log |
| AT0_3 (T0.3, disk-only) | CPU | logs/AT0/AT0_3_run.log |
| AT0_4 (T0.4, CPU-форварды) | CPU | logs/AT0/AT0_4_run.log (+ AT0_4_rebuild.log) |
| AT0_5 (smoke=False) | CPU | logs/at0_5_run.log (старт 03:40:19, тайма нет) |
| E-39a v2…v11 (10 прогонов) | CPU | logs/archive/exp39a_v*.log |
| E-37r run/agg | CPU | logs/exp37r_run.log |
| E-38e true_J L23 | CPU | logs/E38e_true_J_L23.log |
| E-39d head-route-probe | CPU | logs/E39d_head_route_probe.log |
| E-35 preflight | CPU | logs/exp35_preflight.log |
| E-39 supp three objects | CPU | logs/exp39_supp_three_objects.log |
| E-51 lfm3 / qwen | CPU | logs/e51_lfm3.log, logs/e51_qwen.log |
| E-32 tail pilot | CPU | logs_e32tail_pilot.log (Triton → CPU fallback) |
| E-0.1 v6 (pinned-копия) | GPU T4 | logs/exp01_coherence_v6.pinned.log |
| E-32r2 smoke | CPU | logs/exp32r2_smoke.log |

## Примечания

1. **Kaggle `time`** — секунды от старта кернела; длительность = время последней строки (финиш — через пару секунд).
2. **e52k_v7**: Kaggle обрезал голову лога (первая строка — 8205 s); PTQ-свип (~44 мин) восстановлен по моменту старта chat-лупа (8258 s − 5610 s).
3. **Байт-идентичные копии** (учтены одной строкой): exp01 (корень + kaggle_kernel/kernel-exp01/out), exp16-stage0 (корень + 2 jacobian-cache-копии). Отдельные прогоны: exp27 ×2, exp16-stage0 короткий, exp19 ×3, exp18 ×2.
4. **E-45** — нижняя граница (старт был до 23:00:41).
5. Логи-статусы (`kaggle_daemon.log`, `_push_queue.log`, `auto_chain_tpu.log`, `box/`) — не эксперименты, в таблицу не включены.
6. AT0/E-39a/E-51 логи не пишут таймстампов — длительности в них извлечь нельзя (в таблице 3).
