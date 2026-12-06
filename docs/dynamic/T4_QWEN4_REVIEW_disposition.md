# Диспозиция: Qwen4-ревью T4_SB5_cost_probes.md (06.12)

Ревьюер: локальный Qwen4 (Qwen4-35B-A3B UD-Q4, llama-server :8088, SYCL/iGPU, temperature=0).
Механика: промпт-файлы (docs/dynamic/prompt_REVIEW_QWEN4_T4{,_PASS2}.md), драйвер
/tmp/qwen4_review_driver{,_pass2}.py, маркеры REVIEW_QWEN4_DONE (модель) + DRIVER_DONE (транспорт).
- Проход 1: 00:01–01:45 (104 мин), finish=length (8000 tok) — ОБРУБАН на C4, маркер модели НЕТ
  (зафиксировано в файле как WARNING, не подделано). Покрыл C1–C4.
- Проход 2: 01:52–03:18 (86 мин), finish=length (6000 tok), маркер ЕСТЬ — полный ответ C5–C14 +
  разделы + VERDICT. Модель повторила полный ответ 3 раза в пределах бюджета (повторения
  дословные; первый экземпляр канонический).

## Вердикты ревьюера (C1–C14)
| C | Пройд | Вердикт | Моя независимая проверка |
|---|---|---|---|
| C1 (13 форвардов) | 1 | CONFIRMED | ✓ пересчёт по коду (1+3×4) |
| C2 (16 матмультов) | 1 | CONFIRMED | ✓ (13 z + 1 z_F + 2 ref ≤64 строк) |
| C3 (12 метрик) | 1 | **CONTRADICTED — 15** | ✓ 3 call-sites: base×3 + arms×9 + oracle×3 = 15 |
| C4 (GDN-векторизация) | 1 | **мотив опровергнут** | ✓ цикл range(1,64) = element-wise (clone+mul+sum), не матмульты |
| C5 (5 device-mismatch) | 2 | CONFIRMED | ✓ сверено с кодом (_mk_hook/_mk_oracle/_run_fwd/ref/z_F) |
| C6 (fp64-инвариантность) | 2 | CONFIRMED (+оценка: 1e-15 — теория, не замер) | ✓ |
| C7 (замеры + сборка 27) | 2 | PARTIAL (сборка ≈28 при 15 метриках) | ✓ 19.5+4.32+3.9=27.72 |
| C8 (2vCPU 10–15 ч) | 2 | PARTIAL (экстраполяция, не замер) | ✓ 512×70–110=10–15.6ч |
| C9 (T4-спеки) | 2 | CONFIRMED | ✓ 8.1 TFLOPS / GDDR6 320 / PCIe3 / no-bf16 |
| C10 (T4-оценки) | 2 | PARTIAL (чистый compute форварда 0.03–0.06 s, overhead не оговорён) | ✓ 1.0e11/8.1e12 |
| C11 (варианты a/b/c) | 2 | PARTIAL (hybrid 10.05–10.92 s, не 9.5) | ✓ 6.5+0.02+0.05+4.35=10.92 |
| C12 (r3 crash) | 2 | CONFIRMED | ✓ лог дословно |
| C13 (canary v2–v4) | 2 | CONFIRMED | ✓ лог + код canary (find_ds до from_pretrained) |
| C14 (machine_sha) | 2 | CONFIRMED | ✓ sha256sum перепроверен |

**VERDICT ревьюера: REVISE** (направление верное, поправки к числам/формулировкам).

## Применено в отчёте (T4_SB5_cost_probes.md, ревизия r2)
1. Метрики 12 → **15** (§1; сборка §2: 19.5+4.3+3.9 ≈ **28 s/док**; hybrid §3: 15×0.29 → **10.9 s/док ≈ 1.6 h**).
2. C4: «1152 small-матмультов» → «≈18×63×5 ≈ 5.7k мелких kernel-launch (element-wise)» (§1).
3. C10: чистый compute форварда (0.03–0.06 s) и overhead разделены явно (§3).
4. Все числовые варианты (b)/(c) и 2vCPU-оценка помечены «ОЦЕНКА до canary, не замер» (§2–3).
5. 1e-15 fp64-инвариантность помечена теоретической границей (§3).

## Отклонено
- «Files: /home/voronin_michael/e16/...» в выводе ревью — галлюцинированный путь
  (реальный: /home/survivor/work/prism/...); на вердикты не влияет.

## Само-аудит самого ревью (п.8 AGENTS: ревью = файл на диске)
- Файлы на диске: T4_SB5_REVIEW_QWEN4.md (pass 1, 21.5K, sha-контроль ниже),
  T4_SB5_REVIEW_QWEN4_PASS2.md (pass 2, 16.9K).
- Маркеры: pass 1 — REVIEW_QWEN4_DONE НЕТ (честно зафиксировано как WARNING в файле),
  DRIVER_DONE есть; pass 2 — оба есть.
- Повторение ответа 3 раза в pass 2 — артефакт генерации (finish=length), не 3 независимых
  мнения; канонический — первый экземпляр.

## Canary-история (T4-замеры)
| v | исход | что выявлено |
|---|---|---|
| v1–v4 | ERROR | find_ds-баги (tar vs папка); T4/torch/tf подтверждены, датасет монтируется |
| v5 | ERROR | **NameError: name 'T' is not defined** — T/D/n/V не были заданы в ячейке (локальный
  py_compile не ловит NameError; модель была загружена и rebuilt до краха) |
| v6 | **COMPLETE** | Замеры: t_metric64_gpu=17.9ms, t_metric64_cpu2t=462ms, t_d2h=54ms, t_fwd_cpu2t=693ms,
  vram_peak=3.54GB, t_model_load=4.3s. **НО t_fwd_gpu=0.055/t_z_matmul_gpu=0.0 — async-артефакт**
  (CUDA-enqueue без sync; само-аудит: 3.3e10 FLOP за <50µs невозможно) |
| v7 | в очереди | timeit с torch.cuda.synchronize() — точные t_fwd_gpu/t_z_matmul_gpu |

Лог v6: /tmp/t4c6/prism-sb5-t4canary.log (маркер T4CANARY_DONE, JSON с замерами);
в /tmp после перезагрузки (06.12 OOM-инцидент) не сохранится — JSON дублирован в отчёте §3.

## Инцидент 06.12: OOM-перезагрузка машины
Локальный Qwen4-ревью (llama-server, модель 36 GB) запущен при available=3 GB (из 62 GB)
— машина упала (uptime 7 min после; dmesg/OOM-журнал стёрт). Урок: гейт памяти перед лончем
(run_one.sh avail ≥ 10G) распространить на любые локальные LLM-инференсы: avail ≥ 2×размер
модели ИЛИ не запускать. Предложено в AGENTS.md (на решение пользователя).

## Статус
Замечания закрыты (REVISE → r2 отчёта). Т4-замеры получены (v6) + точные fwd/matmul (v7 в очереди).
Дальше — решение по стратегии (a/b/c) в отчёте §5.
