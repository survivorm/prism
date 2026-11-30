# STRAYED Kaggle-волна: статус на 2026-11-30

Очередь ранбука: **B2 → B3 → B6 → K1** (бюджет ≤20 ч суммарно, ТЗ §8).
Статус-таблица «Бюджет Kaggle-волн» в `docs/strayed_experiments.md` — заполняет
заказчик (воркер сообщает часы из лога).

## Статус

| # | волна | slug | слот | статус | заметки |
|---|---|---|---|---|---|
| 1 | B2 (E-3 xmodel, 4B→0.8B bridge) | `voroninmichael/prism-exp3-xmodel-tpu` | TPU v5 | v1 pushed 2026-11-30, QUEUED | TZ v1.2 PASS (0M/2m/1n, r5); смоук PASS (31 пар, cross-check 1.7e-4); якорь 57.14 |
| 2 | B3 (E-8 full-rank слой-свип) | (пуш после B2) | TPU v5 | готово | TZ v1.1 PASS (0M/2m/3n; MINOR-1..3 в TZ, timing-stage в ядре); смоук PASS; ядро в git (1abc44e) |
| 3 | B6 (E-19 re-run продюсера) | — | TPU v5 | **БЛОКЕР: решение заказчика** | меморандум `docs/dynamic/B6_DECISION_MEMO.md`: A (re-run 72a50df, рекомендация) / B (fix v7 dose-sweep) / C (VOID) |
| 4 | K1 (E-39m per-carrier GPTQ) | `voroninmichael/prism-exp39m-per-carrier-gptq-calibration` | **T4 GPU** | v3 pushed 2026-11-30, RUNNING | TZ v1.0 **PASS** (0M/1m: metadata — закрыто); v1 ERROR `No module named 'prism.spectral'` (v9-fix sys.path был только в kernel-cell, не в канон-исходнике — исправлено в репо); v2 ERROR SystemExit:2 (хвостовой `__main__`-блок extra-local exp39m в notebook парсил argv IPython-кернела — build_kernel: strip_main_block теперь для extra_local, фикс в db7699e) |

## Отклонение от ранбука (зафиксировано, на решение заказчика)

Ранбук: «1 kernel за раз». Факт: K1 (T4) запущен ПАРАЛЛЕЛЬНО с B2 (TPU) — разные
Kaggle-слоты/квоты (T4 GPU и TPU v5), ресурсных конфликтов нет; прецедент параллельных
T4+TPU есть (E-39m на T4 в период TPU-волны). Если заказчик требует строгой последовательности —
K1 отменяется (квота T4 потеряна, ~1.5 ч) и перезапускается после B2/B3/B6.

## Часы (из логов, для заказчика)

- B2: пока 0 (QUEUED).
- K1: старт 2026-11-30, ETA 1–1.5 ч (TZ §5).

## Следующие шаги

1. B2 COMPLETE/ERROR → лог в git, артефакт → results/, sanity (якорь 57.14, cross-check),
   часы → отчёт; затем пуш B3.
2. B6 — ждать решение A/B/C (меморандум выше).
3. K1 COMPLETE → лог + артефакт, sanity (якоря κ'), вердикт по пре-рег §1, часы → отчёт.
4. B2/B3-артефакт-ревью (внешние) после полёта.

WAVE_STATUS_DONE
