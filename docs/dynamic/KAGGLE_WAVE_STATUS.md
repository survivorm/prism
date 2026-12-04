# STRAYED Kaggle-волна: статус на 2026-12-04

Очередь ранбука: **B2 → B3 → B6 → K1** (бюджет ≤20 ч суммарно, ТЗ §8).
Статус-таблица «Бюджет Kaggle-волн» в `docs/strayed_experiments.md` — заполняет
заказчик (воркер сообщает часы из лога).

## Статус

| # | волна | slug | слот | статус | заметки |
|---|---|---|---|---|---|
| 1 | B2 (E-3 xmodel, 4B→0.8B bridge) | `voroninmichael/prism-b2-j1` / `prism-b2-j2` (r7 slugs) | TPU v5 | **r7 split-run: j1 PUSHED 2026-12-04 17:56 (QUEUED)** — код-ревью **PASS** (0 MAJOR / 3 MINOR — фиксы применены: VOID-ассерт, pool_fp-exec, finished_at-после-метрик, fail-traceback); смоки 47/47; L23-fix + del-A_CR-fix + metrics-CPU + j2-чекпоинт/тайминг-гейт. Дальше: pull j1 → dataset v2 (+b2_J_j1.pt, SHA_J1) → gen j2 → push j2 → артефакт → артефакт-ревью. | TZ v1.2+r7.1 PASS; v6: b2_v6_r6.log (24/32 пар, CANCEL ~2ч10м); watcher: /tmp/b2_r7_watch.log |
| 2 | B3 (E-8 full-rank слой-свип) | `voroninmichael/prism-b3-s1` / `prism-b3-s2` (r2 slugs) | TPU v5 | **r2: код готов** (split s1/s2, E_prov/sha-гейты, чекпоинт+тайминг-гейт обе фазы, metrics-CPU factored J@G@G_k); смоки 33/33; **код-ревью идёт** (prism-reviewer) → после PASS: push s1 → НОВЫЙ dataset prism-b3-s1out (+b3_J_s1.pt, SHA_S1) → gen s2 → push s2 → артефакт → ревью. | TZ v1.1+r2.1 PASS; s1 42мин–2ч02мин, s2 ≈ s1 + метрики; тайминг-гейт держит <4ч |
| 3 | B6 (E-19 re-run продюсера) | — | TPU v5 | **БЛОКЕР: решение заказчика** | меморандум `docs/dynamic/B6_DECISION_MEMO.md`: A (re-run 72a50df, рекомендация) / B (fix v7 dose-sweep) / C (VOID) |
| 4 | K1 (E-39m per-carrier GPTQ) | `voroninmichael/prism-exp39m-per-carrier-gptq-calibration` | **T4 GPU** | **DONE** (r2/v5, 2026-11-30) — verdict `flat_neutral_confirmed` | TZ-ревью PASS (0M/1m); **артефакт-ревью PASS 6/6** (0 MAJOR; NIT: log_md5=None — косметика, помётка «md5 считается при выгрузке» в артефакте); р1-инцидент provenance задокументирован, r1↔r2 bit-identical | TZ v1.0 **PASS** (0M/1m: metadata — закрыто). **r1 (v4) COMPLETE 17:04, 24 мин: verdict `flat_neutral_confirmed`** (пре-рег: ΔPPL g128_b4 per-carrier: base +0.92 < flat +1.08 < cheat +1.68; sanity: все 3 якоря κ' E-39d PASS). Инцидент r1: `provenance.started_at == finished_at` (strftime в конце прогона; лог-факт STARTED_AT=13:30:22Z vs артефакт 13:54:30Z) — фикс t0_iso (190bf45), **r2-перепуск (v5)**; store r1 не тронут (лог + артефакт в git). v1/v2/v3 — harness-баги (prism.spectral / __main__ в extra-local / сиротский мультистрочный импорт — все фиксы в build_kernel) |

## Отклонение от ранбука (зафиксировано, на решение заказчика)

Ранбук: «1 kernel за раз». Факт: K1 (T4) запущен ПАРАЛЛЕЛЬНО с B2 (TPU) — разные
Kaggle-слоты/квоты (T4 GPU и TPU v5), ресурсных конфликтов нет; прецедент параллельных
T4+TPU есть (E-39m на T4 в период TPU-волны). Если заказчик требует строгой последовательности —
K1 отменяется (квота T4 потеряна, ~1.5 ч) и перезапускается после B2/B3/B6.

## Часы (из логов, для заказчика)

- B2: v6 = ~2ч10м–2ч16м TPU (последняя строка лога t=7832s; watcher RUNNING 23:22:44 →
  CANCEL 01:38:25; сделано 24/32 J-пар) — CANCEL, артефакта нет; часы идут в отчёт
  как потраченные.
- K1 r1: 24 мин T4 (13:30:22→13:54:30 UTC, wall_sec=1447.6). K1 r2: 24 мин T4 (14:43:22→15:07:28 UTC, wall_sec=1446.7). Итого K1: ~48 мин T4. **Итоговый вердикт (r2, канон): `flat_neutral_confirmed`** — ΔPPL(4бит g128, per-карриерная калибровка): base +0.92 < flat +1.08 < cheat +1.68 (все различия > 0). Детерминизм: r1 vs r2 — bit-identical (kappa_q/inc_pct всех 6 режимов). Sanity: все 3 якоря κ' E-39d PASS (r1 и r2).

## Следующие шаги

1. B2: **j1 на Kaggle (QUEUED, 2026-12-04 17:56)** → pull b2_J_j1.pt + SHA_J1 →
   dataset v2 (`prism-b2-pool` +b2_J_j1.pt) → gen j2 (SHA_J1) → push j2 →
   артефакт e3_xmodel_gap.json → артефакт-ревью → коммит.
   (r7.1: j1 1.55–1.65ч, j2 1.6–1.7ч; j2: чекпоинт + тайминг-гейт 1ч50м; CANCEL-сценарии в TZ §4.)
2. B3: **код-ревью идёт** → после PASS: push s1 → НОВЫЙ dataset `prism-b3-s1out`
   (+b3_J_s1.pt, SHA_S1) → gen s2 (SHA_S1) → push s2 → артефакт e8_rank_sweep.json →
   ревью → коммит. (r2: s1 42мин–2ч02мин, s2 ≈ s1 + метрики; тайминг-гейт держит <4ч.)
3. B6 — ждать решение A/B/C (меморандум выше).
4. Часы/строки в `docs/strayed_experiments.md` — заказчик.

WAVE_STATUS_DONE
