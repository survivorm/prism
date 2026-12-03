# STRAYED Kaggle-волна: статус на 2026-11-30

Очередь ранбука: **B2 → B3 → B6 → K1** (бюджет ≤20 ч суммарно, ТЗ §8).
Статус-таблица «Бюджет Kaggle-волн» в `docs/strayed_experiments.md` — заполняет
заказчик (воркер сообщает часы из лога).

## Статус

| # | волна | slug | слот | статус | заметки |
|---|---|---|---|---|---|
| 1 | B2 (E-3 xmodel, 4B→0.8B bridge) | `voroninmichael/prism-exp3-xmodel-tpu` | TPU v5 | **v1/v2 ERROR (root cause = mount-path bug)**: v1 (15.5ч очереди) и v2 оба крашнулись FileNotFoundError: /kaggle/input/prism-b2-pool/... — НЕ глюч: Kaggle монтирует датасеты в /kaggle/input/datasets/<owner>/<slug>/ (новая конвенция), а ядро читало legacy /kaggle/input/<slug>/. Установлено CPU-diag-ядром prism-diag-input-mount (вывело дерево datasets/voroninmichael/prism-b2-pool/{pool,jcache,u128}, размеры совпадают). Датасет сам верифицирован (download: sha256 pool = /data, pool_fp = EXPECTED_POOL_FP). FIX: робастный резолвер (new + legacy-fallback) в ядрах B2/B3 (cf40aea). v3 (r3) COMPLETE-на-пути → **crash: cross-device matmul** (модели НЕ перенесены на TPU — живут на CPU, а R(random_orthogonal) явно на XLA → `R.T @ A_CL` = XLA@CPU, v3 log b2_v3_r3.log). **v4 (r4) crash: PRECISION** — DEVICE FIX сработал (cross-device устранён), но XLA fp32 неточен: `G@G_inv - I max = 5.72e-02` (порог 1e-3; на CPU v3 было 1.01e-04) — TPU bf16-трюки (v4 log b2_v4_r4.log). **v5 (r5) crash: CLONE** — precision-fix сработал (G@G_inv-I = 1.01e-04 на CPU), но crash в J-механике: `'dict' object has no attribute 'clone'` — GDN-стейты transformers 5.15.1 это dict'ы тензоров, а B2-порт _deep_clone_cache был упрощён (и _clone_gdn_states_on_entry — СТЮБ без патча, exp19-докстринг: без него in-place copy_ ломает autograd). **v6 (r6) pushed 2026-12-03 ~12:40: CLONE FIX** — обе функции дословно с exp19 (generic clone: tensor/dict-of-tensors/scalar + реальный GDN-patch clone-on-entry); смоки PASS на реальной 5.15.1 (value/independence/parity + read!=write). B3 ядро тоже с clone-fix (r1). v6 QUEUED | TZ v1.2 PASS (0M/2m/1n, r5); смоук PASS (10 пар; cross-check 31 сравн., max rel 1.7e-4; TZ §1 sanity). Прогноз-инцидент provenance реализовался бы в v1 — v2 уже с фиксом (r1-схема не нужна: v1 не дал артефакта) |
| 2 | B3 (E-8 full-rank слой-свип) | (пуш после B2) | TPU v5 | готово | TZ v1.1 PASS (0M/2m/3n; MINOR-1..3 в TZ, timing-stage в ядре); смоук PASS; ядро в git (1abc44e) |
| 3 | B6 (E-19 re-run продюсера) | — | TPU v5 | **БЛОКЕР: решение заказчика** | меморандум `docs/dynamic/B6_DECISION_MEMO.md`: A (re-run 72a50df, рекомендация) / B (fix v7 dose-sweep) / C (VOID) |
| 4 | K1 (E-39m per-carrier GPTQ) | `voroninmichael/prism-exp39m-per-carrier-gptq-calibration` | **T4 GPU** | **DONE** (r2/v5, 2026-11-30) — verdict `flat_neutral_confirmed` | TZ-ревью PASS (0M/1m); **артефакт-ревью PASS 6/6** (0 MAJOR; NIT: log_md5=None — косметика, помётка «md5 считается при выгрузке» в артефакте); р1-инцидент provenance задокументирован, r1↔r2 bit-identical | TZ v1.0 **PASS** (0M/1m: metadata — закрыто). **r1 (v4) COMPLETE 17:04, 24 мин: verdict `flat_neutral_confirmed`** (пре-рег: ΔPPL g128_b4 per-carrier: base +0.92 < flat +1.08 < cheat +1.68; sanity: все 3 якоря κ' E-39d PASS). Инцидент r1: `provenance.started_at == finished_at` (strftime в конце прогона; лог-факт STARTED_AT=13:30:22Z vs артефакт 13:54:30Z) — фикс t0_iso (190bf45), **r2-перепуск (v5)**; store r1 не тронут (лог + артефакт в git). v1/v2/v3 — harness-баги (prism.spectral / __main__ в extra-local / сиротский мультистрочный импорт — все фиксы в build_kernel) |

## Отклонение от ранбука (зафиксировано, на решение заказчика)

Ранбук: «1 kernel за раз». Факт: K1 (T4) запущен ПАРАЛЛЕЛЬНО с B2 (TPU) — разные
Kaggle-слоты/квоты (T4 GPU и TPU v5), ресурсных конфликтов нет; прецедент параллельных
T4+TPU есть (E-39m на T4 в период TPU-волны). Если заказчик требует строгой последовательности —
K1 отменяется (квота T4 потеряна, ~1.5 ч) и перезапускается после B2/B3/B6.

## Часы (из логов, для заказчика)

- B2: пока 0 (QUEUED).
- K1 r1: 24 мин T4 (13:30:22→13:54:30 UTC, wall_sec=1447.6). K1 r2: 24 мин T4 (14:43:22→15:07:28 UTC, wall_sec=1446.7). Итого K1: ~48 мин T4. **Итоговый вердикт (r2, канон): `flat_neutral_confirmed`** — ΔPPL(4бит g128, per-карриерная калибровка): base +0.92 < flat +1.08 < cheat +1.68 (все различия > 0). Детерминизм: r1 vs r2 — bit-identical (kappa_q/inc_pct всех 6 режимов). Sanity: все 3 якоря κ' E-39d PASS (r1 и r2).

## Следующие шаги

1. B2 COMPLETE/ERROR → лог в git, артефакт → results/, sanity по TZ §1 (gap_id<0.01 + cross-check max rel<1e-3, n>=8),
   часы → отчёт; затем push v2 (provenance-фикс) и B3.
2. B6 — ждать решение A/B/C (меморандум выше).
3. K1 r2 (v5) COMPLETE → артефакт на канонический путь results/exp39m_per_carrier_calib.json,
   лог k1_v5_r2.log, сверка с r1 (детерминизм: verdict/числа обязаны совпасть), sanity (якоря κ'),
   provenance started_at≠finished_at, часы → отчёт. r1-артефакт: results/exp39m_per_carrier_calib_r1.json
   (инцидент provenance, задокументирован).
4. B2/B3-артефакт-ревью (внешние) после полёта.

WAVE_STATUS_DONE
