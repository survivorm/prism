# Артефакт-ревью STRAYED KAGGLE K1 (GPTQ per-носительная калибровка, E-39m остаток)

- Ревьюер: внешний (subagent), скриптованный промт `docs/dynamic/K1_artifact_review_prompt.md`.
- Артефакт: `results/exp39m_per_carrier_calib.json` (r2 = канон), r1 = `results/exp39m_per_carrier_calib_r1.json`.
- Машина: `experiments/e31_40/exp39m_per_carrier.py` (r2 = HEAD, 190bf45). Log r2: `kaggle_kernel/kernel-exp39m-pcc/k1_v5_r2.log`.
- Store E-39m: `results/exp39m/exp39m_flat_ptq_quant.json` (sha256 dc7d5b7f…fea800a).
- Пре-рег (TZ_KAGGLE_K1 §1.2): ΔPPL inc_pct g128_b4: base < flat < cheat (все >0) → `flat_neutral_confirmed`; flat ≤ base → `calib_eats_effect`; иначе → `order_disrupted`.

## Проверки
1. **PASS** — вердикт = пре-рег-правило, применённое к числам артефакта: inc_pct (g128_b4) base 0.9244 < floor_pearson 1.0777 < cheat 1.6828, все > 0 → правило даёт `flat_neutral_confirmed` = `d['verdict']` (assert OK).
2. **PASS** — sanity-якоря: κ артефакта = store `kappa_fp` bit-identical (diff < 1e-6); все в ±tol якорей E-39d (base 0.0159226692 vs 0.015923±3e-4; floor_pearson 0.0093243571 vs 0.009324±1e-4; cheat 0.0044363513 vs 0.004436±1e-4); `pass=True` ×3.
3. **PASS** — provenance r2: started_at 2026-11-30T14:43:22+0000 ≠ finished_at 15:07:28+0000 (инцидент r1 не воспроизведён), оба в точности = log-маркерам STARTED_AT/FINISHED_AT; log VERDICT = verdict артефакта; store_sha256 = dc7d5b7f…fea800a; duration_s=1446.7 с ↔ wall 14:43:22→15:07:28 = 1446 с (сходится).
4. **PASS** — детерминизм: r1==r2 bit-identical по всем 3×2×2 числам (kappa_q, inc_pct) + verdict; r1 started==finished=True — задокументированный инцидент, подтверждён.
5. **PASS** — машина: `t0 = time.time()` (L168) → `t0_iso = time.strftime(...)` (L169) в самом начале `run_per_carrier` (L167), до тяжёлой работы; обе строки `"started_at": t0_iso` (L195, L284); все три `json.dump` (L201, L293, L322) с `allow_nan=False`.
6. **PASS** — часы заказчика: r1 wall 1447.6 с ≈ 24.1 мин, r2 wall 1446.7 с ≈ 24.1 мин; суммарно ≈ 48 мин ≈ 0.8 ч при бюджете 20 ч.

## MAJOR
- Нет (0 MAJOR).

## MINOR
- Нет: все 6 проверок дословными командами из промта — PASS, артефакт r2 самосогласован (числа ↔ вердикт ↔ log ↔ store ↔ r1).

## NIT
- `provenance.log_md5 = None` (note: «md5 считается при выгрузке»): log r2 не отпечатан хэшем внутри артефакта — сверка шла по строкам STARTED_AT/FINISHED_AT/VERDICT, что достаточно для этого прогона; при выгрузке в репо стоит допечатать md5. Косметика.
- Разность κ артефакта от заявленных якорей E-39d ~3–4e-7 (не 0): якоря округлены в ТЗ, tol на порядки шире — не проблема, зафиксировано в проверке 2.

## NOTES
- Пре-рег-исход реализован: `flat_neutral_confirmed` — per-карриерная GPTQ-калибровка не переворачивает порядок base < flat < cheat и не съедает эффект (все ΔPPL > 0: base +0.924 pp, flat +1.078 pp, cheat +1.683 pp на g128_b4).
- Детерминизм Kaggle-прогона подтверждён бит-в-бит (12 чисел + verdict идентичны r1/r2); r1 хранится как артефакт инцидента и не канон.
- Бюджет времени закрыт с большим запасом (0.8 ч из 20 ч).

## VERDICT: PASS

K1_ARTIFACT_REVIEW_DONE
