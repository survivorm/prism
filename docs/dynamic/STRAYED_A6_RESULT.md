# STRAYED A6 — результат (E-38c: negative-control синтетика + новый гейт)

Machine: **exp38c_gate_v2 r2** — disk-only: реплика old-гейта + новый local-гейт + MC-нуль. Артефакт: `results/exp38c_gate_v2.json`.

## Синтетика (G2)
| S | old min_ratio | local min_ratio | old ws (0.01) | local ws (0.01) |
|---|---|---|---|---|
| S1 | 2.28768 | 5.26316 | True | True |
| S2 | 0.00000 | 0.00000 | False | False |
| S3 | 0.00001 | 33.33333 | False | True |

## Per слой: оба гейта
| слой | min_ratio_old | min_ratio_local | fws_old(0.01) | fws_local(0.01) |
|---|---|---|---|---|
| L6 | 0.07141 | 0.92747 | 0.000 | 0.688 |
| L12 | 0.08937 | 0.70550 | 0.000 | 0.578 |
| L18 | 0.07182 | 0.45331 | 0.000 | 0.219 |
| L19 | 0.08211 | 0.48430 | 0.000 | 0.219 |
| L22 | 0.07728 | 0.55193 | 0.000 | 0.312 |
| L23 | 0.07796 | 0.60207 | 0.000 | 0.000 |

## Вердикты
- old (reprod) = **near_degeneracy** (published = near_degeneracy; совпадает: True)
- new (local) = **near_degeneracy** (изменён: False)
- оба вердикта опубликованы; old = E-38c published (не отозван — A6 добавляет second control, не заменяет); local — второй контроль (локальная нормировка)

## Nulls
- N4 (published, реестр): median = 0.18577283430302605, q01 = 0.15122055209564986
- N4_local (MC, seed 4242): median = 0.10619652418055202, q01 = 0.08883489335858427 (per_draw: mean = 0.14621004399809856, sd = 0.07321472837073555, min = 0.022981552947666503 — зеркало per_draw C5)
- observed old vs N4: L6: below_q01, L12: below_q01, L18: below_q01, L19: below_q01, L22: below_q01, L23: below_q01
- observed local vs N4_local: L6: at_or_above_q01, L12: at_or_above_q01, L18: at_or_above_q01, L19: at_or_above_q01, L22: at_or_above_q01, L23: at_or_above_q01

## G1: воспроизведение published (old-гейт)
- L6: 0.071419 → 0.071412 (diff 6.53e-06); fws_match=True
- L12: 0.089370 → 0.089373 (diff 3.30e-06); fws_match=True
- L18: 0.071816 → 0.071819 (diff 3.37e-06); fws_match=True
- L19: 0.082110 → 0.082111 (diff 6.61e-07); fws_match=True
- L22: 0.077275 → 0.077279 (diff 3.39e-06); fws_match=True
- L23: 0.077961 → 0.077959 (diff 1.96e-06); fws_match=True

## Гейты (пре-рег TZ §3)
- G1 REPRO_OLD (tol 0.0001, 6 слоёв): **True**
- G2 SYNTHETIC (S1 оба True / S2 оба False / S3 old False+local True): **True**
- G3 NULL (N4 assert 1e-12 + N4_local посчитан): **True**
- G4 VERDICTS_PUBLISHED (оба ∈ 4 исходов, old = published): **True**
- **VERDICT: gate_v2_recalculated**

## Приёмка (runbook)
- Контроль на синтетике: **прошёл** (G2).
- На реальных данных: вердикт old = published (**воспроизведён**); new = near_degeneracy (расхождение с old: False).
- Nul: N4 (0.18577283430302605) + N4_local (0.10619652418055202); id = N4_degeneracy_min_ratio_t.

## Что НЕ доказано
- local-гейт — новый инструмент: его вердикт не заменяет old (оба опубликованы); интерпретация «локальная плотность» (σ_j²+σ_{j+1}²) — конвенция A6, не физика.
- MC-нуль N4_local — зеркало протокола N4 (ресемплинг 64×32 из pool; iid-аппроксимация, как у N4; seed 4242 = сид C5). N4_local НЕ регистрируется в null_registry.json в A6 (у N4 уже applies_to: [E-38c, A6]; follow-up — отдельный шаг).

A6_DONE
