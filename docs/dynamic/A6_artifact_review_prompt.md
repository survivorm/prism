# Артефакт-ревью: STRAYED A6

Ты — внешний ревьюер артефакта эксперимента STRAYED A6 (prism,
/home/survivor/work/prism). Эксперимент: E-38c negative-control синтетика +
новый гейт (local нормировка зазоров спектра J). Проводится ПОСЛЕ
само-ревью заказчика. Лимит — 12 минут.

## Читаешь (только эти файлы)
1. results/exp38c_gate_v2.json — проверяемый артефакт.
2. experiments/_audit_checks/a6_exp38c_gate_v2.py — генератор.
3. docs/dynamic/TZ_STRAYED_A6.md — TZ (v1.2: seed 4242, S1/S3 canonical).
4. results/exp38c_degeneracy_preflight.json — published E-38c (G1).
5. results/_audit_checks/null_registry.json — только N4_degeneracy_min_ratio_t.
6. experiments/e31_40/exp38c_degeneracy_preflight.py — old-гейт (для
   сверки формул/масок/агрегации).
7. experiments/_audit_checks/audit_checks.py — только c5_degeneracy_noise
   (протокол N4 + сид 4242).
8. docs/dynamic/STRAYED_A6_RESULT.md — сводка.

НЕ читать: .trackio, git log, /data, /tmp, docs/dynamic/*REVIEW*.md (кроме
TZ-ответок для сверки замечаний), другие results/*.

## Чек-лист
1. **Независимый пересчёт (обязательно, exec)**:
   (a) синтетика S1–S3 (прямые спектры, формулы TZ §1.5): S1 old ratio
   2.29/True, local 5.26/True; S2 оба False; S3 old 6.1e-6/False, local
   33.3/True — сверить с артефактом synthetic.*;
   (b) 1 слой (L6) по кэшу: old-гейт (fp32 SVD, gap_min, ratio =
   gap/(eps·σ_1²), маска 0/0→0, медиана по докам, min по t) →
   min_ratio_t_old vs published (G1, tol 1e-4); local-гейт (g_j, min_j,
   ratio/eps) → min_ratio_t_local;
   (c) MC-нуль: seed 4242, n_dist=4096, n_sim=2000, ресемплинг 64×32,
   медиана по докам, min по t → N4_local q01/median/q99 (повторный прогон
   с тем же сидом — битовое совпадение).
   Расхождение > 1e-9 (a), > 1e-4 (b), > 1e-12 (c) = MAJOR.
2. **Гейты**: G1/G2/G3/G4 пересчитать из артефакта; verdict = конъюнкция;
   G1 per слой (6 слоёв, tol 1e-4, fws = 0.0 все eps).
3. **Провенанс**: sources (6 кэшей + 5 файлов, sha256 — пересчитать);
   machine exp38c_gate_v2 r1; machine_note; started/finished.
4. **Nulls**: N4_published = реестру побайто (assert 1e-12); N4_local:
   0 < q01 < median < q99, params (n_draws/n_dist/n_sim/seed/protocol);
   comparison (old observed vs N4: below_q01 6/6 — published факт;
   local vs N4_local per слой).
5. **Вердикты**: old = published (near_degeneracy) ИЛИ расхождение
   объявлено; new ∈ 4 исходов; оба в артефакте; changed + note.
6. **Числа vs TZ**: published-значения TZ §1.2 = JSON (побайто, 17 цифр);
   seed 4242; S1/S3-числа TZ = артефакту (каноническая форма ratio ≥ 1).
7. **Сводка**: таблицы = артефакту; приёмка (контроль на синтетике;
   воспроизведение/расхождение; id нуля N4); «Что НЕ доказано» не выходит
   за пределы артефакта (N4_local-регистрация).
8. **Формат**: все поля (params/synthetic/layers/nulls/verdicts/
   published_comparison/meta/verdict); allow_nan — нет NaN/Inf;
   A6_DONE — последняя строка сводки.
9. **Свободные наблюдения**: что-то противоречит TZ или само себе.

## Формат
Файл: docs/dynamic/A6_artifact_review.md
- ВЕРДИКТ: PASS | REVISE | FAIL (дословно)
- По пунктам 1-9: PASS/ISSUE + MAJOR/MINOR/NIT + конкретика
- Ponytail: 1-2 строки
- Последняя строка: A6_ARTIFACT_REVIEW_DONE

Маркер — в конце вывода И в файле.
