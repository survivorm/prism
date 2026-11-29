# Промт: TZ-ревью STRAYED A5

Ты — внешний ревьюер. Задача: проверить TZ перед/после disk-only прогона.
Читай ТОЛЬКО перечисленные файлы (и exec python для пересчёта чисел). НЕ читай
.trackio/, /data/, не запускай git log, не читай другие эксперименты.

## Файлы
- TZ: docs/dynamic/TZ_STRAYED_A5.md (проверяемый)
- Runbook (источник задачи): docs/dynamic/STRAYED_RUNBOOK.md (пакет A, A5)
- Скрипт: experiments/e31_40/exp32r_hc3_v2.py
- Артефакт: results/exp32r_hc3_v2.json
- Сводка: docs/dynamic/STRAYED_A5_RESULT.md
- Ориентиры: results/exp32r3_hc3_reanalysis.json (r1), results/exp32r3_layer_profile.json (store)

## Чек-лист
1. **Полнота**: TZ покрывает всё из runbook A5 (канонический HC3, cluster-SE,
   perm_p removal, оба вердикта, old=WITHDRAWN, rule в словах+формулах, sources).
2. **Формулы** (пересчитай exec python на синтетике или на L6):
   - canonical HC3 (W=I): V = (XᵀX)⁻¹[Σ x_i x_iᵀ u_i²/(1−h_ii)²](XᵀX)⁻¹;
     h_ii = diag(X(XᵀX)⁻¹Xᵀ). Обязан совпасть с r1 (alpha_se_hc3/alpha_p_hc3).
   - cluster: S_g = Σ_{i∈g} x_i u_i, V = (XᵀX)⁻¹[(G/(G−1))Σ_g S_g S_gᵀ](XᵀX)⁻¹,
     df = G−1. Пересчитай для L6 и L23, сравни с артефактом (допуск 1e-9).
   - buggy: se_j = sqrt(diag(XᵀX⁻¹)_jj · Σ u_i²/(1−h)²).
3. **Само-аудит п.1 (одинаковая статистика)**: n=1004, G=32 на всех 6 слоях —
   сверь с checkpoint (32 дока/слой, суммарно 1004 позиций).
4. **Правило решения**: two-sided p<0.05 => B accepted, НЕ меняется; df:
   n−2 для HC3/buggy, G−1 для cluster — обосновано ли.
5. **Взвешенный путь**: W=I в прод-пути (α не меняется) — верно ли, что взвешенный
   (W≠I) НЕ headline (меняет α). Self-test покрывает?
6. **A/C не пересчитаны** — обосновано ли (не зависят от SE).
7. **Ограничения**: маловыборочный G=32, фактор G/(G−1) — зафиксированы?
8. **Противоречия TZ↔скрипт↔артефакт↔сводка** — есть ли расхождения в числах/вердиктах.

## Формат
Пиши КОМПАКТНО: создай файл с чек-листом, заполняй по ходу; в чат — 5-10 строк.
Вердикт: PASS / REVISE / FAIL. Список замечаний с уровнем (MAJOR/MINOR/NIT).
Финальный маркер TZ_A5_REVIEW_DONE — в конце вывода И последней строке файла.
Лимит: 12 минут.

Файл-результат: docs/dynamic/TZ_STRAYED_A5_REVIEW.md
