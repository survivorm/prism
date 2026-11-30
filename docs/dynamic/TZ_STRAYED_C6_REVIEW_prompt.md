# Ревью ТЗ STRAYED C6 (до запуска) — R1

Ты — внешний ревьюер ТЗ. У тебя НЕТ памяти сессии. Все правды — на диске.
**Время-бокс: 15 минут. Читай ТОЛЬКО файлы из списка ниже (не репо, не MARKERS.md).
Пиши отчёт ФАЙЛОМ ПО МЕРЕ ПРОВЕРКИ (создай файл сразу). Если не успеваешь — заверши
хотя бы пункты 1–6 + VERDICT (на непроверенных — «не проверено»).**

## Файлы (полный список)
- TZ: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C6.md (sha256 в шапку)
- Runbook C6: /home/survivor/work/prism/docs/dynamic/STRAYED_RUNBOOK.md — блок
  «### C6 — E-38g» (~строка 185, ~9 строк)
- Карточка E-38g: /home/survivor/work/prism/docs/ref-exp.md — строки 1101–1140 +
  статус-строка ~3012 (overlap 0.0596 [0.0587–0.0604] vs random 0.0996 → at_random)
- N6: /home/survivor/work/prism/results/_audit_checks/null_registry.json — запись
  N6_overlap_random_subspaces_r12_r102 (null_value, null_sd, null_dist, analytic,
  statistic, params, observed, note)
- Источник N6: /home/survivor/work/prism/results/_audit_checks/audit_checks.json —
  checks.C7_subspace_overlap_null (null, analytic_r2_over_D, observed_overlap,
  z_vs_null, observed_below_q01, code_window_at_random, anticorrelated_branch_threshold,
  params)
- Estimator-код: /home/survivor/work/prism/experiments/_audit_checks/audit_checks.py —
  строки 285–311 (c7_subspace_overlap_null: V/W через QR, overlap = ((V.T @ W)**2).sum()/r1,
  seed 4242 на строке 58/397)
- Estimator exp38g: /home/survivor/work/prism/experiments/e31_40/exp38g_jlens_link.py —
  строки 20–80 (overlap(t) = ‖V_our_tail(t)ᵀ V_lens_tail‖_F²/r_our, r_our=12;
  pre-registered interpretation)
- Артефакт: /home/survivor/work/prism/results/exp38g_jlens_link.json —
  metrics.primary_overlap_our_tail_in_lens_tail (median, ci, random_baseline),
  params (r_our, r_lens, layer, N_docs, S), outcomes.verdict

## Таблица 1..10 (№ | пункт | статус | что нашёл)
1. **Runbook-шаги в TZ**: MC n≥2000 тех же r1=12, r2=102, D=1024 (TZ: n=10 000 —
   больше минимума, ок?); mean/sd/q01/q99; z наблюдённого; порог μ−3σ; «проверить
   достижимость»; артефакт results/exp38g_null_recalc.json; ссылка на N6;
   расхождение с N6 — явно; приёмка (z и порог из артефакта).
2. **Estimator**: TZ §2/§3 = коду (V/W через QR стандартного нормального,
   overlap = ‖VᵀW‖_F²/r1, r1 = 12); совпадает с exp38g (‖V_our_tailᵀ V_lens_tail‖_F²/r_our) —
   один и тот же estimator для наблюдения и нуля (критично!).
3. **Наблюдённое ИЗ АРТЕФАКТА**: obs = 0.05959700668851534 — проверить что это
   именно median из exp38g_jlens_link.json (не из карточки); assert в TZ §3.2 — есть;
   совпадает с observed_overlap в audit_checks.json (0.05959700668851534) и с
   observed.value в N6.
4. **Независимость MC**: seed 0 (не 4242 аудита), n = 10 000 (не 2000) — различия
   прогонов зафиксированы в TZ (чтобы «расхождение с N6» не читалось как ошибка);
   ожидаемые допуски сверки (mean ~1e-3, q01 ~1e-2) — реалистичны для n=10 000
   (sd/sqrt(n) ≈ 0.0038/100 ≈ 4e-5 — допуск 1e-3 консервативен, ок).
5. **Порог/достижимость**: μ−3σ из ЭТОГО прогона; окно кода [0.5·r2/D, 3·r2/D]
   = [0.0498046875, 0.298828125] — сверить с audit_checks.json (code_window_at_random);
   N6-q01 = 0.0909688 — сверить с реестром; «достижимость» = observed_below_threshold
   + сравнение с окном — определено числом.
6. **Вердикт-правило пре-рег**: c6_verdict ∈ {anti_correlated_at_mu3sigma, at_random} —
   определимо, не подгоняемо; ожидаемый исход (obs = 0.0596 < ~0.088) — не влияет
   на формулу. NIT: опечатка в метке проверена (anti_correlated — не «corrolled»)?
7. **Интерпретационный гейт (AGENTS p.6)**: сводка обязана сказать что «at_random»
   карточки — сравнение со средним БЕЗ разброса (docstring audit_checks.py:286–288);
   z = −10.6σ — величина, не механизм; «disjoint» НЕ заявляется (объект — подпространства,
   не позиции; TZ §9 — проверить).
8. **Провенанс/trackio**: meta-поля; dump_json_atomic; disk-only реанализ без
   trackio (прецедент C2/C3 — обоснование в TZ §7); stage-маркеры в лог; C6_DONE;
   run_one.sh; «один CPU-прогон за раз».
9. **Канон не тронут** (TZ §9).
10. **STOP-критерии**: числовые (obs assert; MC mean ∈ [0.09, 0.11], sd ≤ 0.01;
    N6 presence) — полные и достижимые.

## Критерии
MAJOR = estimator ≠ оригиналу; obs из карточки, не из артефакта; вердикт подгоняем;
runbook-шаг пропущен (порог μ−3σ / z / N6-сверка). MINOR = провенанс/формат/допуски.
NIT = косметика.

## Формат отчёта
Файл: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C6_REVIEW.md
Шапка: sha256 TZ, дата. Таблица 1..10. «Замечания». «VERDICT: PASS | REVISE | FAIL».
ПОСЛЕДНЯЯ строка файла и stdout: TZ_C6_REVIEW_R1_DONE
