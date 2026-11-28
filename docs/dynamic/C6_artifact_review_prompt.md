# Ревью артефакта STRAYED C6 (E-38g: null overlap и порог μ−3σ)

Ты — внешний ревьюер. Задача: проверить, что ИСПОЛНЕНИЕ C6 соответствует
регламенту (TZ + runbook) и что цифры в артефакте/сводке — из источников,
а не выдуманы. Читаешь ТОЛЬКО файлы на диске; выводы — только с цитатами.

## Контекст
- TZ (принят, PASS): `docs/dynamic/TZ_STRAYED_C6.md`
- Runbook C6: `docs/dynamic/STRAYED_RUNBOOK.md` (блок C6)
- Скрипт: `experiments/_audit_checks/c6_exp38g_null.py`
- Артефакт: `results/exp38g_null_recalc.json`
- Сводка: `docs/dynamic/STRAYED_C6_RESULT.md`
- Лог: `/tmp/exp38g_null_recalc_r1.log` (run_one.sh; `/tmp/c6_run.log` — лог раннего провального запуска, не r1)
- Источники: `results/exp38g_jlens_link.json` (observed 0.05959700668851534),
  `results/_audit_checks/null_registry.json` (N6: id
  `N6_overlap_random_subspaces_r12_r102`),
  `results/_audit_checks/audit_checks.json` (code_window_at_random)

## Что проверить (по пунктам, каждый — ВЫДЕРЖКА из файла)
1. **Источники**: sha256 источников в артефакте (meta.sources) реально
   совпадают с дисковыми (проверь `sha256sum` всех трёх).
2. **Наблюдаемое**: observed в артефакте == 0.05959700668851534 ИЗ
   exp38g_jlens_link.json (не хардкод в скрипте — проверь, что скрипт читает
   json; найди строку в скрипте).
3. **Калибровка (самое важное)**: артефакт содержит calibration_n6:
   пер-дровое воспроизведение audit-потока (seed 4242, общий rng, C1–C6 до C7)
   через vectorized-estimator. abs_diff_mean_vs_n6 < 1e-9 (и sd, q01). Если
   diff > 1e-9 — это STOP (estimator сломан) и прогон должен был упасть;
   проверь логику STOP в скрипте.
4. **MC (seed 0, n=10000)**: проверь арифметику:
   z = (obs − mean)/sd, threshold = mean − 3·sd, empirical p = доля MC ≤ obs,
   MC-цикла (q01/q05/q99/min/max) — пересчитать нельзя (нет массива), но
   проверь взаимную согласованность: threshold = mean − 3·sd; z согласован
   с obs/mean/sd; p ∈ [0,1]; min ≤ q01 ≤ q05 ≤ mean ≤ q99 ≤ max.
   Сверка с N6 по TZ (TZ C6 §5: расхождения — явно указаны с указанием, чем
   отличается прогон; жёсткого q01-гейта в TZ нет): |mean − N6| < 3·sd/√n;
   |sd − N6_sd|/N6_sd < 0.05; q01: |q01 − N6_q01| < 5·SE_квантиля (SE ≈ 1.4e-04
   для n=2000; НЕ 3·sd/√n — это полоса среднего) (N6: mean 0.09949484730886653, sd
   0.003769886019997386, q01 0.09096875116772833).
5. **Окно кода**: code_window [0.5·r2/D, 3·r2/D] из audit_checks.json
   (C7_subspace_overlap_null.code_window_at_random) — сверь с артефактом;
   проверка in_window: 0.0498046875 ≤ 0.05959700668851534 ≤ 0.298828125.
6. **Вердикт-правило (TZ §4)**: anti_correlated_at_mu3sigma ⇔
   (obs < threshold) И (obs ∈ window) И (obs < N6_q01). Проверь по числам.
7. **Провенанс**: RUN_PROVENANCE в /tmp/c6_run.log (run_name, started/finished,
   rc=0, status ok, duration, log_md5); stage-маркеры [C6] STAGE.
8. **Код (само-ревью ревьюера)**:
   (a) estimator (trace-формула ‖VᵀW‖_F²/r1 через solve) — математически
   эквивалентен QR-аудиту (audit_checks.py:292–295) — проверь по комменту/
   калибровке;
   (b) RNG-вызовы в _mc_chunked: per-draw standard_normal((D,12)) затем
   standard_normal((D,102)) — дословно audit_checks.py (проверь код);
   (c) json.dump — нет NaN/inf, атомарность;
   (d) калибровка воспроизводит audit-поток: вызовы c1..c6 с НЕON-SMOKE n
   (400/2000/50/200/4096/2000) — сверь с audit_checks.py:386–398;
   (e) OPENBLAS_NUM_THREADS=4 ДО импорта numpy — объяснён (коммент) и
   не меняет математику (только производительность).
9. **Сводка vs артефакт**: все числа в STRAYED_C6_RESULT.md присутствуют в
   артефакте (spot-check 5 чисел).

## Формат ответа (ФАЙЛ docs/dynamic/C6_artifact_review.md)
- Header: `# C6 artifact review (STRAYED)`, sha256 проверенных файлов, дата.
- Пункт 1–9: PASS/FAIL + ВЫДЕРЖКА.
- Итог: `VERDICT: PASS|REVISE|FAIL` + список замечаний (MAJOR/MINOR/NIT).
- Финальная строка: `C6_ARTIFACT_REVIEW_DONE`

Стоп-условие: сомнение в числе → НЕ «принять», а FAIL с указанием пункта.
