# Ревью инструкции к API SYCL: docs/SYCL.md

Роль: НЕЗАВИСИМОЕ внешнее ревью одного файла — `docs/SYCL.md` (инструкция
«для себя» по API sycl_prism). Репо: /home/survivor/work/prism.
**Только чтение: ни один файл репо не менять.** Вывод — ОДИН файл:
`docs/dynamic/SYCL_DOC_REVIEW.md`. Финальный маркер в конце файла и вывода:
`SYCL_DOC_REVIEW_DONE`.

## Предмет
`docs/SYCL.md` — рабочая шпаргалка по API `sycl_prism/py/prism_sycl.py`:
окружение, диспетчер `prism/backend.py`, 5 core-операций (gemm/eigjac/
eigtop/eigbot/svd_top), core-операции (vpath/dcurve/acf_moments/f_dc/
ra_closure/permutation_*), ошибки PS_ERR_*, реальные скорости, подвохи, тесты.

## Обязательные проверки (каждое утверждение — сверка с реальным файлом)
1. **Контракты §4**: для КАЖДОЙ операции в docs/SYCL.md сверить с docstring
   и кодом `sycl_prism/py/prism_sycl.py` (сигнатуры, лимиты M/K/N/n/r/batch/
   max_sweeps/max_iter, типы выходов, порядок значений — по возрастанию vs
   descending, конвенция Vh, σ=0 ⇒ 0-векторы, contiguity-контракт gemm vs
   svd_top, curve-контракт, Cholesky в eigbot ДО/ПОСЛЕ arg-guard, порядок
   MGS колонок). Любое расхождение = MAJOR.
2. **Числа §6/§4**: каждое число в доках должно быть найдено в источнике:
   `sycl_prism/probe/RESULTS_tuning.md`, `docs/TZ_sycl_new_ops.md` (§2.1, §2.2),
   `results/AT0_3/*.json` (6 файлов: eigjac_tuning/jcache/convergence,
   eigtop_eigbot_jcache, gagg_composition, svd_top_hdocs),
   `/tmp/AT0_3_suite_final.log`. Проверить КАЖДОЕ: 168–170 GF/s, 0.8%,
   116.6 GF/s, 2080 GFLOP, 17.7с/29с, 0.312/0.464/1.364/2.708с, 6 sweep'ов/
   1.854с/1.47e-7, 4 sweep'а/1.19с/8.2e-6, 6.7e-5..1.3e-3, 1.6e-3/1.1e-2,
   2.3e-6, 1.7e-6/3.3e-7, 7.1e-7/8.6e-7, 6.3e-6, 253.6с, 19/19, 1.35e-2,
   4.2e-6, 3e-7 (MGS), 1e-3/1e-4 гейты. Число без источника = MAJOR
   (доки — «числа только из артефактов»).
3. **§3 диспетчер**: сверить с `prism/backend.py` (импорт по файлу,
   PRISM_BACKEND, eigh n≤256, 3D→2D reshape, f64→f32 warning, BackendError).
4. **§5 ошибки**: PS_ERR_ARG/LOCAL/DEVICE — реально существуют в коде
   (поиск по `sycl_prism/src/prism_sycl.cpp` + `py/prism_sycl.py`),
   NaN-семантика (`nrmA != 0.0` guard в eig_postprocess).
5. **§7 подвохи**: каждый пункт — реально ли это ловушка (NumPy 2.5 T-view,
   f32-дно, hang-check 32 GFLOP, r≤7, in_order, EIGJAC_CHUNK=64 и
   chunk_max n>128: C/16). Проверить EIGJAC_CHUNK и формулу chunk_max
   в C++ (строки с константой).
6. **§8 тесты**: 19 тестов реально в `py/test_new_ops.py` (пересчитать),
   шаги run_local.sh соответствуют, JCACHE_DIR = /data/prism_kernels/exp27b/
   results (проверить в test_new_ops.py), AT2c L386-393 — что это (сверка
   с комментарием _gram64).
7. **§2 окружение**: sycl_env.sh реально существует, ENV-A/ENV-B — что в
   файле (libumf, LD_PRELOAD); `build && make` — реально ли так (CMakeLists
   vs Makefile).
8. **Полнота**: что пропущено из публичного API (список `def` в
   prism_sycl.py, не-`_` функции) и что лишнего/устаревшего в доках.
9. **Гигиена**: противоречия ВНУТРИ файла (двойные числа, разные формулировки
   одного лимита), «для себя»-тон не ломает точность.

## Формат
- sha256sum docs/SYCL.md + сверенных источников — в начало.
- `VERDICT: PASS | PASS_WITH_MINORS | REVISE | FAIL` + нумерованный список
  (MAJOR/MINOR/NIT, пункт доков, что не так, как исправить).
- Числа — ТОЛЬКО из файлов.
- Финальный маркер: `SYCL_DOC_REVIEW_DONE` (в файле И в выводе).
