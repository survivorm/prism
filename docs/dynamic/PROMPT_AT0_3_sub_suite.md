# Задача: AT0_3 SYCL — полный прогон 19-тестового сьюта на iGPU (продолжение AT0_3)

Роль: фоновый исполнитель. Репозиторий: /home/survivor/work/prism.
**НЕ менять НИ ОДИН файл в репо, НЕ коммитить.** Все свои временные файлы — только в /tmp.
Финальный маркер в конце вывода: `AT03_DONE` (без него задача не выполнена; RC=0 без маркера = не выполнено).

## Контекст (что уже сделано, НЕ переоткрывать)
- Ядро `sycl_prism/src/prism_sycl.cpp`, операция `eigjac` (v5.3: последовательный циклический
  Якоби, 1 work-item/матрицу, batch-чанкинг, sweep-луп на хосте). v5.3 реализован, код-ревью
  r1 REVISE → r2 PASS, коммит b389d5c. Заполнение curve-fill при стопе по max_sweeps
  (`k = (stop_sw>0) ? stop_sw : max_sweeps`) — уже исправлено и покрыто тестом.
- Полный сьют = `sycl_prism/py/test_new_ops.py`, 19 тестов (gemm×5, eigjac×8, svd_top×2,
  gagg×1, eigtop/eigbot×2, degradation×1).
- Известный блокер: драйвер iGPU периодически деградирует — устройство видно в `sycl-ls`,
  но создание queue / `malloc_device` падает с `level_zero backend failed` /
  `No device of requested type available`. Это блокер ДРАЙВЕРА, не кода. В таком случае —
  зафиксировать и остановиться, НЕ зацикливать повторные прогоны.

## Окружение (ОБЯЗАТЕЛЬНО перед прогон — иначе GPU не видно)
```
cd /home/survivor/work/prism/sycl_prism
source sycl_env.sh          # LD_PRELOAD=системная libstdc++ + LD_LIBRARY_PATH+=umf (ENV-A/ENV-B)
sycl-ls                     # ДОЛЖНО показать [level_zero:gpu] Intel Iris Xe Graphics
```
Виртуальное окружение python: `/home/survivor/work/prism/.venv` (pytest, numpy, torch).
Перед лончем — память: `awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo` (≥10G,
иначе ждать). Ограничение по времени: не дольше ~30 минут работы.

## Что сделать
1. **Проверить актуальность .so.** Python-биндинг (`py/prism_sycl.py`) грузит
   `sycl_prism/build/libprism_sycl.so`. Сравни timestamp `build/libprism_sycl.so` vs
   `src/prism_sycl.cpp`. Если .so старше исходника (или не уверен) — пересобрать:
   ```
   cd /home/survivor/work/prism/sycl_prism
   CXX=icpx cmake -B build -DCMAKE_BUILD_TYPE=Release   # если build/ уже настроен — просто make
   make -C build -j8
   ```
   (icpx запрещает `-static-libstdc++` с `-fsycl` — не добавлять. Сборка должна завершиться
   с 0 ошибок; warnings — зафиксировать, не чинить.)
2. **Быстрый smoke (1 тест):** `.venv/bin/python -m pytest py/test_new_ops.py::test_gemm_small -x -q`
   — если падает с `level_zero backend failed` / `No device` — драйвер деградирует: зафиксировать
   вывод `sycl-ls --verbose` и остановиться (пункт 5, блокер). Если прошёл — продолжаем.
3. **Полный сьют:**
   ```
   cd /home/survivor/work/prism/sycl_prism
   /home/survivor/work/prism/.venv/bin/python -m pytest py/test_new_ops.py -v --timeout=600 \
       2>&1 | tee /tmp/AT0_3_sub_suite.log
   ```
   (если плагина pytest-timeout нет — без `--timeout`; прогон ~4 мин.)
4. **Артефакты:** сьют пишет `results/AT0_3/*.json` (eigjac_jcache, eigjac_convergence,
   eigtop_eigbot_jcache, ...). НЕ менять их в репо руками (сьют перезапишет сам). Прочитать
   и в отчёт: число PASSED/FAILED, по каждому FAILED — имя + строку ошибки.
5. **Вывод (формат):**
   1. GPU-статус: sycl-ls (до + после), видит ли рантайм устройство.
   2. .so: пересобран или нет (timestamp до/после), 0 ошибок?
   3. Итог сьюта: N/19 PASSED (список) / M FAILED (по каждому: имя + корневая строка ошибки).
   4. Если FAILED из-за драйвера (level_zero/malloc_device/No device) — явно: «блокер драйвера,
      не кода» + sycl-ls --verbose.
   5. Если FAILED из-за кода (assert/числа) — явно: «кодовый» + имя + что не сошлось (числа).
   6. AT03_DONE

## Ограничения
- Только чтение в репо + пересборка build/ (артефакт сборки, не git-tracked: проверить
  `git status sycl_prism/build/` до/после — должен остаться clean, кроме самого .so).
- Не менять src/, py/, results/ в репо. Записи — только /tmp.
- Не запускать CPU-шим; только реальный iGPU-прогон.
- Память/LA перед лончем (см. выше).
