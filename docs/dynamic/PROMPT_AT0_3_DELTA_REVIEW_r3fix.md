# Дельта-ревью: закрытие findings r3 + doc-ревью + консервативная фиксация EIGJAC_CHUNK

Роль: НЕЗАВИСИМОЕ внешнее ревью ДЕЛЬТЫ (read-only). Репо: /home/survivor/work/prism.
**Только чтение: ни один файл репо не менять.** Вывод — ОДИН файл:
`docs/dynamic/AT0_3_DELTA_REVIEW_r3fix.md`. Финальный маркер в конце файла
и вывода: `AT03_DELTA_R3FIX_REVIEW_DONE`.

## Контекст (что предшествовало)
- r3 (docs/dynamic/AT0_3_CODE_REVIEW_r3.md): VERDICT: PASS_WITH_MINORS —
  1 MINOR (F-r3-1: TZ §2.3/§2.7 устарели C/4/×4.02/C≥256 vs код C/16/×9.5/C==64)
  + 4 NIT (svd_top ascontiguousarray+docstring; тройное дублирование eig-check;
  индентация комментария cpp:1267; формулировка «не-contiguous слайс»).
- Doc-ревью (docs/dynamic/SYCL_DOC_REVIEW.md): VERDICT: PASS_WITH_MINORS —
  0 MAJOR, 6 MINOR (M1 карта run_local.sh; M2 PS_ERR_DEVICE→PS_ERR_NODEV;
  M3 subdist ≤7.7e-6; M4 rel_lambda 6.0e-5..1.3e-3; M5 окно hang-check
  ~20с/<~12с; M6 пропущены use_reference/device_info), 11 NIT.
- Все findings должны быть ЗАКРЫТЫ этой дельтой — проверь по списку ниже.

## Предмет дельты (что менять с момента двух ревью)
1. `sycl_prism/py/prism_sycl.py` — svd_top: `np.ascontiguousarray(_f32(A))` →
   `_f32(A)` (redundant — _f32 сам ascontiguousarray) + docstring f64→f32;
   `_eig_call` — inline-проверки заменены вызовом `_eig_check_args`
   (deduplication, поведение идентично).
2. `sycl_prism/src/prism_sycl.cpp` — индентация комментария (NaN-guard).
3. `sycl_prism/py/test_new_ops.py` — (a) шапка S5b: «≤1e-5» → «(норм.
   ‖G‖·‖v‖) ≤ 1e-4» (внутренняя нестыковка N11a); (b) **ДИЗАЙН-РЕШЕНИЕ —
   КОНСЕРВАТИВНАЯ ФИКСАЦИЯ**: `assert C_measured == C_FIXED` →
   `C_measured >= C_FIXED` + docstring + print.
4. `docs/TZ_sycl_new_ops.md` — v5.4: §2.3 C/4→C/16 (×9.5), §2.7
   C≥256→C_measured≥C_FIXED + блок «консервативная фиксация», история.
5. `docs/SYCL.md` — НОВЫЙ ФАЙЛ (инструкция к API), все findings doc-ревью закрыты.
6. `sycl_prism/README.md` — PS_ERR_NODEV + MGS-формулировка.
7. `results/AT0_3/*.json` — артефакты ПЕРЕПРОГОНА после фиксов (eigjac_tuning.json
   — значения дня 19.11-восстановления: n128 c1=0.455/c16=0.821/c64=0.950/
   c256=3.843; n256 c4=2.766; остальные — детерминированы, сверить с
   /tmp/AT0_3_suite_final.log-прогоном по возможству).

## Обязательные проверки
1. **Закрытие каждого finding**: r3 (F-r3-1 + 4 NIT) и doc (M1-M6, N1-N11) —
   по каждому: «закрыто / не закрыто / частично + где». Сверять по содержимому
   файлов, не по утверждению.
2. **Корректность dedup `_eig_check_args`**: вызывается ДО того же места
   (в eigbot — ДО Cholesky, в _eig_call — ДО вызова ядра); сообщения идентичны
   прежнему (op-имя, лимиты, local-бюджет); C++-дубль не тронут.
3. **Корректность svd_top `_f32(A)`**: `_f32` возвращает C-contiguous f32
   (проверить определение); поведение для f64-входа/view/.T — как раньше.
4. **ДИЗАЙН-РЕШЕНИЕ (ключевое, аргументируй своей экспертизой)**:
   - мотивация: iGPU-состояние нестабильно (деградация 1.5–1.9× 19.11-день
     тунинга: c256 4.3–6.9с; 19.11-день восстановления: c256 3.843с ≤ 4с →
     C_measured=256 ≠ 64 → громкий fail по прежнему `==`).
   - проверка безопасности: `>=` НЕ скрывает опасное направление —
     GPU медленнее → C_measured < C_FIXED → fail сохранён; прямой гейт
     t_sweep(C_FIXED) ≤ 4с не тронут; hang-check-риск (c1024 DEVICE_LOST)
     не растёт (меньший чанк = безопаснее).
   - проверка перформанс-нейтральности: стоимость на матрицу c64 vs c256
     (0.950/64 = 14.8 мс vs 3.843/256 = 15.0 мс — из артефакта
     eigjac_tuning.json) — пересчитай.
   - TZ §2.7 синхронизирован с кодом/тестом (C_measured ≥ C_FIXED)?
   - альтернатива «перетюнинг на 256» — почему она хуже (flip-flop при
   нестабильном iGPU; per-matrix cost не меняется).
5. **TZ v5.4**: нет внутренних противоречий (все «C/4»/«×4.02»/«C ≥ 256»
   либо в истории changelog'а (допустимо), либо обновлены); §2.3 и §2.7
   согласованы между собой и с EIGJAC_CHUNK=64 в cpp.
6. **docs/SYCL.md после фиксов**: переверь числа (они менялись: 6.0e-5,
   7.7e-6, 2083, ~20с/<~12с, 6.34e-6, 4.205e-6) с артефактами/источниками;
   PS_ERR_NODEV в коде (cpp:36); use_reference/device_info в __all__;
   run_local.sh-карта vs шапка скрипта; §3 `be.B` vs backend.py (модульный
   инстанс есть в последней строке).
7. **Артефакты**: 6 JSON валидны (json.load), eigjac_tuning.json = значения
   ПЕРЕПРОГОНА (сверить с лог-строками [eigjac tuning] в
   /tmp/AT0_3_suite_r3fix.log), остальные — детерминированные (сверить с
   /tmp/AT0_3_suite_final.log-прогоном: rel_lambda/subdist/offdiag/σrel).
8. **Лог перепрогона** `/tmp/AT0_3_suite_r3fix.log`: 19 passed, RC=0,
   [eigjac F1] «консервативная фиксация» напечатан, гейты ≤4с.
9. **Питон-синтаксис**: оба py-файла — ast.parse OK (проверь сам).
10. **Гигиена**: нет мёртвого кода, нет противоречий между SYCL.md/TZ/
    README/кодом по одному и тому же лимиту/числу.

## Формат
- sha256sum всех затронутых файлов + /tmp/AT0_3_suite_r3fix.log — в начало.
- `VERDICT: PASS | PASS_WITH_MINORS | REVISE | FAIL` + нумерованный список
  (MAJOR/MINOR/NIT, файл, что не так, как исправить).
- Числа — ТОЛЬКО из файлов.
- Финальный маркер: `AT03_DELTA_R3FIX_REVIEW_DONE` (в файле И в выводе).
