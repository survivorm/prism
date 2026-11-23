# Промпт: ДЕЛЬТА-ревью SYCL-WORKSTATE (закрытие замечаний)

Ты — тот же независимый ревьюер. Первый раунд ревью КОДА/АРТЕФАКТА:
`docs/sycl_workstate_REVIEW.md` (VERDICT: REVISE). Все замечания устранены,
коммит `005395d`. Проверь ДЕЛЬТУ — только закрытие находок:

1. **MAJOR-1 (G6d, коммит):** `git status -- sycl_prism/` — чист? Каталог,
   `results/sycl/`, ТЗ в git (коммит 005395d)? `.gitignore` действует
   (build/.venv-xpu/__pycache__ не в индексе)?
2. **MINOR-1 (RE_ITOG):** `sycl_prism/py/make_workstate_artifact.py` — ИТОГ
   теперь из секции шага 3 (RE_STEP3), не первое/последнее совпадение.
   Проверь логику + что при отсутствии шага 3 — ошибка, а не молча None.
3. **MINOR-2 (G2):** `results/sycl/g2_reference_parity.log` — существует,
   `ИТОГ: ПАРИТЕТ OK`, это РЕФЕРЕНС-бэкенд (не шим)?
4. **MINOR-3 (G5):** `results/sycl/g5_determinism_run{1,2,3}.log` — три
   прогона, все `ИТОГ: ПАРИТЕТ OK`, все с реальным устройством (не шим)?
5. **NIT-1:** дубль RE_PROBE_LOADAVG убран?
6. **NIT-2:** sycl-ls сохранён в `results/sycl/sycl_ls.txt`, поле
   `sycl_ls_file` в артефакте?
7. **NIT-4:** шапка probe_kernel_name — вариант D описан как не реализован?
8. **NIT-5:** run_local.sh — `source ... || exit 1`?
9. **Артефакт регенерирован** с финальной версией скрипта (sha256 в
   docs/sycl_workstate_REVIEW.md уже устарел — пересчитай и сверь с
   results/sycl/sycl_workstate_20261117.json; числа не должны измениться
   против лога /tmp/sycl_all.log — выбери 3 числа).
10. **Новые дефекты** в правках (diff от 005395d против состояния на момент
    первого ревью — только правки make_workstate_artifact.py, run_local.sh,
    probe_kernel_name.cpp).

Формат: ПЕРЕЗАПИШИ `docs/sycl_workstate_REVIEW.md` как v2 (заголовок v2, дата,
sha256 артефакта и 3 исправленных файлов, статус каждого пункта 1–10,
новые находки если есть, VERDICT: PASS|REVISE, финальная строка REVIEW_DONE).
Ничего, кроме ревью-файла, не редактируй.
