Ты — ВНЕШНИЙ ревьюер КОДА, РАУНД 2 (подтверждение фиксов). ШАГ 0 первым:
`cat docs/dynamic/PROMPT_VF_R6_CODE_REVIEW2.md` в /home/survivor/work/prism; пусто => PROMPT_EMPTY, стой.
Чужих задач не выполнять; файлы других ревью (VF_R6_CODE_REVIEW_r1, VF_R7_*) НЕ трогать.

ОБЪЕКТ: experiments/e16/vf_gen_r6_t4.py ПОСЛЕ фикса (machine_subrevision='r6-fix1').
Раунд 1: docs/dynamic/VF_R6_CODE_REVIEW_r1.md (3×P1+4×P2). Диспозиция:
docs/dynamic/VF_R6_R7_REVIEW_DISPOSITION.md. Эталон r5: experiments/e16/vf_gen_r5.py.

ЗАДАЧА — только подтверждение фиксов и поиск НОВЫХ поломок (не пересматривать дизайн):
1. P1-1/P1-2: ANCHOR='ответ:', NUM_RE без запятой — побитово как r5 (сверь grep'ом обоих
   файлов); extraction_spec meta больше не врёт.
2. P1-3: eff_correct определена и использована ВО ВСЕХ агрегациях карт (grep '.get(key)'
   должно быть 0; labels/nb/acc_b2/acc_rn/ART['acc'] — через eff_correct); ни одна
   агрегация не может посчитать raw-correct карту break при G_JUDGE=true.
3. P2-3: F8 mismatch => sys.exit(3) + dump ДО выхода.
4. Новые поломки фиксов: не сломан ли r6-путь (ANCHOR с двоеточием — совпадают ли все
   статик-гейты с r5-версиями; looped канал (c) с новым ANCHOR), нет ли свежих div-by-zero,
   не потеря ли judged_states_gold, r7-ветка (--bank-canon-sha whitelist, out-подстановка)
   — не открывает ли новых подмен.
5. Запусти сам (разрешено, CPU-дешево): python3 -m py_compile; импорт-гейты
   (sys.argv=['x']; exec_module; run_static_gates()); designed-тесты eff_correct и
   r7+чужой-sha=>rc2 (примеры в диспозиции). Приложи вывод.

ФОРМА: ПЕРВЫМ вызовом docs/dynamic/VF_R6_CODE_REVIEW2_r1.md ("VERDICT: PENDING"),
по пункту за вызов, лимит 80 строк, в конце PASS|REVISE + последняя строка
VF_R6_CODE_REVIEW2_DONE. stdout <=3 строк.
