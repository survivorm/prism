Ты — ВНЕШНИЙ ревьюер предрегистра r7, РАУНД 2 (подтверждение фиксов). ШАГ 0 первым:
`cat docs/dynamic/PROMPT_VF_R7_TZ_REVIEW2.md` в /home/survivor/work/prism; пусто => PROMPT_EMPTY, стой.
Чужих задач/файлы чужих ревью не трогать.

ОБЪЕКТЫ: docs/TZ_V_FACET.md ADDENDUM r7 (переписанные строки про гейт и --out),
experiments/e16/vf_gen_r6_t4.py ветка r7 (r7-fix: whitelist bank-canon-sha, out-подстановка),
диспозиция docs/dynamic/VF_R6_R7_REVIEW_DISPOSITION.md (вторая секция).
Раунд 1: docs/dynamic/VF_R7_TZ_REVIEW_r1.md.

ЗАДАЧА (коротко):
1. Q3-P1 закрыт? r7 + чужой --bank-canon-sha обязан фаталить ДО любых действий; проверь
   запуском: python3 experiments/e16/vf_gen_r6_t4.py --rev r7 --bank data/vfacet/bank_v31.json
   --bank-canon-sha <мусор> --smoke 1 => rc=2+FATAL (запусти сам); и что ПУСТОЙ флаг +
   правильный frozen-sha дают нормальный путь (без запуска моделей — до GATES_OK/MEM и
   прервать).
2. Q3-P2 закрыт: --rev r7 без --out => путь vf_gen_r7_t4.json; артефакт r6 недостижим из
   r7-дефолта; явный чужой --out всё ещё возможен — приемлемо ли (оператор контролирует
   команду) — да/нет одной строкой.
3. TZ r7 строки теперь однозначно исполнимы? (цитаты)
4. Новые дыры фиксов (r6-путь не затронут?).

ФОРМА: ПЕРВЫМ вызовом docs/dynamic/VF_R7_TZ_REVIEW2_r1.md ("VERDICT: PENDING"),
лимит 60 строк, в конце PASS|REVISE + последняя строка VF_R7_TZ_REVIEW2_DONE. stdout<=3 строк.

ПРЕДУПРЕЖДЕНИЕ (15:20): TZ изменён после старта раунда 2 — в нём ADDENDUM r6-fix2
(факт-чек CODE-золота, на машину не влияет). Актуальные sha объектов:
TZ=179854990d25e1e0, bank_v31=e95ebea0acdb5937. Сверять по факту запуска, не по памяти раунда 1.
