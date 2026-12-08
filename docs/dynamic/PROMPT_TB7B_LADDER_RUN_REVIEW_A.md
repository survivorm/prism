# Промпт внешнего ревью A: exp125 TB7b лестница r3 — провенанс+гейты+главные числа

РОЛЬ: внешний ревьюер. Ровно 4 вопроса (A1–A4), проза, без таблиц.
Объекты: `/home/survivor/work/prism/results/E16s/exp125_sb6_tb7b_ladder_r3.json`
(sha256 24dbbdb1c84e108c2c46ed901bae291f715903e627633bbf18fa60edd006aedd),
машина `experiments/e16/sb6_tb7b_ladder.py` (коммит 3f3e178 = HEAD),
источники `results/E16s/exp123_sb6_damage_split_r2.json`, `results/E16s/exp124_sb6_tb7b_pilot_r1.json`,
стор-манифест `/data/e16s_sb2/sb2_store_b4_manifest.json`, трек-БД `.trackio/prism.db`.

## ШАГ 0 (страховка от пустой доставки)
`cat /home/survivor/work/prism/docs/dynamic/PROMPT_TB7B_LADDER_RUN_REVIEW_A.md`
Пусто → написать «PROMPT_EMPTY» в файл результата и остановиться.

## МЕХАНИКА ВЫЖИВАНИЯ (обязательна)
1. ПЕРВЫМ вызовом создай файл результата `docs/dynamic/SB6_TB7B_LADDER_RUN_REVIEW_A.md`
   со скелетом: заголовок, 4 строки «A1: NOT_CHECKED» … «A4: NOT_CHECKED», «VERDICT: (заполнить)».
2. Дальше ЧИТАЙ ОДИН вопрос → СРАЗУ допиши его ответ (edit/append, 2–4 строки с числами).
   НЕ накапливай проверки в голове. НЕ делай широких таблиц.
3. Жёсткий бюджет: ≤ 14 команд всего. Команды кончились — дописывай «NOT_CHECKED» честно.
4. Последняя строка файла: `TB7B_LADDER_RUN_REVIEW_A_DONE`. Без неё ревью не считается.
Запрещены: изменение любых файлов кроме файла результата, git write, запуск прогонов, сеть.
Python — только bash heredoc.

## Вопросы
- **A1 провенанс:** sha256 артефакта; script_sha внутри == sha256(git show 3f3e178:script)
  == HEAD; store_sha256 == манифесту; в `.trackio/prism.db` (sqlite, только чтение) у run
  `exp125_tb7b_ladder_r3` финал status=ok при t≈6058.8 — сверь с meta.wall_s=6058.7.
  Замечу: stdout-лог r3 потерян (перезагрузка машины, OOM стороннего дыма) — оцени,
  достаточно ли trackio+артефакта как провенанса завершения.
- **A2 гейты (пересчёт из первичных чисел артефакта):** G-a=0; G-экв=0;
  гейт 5.1: |0.04557146859202159 − 0.04557| ≤ 3×1.603e-06 (допуск пересчитать из exp124:
  floor_head=1.603e-06); 5.2: nan_without_guard=True И guard_raises=True И assert bits>=2
  физически в e16s_sb2_extract.py (~167); 5.3: |Δdrift| randd4/rtn4≈2.53e-07 и
  randd2/rtn2≈5.36e-07 ≤ 1e-6; 5.4 nan_bits=[]; permd 0.0233 > 0; 5.5 D(rtn4)<D(rtn2).
- **A3 главные числа (пересчёт из nodes[].kl_eq_doc):** ρ_method(b4)=1−D_gptq4/D_rtn4
  (ожидается 0.837115), ρ_method(b2)=0.904507; Q4 ratio D_rtn4/D_gptq4=6.139293.
  В коде проверить парность bootstrap (общие resample-индексы для обеих сторон отношения).
- **A4 побочные числа:** exp124 (512 поз): KL(rtn4)=0.04309, KL(gptq4)=0.00153 (ratio 28.2×)
  vs r3 eq-doc: 0.04557 / 0.00742 (ratio 6.14×) — префикс и полный корпус согласованы
  как РАЗНЫЕ объекты (не противоречат); в Q4 публикуется полное число, не пилотное — проверить.

## Вердикт
PASS (публикуем как есть) / REVISE (что, одной строкой) / FAIL (числа неверны — какие).
