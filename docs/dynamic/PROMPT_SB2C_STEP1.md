# ШАГ 1 (механический): скелет машины `e16s_sb2c`

Каталог: `/home/survivor/work/prism`. Сделай РОВНО это, ничего больше:

1. `cp experiments/e16/e16s_sb2b_relation.py experiments/e16/e16s_sb2c_relation.py`
2. В новом файле замени только идентификаторы:
   - `e16s_sb2b` → `e16s_sb2c` (в docstring/`machine`),
   - `"r3"` в `machine_subrevision` → `"c1"`,
   - маркер `SB2B_RELATION_R3_DONE` → `SB2C_RELATION_C1_DONE`,
   - дефолтный путь выхода `sb2b_relation_r3.json` → `sb2c_relation_c1.json`,
   - дефолтный путь эталона (там, где читается артефакт SB2b r3 для якорей) → не меняй.
3. Добавь CLI-флаг `--ref-r3` (по умолчанию `results/E16s/sb2b_relation_r3.json`), сохрани его в
   `args` и **пока никуда не используй** (только пробросить в `main`, чтобы `--help` его показывал).
4. Проверь: `python3 experiments/e16/e16s_sb2c_relation.py --help | head -20` — флаг виден, rc=0;
   `python3 -c "import ast;ast.parse(open('experiments/e16/e16s_sb2c_relation.py').read())"` — rc=0;
   `diff <(sed -n 1,50p experiments/e16/e16s_sb2b_relation.py) <(sed -n 1,50p experiments/e16/e16s_sb2c_relation.py)`
   — покажи diff в отчёт.
5. Не трогай `results/`, `logs/`, ТЗ, другие файлы. Не запускай прогоны.

Отчёт: ≥5 строк — sha256 нового файла, вывод `--help | head`, diff шапки, `EXEC_DONE` последней строкой.
