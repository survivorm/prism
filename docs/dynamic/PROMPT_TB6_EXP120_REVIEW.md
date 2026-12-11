Ты — внешний ревьюер ПРОГОНА E16s SB6 TB6 «геометрия каналов слоёв {3,11,23}» (exp120, r1, один CPU-прогон 21.6 с).
СКОУП: ~15 минут, 18 команд максимум. Сомнение → «не проверено» в NOTES. НЕ угадывай в пользу автора.

## ШАГ 0
`cat` этот файл. Пусто → «EMPTY_PROMPT STOP».

## Объект
- Артефакт: results/E16s/exp120_sb6_tb6_channel_geometry_r1.json (главное; meta.script_sha = 4b0bf96c...
  = коммит 2089d8d:experiments/e16/sb6_tb6_channel_geometry.py — сверь побайто:
  `sha256sum <(git show 2089d8d:experiments/e16/sb6_tb6_channel_geometry.py)`)
- Лог: logs/E16s/exp120_tb6_r1.log
- Спека: docs/dynamic/SB6_TB7_BITLADDER_SPEC.md, раздел TB6 (гейты O1–O12, K0–K3)
- TZ: docs/TZ_E16S_SB6.md §10 (предыдущий прогон exp121 — паритет: chord r 0.36/−0.11/0.35, oracle 0.92/0.89/0.98)

## Что проверить (по порядку)
1. Провенанс: script_sha ↔ коммит 2089d8d побайто; git_commit в артефакте; n=512 доков,
   30 748 позиций, seed 20261208 (артефакт vs лог).
2. Паритет с exp121: chord sum-normalization r (0.36/−0.11/0.35) и oracle (0.92/0.89/0.98)
   — артефакт обязан их дать; пересчитай из артефакта.
3. Логическая непротиворечивость вердиктов: per-pair verdicts (chord: NOT_ESTABLISHED ×3;
   oracle: COLLINEAR ×3) vs гейты (K2 r=0.943 — это что, какой пары/метрики?; K3 geom_ok 198/200).
   Строка лога «COLLINEAR=[...]» — список НЕ-GEOM_OK пар (скрипт печатает col = pairs with
   verdict != "GEOM_OK"): подтверди по коду строку вывода, и что в АРТЕФАКТЕ per-pair вердикты
   каноничные (labeling-ambiguity — MINOR, не FATAL, если артефакт не противоречит себе).
4. p_z (freescale) 0.0813/0.1570 — пересчитай z из r и k (r = 0.359, k=35 → z = r·sqrt((N−2)/(1−r²)),
   N = 512? уточни в коде, как считается; cluster-bootstrap vs обычный t — какой механизм в коде,
   согласован ли с TZ §10).
5. O10 band 382/400 и CI-covers-0 373/400 — что это за наблюдения (400 = ?), согласованы ли с
   определениями в TZ §10.
6. MDE80 (3:0.010454, 11:0.006772, 23:0.009429) — единицы (nat/поз?), откуда.
7. implications_for_r7: key `collinear_pairs` — содержимое = пары НЕ-GEOM_OK (both arms)?
   Последствие «joint cluster-bootstrap» зафиксировано до данных?
8. CJK: grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" в артефакте и логе.

## ФОРМАТ РЕЗУЛЬТАТА (файл docs/dynamic/SB6_TB6_EXP120_REVIEW.md)
Скелет создать ПЕРВЫМ.
# TB6 EXP120 REVIEW (r1)
## 1. Провенанс
## 2. Паритет с exp121 (пересчёт)
## 3. Вердикты и гейты (сверка)
## 4. Статистика (p_z, O10, MDE80)
## 5. Дефекты (FATAL/MAJOR/MINOR)
## NOTES
VERDICT: PASS|REVISE|FAIL
TB6_EXP120_REVIEW_DONE

Финальная строка файла И вывода: TB6_EXP120_REVIEW_DONE.
ЗАПРЕЩЕНО: править артефакты/код; запуск экспериментов; git-записи. Python — через bash heredoc.
