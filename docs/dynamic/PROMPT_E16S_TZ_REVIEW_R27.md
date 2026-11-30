# Ревью E-16s r16 (r27) — проверка правок по r26 + 3 измеримых вопроса

Ты — ревьюер. В репозитории `/home/survivor/work/prism` НИЧЕГО не править и не коммитить; все прогоны —
на копии дерева в `/tmp/r27` (как ниже). Чисел из памяти не брать: каждое утверждение — из строки вывода.

## Объекты (sha сверять ДО начала, при расхождении — STOP)
- `experiments/_audit_checks/e16s_machine_totality.py` = `69eae7593d1c59d25c115f68664f8f879c81d3fafe87e43b6f702c6a5dc4b21a` (`SUBREV='r16'`)
- `docs/dynamic/TZ_E16s.md` = `958ee1a566528bf663582677cd7b411a90fda29bb2654e4f38170781328296eb` (маркер `E16S_TZ_r16_DRAFT`)
- `results/E16s/machine_totality_r16.json` = `17963e1f72ca1bb14b754b8f8c172a8f9a6ee34703713f765415c938d56247ea`

## Копия для прогонов
```
rm -rf /tmp/r27 && mkdir -p /tmp/r27/{experiments/_audit_checks,docs/dynamic,tools}
cp /home/survivor/work/prism/experiments/_audit_checks/e16s_machine_totality.py /tmp/r27/experiments/_audit_checks/s.py
cp /home/survivor/work/prism/docs/dynamic/TZ_E16s.md /tmp/r27/docs/dynamic/
cp /home/survivor/work/prism/tools/artifact_io.py /tmp/r27/tools/
cd /tmp/r27 && E16S_MACHINE_OUT=/tmp/r27/x.json python3 -u experiments/_audit_checks/s.py | tail -2
```
Ожидается `GATE: PASS []`; в `x.json` `script_sha` не должен совпасть с объектом (копия) — это норма, прочие
поля — как в объекте.

## Вопрос 1. Правка r26 МАЖОР-1 (мёртвая ветка `cap_below_lower_knee`)
На копии: в ОБА словаря капов (`CEIL` и `PUBLISHED_CAPS`) поставить `'V1': 0.01` (ниже колена `0.02/1.5`)
— прогон; затем то же с `'ret': 0.01`; каждую правку откатывать из объекта (`cp` копии обратно).
Ответить числами: сколько раз встречается `cap_below_lower_knee/V1`, сколько `cap_below_lower_knee/ret`.
Контроль направления (обязателен): `'V1': 0.014` (ВЫШЕ колена `0.0133`) — код обязан НЕ появляться.

## Вопрос 2. Правка r26 МИНОР-1 (записи в «Границы» дока)
Открыть `docs/dynamic/E16S_MACHINE_TOTALITY.md`, раздел «Границы»: есть ли (а) правило «усечение — только
для `QUOTED`, прочие производные — `round`» и (б) запись «гейт читает только ТЗ, док вне гейта».
Ответить: обе есть / нет такой-то (цитата первой строки пункта).

## Вопрос 3. Правка r26 МИНОР-2 (§9 trackio) и обещание пары
В `docs/dynamic/TZ_E16s.md` §9: есть ли живое `revision=r3` рядом с `machine_subrevision`, и как теперь
записан trackio `revision` (цитата). В §7.0 строка V1 п.5: где, по тексту, печатается пара
`(mde_V1, base_ret)` (цитата).

## Результат
Файл `docs/dynamic/E16S_TZ_REVIEW_r27.md`, ≤35 строк: шапка с тремя sha, по каждому вопросу — 1–3 строки
факта (для вопроса 1 — три числа + контроль), первая строка `Вердикт: PASS|REVISE|FAIL` (PASS только если
ветка жива на V1, дубликата нет, контроль не ложно-сработал, обе записи в «Границах» на месте, живого
`revision=r3` нет). Последняя строка ровно:
E16S_TZ_REVIEW_r27_DONE
