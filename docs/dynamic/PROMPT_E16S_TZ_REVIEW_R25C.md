# Микро-ревью E-16s r15 (r25c) — воспроизвести 2 атаки на ЖИВОМ файле

Ты — ревьюер. Ничего не коммить, в репозитории ничего не править (см. п.3).

Объект: `experiments/_audit_checks/e16s_machine_totality.py` в `/home/survivor/work/prism`.
Живой sha256 обязан быть `65fa16ea9d266b80426035a734138207a7c1a37a8d8f854c19785756d2ef48da`
(внутри `SUBREV = 'r15'`). Если sha другой — STOP, написать это и закончить.
ТЗ гейта: `docs/dynamic/TZ_E16s.md` (в нём маркер `E16S_TZ_r15_DRAFT`).

ГЛАВНОЕ: НЕ читать и НЕ использовать `/tmp/r25` — там копия СТАРОЙ ревизии r14, ревью по ней
недействительно (так уже потрачено одно ревью).

## Шаг 1. Базовая линия
```
cd /home/survivor/work/prism
sha256sum experiments/_audit_checks/e16s_machine_totality.py
E16S_MACHINE_OUT=/tmp/r25c_base.json python3 experiments/_audit_checks/e16s_machine_totality.py | tail -3
```
Ожидается `GATE: PASS []`. Если не PASS — STOP и записать вывод.

## Шаг 2. Две инъекции (каждая — правка живого файла + прогон + восстановление)
Перед каждой: `cp experiments/_audit_checks/e16s_machine_totality.py /tmp/r25c_bak.py`
После каждой: `cp /tmp/r25c_bak.py experiments/_audit_checks/e16s_machine_totality.py` и
`sha256sum` — sha снова `65fa16ea…`.

A1 — кусочная формула в теле `th()`: заменить строку, где `b_eq` получает
`min(CLAMP_HI, max(CLAMP_LO, SLOPE * mde['V1']))`, на
`(lambda _x: _x - 0.005 if 0.045 <= mde['V1'] < 0.055 else _x)(min(CLAMP_HI, max(CLAMP_LO, SLOPE * mde['V1'])))`.
Прогон: `E16S_MACHINE_OUT=/tmp/r25c_a1.json python3 experiments/_audit_checks/e16s_machine_totality.py | tail -3`.
Вопрос: ловится ли (`GATE: FAIL` с `clamp_impl_mismatch`) или проходит (`PASS`) — дыра.

A2 — строка чейнджлога как живой claim в §7.0 ТЗ. В `docs/dynamic/TZ_E16s.md` (сначала `cp` его в
`/tmp/r25c_tz_bak.md`) после первого вхождения `INSTRUMENT_TOO_COARSE(mde=` до конца строки добавить
строку: `| r14 §2 | `machine_subrevision=r15`; допустим кап `mde_V1 > 0.20` |`.
Прогон тот же; затем восстановить ТЗ из бэкапа и `sha256sum` оба файла.
Вопрос: `FAIL` ли (какой код) или `PASS` — дыра.

## Шаг 3. Результат
Файл `docs/dynamic/E16S_TZ_REVIEW_r25c.md`, ≤40 строк:
шапка (объект + оба sha), по каждому из A1/A2 — одна строка «ловится: FAIL `<код>`» / «НЕ ловится: PASS»,
последняя строка ровно:
E16S_TZ_REVIEW_r25c_DONE
Никаких рассуждений о других проверках, никаких «не проверено» — только эти два прогона и факты.
