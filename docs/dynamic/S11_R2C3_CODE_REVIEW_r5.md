# S11 r2c.3 — code review, РАУНД R5 (инкрементальный: фикс slug/WAIT_ONLY в T4-обёртке)

Reviewer: внешний, раунд 5. Предмет: единственный файл `tools/kaggle_s11_r2c_full.sh`
(r4 фиксировал `652f24ec17a6d512`; сейчас `e5cf67e0adf06d3c`) — заявлены 4 пункта фикса
инцидента 30.11 (обёртка поллила базовый slug `prism-phi-s11-r2c-full`, реальный —
`…-t4-bf16`; kernel был RUNNING, статус отдавал Permission denied).
Модели не грузились; файлы репо не менялись (вся работа — копии/шим-харнесс в `/tmp/r5chk`);
основной лонч не тронут (см. §7), kernel не пушился (см. §4).

## P0 sha256 (до ревью / в середине / после — совпали)

```
e5cf67e0adf06d3c  tools/kaggle_s11_r2c_full.sh                        (промт: e5cf67e0adf06d3c) OK
7a2d2dd0fd7abf20  tools/phi_s11_artifact_check.py                     (промт: 7a2d2dd0fd7abf20) OK
f0acffdeb73acad2  tools/phi_s11_analysis.py                           (промт: f0acffdeb73acad2) OK
f28b02020a7f5a9e  experiments/_audit_checks/s11_machine_regression.py (промт: f28b02020a7f5a9e) OK
374f8ac2d74523a7  experiments/_audit_checks/phi_s11_importance.py     (промт: 374f8ac2d74523a7) OK
db3c5e36fab7d733  experiments/_audit_checks/s11_pilot_merge.py        (промт: db3c5e36fab7d733) OK
e7ae4e8348e38414  experiments/_audit_checks/phi_s11_pilot_r2c.py      (промт: e7ae4e8348e38414) OK
b10565b5724a071c  experiments/_audit_checks/s11_units.py              (промт: b10565b5724a071c) OK
```

Побочных изменений нет (см. §7). CJK-гейт по файлу правки: `grep -nP "[\x{3000}-\x{9fff}…]"` → пусто.

---

## 1. Дифф — только заявленные 4 пункта (насколько это восстановимо)

Байтового диффа `652f24ec17a6d512` → `e5cf67e0adf06d3c` нет: файл untracked, копии старой версии
на диске отсутствуют (поиск `find / -name kaggle_s11_r2c_full.sh` вне `tools/` — пусто; в agent-истории
`/tmp/pi-rtk-optimizer/history.db` — только `ls`/`cat` по push-логу). Тот же метод, что r2/r3/r4
(NOTE-6 r2): **реконструкция** «до» + проверка, что вне заявленных пунктов файл совпадает с
документированными фактами прежней версии + поведенческие замеры.

Реконструкция: `/tmp/r5chk/reverted.sh` = текущий файл с откатом ровно 4 пунктов
(снять pre-read блок; вернуть литерал `/tmp/kphi_s11r2c_full_push.log` в 3 местах push-блока;
снять post-push `AREF`-грep; снять `SKIP_PUSH`-ветку). `diff -u reverted current` → **2 хунка**
(`@@ -24,6 +24,17 @@`, `@@ -128,16 +139,23 @@`), т.е. все 4 пункта локализованы в двух местах
файла, ничего «лишнего» рядом не задето. Содержимое совпадает с заявленным:

| п. | код | подтверждение |
|---|---|---|
| 1 | `:27-35` `PLOG=` + `[[ -f ]]` + `grep -oP 'kaggle\.com/code/\K\S+' \| tail -1` + `REF="$AREF"` — **до** remote-чека (`:76-86`) | порядок проверен по номерам строк |
| 2 | `:37` `WAIT_ONLY=${S11_R2C_WAIT_ONLY:-0}`; `:79-86` RUNNING/QUEUED + `WAIT_ONLY=1` → `SKIP_PUSH=1`, иначе `exit 3` | матрица §3 |
| 3 | `:32` единый `PLOG`; после push `:155-156` пере-резолв `REF`; литерала в push-блоке больше нет | `grep -c 'kphi_s11r2c_full_push'` → 1 |
| 4 | `SKIP_PUSH`-ветка стоит **после** сборки/CJK (`:142`), поэтому сборка в wait-only выполняется | `S11R2C_T4_WAIT` → `SHA_STAGE=…` → `собрано: …` → `wait-only: …` (live, §4) |

Инварианты прежней версии на месте: `NM_GPT2/OPT/SMOL=26/40/40` (`:43-45`), `docs_ok` через `NM_*`
(`grep -n '\b18\b'` → пусто), мёртвого `[[ $? -ne 0 ]]` нет, ALREADY-ветка `:66-73` (sha+platform+marker,
`exit 2`), wait-цикл `:161-173` (`DEADLINE=34200`, `sleep 120`, `COMPLETE`/`ERROR|FAILED|CANCEL`/timeout),
pull 2 попытки (`:178-182`, `timeout 600`), ok-check конъюнкция (`:186-200`), коды 0/2/3/1.

## 2. `bash -n`

`bash -n tools/kaggle_s11_r2c_full.sh` → rc 0. Dry-run (с шимом, сеть не трогается):
`S11_R2C_WAIT_ONLY=1 … --dry-run` → `S11R2C_T4_WAIT` + `SHA_STAGE=4ca4ee2bfff5b6ba` +
`dry-run: ref=voroninmichael/prism-phi-s11-r2c-full-t4-bf16` + `S11R2C_T4_DRY_OK`, rc=0.

## 3. Поведенческая матрица (шим `kaggle`: логирует вызовы, `push` по умолчанию отказывает)

Харнесс `/tmp/r5chk/prism` = копия скрипта с переопределяемыми `PLOG`/`KDIR` (проверено:
`diff` копии против репо-файла — идентичны, кроме двух подстановок); шим логирует каждый вызов.

| # | режим | remote | ожидание | факт (rc / вызовы шима) |
|---|---|---|---|---|
| A | WAIT_ONLY=1 | RUNNING | WAIT, без push | `S11R2C_T4_WAIT … RUNNING`, push НЕ вызывался (killed by timeout) |
| A2 | WAIT_ONLY=1 | QUEUED | WAIT, без push | `S11R2C_T4_WAIT … QUEUED`, push НЕ вызывался |
| B | WAIT_ONLY=0 | RUNNING | BUSY exit 3 | rc=3, `S11R2C_T4_BUSY`, push НЕ вызывался |
| D | WAIT_ONLY=1 | COMPLETE | push (ядра нет) | push вызван → **см. MAJOR-2** |
| E | FINAL валиден | — | ALREADY exit 2 до статуса | rc=2, `S11R2C_T4_ALREADY`, шим не вызывался |
| F1 | push ok + output good | COMPLETE | OK rc=0 | rc=0, `S11R2C_T4_OK … r2c_docs={26,40,40}`, post-push status — уже по `…-t4-bf16` (п.3 работает) |
| F2 | output `gpt2=26`, `NM_GPT2=18` | COMPLETE | FAIL json_invalid rc=1 | rc=1, `S11R2C_T4_FAIL json_invalid` (`NM_*` реально прокинуты) |
| G | — | ERROR | FAIL rc=1 | rc=1, `S11R2C_T4_FAIL ERROR` |
| C | WAIT_ONLY=1 | статус нечитаем (Permission denied), PLOG есть | ждать/отказ | **push вызван 2×** → **MAJOR-1** |
| C0 | WAIT_ONLY=1 | то же, PLOG отсутствует | ждать/отказ | **push вызван 2×** → **MAJOR-1** |

## 4. Wait-only на живом файле (сеть — только чтение; push физически невозможен)

Взял репо-файл дословно; в `PATH` шим, который `status`/`output` делегирует реальному CLI,
а `kernels push` перехватывает (`SHIM2_PUSH_INTERCEPTED`). `timeout 90`:

```
S11R2C_T4_WAIT (на Kaggle уже RUNNING) — жду без ре-пуша
SHA_STAGE=4ca4ee2bfff5b6ba
собрано: cell1=14 строк, cell2=1760 строк, sha_stage=4ca4ee2bfff5b6ba
wait-only: сборка и push пропущены (kernel уже RUNNING)
01:56:47 state=RUNNING
rc=124 (timeout — процесс в wait-цикле)
shim2: kernels status voroninmichael/prism-phi-s11-r2c-full-t4-bf16   (×2, оба раза реальный slug)
```

`kaggle kernels push` **не вызывался** → версия kernel осталась 1. Провенанс: `/tmp/kphi_s11r2c_full_push.log`
до и после — `a78e5eae7d072355` (407 B, mtime 01:04:31, «Kernel version 1 successfully pushed … -t4-bf16»);
push-лог переписывается только на push (`>"$PLOG"`). `kaggle kernels status …-t4-bf16` до и после —
`KernelWorkerStatus.RUNNING`. «pushed»-строки в выводе нет. Свой тестовый процесс не осталось
(`rc=124`, pgrep пусто). Резервная копия лога — `/tmp/r5chk/plog_backup.log` (побайтово равна, не понадобилась).

## 5. Slug-парсинг

```
$ grep -oP 'kaggle\.com/code/\K\S+' /tmp/kphi_s11r2c_full_push.log | tail -1
voroninmichael/prism-phi-s11-r2c-full-t4-bf16
$ kaggle kernels status voroninmichael/prism-phi-s11-r2c-full-t4-bf16   → KernelWorkerStatus.RUNNING
$ kaggle kernels status voroninmichael/prism-phi-s11-r2c-full           → Permission 'kernels.get' denied
```
Совпадает; режим отказа базового slug воспроизведён дословно. Circular-проверки нет: реальный slug
подтверждён независимо (живой статус) и URL'ом из push-лога.

---

## MAJOR-1 (блокирует повторный запуск обёртки): `WAIT_ONLY=1` не защищает от **нечитаемого** статуса → push в идущий kernel

Guard'ом покрыт только случай `RSTATE ∈ {RUNNING, QUEUED}`. Если статус не парсится
(`RSTATE=""` — ровно сценарий, ради которого делался фикс: неверный slug → Permission denied;
а также сеть/токен/`timeout 120`), управление проваливается в сборку и **в push** — в wait-only режиме.
Замер (таблица §3, C и C0): `SHIM_CALL: kernels push …` дважды; rc — push-цикл. С PLOG'ом и без него
поведение одинаково: `WAIT_ONLY` не влияет ни на одну ветку, кроме `if RSTATE==RUNNING|QUEUED`.

Усиление: redirect push'а — тот же файл, что источник `REF` (`:148` `>"$PLOG"`), поэтому неудачная
попытка **затирает** URL (`plog_C.log` после отказа шима: 78 B, URL нет) → следующий перезапуск
получает `AREF=""` → `REF` = базовый slug → статус Permission denied → снова push. Самоусиливающийся
канал: единственная защита от повторного пуша разрушается именно в момент, когда она нужна.

Текущий лонч не задет (PLOG цел, `REF` резолвится, статус читается). Но обёртку перезапускают после
каждого обрыва ssh/сессии — то есть попадание в эту ветку вероятностное, а цена — новая версия
kernel поверх RUNNING 9-часового прогона (и потеря провенанса slug'а).

Минимальный патч (после `:78`, до BUSY-ветки) + отдельный лог для push:

```bash
if [[ "$WAIT_ONLY" == "1" && -z "$RSTATE" ]]; then
  echo "S11R2C_T4_WAIT_UNKNOWN (статус не читается: ${REMOTE:0:120}) — wait-only: не пушу"; exit 3
fi
PUSHLOG=/tmp/kphi_s11r2c_full_last_push.log   # redirect push'а — сюда, PLOG — append по факту успеха
```

## MAJOR-2 (pre-existing, но теперь несущий): wait-only не умеет «COMPLETE без локального артефакта» → новый 9 h push

Найдено при прогоне матрицы (D): `WAIT_ONLY=1`, remote `COMPLETE`, локального `FINAL` нет →
скрипт идёт в обычный путь и **пушит новую версию** (полный rerun ~9 h, квота GPU), вместо того чтобы
забрать готовый output. Практический сценарий: обёртка умерла/упала после COMPLETE (обрыв сессии,
`SIGKILL`, любой FAIL до pull — в т.ч. MAJOR-1-инцидент) → перезапуск «чтобы дотянуть результат»
запускает второй полный прогон. Для WAIT_ONLY-режима нужен resume-путь:

```bash
if [[ "$WAIT_ONLY" == "1" && "$RSTATE" == "COMPLETE" ]]; then SKIP_PUSH=1; SKIP_WAIT=1; fi
# wait-цикл:  [[ ${SKIP_WAIT:-0} == 1 ]] || while … done
```

## MINOR / NOTE (не блокируют)

1. **MINOR-1 (`:143`)**: сообщение «wait-only: сборка и push пропущены» неверно по факту — сборка
   выполняется (перед ним печатаются `SHA_STAGE=…`/`собрано: …`). Отрицание собственного замера;
   править текст («push пропущен; сборка выполнена как sanity-чек»).
2. **MINOR-2 (промт п.4 vs код)**: заявлено «sanity-чек, что текущие файлы дают тот же stage-sha, что
   у идущего kernel», но код проверяет только `cell2_sha == sha_stage` (shell↔builder). Сверки с
   `PHI_STAGE_SHA` идущего kernel в коде нет и источника для неё нет (KDIR пересобирается). Сегодня
   равенство подтверждено внешне: `4ca4ee2bfff5b6ba` = значение из r2-ревью и из live-лога, исходники
   (stage `374f8ac2d74523a7`) не менялись → concat детерминирован. Рекомендация: сохранять
   `cp -a "$KDIR" "$KDIR.pushed"` после успешного push — тогда сверка станет настоящей.
3. **MINOR-3 (`:81`)**: в wait-only не печатается `ref=$REF` — при инциденте именно slug был слепой
   зоной; добавить `ref=$REF` в строку WAIT.
4. **MINOR-4 (`:145`)**: `KDIR` общий, без lock; параллельный инстанс делает `rm -rf` под ногами
   (в моём живом прогоне §4 пересобрал `/tmp/kphi_s11_r2c_full`; `kernel.ipynb` побайтово тот же
   `76ed6a82…`, изменился только `id` в metadata — на базовый slug → резолвнутый; на идущий kernel
   не влияет, но параллельные запуски вообще не защищены).
5. **MINOR-5 (pre-existing, сохраняется)**: шапка «потолок 9 h» при `DEADLINE=34200` (9.5 h) и
   BUDGET 32400 (9 h); `:201` «копировано в $FINAL» без `cp` (NOTE-1 r2) — не менялось.
6. **NOTE (таймлайн, для протокола)**: файл обёртки mtime `01:44:06`, процесс-обёртка
   (`pid 1056653`) стартовал `01:44:30`, т.е. файл правился **до** старта текущего инстанса —
   риска «дочитывания изменённого bash-скрипта» на этом прогоне нет. Правки по MAJOR-1/2 применять
   только **после** выхода обёртки (редактирование файла под работающим bash ломает дочитывание хвоста).

## 7. Побочные эффекты и состояние живого прогона

- Остальные 7 файлов «не должны меняться»: sha совпали до/в середине/после ревью (таблица выше).
- Основной лонч жив: `1056651` (родитель) + `1056653` (обёртка, `S`-состояние, CPU 00:00:00 — спит в
  `sleep 120`), `/tmp/s11_main_t4.log` = 5 строк, последняя `01:44:35 state=RUNNING` (строки
  печатаются только при смене состояния — молчание ожидаемо).
- Kernel: `prism-phi-s11-r2c-full-t4-bf16` — `RUNNING` до и после всех проверок, версия 1 (push не
  выполнялся ни разу; см. §4).
- Мои артефакты — только `/tmp/r5chk/*` (харнесс, шимы, логи) + пересборка `/tmp/kphi_s11_r2c_full`
  (побайтово тот же notebook). Файлы репо не менялись, кроме этого ревью.

## Итог

Фикс по существу верный и работает в живом режиме: slug резолвится из push-лога, wait-only не пушит
при RUNNING/QUEUED, сборка/sha-assert сохраняются, ALREADY/wait/pull/ok-check не задеты (поведенчески
подтверждено матрицей). Но guard нового режима неполон ровно в мотивирующем сценарии инцидента
(нечитаемый статус → push; MAJOR-1) и wait-only не имеет resume-пути для COMPLETE (повторный 9 h push;
MAJOR-2). Оба — про перезапуск обёртки; текущий прогон ими не затронут.

VERDICT: REVISE
REVIEW_R2C3_DONE
