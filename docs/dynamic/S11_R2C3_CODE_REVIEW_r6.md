# S11 r2c.3 — code review, РАУНД R6 (верификация фиксов r5 в T4-обёртке)

Reviewer: внешний, раунд 6 (инкрементальный). Предмет: `tools/kaggle_s11_r2c_full.sh`
`e5cf67e0adf06d3c` → `b248812fa47a9a92`. Модели не грузились; файлы репо не менялись
(вся работа — `/tmp/r6chk/*`); push kernel'а не выполнялся (см. §6); pid 1056653 жив (§3).

## 0. sha256 до/в середине/после ревью

```
b248812fa47a9a92  tools/kaggle_s11_r2c_full.sh                        (промт: b248812fa47a9a92) OK
e7ae4e8348e38414  experiments/_audit_checks/phi_s11_pilot_r2c.py      (промт) OK
374f8ac2d74523a7  experiments/_audit_checks/phi_s11_importance.py     (промт) OK
b10565b5724a071c  experiments/_audit_checks/s11_units.py              (промт) OK
db3c5e36fab7d733  experiments/_audit_checks/s11_pilot_merge.py        (промт) OK
f0acffdeb73acad2  tools/phi_s11_analysis.py                           (промт) OK
7a2d2dd0fd7abf20  tools/phi_s11_artifact_check.py                     (промт) OK
f28b02020a7f5a9e  experiments/_audit_checks/s11_machine_regression.py (промт) OK
```

CJK-гейт по файлу правки: `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"` → пусто.

---

## 1. Дифф e5cf67e0 → b248812f — БАЙТОВЫЙ, без реконструкции

В отличие от r2–r5 (NOTE-6 r2: «до» восстанавливалось реконструкцией), здесь старая версия
доступна **физически**: живой инстанс держит её inode открытым. Снято read-only:

```
$ cat /proc/1056653/fd/255 > /tmp/r6chk/old_live.sh     (rc=0, 11140 B)
$ sha256sum old_live.sh → e5cf67e0adf06d3c1baf6674c12c608e3c199705154c952270e77a6d349972f1
```
sha совпал с промтом **точно** → дифф считается по реальному «до», а не по копии.
`diff -u old_live.sh current` → 6 хунков, 123 строки; всё в заявленных местах:

| хунк | строки (новые) | содержимое | пункт |
|---|---|---|---|
| `@@ -9,13 +9,19` | 12–24 | шапка: `9 h` → `9.5 h`; блок про `S11_R2C_WAIT_ONLY`; список строк/кодов (добавлены WAIT/WAIT_UNKNOWN/RESUME/DRY_OK, `3 = BUSY/неизвестный статус`) | 4 (док) |
| `@@ -27,9 +33,10` | 35–39 | `PUSHLOG=…last_push.log`; комментарий про «push-redirect не затирает URL» | 2 |
| `@@ -73,17 +80,27` | 83–103 | `WAIT_UNKNOWN`-guard (85–89) перед BUSY; `ref=$REF` в WAIT/BUSY; RESUME-блок `SKIP_PUSH=1; SKIP_WAIT=1` (99–103) | 1, 3, MINOR-3 |
| `@@ -140,17 +157,22` | 159–176 | текст MINOR-1; push-redirect в `$PUSHLOG` (167–169); `cat "$PUSHLOG" > "$PLOG"` только по успеху (174); `cp -a "$KDIR" "$KDIR.pushed"` (175) | 2, MINOR-1/2 |
| `@@ -158,6 +180,9` | 183–185, 199 | `if SKIP_WAIT` → `NEW="COMPLETE"` / `else` … `fi` вокруг wait-цикла | 3 |
| `@@ -198,6 +224,7` | 227 | комментарий «`$JSON` и `$FINAL` — один и тот же путь» | п.5 (см. ниже) |

Не тронуто (проверено диффом и исполнением): ALREADY-чек (sha+platform+marker, `exit 2`),
`NM_GPT2/OPT/SMOL=26/40/40` и `docs_ok` через них, CJK-гейт, `--dry-run`, pull (2 попытки,
`timeout 600`), ok-check-конъюнкция, `DEADLINE=34200`, `sleep 120`, коды 0/2/3/1.

Две неточности **промта** (не кода):
1. **Пункт 5 не соответствует диффу**: `cp "$JSON" "$FINAL"` в `e5cf67e0` отсутствовал (это и был
   r5 MINOR-5: «`:201` "копировано в $FINAL" без `cp`»). Фактически добавлена одна строка
   комментария; удалять было нечего. Хвост pull-секции в обеих версиях идентичен кроме этой строки.
2. Шапка `9 h` → `9.5 h` — не в списке 5 пунктов, но это исправление pre-existing расхождения
   (MINOR-5 r5: `DEADLINE=34200` = 9.5 h), фактически верное.

## 2. `bash -n`

`bash -n tools/kaggle_s11_r2c_full.sh` → rc 0 (и для харнесс-копии, §4).

## 3. Живой инстанс — rename-свап подтверждён, дочитывание безопасно

```
1056651  bash -c … env S11_R2C_WAIT_ONLY=1 bash tools/kaggle_s11_r2c_full.sh >> /tmp/s11_main_t4.log
1056653  bash tools/kaggle_s11_r2c_full.sh          S-состояние, wchan=do_wait, ELAPSED 27 мин
/proc/1056653/fd/255 -> /home/…/tools/kaggle_s11_r2c_full.sh (deleted)   ← старый inode
/proc/1056653/fdinfo/255: pos=9414 из 11140 B
/tmp/s11_main_t4.log (5 строк): последняя 01:44:35 state=RUNNING; строка 4 —
  «wait-only: сборка и push пропущены» = ТЕКСТ СТАРОЙ ВЕРСИИ (MINOR-1) ⇒ процесс исполняет старый текст
```

Содержимое fd = sha `e5cf67e0…` (§1) ⇒ rename-свап не «сломал» инстанс: открытый fd держит
старый inode. Байт 9414 = начало `# --- 5. output + проверки`, т.е. остаток к чтению — pull-секция.
Проверено, что это неважно даже при теоретически смешанном чтении: `sed -n '/^DEADLINE=/,/"COMPLETE" \]\]/p'`
старого и нового → **идентичны**; pull+check-секция → разница ровно одна строка-комментарий.
Инстанс не тронут (не убивался, `kill` не посылался).

## 4. Поведенческая матрица по НОВОМУ файлу (шим `kaggle`, `sleep`→noop)

Харнесс: `/tmp/r6chk/prism/tools/kaggle_s11_r2c_full.sh` = репо-файл с 5 подстановками путей
(PLOG/PUSHLOG/KDIR/OUTBASE/pull.log); `diff` к репо-файлу — только эти подстановки. Шим логирует
каждый вызов и **push по умолчанию отказывает** (`SHIM_PUSH_RC=1`); `sleep` — noop (иначе 2×60 с
на итерацию). Логи — `/tmp/r6chk/logs/*.out|.calls`.

| # | режим | remote | ожидание | факт |
|---|---|---|---|---|
| A | WAIT_ONLY=1 | нечитаем (Permission denied), PLOG есть | отказ, push=0 | rc=**3**, `S11R2C_T4_WAIT_UNKNOWN … не пушу`, push_calls=**0**, PLOG sha `a78e5eae` до/после |
| A2 | WAIT_ONLY=1 | нечитаем, PLOG **нет** (REF = базовый slug) | отказ, push=0 | rc=3, WAIT_UNKNOWN, push=0, PLOG не создан |
| B | WAIT_ONLY=1 | RUNNING | WAIT+ref, сборка, push=0 | `S11R2C_T4_WAIT (… RUNNING, ref=…-t4-bf16)`, `SHA_STAGE=4ca4ee2bfff5b6ba`, `собрано: …`, `wait-only: push пропущен (сборка выполнена как sanity-чек), kernel уже RUNNING, ref=…`, push_calls=0 |
| C | WAIT_ONLY=1 | COMPLETE, затем RUNNING | RESUME → сразу pull | rc=**0**, `S11R2C_T4_RESUME (…, ref=…)`, **status_calls=1** (второй вызов, отдающий RUNNING, не состоялся ⇒ SKIP_WAIT реально работает), push_calls=0, pull 1×, `S11R2C_T4_OK … r2c_docs={26,40,40}` |
| D | default | RUNNING | BUSY rc=3 | rc=3, `S11R2C_T4_BUSY (… RUNNING, ref=…)`, push=0, status_calls=1 (сборки нет) |
| E | default | COMPLETE, push rc=1 | FAIL push, PLOG цел | rc=1, `S11R2C_T4_FAIL push` (2 попытки), push_calls=2, **PLOG sha `a78e5eae` до и после**, URL на месте; PUSHLOG = 36 B мусора (туда и надо) |
| F | default | COMPLETE, push ok | OK rc=0 | rc=0, `pushed … (версия version 2)`, `S11R2C_T4_OK …`, PLOG перезаписан из PUSHLOG (`a78e5eae`→`aa7d5a64`, URL сохранён), снапшот `kdir.pushed` создан |
| H | WAIT_ONLY=1 + валидный FINAL | — | ALREADY rc=2 до статуса | rc=2, `S11R2C_T4_ALREADY 399598566815f2d8`, shim не вызывался |
| I | WAIT_ONLY=1 + `--dry-run` | RUNNING | DRY_OK | rc=0, `dry-run: … ref=…-t4-bf16`, `S11R2C_T4_DRY_OK` |
| J | default, `NM_GPT2=18`, артефакт 26 | COMPLETE | FAIL json_invalid rc=1 | rc=1, `S11R2C_T4_FAIL json_invalid: … r2c_docs={'gpt2-124M': 26, …}` (`NM_*` реально прокинуты) |

**Контроли на СТАРОЙ версии** (проверка, что тесты чувствительны — иначе PASS ничего не стоит):

| контроль | факт |
|---|---|
| C0_old: `e5cf67e0` + WAIT_ONLY=1 + нечитаем | push_calls=**2**, `S11R2C_T4_FAIL push`, и **PLOG затёрт**: `a78e5eae`→`cb8139e1`, `url_now` пусто ⇒ воспроизведены ОБЕ половины MAJOR-1 |
| D_old: `e5cf67e0` + WAIT_ONLY=1 + COMPLETE | push_calls=**2** ⇒ воспроизведён MAJOR-2 |

Все пять требуемых пунктов чек-листа закрыты: WAIT_UNKNOWN (A/A2), WAIT+ref+сборка (B),
RESUME+SKIP_WAIT (C), BUSY (D), PLOG-целостность при неудачном push (E, checksum до/после).
Реального `kaggle kernels push` не было ни в одном тесте (§6).

## 5. Slug-инцидент

```
$ grep -oP 'kaggle\.com/code/\K\S+' /tmp/kphi_s11r2c_full_push.log | tail -1
voroninmichael/prism-phi-s11-r2c-full-t4-bf16
$ kaggle kernels status voroninmichael/prism-phi-s11-r2c-full-t4-bf16
voroninmichael/prism-phi-s11-r2c-full-t4-bf16 has status "KernelWorkerStatus.RUNNING"
```
Совпадает; PLOG не менялся с 01:04 (407 B, `a78e5eae`). Цепочка «PLOG → REF → статус» замкнута
на верный slug, circular-проверки нет (статус — независимый источник).

---

## Вердикт по пунктам r5

### F-MAJOR-1 — RESOLVED
Обе половины закрыты и измерены. Guard `WAIT_ONLY=1 && -z "$RSTATE"` (86–89) стоит до BUSY-ветки:
A/A2 → `S11R2C_T4_WAIT_UNKNOWN`, rc=3, push_calls=0 (на старой версии тот же вход давал push_calls=2).
Redirect push'а в `PUSHLOG` + `cat "$PUSHLOG" > "$PLOG"` только по успеху: E → PLOG sha не изменился,
URL на месте, тогда как старая версия теряла URL (`cb8139e1`, пусто). Самоусиление разорвано.

### F-MAJOR-2 — RESOLVED
C: RESUME-ветка + `SKIP_WAIT` дают `status_calls=1` — дискриминирующий тест (второй `status`
отдал бы RUNNING, и без SKIP_WAIT процесс ушёл бы в 9.5-часовой цикл), pull выполняется сразу,
rc=0, push=0. Старая версия на том же входе пушила (D_old: push_calls=2).

### F-MINOR-1 — RESOLVED
Текст B: «push пропущен (сборка выполнена как sanity-чек), kernel уже RUNNING, ref=…» — совпадает
с фактом (перед ним реально печатаются `SHA_STAGE`/`собрано`).

### F-MINOR-2 — RESOLVED, с остатком (см. NEW-MINOR-2)
`cp -a "$KDIR" "$KDIR.pushed"` (175) выполняется после успешного push (F: снапшот создан).
Остаток: при повторном успешном push в том же окружении `cp -a` вкладывает новый каталог внутрь
существующего (`kdir.pushed/kdir/…`), см. NEW-MINOR-2.

### F-MINOR-3 — RESOLVED
`ref=$REF` присутствует в WAIT, BUSY, RESUME, а также в wait-only-строке (B, C, D).

### F-MINOR-4 — NOT-FIXED (как и заявлено)
`KDIR` по-прежнему без lock (общий `/tmp/…`). Задокументировано; параллельные инстансы не защищены.
Мой харнесс работал в своём KDIR (`/tmp/r6chk/state/kdir`), реальный `/tmp/kphi_s11_r2c_full`
не пересобирался (mtime 02:07, до ревью).

### F-MINOR-5 — частично RESOLVED
Шапка «потолок 9.5 h» теперь соответствует `DEADLINE=34200`. «копировано в $FINAL» осталось без
`cp`, но это верно (путь один) и теперь снабжено комментарием-пояснением. ОК.

---

## Новые находки

### NEW-MAJOR-1 (внесено фиксом MAJOR-2): resume-путь принимает артефакт ЧУЖОГО stage-sha с rc=0
Финальный ok-check (строки 213–224, гейт-конъюнкция — 221) никогда не сверял `stage_sha256_16` с локальным `$SHA_STAGE`
— это pre-existing свойство, но в обычном пути он безвреден: pull идёт с версии, которую только что
запушили, инвариант «sha совпадает» держится по построению. RESUME-ветка этот инвариант ломает:
тянет то, что сейчас COMPLETE на remote, — а это может быть версия, собранная из других исходников.
Замер (L): подсунут артефакт с `stage_sha256_16=deadbeefdeadbeef` (маркер/ошибки/сетка валидны),
локальный `SHA_STAGE=4ca4ee2bfff5b6ba`:

```
S11R2C_T4_OK sha_stage=4ca4ee2bfff5b6ba marker=S11_DONE errors={} r2c_docs={26,40,40} stage_sha=deadbeefdeadbeef
rc=0
```

rc=0/`S11R2C_T4_OK` + артефакт, скопированный в `results/kaggle_out/…/s11r2c.json`. Расхождение
видно в той же строке (`sha_stage=` vs `stage_sha=`), но машинный сигнал — успех; downstream
`tools/phi_s11_artifact_check.py` проверяет только **наличие** поля `stage_sha256_16`
(`grep -n stage_sha256_16` → строки 30 и 181, сверки с ожидаемым нет), т.е. второго гейта не
существует. При этом соседняя ALREADY-ветка в этом же файле ровно такой mismatch трактует как
«не подходит → пересборка» — поведение внутри одного файла несогласовано.
Текущего прогона не касается: remote-версия 1 собрана из тех же исходников
(`stage_sha256_16` = `4ca4ee2bfff5b6ba` — совпадает с локальным пересчётом в моих сборках A–L).
Патч (одна строка в конъюнкцию ok-check; передать `"$SHA_STAGE"` в heredoc как argv[5]):
```python
stage_ok = d.get("stage_sha256_16") == sys.argv[5]
ok = marker_ok and errors_ok and models_ok and docs_ok and stage_ok
```

### NEW-MINOR-1: RESUME-строка утверждает «локального артефакта нет», когда он есть (и только что отвергнут)
Замер (K): локальный FINAL с `platform=cpu:fp32`:

```
  локальный артефакт есть, но не подходит (… plat=cpu:fp32 …) — пересборка
S11R2C_T4_RESUME (remote COMPLETE, локального артефакта нет, ref=…) — тяну без пуша
```
Две соседние строки противоречат друг другу — тот же класс, что F-MINOR-1 r5. Предложение:
«…(валидного локального артефакта нет…)».

### NEW-MINOR-2: снапшот `kdir.pushed` при повторном push вкладывается сам в себя
Замер: 1-й успешный push → `kdir.pushed/{kernel.ipynb,kernel-metadata.json}`; 2-й успешный push
(F_rep3) → `kdir.pushed/kdir/{kernel.ipynb,…}` рядом со старыми файлами верхнего уровня, т.е.
снапшот «что реально ушло» становится двусмысленным (в верхнем уровне — прошлая версия), а его
смысл — именно сверка MINOR-2 r5. Фикс: `rm -rf "$KDIR.pushed"` перед `cp -a` (или
`cp -a "$KDIR/." "$KDIR.pushed/"`). На прогон не влияет (после push).

### NEW-MINOR-3: WAIT_ONLY=1 проваливается в push на ERROR/CANCELED (и на любом не перечисленном статусе)
Контракт в шапке: «`S11_R2C_WAIT_ONLY=1` — режим ожидания БЕЗ пуша». Guard'ы покрывают только
`""`(отказ), `RUNNING|QUEUED`(ждать), `COMPLETE`(resume); для остальных значений управление идёт
в push. Замер: WAIT_ONLY=1 + `ERROR` → push_calls=**2**; `CANCELED` → push_calls=**2**.
Функционально это «безопасно» (после ERROR на Kaggle ничего не идёт), но (а) противоречит
документированному контракту, (б) при супервизоре, перезапускающем обёртку в wait-only, даёт
необъявленный новый 9 h прогон, (в) любой будущий статус Kaggle (не из трёх имён) в wait-only
тоже приводит к push. Инвертировать allowlist:
```bash
if [[ "$WAIT_ONLY" == "1" ]]; then
  case "$RSTATE" in RUNNING|QUEUED|COMPLETE) ;; *) echo "S11R2C_T4_WAIT_UNKNOWN …"; exit 3 ;; esac
fi
```

## NOTE (не блокируют, к решению автора)

1. `cat "$PUSHLOG" > "$PLOG"` (174) не атомарен: при сбое `cat` PLOG обрезан до нуля (т.е. канал
   «PLOG → REF» снова теряется — ровно та деградация, которую чинили). Риск патологический
   (PUSHLOG исчезает между push и cat); по коду, не воспроизводилось. Дешёво: `cat "$PUSHLOG" > "$PLOG.tmp" && mv "$PLOG.tmp" "$PLOG"`.
2. Pre-existing: `rm -rf "$OUTBASE"` перед pull уничтожает «неподходящий» локальный артефакт без
   бэкапа (наблюдено в K: отвергнутый `platform=cpu:fp32` затёрт скачанным). Не менялось.
3. Провенанс-аномалия до ревью (для протокола, причина не установлена): в 02:05–02:07 пересобран
   реальный `/tmp/kphi_s11_r2c_full/kernel.ipynb` (mtime 02:07:08, sha `76ed6a82…` = та же сборка,
   что у живого инстанса) и перезаписан `/tmp/kphi_s11_r2c_full_pull.log` (43 B, хвост
   `x has status "KernelWorkerStatus.COMPLETE"`), при том что реальный статус ядра — RUNNING.
   Признаков реального push нет: `/tmp/kphi_s11_r2c_full_last_push.log` отсутствует, PLOG не менялся
   с 01:04 (`a78e5eae`). Источник COMPLETE-строки не установлен.

## 6. Побочные эффекты

- 7 «неприкосновенных» файлов: sha совпали до/в середине/после (§0). Файл правки — `b248812fa47a9a92`
  на старте и на финише.
- Реального `kaggle kernels push` не было: `/tmp/kphi_s11_r2c_full_last_push.log` отсутствует,
  `/tmp/kphi_s11_r2c_full_push.log` = `a78e5eae`, 407 B, mtime 01:04 (до ревью);
  `pgrep -af kaggle` → только обёртка 1056653/1056651; kernel `…-t4-bf16` = RUNNING до и после.
- Все мои артефакты — `/tmp/r6chk/*` (харнесс, шимы, матрица, копия старого inode, `plog_real.log`).
  Реальный `/tmp/kphi_s11_r2c_full` мной не пересобирался (KDIR подменён в харнессе).
- Живой инстанс не тронут; тестовые процессы не остались (§4, все `timeout`-прогоны завершены).

## Итог

Фиксы r5 сделаны по существу верно и подтверждены поведенчески, включая контроли на старой версии
(тесты чувствительны: старый файл на входах A/C реально пушил и терял URL). MAJOR-1 и MAJOR-2 —
RESOLVED, MINOR-1/3 — RESOLVED, MINOR-2 — RESOLVED с остатком, MINOR-5 — закрыт по шапке.

Блокирует не текущий прогон, а **следующее использование resume**: NEW-MAJOR-1 — resume принимает
артефакт чужого stage-sha как `S11R2C_T4_OK` (замер: `stage_sha=deadbeef…` при локальном
`4ca4ee2b…`, rc=0), тогда как ALREADY-ветка такой же mismatch отвергает; downstream-чекер этого не
ловит (проверяет только наличие поля). Патч — одна строка. Плюс три минора (противоречивый текст
RESUME, вложенный снапшот `kdir.pushed`, провал wait-only в push на ERROR/CANCELED).

VERDICT: REVISE
REVIEW_R2C3_DONE
