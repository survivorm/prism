# S11 r2c.3 — code review, РАУНД R7 (верификация NEW-MAJOR-1 + NEW-MINOR-1..3)

Reviewer: внешний, раунд 7 (инкрементальный). Предмет: `tools/kaggle_s11_r2c_full.sh`
`b248812fa47a9a92` (r6) → `597fe0bfd739167f` (текущая). Модели не грузились; файлы репо не
менялись (вся работа — `/tmp/r7chk/*`); реального `kaggle kernels push` не было (§7).

## 0. sha до/после + нетронутые файлы + CJK

```
597fe0bfd739167f  tools/kaggle_s11_r2c_full.sh                  (на старте и на финише, промт) OK
e7ae4e8348e38414  experiments/_audit_checks/phi_s11_pilot_r2c.py            OK
374f8ac2d74523a7  experiments/_audit_checks/phi_s11_importance.py           OK
b10565b5724a071c  experiments/_audit_checks/s11_units.py                    OK
db3c5e36fab7d733  experiments/_audit_checks/s11_pilot_merge.py              OK
f0acffdeb73acad2  tools/phi_s11_analysis.py                                 OK
7a2d2dd0fd7abf20  tools/phi_s11_artifact_check.py                           OK
f28b02020a7f5a9e  experiments/_audit_checks/s11_machine_regression.py       OK
```

CJK-гейт по файлу правки: `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"` → пусто (rc=1).

---

## 1. Дифф b248812f → 597fe0bf — по РЕАЛЬНОМУ «до», 4 хунка

Версия r6 физически восстановлена, а не реконструирована по памяти: харнесс-копия r6
(`/tmp/r6chk/prism/tools/kaggle_s11_r2c_full.sh`, сделана ревьюером r6 из живого файла) после
ОБРАТНОЙ подстановки 5 путей даёт байт-в-байт:

```
$ sed -e 's#^PLOG=/tmp/r7chk/state/plog.log#PLOG=/tmp/kphi_s11r2c_full_push.log#' ... | sha256sum
b248812fa47a9a9230f1a406c02faa55cc11cd04e39951ab66eb7b218e9ed137   ← совпало с промтом
```

Тем же способом проверена и текущая: обратная подстановка моего харнесса → `597fe0bfd739167f`.
`diff -u` r6 → current: **4 хунка, 50 changed-строк**, все — в заявленных точках:

| хунк | новые строки | содержание | пункт |
|---|---|---|---|
| `@@ -80,26 +80,27` | 83–105 | wait-only переписан на инвертированный allowlist (`""` / `RUNNING\|QUEUED` / `COMPLETE` / `*)` → WAIT_UNKNOWN exit 3); BUSY вынесен отдельным `if WAIT_ONLY != 1 && (RUNNING\|QUEUED)`; текст RESUME → «валидного локального артефакта нет»; шапка-комментарий 1b | 2, 4 |
| `@@ -172,7 +173,8` | 176–177 | `rm -rf "$KDIR.pushed"` перед `cp -a` | 3 |
| `@@ -208,7 +210,7` | 213 | heredoc получает `"$SHA_STAGE"` пятым argv | 1 |
| `@@ -218,9 +220,13` | 223–230 | `stage_ok = d.get("stage_sha256_16") == sys.argv[5]`; `stage_ok` в конъюнкции `ok`; `stage_ok=` в print | 1 |

Не тронуто (проверено диффом и исполнением): ALREADY-чек, pull (2 попытки/`timeout 600`),
CJK-гейт, `--dry-run`, сборка ячейки + `assert cell2_sha`, wait-цикл (`DEADLINE=34200`, `sleep 120`),
PLOG/PUSHLOG-логика, `NM_*`, коды 0/2/3/1. Лишних правок нет.

## 2. `bash -n`

`bash -n tools/kaggle_s11_r2c_full.sh` → rc=0 (и для харнесс-копии).

## 3. Шим-матрица по НОВОМУ файлу (`/tmp/r7chk`; `kaggle`+`sleep` — шимы, push по умолчанию rc=0)

Харнесс: копия репо-файла с 5 подстановками путей (PLOG/PUSHLOG/OUTBASE/KDIR/pull.log →
`/tmp/r7chk/state/*`); обратная подстановка = `597fe0bf` (§1). Шим логирует каждый вызов
(`state/calls.log`), `kernels output` кладёт заданный артефакт, `-p` уважается.

| # | режим | remote | ожидание | факт |
|---|---|---|---|---|
| A | WAIT_ONLY=1 | DENIED (нечитаем) | отказ, push=0 | rc=**3**, `WAIT_UNKNOWN (статус не читается: …)`, push_calls=**0**, PLOG sha не изменился |
| A2 | WAIT_ONLY=1 | GARBAGE (нет `KernelWorkerStatus`) | отказ | rc=3, `WAIT_UNKNOWN (статус не читается: …)`, push=0 |
| B | WAIT_ONLY=1 | `PENDING` (enumerable, не в allowlist) | отказ (новая `*)`-ветка) | rc=3, `WAIT_UNKNOWN (статус PENDING: …)`, push=0 |
| C | WAIT_ONLY=1 | ERROR | отказ | rc=3, `WAIT_UNKNOWN (статус ERROR: …)`, push=0 |
| D | WAIT_ONLY=1 | CANCELED | отказ | rc=3, `WAIT_UNKNOWN (статус CANCELED: …)`, push=0 |
| E | WAIT_ONLY=1 | RUNNING→COMPLETE | WAIT, сборка, push=0 | rc=0, `S11R2C_T4_WAIT (… RUNNING, ref=…-t4-bf16)`, `SHA_STAGE=4ca4ee2bfff5b6ba`, `собрано: …`, `S11R2C_T4_OK … stage_ok=True`, push=0, status_calls=2, output_calls=1 |
| F | WAIT_ONLY=1 | COMPLETE (2-й статус отдал бы RUNNING) | RESUME → сразу pull | rc=0, `S11R2C_T4_RESUME (remote COMPLETE, валидного локального артефакта нет, ref=…)`, **status_calls=1** ⇒ SKIP_WAIT работает, push=0 |
| G | default | RUNNING | BUSY rc=3 | rc=3, `S11R2C_T4_BUSY (… RUNNING, ref=…)`, push=0 |
| H | default | COMPLETE | push (свежий запуск) | rc=0, `pushed … (версия version 2)`, push_calls=1, PLOG `a78e5eae`→`5141eec3`, URL сохранён |
| M | default | COMPLETE, push rc=1 | FAIL push, PLOG цел | rc=1, `S11R2C_T4_FAIL push`, push_calls=2, PLOG `a78e5eae` до и после, URL на месте |
| Q | WAIT_ONLY=1 + FINAL c plat/mark/sha | — | ALREADY rc=2 | rc=2, `S11R2C_T4_ALREADY 36bf475df437439c`, shim не вызывался |

**Контроли на версии r6 (`b248812f`) — тесты чувствительны:**

| контроль | факт |
|---|---|
| C_old: r6 + WAIT_ONLY=1 + ERROR | push_calls=**2**, `S11R2C_T4_OK` ⇒ NEW-MINOR-3 на r6 воспроизводится |
| I_old: r6 + артефакт `stage_sha=deadbeef…` | rc=**0**, `S11R2C_T4_OK … stage_sha=deadbeefdeadbeef` ⇒ NEW-MAJOR-1 воспроизводится |
| rep_old: r6, два успешных push в одном окружении | `kdir.pushed` содержит **`kdir/`** (вложение) ⇒ NEW-MINOR-2 воспроизводится |

## 4. ok-check: реальные артефакты, не только синтетика

| # | артефакт | stage_sha | итог |
|---|---|---|---|
| I | фейк 3 модели, `stage_sha256_16=deadbeefdeadbeef` | 4ca4ee2b (локально) | rc=**1**, `S11R2C_T4_FAIL json_invalid: … stage_sha=deadbeefdeadbeef stage_ok=False` |
| J | реальный `results/local_probe/s11_main_cpu_r2c.json` (fp32, 1 модель) | 4ca4ee2b | rc=1 (ожидаемо: `r2c_docs={8}`), печатает `stage_sha=4ca4ee2bfff5b6ba stage_ok=True` ⇒ сверка идёт с реальным файлом, а не «всегда False» |
| O | фейк 3 модели, sha свой, `platform` **отсутствует** | 4ca4ee2b | rc=**0**, `S11R2C_T4_OK` (см. NEW-MINOR-4) |
| O2 | то же, `platform=cpu:fp32` | 4ca4ee2b | rc=**0**, `S11R2C_T4_OK` (см. NEW-MINOR-4) |

Плюс: `stage_ok` пополняет конъюнкцию, а не заменяет её — J (sha верный, сетка нет) даёт FAIL,
E (всё верно) даёт OK. Каскада нет: `stage_ok` только читается в print/`ok`.

## 5. Вердикты по пунктам r6

### F-NEW-MAJOR-1 — RESOLVED
`stage_ok` в конъюнкции + `"$SHA_STAGE"` в argv[5] + `stage_ok=` в print. Чужая версия исходников
теперь FAIL: I → rc=1/`stage_ok=False`, тогда как r6 на том же входе давал rc=0/`S11R2C_T4_OK`
(I_old). На реальном артефакте J сверка даёт `stage_ok=True` при совпадающем sha — знак не
«залип в False». Конъюнкция не деградировала (J, I — разные причины FAIL).

### F-NEW-MINOR-1 — RESOLVED
L (реальный сценарий: локальный FINAL есть, но `platform=cpu:fp32`):
`… локальный артефакт есть, но не подходит (… plat=cpu:fp32 …) — пересборка` +
`S11R2C_T4_RESUME (remote COMPLETE, валидного локального артефакта нет, ref=…)` — противоречия
соседних строк больше нет (было «локального артефакта нет»).

### F-NEW-MINOR-2 — RESOLVED
Два успешных push в одном окружении: NEW → `kdir.pushed/{kernel.ipynb,kernel-metadata.json}`,
вложенных каталогов нет (`find -mindepth 1 -maxdepth 2 -type d` пусто); r6 на том же входе →
`kdir.pushed/kdir/`. Дискриминирующе.

### F-NEW-MINOR-3 — RESOLVED
A/A2/B/C/D: push_calls=0 во всех неперечисленных состояниях, rc=3, WAIT_UNKNOWN с текстом статуса;
E/F: RUNNING → WAIT, COMPLETE → RESUME. r6 на ERROR пушил (C_old: push_calls=2). Инверсия
allowlist сделана по существу (включая будущие статусы Kaggle — ветка `*)`).

---

## Новые находки

### NEW-MAJOR-2 (pre-existing, но обнаружен только сейчас): гейт успеха требует поля, которых в артефакте стадии НЕТ
`ok-check` требует `done_marker == "S11_DONE"`, ALREADY дополнительно `platform == "cuda:bf16"`.
Артефакт основной стадии пишет `phi_lib.Stage` (`experiments/_audit_checks/phi_lib.py:614-650`):
в `self.out` есть `stage/started_at/device/budget_s/stage_sha256_16/torch/models/errors/truncated`
(+`ok`,`duration_s`,`finished_at`,`data_ok`), и **нет ни `done_marker`, ни `platform`**; маркер
только печатается в stdout (`print(self.marker if ok else …)`). `platform`+`done_marker` пишет
ТОЛЬКО пилотный раннер (`phi_s11_pilot_r2c.py:367,379`), причём с маркером
`S11_PILOT_R2C_CUDA_DONE` ≠ `S11_DONE`. Замеры:

1. Реальный T4-артефакт (тот самый прогон), положен как локальный FINAL, WAIT_ONLY=1:
```
локальный артефакт есть, но не подходит (sha_art=4ca4ee2b… sha_stage=4ca4ee2b… plat= mark=) — пересборка
```
   т.е. ALREADY не может сработать НИКОГДА на настоящем артефакте (`plat=`/`mark=` пусты), хотя
   ключи артефакта: `stage_sha256_16=4ca4ee2bfff5b6ba`, `models={26,40,40}`, `errors={}`,
   `ok=true`, `data_ok=true`, `truncated=false`, `n_model={26,40,40}`.
2. Тот же вход в **default**-режиме → `pushed …` push_calls=**1**: при наличии валидного локального
   артефакта обёртка запушит ВТОРОЙ прогон на ~1.3 ч GPU (в моём шиме; на живом Kaggle — второй
   реальный прогон).
3. Живой инстанс (старая версия `e5cf67e0`) это и получил 02:23:21: remote COMPLETE → pull →
   `S11R2C_T4_FAIL json_invalid: marker=None errors={} r2c_docs={26,40,40} stage_sha=4ca4ee2bfff5b6ba`,
   `RUN_RC=1` (см. §6). Полная, согласованная по сетке выборка помечена FAIL только из-за
   отсутствующего поля.
4. Сама ветка ALREADY работает — Q с ручным `platform/marker` даёт rc=2 без вызова шима. То есть
   дефект — в контракте «артефакт ↔ обёртка», а не в логике ветки.

Почему r6 (и r1–r6) не поймали: все матрицы использовали СИНТЕТИЧЕСКИЕ артефакты с
`done_marker`/`platform` «под ожидания обёртки» — тест-дизайн подтверждал сам себя; реальный
артефакт впервые прогнан через гейт сейчас.

Минимальные варианты (на выбор автора, правило решения не меняю):
- писать маркер в артефакт: `Stage.finish`: `self.out["done_marker"] = marker`,
  `self.out["platform"] = f"{dev}:{dtype}"` — тогда ALREADY/ok-check оживают без правок обёртки;
- либо переписать гейт на фактические поля: `ok is True and data_ok is True and truncated is False`
  (+ `device == "cuda"`), маркер — из лога ядра, если он нужен как сигнал.
Пока не решено, `S11R2C_T4_OK` для main-стадии недостижим, а ALREADY не защищает от дубля прогона.

### NEW-MINOR-4: ok-check не сверяет `platform`, хотя ALREADY сверяет
O/O2: артефакт с 3 моделями и верным `stage_sha256_16`, но `platform` = отсутствует / `cpu:fp32`,
получает `S11R2C_T4_OK` rc=0. ALREADY такой же файл отвергает. Остаток того же класса, что
NEW-MAJOR-1 (внутрифайловая несогласованность). Если NEW-MAJOR-2 решается через запись `platform`
в артефакт — сюда же добавить `plat_ok = d.get("platform") == "cuda:bf16"` в конъюнкцию.

## NOTE (не блокируют)

1. **default-режим fail-open на нечитаемом статусе** (измерено, N): DENIED → push_calls=1, затем
   9.5-часовой wait-цикл по нечитаемому статусу (у меня `rc=124` по 120-секундному `timeout`).
   Для «свежего запуска» это, возможно, и есть замысел, но асимметрия с wait-only (fail-closed)
   не задокументирована в шапке.
2. Диагностическая строка FAIL по-прежнему называется `json_invalid`, хотя JSON валиден (живой
   прогон: `json_invalid: marker=None`). Имя вводит в заблуждение; те же байты уже несут причину.
3. Pre-existing (повтор NOTE-1 r6): `cat "$PUSHLOG" > "$PLOG"` не атомарен; `rm -rf "$OUTBASE"`
   перед pull уничтожает отвергнутый локальный артефакт — в этот раз так и вышло: локальный
   `results/kaggle_out/…/s11r2c.json` перезаписан скачанным в 02:23.
4. `case`-ветка `""` перед `*)` печатает другой текст («не читается») при том же коде выхода —
   полезно, но по факту `""` дублирует `*)`; не дефект.

## 6. Живой инстанс и slug — премиса чек-листа (п.4/5) ИЗМЕНИЛАСЬ в ходе ревью

`pid 1056653` (старая версия `e5cf67e0`, fd на «(deleted)»-inode) на момент начала ревью был жив,
но к 02:23 завершился сам (я его не трогал: `kill` не посылался, `/proc/1056653` уже отсутствует,
`pgrep -af kaggle` — только мои собственные процессы). `/tmp/s11_main_t4.log`:

```
01:44:35 state=RUNNING
02:23:21 state=COMPLETE
S11R2C_T4_FAIL json_invalid: marker=None errors={} r2c_docs={'gpt2-124M': 26, 'opt-125m': 40, 'SmolLM2-1.7B': 40} stage_sha=4ca4ee2bfff5b6ba
RUN_RC=1
```

То есть remote COMPLETE → pull (02:23, `/tmp/kphi_s11r2c_full_pull.log` 945 B) → гейт → FAIL:
ровно NEW-MAJOR-2 §«Новые находки». Артефакт на диске:
`results/kaggle_out/phi-s11r2c/results/theory_phi/s11r2c.json` (627 KB, 3 модели 26/40/40).
***Эти файлы создал старый инстанс, не я; я в них не писал.***

Slug: `grep -oP 'kaggle\.com/code/\K\S+' /tmp/kphi_s11r2c_full_push.log | tail -1` =
`voroninmichael/prism-phi-s11-r2c-full-t4-bf16`; `kaggle kernels status` по нему (read-only, 1 вызов)
→ `KernelWorkerStatus.COMPLETE` — slug не сменился, но статус уже не RUNNING, как в промте.

Вывод для автора: версия под ревью (`597fe0bf`) на реальном slug не исполнялась ни разу; живой
прогон шёл на `e5cf67e0`. Дальнейшая работа с r2c.3-артефактом упирается в NEW-MAJOR-2, а не в
фиксы r7.

## 7. Побочные эффекты

- Файл правки: `597fe0bf…` на старте и на финише; 7 «неприкосновенных» файлов — sha совпали (§0).
- Реального `kaggle kernels push` не было: `/tmp/kphi_s11r2c_full_last_push.log` отсутствует,
  `/tmp/kphi_s11r2c_full_push.log` = `a78e5eae…`, 407 B, mtime 01:04 (до ревью); `kaggle`-вызов
  был один — `kernels status` (§6). Все матричные прогоны шли через шим в `/tmp/r7chk/bin`.
- Реальный `KDIR` (`/tmp/kphi_s11_r2c_full`) не пересобирался (mtime 02:07, до ревью) — в харнессе
  `KDIR` подменён на `/tmp/r7chk/state/kdir`.
- Все мои артефакты — `/tmp/r7chk/*` (харнесс новой и r6-версии, шимы, `artifact_ok/badsha/noplat/
  cpuplat.json`, `logs/*`, восстановленный `r6_rec.sh`). Тестовые процессы не остались.

## Итог

Все четыре заявленных фикса сделаны по существу и подтверждены поведенчески, с контролями на
`b248812f` (каждый воспроизводит свой дефект). Дифф — ровно 4 хунка, лишнего нет, `bash -n` чистый,
нетронутые секции не изменились.

Но гейт успеха, который эти фиксы укрепляют, на РЕАЛЬНОМ артефакте стадии недостижим:
`done_marker`/`platform` в артефакт не пишутся (`phi_lib.Stage`), поэтому (а) текущий полный
T4-результат помечен `S11R2C_T4_FAIL json_invalid: marker=None` (живой прогон, 02:23), (б) ALREADY
не срабатывает никогда → default-режим при валидном локальном артефакте пушит второй прогон
(измерено push_calls=1). Это не регрессия r7, но именно то звено, ради которого раунды r5–r7
и делались; плюс NEW-MINOR-4 (ok-check не сверяет `platform`, в отличие от ALREADY).

VERDICT: REVISE
REVIEW_R2C3_DONE
