# E16S r2, шаг 1 — провенанс (B1/N1/N5): отчёт исполнителя

Объект: `docs/dynamic/TZ_E16S_R2_FIX.md` §1 (редакций в ТЗ не делал). Шаг 2 (r23 + G17 + M-пункты)
НЕ начинался: машина `SUBREV`, `docs/dynamic/TZ_E16s.md`, `results/E16s/machine_totality_*.json`
не тронуты (sha-таблица §1: `e16s_machine_totality.py` до == после; `machine_totality_*.json`
в коммиты не входил).

Код сборки: `experiments/_audit_checks/e16s_prov_r2_build.py` (`e0f215df9217…`, в git) —
Q_prov/Q_num считаются им, не глазами. Все 64-ричные строки этого отчёта сверены со снимком
`sha256sum`/`git show` командой из §7 (ни одно число не из прозы).

## 0. Порядок операций (§1.6) и коммиты

1. `edf686d` — «E16S: исходное состояние P1/P1b и машины в git (провенанс, B1)»: 2 скрипта +
   6 артефактов, `git add` явными путями, без `-A`/`-a`. Проверка после:
   `git status --porcelain experiments/e16 results/E16s | grep -c '^??'` = **0**.
   `experiments/e16/__pycache__` уже игнорировался (`git check-ignore -v` → `.gitignore:2:__pycache__/`),
   правка `.gitignore` не требовалась.
2. `dc53f4c` — «E16S prov r2 шаг1: логи в репо (N5), аддитивные *_r2_prov.json + manifest.json,
   Q_prov/Q_num (B1/N1)»: 5 логов, 5 `*_r2_prov.json`, `manifest.json`, скрипт сборки =
   12 файлов, 23 142 вставки, **0 удалений/изменений** (ни один старый артефакт не перезаписан, §1.2).
3. `tools/gate_all.sh`: rc=0, total=72 s (G1/G2/G6; ни одна строка вывода не относится к файлам шага 1).
4. Коммиты самого этого отчёта (`33cfc2a` и далее) в списке не перечисляются — self-reference;
   порядок §1.6 (сначала `edf686d`, потом генерация `*_r2_prov.json` в `dc53f4c`) соблюдён и
   проверяется `git log --oneline`: `source_artifact_sha256` считались из HEAD **после** `edf686d`.

## 1. sha256 (12) затронутых файлов — до / после

| Файл | до | после | Δ |
|---|---|---|---|
| `experiments/e16/e16s_replay.py` | `c0cac7f703b4` | `c0cac7f703b4` | нет |
| `experiments/_audit_checks/e16s_machine_totality.py` | `6eaf932d924a` | `6eaf932d924a` | нет |
| `results/E16s/replay_r1.json` | `86d2cfd09d3f` | `86d2cfd09d3f` | нет |
| `results/E16s/replay_r2.json` | `a6fc7b4d924a` | `a6fc7b4d924a` | нет |
| `results/E16s/p1_teacher_r1.json` | `59926e1e9201` | `59926e1e9201` | нет |
| `results/E16s/p1_teacher_r2.json` | `d0c73fb60cdf` | `d0c73fb60cdf` | нет |
| `results/E16s/p1b_r2.json` | `3e03a00317d6` | `3e03a00317d6` | нет |
| `results/E16s/tokenset_reduction_probe_r4.json` | `f00124a37d82` | `f00124a37d82` | нет |
| `experiments/_audit_checks/e16s_prov_r2_build.py` | (файла не было) | `e0f215df9217` | создан |
| `results/E16s/manifest.json` | (файла не было) | `8bd0d44ea599` | создан |
| `logs/E16s/*.log` (5) | (в репо не было) | полные sha — §2 | созданы (cp из `/tmp`) |
| `results/E16s/*_r2_prov.json` (5) | (не было) | полные sha — §2 | созданы |

## 2. Логи в репо (§1.0), `N` (§1.4), носители и манифест

`mkdir -p logs/E16s` + `cp` пяти файлов из `/tmp` — **5/5 скопированы, MISSING = 0**.

| артефакт | source_sha12 (git HEAD) | prov_sha12 | tz_rev | log_path | N | log_md5_final | sha256(prov) |
|---|---|---|---|---|---|---|---|
| `replay_r1` | `86d2cfd09d3f` | `dfa7ab8943e3` | `1877ddefe6b` | `logs/E16s/e16s_p1_replay.log` | **1103** | `fbedb7583416ba614a651be70f828760` | `dfa7ab8943e34bd61552ef18ad8251e07be6a26b2568da41b5a3099943a77aed` |
| `replay_r2` | `a6fc7b4d924a` | `9fda9a09f902` | `1877ddefe6b` | `logs/E16s/e16s_p1_replay_r2.log` | **1105** | `cba2b52d561575316bcf5e2bc545a46b` | `9fda9a09f9026ef512f28c138bed4a56cf58553c3af10e09551cd43d2dee26fe` |
| `p1_teacher_r1` | `59926e1e9201` | `996f5894b3bb` | `1877ddefe6b` | `logs/E16s/e16s_p1_teacher.log` | **2187** | `75c58f7de0f1d43e8b9156f503c3a437` | `996f5894b3bbcf9a62b1bd36a933e4744d0c70095f453a6c2adc21e2e84e884e` |
| `p1_teacher_r2` | `d0c73fb60cdf` | `dcdec92de949` | `1877ddefe6b` | `logs/E16s/e16s_p1_teacher_r2.log` | **1731** | `980a794f0305ca1e77b46c0d740307bf` | `dcdec92de949618bf185a2d4b2c8a13cc3fac79e7ea213ef1f646a07749712ca` |
| `p1b_r2` | `3e03a00317d6` | `55c311b86eb4` | `1877ddefe6b` | `logs/E16s/e16s_p1b_r2.log` | **489** | `14edcde8049c6c5d601c98b406e0402c` | `55c311b86eb42c93df9c5837cd3639e963627afc07ebfa0a113df78a9373cbd6` |

`sha256(manifest.json) = 8bd0d44ea5997634c8c86600bbb2e40f0b59da359e46ad4ace5a2038b9751c74`
(5 объектов; поля по §1.7: `source_artifact, source_artifact_sha256, prov_artifact, sha256,
script_sha256, tz_sha256, tz_rev, log_path, log_md5_final, log_md5_rule_n, machine,
machine_subrevision, built_at`; `machine`/`machine_subrevision` взяты из артефактов как есть:
`e16s`/`r21` у `replay_r1`,`p1_teacher_r1` и `e16s`/`r22` у трёх r2-объектов).

Полные sha256 логов (5):

    e16s_p1_replay.log      d21826dc5966386c511caa81224d4a74208efe196f72b120c93b293ea29668c2
    e16s_p1_replay_r2.log   6c0e8818c4147de9a886ccce326acacc468593a5c81f63714e49da9f942cd906
    e16s_p1_teacher.log     5b2f4adef221cbd54edbdd2e234fabaafb7f04eb09feab1c5711cfbcec885b1f
    e16s_p1_teacher_r2.log  15199c123c13e294a60427dd8d4518d6c032037d05d67087b1f13747edb0b2f7
    e16s_p1b_r2.log         d3163de19e72546b53d5c2609c8025bcf9df755d9cd3c57989d1d4eac2fc7628

`N` — минимальный префикс, найденный перебором `N = 1..size` (функция `find_n`); все 5 совпали
с ожидаемыми значениями замера ревью r3 (1103/1105/2187/1731/489) — **NO_MATCH = 0**, ничего не
подгонялось. Контроль, что `log_md5_at_artifact` — именно до-DONE-префикс, а не весь лог
(замер на `p1b_r2`, size 1425): `find_n(md5(log[:489])) = 489`, `find_n(md5(всего файла)) = 1425`.
Guard-ветки протестированы исполнением точного фрагмента: `find_n(<лог p1b_r2>, "0"*32) → None`
(в артефакт ушло бы `NO_MATCH`, а не тихий 0); ветка `MISSING` срабатывает на отсутствующем логе.


Контроль §1.5 «md5 префикса == опубликованное в артефакте» (значения `trackio.log_md5_at_artifact`
выписаны из артефактов, правая колонка — `N < size` (префикс строгий, DONE не включён):

| артефакт | trackio.log_md5_at_artifact | N | md5(log[:N]) | равно | log_md5_final | N < size |
|---|---|---|---|---|---|---|
| `replay_r1` | `4d7ca886eccc86979de68015a21090ef` | 1103 | `4d7ca886eccc86979de68015a21090ef` | РАВНО | `fbedb7583416ba614a651be70f828760` | True |
| `replay_r2` | `8aa024bbaea899fc7435699b07c6b685` | 1105 | `8aa024bbaea899fc7435699b07c6b685` | РАВНО | `cba2b52d561575316bcf5e2bc545a46b` | True |
| `p1_teacher_r1` | `01b41bb8780e59682a18b3426ef6e32f` | 2187 | `01b41bb8780e59682a18b3426ef6e32f` | РАВНО | `75c58f7de0f1d43e8b9156f503c3a437` | True |
| `p1_teacher_r2` | `dfdef4e8e872e02b25cbedaf9525b987` | 1731 | `dfdef4e8e872e02b25cbedaf9525b987` | РАВНО | `980a794f0305ca1e77b46c0d740307bf` | True |
| `p1b_r2` | `05fb13e9307c7cb29570ea9ffa97ff40` | 489 | `05fb13e9307c7cb29570ea9ffa97ff40` | РАВНО | `14edcde8049c6c5d601c98b406e0402c` | True |

## 3. `tz_sha256` (§1.4)

    $ git log --format='%h|%cI' -1 -- docs/dynamic/TZ_E16s.md
    1877dde|2026-12-01T01:46:04+03:00          # полный hash 1877ddefe6bb113f1e253ce734a0569e021924a8
    $ git show 1877ddef:docs/dynamic/TZ_E16s.md | sha256sum
    eee054233a4bf05b8f3e3c3ed44da184f7099f23cf3e5211ebb9e1a8677300f8

`<rev>` — последний коммит с `committer-date ≤ started_at` для всех пяти артефактов
(`started_at` от `2026-12-01T09:19:29.623420` до `2026-12-01T10:58:39.961086`; assert на
неравенство дат стоит в `tz_rev_for`). Формула применена двумя независимыми чтениями — по истории
файла `TZ_E16s.md` и по всей истории `HEAD` — оба дают один и тот же sha файла TZ
(`assert same` в `tz_rev_for`, 5/5 выполнено).

Сверка с уже опубликованным значением: `machine_totality_r21.json.tz_sha256 =
eee054233a4bf05b8f3e3c3ed44da184f7099f23cf3e5211ebb9e1a8677300f8` ⇒ равно вычисленному, 5/5
(вывод скрипта `EQUAL: True`, множество `tz_sha256` в манифесте — ровно 1 значение).

## 4. Выводы (а)–(д) — числа

Счётчики `e16s_prov_r2_build.py` (полный вывод: `VERDICT: PROV_OK`, `FAILS: none`, 5 объектов):

| Пункт | Что проверялось | Результат |
|---|---|---|
| (а) | `sha256(prov) == manifest[name].sha256` | **5/5** |
| (б) | `script_sha256 == sha256(experiments/e16/e16s_replay.py)` = `c0cac7f703b4322a…b1031c93` | **5/5** |
| (в) | `tz_sha256 == sha256(git show 1877ddef:docs/dynamic/TZ_E16s.md)` | **5/5** (+ 5/5 равны `machine_totality_r21.json.tz_sha256`) |
| (г) | `source_artifact_sha256 == sha256(git show HEAD:results/E16s/<name>.json)` | **5/5** (+ assert working-tree == HEAD) |
| (д) | deep-equal предсуществующих ключей `pre` vs `prov` | **5/5**: `replay_r1 70→80`, `replay_r2 70→80`, `p1_teacher_r1 31→41`, `p1_teacher_r2 31→41`, `p1b_r2 18→28`; `lost=[]` везде, добавлено ровно 10 ключей |
| §1.5 доп. | `md5(log[:N]) == trackio.log_md5_at_artifact` | **5/5** |
| §1.5 доп. | `log_md5_final == md5(log_path)` (файл в репо) | **5/5** |
| §1.6 доп. | якорь-12 из файла ревью == `source_artifact_sha256[:12]` | **6/6** (включая `tokenset_reduction_probe_r4 f00124a37d82`) |
| §1.6 доп. | якорь физически присутствует в названном файле ревью | **6/6** (`E16S_P1_REVIEW_r1.md` 3/3, `TZ_E16S_R2_REVIEW_R2.md` 3/3) |

Итого: ни одного FAIL ⇒ **не `INSTRUMENT_DEFECT`**; `Q_prov = PASS (5×3 = 15 проверок)`,
`Q_num = PASS (deep-equal 5/5 + якоря 6/6)`.

## 5. MISSING / NO_MATCH / отклонения — список

1. `MISSING` логов: **нет** (5/5; размеры 1775 / 1600 / 2993 / 2540 / 1425 байт).
2. `NO_MATCH` по `N`: **нет** (5/5 найдены, таблица §2).
3. `tokenset_reduction_probe_r4.json` — в git на шаге 1 добавлен (якорь `f00124a37d82` совпал),
   но `*_r2_prov.json` для него НЕ создан: в файле измеренно нет ключей `trackio`, `started_at` и
   `log_md5_at_artifact` ⇒ формула §1.4 неприменима (нет `started_at` для `<rev>`), `N` непостижим
   (нет md5-префикса), и в мандат шага 1 он не входит (пять объектов). Лога-кандидата с
   проверяемым md5-якорем нет (`/tmp/e16s_tokenset_probe.log` существует, но ни один md5 из
   артефакта с ним не сверяется — подгонка запрещена). Статус: **источник в git, носителя нет,
   причина измерена**. Для шага 2 нужен либо повторный прогон с логом, либо явное указание лога.
4. `log_md5_at_artifact` в носителях оставлен **в том же месте** (`trackio.log_md5_at_artifact`),
   без top-level дубля: два места под одним числом = канал расхождения; адрес указан текстом в
   поле `log_md5_rule` (формулировка по §1.4, с числом `N`).
5. В носители добавлено поле `tz_rev` сверх списка §1.3 — чтобы `tz_sha256` был
   самообъясняющим (правило 10 само-аудита). Аддитивно; на deep-equal (д) не влияет
   (добавленных ключей ровно 10, `lost=[]`).
6. `machine_totality_*.json` и `SUBREV` не тронуты (шаг 2). Для всех пяти объектов шага 1
   `script_sha256` = `e16s_replay.py`; `experiments/_audit_checks/e16s_machine_totality.py`
   (`6eaf932d924a…`) закоммичен как объект мандата §1.1, носителя для него нет (его
   `script_sha256` — свой скрипт, это зона шага 2).
7. Правка `.gitignore` не понадобилась (`__pycache__/` уже была строкой 2, `git check-ignore`
   подтверждает) — отдельный коммит не создавался.
8. `/tmp/e16s_*_launch.out` в репо не копировались (в §1.0 не входят).

## 6. Шаг 2 (НЕ начато)

`r23` + G17 + M-пункты, включая носители `machine_totality_*` (их `script_sha256` =
`experiments/_audit_checks/e16s_machine_totality.py`) и смену версии машины.
`results/E16s/manifest.json` сейчас описывает ровно 5 объектов шага 1.

## 7. Как воспроизвести/перепроверить

    python3 experiments/_audit_checks/e16s_prov_r2_build.py   # идемпотентно: пересобирает prov+manifest,
                                                              # печатает счётчики и VERDICT
    git show 1877ddef:docs/dynamic/TZ_E16s.md | sha256sum
    for f in replay_r1 replay_r2 p1_teacher_r1 p1_teacher_r2 p1b_r2; do
      git show HEAD~1:results/E16s/$f.json | sha256sum; done   # source-якоря (коммит edf686d)

E16S_PROV_R2_DONE
