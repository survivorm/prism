# S11 r2c.3 — code review, РАУНД R8 (NEW-MAJOR-2: гейт по реальным полям артефакта)

Reviewer: внешний, раунд 8 (инкрементальный). Предмет: `tools/kaggle_s11_r2c_full.sh`
`597fe0bfd739167f` (r7) → `4de2f6c5fa0b8428` (текущая). Модели не грузились; файлы репо не
менялись (вся работа — `/tmp/r8rev/*`, `/tmp/r8_recon_597.sh`); реального
`kaggle kernels push` не было (§8).

## 0. sha до/после + нетронутые файлы + CJK

```
597fe0bfd739167f  tools/kaggle_s11_r2c_full.sh  (r7, восстановлена байт-в-байт — §1)     OK
4de2f6c5fa0b8428  tools/kaggle_s11_r2c_full.sh  (на старте и на финише ревью)            OK
e7ae4e8348e38414  experiments/_audit_checks/phi_s11_pilot_r2c.py                         OK
374f8ac2d74523a7  experiments/_audit_checks/phi_s11_importance.py                        OK
b10565b5724a071c  experiments/_audit_checks/s11_units.py                                 OK
db3c5e36fab7d733  experiments/_audit_checks/s11_pilot_merge.py                           OK
f0acffdeb73acad2  tools/phi_s11_analysis.py                                              OK
7a2d2dd0fd7abf20  tools/phi_s11_artifact_check.py                                        OK
f28b02020a7f5a9e  experiments/_audit_checks/s11_machine_regression.py                    OK
51b751604ce0a5e4  experiments/_audit_checks/phi_lib.py (mtime 20.11, в git tidy)          OK
```

CJK-гейт по файлу правки: `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"` → пусто (rc=1).
`bash -n` → rc=0. Файл 236 → 247 строк, `+41/−30`.

---

## 1. Дифф 597fe0bf → 4de2f6c5 — 4 хунка, ровно заявленные 5 пунктов

«До» взято не по памяти: харнесс-копия ревьюера r7
(`/tmp/r7chk/prism/tools/kaggle_s11_r2c_full.sh`, снята с живого файла в 02:24) после ОБРАТНОЙ
подстановки 5 путей даёт байт-в-байт `597fe0bfd739167f` (полный sha
`597fe0bfd739167f…`, 236 строк). Перекрёстно: в `/tmp/r8chk/` лежит независимо
реконструированный файл r7 — `cmp` с моим → идентичны, sha тот же.

`diff -u` → **4 хунка, 71 changed-строк (41+/30−)**, все — в заявленных точках:

| хунк | содержание | пункт промта |
|---|---|---|
| `@@ -10,9 +10,11` | шапка: гейт описан как «ok/data_ok=True, truncated=False, device=cuda, errors=0, 3 модели, n_docs_r2c == NM_*, stage_sha256_16 == SHA_STAGE»; добавлено «done_marker S11_DONE — только в stdout (kernel log), в артефакте его НЕТ» | 5 |
| `@@ -55,6 +57,35` | новая функция `artifact_ok` (+ комментарий): `ok/data_ok/truncated/errors/device/models/n_docs_r2c/stage_ok`, print-строка `ok= data_ok= truncated= device= errors= r2c_docs= stage_sha= stage_ok=` | 1 |
| `@@ -69,15 +100,13` | ALREADY: три `$PY -c` (`ARTSHA/PLAT/MARK`) удалены → `artifact_ok "$FINAL" … >/dev/null 2>&1`; текст отказа сокращён до `(ok/поля/sha)` | 2 |
| `@@ -210,26 +239,8` | post-pull: 18-строчный heredoc (`marker_ok`) удалён → `CHK=$(artifact_ok "$JSON" …) \|\| { … json_invalid: $CHK; exit 1; }` | 3 |

NEW-MAJOR-1 r6 сохранён: `stage_ok = d.get("stage_sha256_16") == sys.argv[5]` — теперь ОДНА
реализация для обеих веток (раньше две копии, что и породило NEW-MINOR-4).

Не тронуто (проверено диффом: этих строк в патче нет): wait-only allowlist (`""` /
`RUNNING|QUEUED` / `COMPLETE` / `*)` → WAIT_UNKNOWN exit 3), PLOG/PUSHLOG-логика, RESUME,
wait-цикл (`DEADLINE=34200`, `sleep 120`), CJK-гейт, `--dry-run`, сборка ячейки +
`assert cell2_sha`, 2-попыточный pull (`timeout 600`), коды 0/2/3/1, `NM_*`, `SHA_STAGE`.
Лишних правок нет.

## 2. Реальные поля стадии — ключи гейта существуют (проверено в коде и на артефакте)

`experiments/_audit_checks/phi_lib.py` (sha `51b75160…`, не менялся):
`Stage.__init__` (стр. 616–623) пишет `stage/started_at/device/budget_s/stage_sha256_16/torch/
models/errors/truncated`; `Stage.finish` (639–649) — `ok/duration_s/finished_at` и
`print(self.marker)` в stdout; `run_stage` (682) — `data_ok`. **`done_marker`/`platform` не
пишутся нигде** — NEW-MAJOR-2 r7 подтверждён по коду, а не только по артефакту.

Реальный T4-артефакт
(`results/kaggle_out/phi-s11r2c/results/theory_phi/s11r2c.json`, sha16 `60aa0de19228dfd3`,
642 KB): `ok=True data_ok=True truncated=False device='cuda' errors={}
stage_sha256_16='4ca4ee2bfff5b6ba' n_docs_r2c={gpt2-124M:26, opt-125m:40, SmolLM2-1.7B:40}
done_marker=None platform=None`. `SHA_STAGE` пересчитан независимо (concat lib+stage, как в
`run_s11_local.py`) → `4ca4ee2bfff5b6ba` — совпал с артефактом и с промтом.

## 3. ALREADY на реальном артефакте (пункт 3 промта)

```
$ timeout 120 bash tools/kaggle_s11_r2c_full.sh          # без шима, реальный FINAL на месте
S11R2C_T4_ALREADY 60aa0de19228dfd3                        rc=2, лог = 1 строка
```
- То же с шимом `PATH=/tmp/r8rev/bin:$PATH` (шим логирует каждый вызов): лог шима **пуст** —
  ни `status`, ни `push`, ни `output`; т.е. выход происходит ДО remote-опроса (§1b не достигнут).
- Побочно не тронуто: `/tmp/kphi_s11_r2c_full` mtime = 02:07 (сборка не перезапускалась),
  `/tmp/kphi_s11_r2c_full_last_push.log` отсутствует, `/tmp/kphi_s11r2c_full_push.log` = 01:04.
- Синтетика (валидная, свой sha): `S11R2C_T4_ALREADY d98112bae5ab3438`, rc=2, вызовов 0.
- Негатив через ALREADY (device=cpu / чужой sha): rc=1, строка
  `локальный артефакт есть, но не подходит (ok/поля/sha) — пересборка`, ALREADY НЕ сработал
  (в default-режиме далее идёт попытка push — перехвачена шимом, `push_calls=2`, реального
  вызова нет; это и есть штатное поведение «плохой локальный артефакт ⇒ перезапуск»).

## 4. Гейт дискриминирует (пункт 4 промта) — unit + end-to-end в ОБЕИХ ветках

`artifact_ok` выделена как есть (`sed` диапазона функции, `PY` = `.venv/bin/python`);
синтетика: база `ok=True data_ok=True truncated=False device=cuda errors={}
stage_sha256_16=4ca4ee2bfff5b6ba models 26/40/40`.

| кейс | ожидание | unit | ALREADY (лок. FINAL) | post-pull (RESUME) |
|---|---|---|---|---|
| база (свой sha) | OK | rc=0 | rc=2 ALREADY | rc=0 `S11R2C_T4_OK … stage_ok=True` |
| **реальный T4-артефакт** | OK | rc=0 | rc=2 ALREADY `60aa0de1` | rc=0 `S11R2C_T4_OK sha_stage=4ca4ee2bfff5b6ba` |
| `data_ok=False` | FAIL | rc=1 | не сработал | rc=1 `json_invalid: … data_ok=False` |
| `ok=False` | FAIL | rc=1 | не сработал | (только unit) |
| `truncated=True` | FAIL | rc=1 | не сработал | rc=1 `… truncated=True` |
| `device=cpu` | FAIL (**NEW-MINOR-4**) | rc=1 | не сработал | rc=1 `… device=cpu` |
| `device` отсутствует | FAIL | rc=1 | — | — |
| `errors={'opt-125m':'x'}` | FAIL | rc=1 | — | rc=1 `… errors={'opt-125m': 'x'}` |
| чужой `stage_sha256_16` | FAIL (**stage_ok**) | rc=1 | не сработал | rc=1 `… stage_ok=False` |
| 2 модели | FAIL | rc=1 | — | rc=1 `… r2c_docs={gpt2:26,opt:40}` |
| `n_docs 26/40/41` | FAIL | rc=1 | — | — |
| `models.gpt2` без `r2c` | FAIL | rc=1 | — | — |
| `errors=None` (дефолт `finish`) | OK | rc=0 | — | — |

Все негативы в post-pull дают `push_calls=0` (RESUME-путь), в ALREADY — вызовов `kaggle` 0.
Единый гейт в обеих ветках подтверждён и по коду (одна функция), и по поведению.

## 5. F-NEW-MAJOR-2 → RESOLVED, F-NEW-MINOR-4 → RESOLVED

**NEW-MAJOR-2 — RESOLVED (измерено, а не по прозе).** Гейт больше не спрашивает несуществующих
полей. Реальный полный T4-артефакт проходит и ALREADY (rc=2, 1 строка, 0 remote-вызовов), и
post-pull (`S11R2C_T4_OK`, rc=0). Симптом r7 («согласованная выборка помечена FAIL из-за
отсутствующего поля» и «ALREADY не срабатывает никогда») воспроизвести на текущей версии не
удается — оба замера дают положительный исход. Стадия/`phi_lib` не менялись (sha 51b75160…,
mtime 20.11), т.е. правило не двигалось задним числом: `stage_sha256_16=4ca4ee2bfff5b6ba`
и статусы прежние.

**NEW-MINOR-4 — RESOLVED.** «Платформа» сверяется реальным полем `device == "cuda"` в
единственном общем гейте; артефакт cpu-fp32 отбраковывается и в ALREADY, и в post-pull
(таблица §4). Несогласованность двух реализаций исчезла вместе с дублем кода.

## 6. Новые находки

**NEW-MINOR-5 (не блокирует): половина «bf16» исходного `platform == "cuda:bf16"` гейтом не
проверяется, хотя поле в артефакте ЕСТЬ.** Артефакт несёт `models.<имя>.dtype` =
`'torch.bfloat16'` у всех трёх моделей (`fp32`-контроль — `.fp32.dtype = 'float32'`,
замер на реальном файле). Текущий гейт смотрит только `device`, т.е. cuda/fp32-артефакт прошёл
бы (при `load_model` дефолт на cuda — bf16, поэтому нужен явный `PRISM_DTYPE=fp32`, т.е.
намеренное вмешательство; отсюда MINOR, а не MAJOR). Правимая одной строкой в том же файле
(стадию трогать не надо): `all(str(m.get("dtype","")).endswith("bfloat16") for m in models)`.

**NEW-NOTE-1 (не блокирует, fail-closed):** диагностика на «мусорном» артефакте пустая.
`json.load` на битом JSON и `models: null` (в `docs_ok` стоит `d.get("models", {})`, а не
`(d.get("models") or {})`) дают трейсбек в stderr → `CHK` пуст → строка
`S11R2C_T4_FAIL json_invalid: ` (замерено, оба кейса rc=1). Гейт при этом падает в FAIL, т.е.
дыры нет; страдает только диагностируемость. Форма унаследована от r7 (там `$PY` без `2>&1`
вёл себя так же) — не регрессия этого раунда.

## 7. Живой инстанс, slug, побочные эффекты (пункты 5–7 промта)

- pid 1056653 — МЁРТВ (`ps -p` пуст); живых инстансов обёртки нет (`pgrep -af
  kaggle_s11_r2c_full.sh` → только процессы моего собственного пига/промта). Новых не запускал.
  Итог 02:23 (`RUN_RC=1`, `json_invalid: marker=None`) объясняется старым гейтом — данные целы,
  артефакт на диске (642 KB, 3 модели 26/40/40).
- PLOG цел: `/tmp/kphi_s11r2c_full_push.log` = 407 B, mtime 01:04, sha16 `a78e5eae7d072355`,
  URL `voroninmichael/prism-phi-s11-r2c-full-t4-bf16`. Читающий вызов
  `kaggle kernels status <real slug>` (1 раз) → `KernelWorkerStatus.COMPLETE`.
- Реального `kaggle kernels push` не было: в моей матрице `push` перехвачен шимом
  (`/tmp/r8rev/bin/kaggle`, `exit 9`, лог `state/calls.log`); единственный прогон РЕАЛЬНОГО
  файла (пункт 3) вышел на ALREADY до любых `kaggle`-вызовов (лог шима пуст, а прогон без шима —
  одна строка). `output`-шим копировал только синтетику/реальную копию из `/tmp`.
- Файл правки: `4de2f6c5…` на старте и на финише. 7 «неприкосновенных» файлов + `phi_lib` —
  sha совпали (§0). Реальные `KDIR`/pull-лог не пересобирались (02:07 / 02:23).
- Все мои артефакты — `/tmp/r8rev/*` (харнесс-копия файла с 5 подстановками путей: обратная
  подстановка → `4de2f6c5fa0b8428`, проверено), `/tmp/r8_recon_597.sh`, `/tmp/r8_true_diff.txt`.
  Тестовых процессов не осталось.

## NOTES

- `/tmp/r8chk` (первый выбранный scratch) в 03:08 оказался занят другим процессом — там лежат
  чужие `diff_r7_to_r8.txt` / `r7_597fe0bf.sh`. Мои замеры после этого — только из
  `/tmp/r8rev`. Совпадение полезное: их файл r7 байт-в-байт равен моей реконструкции
  (`cmp` OK, `597fe0bfd739167f`), тела диффов идентичны.
- Сомнений, требующих STOP, нет: обе целевые находки закрыты замерами, новых блокирующих нет.

## Итог

Фикс NEW-MAJOR-2 сделан по существу и по выбранному в r7 варианту: гейт переписан на
фактические поля стадии, один на обе ветки, `stage_sha256_16`-сверка сохранена; реальный
полный T4-результат снова принимается (ALREADY rc=2 без remote-вызовов; post-pull
`S11R2C_T4_OK` rc=0), а все инварианты гейта (ok/data_ok/truncated/device/errors/3 модели/
26-40-40/sha) дискриминируют в обеих ветках. Дифф — ровно 4 хунка в заявленных точках,
`bash -n` чистый, посторонние файлы не тронуты, живых инстансов и реальных push нет.
Открытыми остаются две НЕблокирующие вещи: NEW-MINOR-5 (bf16 не сверяется, хотя
`models.*.dtype` есть — одна строка) и NEW-NOTE-1 (пустая диагностика на битом JSON,
fail-closed).

VERDICT: PASS
REVIEW_R2C3_DONE
