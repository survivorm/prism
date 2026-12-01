# S11 r2c.3 — code review, РАУНД R8 (параллельный инстанс: гейт по реальным полям)

Reviewer: внешний, раунд 8. Предмет: `tools/kaggle_s11_r2c_full.sh`
`597fe0bfd739167f` (r7) → **`4de2f6c5fa0b8428`**. Модели не грузились; реального
`kaggle kernels push` не было (§6).

**Почему `_r8b`:** `docs/dynamic/S11_R2C3_CODE_REVIEW_r8.md` уже существовал на диске
(15504 B, mtime 03:15) — его написал ДРУГОЙ экземпляр ревьюера по тому же промту
(два pig-job с этим текстом: pid 1402115 и 1479663). Чужой вердикт я не перезаписывал.

**Предмет на диске СДВИНУЛСЯ в ходе ревью (зафиксировано, не перепуск):**
на старте (03:07) файл = `4de2f6c5` (совпал с промтом), в 03:18 автор применил правку
по r8-замечанию NEW-MINOR-5 → на диске `1be3699d` (252 строки). Все мои замеры
сделаны на копии, обратная подстановка которой даёт байт-в-байт `4de2f6c5`, т.е.
относятся именно к ревьюируемой ревизии. Новую ревизию я не ревьюил, но прогнал по
ней 3 контрольных замера (§5, NEW-MINOR-5) — регрессии нет.

## 0. sha + нетронутые файлы + гейты

```
4de2f6c5fa0b8428  tools/kaggle_s11_r2c_full.sh   на старте (03:07), промт — совпал
1be3699d6d78fb71  tools/kaggle_s11_r2c_full.sh   на финише (03:18, правка автора; НЕ мой вклад)
597fe0bfd739167f  восстановлена байт-в-байт из харнесс-копии r7 (обратная подстановка 5 путей)
e7ae4e8348e38414 / 374f8ac2d74523a7 / b10565b5724a071c / db3c5e36fab7d733
f0acffdeb73acad2 / 7a2d2dd0fd7abf20 / f28b02020a7f5a9e   — 7 «неприкосновенных» OK
```

`bash -n` → rc=0 (и для r8-, и для r7-копии). CJK по файлу правки → 0 (rc=1).
Дифф: **4 хунка, +40/−29**, 236 → 247 строк.

## 1. Дифф 597fe0bf → 4de2f6c5 — ровно заявленные 5 пунктов

| хунк | содержание | пункт |
|---|---|---|
| `@@ -10,9 +10,11 @@` | шапка: гейт описан как ok/data_ok/truncated/device/errors/3 модели/n_docs_r2c/sha; «done_marker — только в stdout» | 5 |
| `@@ -55,6 +57,35 @@` | новая функция `artifact_ok <json> <nm_g> <nm_o> <nm_s> <sha_stage>` (29 строк с комментариями) | 1 |
| `@@ -69,15 +100,13 @@` | ALREADY: ARTSHA/PLAT/MARK удалены → `artifact_ok "$FINAL" … >/dev/null 2>&1`; текст «не подходит (ok/поля/sha)» | 2 |
| `@@ -210,26 +239,8 @@` | post-pull: инлайн-heredoc заменён на `CHK=$(artifact_ok "$JSON" …) \|\| { … json_invalid: $CHK; exit 1; }` | 3 |

Не тронуто (диффом: вне этих 4 хунков нет ни одной строки): wait-only allowlist
(`""`/`RUNNING|QUEUED`/`COMPLETE`/`*` → WAIT_UNKNOWN exit 3), BUSY-ветка,
PLOG/PUSHLOG+AREF, RESUME, `rm -rf "$KDIR.pushed"`, `assert cell2_sha`, CJK-гейт,
`--dry-run`, wait-цикл (`DEADLINE=34200`, `sleep 120`), pull (2 попытки/`timeout 600`),
`NM_*`, коды 0/2/3/1. Мёртвых ссылок на удалённые `ARTSHA/PLAT/MARK` нет (`grep` → 0).
Все 5 параметров функции используются (argv[1..5]); `stage_ok` входит в конъюнкцию →
NEW-MAJOR-1 r6 сохранён.

## 2. Премиса (какие поля реально пишет стадия) — подтверждена

`phi_lib.py` (51b751604ce0a5e4): `Stage.__init__` → `stage/started_at/device/budget_s/
stage_sha256_16/torch/models/errors/truncated`; `finish()` → `ok/duration_s/finished_at`
+ `print(self.marker)` (stdout, **не** в `self.out`); `run_stage()` → `data_ok`
(при наличии `stage_has_data`, он есть: `phi_s11_importance.py:980`). Полей
`done_marker`/`platform` нет ни в коде, ни в реальном артефакте.

Реальный артефакт (`results/kaggle_out/phi-s11r2c/results/theory_phi/s11r2c.json`,
642052 B, sha16 `60aa0de19228dfd3`): `ok=True data_ok=True truncated=False
device=cuda errors={} stage_sha256_16=4ca4ee2bfff5b6ba`, модели 26/40/40,
`platform`/`done_marker` = MISSING. Т.е. r8-гейт проверяет только существующие поля.

## 3. ALREADY на РЕАЛЬНОМ артефакте — воспроизведено, remote-опроса нет

`PATH` с fail-closed шимом `kaggle` (лог каждого вызова; push невозможен),
`timeout 120 bash tools/kaggle_s11_r2c_full.sh`:

```
rc=2
S11R2C_T4_ALREADY 60aa0de19228dfd3
kaggle calls: (none — ни одного вызова CLI)
```

Совпало с замером автора. Выход происходит ДО `kaggle kernels status` (ветка 1 раньше 1b),
поэтому «в логе только строка ALREADY» — подтверждено логом вызовов, а не глазами.

## 4. Дискриминация гейта — 14 кейсов × 2 пути (ALREADY и post-pull)

Харнесс: копия файла с 9 подстановками (PY/LIB/AIO/STAGE + PLOG/PUSHLOG/OUTBASE/KDIR/pull.log);
обратная подстановка → `4de2f6c5` (sha сверен). Шимы `kaggle` (status/push/output),
`output` отдаёт заданный артефакт, `rm -rf $OUTBASE` не выходит за `/tmp/r8revA`.

| кейс | ALREADY-путь (rc) | post-pull (rc / CHK) | ожидание |
|---|---|---|---|
| good (ok/data_ok=True, trunc=False, cuda, 3 модели 26/40/40, sha свой) | **2 ALREADY** | **0 OK** | OK |
| data_ok=False | 1, NOT-ALREADY | 1 `data_ok=False` | FAIL |
| truncated=True | 1 | 1 `truncated=True` | FAIL |
| device=cpu (+`platform="cpu:fp32"`) | 1, NOT-ALREADY | 1 `device=cpu` | FAIL (NEW-MINOR-4) |
| errors={"m":"x"} | 1 | 1 `errors={'m': 'x'}` | FAIL |
| stage_sha=deadbeef… | 1 | 1 `stage_ok=False` | FAIL (NEW-MAJOR-1 r6 жив) |
| 2 модели | 1 | 1 `r2c_docs={gpt2:26, opt:40}` | FAIL |
| errors=None | 2 ALREADY | 0 OK | OK (как заявлено) |
| n_docs_r2c=25 у gpt2 | 1 | 1 `r2c_docs={gpt2:25,…}` | FAIL |
| models=null | 1, NOT-ALREADY | 1, **диагностика пустая** | FAIL (см. NOTE-1) |
| нет data_ok / нет device / ok=False / truncated="false" | 1 | 1 (`data_ok=None`, `device=None`, `ok=False`, `truncated=false`) | FAIL |

Ложных OK нет; `errors=None` не ломает; строгость `truncated is False`/`is True`
работает как заявлено (`"false"` строкой — FAIL).

**Контроли на версии r7 (`597fe0bf`) — тесты чувствительны:**
`pp real` → rc=1 `json_invalid: marker=None errors={} r2c_docs={26,40,40} stage_ok=True`
(ровно живой FAIL 02:23, NEW-MAJOR-2 воспроизведён); `al real` → NOT-ALREADY (ALREADY
не срабатывал никогда). NEW-MINOR-4 изолирован артефактом с `done_marker/platform`,
но `device=cpu`: r7 → **ALREADY rc=2 и OK rc=0** (принимает cpu-артефакт), r8 →
NOT-ALREADY/FAIL; `marked_good` → r8 ALREADY/OK (ложного отказа нет).

**Нетронутые секции живы (прогон по r8-харнессу):** `WAIT_ONLY=1` + ERROR/CANCELED/
PENDING → rc=3, push=0; default + RUNNING → BUSY rc=3, push=0; `--dry-run` без FINAL →
`S11R2C_T4_DRY_OK` rc=0.

## 5. Находки

- **F-NEW-MAJOR-2 (гейт требовал несуществующие поля) — RESOLVED.** Замерено на реальном
  артефакте: r7 давал `marker=None` FAIL, r8 даёт ALREADY rc=2 и OK rc=0; ALREADY
  срабатывает до remote-опроса (0 вызовов `kaggle`), второй прогон не пушится.
- **F-NEW-MINOR-4 (ok-check не сверял платформу) — RESOLVED** для `device`: cpu-артефакт
  FAIL в обоих путях (контроль: r7 его принимал). Остаток — dtype (см. NEW-MINOR-5).
- **NEW-MINOR-5 (не блокирует r8, УЖЕ исправлен автором в `1be3699d`):** в
  `4de2f6c5` половина «bf16» не сверялась, хотя реальное поле есть —
  `models.<n>.dtype = "torch.bfloat16"`. Замер: артефакт cuda+`dtype=torch.float32` на
  `4de2f6c5` → `S11R2C_T4_OK` (принимается), на `1be3699d` → FAIL (dtype_ok);
  реальный артефакт на `1be3699d` → ALREADY rc=2 / OK rc=0 (dtype_ok=True),
  т.е. авторская правка не повторяет NEW-MAJOR-2.
- **NEW-NOTE-1 (fail-closed, но диагностика пустая):** `models: null` →
  `AttributeError: 'NoneType' object has no attribute 'get'` в `docs_ok`
  (`d.get("models", {})` не защищён от None, в отличие от `models_ok`), итог —
  `S11R2C_T4_FAIL json_invalid: ` с ПУСТЫМ хвостом; в ALREADY-ветке traceback вообще
  подавлен. Направление отказа безопасное (FAIL), но причина не видна. Тот же
  паттерн был в r7 (pre-existing).
- **NEW-NOTE-2 (наблюдаемость, новая):** ALREADY вызывает `artifact_ok … >/dev/null 2>&1`,
  поэтому строка «локальный артефакт есть, но не подходит (ok/поля/sha)» больше НЕ несёт
  значений — r7 печатал `sha_art/plat/mark`. Предложение: `ALREADY_DIAG=$(artifact_ok …)`
  и печатать его в ветке «не подходит».
- **NEW-NOTE-3:** `--dry-run` недостижим при валидном локальном артефакте (ALREADY
  выходит rc=2 раньше); замерено. Практический ущерб ≈0 (при неизменных исходниках
  сборка идентична), но в шапке это не оговорено.
- **NEW-NOTE-4 (carried, не закрыт с r6/r7):** диагноз по-прежнему называется
  `json_invalid`, хотя JSON валиден (напр. `device=cpu`).

## 6. Побочные эффекты и инцидент окружения

- Реального push не было: `/tmp/kphi_s11r2c_full_last_push.log` отсутствует, PLOG 407 B,
  mtime 01:04, URL `voroninmichael/prism-phi-s11-r2c-full-t4-bf16` на месте. Реальный
  артефакт не тронут: `60aa0de19228dfd3`, mtime 30.11 23:16.
- `kaggle` вызывался 1 раз, read-only: `kernels status …-t4-bf16` → `KernelWorkerStatus.COMPLETE`.
- `pid 1056653` мёртв (`/proc` нет). Живых инстансов РЕАЛЬНОЙ обёртки нет; все прогоны —
  `/tmp/r8revA/*`, шим fail-closed. Файлы репо я не менял (все мои артефакты в `/tmp`).
- **Инцидент (мой):** мой первый рабочий каталог `/tmp/r8chk` совпал с каталогом
  параллельного экземпляра ревьюера; мой `rm -rf /tmp/r8chk && mkdir` в 03:08 снёс его
  дерево под живым процессом (`pid 1480067/1480068`, cwd `(deleted)`). На репо и Kaggle
  это не повлияло (его режим был `WAIT_ONLY=1`: при COMPLETE/RUNNING push невозможен,
  при нечитаемом статусе — exit 3). Дальше я работал в `/tmp/r8revA`. Причина —
  отсутствие уникального суффикса у каталога харнесса (рекомендация: `$D=/tmp/r8rev_$$`).

## Итог

Обе заявленные находки закрыты по существу и замерены, в т.ч. на РЕАЛЬНОМ T4-артефакте:
ALREADY срабатывает (rc=2, до remote-опроса), post-pull даёт OK, а r7 на тех же байтах
давал `marker=None` FAIL. Гейт дискриминирует все 14 кейсов в обоих путях, ложных OK нет,
netронутые секции ведут себя как до правки. Открытыми остаются только неблокирующие
диагностические NOTE-1..4; NEW-MINOR-5 (bf16) автором уже исправлен в следующей ревизии.

Оговорка о scope: вердикт относится к `4de2f6c5`; файл на диске уже `1be3699d` (правка
автора 03:18, по ней сделаны 3 замера выше) — полного ревью `1be3699d` не было.

VERDICT: PASS
REVIEW_R2C3_DONE
