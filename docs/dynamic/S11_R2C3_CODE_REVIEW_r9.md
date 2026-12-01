# S11 r2c.3 — code review, РАУНД R9 (МИКРО: NEW-MINOR-5 — bf16-половина платформы)

Reviewer: внешний, раунд 9 (микро-скоуп: одна находка r8). Предмет: `tools/kaggle_s11_r2c_full.sh`
`4de2f6c5fa0b8428` (r8) → `1be3699d6d78fb71` (текущая). Модели не грузились; файлы репо не
менялись (вся работа — `/tmp/r9chk/*`); реального `kaggle kernels push` не было (§4).

## 0. sha до/после, нетронутые файлы, bash -n, CJK

```
1be3699d6d78fb71  tools/kaggle_s11_r2c_full.sh  (на старте и на финише ревью)             OK
e7ae4e8348e38414  experiments/_audit_checks/phi_s11_pilot_r2c.py                          OK
374f8ac2d74523a7  experiments/_audit_checks/phi_s11_importance.py                         OK
b10565b5724a071c  experiments/_audit_checks/s11_units.py                                  OK
db3c5e36fab7d733  experiments/_audit_checks/s11_pilot_merge.py                            OK
f0acffdeb73acad2  tools/phi_s11_analysis.py                                               OK
7a2d2dd0fd7abf20  tools/phi_s11_artifact_check.py                                         OK
f28b02020a7f5a9e  experiments/_audit_checks/s11_machine_regression.py                     OK
51b751604ce0a5e4  experiments/_audit_checks/phi_lib.py (не менялась с r8)                  OK
```

`bash -n` → rc=0. CJK-гейт по файлу правки → пусто (rc=1). Файл 247 → 252 строки, `+8/−3`.

## 1. Дифф 4de2f6c5 → 1be3699d — ровно 2 хунка, оба в `artifact_ok`

«До» не по памяти: взята харнесс-копия ревьюера r8 (`/tmp/r8rev/prism/tools/kaggle_s11_r2c_full.sh`,
её 6 подстановок путей) и обратно подставлены реальные пути (`pull.log`×2, PLOG, PUSHLOG,
OUTBASE×2, KDIR) → `4de2f6c5fa0b8428b209bdbcb2b8726ab270d2a262a9e01ce8dd7c3ff0a39ac1`, байт-в-байт.

| хунк | содержимое | строки после |
|---|---|---|
| `@@ -70,6 +70,10 @@` | `dtype_ok = all(str((m or {}).get("dtype", "")).endswith("bfloat16") for m in (d.get("models") or {}).values())` + комментарий-обоснование | 73–76 |
| `@@ -77,11 +81,12 @@` | `dtype_ok` в конъюнкции `ok`; `dtypes=` и `dtype_ok=` в print-строке (`dtypes` — новое имя) | 84, 87–89 |

`diff` покрывает файл целиком: вне этих двух хунков — 0 изменённых строк, т.е. wait-only
allowlist, PUSHLOG/PLOG, RESUME, wait-цикл, ветка ALREADY, pull, CJK-гейт, dry-run и сборка
байт-в-байт как в r8. Ничего лишнего в `+8` не добавлено (комментарий — 2 строки из 4).

## 2. F-NEW-MINOR-5 → **RESOLVED**

Гейт теперь сверяет bf16-половину платформы по реальному полю артефакта (`models.<имя>.dtype`),
как и предлагал r8 (`endswith("bfloat16")` — принимает и `torch.bfloat16`). Проверка стоит в том
же единственном гейте `artifact_ok`, поэтому действует и в ALREADY, и в post-pull. Отсутствие поля
(`m` без `dtype`, `dtype: null`) даёт `False` — fail-closed. Вакуумный `all([])` на пустых
`models` безвреден: `models_ok` требует ровно 3 модели.

## 3. Поведение (замеры)

**Реальный T4-артефакт** (`results/kaggle_out/phi-s11r2c/.../s11r2c.json`, sha16
`60aa0de19228dfd3`, поля: ok/data_ok=True, truncated=False, device=cuda, errors={},
stage_sha256_16=4ca4ee2bfff5b6ba, dtype=`torch.bfloat16` ×3, n_docs_r2c 26/40/40):
`timeout 120 bash tools/kaggle_s11_r2c_full.sh` → `S11R2C_T4_ALREADY 60aa0de19228dfd3`, **rc=2**,
вызовов `kaggle` — 0 (лог шима пуст) → ни push, ни pull, ни remote-опроса. mtime/sha артефакта
после прогона не изменились (23:16:47 / `60aa0de19228dfd3…`).

**Гейт дискриминирует** (синтетика = клон T4-артефакта в `/tmp`, меняется только `dtype`/поле;
исполнялся ФРАГМЕНТ `artifact_ok` дословно из файла — `grep` подтвердил, что текст функции
является подстрокой файла):

| вход | rc | `dtype_ok` | итог |
|---|---|---|---|
| все `torch.bfloat16` (как в T4) | 0 | **True** | OK |
| одна модель `torch.float32` | 1 | **False** | FAIL |
| все три `torch.float32` | 1 | **False** | FAIL |
| все `torch.float16` | 1 | False | FAIL |
| поле `dtype` отсутствует у всех | 1 | False | FAIL |
| `dtype: null` у одной | 1 | False | FAIL |
| `device: cpu` (регресс NEW-MINOR-4) | 1 | True | FAIL (dev_ok) |

Тот же набор через ПОЛНЫЙ скрипт (харнесс-копия = файл репо с 6 подстановками путей; обратная
подстановка → `1be3699d6d78fb71`, `r == src` → True): `all_bf16` → `S11R2C_T4_ALREADY` rc=2,
0 вызовов; `one_fp32` и `all_fp32` → ALREADY не срабатывает (печатается «локальный артефакт
есть, но не подходит»), т.е. артефакт отвергнут обеими ветками до пуша. Push в этих двух прогонах
перехвачен шимом (`exit 9`, 3 записи в логе) — реального пуша не было; прогоны ушли в
`push попытка 1/2 не прошла` и были сняты по `timeout`.

Обоснование «fp32 на cuda возможен только намеренным `PRISM_DTYPE`» — из ячейки: cell1
хардкодит `os.environ['PRISM_DTYPE'] = 'bf16'` (строка в builder'е скрипта). Сверено с файлом.

## 4. Живые инстансы, PLOG, отсутствие побочных эффектов

- Живых инстансов обёртки нет: `pgrep -af kaggle_s11_r2c_full` → только процессы моего
  собственного пига/промта (отфильтрованы), `rc=1`. Новых не запускал.
- PLOG цел: `/tmp/kphi_s11r2c_full_push.log` — 407 B, mtime 01:04, sha16 `a78e5eae7d072355`,
  URL `voroninmichael/prism-phi-s11-r2c-full-t4-bf16`. Реальных `kaggle`-вызовов в моих прогонах
  0 (реальный файл) + 3 перехваченных шимом, все `exit 9`.
- Все мои артефакты — `/tmp/r9chk/*` (харнесс-копия, синтетика, шим, фрагмент гейта). Тестовых
  процессов не осталось.

## 5. Новые находки

**NEW-NOTE-2 (не блокирует, документация):** шапка (стр. 13–15) и комментарий перед `artifact_ok`
(стр. 60–62) перечисляют поля гейта без `dtype`/bf16 — после правки комментарии описывают гейт
уже; фактический состав полей виден только по коду и по строке print. Причина фактическая: скоуп
r9 требовал дифф ровно в 2 хунках, правка комментариев в него не входила. Гейт при этом строже,
чем описан в шапке, — на решение это не влияет.

**NEW-NOTE-1 (r8, не блокирует, fail-closed) — остаётся открытой, не регрессия:** на артефакте с
`models: null` гейт падает в rc=1 с пустым stdout (трейсбек в stderr; `docs_ok` использует
`d.get("models", {})` — `dtype_ok` уже безопасен, `models_ok` тоже). Замерено в этом раунде:
`m_nullmodels` → `stdout=[]`, rc=1. Диагностируемость, не дыра.

Блокирующих находок нет.

## NOTES

- Первый `stat` PLOG в моей сессии упал из-за опечатки в пути (`kphi_s11_r2c_full_push.log`
  вместо `kphi_s11r2c_full_push.log`); повторный замер по правильному пути — файл цел (см. §4).
  В выводы ничего из ошибочного замера не попало.
- В `/tmp/r9chk/h/out` лежат клоны T4-артефакта; исходный артефакт в репо не затронут.
- Сомнений, требующих STOP, нет.

## Итог

NEW-MINOR-5 закрыт по существу и ровно в заявленном объёме: bf16-половина платформы сверяется
реальным полем `models.*.dtype` в том же общем гейте, реальный T4-результат по-прежнему
принимается (ALREADY rc=2 без единого `kaggle`-вызова), fp32/fp16/отсутствие `dtype` — FAIL в обеих
ветках, инварианты r6–r8 (stage_sha, device, 3 модели, 26-40-40, errors, truncated) сохранены.
Дифф — ровно 2 хунка внутри `artifact_ok`, `bash -n` чистый, CJK пусто, 8 посторонних файлов
не тронуты, живых инстансов и реальных push нет. Открыто неблокирующее: NEW-NOTE-2 (комментарии
не упоминают dtype) и NEW-NOTE-1 из r8 (пустая диагностика на битом JSON, fail-closed).

VERDICT: PASS
REVIEW_R2C3_DONE
