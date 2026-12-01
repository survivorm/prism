# AT8_5 r2.3 / AT8_5b r4 — отчёт исполнителя (блокеры РБ1–РБ3 дельта-ревью r2)

Вход: `docs/dynamic/AT8_5_AT8_5B_REVIEW_R2.md` (sha256
`fc2155c396375abffb04ddf32ec2533390af6c7513bbc464d27f4b35a1926dc3`, `VERDICT: REVISE`).
Сопутствующие файлы: `docs/dynamic/AT8_5_R2B_EXEC_NOTES.md` (решения по сомнениям),
`docs/dynamic/AT8_5_R2B_SELFAUDIT.md` (само-аудит п.1–11, написан ДО прогона).
Ничего не коммитилось. Сторы не перепускались и не изменены.

Итог: **все три блокера закрыты; перепуск disk-only прошёл с нулём неожиданных расхождений;
вердикты не изменились.**

---

## 1. Что изменено (файл:строка → до/после)

### 1.1 `experiments/at8/AT8_5.py` (sha256 `16e19b4ba856d374…`, был `608b6690d122799d…`)

| место | до | после | блокер |
|---|---|---|---|
| `:31` | `SUBREV = "r2.2"` | `SUBREV = "r2.3"` | шаг 3 |
| `:210` | `def doc_geometry(store):` | `def doc_geometry(store, problems=None):` | РБ2 |
| `:226-231` | `raise ValueError(f"S2: {name}: D={D} != T-cut-1={T-cut-1}")` | `msg = f"S2: {name}: D={D} != T-cut-1={T-cut-1}"`; `if problems is None: raise ValueError(msg)`; `problems.append(msg); continue` (док отбрасывается) | РБ2 |
| `:234-235` | — (не было) | `if not geo: return geo, None` | РБ2 (guard) |
| `:561-563` | `geo, d_com = doc_geometry(store)` … `problems = []` (после) | `problems = []` **до** вызова, `geo, d_com = doc_geometry(store, problems)` | РБ2 |
| `:564-567` | — (не было) | `if d_com is None:` → лог + `return write_instrument_defect("; ".join(problems), got)` | РБ2 (guard) |
| `:568-570` | `logline(f"доков … D<127: …")` | та же строка + `+ (f"; геометрия отброшена: {problems}" if problems else "")` | РБ2 |
| `:591-594` | `return write_instrument_defect(f"S2: {exc}", got_sha)` | `return write_instrument_defect(str(exc), got)` (+`status = "ok"`) | **РБ1** |
| `:556, :566, :593` | `status` оставался `"crash"` на путях записи claim | `status = "ok"` перед каждым `return write_instrument_defect(...)` | РБ1 (лог-статус) |
| `:715` | `return 0` | `return 1 if verdict == "INSTRUMENT_DEFECT" else 0` | см. NOTES п.1 |
| `:718` | `if status != "ok":` | `if status == "crash":` | РБ1 (лог-статус) |

Статическое подтверждение РБ1: `python3 -m pyflakes` на HEAD давал
`AT8_5.py:569:58: undefined name 'got_sha'`; на текущей версии предупреждения нет.

### 1.2 `experiments/at8/AT8_5b.py` (sha256 `a23c50fea0617b44…`, был `e39eb9edcd4c1bb7…`)

| место | до | после | блокер |
|---|---|---|---|
| `:32` | `SUBREV = "r3"` | `SUBREV = "r4"` | шаг 3 |
| `:488-490` | `return write_instrument_defect(f"S2: {exc}", sha)` | `return write_instrument_defect(str(exc), sha)` (+`status = "ok"`) — двойной префикс `S2: S2:` снят | **РБ1** |
| `:583` | `return 0` | `return 1 if va == "INSTRUMENT_DEFECT" else 0` | см. NOTES п.1 |
| `:586` | `if status != "ok":` | `if status == "crash":` | РБ1 (лог-статус) |

Правила/зоны/пороги/статистика в обеих машинах не тронуты (полный остаток диффа — в
`AT8_5_R2B_SELFAUDIT.md`, п.1).

### 1.3 `experiments/at8/validate_at8_5_machine.py` (sha256 `4390078bc560f685…`)

Добавлены: `import shutil, tempfile` (`:20-21`), `_PATCHED` (`:175`), `_main_on_store`
(`:178`, вызывает `main()` на tmp-копии стора, патчит
`STORE/OUT/MANIFEST/LOG/CLAIM_R3/init_trackio`, восстанавливает в `finally`, удаляет tmp),
`defect_builderror` (`:213`), `defect_geometry` (`:237`), `defect_geometry_all` (`:272`),
`DEFECT_CASES` (`:301`); цикл вызова + `defect_cases` в калибровку + счётчик проверок
`len(CASES) + 3 + len(DEFECT_CASES)` вместо литерала.

### 1.4 `experiments/at8/validate_at8_5b_machine.py` (sha256 `a37f131e61944863…`)

Аналогично: `import json, shutil, tempfile`, `_PATCHED` (`:167`), `_main_on_store` (`:170`),
`defect_builderror` (`:198`), `defect_geometry` (`:225`), `DEFECT_CASES` (`:249`), счётчик
`len(CASES) + 4 + len(DEFECT_CASES)`.

### 1.5 ТЗ (только §10, правки сделаны ДО прогона шага 3)

* `docs/TZ_AT8_5.md` §10: добавлена запись `- **r2.3** …` (файл теперь sha256
  `180f8e5531969e3420031ed2602b96064a3168b3f4be1d5696735c1ed7f5a48c`).
* `docs/TZ_AT8_5b.md` §10: добавлена запись `- **r4** …` (sha256
  `bb38186781fcb43ba31ddeab7fd5f5be57f1a6ef2aa653179df1f60dc2e12c7c`).
* Других правок в ТЗ нет (`git diff --stat docs/TZ_AT8_5.md docs/TZ_AT8_5b.md` — только §10).
* Sha собственного claim'а в §10 не вписана сознательно: любая правка ТЗ после прогона снова
  рассогласует `tz_sha256` (предмет РБ3). После прогона ТЗ не менялся — см. п.4.

---

## 2. Результат каждого теста (вывод строкой)

`python3 experiments/at8/validate_at8_5_machine.py` → RC=0, последние строки и новые кейсы
(полный лог: `/tmp/val_at8_5_final.log`):

```
PASS persistent: got=CE_PERSISTENT (expect=CE_PERSISTENT) — 4/4 доз: [2, 4, 8, 16]
PASS localized_finite: got=CE_LOCALIZED_FINITE (expect=CE_LOCALIZED_FINITE) — 4/4 доз: [2, 4, 8, 16]
PASS decay_tail: got=CE_DECAY_TAIL (expect=CE_DECAY_TAIL) — 4/4 доз: [2, 4, 8, 16]
PASS null: got=CE_NULL (expect=CE_NULL) — 4/4 доз: [2, 4, 8, 16]
PASS localized_stable: got=CE_LOCALIZED_STABLE (expect=CE_LOCALIZED_STABLE) — 4/4 доз: [2, 4, 8, 16]
PASS inconsistent_doses: got=CE_INCONSISTENT_ACROSS_DOSES (expect=CE_INCONSISTENT_ACROSS_DOSES) — ни одна ветвь не набрала 3/4: ['CE_LOCALIZED_FINITE', 'CE_PERSISTENT', 'CE_DECAY_TAIL', 'CE_NULL']
PASS instrument_defect_posctrl: got=INSTRUMENT_DEFECT — позитивный контроль rand−ctrl не значим (ожидание >0)
coverage: 144 конфигураций профиля (×4 дозы), без вердикта: 0, catch-all: 55, ветвей встречено: 6/6, stable-профилей: 3
3/4: CE_LOCALIZED_FINITE (3/4 доз: [2, 4, 8]) | 2/4: CE_INCONSISTENT_ACROSS_DOSES (ни одна ветвь не набрала 3/4: ['CE_LOCALIZED_FINITE', 'CE_LOCALIZED_FINITE', 'CE_NULL', 'CE_NULL'])
PASS instrument_defect_builderror: rc=1 claim=yes verdict=INSTRUMENT_DEFECT gates=['gate_fail'] reason=S2: n2: рядов 15/15/15 != доков 16
PASS instrument_defect_geometry: rc=1 verdict=INSTRUMENT_DEFECT reason=S2: chat_0: D=999 != T-cut-1=127 | strict(без problems)=ValueError: S2: x: D=999 != T-cut-1=4
PASS instrument_defect_geometry_all: rc=1 verdict=INSTRUMENT_DEFECT reason=S2: a: D=999 != T-cut-1=49; S2: b: D=999 != T-cut-1=49
calibration → results/AT8/AT8_5_machine_calibration.json
all 12 проверок машины: PASS
```

Ветка РБ1 в AT8_5 раньше падала так (ревью r2): `NameError: name 'got_sha' is not defined`;
теперь — `claim=yes verdict=INSTRUMENT_DEFECT` (строка выше). Строка `CRASH: status=crash`
из логов tmp-прогонов исчезла (проверено сравнением вывода с первым прогоном тестов до
правки статуса).

`python3 experiments/at8/validate_at8_5b_machine.py` → RC=0 (полный лог:
`/tmp/val_at8_5b_final.log`):

```
PASS persistent: A=CE_PERSISTENT B=LOOP_SPECIFIC (expect A=CE_PERSISTENT)
PASS localized_finite: A=CE_LOCALIZED_FINITE B=LOOP_SPECIFIC (expect A=CE_LOCALIZED_FINITE)
PASS decay_tail: A=CE_DECAY_TAIL B=LOOP_SPECIFIC (expect A=CE_DECAY_TAIL)
PASS null: A=CE_NULL B=UNDETERMINED (expect A=CE_NULL)
PASS localized_stable: A=CE_LOCALIZED_STABLE B=LOOP_SPECIFIC (expect A=CE_LOCALIZED_STABLE)
PASS inconsistent_doses: A=CE_INCONSISTENT_ACROSS_DOSES B=LOOP_SPECIFIC (expect A=CE_INCONSISTENT_ACROSS_DOSES)
PASS instrument_defect_posctrl: A=INSTRUMENT_DEFECT
coverage: 144 конфигураций, без вердикта 0, catch-all 55, ветвей 6/6, stable 3
3/4: CE_LOCALIZED_FINITE | 2/4: CE_INCONSISTENT_ACROSS_DOSES
PASS instrument_defect_builderror: rc=1 claim=yes verdict=INSTRUMENT_DEFECT gates=['gate_fail'] reason='S2: n2: рядов != доков 32'
PASS instrument_defect_geometry: rc=1 verdict=INSTRUMENT_DEFECT reason='S2: chat_0: D != T-cut-1'
calibration → results/AT8/AT8_5b_machine_calibration.json
all 12 проверок машины AT8_5b: PASS
```

Прогон машины по шагу 3 (по `./run_one.sh`, `RUN_RC` — факт из лога лончера):

```
$ setsid nohup ./run_one.sh at8_5_r23 "python3 experiments/at8/AT8_5.py" &     # /tmp/at8_5_r23.log
[    4.8s] claim → results/AT8/AT8_5_CE_LOCALIZATION.json (sha 90e3fd11d1de32e3…); verdict=CE_INCONSISTENT_ACROSS_DOSES
[    4.8s] AT8_5_DONE
RUN_RC=0

$ setsid nohup ./run_one.sh at8_5b_r4 "python3 experiments/at8/AT8_5b.py" &    # /tmp/at8_5b_r4.log
[    4.5s] claim → results/AT8/AT8_5b_CE_LOCALIZATION.json (sha 2efe4c640bf2aba4…)
[    4.5s] AT8_5B_DONE
RUN_RC=0
```

Прочие гейты: `python3 tools/gate_all.sh` → `gate_all: total=53s rc=0`
(`G1: test_named=7 collected=21 dead=0 dead_allowlisted=5 allowlist_unused=0`).

---

## 3. Сравнение claim'ов до/после

До прогона сохранены: `/tmp/at8_5_prev.json` (sha `16763267cf665347…`, r2.2) и
`/tmp/at8_5b_prev.json` (sha `72bd087fc0329f68…`, r3).

AT8_5 (`results/AT8/AT8_5_CE_LOCALIZATION.json`):

```
keys only in prev: [] | only in new: []
ALL differing top-level fields: ['machine_subrevision', 'script_sha256', 'started_at', 'tz_sha256', 'wall_s']
UNEXPECTED diffs: []
 - machine_subrevision: r2.2 -> r2.3
 - script_sha256: 608b6690d122799d… -> 16e19b4ba856d374…
 - started_at: 2026-12-01T11:54:57.209586+00:00 -> 2026-12-01T12:15:13.608644+00:00
 - tz_sha256: 4709b9b23ed9fa49… -> 180f8e5531969e34…
 - wall_s: 6.6 -> 4.8
```

AT8_5b (`results/AT8/AT8_5b_CE_LOCALIZATION.json`):

```
keys only in prev: [] | only in new: []
ALL differing top-level fields: ['machine_subrevision', 'script_sha256', 'started_at', 'tz_sha256', 'wall_s']
UNEXPECTED diffs: []
 - machine_subrevision: r3 -> r4
 - script_sha256: e39eb9edcd4c1bb7… -> a23c50fea0617b44…
 - started_at: 2026-12-01T11:55:34.809035+00:00 -> 2026-12-01T12:15:26.120268+00:00
 - tz_sha256: 2a80f41028990811… -> bb38186781fcb43b…
 - wall_s: 4.8 -> 4.5
```

Совпало всё остальное, включая `theta_pos`, `per_dose`, `two_part`, `zones_stats`, `holm`,
`s3_common_docs`, `independent_corners`, `lodo`, `d_bar`, `n_bar`, `pos_control`, `power`,
`null_flat`, `report_long`, `n_docs`, `domains`, `machine`, `store_sha256`, `alignment`.
Разрешённых полей из постановки (7) коснулись 5: `finished_at` в claim'ах нет (он только в
манифестах), `store_sha256` не изменился (стор тот же) — расхождений сверх списка нет,
STOP не сработал.

Калибровки валидатора: раздел `cases` побайтово совпал с HEAD, добавлен только ключ
`defect_cases`; перегенерация детерминирована (два подряд прогона валидатора дают
`results/AT8/AT8_5_machine_calibration.json = 178d4153a32a5fd2…`,
`results/AT8/AT8_5b_machine_calibration.json = 9b3d52d511365021…`).

---

## 4. sha256 новых claim'ов, `tz_sha256` и провенанс

```
$ sha256sum results/AT8/AT8_5_CE_LOCALIZATION.json
90e3fd11d1de32e3ff487286e480442d8c1403bb9250ca147f186d0531793c64
$ sha256sum results/AT8/AT8_5b_CE_LOCALIZATION.json
2efe4c640bf2aba4fc97b5ddc9d08ef90ebe32b1d17ed7a1d96aba310051bc9d

$ sha256sum docs/TZ_AT8_5.md
180f8e5531969e3420031ed2602b96064a3168b3f4be1d5696735c1ed7f5a48c   # == claim AT8_5 tz_sha256 ✓
$ sha256sum docs/TZ_AT8_5b.md
bb38186781fcb43ba31ddeab7fd5f5be57f1a6ef2aa653179df1f60dc2e12c7c   # == claim AT8_5b tz_sha256 ✓

$ sha256sum experiments/at8/AT8_5.py experiments/at8/AT8_5b.py
16e19b4ba856d3741903ddd37c6ed2ca53bb2a42bde4c56468cbc9e5de1cf262   # == claim AT8_5 script_sha256 ✓
a23c50fea0617b447f9ed101366878d61fe6ac3c658ae5ab2f4b4c38827ecbfd   # == claim AT8_5b script_sha256 ✓

$ sha256sum results/AT8/AT8_3_LOCALIZATION_store.json results/AT8/AT8_4_store.json
0c9e73099d74d927f374498ef985f952a4e6f990748dfab4e1c5686ec5c55823   # == store_sha256 AT8_5, не изменился
1278d40bab386e84d996b7e7d9975cff35fa9e87923d51ea90bbeb1b1a425fea   # == store_sha256 AT8_5b, не изменился
```

Манифесты (`results/AT8/AT8_5_manifest.json`, `results/AT8/AT8_5b_manifest.json`):
`claim_sha256` = sha соответствующего claim'а (✓ выше), `store_sha256` = sha стора (✓),
`trackio_run = expAT8_5_ce_loc_r2.3` / `expAT8_5b_ce_loc_r4`,
`finished_at = 2026-12-01T12:15:18.449313+00:00` / `2026-12-01T12:15:30.611185+00:00`.

---

## 5. Вердикты и s3 (из артефактов)

AT8_5 r2.3 (`results/AT8/AT8_5_CE_LOCALIZATION.json`, лог `logs/AT8/AT8_5_run.log`):

```
verdict                = CE_INCONSISTENT_ACROSS_DOSES
verdict_reason         = ни одна ветвь не набрала 3/4: ['CE_NULL', 'CE_NULL', 'CE_LOCALIZED_FINITE', 'CE_LOCALIZED_FINITE']
two_part               = exploratory TIE ("ничья 2/4"), confirmatory CE_TAIL_NULL ("4/4")
q_closure_status       = OPEN (долг: доза-нарушитель, ≤30 мин)
theta_pos              = 0.266237190625 / 0.3113706125 / 0.419820971875 / 0.43610135 (n=2/4/8/16)
d_star                 = 18 / 21 / 20 / 23
gates                  = {s_sha PASS, s2 PASS, s3 "PASS (sha доков 16/16)", s9 PASS, s_pos PASS, s_null_flat PASS}
lodo                   = 4/4 фолда CE_NULL, lodo_all_same=false
```

AT8_5b r4 (`results/AT8/AT8_5b_CE_LOCALIZATION.json`, лог `logs/AT8/AT8_5b_run.log`):

```
verdict_full           = CE_LOCALIZED_FINITE·UNDETERMINED   (A: 3/4 доз: [2, 4, 16]; B: ΔS ниже порога/незначима)
q_closure_status       = ANSWER_NO по устойчивости/локализации (канал CE, loop-vs-text, d<=96): след не солитон
gates.s3               = 14/16      (расходятся code_2, code_3 — как в r3)
theta_pos              = 0.24715345653749857 / 0.27735077163190636 / 0.3415833012758137 / 0.44806023208339735
d_star                 = 18 / 18 / 25 / 15
lodo                   = 3/4 CE_LOCALIZED_FINITE (совпал), math → CE_INCONSISTENT_ACROSS_DOSES
pos_control_pass       = true; s3_common_docs.n_common = 16, n_same = 14
```

Оба вердикта и `s3` совпали с r2.2/r3 — приёмка шага 3 выполнена.

---

## 6. Что осталось архитектору (не моё по скоупу)

* РБ4 (`ref-exp.md:2829` `d*` 21→18), РБ5 (утверждение «claim r2.1 сохранён: sha 24d5f945…»
  осталось в §10 без правки — переписать его сейчас нельзя: любая правка ТЗ после прогона
  рассогласует `tz_sha256`; требуется либо правка до следующего перепуска, либо перепуск
  после правки), РБ6 (`q_closure_status` 5b = `ANSWER_NO` vs `OPEN (долг)` в доках, шапка
  `TZ_AT8_5b.md` r1, `ref-impl.md`).
* Уточняющие RM1–RM11 (в т.ч. `seam_decay_k_vs.k`, `log_md5`/`finished_at` в claim'ах,
  always-None `init_trackio`, имена `MACHINE`/`SUBREV`, формат `gates.s3`, `d*`-окно).
  Числа r2.3/r4 это не меняет: прогон воспроизведён побайтово по всем полям.

## 7. Список файлов, которых я касался

Изменены: `experiments/at8/AT8_5.py`, `experiments/at8/AT8_5b.py`,
`experiments/at8/validate_at8_5_machine.py`, `experiments/at8/validate_at8_5b_machine.py`,
`docs/TZ_AT8_5.md` (§10), `docs/TZ_AT8_5b.md` (§10); перегенерированы машинами/валидаторами:
`results/AT8/AT8_5{,b}_CE_LOCALIZATION.json`, `results/AT8/AT8_5{,b}_manifest.json`,
`results/AT8/AT8_5{,b}_machine_calibration.json`, `logs/AT8/AT8_5{,b}_run.log`,
`.trackio/` (gitignored). Созданы: `docs/dynamic/AT8_5_R2B_EXEC_NOTES.md`,
`docs/dynamic/AT8_5_R2B_SELFAUDIT.md`, этот отчёт.
Не трогались: сторы, `docs/paper.md`, `docs/ref-exp.md`, `docs/ref-impl.md`,
`experiments/at8/AT8_5_audit.py` (его правит параллельный воркер).

AT8_5_R2B_DONE
