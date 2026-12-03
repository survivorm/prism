# S11 r7 — ревью кода R4: краш-фикс кандидата запуска (KeyError в `build_pairs_qa7`)

Ран: внешний ревьюер, disk-only, модель не загружалась, /data не трогался.
Объект: `experiments/_audit_checks/s11_v3_probe_r7.py` @ sha16 `58fad5061d2d1c8e` (коммит `afe9ae0`).
Основание: R3-ревью кода `docs/dynamic/S11_R7_CODE_REVIEW_R3.md` (PASS, объект — файл sha16 `f703c1c32a3fb7a1`).

## 0. Sha-гейт

| Артефакт | Ожидалось (префикс) | Факт | Итог |
|---|---|---|---|
| `experiments/_audit_checks/s11_v3_probe_r7.py` | `58fad5061d2d1c8e` | `58fad5061d2d1c8e…` | ✅ |
| `docs/TZ_S11_R7_GRAFT.md` | `519f6a01386a814e…fdf7` (полный) | `519f6a01386a814e510262c7…` | ✅ |

Sha-гейт пройден → ревью продолжается. Терминология промпта: `f703c1c3` и `58fad506` — sha16
содержимого файла, а не git-объекты (`git show f703c1c3` → `invalid object name`); фикс в коммите
`afe9ae0`, R3-объект — `ff8a326`/`513a280`. Косметика, на вердикт не влияет (NOTE-1).

## 1. Краш-механизм — подтверждён

Трейс `/tmp/s11_r7_full.log` (конец, `RUN_RC=1`, перед ним `графт-скан: probes=192 success=49 fwd=288 wall=770.7s qa_pairable={"ok":7,…}`):

```
line 1551, in run7
  pairs_qa += build_pairs_qa7(d, probes, agg_g, cand_g, ctx["thr"], ctx["A_by_doc"])
line 541, in build_pairs_qa7
  if float(A_base[j_l]) > thr_t1 or ...
KeyError: 186
```

- `ctx["A_by_doc"]` — `dict doc -> list` (`:1492 A_by_doc, cand_by_doc = {}, {}`; `:1496 A_by_doc[d] = [float(x) for x in scan["A_mean"][i]]`), а параметр `build_pairs_qa7(..., A_base)` (`:513`) индексируется **позицией**: `A_base[j_l]` (`:541`) и `A_base_b=jnum(float(A_base[j_l]))` (`:555`). `j_l=186 ∉ keys(docs)={0..47}` → `KeyError: 186`. Причина ровно та, что заявлена: dict doc→list вместо per-doc списка.
- Почему не поймал смоук: `j_l` берётся из `band_js(FAR)` (far-полоса позиций ≈ 177..224) — вне ключей-доков всегда; внутренность `for p in cands` исполняется только при наличии пробы с `success` и `A_g ≥ thrT3`. В до-фиксовом смоуке таких проб не было, в полном прогоне — 49 успехов / 7 `qa_pairable=ok`.
- Побочный вариант того же бага: при `j_l ≤ 47` было бы `TypeError: '>' not supported between 'list' and 'float'` — путь был нерабочим всегда, фикс обязателен.
- Другие потребители того же предиката: `grep -n "A_by_doc"` → 6 совпадений, единственный **читатель** — `:1552` (уже с `[d]`); остальные — конструктор (`:1492/:1496`), укладка в `ctx` (`:1507`) и 2 строки новой self-проверки (`:2052/:2053`). `build_pairs_qd7(d, probes, agg_g, cand_g, j_star, NEAR)` (`:1546`) `A_base` не принимает → аналогичного дефекта нет. ✅

## 2. Точность фикса и посторонние правки

`git show --stat afe9ae0`: `s11_v3_probe_r7.py +23/−3`, `S11_R7_EXEC_NOTES.md +17`, `results/local_probe/s11_v3_probe_r7.json +26` (crash-артефакт). Посторонних файлов и правок нет.

Правки ровно три, все по предмету:

1. `:1552` `ctx["A_by_doc"]` → `ctx["A_by_doc"][d]` — семантика верна: `A_base_b` обязано быть базовым A **того же дока** `d`, согласовано с `A_base_a = p["A_base"]` из пробы этого дока; `agg_g`/`cand_g` и так ключуются `(doc, probe_idx)`;
2. battery `+3` (проверки №22): `build_pairs_qa7_per_doc`, `build_pairs_qa7_partner_low_gate`, `caller_passes_per_doc_A` (grep-страховка по исходнику; `_bad22` собрана из частей, чтобы не матчиться самой себе — корректный приём). Первая проверка бьёт ровно по восстановленному пути (успешные пробы + приём пары), вторая — по ветке «партнёр выше thrT1 ⇒ отбой», т. е. по строке `:541`, где и был краш;
3. `RUN_NAME → "expS11_probe_r7_r2"`, `RUN_REVISION → 2` + 2 строки комментария о причине.

`TZ_SHA256`, пороги, сёрчи, `support_stage3`, дизайн — не тронуты (и не требовались).

## 3. Валидация фиксов фактом (смоук `/tmp/s11_r7_smoke5_artifact.json`)

Прочитано и пересчитано по полям артефакта (не по логам):

| Заявлено | Пересчёт | Итог |
|---|---|---|
| 12 док, success=9 | `support.docs` = 0..11 (12), `grafts.probes` = 48, `success` = 9 | ✅ |
| `pairs_q_a_prime` принятая 1: doc5 185/184, ds=1, `A_base_b` опубликован | `{doc:5, probe_idx:0, j_a:185, j_b:184, s_a:40, s_b:41, ds:1, A_g_a:0.0041609, A_base_a:0.0013620, A_g_b:0.0009068, A_base_b:0.00078331, accepted:true}` — ровно 1 | ✅ |
| `pairs_q_d_prime` принятые 3 (doc11) | `(11,218,183,ds35), (11,219,196,ds23), (11,217,183,ds34)` — ровно 3 | ✅ |
| `support n_docs_qd=1 / n_docs_qa_candidate=1` | `{n_docs_graft_ok:4 [5,7,10,11], n_docs_qa_candidate:1 [5], N_qd:3/n_docs_qd:1 [11], N_qa:1/n_docs_qa:1 [5], n_rej_ds:0, n_excl_same_token:12, near_band_published:"2_8"}`; независимый пересчёт по `grafts.probes`: graft-ok доки {5,7,10,11}, qa_candidate {5} | ✅ |
| суб-статусы `GRAFT_EMPTY`/`CAND_LT24`, closure `NO_CARRIER_BOTH` | `verdict = {closure:NO_CARRIER_BOTH, q_d:NO_CARRIER(reason GRAFT_EMPTY), q_a:NO_CARRIER(reason CAND_LT24), codes:[GRAFT_EMPTY,CAND_LT24]}`; арифметика гейтов сходится: доков с успехом 4 < 10 ⇒ GRAFT_EMPTY; пар Q_A′ 1 < 24 ⇒ CAND_LT24; порядок выбора имени (GRAFT_EMPTY раньше CAND_LT24) соблюдён | ✅ |

**Ключевое:** принятая Q_A′-пара doc5 опубликовала `A_base_b=0.00078331` — то есть ровно ту строку `:555`/гейт `:541`, где r1 падал. Краш-путь покрыт фактом, а не только self-check'ом.

Пересадка: `--reanalyze /tmp/s11_r7_smoke5_artifact.json --reanalyze-out /tmp/r4re.json` →
`REANALYZE G7_8 ok=True closure=NO_CARRIER_BOTH max_abs_diff=0.0`, `identical=True`; `support`
в `/tmp/r4re.json` побайтово равен исходному (`sup==rs` → True). G7_7 в disk-only-режиме
`ok=False report_exists=False` — ожидано (нет отчёта рела), к предмету не относится.

## 4. Имя рана `_r2` и Trackio-дубль

- TZ `docs/TZ_S11_R7_GRAFT.md:5` фиксирует `Trackio: expS11_probe_r7_r1`; TZ `:375` (G7-9) определяет `run_revision` как «целое, суффикс `_rN` имени рана». Ни та, ни другая строка **не** делает имя неизменным для всех релончей: `_r1` — имя первого запуска ревизии, а правило G7-9, наоборот, требует, чтобы суффикс соответствовал номеру ревизии запуска.
- Код консистентен: `:50 RUN_NAME="expS11_probe_r7_r2"`, `:52 RUN_REVISION=2`, оба уходят в config/stage-точки (`:1200`, `:1203`, `:1334`) — суффикс `_r2` и поле `run_revision=2` согласованы. Обратный вариант (оставить `_r1` при `RUN_REVISION=2`) дал бы самопротиворечие G7-9 плюс дубль trackio-run при повторном `init` (0.45.1).
- Вывод: возражение «отклонение от ТЗ» **не принимается** (ответ на вопрос промпта — «нет», ТЗ неизменность имени на все релончи не фиксирует). Косметика: строка 5 ТЗ после релонча устарела — эррата в ТЗ r8 (в `S11_R7_EXEC_NOTES.md` +17 строк факт уже зафиксирован).

## 5. Регресс

| Проверка | Факт | Итог |
|---|---|---|
| `--self-check` | `SELF_CHECK_ARTIFACT /tmp/s11_r7_selfcheck_artifact.json checks=74` (было 71, +3), падений нет | ✅ |
| pyflakes | вывод пуст (0 замечаний) | ✅ |
| CJK-грег кода | `grep -cP '[\x{4e00}-\x{9fff}\x{3040}-\x{30ff}\x{ac00}-\x{d7af}]'` → 0 | ✅ |
| CJK-грег этого файла | 0 | ✅ |
| гейты smoke-артефакта | `G7_0/1/2/3/3g/4/5/6/7/8/10 = True`; `G7_9 = None` — trackio-гейт оценивается только в живом прогоне с `trackio.init`, в disk-only смоуке N/A (к фиксу не относится) | ✅ (G7_9 — N/A) |

## 6. Crash-канал `results/local_probe/s11_v3_probe_r7.json`

`git log -- results/local_probe/s11_v3_probe_r7.json` → единственный коммит `afe9ae0`;
`git diff HEAD -- <файл>` пуст → после записи crash-артефакта фиксом **не менялся** ✅.
Содержимое честное: `status:"crash"`, `meta.error:"KeyError: 186"`,
`meta.script_sha256 = f703c1c32a3fb7a14ab2389bce0740d37e6bc4f0941a09e268a73dc6ca11cf46` (sha R1-кандидата,
а не фиксированного файла — корректно: артефакт описывает упавший прогон),
`meta.tz_sha256 = 519f6a01…fdf7` (совпадает с TZ-гейтом), `started_at 12:07:34`, `finished_at 12:20:24`,
`wall_s 770.669` (сходится с `wall=770.7s` из лога), `gates:{}`, `verdict:null`, `marker` на месте.
Замечаний нет.

## 7. Вердикт

Фикс точный (одна правка аргумента в единственном читателе `A_by_doc`), семантика `A_base_b`
сохранена, battery усилена двумя функциональными проверками + grep-страховкой, fact-валидация
есть (принятая Q_A′-пара doc5 опубликовала `A_base_b`, G7_8 `identical=True`, `max_abs_diff=0.0`),
регресс чист (74/74 self-check, pyflakes 0, CJK 0), посторонних правок нет, crash-канал не тронут,
именование рана r2 обосновано G7-9 и правилом дублей trackio.

Замечания (все вне предмета фикса, в r8-эррату, блокеров нет):

- NOTE-1 (косметика, промпт): `f703c1c3`/`58fad506` — sha16 файла, а не git-объекты.
- NOTE-2 (косметика, ТЗ): `docs/TZ_S11_R7_GRAFT.md:5` по-прежнему называет Trackio-ран `expS11_probe_r7_r1`; после релонча нужна эррата `_r2` (факт уже в `S11_R7_EXEC_NOTES.md`).
- NOTE-3 (правка, ТЗ r8): `docs/TZ_S11_R7_GRAFT.md:375` (G7-9) фиксирует `tz_revision` как литерал `"v4"`, тогда как TZ сейчас v6 (`:34`), а код берёт ревизию динамически (`:118 tz_revision(path)`, в прогоне `tz=v6`). Прозу синхронизировать («текущая ревизия ТЗ, читается из заголовка»). Сам код-фикс к этому не относится и в R4 не входило; R3-ревью кода пропускало прогон со `tz=v6`, так что live-риск нулевой.

Счётчики: блокеров 0 · MAJOR 0 · MINOR 0 · NOTE 3.

VERDICT: PASS

S11_R7_CODE_REVIEW_R4_DONE
