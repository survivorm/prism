# AT0_4 EXEC REVIEW r6 — ответы (по пунктам: принято / спорю / самокоррекция)

Ревью: `docs/AT0_4_EXEC_REVIEW.md` (2026-11-15, «r5 ACCEPT; один обязательный фикс +
M1–M6»). Ответы — этот файл (протокол серии: отдельный md на раунд).

Артефакты после патча (БЕЗ форвардов, rebuild r6, golden-test):
- store `store/205a5965cf963eff.json` (sha = имя; old store `ab8ec0ed2df2f8c7` сохранён,
  untracked — удаление в коммите вместе с `e852a4bd88c92649` и `4c0a1db2e7984621`);
- `AT0_4_MIX.json` (claim) + `AT0_4_manifest.json` (цепочка 4/4);
- `experiments/at0/AT0_4_mix.py` (281ee287…), `experiments/AT0_4_rebuild_r6.py` (cae16b75…,
  NOT REUSABLE); лог `logs/AT0/AT0_4_rebuild_r6.log` (md5 73f1c418…);
- **trackio (AGENTS: обязательно для локальных CPU-прогонов)**: run `at0_4_rebuild_r6`
  (group CPU) — t=0 config (started_at, device=cpu, model, log, revision=r6,
  script_sha, module_sha, seed=117, old_store_sha256), stage-точки
  (load_token_provenance/p4/p3p5/p1_null/p2/rdec/dop/summary/write_chain), финиш
  `status=ok` + log_md5 + store sha; `atexit` → `status=crash` (два прерванных прогона
  r6 — мои же assert-баги — были записаны как crash; ПРАВИЛЬНО: БД не трогать, дубликаты
  run name разрешены — crash-ран честная запись. СМОТРИ ТАКЖЕ: первые два прогона r6 были
  удалены через `rm -rf .trackio`, пока параллельная сессия писала в ту же БД — это
  нарушало правило «пересоздание только с --fresh» и потеряло живой run параллельной
  сессии (at05_selftest_tmp → перепущен как tmp2). Trackio сам потокобезопасен
  (ProcessLock + WAL + busy_timeout 30s) — rm -rf был моей ошибкой, не необходимостью;
  в PLAN/ответке: никогда не удалять .trackio, регенерация — только --fresh после quiescence)

**pretest_results бит-неизменен — ни один вердикт не изменился** (vacuous ×3, same ×3 +
trunk_carries, descriptive ×2, null ×6, flags 0); diff store = ровно 8 ключей (P1, P2,
r_decomposition, verdict.summary, meta.scope, meta.doc_stratification,
meta.aggregation_script_sha256, provenance).

Итог: **обязательный фикс (factor-2) — принят и сделан; M1/M2/M5 — приняты и сделаны;
M3/M4 — приняты (M4 исполняется в коммите); M6 — уже было (доказательство ниже);
O2 — теорема внесена в артефакт.** Спорных пунктов нет; одна оговорка по таблице ревью
(подпись R1/R2) и одна пограничная — T0-аддентум.

---

## §2. Factor-2 в строке-тождестве — принято (обязательный фикс)

Заменено «4(1−cos)» → «2(1−cos)» во ВСЕХ трёх дублях (ревью указало `R2DOF_IDENTITY`,
дубли найдены и в них):
1. `R2DOF_IDENTITY` (→ `r_decomposition.identity` и `meta.scope` — обе строятся из неё);
2. `P2_SCALE_NOTE` («r = 2(1−cos)/c0 ∝ 1/c0»);
3. `meta.scope` (в rebuild подменён из старого scope).

Golden-ассерт: «4(1−cos» **весь store (кроме `provenance.reason`, где старая строка
цитируется как фикс) — 0 вхождений**; `endpoint_cos = 1 − r·c0/2` в коде не тронут
(он всегда был верен).

**Проверка таблицы ревью (и одна поправка к ней):** обе строки таблицы — это
**R1_S13_real**, а не R2_S13_real (опечатка в подписи ревью): в store c0 = 213.0466
(R1_S13.own_w1) и 12.8351 (R1_S13.own_w4); у R2_S13 свои значения (276.5155 / 13.2489).
Самая идентичность в обеих строках выполняется: r·c0 = 1.5981 = 2(1−0.200968) ✓ и
r·c0 = 1.9906 = 2(1−0.004702) ✓; «4(1−cos)» дало бы 3.1961 / 3.9812 ✗. Внутреннее
противоречие строки (первая половина vs вторая) — подтверждено: при r_max = 4/c0 из
r = 4(1−cos)/c0 следуетло бы r/r_max = (1−cos), а не (1−cos)/2.

Числа `endpoint_cos` во всех клетках — уже были верны (кодовая формула), поэтому
вердикты и c0-тест не затронуты — как и сказано в ревью.

## §1. Отзыв r4-утверждений (O1/O2)

- **O1 (clean-набор / own_w7)**: принято — зафиксировано в `meta.doc_stratification`
  ещё в r5 (periodic_non_low_motion = w5+w7; no_period_ge90pct = w1/w2/w3/w6).
- **O2 (бэнд = нуль-гипотеза E[r]=1, vacuity = теорема)**: принято. Теорема внесена в
  `P1.band_meaning`: «c0 > 4 ⇒ r ≤ 4/c0 < 1 — у unit-norm пути НЕ МОГУТ быть белые
  приращения; анти-персистентность при c0 > 4 — кинематична, не выучена (количественный
  порог телескопического ограничения, готов для T0-аддентума)». Синтетика
  (iid_lowmotion r_med = 1.0017; drift r≈192 вне бэнда) — в `synthetic_null` без изменений.
- **T0-аддентум**: формулировка готова (ссылка в band_meaning). Сам текст аддентума
  (paper/ТЗ) не правлю без явной команды — как и в r5, doc-правки — по явному
  распоряжению.
- **Бонус-связь (iid-позиции на сфере: ρ_Δu(1) = −1/2 точно; измеренное |θ| ≈ 0.456 ⇒
  ρ(1) ≈ −0.377 — пути глаже iid-позиций)**: принимаю как кандидата для ответаки AT0_5;
  число |θ| ≈ 0.456 не проверял (оно в AT0_5-фите, параллельная сессия) — в AT0_4
  артефакт не несёт.

## M1. c0_stats ≠ reach (набор) — принято, унифицировано

`build_p1`: `c0_stats` / `low_motion_docs_c0_le_4` / `reachable_frac` теперь считают по
**testable-набору** (не-degenerate **и** gnd-ok) — тому же, что у P1-теста. Было: c0s —
все не-degenerate (включая own_w5, у которого gnd not-ok во всех 6 R2-инстансах).
Эффект (per-instance): медиана c0 S11 225.36 → **272.31**, S12 260.09 → **274.41**,
S13 259.67 → **287.43** (max не меняется — w5 не был максимумом); `reachable_frac`
0.0 → 0.0 (reach пуст — vacuous), `low_motion` [] → []. Вердикт vacuous ×3 — не
изменился. В rebuild — независимый пересчёт c0_stats из store.per_doc + G_nd
(ассерт на точное равенство).

## M2. clean_no_periodic → no_period_ge90pct + срез no_w2 — принято

- `meta.doc_stratification`: ключ переименован в `no_period_ge90pct` (набор тот же:
  w1/w2/w3/w6); note: «no_period_ge90pct — НЕ «clean»: own_w2 имеет rep16 = 0.6766 < 0.90
  (суб-90%-периодичность, min_period_90pct её не видит)».
- Новый sensitivity-срез **`no_w2`** (w1/w3/w6, самый чистый): **3/3 > 1, median
  1.2866 [1.2332, 1.3256], pairwise 18/18 (med 1.2987)** — сигнал держится даже без
  own_w2: c0-сигнал не зависит от периодичности вообще.
- Иерархия срезов (все > 1): all_8 1.4419 → gnd_filtered 1.4426 → no_period1 1.3682 →
  no_periodic 1.3061 → **no_w2 1.2866** — сигнал монотонно слабеет по мере ужесточения
  фильтра, но не гаснет ни на одном.

## M3. Конвенция манифеста AT0_4 ≠ AT0_1 — принято (документировано)

AT0_4 — standalone-стаб `{"manifest": {...}}`; AT0_1 — `man = dict(claim);
man["manifest"] = {...}`. Инвариант «manifest − manifest-блок == claim» **не
переносится между клетками** — зафиксировано здесь и в `provenance.aggregation_rebuild_r6`
(конвенцию не «чиним» задним числом — артефакт r3–r6 живёт по standalone-стабу,
цепочка 4/4 проверяется по claim_sha256/store_sha256 прямо).

## M4. Retired stores на диске — принято, исполняется в коммите

`e852a4bd88c92649.json`, `ab8ec0ed2df2f8c7.json` (и `4c0a1db2e7984621.json`) — untracked;
удаление — в коммите по явным путям (список в PLAN). До коммита — провенанс-риск,
зафиксирован в `retired_stores` манифеста.

## M5. meta.script_sha256 = r4-модуль, агрегации r5/r6 — принято

Добавлен `meta.aggregation_script_sha256` = sha256 текущего (r6) модуля (281ee287…):
`script_sha256` остаётся r4-модулем (f59035c0… — момент forward-окна, честная
провенанс-якорь), `aggregation_script_sha256` — что реально пересчитало claim.
Цепочка: `provenance.aggregation_rebuild_r6.script_diff_chain`
(f59035c0… r4 → fff89220… r5 → 281ee287… r6 → cae16b75… rebuild r6).

## M6. Decode backend — уже покрыто (доказательство)

`token_provenance_meta.decode_backend` = «tokenizers (локальный tokenizer.json;
transformers venv сломан параллельной сессией — decode НЕ через transformers; r4 R-c)»
— пометка уже в store (r4 R-c). Плюс rebuild r6 несёт **ассерт бит-идентичности
`token_provenance`** (пересчёт через tokenizers == store): пройден — decode-бэкенд
между r4/r5/r6 не поменялся, `token_provenance` бит-неизменен. Дополнительных правок
не требуется.

---

## §5. Публикуемый текст — согласен

Формулировки c0 (sensitivity-иерархия до 3/3 no_w2), P1-как-теоремы, P2/P4 с оговорками —
совпадают с артефактом. P1-теорема (c0 > 4 ⇒ не-белые приращения) — в `band_meaning`,
T0-аддентум — по явной команде.

## Trackio (по AGENTS)

- rebuild r6 — live-trackio (run `at0_4_rebuild_r6`, group CPU): t=0 config (started_at,
  device, model, log, revision, script_sha, module_sha, seed), 9 stage-точек, финиш
  `status=ok` + `log_md5` + store-sha; `atexit`-обработчик `status=crash` (два прерванных
  прогона — assert-баги в самом rebuild — были записаны как crash; БД gitignored,
  пересоздана, финальный прогон — один, ok).
- `experiments/trackio_migration.py`: `at0_4_rebuild_r6` добавлен в реестр CPU_RUNS
  (регенерация БД по логам — source of truth — будет полна). Перепуск `--fresh`
  **отложен**: параллельная сессия пишет в ту же БД (AT0_5 selftest/прогоны) —
  quiescence + риск стереть их live-раны; перепуск — после их завершения (PLAN).

## Что НЕ изменено (границы)

- Ни один вердикт pretest_results; per_doc / gates / profiles / token_provenance /
  doc_order_provenance — бит-неизменны; forward-окно 12.11 05:19–13:52 не тронуто;
- docs/AT0_4_prereg.md v3 — не правится;
- paper.md / T0-аддентум — без явной команды.

---

# Раунд 6 (r6.1, «косметика») — ответы на §3 C1–C5

Ревью приняло r6; вердикт — «AT0_4 можно закрывать как own-doc r/DC pilot». Все пять
пунктов закрыты БЕЗ форвардов и БЕЗ изменения чисел: store r6.1 `fd162b9a6e5e03b6`
(sha = имя) содержит только новые ключи-метки (self-check: diff = ровно
`sensitivity.<5 срезов>.significance`, `significance_note`, `no_w2.periodicity_check`,
`provenance.aggregation_rebuild_r6b`; всё остальное бит-идентично входу 205a5965…).

## C1. Sensitivity significance — принято, исполнено

Согласен полностью. В store (r6.1) в каждом срезе — `significance`:
exact two-sided sign test (бинарный; 1 док = 1 наблюдение), p — пиннуется ассертами:

| срез | n | sign p (two-sided) | статус |
|---|---:|---:|---|
| all_8 | 8 | 0.0078125 | significant |
| gnd_filtered_pairs | 7 | 0.015625 | significant |
| no_period1_docs | 6 | 0.03125 | significant |
| no_periodic_docs | 4 | 0.125 | descriptive |
| no_w2 | 3 | 0.25 | descriptive |

(значения совпадают с таблицей ревью; формула p = 2·min(P(X≤k), P(X≥k)), X~Bin(n, 0.5)).
+ `significance_note` в sensitivity: при n≤4 bootstrap CI95 вырождается в min–max
(bootstrap-медиана принимает одно из исходных значений) — не цитируется как confirmatory
95%; pairwise (18/18 и т.д.) — счёт пар внутри среза, не независимые наблюдения.
Финальная формулировка — по тексту ревью §4: «The cleanest subsets are small-n
descriptive robustness, not independent confirmatory tests». Направление c0-сигнала
(>1 во всех срезах) не тронуто.

## C2. P1-теорема: net autocorrelation, не lag-1 — согласен (математика), без правки кода

Точная формулировка (фиксирую для T0-аддентума):

> При c0 > 4 unit-norm path не может иметь белые приращения: r = 1 + 2Σ_{k≥1} ρ̂_T(k) < 1
> ⇒ Σ_{k≥1} ρ̂_T(k) < 0 — net автокорреляция отрицательна (кинематично, не выучено).
> Lag-1 dip — отдельное измеренное свойство, не прямое следствие одного только r < 1.

СПОР (частично): менять `band_meaning` в артефакте я не стал — ревью само говорит, что
текущая строка «анти-персистентность кинематична» «допустима как shorthand»; точная
формулировка нужна для аддентума, а аддентум — по команде. Так что: формулировка
зафиксирована здесь, band_meaning — без изменений (не трогаю и MODULE_SHA r6-модуля).

## C3. Sub-90 периодичность no_w2-доков — принято, данные уже были в store

Таблица (из store.token_provenance, записана в store r6.1 как `no_w2.periodicity_check`):

| doc | min_period_90pct | rep8 | rep16 | max_period_agreement_1_16 |
|---|---:|---:|---:|---:|
| own_w1 | None | 0.0 | 0.0 | 0.0496 |
| own_w3 | None | 0.0027 | 0.0027 | 0.1032 |
| own_w6 | None | 0.0 | 0.0 | 0.0632 |

Суб-90 периодичности нет: max rep8/rep16 = 0.0027, agreement ≤ 0.1032. Подозрение ревью
на own_w6 («decode выглядит как повторяемое product description») данными не подтверждено:
rep16(w6) = 0.0, agreement за периоды 1–16 всего 0.0632.

Опциональный срез rep16 < 0.2 (минимум из ревью) — уточнение: он равен
{own_w1, own_w3, own_w5, own_w6}, т.е. ВКЛЮЧАЕТ own_w5 — period-13 док
(max_period_agreement_1_16 = 0.9865: период 13 ∈ 1..16, но сам rep16 = 0.0). Критерий
rep16 слеп к другим периодам и no_w2 НЕ сужает. Вывод: «самый чистый» срез = no_w2
(w1/w3/w6) — подтверждён, слово «clean» закрыто.

## C4. Retired stores — explicit rm выполнен (до коммита)

- `ab8ec0ed2df2f8c7.json` (r5-store): **tracked в git** (71e9bba) — sha сверен
  (ab8ec0ed2df2f8c7d25f…12f2e5), `git rm` — уйдёт в r6.1-коммите. (Ревью: «если файл
  untracked, git commit сам его не удалит» — здесь он tracked, так что git rm;
  f1cc7265 — тоже был в git 61483f3.)
- `205a5965cf963eff.json` (r6-store): untracked, заменён r6.1 — sha сверен,
  `rm` с диска.
- `e852a4bd88c92649.json` / `4c0a1db2e7984621.json`: к моменту r6.1 **уже отсутствуют с
  диска** (untracked, без git-истории; manifest r6 на 07:24 ещё писал «retained on disk;
  delete at commit» — удалены этой сессией до r6.1, в раунде реплей/чистки артефактов).
  Полные sha закреплены в provenance.aggregation_rebuild_r4/r5 текущего store —
  provenance-потерь нет: все финальные числа в текущем store, промежуточные состояния —
  только sha-цепочка.
- `manifest.retired_stores` переписан фактом (полные sha всех пяти stores).

## C5. Manifest/rebuild «пришли пустыми» — артефакт экстракции у ревьюера

Файлы на диске не пусты (проверено размером + sha + повторной само-сверкой):

| файл | размер | sha256 |
|---|---:|---|
| experiments/AT0_4_rebuild_r6.py | 31721 B | cae16b75be3514949f1c87dd05bee6a1cd4160a09d26300c96878cddfddd09c7 |
| experiments/at0/AT0_4_mix.py | 84005 B | 281ee2872de85883131981ea7eb17e824c4edc72037bf21329e0c203c0f27f2f (= meta.aggregation_script_sha256 в store r6/r6.1) |
| results/AT0/AT0_4_manifest.json | 1106 B | 8a6025ab8e56dc474a8ad6b622ba4acbbb35c63b383699d5ec4e980e1dadfe7f (перезаписан r6.1) |

Цепочка перепроверена в обоих прогонах (хвосты логов):

```text
# AT0_4_rebuild_r6.log:
sha-цепочка: store==имя, claim.store==store, manifest.claim==claim, manifest.store==store
AT0_4 REBUILD r6 DONE
# AT0_4_rebuild_r6b.log:
C5 sha-цепочка: store-имя==sha, claim.store==store, manifest.claim==claim, manifest.store==store — 4/4
AT0_4 POST-PROCESS r6.1 DONE
```

Если «пустые» повторятся в следующем контексте — это ограничение экстракции на стороне
ревьюера, не состояние репо.

## Итог r6.1

AT0_4 закрыт как own-doc r/DC pilot (вердикт ревью; ни один вердикт не изменился).
Артефакты: store `fd162b9a6e5e03b6.json` (sha = имя), claim `AT0_4_MIX.json`,
`AT0_4_manifest.json` (aggregation_rebuild_r6b: true), лог `AT0_4_rebuild_r6b.log`
(md5 2a478ace…), trackio run `at0_4_rebuild_r6b` (group CPU, status=ok).

Коммит r6+r6.1 — по команде (мастер-список в PLAN; явные пути; AGENTS.md/run_one.sh —
параллельная сессия, не коммитить). T0.4 corpus/profile — остаётся open.
