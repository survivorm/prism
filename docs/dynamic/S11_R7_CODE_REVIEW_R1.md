# S11 R7 — ревью КОДА `s11_v3_probe_r7.py` + смоук-артефакта (R1, внешний ревьюер)

Объект: `experiments/_audit_checks/s11_v3_probe_r7.py`; ТЗ `docs/TZ_S11_R7_GRAFT.md` (v6, норматив);
смоук `/tmp/s11_r7_smoke_artifact.json`. Режим: disk-only, модель не загружалась, сеть не трогалась.

## 0. sha-гейт (FA8345E-промпт, раздел 0)

| объект | sha256 (префикс) | стр | статус |
|---|---|---|---|
| `s11_v3_probe_r7.py` | `e95e76bb73c5918b532714e699ca28ffb749d5baa34d513a1f36c4ac454305a6` | 2052 | СОВПАЛО с промптом |
| `docs/TZ_S11_R7_GRAFT.md` | `519f6a01386a814e510262c79e5e6cf9734b30179f579141b4dfebf08760fdf7` | 493 | СОВПАЛО (v6) |
| `/tmp/s11_r7_smoke_artifact.json` | 279.2K, 3 дока | — | присутствует |

Переносимая база `s11_v3_probe_r6.py` — 2688 стр. Дальше: разделы 1–9 по чек-листу промпта.

VERDICT: REVISE (см. раздел 9)

## 1. §2.1 графт (код ↔ ТЗ)

Сверено построчно; всё, что ниже без замечания, совпадает с ТЗ v6.

| пункт ТЗ | код | вердикт сверки |
|---|---|---|
| донор `argmax A[j]` по `j∈[1,223]`, tie → меньший `j` | `pick_donor`:221 | ОК: обход `j` по возрастанию, замена только при строго `a > best_a` ⇒ тай отдаёт меньший; границы `[lo,hi]` = `J_GRAFT_RANGE`:93 (sink 0 и anchor 224 исключены). Смоук: `j* = [223,223,223]` = ожидание F-R6-6 |
| `j_g ∈ far`, `j_g ≠ j*`, identical-исключение, ≤4 проба, приоритет = базовый NEW-8-предикат | `far_candidates_for_probes`:232, `select_graft_probes`:258, `has_low_partner`:242 | ОК по форме; НО в набор допустимых введён **третий фильтр `cand_base[j]["n_cand"] > 0`** — см. MAJOR-2 |
| подстановка (не вставка), `ids_g[j_g] := w`, длина/`y`/`s` фиксированы | `phase_graft_scan`:349 (`ctx = ids[:225]`, `ids_g[j_g] = w`) | ОК: длина 225 (`_pad_to`:400 assert), `ce0^g = −lp[y]` на том же `y` (`j_g ≤ 201 < 225`) |
| пересчёт `A^g` целиком, `ce0^g`, кандидаты `j_g/j_l/j_n` в графнутом контексте | там же: `Ag = A_lay.mean((0,1))`, `cg = doc_cand_info(_pad_to(ids_g, ids))` | ОК: `cand_g` строится по `ids_g`, все три позиции читаются из `cg` |
| success = (`A^g[j_g] ≥ 2·A[j_g]`) И (`cand^g(j_g) ≠ ∅`); `thrT3` не условие; `fail_reason=null ⇔ success` | `graft_success`:297 | ОК: `ok = a_g >= 2*A_base and len(cand_g)>0`; первая причина — `below_effect`, иначе `no_cand`; непуст только при ¬success. Смоук: 0/12 success, `fail_reason` заполнен у всех 12 |
| `window_class` независим от success, приоритет `in → above → below`, граница 1.5 → `in`, по ВСЕМ позициям полосы | `window_class`:273 | ОК: `any(|dln| ≤ ln1.5)` первым (равенство 1.5 ⇒ `in`), `above` — строгое `a_g > 1.5·max_n`, фильтр `j*`/`Δs` в класс НЕ входит (`js = band_js(band)`), заполняется и для неуспешных проб; обе полосы считаются (`window_class_2_4/_2_8`) ⇒ при п.дегр доли по обеим опубликованы |
| `qa_pairable`: сначала `below_thrT3`, успех НЕ условие | `qa_pairable_of`:308 | ОК: первый выход `if not (a_g_jg >= thr_t3)`; предикат партнёра включает `A[j_l] ≤ thrT1` **и** `A^g[j_l] ≤ thrT1` **и** `cand^g(j_l) ≠ ∅`, `j_l ∈ far`, `|Δs| ≤ 1`; считается по всем исполненным пробам (в смоуке 12/12, из них `below_thrT3` 1, `no_low_partner` 11 — Designed-сценарий порядка причин жив) |
| публикуемые доли: 2 полосы × 2 популяции; пустое эффект-подмножество ⇒ `null` | `shares7`:331, `shares_all`:922 | ОК: 6 ключей (`narrow_all/narrow_effect/wide_all/wide_effect/published_all/published_effect`), при `n=0` доли `None` (смоук: `published_effect = {n:0, null, null}`) |
| `ratio_to_near_max`, `ΔA = A^g − A` в описательном | `ratio_to_near_max`:290, `delta_A` в записи пробы, `descriptive7`:1078 | ОК |

**MAJOR-2 (правка до полного прогона). Незаявленный фильтр отбора проб, вычисленный в НЕТОМ контексте.**
Где: `far_candidates_for_probes`:232 — `ok = [j for j in far_js if ids[j] != w and cand_base[j]["n_cand"] > 0]`,
и дальше `rng.permutation` в `select_graft_probes`:258 берётся **по этому отфильтрованному списку**.
Что: ТЗ §2.1 определяет допустимость пробы ровно тремя условиями (`far`, `j_g ≠ j*`, `ids[j_g] ≠ w`)
+ cap 4 + приоритет; условия `n_cand > 0` в нём нет (в §2.1 кандидаты явно объявлены только как
величина **графнутого** контекста, а в success-гейте — как `candidates^g(j_g)`).
Почему это не косметика: `doc_cand_info` (r6:539-551) считает кандидатов по **токену самой позиции**
(`tok = ids[j]`, `Z.candidates(cnt_t, ctx, tok)`), а `candidates^g(j_g)` считается по **`w`** в `ids_g`.
Следовательно `n_cand_base(j_g) = 0` НЕ влечёт `candidates^g(j_g) = ∅` и наоборот: фильтр выбрасывает
far-позиции по признаку, логически не связанному с условием успеха, — то есть молча сужает популяцию
проб (единственный источник носителя) и сдвигает результат в сторону `NO_CARRIER` — того самого
«ответа», который r7 пре-регистрирует. Мера эффекта в артефакте недоступна: счётчики
`n_far_total / n_valid / n_prio / n_dropped_by_cap` из возвращаемого `select_graft_probes` meta
в артефакт не пишутся (в запись пробы попадает только `n_identical_excluded_doc`), так что
внешне проверить долю отбраковки нельзя — смоук даёт лишь `n_identical_excluded = 8` на 3 дока.
Чинить (минимальный диф): либо убрать `cand_base[j]["n_cand"] > 0` из условия допустимости (успех
и так читает `cand^g`), либо — если фильтр нужен как экономия форвардов — внести его в ТЗ новой
ревизией И опубликовать все четыре счётчика в `selection.graft_probe_selection`; порядок
`permutation` в любом случае объявить над полным списком `far \ {j*, identical}` (как в §2.1),
а фильтр применять после взятия ≤4.

## 2. §2.2 пары и п.дегр

| пункт ТЗ | код | сверка |
|---|---|---|
| обе стороны пары — в контексте ОДНОГО проба | `pair_positions`:635 (`(doc,(pi,j_a))`, `(doc,(pi,j_b))`) | ОК: контекст пробы — часть ключа позиции, `stats_pairs`:762 ключует `(pi, j)`; ANCHOR — единственная базовая позиция |
| `j_n ≠ j*` в ЛЮБОЙ полосе, счётчик | `build_pairs_qd7`:426, проверка до ветки фильтров | ОК, смоук: `n_excl_same_token = 3` (по одному на дока, `j*=223` ∈ узкой и широкой) |
| near-порядок `rng.permutation`, сид `SEED7+doc·7919+101` | там же | ОК |
| far-минимум `|Δln A^g|` по успешным, tie → меньший `j_g` | `keyf` + `sorted(ok, key=keyf)` | ОК (тай-break `p["j_g"]`) |
| `Δs ≥ 20` явно, счётчик `n_rej_ds` | там же + `support_stage3`:559 | ОК (счётчик в `support`) |
| cap 3 пары/док | `n_acc >= PAIRS_MAX_D` | ОК |
| Q_A′: `A^g[j_g] ≥ thrT3`(базовый), `j_l ∈ far`, `A` и `A^g` ≤ `thrT1`(базовый), `cand^g(j_l)`, cap 2, без повторов | `build_pairs_qa7`:493 | ОК: `used` блокирует и `j_l`, и `j_g`; `thr` comes from `ctx["thr"]` (базовый скан); `j_l` tie → `min(|Δs|, j)` |
| п.дегр ОДИН раз при парах < 24, оба набора опубликованы, published = широкий | `run7`:1549-1562 | ОК: `degraded = n_qd_narrow < SUP_MIN_PAIRS`, `near_band` меняется на `NEAR_WIDE`, `selection.pairs_q_d_narrow_pre_deg` публикуется, `deviations[D-9r]`; повторного пересчёта нет (ветка одна). Смоук: `near_band = "wide"`, `pairs_q_d_narrow_pre_deg` непустой, D-9r в списке |

## 3. §2.3 статусы / support / closure / §9

| пункт ТЗ | код | сверка |
|---|---|---|
| `NO_CARRIER_q ⟺ not support_ok`, приоритет GRAFT_EMPTY/BAND_EMPTY → CAND_LT24 → DOCS_LT10, одно имя на вопрос | `decide_g7s0`:577 | ОК: `elif`-цепочка = приоритет, ровно один суб-статус на ось; `GDOC_MIN=10`, `SUP_MIN_PAIRS=24`, `SUP_MIN_DOCS=10` (:82) |
| структурный `BAND_EMPTY` = геометрическая пустота пар-кандидатов Q_A′, приоритет перед CAND_LT24 | `qa_candidate_docs`:545 | ОК: док с ≥1 пробой `success И qa_pairable=="ok"`; cap/уникальность сознательно не применяются (пред-чек), в коде зафиксировано комментарием |
| остановленный вопрос не измеряется, `meta.early_stop_qa/qd` | `measure_positions7`:641 (`skip`), `meta_block7`:1330 | ОК; смоук: `P_measured = 3` (только ANCHOR), `early_stop_qd=early_stop_qa=true`, `measure.n_positions=3` |
| contrasts остановленного вопроса — null-заполненный r6-схема + метка | `analyze7`:859 (`acc = []` при NO_CARRIER) | ОК: смоук `pairs_used=0, n_used=0, mean=null, ci_t=null`, `label = NO_CARRIER_D′(GRAFT_EMPTY)` / `NO_CARRIER_A′(BAND_EMPTY)`; `lodo.label = "N/A (измерений вопроса нет)"` |
| LODO-база = фактическое `n_docs_used` (не 16) | `analyze7`:879-883 → `R6.lodo_stability(…, docs_used, …)` | ОК: `docs_used` отбирается из `c["delta_doc"] is not None`; в r6:443 `n = len(runs)`, `k_min_of(n)` ⇒ база = длина переданного списка. Конъюнкция r6:729-733 (`not support_ok AND n_docs_both_terciles < 8`) **не унаследована**: r7 её не вызывает (единственные r6-точки — `status_of/apply_lodo/lodo_stability/escalation_need`, см. grep :155-156, 878-888, 1650) |
| `UNKNOWN(POWER_SUPPORT)` в r7 не наступает | `decide_g7s0` до стадии 4 + `RULE_TEXT7`:940 | ОК по конструкции (пары заморожены ⇒ support не меняется бюджетом); текст машины явно объявляет живую ветку r6 = INSTRUMENT_DEFECT-разбор |
| (в)/(г): `CAND_LT24` И доля above/below на пробах С ЭФФЕКТОМ ≥ 0.5, published-полоса; `null` → не срабатывают; 0.5/0.5 → обе | `branch_vg_codes`:819 + вызов в `analyze7`:899 с `shares["published_effect"]` | ОК: узкий `sub_qd != "CAND_LT24"` выход, `None`-доли не срабатывают, обе ветки при 0.5/0.5; смоук: `published_effect.n = 0` ⇒ ни одна не сработала (при `published_all.undershoot = 1.0` — правильно, читается эффект-подмножество) |
| closure 4×4 + `NO_CARRIER_BOTH`/`_UNSTABLE`/`SIGN_REVERSED` — производные, не третья ось | `R6.closure_label` + `next_step7`:833 | ОК: смоук `closure = NO_CARRIER_BOTH`, `codes = [GRAFT_EMPTY, BAND_EMPTY]`, `s9_mandatory = true`, next_step = ветка (б) |
| композиция `next_step` по приоритету кода | `next_step7`:833 + `CODE_PRIORITY`:811 | СМ. MAJOR-1 и MINOR-2/3 ниже |

**MAJOR-1 (правка). «Приоритет над (б)» для веток (в)/(г) не реализован.**
Где: `analyze7`:899 (`codes += branch_vg_codes(...)`) и `NS_BY_CODE`:817 (`"CAND_LT24": NS_B`).
Что: при `NO_CARRIER_D′(CAND_LT24)` в `codes` кладётся и `CAND_LT24` (→ текст (б)), и `BR_V`/`BR_G`
(→ (в)/(г)); `next_step7` конкатенирует обе. ТЗ §9 для строк (в) и (г) говорит **«приоритет над (б)»**,
то есть (б) в next_step оставаться не должен, когда сработала (в)/(г). Это не гипотетика: по F-R6-8
рабочий исход полного прогона — `undershoot_share ≥ 0.5` при `CAND_LT24` (в смоуке `published_all.
undershoot_share = 1.0`), т.е. именно этот случай и будет опубликован, и он же кормит r8-TZ.
Чинить: в `analyze7` держать коды по осям (`codes_d`, `codes_a`); при непустом `branch_vg_codes`
заменять `CAND_LT24` в `codes_d` на `BR_V`/`BR_G` (код Q_A′ не трогать); публикация `verdict.codes`
не меняется по форме. Проверка — self-check-сценарий `CAND_LT24 + undershoot=0.6` с ожидаемым
`next_step`, содержащим (г) и НЕ содержащим строку «(б) RPE-модель».

**MINOR-2 (правка). `next_step` дублирует один и тот же текст ветки.** `next_step7`:833 дедуплицирует
коды (`uniq`), но не тексты: обе оси с `NO_CARRIER` дают одинаковый `NS_B`. Факт из смоука
(`verdict.next_step`): `…(ТЗ r7 §9, NO_CARRIER_*). || r8 = (б) RPE-модель: …` — ветка (б) напечатана
дважды. Чинить: `parts = [p for i,p in enumerate(parts) if p not in parts[:i]]` (одна строка) +
self-check на `GRAFT_EMPTY + BAND_EMPTY`.

**MINOR-3 (правка). Таблица приоритета композиции нигде не опубликована.** `CODE_PRIORITY`:811 —
реализация (NO_CARRIER/BR_V/BR_G = 1, SUB_FLOOR/NO = 2, YES = 3, UNKNOWN = 4; тай-break — алфавит,
что ставит `BAND_EMPTY` раньше `BR_G`). ТЗ §9 говорит «по возрастанию приоритета кода», но таблицу
не содержит, а `RULE_TEXT7`:940 её не печатает. Чинить: добавить `dict(CODE_PRIORITY)` в `meta`
(или в `verdict`) — поле `code_priority`, тогда опубликованная композиция становится проверяемой.

## 4. §2.4 k, эскалация, бюджет, сиды

| пункт ТЗ | код | сверка |
|---|---|---|
| сиды grafted `SEED7 + crc32(f"{doc}|{pi}|{j}|{k}") % 2**31`; base (ANCHOR) — r6-формула `% 100003`; store — `Z.SEED` | `pick_graft7`:179, `pick_base7`:172, `R6.gate_g6_3`→`pick_jp_k` (r6:266, `SEED = Z.SEED` r6:102) | ОК: порядок полей различим (`doc|pi|j|k` vs `doc|j|k` vs `doc|j`); скобки `SEED + (crc % M)` совпадают с r6; артефакт смоука `seed=20261203, seed_store=20261202, SEED_BOOT=20261204`; `G7_3 ok=True` на сиде стора |
| `k'_max` из `n_fixed_actual` | `run7`:1626 `k_max_from_P(P, n_fixed_actual)` | ОК: `n_fixed_actual = nf["n"]` на момент после графт-скана и identity; r6-дефолт `BUDGET_FWD=4000` (r6:98) == r7 `BUDGET_FWD`:80 ⇒ расхождения бюджетов нет; дополнительно `k_allowed = min(k'_max, (4000−n_fixed)//P)` |
| `est` публикуется ДО измерения | `run7`:1620-1631 | ОК: `logline("n_fwd_est(до измерения)=…")` до `phase_measure7`; смоук `n_fixed=26, P=3, est=44 = 26+3·6`, `n_forwards=44` — сходится |
| tonting недостижима | `P_CAP=528`:80, `tonting7`:661 | ОК по достижимости: `P = 48 + ≤(3·48 + 2·48) позиций ×2 = 528` ⇒ ветка мертва (NEW-10). Но см. MINOR-4 |
| identity: пара доков с `Δindex ≥ 24`, иначе все валидные ≤8 проб; identity графта всегда | `identity_graft_probes`:600 | ОК: правило + факт в `selection.identity_rule`; смоук (3 дока) → `rule="all_valid_docs"`, 8 проб, `G7_4 ok=True` (max_abs_dev 0.0) при обоих остановленных вопросах = NEW-5a |
| G7-4 = база 48 + графт ≤8 (`cej == ce0`, `= 0.0`) | `gate_g7_4`:987 | ОК: допуск ровно 0.0, `mg is None` допустим только если графт-проб нет (в прогоне они всегда есть) |

**MINOR-4 (правка). Мёртвая ветка тонтинга не делает того, что декларирует, и не ведёт себя как
INSTRUMENT_DEFECT.** Где: `run7`:1614-1623 + `tonting7`:661 + `_recount_P`:684.
Что: после отбрасывания проб пересчитываются только `positions`, а `pairs_qd/pairs_qa` — нет,
поэтому `P` не меняется; при этом `ctx["probes"]` уже обрезан, так что артефакт перестал бы
содержать пробы, на которые ссылаются `selection.pairs_*` и `meta.probe_identities`, и измерение
всё равно бы их исполняло. Плюс `_recount_P` даёт верхнюю оценку `n_anchor + 2·n_success ≤ 432 < 528`
⇒ внутренний `while P > P_CAP` не сошёлся бы и отработал 192 итерации до guard'а. ТЗ §2.4 (NEW-10)
требует, чтобы срабатывание ветки означало «`P` посчитан не по §2.4» = **INSTRUMENT_DEFECT**.
Чинить (лениво и верно): заменить ветку на `assert P <= P_CAP, "INSTRUMENT_DEFECT: P>528"`
(или `early_stop7(..., ["P_CAP"])`) и удалить `tonting7`/`_recount_P`; `deviations[D-7]` оставить
текстом «не реализовался, ветка мертва».

**MINOR-5 (правка). `deviations[D-10]` никогда не публикуется при раннем стопе.**
Где: `run7` (нет такой ветки; `grep '"D-'` даёт D-1,2,3,4,12,11,D-T,D-8,D-9r,D-10a,D-7 — D-10 нет).
ТЗ §2.3 (NEW-5b)/§7: при остановке вопроса `P_measured`/`n_fwd_est_final` перепубликовываются
**с кодом `deviations[D-10]`**. Факт смоука: `early_stop_qd=early_stop_qa=true`, `P_measured=3`,
в `deviations` — `['D-1','D-2','D-3','D-4','D-12','D-8','D-9r']`. Чинить: в `run7` после
`support_state` — `if "NO_CARRIER" in support_state.values(): append({"id":"D-10", …})`.
Косметика рядом: `D-10a` (G7-10, `run7`:1605) — идентификатор, которого нет в перечне §7, и он
соседствует с отменённым для другого смысла `D-10`; переименовать в `D-13` и дописать строку в §7.

## 5. Гейты G7

- **S0 = G7_1…G7_9:** `gates7_s0`:1061 фильтрует `GATE_ORDER7` по номеру ≤ 9 ⇒ G7_10 вне S0 ✓;
  `G7_3g` в `GATE_ORDER7` нет, поэтому в `run7`:1597 провал `G7_3g` вручную добавляется в `s0_bad` ✓
  (как и предписано промптом: G7-3g — часть G7-3). Пост-прогонный `s7_recheck`:1067 `G7_3g` не
  пересматривает — безопасно (гейт считается до измерений и при прогоне уже остановил бы run). NOTE.
- **G7-7 artifact-only в прогоне + полный в `--reanalyze` — законно.** Формулировка гейта в ТЗ §3
  («полный — `--reanalyze` (D-2)») и опубликованный `deviations[D-2]` это покрывают; проверено
  числами: в прогоне `G7_7.ok=true` (hits=0), в моём `--reanalyze` смоука `G7_7 ok=False` при
  `report_exists=false, hits=0` — т.е. гейт честно ждёт отчёт `docs/dynamic/S11_R7_REPORT.md`
  и реально проверит §5/CJK после его появления. Контр-условие: не выставлять G7-7 «полным» в
  артефакте прогона (и не делает: `ok=true` + `note` про D-2).
- **G7-9 `ok=None` в прогоне не дыра.** `S0_PENDING_POST_RUN=("G7_9",)`:1071 исключает его из
  внутрипрогонного S0, но `__main__`:2030-2040 после `trackio_finish` пересчитывает `gate_g7_9(TINFO)`
  и при провале **переписывает артефакт**: `closure=INSTRUMENT_DEFECT`, `failed_gates=["G7_9"]`,
  `status=instrument_defect`. Поля гейта соответствуют §3: `tz_revision` — строка из заголовка
  (`tz_revision()`:117 с assert формата, даёт `"v6"`), `run_revision`/`machine_subrevision` — int
  (`isinstance`-проверка в `gate_g7_9`:1044), `started_at/script_sha/seed/machine` — в `config_fields`.
  Расхождение литерала таблицы ТЗ (`"v4"`) покрыто `deviations[D-12]` — принятие обосновано:
  документ с `tz_sha256` = источник ревизии (K-R5-2). `ok=None` в смоуке ⟺ `--no-trackio` (D-8).
- **G7-0 runtime до измерений** ✓: `phase_prepare7`:1428 — assert sha пина + `gate_g7_0` (побайтовые
  `texts[:16]`) стоят до `load_model` и до первого форварда; `pool_fp`-assert отсутствует (как и
  требует F-POOL v3).
- **G7-8** (`gate_g7_8`:1022) сверяет 6 чисел + `ci_t/ci_boot` + `status/substatus` + closure при
  `tol=1e-12`; исполнено и в прогоне (`run7`:1683, disk-only перечитывание артефакта →
  `analyze_from_artifact`), и в `--reanalyze` — у меня `ok=True, max_abs_diff=0.0,
  closure_identical=True`. Замечание (NOTE): вне сверки остаются `next_step`, доли и `deviations`,
  поэтому расхождение next_step между прогоном и реанализом гейтом не ловится — учести при
  правке MAJOR-1 (после правки self-check обязан покрыть и реанализ).
- **G7-6**: `gate_g7_6`:997 вызывается с литералом `printed_before=True` (`run7`:1681) — факт верный
  (лог печатается раньше), но не измеряется. NOTE.

## 6. Схема §4, §5-гейт, CJK

Присутствуют и названы единственными именами: `meta.pool_n48_sha256` (другого имени пула в `meta`
нет; `pool_fingerprint` — отдельно, как требует F-POOL), `producer_versions` (жёсткие
`datasets 5.0.1 / transformers 5.15.1`:65) рядом с рантайм-`datasets_version/transformers_version`,
`n_fwd_est_final`, `P_measured`, `graft_rule_sha` (sha `GRAFT_RULE_DOC`:1300), `n_docs_pool/valid`,
`probe_identities`, `n_seed_collisions`, `early_stop_qa/qd`, `near_band_published`;
`scan.j_star/w_token/A_star/tercile_thr/support_pre0`; `grafts.shares` — 6 комбинаций
(2 полосы × 2 популяции + published_all/published_effect), `qa_pairable_counts`,
`n_identical_excluded`, `n_probes`; `selection.pairs_q_d_narrow_pre_deg/support/seed_pair_order/
selection_sha`; `measure.positions` с `ctx/jp/cej/inf/R/M/is_anchor`; `gates` G7_1…G7_10 + G7_3g;
`deviations/next_step/marker`. `selection_sha7`:623 включает опубликованную ПОЛОСУ и БАЗОВЫЕ
пороги по каждому доку (`band`, `thr`) и сиды — требование §0.1 v3/§3 соблюдено.

Замечания:
- **MINOR-6 (правка). `n_seed_collisions` — пустой само-чек.** `seed_collisions`:186 считает
  повторы КЛЮЧЕЙ (`f"{d}|{pi}|{j}|{k}"`), а они структурно уникальны ⇒ поле обязано быть 0.
  ТЗ §2.4 (N-R3-4) пре-регистрирует арифметику коллизий САМИХ СИДОВ: `C(n,2)/M`. Замер disk-only
  на реальном масштасте прогона: base-семья 48×6=288 розыгрышей при `M=100003` — дублей значений 0,
  математическое ожидание 0.413; grafted-семья 1032 розыгрыша при `M=2^31` — дублей 0, ожидание
  0.0002. Публикуемый 0 совпал с истиной случайно. Чинить: `len(seeds) - len(set(seeds))` по
  значениям `SEED7 + crc32(key) % M` + опубликовать `expected = n(n-1)/2/M`.
- **NOTE.** §4 просит в `grafts.probes` поле `cand^g(j_g)`; код публикует `n_cand_g` (число) без
  списка кандидатов — гейт «`candidates^g ≠ ∅`» по-прежнему проверяем по артефакту, но
  перепроверить состав кандидатов нельзя. Список кандидатов дёшев (≤ окно) и уже лежит в `cand_g`.
- **NOTE.** §4 перечисляет блоки `contrasts / verdict / stability / closure`; `stability` в arтефакте
  живёт внутри `verdict.stability` и `contrasts[q].lodo`, `closure` — `verdict.closure`. Семантика
  полная, имя блока — другое; либо переименовать, либо строка в §4.
- §5-гейт: `FORBIDDEN7` = r6-десяток + `оживает/оживляет/оживание/важен/важна` ✓; разбиение по
  предложениям `[.!?\n]` ✓; «важност…» требует «видим»+«счёт» в том же предложении ✓; CJK-регулярка
  шире требуемого (`\u3000-\u9fff` + kana) ✓. Область — строковые значения артефакта + текст отчёта
  (механика перенесена из r6, G7-7-паритет).

## 7. Исполнение (проверено мной, disk-only)

1. `--self-check` (без модели): `SELF_CHECK_ARTIFACT /tmp/s11_r7_selfcheck_artifact.json checks=63`,
   RC=0 — заявленные 63 проверки подтверждены.
2. `--reanalyze /tmp/s11_r7_smoke_artifact.json --reanalyze-out /tmp/rr.json`:
   `G7_8 ok=True max_abs_diff=0.0 closure_identical=True`, `closure=NO_CARRIER_BOTH`,
   `G7_7 ok=False (report_exists=false, hits=0)` — ровно то, что заявлено исполнителем
   (плюс моя проверка: G7-7 в реанализе честный, ждёт отчёт).
3. Смоук-артефакт (3 дока, `status=ok_smoke`, D-8 опубликован):

| величина | факт | ожидание ТЗ/промпта | сверка |
|---|---|---|---|
| пробы | 12 = 3 дока × 4, cap исчерпан | ≤4/док | ОК (для 48 док ⇒ потолок 192) |
| lift `A^g/A_base` | min 0.253, max 1.670 | 0.25…1.67 | ОК |
| success / effect | 0 / 12 (0) | — | ОК: `A^g ≥ 2A` не выполнен ни разу (макс 1.67) |
| `window_class` | `below` 12/12 (обе полосы) | — | согласовано с `ratio_narrow = 0.021…0.057` |
| `qa_pairable` | 1 `below_thrT3`, 11 `no_low_partner`, 0 `ok` | порядок причин | ОК |
| support | `n_docs_graft_ok=0`, `n_docs_qa_candidate=0`, `N_qd=N_qa=0`, `n_rej_ds=0`, `n_excl_same_token=3` | GDOC_MIN=10 | ОК |
| полосы | `near_band="wide"`, `near_band_published="2_8"`, `pairs_q_d_narrow_pre_deg` (18 записей, 0 принятых), `D-9r` | п.дегр один раз | ОК |
| статусы | `NO_CARRIER_D′(GRAFT_EMPTY)`, `NO_CARRIER_A′(BAND_EMPTY)`, closure `NO_CARRIER_BOTH`, `s9=true`, next_step=(б) | — | ОК (текст (б) продублирован → MINOR-2) |
| доли | `published_effect {n:0, null, null}`, `published_all {n:12, 0.0, 1.0}` | K-R4-3 | ОК: (в)/(г) не сработали |
| бюджет | `n_fixed=26, P=3, est=44 = 26+3·6`, `n_forwards=44`, `G7_6 ok` | формула §2.4 | ОК, сходится бит-в-бит |
| сиды | `seed=20261203, seed_store=20261202, SEED_BOOT=20261204`, `n_seed_collisions 0/0` | §2.4 | ОК по формулам; содержательность счётчика → MINOR-6 |
| нити | `n_threads=4`, `torch_get_num_threads=4` | G7-10 | ОК |
| гейты | G7_0…G7_8 + G7_3g `true`; G7_9 `null` (`--no-trackio`, D-8) | S0 | ОК |
| deviations | `D-1,D-2,D-3,D-4,D-12,D-8,D-9r` | ⊆ разрешённого | ОК; `D-10` отсутствует при работающем раннем стопе → MINOR-5 |

Внутренняя непротиворечивость смоука пересчитана вручную (`26 = 3+3+12+8`; `44 = 26+3·6`;
`measure.n_positions = P = 3` = ANCHOR без позиций остановленных вопросов). Отдельно: 0/12 успехов
на 3 докух означают, что доминирующий исход полного прогона — `GRAFT_EMPTY` (тогда MAJOR-1 не
всплывёт в опубликованном `next_step`), но при ≥10 докух с эффектом он всплывёт обязательно —
править нужно ДО прогона, а не после.

## 8. Риск-вопросы промпта (числа / строки кода)

- **(a) Где `A_by_doc` в графт-скане — именно база.** `phase_graft_scan`:349 принимает `scan` и
  `thr_by_doc` из `phase_prepare7` (после `R6.phase_scan`), внутри `A = [float(x) for x in
  scan["A_mean"][i]]`; успех — `graft_success(a_g_jg, float(A[j_g]), cg[j_g]["cand"])`, партнёры —
  `has_low_partner(…, A, …)` и `qa_pairable_of(…, A_base=A, …)`; `build_pairs_qa7` вызывается с
  `ctx["A_by_doc"]` (`run7`:1546). Числовой контроль: в записи пробы лежат обе величины и
  `A_g/A_base = 0.253…1.670 ≠ 1` ⇒ сравниваемое — база, а не `A^g`.
- **(b) Полоса и пороги внутри `selection_sha`** — да: canonical-JSON в `selection_sha7`:623 несёт
  `band` (опубликованная полоса) и `thr` (базовые `thrT1/thrT3` по каждому доку) + `seeds`.
  Значение смоука `b31558fc58104d43…`; `graft_rule_sha = e684823cebe4d302…` отдельно (SHA правил
  §2.1 публикуется, как требует §4).
- **(c) Один `(doc, pi)` может дать до 3 пар Q_D′ с одним и тем же `j_g`** — в `build_pairs_qd7`:426
  множества `used` для far-стороны нет (в отличие от `build_pairs_qa7`:493), cap считается по числу
  пар дока. С cap это согласовано буквально (cap — на пары), с бюджетом — безопасно:
  `measure_positions7`:641 дедуплицирует позиции по `(doc, ctx, j)`, поэтому оценка
  `P ≤ 48 + (144+96)·2 = 528` только улучшается, а кластеризация статистики по докум (§2.2) не
  позволяет общей измеренной позицией надумать независимых наблюдений. Косметика: счётчика
  `max_pairs_per_probe` в `support` нет (аудит — по `selection.pairs_q_d_prime[].probe_idx`).
- **(d) Переносимая конъюнкция r6 (`r6:729-733`) НЕ унаследована.** `grep` по r7: из r6-машины
  импортированы и вызываются только `status_of` (:155/:878), `apply_lodo` (:156/:888),
  `lodo_stability` (:883), `escalation_need` (:1650) — ни `decide_support_q_d/q_a`, ни блок
  `…no_carrier…` из r6:722-736 в r7 не дёргаются; дизъюнкция строится своим `decide_g7s0`:577.
  Числовой контроль: `NO_CARRIER_A′(BAND_EMPTY)` в смоуке назначен по r7-правилу
  `n_docs_qa_candidate == 0`, без члена `n_docs_both_terciles`.
- **(e) Эскалация не трогает остановленный вопрос.** `R6.escalation_need` (r6:1231) начинает с
  `if c.get("support_state") != "OK": continue`; `phase_measure7` вызывается только на `positions`,
  а `measure_positions7`:641 исключает позиции оси со `support_state == NO_CARRIER`. Смоук (обе оси
  остановлены): `desc.escalation.notes` = «mde_80=None … недоступно», `k_used=6, k_escalated=false`,
  `n_forwards = 44 = n_fwd_est` ⇒ ни одного форварда поверх оценки.

## 9. Вердикт

Что подтверждено числами/исполнением: sha-гейт (оба объекта — префиксы `e95e76bb73c5918b…` и
`519f6a01386a814e…`), 63 self-check PASS, реанализ смоука `G7_8 ok=True max_abs_diff=0.0`,
сходимость бюджета (`26 + 3·6 = 44 = n_forwards`), формулы всех трёх семей сидов и сверка G7-3 на
сиде стора `20261202`, дизъюнкция/приоритет суб-статусов, «остановленный вопрос не измеряется»,
LODO-база = фактическое `n_docs_used`, (в)/(г) на эффект-подмножестве опубликованной полосы с
null-поведением, identity графта всегда (8 проб при обоих остановленных вопросах), §5/CJK-гейт,
`selection_sha` с полосой и базовыми порогами.

Блокеров (невосстановимых искажений вердикта) нет: при текущих правилах Published-вердикт
построен из предикатов, которые совпадают с ТЗ, и пересобирается disk-only. Но два пункта обязаны
быть исправлены **до** прогона на 48 докух, потому что меняют публикуемые величины, а не только
текст:

- **MAJOR-2** — незааявленный фильтр `cand_base[j]["n_cand"] > 0` в допустимости проб
  (`far_candidates_for_probes`:232), вычисленный в базовом контексте по токену самой позиции,
  тогда как условие успеха — `candidates^g(j_g)` по токену `w` в графнутом; логической связи нет ⇒
  сужение популяции проб в сторону `NO_CARRIER`, без опубликованных счётчиков отбраковки.
- **MAJOR-1** — ветки (в)/(г) не имеют приоритета над (б) (`analyze7`:899 + `NS_BY_CODE`:817):
  при `CAND_LT24` и `undershoot_share ≥ 0.5` (доминирующий пре-регистрированный исход по F-R6-8)
  опубликованный `next_step` содержим обе ветки, тогда как §9 требует (г) вместо (б).

MINOR (править в том же коммите, всё — одно-две строки): MINOR-2 (дубль текста ветки в `next_step`;
факт смоука), MINOR-3 (`CODE_PRIORITY` не опубликована), MINOR-4 (мёртвый `tonting7` не пересобирает
пары и не ведёт себя как INSTRUMENT_DEFECT; `_recount_P` ≤ 432 < 528), MINOR-5 (`deviations[D-10]`
не публикуется при раннем стопе; `D-10a` вне перечня §7), MINOR-6 (`n_seed_collisions` считает ключи,
а не значения сидов ⇒ всегда 0; ожидание 0.413/0.0002, дубли 0).

NOTE: (1) `gate_g7_6(…, printed_before=True)` — литерал; (2) `s7_recheck` не пересматривает `G7_3g`
(безопасно: гейт считается до измерений); (3) `G7_8` не сверяет `next_step`/`deviations` — после
правки MAJOR-1 self-check обязан покрыть пару прогон↔реанализ на next_step; (4) `Q_D′` требует
`candidates^g(j_n) ≠ ∅` (в §2.2literally нет, выводится из §2.1 и необходимости мерить `R`;
прозрачно — есть `n_rej_near_no_cand`) — просить одну строку в ТЗ; (5) §4-поля `cand^g(j_g)` →
опубликовано как `n_cand_g`, блок `stability` — внутри `verdict`; (6) `early_stop7` считает доли на
жёстко узкой полосе (вердикта в этой ветке нет).

Что я НЕ проверял: внутренность 63 self-check'ов (только счётчик и RC), перенесённые из r6 блоки
(`phase_scan/phase_identity/terciles/G7-1/G7-2/G7-3/contrast_from_pairs/closure_label`) — они
ревьюились раундами r6; отчёт `docs/dynamic/S11_R7_REPORT.md` ещё не написан, поэтому отчётная часть
G7-7 не проверяема (и честно `report_exists=false`); поведение на 48 докух (смоук — 3 дока), в том
числе реальная доля far-позиций, отсекаемых MAJOR-2.

Счётчики: MAJOR 2, MINOR 5, NOTE 6, блокеров 0. Правки MAJOR-1/2 + MINOR-2/3/5 — обязательны до
лонча; MAJOR-2 при отказе от правки требует новой ревизии ТЗ с опубликованными счётчиками отбора.

VERDICT: REVISE

S11_R7_CODE_REVIEW_R1_DONE
