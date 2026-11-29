# TZ-РЕВЬЮ STRAYED M3 (v1.0)
Ревьюер: prism-reviewer (внешний). Дата: 2026-11-29
Объект: `docs/dynamic/TZ_STRAYED_M3.md` (v1.0, git status: `??` — untracked).
Ранбук: `docs/dynamic/STRAYED_RUNBOOK.md` (M3, табл. №28 — «гейт «артефакт о
себе» для strayed-сторов»). Протокол: AGENTS.md. Режим: только чтение + exec.

VERDICT: PASS (0 MAJOR, 3 MINOR, 3 NIT)

## Чек-лист

1. **Соответствие ранбуку** — ✓. Ранбук M3: «проверить, что каждый артефакт,
   на который ссылается карточка, существует и содержит `meta`/`sources`;
   вывод — список «мёртвых» ссылок (правки — заказчик)». Покрытие TZ:
   existence — §0(i)/§3 (status exists|missing), self-meta — §2,
   `dead_links` как ключевой результат — §3, «правки НЕ делаем» — §8, строки
   для заказчика — §6. Расширения сверх ранбука: набор self-meta 2→5 полей
   (см. п.5: machine/provenance — обосновано, params — MINOR-3), статусы
   prefix/dir/unparseable, sha256-провенанс, trackio — механические,
   не противоречат ранбуку. **Отклонение ID**: в `docs/strayed_experiments_TZ.md`
   §5 M3 (CL6) — это smoke-запуск `--help`/dry-run через
   `tools/gate_repro_smoke.py`; ранбук (2026-11-27, «актуально на») переопределил
   M3 как dead-links-аудит. Инструмента smoke нет в репо (exec:
   `ls tools/gate_repro_smoke.py` → no such file; `grep smoke tools/gate_all.sh`
   → 0 совпадений). Ранбук — авторитетная очередь, но TZ §0 обязан одной строкой
   сказать, что smoke-run M3 не покрывается (MINOR-1).

2. **Источник ссылок** — ✓. `docs/strayed_experiments.md` = реестр
   strayed-карточек: exec — 54 заголовка `^### E-`, из них 7 — индекс
   (строки 2623–2736), т.е. **47 записей в теле** (совпадает с «47 записей»
   TZ §0 и ранбуком); `Статус (итер. 2)` = 24 (ранбук: «24 из 47»). Другие
   файлы со ссылками на results/ — НЕ strayed-карточки: `docs/ref-exp.md` —
   127 уникальных ссылок, `docs/paper.md` — 3, `docs/strayed_experiments_TZ.md`
   — 11, `docs/AT2_results.md` — 1. Для скоупа «для strayed-сторов» (очередь
   №28) ограничение на strayed_experiments.md верно; TZ §1 это и фиксирует
   («единственный источник ссылок» — верно в скоупе strayed).

3. **Regex и нормализация** — ✓. exec (re-прогон по md): **94** сырых
   совпадений, **74** уникальных после `rstrip('.,;')`. Хвостовая пунктуация
   `.`/`,`/`;` сейчас в md отсутствует (0 ссылок с таким хвостом) — norm_ref
   сегодня no-op, как двойная страховка — ок. `…` НЕ входит в класс
   `[A-Za-z0-9_./-]` — в match попасть не может: упоминание `…` в TZ §1 —
   мёртвая клауза (NIT-1). Каталоги: ровно **1** — `results/e94/` (хвостовой
   `/`) — статус `dir` по TZ §1; exists подтверждён (isdir).

4. **False-positive риски** — частично ✓ (1 MINOR).
   (a) Цитаты команд: **1 реальный случай** — строка 1688:
   `` `ls results/jcache` → каталога нет `` (`results/jcache` отсутствует на
   диске — проверено). Regex захватит → status missing → **ложный DEAD**
   попадает в `dead_links` и в вердикт `dead_links_{N}`. TZ не маркирует
   цитатный контекст явным правилом; смягчение: §6 привязывает каждую dead
   ссылку к строке md — заказчик триажирует по строке. Для r1 достаточно
   (1 из 73), но TZ обязан явно зафиксировать, что dead_links может содержать
   цитаты команд и ручная триажа заказчика обязательна (MINOR-2).
   (b) Prefix-ссылки: **4** — `results/exp28_` (2 файла с префиксом),
   `results/exp29_` (1), `results/exp39b_kappa_` (2),
   `results/exp39m/exp39m_flat_ptq_` (2). TZ §1 покрывает: status `prefix`,
   не мёртвая, найденные зафиксировать. ✓
   (c) `results/AT0`: **0** вхождений в md — случай не возникает. ✓

5. **Self-meta набор** — ✗/частично (MINOR-3). Наборы не «пересечение», а
   вложенность: {meta,sources} ⊂ {meta,sources,machine,provenance,params}.
   Исполнительный эффект (exec по 68 существующим ссылкам; 63 parseable json,
   5 nonjson: .pt×2, .gz×2, .md×1): проходят **12/63** по ранбучному
   {meta,sources} против **36/63** по 5-набору (+24). machine/provenance —
   само-описание артефакта в прямом смысле (script sha, машина, времена) —
   расширение обосновано. Но **22 файла** имеют из набора ТОЛЬКО `params`
   (напр. `results/exp01_coherence_v6.pinned.json`,
   `results/exp39c_pre_kl_surgery.json`, `results/exp11a_defrag_fidelity.json`)
   — params про эксперимент, не про артефакт; это слабит CL6-гейт. Чинить:
   двухуровневый вывод — `self_meta=true` только для
   {meta,sources,machine,provenance}; params-only — отдельный список
   `params_only` в JSON (meta_fields уже дампится — дёшево) и отдельная
   строка в сводке §6.

6. **RC=0 всегда** — ✓. Ранбук M3: «вывод — список мёртвых ссылок (правки —
   заказчик)» — блокирующей семантики нет. M1 (ранбук §2): «RC=1 при
   расхождении» — другая природа (гейт-чек params против реестр-аудита).
   TZ §4 фиксирует «RC=0 всегда (отчёт, не гейт-блочер)» — осознанное
   различие, согласуется с ранбуком. ✓

7. **Trackio** — ✓. exec по `experiments/trackio_run.py` argparse:
   positional `run_name`; `--rev` (def r1); `--seed` (int, def 0); `--device`
   (def cpu); `--model` (def "none") → `--model none` допустим (это дефолт).
   Прецедент M1 (`STRAYED_M1_RESULT.md:61`): trackio-раны
   `strayed_params_check_r1`/`_r2`, «status ok, …, model none» — имя без expNN
   + model none, формат TZ §5 совпадает. `run_one.sh` сигнатура
   `run_one.sh <name> <cmd...>` (head) — команда TZ §5 совместима. NIT:
   кросс-ссылка «прецедент M1, TZ §6» — §6 этого TZ про сводку; прецедент
   фактически в результате M1. Вредно нет.

8. **Приёмка §7** — ✓. Все 6 пунктов механически проверяемы: (1) файл +
   machine r1 + поля §3; (2) `total_refs` против `grep|sort -u`; (3)
   spot-check 3 случайных + каждая dead_link — воспроизводимо (dead_links —
   полностью: `ls` каждой; случайная трійка — NIT-3); (4) CJK-гейт/импорты/
   wc/dump_json_atomic; (5) `git status` канона; (6) trackio-run status ok.
   Ожидаемые числа на текущем диске (exec): unique refs 74 (сырых 94),
   total_refs = 73 (без dir `results/e94/`), exists 68 (json 63 + nonjson 5),
   prefix 4, missing 1 (`results/jcache` — ложный, строка 1688),
   self_meta: 36 true (5-набор) / 12 true (набор ранбука), 0 unparseable,
   22 params-only.

9. **Ограничения** — ✓. ≤150 строк реалистично: референс M1
   `tools/strayed_params_check.py` = **261** строка, но включает AST-скан
   скриптов и сверку params — в M3 не нужно; ядро M3 (regex + existence +
   верхние ключи json + dump_json_atomic + CLI) ≈ 100–140 строк. Без
   numpy/torch достаточно: re/json/os/hashlib/subprocess (subprocess —
   `git rev-parse`).

10. **Запреты §8** — ✓. «Не править ни карточки, ни артефакты» = правило
    ранбука 0.1 (канон — только заказчик) + M3-спецификация («правки —
    заказчик»). «Сомнение → статус по §1»: missing/prefix/dir/exists — §1,
    unparseable/nonjson — §2 (`exists_nonjson` / `self_meta="unparseable"`).
    Все случаи покрыты, кроме: существующий каталог БЕЗ хвостового `/`
    получит статус `exists` + self_meta "n/a" вместо `dir` — реального
    случая нет (единственная dir-ссылка со слэшем), NIT-2.

## Замечания

**MINOR-1** (п.1, `TZ_STRAYED_M3.md` §0). M3-ID расходится между
`strayed_experiments_TZ.md` §5 (smoke-run: `tools/gate_repro_smoke.py`,
`--help`/dry-run, `os._exit` не на пути `--check`) и ранбуком (dead-links-
аудит). Smoke-инструмента в репо нет (exec: `ls tools/gate_repro_smoke.py`
→ нет; `grep smoke tools/gate_all.sh` → 0). Ранбук новее и авторитетен для
очереди, но без пометки заказчик может ожидать от ID M3 два разных гейта.
Чинить: строка в §0 — «smoke-run M3 из strayed_TZ §5 не покрывается этим
TZ (out of scope; ранбук 2026-11-27 переопределил M3)».

**MINOR-2** (п.4a, §1/§6). Цитаты команд не маркируются: `results/jcache`
(строка 1688, «каталога нет» — absence и есть суть карточки E-24) станет
ложной записью в `dead_links` и завысит вердикт `dead_links_{N}`. Инструмент
механический (CL6-политика — только фиксировать), но в §1 нужно явно:
«ссылки в цитатах команд/контекстах „не существует" попадают в dead_links;
ручная триажа заказчика по строкам md обязательна». Чинить: 1–2 строки в §1.

**MINOR-3** (п.5, §2). `params` как маркер self-meta допустим только в
двухуровневом виде: из 27 непасующих артефактов 22 имеют из набора ТОЛЬКО
`params` (36/63 против 12/63 с {meta,sources}). machine/provenance —
обоснованное расширение (само-провенанс артефакта); params — про
эксперимент, слабит гейт «артефакт о себе». Чинить: в §2/§3 —
`self_meta=true` только для {meta,sources,machine,provenance}; params-only —
отдельный список `params_only` (meta_fields уже дампится) + отдельная строка
в сводке §6.

**NIT-1** (п.3, §1). «отбросить …» — мёртвая клауза: `…` не входит в regex-
класс, в match попасть не может. Убрать или оставить как декларацию —
на вывод не влияет.

**NIT-2** (п.10, §1/§3). Существующий каталог без хвостового `/` получит
`exists` + `self_meta "n/a"` вместо `dir`; реального случая нет (единственная
dir-ссылка — `results/e94/` — со слэшем). Желателен `isdir`-чек в логике
статуса.

**NIT-3** (п.8, §7.3). «3 случайные ссылки» без зафиксированного сида —
выборка невоспроизводима (проверка каждой ссылки воспроизводима; dead_links —
полностью). Зафиксировать сид выборки в §7.

## VERDICT

**PASS (0 MAJOR, 3 MINOR, 3 NIT).** TZ покрывает ранбук-M3 по всем пунктам
(ссылки карточек → existence + self-meta; dead_links — ключевой вывод;
правки — заказчик) с явной механикой (статусы, RC=0, артефакт, провенанс,
trackio). Отклонения либо обоснованы (скоуп strayed-only; RC=0 для
реестр-аудита против RC=1 гейта-чека M1), либо чинятся строкой-двумя
(3 MINOR). Ложных ссылок-ловушек в реальном md ровно 1 (results/jcache,
строка 1688) + 4 prefix — все учтены механикой TZ, кроме маркировки
цитатного контекста (MINOR-2). Числа свёрканы exec-прогоном по
`docs/strayed_experiments.md` (74 unique refs / 73 total_refs без dir /
68 exists / 4 prefix / 1 missing / 36+12 self-meta / 22 params-only).

TZ_M3_REVIEW_DONE
