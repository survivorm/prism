# Внешнее ревью R1-B — код SB3a: гейты/артефакт/бюджет/провенанс + AGENTS-чеклист (часть B)

## Что читал
- `docs/TZ_E16S_SB3A.md` (r2, PASS R1→R2→R3) — §4, §5, §6, §7, §9; sha256 `8b281e25f7ec44d6…` (совпадает с `tz_sha256` в артефакте).
- `experiments/e16/e16s_sb3a_layers.py` — **актуальный файл на диске**: sha256 `55e2c91c6f58de029ddb1400e11b2e97472de6b6ea7e9384eeb0265267c9cfc3`, mtime 2026-12-03 23:38:58, 1037 строк.
  **Важно:** файл редактировался в процессе ревью (23:38) — между моими чтением (≈23:30, версия `69d7384f…`,
  запущенной в логе) и текущей: фикс `std(ddof=1)` → `statistics.stdev`, `import statistics`, параметр `d` в
  `analyze_layer`, новый пункт 11 self-check. Вердикт вынесен на **текущий** файл.
- `results/E16s/sb3a_selfcheck_r1.json` — обе версии: 22:59:37 (209 Б до ре-рана) и 23:39:00, `status: ok`.
- `logs/E16s/e16s_sb3a_layers_r1.log` — история 3 прогонов `--all` (22:27 / 22:29 / 23:00): прогон 3
  (script `69d7384f…`) — extract ok (store `e0bc8a39…`, 3 148 611 885 B, rss пик 10.61 G), все гейты ok
  (G-pin ok, G-h24 rel_F=rel_Q=2.07e-4, G-power min=3694, G-bits ok), **краш в profile на слое 0**:
  `TypeError: std() received an invalid combination of arguments - got (ddof=int, )` (23:22:17) — это баг
  **устранён** в текущем файле (п.504, `statistics.stdev`).
- `results/E16s/sb3a_layers.json` — на диске **заглушка-артефакт** (status=crash, rc4, от скрипта `69d7384f…`).
- `/data/e16s_sb3a/sb3a_layers_manifest.json` — extract-манифест (status ok, pin/preflight/q-поля).
- Провенанс-прецеденты: `experiments/e16/e16s_sb2c_relation.py` (`d_eff_ridge`, стр. 181),
  `experiments/e16/e16s_sb2_sweep.py` (Trackio/kfold/doc_slices/lam_abs/solve_ridge/deff/fake_quant/san,
  `BITS=4, GROUP=128, ROWMIN=2`), `experiments/e16/e16s_sb2_extract.py` (`CAP=64`, `quantize_model_`),
  `run_one.sh`, `tools/artifact_io.py` (`dump_json_atomic`, allow_nan=False).
- Все [MAJOR] подтверждены **exec-ом точных фрагментов файла** (sed-вырезка, не копия), а не глазами (AGENTS п.2).

---

## VERDICT: REVISE

## [MAJOR] 1: `analyze()` всегда крашится — `layers_out` используется до определения (строки 666–674; первое присвоение 677)
`experiments/e16/e16s_sb3a_layers.py`: блок «статус/проверки/артефакт» (ТЗ §5):
```
665:    t_s = tr.t()
666:    checks = None
667:    if layers_out is not None:      # ← первая запись имени; присвоения ещё не было
...
677:        layers_out = None           # первое присвоение (ветка stop)
681:        layers_out = {l: layer_pub(...)}   # ветка interrupted
685:        layers_out = {l: layer_pub(...)}   # ветка ok
```
`layers_out` — локальная функция (присваивается позже в той же функции), поэтому строка 667 даёт
`NameError: cannot access local variable 'layers_out' where it is not associated with a value`.
Exec точного фрагмента (строки 666–686 текущего файла, stub `tr`/`stop=[]/interrupted=False`):
`NameError: cannot access local variable 'layers_out' where it is not associated with a value`.
Последствие: **каждый** `--analyze` и `--all` падает на строке 667 — до записи артефакта, до `tr.finish`,
до маркера; main ловит исключение (rc=4) и пишет заглушку-артефакт (так и есть на диске: `sb3a_layers.json`
status=crash). ТЗ §5 «артефакт пишется во всех исходах» (docstring `analyze()`, строка 522) невыполнимо:
даже happy path (все 25 слоёв, все гейты ok) дописать артефакт не может. Self-check это не ловит: он не
вызывает `analyze()`, только `analyze_layer()/select_candidates()/layer_pub()`.
Исправление: перенести блок `checks` (666–674) **после** статус-веток (675–686) — после присвоения.

## [MAJOR] 2: бюджетный STOP (ТЗ §7) всегда даёт status=invalid, частичный профиль не публикуется; ветка `elif interrupted:` мёртвая (строки 635–636, 679–681)
`degenerate`-гейт включает `and not interrupted`:
```
635:        "degenerate": {"ok": (not guard_l) and (deg_min_sst > 0 and deg_min_sse > 0)
636:                       and not interrupted,
...
675:    if stop:                      # stop содержит "degenerate" ⇒ invalid
676:        status = "invalid"
677:        layers_out = None         # ← частичный профиль выкинут
679:    elif interrupted:             # ← недостижима: interrupted=True ⇒ degenerate FAIL ⇒ stop
680:        status = "interrupted"
```
Exec точного фрагмента (строки 635–639, 641, 675–686 текущего файла) при `interrupted=True`
(все прочие гейты ok, guard-слоёв нет): **`(status, stop, candidates_pub) = ('invalid', ['degenerate'], None)`**;
при `interrupted=False`: `('ok', [], None)`. Т.е. при превышении `t_analyze > 1800` или `t_run > 7200`
(строки 608–616) прогон публикует **status=invalid без слоёв**, а не требуемое ТЗ §7:
«публикуется частичный профиль (слои, успевшие посчитаться), `status=interrupted`, `deviations[budget]»`.
`deviations[budget]` (строка 612) добавляется, но статус и слои — нет. Ветка `elif interrupted:` (679–681)
— мёртвый код (AGENTS п.2: «мёртвые guard'ы»; п.9). Это также нарушение «приоритета исходов» ТЗ §2.2:
событие бюджета по определению не является G-degenerate (деление на ноль не происходит), а гейт
принудительно провален ради ветки — т.е. один и тот же случай помечен и STOP-гейтом, и interrupt.
Исправление: убрать `and not interrupted` из `degenerate.ok`; `interrupted` без стопов ⇒ `status=interrupted`
с частичным профилем (ветка 679–681 станет живой).

## [MINOR] 1: self-check «rescue_disk(I) == 0» (ТЗ §6.1) — тавтология, не проверяет ничего (строки 869–872)
```
871:    chk("rescue_disk_identity_zero",
872:        1.0 - sum(sse_id) / sum(sse_id) == 0.0)
```
`1 − x/x` тождественно 0 при любом ненулевом `x` — данные (`sse_id`, fold-граммы) не участвуют в выверке.
Настоящая проверка «SSE(A=I) ≡ SSE(I) на данных» отсутствует: нужно сравнить `sse_gramm(I, f["G"], f["B"],
f["sst"])` с fold-значением `sse_id_by_fold` (как сделано для `SSE_predict` в пункте 3, строки 856–863).
Сейчас «rescue_disk(I)==0» в self-check — декорация (AGENTS п.2/п.9).

## [MINOR] 2: лишняя строка `deviations[round_err_l{l}]` не числится в ТЗ §4 (строка 595)
ТЗ §4 P-round: `round_err(l) ≤ 2e-3` — «**не гейт** … публикуемая диагностика»; единственная fall-able
строка — `deviations[fp16_effect_l]` (стр. 599, соответствует ТЗ). Код добавляет ещё `round_err_l{l}`
(строка 595) — не STOP (хорошо), но имя не в спецификации ТЗ; значения и так публикуются в `checks.round`.
Вопрос: осознанно? Либо добавить в ТЗ §4, либо убрать строку (публикации в `checks.round` достаточно).

## [MINOR] 3: G-fla при срабатывании импорта `fla` — лог-строка, но не STOP (строки 222–225)
ТЗ §4 G-fla: «без неё модель падает на triton-драйвере — **это STOP**, а не флаки». В `extract()`:
`import fla` успешен ⇒ только `log("G-fla: import fla УСПЕШЕН — … (deviation)")`, возврат к прогону;
фактический исход — краш на первом forward (RuntimeError «0 active drivers») ⇒ status=crash, а не
invalid. Финальная линия защиты (гейт G-fla в `analyze`, чтение лога, строки 562–563, 630–631) существует,
но до неё прогон не доходит. Рекомендуется при успешном `import fla` — `return 2` (invalid) + extract-манифест,
как в ветках preflight STOP.

## [MINOR] 4: `--analyze` без стора: rc=3, trackio crash, но **артефакт не пишется** (строки 527–531 + 996–998)
Ранний выход в `analyze()` (нет STORE/EXTRACT_MANIFEST): `tr.finish({"status": "crash"}); return 3` —
артефакт не пишется. При этом в `main` `art_written = True` выставляется **бесусловно** после вызова
(строки 996–998), и finally-заглушка (строка 1007 `if not art_written`) пропускается ⇒ на диске нет
ни одного артефакта. ТЗ §5 (и docstring `analyze()`, строка 522): «артефакт пишется во всех исходах».
Исправление: `art_written` устанавливать по rc (или писать заглушку и в этом исходе).

## [MINOR] 5: локальный `san()` — no-op обёртка над `M.san` (строки 115–129)
`M.san` (sweep.py:83) уже строкует все dict-ключи (`str(k)`) и приводит non-finite→None; локальный `conv`
после `M.san` ничего не меняет (ключи уже str, значения уже python-типы). Мёртвый код (AGENTS п.9):
удалить обёртку и вызывать `M.san` напрямую.
## [MINOR] 6: assert `missing` в `select_candidates` недостижим в производстве (строки 446–449)
`missing = [l for l in range(1, 25) if rescue_disk.get(l) is None]; assert not missing` — None в
`rescue_disk` возможны только для guard-слоёв, а guard ⇒ G-degenerate FAIL ⇒ `stop` непуст ⇒
`complete = … and not stop` (строка 646) ложно ⇒ `select_candidates` не вызывается (строка 647).
Т.е. assert срабатывает только в self-check (пункт 9, строки 915–919); в прогоне это мёртвая линия
(AGENTS п.2 — «мёртвые guard'ы»). Либо удалить, либо (согласно примечанию ТЗ §3 «поломка данных ⇒
G-degenerate, а не обычный путь») задокументировать, что путь закрыт гейтом.

## [MINOR] 7: провенанс-поля, читаемые «до» события: trackio `store_sha256` и артефакт `started_at` (строки 971–975, 711)
(a) `cfg_extra()` (строки 971–975) читает `sha256_file(STORE)` на **старте** прогона: при повторном
`--all` в trackio-конфиге окажется sha **предыдущего** стора (текущий пишется позже, в extract).
Артефакт `meta.store.sha256` (строка 732) пересчитывается после extract — авторитетен; trackio-поле —
стол. (b) `meta.started_at` (строка 711) = `started` из `analyze()` — время **начала анализа**, а не
прогона (в `--all` экстракция идёт за ~1500 с до него; `t_s = tr.t()` покрывает весь прогон). В
`--analyze` (отдельно) — совпадает. Рекомендую: в `--all` брать started_at из trackio t0/конфига.

## [MINOR] 8: stage-точки `grams`/`profile` не соответствуют фазам (строки 544, 576)
`tr.stage("grams")` (544) ставится перед **гейтами** (G-pin/G-h24/G-fla/G-power/G-bits, ~2 с), а
`tr.stage("profile")` (576) — сразу перед fused-лупом; сами Граммы фолдов считаются **внутри** лупа
(`analyze_layer` → `fold_grams`), т.е. после точки `profile`. Точки `preflight/extract_F/extract_Q` —
реальные фазы (241/266/290). ТЗ §6.4/§7 предполагает стадии `grams` и `profile` как этапы с собственными
длительностями (смета: 690 с vs 730 с). Комментарий в коде (574–575) фиксирует fused-луп, но тогда
точка `profile` ложно датирует старт профиля слоем 0 (на самом деле — старт Gram-фазы). Вопрос:
оставить 2 точки как «маркеры начала лупа» (задокументировать в ТЗ) или убрать `profile`-точку из лупа?

## [MINOR] 9: оценка RAM в ТЗ §7 (NOTE-2) не совпадает с кодом и с замером: пик 10.6 G, а не ≈5 G
Код держит `HF32` — **fp32**-активации F для всех 512 доков × 25 слоёв (≈3.1 ГБ) через всю Q-фазу
(строки 280, 316 `HF32[l].pop(0)`), т.к. `rel_gap_fp32` считается из fp32-пары F/Q (ТЗ §2.1 —
«из fp32-активаций», корректно). Но ТЗ §7 NOTE-2: «пик RAM ≈ 3.2 ГБ (fp32-модель) + 1.6 ГБ fp16 h_F +
буфер одного дока» — без учёта HF32. Замер из лога (прогон 3): rss монотонно 6.61→**10.61 G**
(23:07:49–23:11:37), Q-фаза 10.58→9.23 G. Гейт `run_one.sh` (avail ≥ 10 G) проверен на старте;
реальный пик 10.61 G был в ~0.6 G от границы. ТЗ — документ r2 (PASS), правка не моя, но §7 в моей
зоне: NOTE-2 требует правки под фактический пик (≈10.6 G), иначе повторный запуск на другой машине
упрёт в гейт памяти. (Код соответствует §2.1; баг в оценке сметы.)

## [MINOR] 10: результаты self-check не на диске — только status в JSON (строки 940–943)
JSON `sb3a_selfcheck_r1.json` несёт `"checks": "результаты по строкам лога self-check (chk: OK/FAIL)"`
— а chk-строки уходят только в stdout (ре-ран 23:39:00 — не через run_one, лога в /tmp нет;
`/tmp/e16s_sb3a_layers_r1.log` — только прогоны). Маркер (status=ok) есть, но верифицировать
покаждый чек по диску нельзя (AGENTS: «доказательство = маркер + файл на диске»). Рекомендую: писать
результаты chk (name/OK-FAIL/detail) в сам JSON (малый файл) — тогда self-check артефакт само-
доказуем.

## [MINOR] 11: состояние прогонов — текущий скрипт (55e2c91c) **ни разу не прогнан**; на диске артефакт-заглушка от старого скрипта (69d7384f)
История из лога: 22:27 — краш `M.CAP` (устранено: `from e16s_sb2_extract import CAP`), 22:29 — краш
assert в analyze (ndim стора 2 — «баг 03.12», устранён: `torch.stack` по слою, строки 330–334 + self-check
п.10), 23:00 — краш `std(ddof=1)` (устранён 23:38). Store `/data/e16s_sb3a/sb3a_layers.pt`
(sha `e0bc8a39…`, 3 148 611 885 B) создан скриптом `69d7384f…`; с 23:38 код `55e2c91c…` — re-analyze
(`reanalyze_cmd` = `python3 experiments/e16/e16s_sb3a_layers.py --analyze`) **не делался**, сам self-check
ре-ранен (23:39:00, ok — но он не покрывает MAJOR 1/2 выше). До интерпретации чисел: (1) починить
MAJOR 1/2, (2) проверить, что extract-часть `55e2c91c` идентична extract-части `69d7384f` (store
не перепускать — правило 10; если идентична — `--analyze` по существующему стору, если нет —
ре-экстракция), (3) прогнать self-check через run_one (чтобы chk-строки остались на диске, см. MINOR 10).
Артефакт `results/E16s/sb3a_layers.json` на диске — заглушка crash (rc4) со `script_sha = script_sha_start
= 69d7384f…`, числа в нём отсутствуют — интерпретировать нечего.

## [ОК] (соответствует ТЗ/AGENTS; строки — текущий файл 55e2c91c)
1. **7 STOP-гейтов §4** — все на месте с правилом и значениями: `pin` (551–555: doc_sha[:8] против
   `doc_sha_list(texts[:8])`, T_d[:8] против `T_D_ANCHOR`, n_pos=30748, n_docs=512), `bits` (526 из
   extract-манифеста: max|E_Q−fake_quant(E_F,4,128)|==0, код r3), `h24_f`/`h24_q` (545–549: ‖·‖_F/‖·‖_F
   ≤ 1e-3 против `sb2_store_b4.pt`, preflight-проверка на 1 доке **до** полного прогона — 253–258, 296–305),
   `fla` (562–563, 630–631: строка `fla blocked: torch path` в логе), `power` (557–559: min по test-фолдам
   ≥ 2000), `degenerate` (635–639: tr(G_Y)>0 и SSE(I)>0 для всех l + guard-события). STOP ⇒
   `status=invalid` и метрики не публикуются (`layers_out=None`, `checks=None`, `candidates/maps=None`,
   строки 675–678) — приоритет «guard → null → STOP» выдержан: guard-слой публикуется null (layer_pub,
   771–784), «частичные» метрики в обход не публикуются. (Сам механизм STOP пока недостижим из-за
   MAJOR 1 — см. там.)
2. **P-проверки §4** — `rescue_disk` публикуется как есть, без клампа отрицательных (504; список
   отрицательных — `checks.curve.rescue_disk_neg_l`, 671–673); `lam_at_boundary_l{l}` (509, 593);
   `fp16_effect_l{l}` при |rel_gap_fp32−rel_gap| > 5e-4 (596–599, TH_FP16=5e-4, строка 80) — round_err
   не STOP-гейт (только deviation + публикация в `checks.round`).
3. **Структура артефакта §5** — все ключи: `meta` (706–735: machine/revision/marker/tz/tz_sha256/
   started_at/finished_at/status/t_s/script_sha/script_sha_start/threads/reanalyze_cmd/store{path,
   sha256,bytes}/pins{pin_sha256,pin_n8_sha256}/store_manifest{n_pos,n_docs,doc_sha_sha256,T_d}/
   layers/d/k_blocks/lam_grid/thresholds/deviations), `gates` (622–640), `checks` (666–674), `layers`
   (layer_pub: все ключи ТЗ включая `r2_loo_grid`, `sse_loo/identity/zero_by_fold`, `n_pos` — 771–800),
   `maps` (652–663), `candidates` (452–470), `diagnostics` (689–703: seq/rel_gap_argmax/
   rescue_disk_argmax/layer_types из config `text_config` — ключ проверен по `/data/Qwen/…/config.json`:
   24 элемента), `claim` (741–746), `manifest` (747–750: log, log_md5 + **note** «md5 лога на момент
   записи (до финальных строк)», trackio_run).
4. **`dump_json_atomic`** (753) — `allow_nan=False` (artifact_io.py:21) + двойная страховка `M.san`
   (non-finite → None, sweep.py:83); все torch-скаляры приведены `float()`; guard ⇒ **null** (не NaN/inf)
   в слоях (layer_pub, 771–784; self-check п.8, 903–908).
5. **Карты §5** — ровно 3 кандидата + l=24 (`keep = sorted(set(candidates["s"]) | {24})`, 654):
   л=24 не может попасть в `S` (colliсion-ветка 466–469), т.е. ровно 4 карты; fp32 [1024,1024] ≈4.2 МБ
   каждая (≤10 МБ — в git можно); `path` относительный (`results/E16s/sb3a_map_l{l}.pt`), `sha256`,
   `shape`, `dtype`, `fit`-текст «pooled G,B по всем 30 748 при λ_l; применение h @ A» (656–662).
6. **`claim` — фиксированный текст** (741–746): дословно ТЗ §5 — `DIAGNOSTIC_NO_VERDICT`,
   «noise-blind по §3», next_step «SB3b по 3 кандидатам §3», budget «SB3b: 1 базовый forward Q +
   3 forward с хуком на Kaggle» — согласуется с §9 (Q-CLOSURE: Status/next_step/budget).
7. **§6.1 self-check** — синтетика 3 слоя (64-мер, 8 доков, K=8): `rel_gap` грамм-формула vs прямое
   (≤1e-12, 821–835); `r2_loo`: тождество≈1, границы (0,1), структура>шум (838–852); `sse_gramm` vs
   `SSE_predict` ≤1e-4·SSE (856–863) — прецедент c1 «две реализации сравниваются в коде»; полный Gram =
   сумма фолдовых (866–870); round_err ≤ 2^-11 (874–877); отбор §3 **exec-ом**: dec=[1,2,13],
   collision 24 → [23,12,22]+collisions=[24], tie → [3,5,13] (меньший l), ranges, rank len=24,
   assert на sparse (879–919); guard → null (903–908); раскладка стора [L,N,D] (923–927); полный путь
   `analyze_layer` + пересчёт SE/rd (930–939). Self-check прогнан: JSON status=ok (23:39:00).
8. **§6.2 preflight** — 1 док → `t_1doc`; `t_est = t_1doc·1024·1.2`; `> 7200 ⇒ deviations[budget_preflight]`
   + STOP **до** полного прогона (233–237, 253–258 → return 2); G-h24 (F и Q) на 1 доке до полного прогона
   (порог не подбирается после данных — 234–235); `len(hidden_states)==25` assert (194–197);
   `‖norm(hook[23])−hs[24]‖==0` (214–216); `maxdiff(hs0, emb)==0` (216); строка `fla blocked: torch path`
   (222–225). Замер прогона 3: t_1doc=1.62 s, t_est=1989 s < 7200, h24_f=h24_q=0.0e+00.
9. **§7 бюджеты** — потолки проверяются **в лупе** на каждый слой: `t_an > 1800` (BUDGET_ANALYZE, строка
   84) или `t_run > 7200` (BUDGET_TOTAL, 85) ⇒ break + `deviations[budget]` + лог (607–616); preflight-
   STOP до прогона (п.8); `T_D`/`CAP`/`ROWMIN`/`n_pos` — носитель r3 без изменений. (Неисполнимый
   исход interrupted — MAJOR 2.)
10. **§6.4 trackio** — имя `exp111_e16s_sb3a_layers_r1` (124); config: device=cpu, model, log, md5,
    revision=r1, script_sha, script_sha_start, seed=0, threads=6, store_sha256, started_at (971–975);
    стадии `preflight/extract_F/extract_Q/grams/profile` (241/266/290/544/576); краш — `Trackio._on_exit`
    (atexit, sweep.py:136–142) ⇒ `status=crash` + `finish()`, finally в main пишет артефакт-заглушку
    (1007–1022) — оба пути на месте (прецедент c1).
11. **Маркер** — `E16S_SB3A_DONE` логируется **только при status=ok** (754–756); при ином исходе —
    `E16S_SB3A_INVALID/INTERRUPTED` (757); в артефакте — поле `meta.marker` (707). Лог: tee
    (stdout+файл, 130–136) + дубль run_one в `/tmp/<name>.log` (файлы на месте:
    `/tmp/e16s_sb3a_layers_r1.log`, lock/pid).
12. **AGENTS п.1 (одинаковая статистика)** — обе стороны сравнения считают SSE одной `sse_gramm`
    (loo_select: grid и пофолдовые SSE — 427–446; метрики слоя — 497–505); тождества `sse_gramm` ↔
    `SSE_predict` (≤1e-4·SSE) и «полный Gram = сумма фолдовых» проверены в коде (self-check п.3/4).
    P-round: fp16-стор против fp32-опоры `rel_gap_fp32` (316–319, 596–599) — одна арифметика у store
    и реанализа (профиль из fp16-стора, §2.1).
13. **AGENTS п.7 (script_sha vs script_sha_start)** — оба в `meta` (727–728); в логе прогона 3:
    `script_sha_start=69d7384fcb4e95f4…` == `script_sha` артефакта-заглушки — консистентно (текущий
    файл не прогнан — MINOR 11).
14. **AGENTS п.3 (каскад None)** — `bits_diff=None` только в dict (626); `store_sha256=None` в trackio-
    конфиге (975); `fp16_effect=None` для guard-слоёв в `checks` (670); `r2_loo_grid` с None-значениями
    только при guard (435) ⇒ публикуется null; `max(rg, key=rg.get)` по отфильтрованным non-None (697–700);
    `rescue_disk.get(l) is None` — явная проверка (446). `None−None`/`abs(None)` не встречаются.
15. **AGENTS п.4 (json)** — `dump_json_atomic(allow_nan=False)` + `M.san` non-finite→None + float()-
    касты всех torch-скаляров (475, 497–505); артефакт ≠ stdout (файл, sha256 в логе).
16. **Диск-онли `--analyze`** — читает только store (fp16) + r3-store + пин + лог (526–549); fp32-
    активаций не требует; `reanalyze_cmd` (729) воспроизводит; `claim`/`manifest`/`store`/`pins`/
    `tz_sha256` (719 — сверено: sha256 ТЗ на диске `8b281e25…`) — провенанс полный; `G-h24` в analyze
    сверяет store с r3-store (545–549), а preflight — с тем же store на 1 доке (253–258).
17. **Отбор §3 (fix до данных)** — правило в коде (452–470) exec-ится self-check'ом (п.1 выше, стр.
    879–919): коллизия l=24 (24 — контроль SB3b, не кандидат), дубликаты исключены (`l not in S`),
    tie → меньший l (`key=lambda l: (-rescue_disk[l], l)`), инвариант мощности `len(cand) >= 3` (464).
    Публикация: `candidates{s, ranges, collisions, rescue_disk_rank}` (469–470) — все три диапазона.
18. **Запрет смешения шкал §2.2** — `rescue_disk` не сравнивается с KL-числами r3/c1: пороги 0.02/0.01
    в коде отсутствуют; r3-числа в артефакте не участвуют в расчётах (только G-h24 как сверка среза).

---
## Итог
REVISE: два MAJOR в `analyze()` текущего файла (NameError `layers_out` — прогон не доходит до
артефакта никогда; мёртвая ветка `interrupted` — бюджетный STOP ТЗ §7 превращается в invalid без
частичного профиля), подтверждены exec-ом точных фрагментов; плюс 11 MINOR (тавтологический self-check
«rescue_disk(I)==0», недостижимые/мёртвые линии, провенанс-поля «до события», RAM-оценка ТЗ §7 5 G
против замеренных 10.6 G). Гейты §4, структура артефакта §5, preflight §6.2, trackio, маркер, диск-онли
и AGENTS-пункты 1/3/4/7 в целом соответствуют ТЗ; текущий скрипт ни разу не прогнан до ok — нужен
ре-анализ по стору `e0bc8a39…` после фикса.
SB3A_CODE_REVIEW_R1_B_DONE
