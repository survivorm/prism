# S11 r2c.3 — focused code review, РАУНД R2 (проверка устранения)

Reviewer: external, round 2. Вход: `docs/dynamic/S11_R2C3_CODE_REVIEW_r1.md` (VERDICT: REVISE).
Файлы под ревью — untracked (`git status`: `??`), git-базы для диффа нет → идентичность по sha256,
дифф r1→r2 в байтах местами невосстановим (см. NOTES).

## P0 sha256 (до числа и после)

До начала работы (все совпали с промптом):

```
652f24ec17a6d512  tools/kaggle_s11_r2c_full.sh                     == 652f24ec17a6d512  OK
374f8ac2d74523a7  experiments/_audit_checks/phi_s11_importance.py   == 374f8ac2d74523a7  OK
db3c5e36fab7d733  experiments/_audit_checks/s11_pilot_merge.py     == db3c5e36fab7d733  OK
e7ae4e8348e38414  experiments/_audit_checks/phi_s11_pilot_r2c.py    == e7ae4e8348e38414  OK (не менялся)
b10565b5724a071c  experiments/_audit_checks/s11_units.py            == b10565b5724a071c  OK (не менялся)
85d785b082d821fe  docs/TZ_S11_fix_r2c_r2.md                        == 85d785b082d821fe  OK (не менялся)
```

Сверено также (r1-значения сохранены → в этих файлах правок нет):
`19fc89deae0ec634 tools/phi_s11_analysis.py`, `7453e0757bd78640 tools/phi_s11_artifact_check.py`.

В конце ревью хеши файлов под ревью не менялись (см. «Интегритет» в конце).

## F-MAJOR-1 (r1/P5: ok-check зашит на 18 при прогоне на 26) — RESOLVED

Код: `tools/kaggle_s11_r2c_full.sh:162-177` — чекер получает `"$NM_GPT2" "$NM_OPT" "$NM_SMOL"`
аргументами, `nm_g, nm_o, nm_s = int(sys.argv[2]), ...`, `docs_ok` сравнивает
`n_docs_r2c == nm_g/nm_o/nm_s`; шапка 26/40/40 (стр. 7, 10-11, 13). Зашитых `18` в файле нет:
`grep -n "\b18\b" tools/kaggle_s11_r2c_full.sh` → пусто.

Замеры (не рассуждение):

1. `bash tools/kaggle_s11_r2c_full.sh --dry-run` →
```
SHA_STAGE=4ca4ee2bfff5b6ba
собрано: cell1=14 строк, cell2=1760 строк, sha_stage=4ca4ee2bfff5b6ba
S11R2C_T4_DRY_OK            RC=0
```
(`SHA_STAGE` изменился с r1-шных `bf573d7c51754cb7` — ожидаемо: стадия правила, см. F-MINOR-1.)

2. Чекер проверен **дословными байтами обёртки** (строки 160-180 скопированы в `/tmp/oktest/sect.sh`,
   `PY` и `NM_*` — те же переменные), на синтетических артефактах в `/tmp/oktest`:

| артефакт | n_docs_r2c | аргументы | RC | вердикт чекера |
|---|---|---|---|---|
| good.json | 26/40/40 | 26 40 40 | **0** | `S11R2C_T4_OK … r2c_docs={'gpt2-124M': 26, 'opt-125m': 40, 'SmolLM2-1.7B': 40}` |
| old18.json | **18**/40/40 | 26 40 40 | **1** | `S11R2C_T4_FAIL json_invalid … 18` |
| mid39.json | 26/**39**/40 | 26 40 40 | **1** | `S11R2C_T4_FAIL json_invalid … 39` |
| good.json | 26/40/40 | **18** 40 40 | **1** | `S11R2C_T4_FAIL json_invalid` |
| baderr.json | 26/40/40 | 26 40 40 | **1** | `errors={'gpt2-124M': 'OOM'}` → FAIL |
| badmarker.json | 26/40/40 | 26 40 40 | **1** | `marker=S11_PILOT_DONE` → FAIL |

Т.е. чекер реально управляется `NM_*` (а не константой), реагирует на каждую из трёх моделей и на
marker/errors. Сценарий r1 («годный артефакт объявляется FAIL после 9 h») больше не воспроизводится:
годный (26/40/40) → RC=0.

Замечание к методике замера: первый прогон «good» дал RC=1 **из-за моего харнесса** (`set -u` +
незаданный `SHA_STAGE` на строке печати `S11R2C_T4_OK`), а не из-за чекера — в обёртке `SHA_STAGE`
гарантированно непуст (`[[ -n "$SHA_STAGE" ]]`, стр. 52 и 115). Повтор с `SHA_STAGE=4ca4ee2b…` → RC=0.

## F-MINOR-1 (r1/P2: агрегат multiset_dev брал [0] из 3 носителей) — RESOLVED

Код `phi_s11_importance.py:843-846`:
```python
# multiset_dev — по ВСЕМ 3 perm-носителям (live_multiset — список по PERM_ARMS;
# ревью r2c.3 MINOR-1: [0] покрывал только perm_w4)
"multiset_dev": max(max(per_doc[d]["r2c"]["live_multiset"])
                   if per_doc[d]["r2c"].get("live_multiset") else 0.0 for d in names),
```
Старый `[0]`-шаблон в стадии отсутствует (`grep "live_multiset\"" `→ только строки 320/845-846).
`perm_meta.multiset_dev` берётся из `agg["live"]["multiset_dev"]` (стр. 859) → фикс доходит до гейта
G4a и до `perm_meta` (каскад проверен).

**Замер 1 (живой смоук-артефакт `6248492f36bf0472`)**: сырые списки публикуются — путь
`models.<имя>.docs.<док>.r2c.live_multiset` (НЕ `r2c.per_doc.*`, там whitelist из 6 ключей).
По гпт2-124М: `gb_0000: [0.0,0.0,0.0]`, `gb_0001: [0.0,0.0,0.0]` → max по всем = `0.0` ==
`perm_meta.multiset_dev = 0.0`. На этом артефакте фикс **вакуумен** (все носители нулевые) —
отличить `[0]` от `max` нельзя, поэтому:

**Замер 2 (не-вакуумный, код стадии, не копия)**: собрал cell = `phi_lib.py` +
`"\n\n# ---------------- стадия ----------------\n"` + `phi_s11_importance.py`, обрезанный по
`"\nstage = Stage(STAGE, MARKER"` (иначе exec запускает прогон моделей), `exec`, затем вызвал
`r2c_aggregate("gpt2-124M", per_doc, None)` на синтетике (2 дока × 3 носителя, значения разные):
```
per_doc live_multiset: gb_0000=[1e-7, 3e-7, 9e-7]  gb_0001=[2e-7, 5e-7, 4e-7]
agg.live.multiset_dev = 9e-07   perm_meta.multiset_dev = 9e-07
expected MAX по всем  = 9e-07   старый [0]-вариант     = 2e-07
MATCH_MAX: True | MATCH_OLD[0]: False | pm==live: True
AGG_MULTISET_OK
```
Т.е. агрегат = max по всем 3 носителям И по всем докам (а не `[0]`), и `perm_meta` его наследует.
Guard `if ... .get("live_multiset") else 0.0` не падает при отсутствии/пустом списке (проверено
кодом + синтетикой с разными док-наборами).

## F-NOTE-1 (r1/P4-NOTE2: мёртвый `import numpy`) — RESOLVED

`grep -n "import numpy\|np\." experiments/_audit_checks/s11_pilot_merge.py` → нет совпадений (RC=1);
`.venv/bin/python -m py_compile` → OK. Функционально инертно: прогон копии скрипта (`OUT` → `/tmp`)
даёт артефакт, **побайтово** равный опубликованному:
```
a5f76015dff029b734c42ff9f5f97d42a5820adedf39ae3853e8e8167e99f900  /tmp/merged_check_r2.json
a5f76015dff029b734c42ff9f5f97d42a5820adedf39ae3853e8e8167e99f900  results/local_probe/s11_pilot_r2c.json
S11_PILOT_MERGE_OK   n_model={'gpt2': 26, 'opt': 40, 'smol': 40}
```

## F-NOTE-2 (r1/P5-NOTE: мёртвый `[[ $? -ne 0 ]]`) — RESOLVED

`grep -n '\[\[ \$? -ne 0 \]\]' tools/kaggle_s11_r2c_full.sh` → пусто; после builder'а остался
живой дубль-guard `[[ -n "$SHA_STAGE" ]]` (стр. 115). `bash -n` → OK; dry-run → OK.

## F-MAJOR-2 (r1/P8: bf16-детект не срабатывает в машине и чекере) — **NOT-RESOLVED**

**Расхождение с текстом промпта, фиксирую по факту:** промпт r2 перечисляет итог r1 как
«P1–P4/P6–P8 PASS, P5 FAIL». Файл r1 на диске (`docs/dynamic/S11_R2C3_CODE_REVIEW_r1.md`) даёт
`P8 — FAIL (1 MAJOR: bf16-детект …)` и в сводке два MAJOR (MAJOR-1 и MAJOR-2). По правилу
AGENTS п.8 («ревью существует только как ФАЙЛ на диске») ревью — файл, поэтому MAJOR-2 в объёме
проверки. Файлы MAJOR-2 **не менялись** с r1 (`19fc89deae0ec634`, `7453e0757bd78640`) и код не
правился:

```
tools/phi_s11_analysis.py:278        is_bf16 = str(m.get("dtype","")).find("bf16") >= 0
tools/phi_s11_artifact_check.py:121  tol = 1e-3 if "bf16" in str(m.get("dtype","")) else 0.0
```

Что печатает стадия: `phi_s11_importance.py:535` → `"dtype": str(model_dtype(model))`, а
`model_dtype` = `next(model.parameters()).dtype`; на CUDA `phi_lib.load_model` ставит
`torch.bfloat16` (phi_lib.py:311), т.е. на T4 в артефакте будет `"torch.bfloat16"`.

**Замер на текущих байтах** (не цитата r1): взял живой смоук-артефакт, поставил
`dtype="torch.bfloat16"`, `live.identity_max_dev=1e-4`, `live.identity_max_dev_rel=5e-4` — по
TZ §6.2(a) это **PASS** (bf16: относительное ≤ 1e-3). Факт:
```
"bf16" in "torch.bfloat16" -> False ; .find("bf16") -> -1 ; "bfloat16" in dt -> True

машина:  гейты G1..G6: G4a_chain=False (провал: ['G4a_chain']) → «вердикта нет (гейт: G4a_chain)»,
         осьA (perm_w4): None
         G4a_chain = {"ok": false, "identity_max_dev": 0.0001, "identity_max_dev_rel": 0.0005,
                      "identity_tol": 0.0, "tol_kind": "absolute", ...}
чекер:   БЛОКЕР: gpt2-124M: live.identity_max_dev=0.0001 > 0.0 (целочисленная маска нарушена)
         ИТОГ: НЕ ГОДЕН (1 блокеров)
```
Следствия (те же, что в r1, но подтверждены на текущих байтах):
1. r1-N3-фикс «bf16 → относительное ≤1e-3» **недостижим** — rel-ветка (`is_bf16 and idrel is not None`)
   никогда не берётся; исполняется абсолютное `ident <= 0.0`, `tol_kind="absolute"`.
2. На основном T4-прогоне любой ненулевой bf16-диф (другая версия transformers / fused-softmax)
   даёт ложный `G4a_chain=False` → «вердикта нет» и «АРТЕФАКТ НЕ ГОДЕН» при физически приемлемом
   расхождении. При нулевом дифе (как в живых bf16-пилотах) ущерб нулевой, но правило, объявленное
   в TZ §6.2(a), не исполняется, а опубликованный `tol_kind` будет ему противоречить.
3. Ни один тест не проверяет выбор ветки: `s11_machine_regression.py` (21 PASS) и `s11_units.py`
   проходят при мёртвом детекте.

**Почему не поймано планом r2c.3**: `docs/dynamic/S11_R2C_SELF_AUDIT.md:239-240` суммирует r1 как
«P1–P4, P6–P8 PASS; P5 FAIL (1 MAJOR) + 1 MINOR + NOTE» и перечисляет применённые правки без
MAJOR-2; по `grep "MAJOR-2|bf16-детект|tol_kind|bfloat16"` в self-audit **и** в TZ — 0 совпадений,
т.е. ни фикса, ни явного отложения. Это не спор о классификации: блокер был опубликован в файле r1
и не имеет ни фикса, ни записанного обоснования отсрочки.

Фикс (2 строки + 1 ассерт): `dt = str(m.get("dtype","")); is_bf16 = ("bf16" in dt) or
("bfloat16" in dt)` в `tools/phi_s11_analysis.py:278` и `tools/phi_s11_artifact_check.py:121`,
плюс регресс-сценарий «dtype=torch.bfloat16, idrel=5e-4 → ok=True, tol_kind=relative» (сейчас такого
сценария нет ни в одном тесте).

## Регрессии после правок (промпт, п.4) — все PASS

1. `.venv/bin/python experiments/_audit_checks/s11_units.py` → `S11_UNITS_OK` (в т.ч. `U2B_OK`,
   `U2B_MUT_OK: dim-2-мутант проваливает U2b`, `R2C_UNITS_OK`); модели не грузились.
2. `.venv/bin/python experiments/_audit_checks/s11_machine_regression.py` → `S11_MACHINE_REGRESSION_OK`
   (все строки PASS, включая «G7_dose опубликован / не в gates», «2/3 → модельно-зависимо»).
3. Чекер на смоук-артефакте `/tmp/phi_s11_local/results/theory_phi/s11r2c.json`
   (sha16 `6248492f36bf0472`, `stage_sha256_16=4ca4ee2bfff5b6ba`, совпадает с sha16 из лога
   `/tmp/s11_smoke_r2c_full_final2.log`): **`ИТОГ: АРТЕФАКТ ГОДЕН`**, `errors=0`, маркер ok.
4. Машина r2c на том же артефакте:
```
гейты: G1_sel_size=True G2_vs_s7=True G3_fp32=True G4a_chain=True G6_grid_complete=True (провал: —)
осьA (perm_w4): H_alloc (gap w4/w4k = 0.0164)   осьB (P34−P25): T35_shape (Δ=0.3962, p=0.0000)
ВЕРДИКТ: осьA=H_alloc | осьB=T35_shape
```
   — как заявлено в промпте (5 гейтов, G4a_chain=True, ось A=H_alloc, ось B=T35_shape).
5. Артефакт смоука порождён **именно текущими байтами** стадии: `/tmp/phi_s11_cell.py` (собранный
   `run_s11_local.py` в 23:58) побайтово равен `phi_lib.py + сепаратор + phi_s11_importance.py`
   (`cell == concat ? True`, sha16 `4ca4ee2bfff5b6ba`) — т.е. «АРТЕФАКТ ГОДЕН»/машина выше относятся
   к коду под ревью, а не к предыдущей ревизии.

## Глобальный дифф (промпт, п.5) — новых отклонений нет

- `phi_s11_pilot_r2c.py`, `s11_units.py`, `docs/TZ_S11_fix_r2c_r2.md` — sha256 совпали с r1-значениями,
  правок нет.
- `s11_pilot_merge.py` — правка функционально одна (удалён мёртвый импорт): `np.` не используется,
  compile OK, выход побайтово равен опубликованному merged-артефакту (`a5f76015…`).
- `phi_s11_importance.py` — просмотрен дифф против более раннего снапшота `/tmp/r25/...`
  (14:55, 11 хунков): все хунки атрибутируются объявленным ревизиям r2c.3 (dim-3-хук + docstring,
  пере-атрибуция `R2C_DOCS` (N6), `identity_max_dev_rel`, `_dose_ladder` без `mdt`, `_plans_sha256(names,
  per_doc)`, комментарии deg_frac, PILOT_REF на dim-3) плюс текущий MINOR-1-фикс. Посторонних правок
  (гейты, оси, числа) в диффе нет.
- `tools/kaggle_s11_r2c_full.sh` — прочитан целиком: изменены только ok-check (аргументы `NM_*`),
  шапка (26/40/40) и убран мёртвый `$?`-чек; логика push/pull/ALREADY/BUSY/таймауты (0/2/3/1), CJK-гейт,
  assert `cell2_sha == sha_stage` — без изменений. `bash -n` OK, dry-run OK, CJK-гейт чист.

## NOTE (новые, не блокируют; в порядке приоритета)

1. **`tools/kaggle_s11_r2c_full.sh:178`** печатает «копировано в $FINAL», но `cp` в файле нет
   (`grep "cp "` → пусто). Функционально это не дефект: после `kaggle kernels output -p "$OUTBASE"`
   путь `$JSON` и `FINAL` — один и тот же файл, поэтому копировать нечего; сообщение косметически
   неверно (и шапка стр. 13-14 обещает «копирует»).
2. **Стадия, дефолт пула `18`**: `phi_s11_importance.py:45` (комментарий) и `:52`
   (`os.environ.get("S11_R2C_NMODEL", "gpt2-124M=18,…")`) — устаревший r2c.1/2-дефолт при TZ 26/40/40.
   Обёртка всегда экспортирует `S11_R2C_NMODEL` (стр. 90) → на основном прогоне не влияет; но любой
   локальный запуск без env даёт пул 18 и артефакт, не совпадающий с пресетом r2c.3. Стоит
   синхронизировать дефолт (и это же снимает вопрос «почему 18 встречается в коде»).
3. **self-audit:230** подписывает смоуки как «stage_sha256_16 374f8ac2d74523a7», но `374f8ac2…` —
   это sha16 **файла** стадии, а поле `stage_sha256_16` в артефакте = `4ca4ee2bfff5b6ba` (sha cell).
   Число верное по происхождению, но имя поля — нет (правило «числа из артефакта»).
4. **r1 TZ-MINOR-1/MINOR-3 не закрыт**: `grep -c "kaggle_s11_r2c_full" docs/TZ_S11_fix_r2c_r2.md`
   → 0 (в self-audit — 1 упоминание dry-run). TZ по промпту не должен меняться (sha фиксирован),
   поэтому это осознанный компромисс, но перечень изменений в TZ по-прежнему неполон: правка обёртки
   в нём отсутствует. Фиксирую как остаточное расхождение доков, а не как блокер кода.
   (r1 MINOR-2 — числа mode-8/full в self-audit — **закрыт**: текст теперь разделяет режимы и
   совпадает с артефактами: full Δ=0.3962, gap w4/w4k=0.0164, perm_w4k=H_alloc.)
5. **Пилот (вне объёма r2c.3, но тот же класс дефекта, что MINOR-1)**: `phi_s11_pilot_r2c.py:388`
   `"multiset_dev_zero": m["live"]["multiset_dev"][0] == 0.0` — проверяет только 1 носитель из 16
   элементов списка (тогда как `stop1_multiset_max`, стр. 359, берёт `max` по всем). Файл заморожен
   (sha совпал), фактического ущерба нет: в опубликованных `s11_pilot_r2c_{cpu,t4}.json` все элементы
   `live.multiset_dev` = 0.0 (по 16 на модель). Если пилот будут перезапускать — выровнять.
6. **Метод**: точный байтовый дифф r1→r2 невозможен для `kaggle_s11_r2c_full.sh` и
   `s11_pilot_merge.py` (untracked, копий r1-версии на диске нет; поиск по sha `bf573d7c…`/`313dc552…`
   по `/tmp` и репо — пусто). «Только объявленные правки» для них подтверждено чтением файла целиком
   + поведенческими замерами (матрица чекера, побайтовое воспроизведение merged-артефакта), а не диффом.
   Для стадии — дифф против снапшота `/tmp/r25` (до-r2c.3), что покрывает r1-объём, но не разделяет
   r1-хунки от r2-хунка MINOR-1.

## Интегритет файлов и побочные записи

- Файлы под ревью на конец ревью: `652f24ec17a6d512`, `374f8ac2d74523a7`, `db3c5e36fab7d733`,
  `e7ae4e8348e38414`, `b10565b5724a071c`, `85d785b082d821fe` — **не менялись** (сверено до и после).
- `docs/dynamic/S11_R2C_SELF_AUDIT.md` **изменился во время ревью**: на старте `284aa99f0f195703`
  (mtime 23:46:36), к концу `f1e4030fdf02d697` (mtime 00:08:01), т.е. в окне ревью — тот же процессный
  дефект, что r1 зафиксировал (`031ab1f0…` → `09847bef…`). Все утверждения этого ревью о self-audit
  (стр. 230, 239-240) перепроверены грепом по **текущим** байтам `f1e4030f…`; вывод (суммарный
  перечень r1 не содержит MAJOR-2) на обеих версиях один и тот же.
- Побочная запись (раскрываю сам): первый прогон машины
  `.venv/bin/python tools/phi_s11_analysis.py --json /tmp/…/s11r2c.json --machine r2c` без `--out`
  перезаписал untracked-артефакт `results/local_probe/s11_analysis_r2c.json` (00:09:45). Файл
  производный и регенерируемый (вход — `/tmp/…/s11r2c.json`, sha16 `6248492f…`), git-базы нет;
  предыдущее содержимое (от более старого входа `5f615f41…`) невосстановимо. Все остальные прогоны
  машины делались с `--out /tmp/…`. Файлы под ревью это не затронуло.
- Модели не загружались: смоук/машина/чекер/юниты работали на артефактах на диске; синтетический
  тест агрегатора exec'ил cell, **обрезанный** по `"stage = Stage(STAGE, MARKER"` (иначе пошёл бы
  прогон моделей) — `PRISM_KAGGLE_ROOT=/tmp/phi_agg_test`.

## Сводка

| пункт | результат |
|---|---|
| F-MAJOR-1: ok-check по `NM_*` + шапка 26/40/40 + dry-run + матрица 6 кейсов | **RESOLVED** (годный 26/40/40 → RC=0; 18/40/40 и 26/39/40 → RC=1) |
| F-MINOR-1: max по всем 3 носителям | **RESOLVED** (не-вакуумный замер: агрегат 9e-7 = max, старый `[0]` дал бы 2e-7; `perm_meta` наследует) |
| F-NOTE-1: мёртвый `import numpy` | **RESOLVED** (grep пуст, compile OK, merged-артефакт побайтово тот же) |
| F-NOTE-2: мёртвый `[[ $? -ne 0 ]]` | **RESOLVED** (grep пуст, `bash -n` OK) |
| F-MAJOR-2 (r1, файл на диске): bf16-детект | **NOT-RESOLVED** (файлы не менялись; воспроизведено на текущих байтах: bf16+idrel 5e-4 → `tol_kind=absolute`, machine False, чекер «НЕ ГОДЕН») |
| регрессии: units / machine_regression / чекер / машина r2c | PASS (`S11_UNITS_OK`, `S11_MACHINE_REGRESSION_OK`, «АРТЕФАКТ ГОДЕН», 5 гейтов True, ось A=H_alloc, ось B=T35_shape) |
| глобальный дифф | новых отклонений нет (6 NOTE, из них 1 — остаточный TZ-перечень, 2 — вне объёма/косметика) |

### Блокирует до основного T4-прогона
1. **MAJOR-2** (`tools/phi_s11_analysis.py:278`, `tools/phi_s11_artifact_check.py:121`): детект bf16
   не срабатывает на `"torch.bfloat16"` → на T4 исполняется абсолютное правило `ident <= 0.0` и
   публикуется `tol_kind="absolute"` вопреки TZ §6.2(a); при любом ненулевом bf16-дифе основной
   прогон объявит «вердикта нет (гейт: G4a_chain)» / «АРТЕФАКТ НЕ ГОДЕН». Фикс — 2 строки + регресс.

Все остальные замечания r1 (MAJOR-1, MINOR-1, оба NOTE) устранены и проверены замерами.

VERDICT: REVISE
REVIEW_R2C3_DONE
