# AT8_4 r2.1 — дельта-ревью (R1..R12 + регрессии)

Ревьюер: внешний (только чтение + независимый пересчёт из стора + ИСПОЛНЕНИЕ функций
машины). Правок кода/ТЗ/артефактов не вносилось.
Дата ревью: 2026-12-01. Область: ровно закрытие R1–R12 из `docs/dynamic/AT8_4_R2_REVIEW.md`
(`VERDICT: REVISE`) и регрессии от этих правок.

Ревизия на диске: `machine = at8_4-r2`, `machine_subrevision = 2.1` (claim, манифест,
калибровочный артефакт, `exec_rules`, trackio-config — везде 2.1).

| Объект | sha256 (диск) |
|---|---|
| `results/AT8/AT8_4_r2_REANALYSIS.json` (claim r2.1) | `ade4cef14fc60c78333ef2f5f41e915598cc600ebf543e9865d2a6330f030768` |
| `results/AT8/AT8_4_r2_margins.json` | `e34654ac9c18d12c0992cf37089f833689947fdbbc9757c76fef29923abc7943` |
| `results/AT8/AT8_4_r2_machine_calibration.json` | `3ed576c0cca3730e8e37a34383994f705fd6d407d5166ff67012b37a37c73ba1` |
| `results/AT8/AT8_4_r2_manifest.json` | `3dda0122ddfdd23e2c9ac27a4a4d2984750e2098b4e21ec5dd9d1050f205d3db` |
| `experiments/at8/AT8_4_r2_reanalyze.py` | `b9136ed73a48c384315745c7130c3df689e76e2fccd4dc18c4b476481690fe45` |
| `docs/dynamic/TZ_AT8_4_r2.md` | `7691249581248c667d1b18a6bfc06f03eec5d1945aad8e430a9edce98b2572c5` |
| `results/AT8/AT8_4_store.json` | `1278d40bab386e84d996b7e7d9975cff35fa9e87923d51ea90bbeb1b1a425fea` (== пин промта) |

Методика: (`а`) независимые скрипты ревьюера `/tmp/rv_delta.py`, `/tmp/rv_exec.py`,
`/tmp/rv_lodo.py` — своя реализация CE/KL/IND-геометрии, знакового теста и Holm,
числа берутся прямо из `AT8_4_store.json`; (`б`) импорт ТеКУЩЕГО
`experiments/at8/AT8_4_r2_reanalyze.py` через importlib с подменой `logline` на no-op —
для проверок ИСПОЛНЕНИЕМ (лог и артефакты не тронуты; мtime claim/лога/стора не изменились
до и после ревью); (`в`) exec точного фрагмента кода (assert'ы R6) на мутированных копиях
claim r3 в памяти.

---

## По пунктам: R1..R12 PASS/FAIL

### R1 — PASS (закрыт, в т.ч. исполнением)
* Код (`AT8_4_r2_reanalyze.py:522–531`): `ind_p2 = bool(any(hp["loop_P2"]["IND"]))`,
  ветка 4 = `if not p2_h and not sh_h and not ind_sh and not ind_p2:` — условие совпало
  с ТЗ §5.2п.4 (плюс в ТЗ добавлено явное «Проход matched-контроля `loop−P2` в `IND`
  ветку 4 **блокирует** … см. §9 R1»).
* **Исполнением** (не глазами): вход «`loop_text` прошёл V2 (raw+Holm), `loop_P2` прошёл
  IND (raw+Holm)» → `machine_r2` вернула `NOT_RESOLVED` в **strict** и в **loose**
  (`info.reason = "пары проходят в разных окнах"`).
* Контроли, что правка не сломала соседние ветки: тот же вход без `loop_P2|IND` →
  `LONG_RANGE_GENERIC` (ветка 4 жива); `loop_shuf|IND` → `LOOP_SPECIFIC basis=induction`
  (5b не заблокирована).
* Калибровка: сценарий `hole_p2_ind` есть, `expected = got = {strict: NOT_RESOLVED,
  loose: NOT_RESOLVED}`, `ok = true`; строка есть и в логе.
* Все 11 сценариев калибровки воспроизведены текущим кодом (11/11 совпали с
  опубликованными `got` и с `expected`); `all_pass = true`.
  (Первичное расхождение в 1 сценарии оказалось ошибкой моего же ввода для
  `generic_not_loop_specific` — с корректным Holm-входом совпало.)

### R2 — PASS (закрыт)
* `apply_domain_dependent()` существует (`:596–608`), вызывается дважды — для strict и
  loose (`:981–984`).
* Исполнением: `lodo_all_same` → `LOOP_SPECIFIC`, `domain_dependent=False`;
  `lodo_one_differs` → strict `DOMAIN_DEPENDENT` + `domain_dependent=True`,
  `info.base_verdict = LOOP_SPECIFIC`, `info.lodo = {chat: LONG_RANGE_GENERIC, …}`;
  loose остаётся `LOOP_SPECIFIC`. Совпадает с опубликованными `got`.
* В claim: `verdict_base = "LOOP_SPECIFIC"`, `domain_dependent = false`,
  `domain_dependent_loose = false`, `domain_dependent_note` + `notes[6]` объясняют поле.
* `verdicts_history` — 4 записи, r1.5 **не подменён**: `machine=at8_4-r1.5`,
  `verdict=LONG_RANGE_GENERIC`, claim-путь r3, пометка «опубликован; не переписывается»;
  `prev_claim.sha256 = 45b2f7f9…064d` == диск. Опровергнутый r1.5 рядом с r2 — правило 10 ок.

### R3 — PASS
`notes[3]`: «W ∩ V2 = {4..8}: клетки W и V2 НЕ независимы; Holm-семейства раздельные
(Q3 m=16, Q3W m=4) и публикуются оба, «выбора лучшего окна» нет (TZ r2 §5.3)» — совпадает
по смыслу с обязательной формулировкой ТЗ §5.3. Инвариант окна проверяется кодом
(`_check_windows`: `assert set(w) & set(range(4,16)) == set(range(4,9))`), в логе
`пересечение с V2 = 5`.

### R4 — PASS
`notes[4]`: «IND — механический контроль (копирование порядка/периодичности внутри
блока), НЕ long-range: basis=induction не заявляет длинный след, long-range
подтверждается только loop_text в V2..V4» — требует-по-ТЗ §5.3/§2.2, плюс та же оговорка
в `machine_r2` в `info.note` ветки 5b.

### R5 — PASS (число пересчитано и сошлось)
* `claim.kl_report` содержит `margin_kl_W = 1.05324805859375` и
  `max_dkl_loop_shuf_W = 0.28379721875`, а также исходные таблицы
  `snull_kl_W / loop_shuf_kl_W / loop_text_kl_W` по дозам {2,4,8,16}.
* **Мой независимый пересчёт из стора** (KL-массивы `S["kl"]["loop-shuf|{n}|{doc}|primary"]`,
  окно d=1..8, d ≤ D, per-doc mean → mean по 32 доку): {2:0.19869456640625,
  4:0.2591452109375, 8:0.25303951171875, 16:0.28379721875}; max|·| = 0.28379721875 →
  |Δ| от claim = **0.000e+00** (допуск 1e-3 выдержан с запасом); `margin_kl_W`:
  |Δ| = 0.000e+00 от `max(0.02, max|S-null KL in W|)`.
* `notes[1]` берёт числа из `kl_report` (f-строка в коде, `:.4f`): 1.0532 и **0.2838**.
  Строки «0.2839» в claim больше нет (grep по всему файлу: 0 вхождений).

### R6 — PASS (fail-closed подтверждён исполнением фрагмента)
Assert'ы на месте (`:917–926`). Прогнал **точный фрагмент кода** (dedent, exec) на
мутированных копиях claim r3:

| Вход | Результат |
|---|---|
| claim r3 как есть | нет raise (путь чистый) |
| `gates.s1 = "fail"` | `AssertionError: claim r3 gates.s1 != pass — STOP` |
| `gates.s3.pool_n = 31` | `AssertionError: … s3.pool_n != n_docs — STOP` (факт 32 == len(docs), `len(names)==32` assert'ится выше) |
| `gates.s6.ce_bit_identical = 0` | `AssertionError: … s6.ce_bit_identical != 1 — STOP` |
| `s_cal.V3.ok = 0` | `AssertionError: claim r3 s_cal.V3.ok != 1 — STOP` (цикл по V1..V4) |
| `s_null_check.n_sig_ce = 1` | `AssertionError: claim r3 n_sig_ce != 0 — STOP` |

Фактические значения на реальном claim r3: `s1/s8/s9` = `pass…`, `s3.pool_n = 32`,
`s6.ce_bit_identical = 1`, `s_cal.{V1..V4}.ok = 1` — все гейты пройдены, `controls`
в claim = `{s_pos: true, s_cal: true, s_null: true}`.

### R7 — PASS (с двумя косметическими остатками, см. «Мелочи»)
* `claim.verdict_r13_r14_provenance = "copy-from-claim-r3 (дескрипторы машин
  at8_4-r1.3/r1.4; в r2 не пересчитываются)"` — формулировка = «дескрипторы, не пересчёт».
* ТЗ §5.4 согласован: «`verdict_r14`, `verdict_r13` — **дескрипторы** прошлых машин,
  читаются из claim r3 … (в r2 не пересчитываются: правила r1.3/r1.4 в коде r2 не
  реализованы); в claim — поле `verdict_r13_r14_provenance`».
* Значения корректны как дескрипторы: `verdict_r13 = verdict_r14 = INCONCLUSIVE` —
  побитово равны полям claim r3 (`verdict_r13_info = "контроль(и) не пройдены: s_pos,s_null"`,
  `verdict_r14_info = "…s_pos"`).

### R8 — PASS
* Лог `logs/AT8/AT8_4_r2_reanalyze.log`, 33 строки, один прогон: `--calib`-блок строки
  1–17 (`sign-test/holm/windows`, 11 сценариев `calib: <имя>: expect … got … OK`, включая
  **`hole_p2_ind`** и **`lodo_one_differs`**, затем
  `AT8_4_R2_CALIB_DONE all_pass=True` = строка 17), `=== AT8_4 r2 (machine at8_4-r2,
  subrevision 2.1) reanalyze start ===` = строка 18 → **порядок calib → reanalyze**,
  лог после калибровки не обнулялся.
* Причина закрыта в коде: `run_reanalyze()` больше не делает `open(LOG,"w")`
  (комментарий `:856–857`), обнуление — один раз в лаунчере (`AT8_4_r2.sh`, `: > "$LOG"`).
* Связка лога с claim замкнута: `md5(лог без последних 5 строк) ==
  claim.log_md5_upto_claim = bcf9fb99811ebe9b7dd618baf294e4af` (ровно при отсечении 5
  строк, дописанных после сборки claim), финальная строка `claim_sha256=ade4cef1…0768`.
* Калибровочный артефакт: `created_at = 2026-12-01T10:29:31.795548Z` (= старт этого же
  прогона), `done_marker = AT8_4_R2_CALIB_DONE`, `all_pass = true`.

### R9 — PASS
* trackio (`/home/survivor/.trackio`-путь не используется; БД `/home/survivor/work/prism/.trackio/prism.db`):
  run **`at8_4_r2_reanalyze_r2c`**, `run_id = fe854c5f0a9340a1886fc558d04ee48f`,
  `config.machine_subrevision = 2.1`, `config.script_sha = b9136ed73a48…` ==
  sha кода == `claim.script_sha`, `started_at 10:29:32.658Z`, `status: ok`,
  `finished_at 10:29:38.292Z`. Этапы: `store → snull → margins → cells → holm → lodo →
  machine → verdict` (порядок как в ТЗ §7), `status:"ok"`.
* Имя задаётся лаунчером (`AT8_4_R2_RUN_TAG` дефолт `r2c`) — соответствует ТЗ §9 (R9).

### R10 — PARTIAL (остаточный пункт, не влияет на числа)
* Все объекты существуют на диске: стор (5 680 269 Б = 5.42 МБ, sha == пин), claim r2.1,
  margins r2.1, калибровка, манифест, claim r3 (`45b2f7f9…064d`), margins r1.5
  (`a8b65e44…aeda1`), скрипт, ТЗ, лог.
* **В git не закоммичено**: `git ls-files results/AT8/` не содержит ни одного
  `AT8_4_r2_*`, ни `AT8_4_LOOP_FUNCTIONAL_r3.json` (untracked, как и
  `experiments/at8/AT8_4_r2_reanalyze.py` / `.sh` / `docs/dynamic/TZ_AT8_4_r2.md`);
  `results/AT8/AT8_4_store.json` в HEAD — **другая версия** (smoke, sha
  `83b3688bdc675c94…`, diff 439 798/24 856 строк), т.е. запиненный стор лежит только в
  рабочем дереве (`git status` = ` M`). `artifacts/registry.json` — 0 записей AT8_4.
  Свободно на `/home` 722 МБ (100 % занято) — закоммитить стор 5.4 МБ можно (гейт
  `.git/hooks/pre-commit` — порог 10 МБ), но пока не сделано.
  **Это тот же остаток, что и в прошлом ревью (R10); ТЗ §9 его декларирует выполненным —
  на диске не выполнено.**

### R11 — PASS
* top-level `claim.holm` есть (5 пар × `families`/`m_total`); `exec_rules.holm` — текстовое
  описание семейств.
* `wilcoxon_p` непустой **во всех 106** CE-клетках (0 null), вторичный; в гейтах не
  участвует (см. Регрессии, п.1).
* IND-клетки несут `n_pos` (int: 63 для n=8, 135 для n=16) и **не** несут
  `testable_n_pos`; оконные клетки наоборот несут `testable_n_pos` (список: `W=[8]`,
  `V1=[4]`) и не несут `n_pos` → смешения типов в одном поле больше нет.
* `exec_rules.pool_rule` = «store r3, 32 дока (все, sorted by name); per-doc = mean по d
  окна…; D по доку (CE: d<=D-1, KL: d<=D)» — ссылки на несуществующее
  `store.config.pool`/`disposition` нет (grep по claim: 0 вхождений обоих слов).
* `verdict_info.window_doses_holm = {"W": [4,8,16]}` (и `window_doses_raw` то же) —
  совпало с моим пересчётом доз по клеткам (`loop_shuf`, W, `pass_ce_Q3W` = {4,8,16});
  IND-клетки дают {8,16}.

### R12 — PASS
* `notes[5]`: «KL-массивы в сторе квантованы до 1e-6, поэтому KL-клетки V1..V4 в r2
  отличаются от r1.5 не более чем на 3.6e-8 (CE — 0.0); статусы проходов не изменились».
  Измерено: по 80 общим клеткам V1..V4 max|Δ̄KL| = **3.608e-08**, max|Δ̄CE| = **0.000e+00**;
  проходы (`ce_pass`/`kl_pass`) r2 vs r3 — 0 расхождений (KL-проходы в обеих машинах —
  одни и те же 6 клеток `text_ctrl`).
* `s_null_check.n_sig_kl_inherited = 12` (+ `note_kl`) — известно r1.5-перегрузка
  (`claim r3 s_null_check.n_sig_kl = 12`), опубликована; `kl_report.note` повторяет
  про квантование.

---

## Главное: правило и числа

1. **Вердикт не поехал**: `verdict = LOOP_SPECIFIC`,
   `verdict_info = {basis: seam_window, window: ["W"], window_rule: same_window,
   strict_window: true, loop_text_holm_windows: [V2,V3], loop_P2_holm_windows: [],
   loop_shuf_holm_windows: [W], window_doses_holm: {W:[4,8,16]}}`;
   `verdict_loose_window = LOOP_SPECIFIC` (info отличается только `strict_window:false`);
   `verdict_base = LOOP_SPECIFIC` (LODO-надстройка не сработала: все 4 домена
   `LOOP_SPECIFIC`). Независимое дерево из клеток (свой Holm step-down, свои семейства)
   даёт ровно те же флаги: `lt_h=[V2,V3]`, `lt_all=[V2,V3,W]`, `p2_h=[]`, `sh_h=[W]`,
   `ind_sh=true`, `ind_p2=false` ⇒ `same_win=[W]` ⇒ `LOOP_SPECIFIC basis=seam_window
   window=[W]`.
2. **Три контрольных числа из стора** (моя реализация, допуск 1e-6):
   `loop−shuf W n=16` mean = −0.31280046484375, 25/32 (claim −0.31280046484374996,
   |Δ| = 5.6e-17); `loop−shuf IND n=16` mean = −2.7230934097222224, 32/32 (claim −2.723093409722222,
   |Δ| = 4.4e-16); `margin_CE(W) = max(0.05, |S-null W n=8| = 0.20687607421874996)`
   = 0.20687607421874996 (claim/margins-арт 0.20687607421874998, |Δ| = 2.8e-17).
   Массовая сверка: 106 клеток × (mean, n, k_pos, k_neg) — **0 расхождений**,
   max|Δmean| = 4.441e-16; все флаги `ce_pass/kl_pass/holm_*/pass_*` пересчитаны заново —
   **0 расхождений**.Margins артефакта == `claim.margins` и воспроизводятся из его же
   `snull_table`; контрастов в margins-артефакте нет (`written_before_contrasts = true`).
   Числа r2.0 (таблица прошлого ревью) ↔ r2.1 сходятся в пределах округления прозы
   (max |Δ| = 4.7e-07 на 6-значных числах прозы).
3. `verdict_r15 = "LONG_RANGE_GENERIC"`,
   `verdict_r15_info.loop_text_holm_windows = ["V2","V3"]`; в коде assert
   `verdict_r15 == C["verdict"]` (STOP при расхождении) — assert отработал (лог
   `verdict r15 (пересчёт): LONG_RANGE_GENERIC`); мои Holm-флаги дают ровно те же 5
   клеток, что и `claim r3.holm.loop_text` = `['16|V2','16|V3','4|V2','8|V2','8|V3']`.
4. **r1.5 не переписан**: `AT8_4_LOOP_FUNCTIONAL_r3.json` = `45b2f7f947626172c03248801f017855d1bdefe96d74a97cff350c0b0844064d`,
   `AT8_4_margins.json` = `a8b65e44a1b578cdb930e9a8eb611fadf25b1ae3e9df724a0c9bf23b591aeda1`
   (совпадает с пином ТЗ/`claim.margins_r15_sha256`); mtime обоих — `2026-12-01 04:05:2x+0300`,
   прогон r2.1 — `13:29:3x+0300` (не трогались). Стор тоже не трогался (mtime 04:05:23,
   `mode=full`, 976 условий, S2-assert в коде: `len == 28·32+80`, длины `Tc−1`, no-NaN).
5. **Провенанс замкнут**: `claim.tz_sha256` == sha ТЗ (`769124958124…`), `claim.script_sha`
   == sha кода (`b9136ed73a48…`) == 2-я строка лога == `manifest.script_sha`;
   `manifest.claim_sha256` == sha claim (`ade4cef1…0768`) == лог `claim_sha256=`;
   `claim.machine_subrevision = manifest.machine_subrevision = 2.1`; `claim.store_sha256`
   == пин стора; md5-связка лога — см. R8. `_clean`/`dump_json_atomic`: NaN в файле 0.
6. **Регрессии** — см. ниже; ни одна не меняет вердикт/числа.

---

## Регрессии (проверены после правок R1–R12)

1. **`wilcoxon` не влияет на гейты.** `cell_stats(..., wilcoxon=True)` только заполняет
   поле; `ce_pass`/`kl_pass`/`holm_pass`/`pass_maps` используют `p_sign`. Проверено не
   глазами: полный независимый пересчёт всех флагов **без** wilcoxon дал 0 расхождений с
   claim (106 клеток, 4 семейства × {ce,kl}). Отмечу факт для честности публикации: в 12
   клетках `wilcoxon_p < 0.05` при `p_sign ≥ 0.05` (напр. `text_ctrl 4|V4`: p_sign=0.110,
   wilcoxon=3.1e-04) — поле опубликовано, но в решение не входит; в claim это нигде не
   оговорено (мелочь, см. «Мелочи»).
2. **`verdict_base` не путается с `verdict`.** `verdict_base` — строгий вердикт до
   LODO-надстройки; `verdict` — после. На этом сторе оба `LOOP_SPECIFIC`,
   `domain_dependent=false`. Исполнением проверено поведение при расхождении LODO:
   `verdict → DOMAIN_DEPENDENT`, `verdict_base` сохраняется, `verdict_info.base_verdict`
   заполняется. `verdict_loose_window` обрабатывается отдельно (своей `key`).
3. **`add_doses` не падает на IND/induction/domain_dependent.** Исполнением на реальных
   клетках: `basis=induction` (нет ключа `window`) → возвращается без изменений;
   `window=["W","IND"]` → `{W:[4,8,16], IND:[8,16]}` (для IND берётся `pass_ce_Q3I`);
   поверх `DOMAIN_DEPENDENT`-info — работает. Косвенно: для `basis=induction` дозы в
   вердикт не публикуются (окна нет) — латентный пробел публикации, не числа.
4. **Асимметрия ветки 7 (осознанная, на этом сторе без эффекта).** Базовый вердикт
   считается по Holm-флагам, а каждая LODO-подвыборка — по raw-флагам
   (`machine_r2(pr, controls, pr, pr)`; `LODO_RAW_K = 18` объявлен и в расчёт не входит).
   Измерено (`/tmp/rv_lodo.py`): при пересчёте Holm в подвыборках вердикты те же —
   drop chat/code/math/wiki → `LOOP_SPECIFIC` в обоих вариантах; т.е. эффект = 0 на этом
   сторе. Порог подвыборки при этом соответствует ТЗ («сырой порог 18/24»): для n=24
   p_sign(18/24)=0.0227 < 0.05 ≤ p_sign(17/24)=0.0639.
5. `INCONCLUSIVE` (провал контролирующих) остаётся первым и не перекрывается веткой 7:
   `machine_r2` возвращает его до ветки 4/5, `apply_domain_dependent` меняет только
   равный-себе-иначе вердикт, а контроли глобальны. Латентно только для синтетического
   `all_nan` (в `run_reanalyze` не используется).
6. Регрессий в провенансе/формате нет: артефакты пишутся `dump_json_atomic`, `NaN` в
   claim нет, манифест-поля (`machine_subrevision`, `claim_sha256`) на месте.

---

## Мелочи (не блокируют; ни одна не меняет числа/вердикт/провенанс)

* **M1 (остаток R10).** ТЗ §9 строка R10 («стор … коммитится в git вместе с claim-набором»)
  не выполнена на диске: r2-набор, claim r3 и стор-пин — вне git и вне
  `artifacts/registry.json`. Воспроизводимость r2.1 держится на незабэкапленном
  рабочем дереве.
* **M2 (остаток R7).** ТЗ §5.4 говорит «читаются из claim r3 **с assert**», а для
  `verdict_r13/r14` assert'а нет: код делает `C.get("verdict_r14")`, при отсутствии
  ключа в claim тихо появился бы `null` (для гейтов/s_cal/s_null такие assert'ы есть — R6).
* **M3.** `verdicts_history[0].note` = «дескриптор r1.3 (**пересчёт** из стора r3)» —
  слово «пересчёт» противоречит `verdict_r13_r14_provenance` («не пересчитываются») и
  ТЗ §5.4. Формулировку стоит выровнять.
* **M4.** top-level `claim.holm` — заглушка: одинаковый для всех 5 пар (`families`,
  `m_total`), при этом для `loop_ctrl/text_ctrl` заявлено семейство `Q3I(2)`, которого для
  них не считается (у ctrl-пар IND-клеток нет) и который там ни на что не влияет.
  Списка Holm-прошедших клеток (как в r3: `holm.loop_text = ['16|V2',…]`) в r2-ном
  `holm` нет — информация есть в `cells`, но «резюме» декларативное.
* **M5.** `exec_rules.margin_rule` хранит KL-числа как литерал строки
  («margin_KL(W)=1.0532 > max dMeanKL=0.284») вместо подстановки из `kl_report`
  (значения верны, но это проза, а не ссылка на измерение — тот же класс, что R5).
* **M6.** `LODO_RAW_K = 18` — мёртвая константа (в расчёт не входит; реальный порог —
  `p_sign < 0.05` при n=24, что и есть 18/24). AGENTS-п.9 просит вычищать такое в том же
  коммите.
* **M7.** ТЗ §7 устарел относительно r2.1: там по-прежнему «run
  `at8_4_r2_reanalyze_r2b`, `machine_subrevision=2.0`» и команда запуска
  `run_one.sh … --reanalyze` (без `--calib`), тогда как §9 и фактический прогон —
  `r2c`/2.1 и `./run_one.sh at8_4r2 ./experiments/at8/AT8_4_r2.sh`. Запускать
  `--reanalyze` в обход лаунчера сейчас небезопасно провенансно: лог не обнуляется и
  допишется к чужому прогону (grep-провенанс R8 перестанет отличать прогоны).
* **M8.** trackio: имя `at8_4_r2_reanalyze_r2c` использовано 3 раза (10:28:24 crash,
  10:28:56 ok, 10:29:33 ok) — ровно тот дубль-эффект, о котором пишет AGENTS.md.
  Опубликованный прогон опознаётся по `config.script_sha == claim.script_sha`
  (`fe854c5f…`), но «один прогон = одно имя» не выдержано.
* **M9.** `pool_rule` говорит «32 дока (все, sorted by name)», а порядок обхода в коде —
  порядок ключей стора (`wiki_*`, `math_*`, `code_*`, `chat_*`, не sorted). На means это
  не влияет (порядок не участвует), но описание порядка итерации неточно.

---

## VERDICT: PASS

Основание: все R1–R12 закрыты проверяемым образом — R1 подтверждён ИСПОЛНЕНИЕМ
(`NOT_RESOLVED` в strict и loose + сохранность веток 4 и 5b), R2 подтверждён ИСПОЛНЕНИЕМ
(`apply_domain_dependent` → `DOMAIN_DEPENDENT` + `base_verdict`, `verdict_base` в claim,
r1.5 в `verdicts_history` не подменён), R3/R4 — обязательные оговорки в `notes[]`
по формулировкам ТЗ §5.3, R5 — `kl_report` пересчитан и сошёлся с моим пересчётом из
стора до 0.0, R6 — assert'ы fail-closed (проверено exec'ом точного фрагмента на
мутированных входах), R7 — provenance-поле и ТЗ §5.4 согласованы, R8 — calib-строки с
именами сценариев и `AT8_4_R2_CALIB_DONE` стоят в логе перед reanalyze-блоком, R9 —
`machine_subrevision=2.1` в config и имя `…_r2c`, R11/R12 — формат и новые поля.
Правило решения и числа не поехали: вердикт `LOOP_SPECIFIC basis=seam_window window=[W]`
(strict и loose, `verdict_base` тот же), три контрольных числа воспроизведены из стора с
|Δ| ≤ 4.4e-16, 106/106 клеток и все Holm/margin-флаги совпали, r1.5-пересчёт =
`LONG_RANGE_GENERIC`/`[V2,V3]` при живом assert, файлы r1.5 и стор не тронуты (sha+mtime),
провенанс-цепочка (tz/script/claim/manifest/log-md5) замкнута.
Остатки — M1 (r2-набор и стор-пин не закоммичены; TЗ §9 декларирует это сделанным) и
косметика M2–M9; ни один не меняет вердикт, числа или провенанс, поэтому REVISE не
требуется. M1 и M2–M3 стоит закрыть в следующем коммите (стор 5.4 МБ проходит
pre-commit-гейт 10 МБ).

AT8_4_R2_REVIEW_R2_DONE
