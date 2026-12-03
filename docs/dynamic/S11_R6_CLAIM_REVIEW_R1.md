# S11 r6 — ревью claim против артефакта (R1, только проверка, без пересчёта)

Проверено в `/home/survivor/work/prism`:

```
$ sha256sum docs/dynamic/S11_R6_CLAIM.md docs/TZ_S11_R6_IMPCLOSE.md \
    results/local_probe/s11_v3_probe_r6.json \
    results/local_probe/s11_v3_probe_r6.json.reanalyze.json \
    docs/dynamic/S11_R6_EXEC_NOTES.md experiments/_audit_checks/s11_v3_probe_r6.py
4f7466380a2e63fd77bd75197012fdb45e7a4528c2e80879a428fa76fbd2dc19  docs/dynamic/S11_R6_CLAIM.md
b2cbec62015cab5bb1b787fb648fdfd79aa9382876661b47fcc0126ff2457460  docs/TZ_S11_R6_IMPCLOSE.md
9758d2d1126c3524a73d4d688805bd59f8106f7c1b900912ebba5a00c01ed765  results/local_probe/s11_v3_probe_r6.json
a1d10a44745d8141c93ae76ac9107e98dd66774ffd0db9b6608b3249b8001eb0  results/local_probe/s11_v3_probe_r6.json.reanalyze.json
1c2f7cf0fe175fa1ed812eec5a4b07b2b77d77fe765f6e6b932dfdc95a105657  docs/dynamic/S11_R6_EXEC_NOTES.md
69548278db66ef6d2887003040a88af5e09cb87e9667b50c6f93cc8eb4acee02  experiments/_audit_checks/s11_v3_probe_r6.py
```

Все шесть sha совпали с указанными в задании (`4f746638…`, `b2cbec62…`, `9758d2d1…`, `a1d10a44…`,
`1c2f7cf0…`, `69548278…`) — STOP не объявлен. Код читался только через `grep -n`
(`def verdict|k_min|FLOOR|stability|lodo|rule_text|next_step`, плюс `cap/PAIRS_MAX` для проверки
заявленного в claim cap'а). Прогонов не запускалось, ТЗ/код не правились.

## Проверки

### 1. Числа claim = числа артефакта — MAJOR

Совпало всё вердиктное и числовое: `closure/q_d/q_a/reason_d/reason_a/s9_mandatory`
(`S11_R6_CLAIM.md:3-4` ↔ `verdict.*`: `NOT_DECIDABLE_Q_A_UNTESTABLE` / `UNKNOWN`+`POWER_SUPPORT` /
`NO_CARRIER`+`BAND_EMPTY` / `true`); поддержки 22 пары / 10 док / `support_ok=false`
(`S11_R6_CLAIM.md:29` ↔ `selection.support.q_d.n_pairs=22, n_docs=10`), `narrow_precheck.n_docs_ratio_gt=14`
(`:29,13`), Q_A `n_docs_both_terciles=7` при `threshold_docs=8` (`:30`), гейты `G6_1 n_anchor=20,
max_abs_diff=0.0`, `G6_2 n=96, 0.0`, `G6_3 384/384, n_mismatch=0` (`:31`), `meta.n_forwards=332 =
16+16+50·6` (`:23`), `FLOOR_D 0.2 / FLOOR_R 0.05`, `k_min(6..16)=6,7,8,8,9,10,10,11,12,12,13`
(`:16-17` ↔ `meta.floor_d/floor_r/k_min_table`), `SEED_BOOT=20261203` (`:21` ↔ `meta.SEED_BOOT`).

**MAJOR (единственный):** `S11_R6_CLAIM.md:14` — «Q_A … **cap 2 пары/док**». Правило машины —
`PAIRS_MAX_A = 4` (`experiments/_audit_checks/s11_v3_probe_r6.py:85`, §3.2 п.5), и тот же пункт claim
в строке 15 пишет «cap 4 пары/док» — claim противоречит себе и ТЗ. На вердикт не влияет
(в `selection.pairs` ноль отбраковок `cap_4_pairs`, максимум 1 принятая пара на доку), но
самозаявление правил обязано быть верным: удалить «cap 2 пары/док» из строки 14.
**MINOR (формулировка):** `:19` «нет измерений вопросов» зеркалит `label` артефакта и строку лога
(`logs/S11/s11_v3_probe_r6.log`, «support не пройден… измерений этого вопроса нет»), но в
`measure.positions` 50 записей, из них 34 вопросные Q_D-позиции с посчитанным `R` (16 — ANCHOR;
`log:44` «P=50 позиций (вкл. ANCHOR 16)»). Корректно: «позиции Q_D измерены, контраст не строился,
т.к. support не пройден (`pairs → []`)»; арифметика `:23` при этом верна.

### 2. Применение правила статусов (§2.3/§2.4) — OK

`q_d = UNKNOWN(POWER_SUPPORT)`: S1a — `n_pairs 22 < 24` (при `n_docs 10 ≥ 10`) ⇒ отказ; S1b —
структурный отказ НЕ сработал: `n_docs_ratio_gt 6 < threshold_docs 10` (`selection.support.q_d`) ⇒
по §2.4 п.3 «Иначе — `UNKNOWN(POWER, SUPPORT)`» ровно этот статус. `NO`/`SUB_FLOOR`/`YES`
арифметически неприменимы: `contrasts.Q_D.ci_t = null`, `pairs_used = 0`, `n_used = 0` (ДИ нет ⇒
нет и «ДИ целиком в (−0.2, 0.2)»). `q_a = NO_CARRIER(BAND_EMPTY)`: S1a — `3 < 24` пары и `3 < 10` док;
S1b — `n_docs_both_terciles 7 < threshold_docs 8` ⇒ `no_carrier.triggered = true` ✓.
Priority (`INSTRUMENT_DEFECT > NO_CARRIER > YES/YES_NEG > NO/SUB_FLOOR > UNKNOWN`) не нарушен:
гейты S0 `G6_1…G6_9 ok=true`. Closure: `NO_CARRIER` разбирается до таблицы, его ось подставляется как
`UNKNOWN` ⇒ `UNKNOWN × UNKNOWN = NOT_DECIDABLE` + суффикс `_Q_A_UNTESTABLE`
(`s11_v3_probe_r6.py:461-474`) ⇒ `NOT_DECIDABLE_Q_A_UNTESTABLE` ✓; `s9_mandatory=true` ✓ (§2.4/§9).

### 3. `stability` (S4/LODO) — атрибут, не статус — OK

`verdict.stability.detail_{d,a}`: `n_runs = 0`, `runs = []`, `value = null`,
`label = "N/A (измерений вопроса нет)"` — LODO не считался (оба вопроса), т.е. 0 из 16 пересчётов;
порог в правиле — `n_sign < k_min(16) = 13`, и это же число выводится из того же артефакта:
`meta.k_min_table["16"] = 13`, а `lodo_stability` берёт `k_min_of(n_runs)` при `n_runs = 16`
(`s11_v3_probe_r6.py:446`) ⇒ 13 ✓ (совпадает с A-3/`deviations D-4`). Статус LODO не меняет:
`apply_lodo` возвращает `(status, reason)` без изменений при `value != "SIGN_UNSTABLE"`
(`:389-390`), а в артефакте `status_raw == status` и `reason_raw == reason` для обоих вопросов ⇒
нигде вердикт не отбрасывается; в closure нет суффиксов `_UNSTABLE`/`_PARTIAL_LODO`
(`:469-473`) — суффиксы добавлялись бы поверх метки, не заменяя её ✓.

### 4. Провенанс — OK (с MINOR: claim не публикует tz_sha)

`meta.script_sha256 = 69548278db66ef6d…acee02` = sha файла на диске ✓ (и `log:1` «sha16=69548278db66ef6d»);
`meta.tz_sha256 = b2cbec62015cab5b…57460` = sha ТЗ на диске ✓ (ТЗ v2.1, §2.3/§2.4/§3.2 фиксируют
A-2/A-3/A-6/A-7 — все четыре значения в артефакте: `SEED_BOOT=20261203`, `k_min(16)=13`, G6-10 вне S0
(`gates.G6_10` + `rule_text`), `selection.seed_pair_order.Q_A = SEED+doc*7919+202`);
`meta.pool_sha256 = 251ea70a8c6925a2…` = sha `data/calib_pins/wiki___…_n16…json` ✓ (claim:8 цитирует
тот же префикс); `store_16s ca671981…`, `zoo d99e2c16…` ✓. `log_path`
(`logs/S11/s11_v3_probe_r6.log`, 11 895 B, sha `043cf1a5…`) и `report_path`
(`docs/dynamic/S11_R6_REPORT.md`, 10 941 B, sha `c6abc0d3…`) существуют, ненулевые ✓.
Ссылка claim:45 проверена: `results/local_probe/s11_v3_probe_r6_attempt1.json` =
`ebb7aa2507e76b4b…` ✓ (совпало с цитатой). **MINOR:** claim не приводит `tz_sha256` (артефакт приводит:
`b2cbec62…`), а `S11_R6_EXEC_NOTES.md:11` цитирует устаревший sha ТЗ `32da7e09…` — это версия ТЗ из
git HEAD `361665c`, до правок v2.1 (оба прогона, attempt-1 и финал, ссылаются уже на `b2cbec62`);
расхождение объяснимо, но в claim стоит дописать `tz_sha256`.

### 5. Disk-only реанализ — OK

`.reanalyze.json` (`source = … --reanalyze`, `artifact_sha256 = 9758d2d1126c3524…` = sha артефакта на
диске): `verdict` **побайтово равен** `verdict` артефакта (сравнение JSON с sort_keys → true),
`contrasts.Q_D`/`Q_A` идентичны по всем ключам артефакта (включая `status/reason/label/support_state`,
все `null`-поля). `gates_reanalyze.G6_8: ok=true, max_abs_diff=0.0, tol=1e-12, closure_identical=true`
(оба closure — `NOT_DECIDABLE_Q_A_UNTESTABLE`), `G6_7.report_exists=true, hits=[]`.
`verdict_history` нет ни в реанализе, ни в артефакте — и он не требуется: вердикт attempt-1
(`sha ebb7aa25…`, `script_sha 8bbf3ea4…`) идентичен финальному по блоку `verdict`, другой вердикт
никогда не публиковался ⇒ AGENTS п.10 (публикация обоих вердиктов) не наступила.

### 6. Чего в claim быть не должно — OK (с MINOR: лишний вариант next_step)

Ни одного «значимо»/p/механизма/«эффект есть»: claim:35 — «Значимых контрастов нет … объяснений не
формулируется»; Δ/ДИ/p/`mde_80` в claim не публикуется и в артефакте равны `null` (`contrasts.*`),
`sign_test_p = null`, `k_same = 0`. Запрещённых §5 подстрок в claim нет (проверка списка из ТЗ §5 по
`S11_R6_CLAIM.md`: `hits = []`), CJK-гейт чист (0 совпадений), слово «важность» не встречается.
Ссылки только на существующие файлы (артефакт, attempt-1, ТЗ, логи/отчёт, `ref-exp`).
История r5/r4/r2c не подмешана: в claim нет ни одного упоминания прежних ревизий и их вердиктов,
attempt-1 назван явно как та же машина с тем же вердиктом и своим sha.
**MINOR:** claim:38 добавляет в ветку Q_A («носителя нет») третий вариант «пул с T1-far кандидатами»,
которого нет ни в `verdict.next_step` артефакта, ни в ТЗ §9 для `NO_CARRIER(BAND_EMPTY)` (там только
(а) подсаженный далёкий токен / (б) RPE-модель; `n48` относится к ветке `UNKNOWN(POWER, SUPPORT)`) —
убрать или перенести в ветку Q_D.

## Вердикт

VERDICT: REVISE

Один MAJOR (строка 14 claim: «cap 2 пары/док» против `PAIRS_MAX_A = 4` и против собственной строки 15
того же claim) + три MINOR (нет `tz_sha256` в claim; «нет измерений вопросов» при 34 измеренных
Q_D-позициях; лишний вариант next_step у Q_A). Статусы, closure, провенанс и реанализ корректны.

S11_R6_CLAIM_REVIEW_R1_DONE
