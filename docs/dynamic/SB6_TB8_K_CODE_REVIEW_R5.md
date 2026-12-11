VERDICT: GO
(sha: sb6_tb8_alloc_k.py 8c7dbbe26446, kaggle_tb8.sh d4e1be4d9515, test 022a83075cb8;
дерево по объектам чистое, HEAD=73fb1f9, правки круга 4 = 8988e40. Мера: реальный
gate_provenance.check_artifacts + _walk_provenance по трём формам дампа, отрицательный
контроль, оба запуска тестов. Чужие 7 P4_SHA_UNBOUND и G7 failures=10/21 были на HEAD
до правок — вклада порта ноль.)

Q1. ДА. local_source-узел со своим script — в одном источнике на все три дампа (:110-111
_provenance) и в штатном obj (:659); store_sha256 рядом с "path" (:666, :61). Перебор
_walk_provenance по трём формам даёт ровно 5 sha-ключей: meta.script_sha (script = свой,
sb6_tb8_alloc_k.py) во всех трёх; в штатном ещё meta.store_sha256 (в узле есть path ⇒
гейт идёт в data-ветку :269-278, data_sha_checked+1, фейла нет) и
meta.local_source.script_sha (script = experiments/e16/sb6_tb8_alloc.py, sha 67655bd50f
= фактический sha файла по диску ⇒ привязка верна). Sha-ключа, привязанного к ЧУЖОМУ
script, не осталось; check_artifacts по трём репликам: наших фейлов 0.

Q2. ДА. readlink -f → SELF (:11) + exec "$SELF" wait (:51): живой вызов из /tmp по
абсолютному пути напечатал абсолютный путь, RC=127 недостижим; очистка _partial/_crash
в ветке HARVEST_OK (:96-98), после cp и до echo; download в verify под timeout 900
(:104), прочие внешние вызовы уже были под timeout (:18, :76). Успех у wait ровно один:
явного `exit 0` в файле нет (единственное вхождение — комментарий :93), все провалы —
exit 1 или exit 3 по дедлайну; rm -f между cp и echo всегда 0 и семантику не меняет.

Q3. ДА. E7 (:103-136) пишет три формы в results/E16s/ (реальный crash из dump_failure,
partial = PART["meta"]=_provenance() как :508, final-реплика из констант порта) и зовёт
НАСТОЯЩИЙ gp.check_artifacts(str(REPO)); отбор своих — по "_test_gatecheck_" в rel-пути
фейла (значит по любому типу фейла этого файла), удаление — в finally (:133-135),
leftovers после прогона ноль. Мощность проверена отрицательным контролем: прежняя
плоская форма (local_script_sha + store_sha256 без path) даёт ровно 2
P4_NESTED_SHA_NOT_RECONSTRUCTIBLE ⇒ тест ловит регрессию, а не проходит вечно. Оба
запуска зелёные: тест RC=0 (fail=0; E7 checked=29, наших-фейлов=0, data_sha_checked=3),
gate_tb8_arith RC=0 (PASS, 25 гейтов OK).

Q4. GO: оба требования Q4 круга 4 закрыты и замерены на настоящем гейте, три NIT
закрыты, wait/verify закрыты, числа не тронуты, обе проверки зелёные, дерево чистое ⇒
пуш-гейт :22-24 проходит, а та же правка после прогона стоила бы новой ревизии машины
и 9 ч GPU (прав.10).

Новые NIT (не блокееры): path — абсолютный домашний /data/..., поэтому сверка sha стора
живёт только дома (off-box — молчаливый data_absent+1, успех ветки не печатается);
exec "$SELF" wait берёт исполняемую на момент exec версию, а self_sha читается в
рантайме ⇒ правка mid-flight смешивает ревизии.

Слепые зоны (только после пуша): побайтовость kernel.py на Kaggle (иначе P2_SHA_NOT_
RECONSTRUCTIBLE вместо P4), статус сессии при rc=2, реальные стены T4.

TB8_K_CODE_REVIEW5_DONE
