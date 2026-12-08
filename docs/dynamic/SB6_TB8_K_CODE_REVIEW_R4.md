VERDICT: REVISE
(полное содержимое объектов, не diff; sha256 снят shell-ом: sb6_tb8_alloc_k.py
f5e80c15b887a7c0…, kaggle_tb8.sh 57c3201755e172da…; дерево по обоим путям чистое,
git=61f1f089. Все «найденные» ниже дефекты — ЗАМЕРЕНЫ на реальных функциях
tools/gate_provenance.py (check_artifacts/_fields/_walk_provenance/_reconstructible)
по репликам всех трёх дампов, а не по чтению; прогнан и tests/test_tb8_crash_dump.py — pass.)

Q1. НЕТ (закрыто частично). Закрыто: имена тройки канонические и ОДИН источник на все
три дампа — `_provenance()` (:97-110, `script`:SELF_PATH, `script_sha`:sha файла,
`git_commit`:GIT_COMMIT_MAIN) → crash (:116-119), partial (:511 `"meta": _provenance()`),
штатный (:652-658 `script_sha=self_sha`, `git_commit`). Имена ровно из гейта:
SHA_KEYS/COMMIT_KEYS = ("script_sha",…) / ("git_commit",…) (gate_provenance.py:52-54).
sha = sha ЭТОГО файла: :101-102 читается `__file__`; замер (реальный dump_failure с env):
script_sha == sha256(sb6_tb8_alloc_k.py) = f5e80c15b887, `git_commit` из TB8_BUILD_COMMIT =
61f1f0897df0 (пустой env → fallback HEAD, :59; при пуше env задан и есть fail-fast
assert :202-206), _fields() читает всё, _reconstructible → True и по диску, и по блобу.
НЕ закрыто: тот же гейт проверяет НЕ только тройку. `_walk_provenance` (gate_provenance.py:
144-176) берёт ЛЮБОЙ ключ с sha-подобным именем (SHA_KEY_RE = `(^|_)(sha256|sha|hash)$|…`)
со значением-64hex и проверяет его против `script` ТОГО ЖЕ узла (:275-286). В meta порта в
том же узле, что и `script`=SELF_PATH, лежат `local_script_sha` (:109, :657) и
`store_sha256` (:660) ⇒ замер check_artifacts по репликам даёт 5 новых P4_NESTED_SHA_NOT_
RECONSTRUCTIBLE: main (local_script_sha + store_sha256), _partial (local_script_sha),
_crash (meta.local_script_sha + partial.meta.local_script_sha). Это ровно тот класс, который
уже красит соседей: в текущем прогоне гейта видны `…#meta.store_sha256` у
exp124_sb6_tb7b_pilot_r1 / exp125_…_r3 / exp126_…_r1 (то есть «у соседей ключ git_commit
ровно git_commit» из круга 3 не отменяет, что store_sha256 в узле со script уже ломает G7).
Нюанс про «красноту»: гейт и так RC=1 на HEAD (10 artifact_failures + 21 trackio, allowlist
не покрывает) — поэтому краснота сама по себе ничего не доказывает; изолированный замер по
репликам TB8 показывает, что вклад порта = 5 штук, и все они устранимы. Fix (правки,
меняющие script_sha ⇒ ОБЯЗАТЕЛЬНО до пуша, прав.10): `local_script_sha` увести во вложенный
узел со своим `script` (`"local_source": {"script": LOCAL_SCRIPT, "script_sha": loc_sha}`),
`store_sha256` — в узел с `path` (тогда гейт идёт в data-ветку :266-273, а не в code-ветку).
Фиксированную форму я прогнал тем же check_artifacts: 0 fails, data_sha_checked=1.

Q2. ДА, все пять NIT закрыты и новых «exit 0 без артефакта» / вечного ожидания не появилось.
Построчно: cp-гейт `cp "$ARTF" results/E16s/ || { echo HARVEST_COPY_FAILED; exit 1; }` (:93);
`timeout 600 kaggle kernels output` (:75, ошибка → exit 1 :76-77); UNK-порог 10 (:69) с
обнулением на RUNNING/QUEUED/STARTING/PENDING (:62); частичные дампы перенесены ВНУТРЬ
ветки «маркера нет» (:78-84, выход exit 1 :83); `verify` — абсолютный `sha256sum "$STORE"`
(:105, OLDPWD больше нигде, кроме комментария :101) и assert непустоты обоих хэшей
(:106 VERIFY_HASH_EMPTY → exit 1), т.е. «два пустых → ложный MATCH» закрыт.
Перебор всех путей wait: цикл выходит только при TERM∈{COMPLETE,FAILED,CANCEL,ERROR,
OTHER:…} (break :63-69) либо по дедлайну exit 3 (:71); дедлайн проверяется каждую итерацию,
`status_of` под `timeout 120` (:17), `sleep 120` (:72) — вечного ожидания нет (и `set -e`
нет, поэтому `[ … ] &&` в конце тела цикл не рвёт). После break: harvest-ошибка → exit 1;
нет маркера → exit 1; нет ARTF → exit 1 (:86); CJK → exit 1 (:91); cp-ошибка → exit 1 (:93).
Единственный путь к exit 0 — после успешного cp (:93) + echo HARVEST_OK (:95), т.е. артефакт
уже лежит в results/E16s/. Пуш-ветка (`exec "$0" wait` :50) сама ничего не пишет и завершается
кодом wait.

Q3. ДА, числа машины не тронуты. Мера (не глаза): токенизированный дифф числовых строк
95b3d34 (круг 2) → HEAD: 248 → 250 строк, расхождений 6, все они — докстринг (упоминания
r15) и строки новых провенанс-хелперов (`timeout=20` в `_git`, `hashlib.sha256` в
`_provenance`, перенос `wall_total_s`). Константы гейта/машины совпадают побитово:
SEED=20261208 (:70), NBOOT=10_000 (:71), GATE_PT=1.82 (:73), Z_DEC/Z_DESC (:74),
Q_C_MULT=1.645 (:75), CHEAP_S=446.0 (:76), N_SHUF=20 (:81), GROUP=128, BUDGET_S=7ч (:83).
RNG-последовательности на месте и в том же порядке: `pt=default_rng(SEED)` (:365),
`rng=default_rng(SEED)` + `rng.permutation` в петле 20 перестановок (:380-383),
`SEED+500+j` для S0b (:409), `SEED+900` для S0d (:411), bootstrap `rb=default_rng(SEED)` +
один пул IDX (:562-563), MC-сиды 771/772 (:193, :552/:556). Метки/гейты/ярлыки: perm_keys
(:414), GATE-блок (:585-587), Парето/Q-C (:594-615) — без правок.
Особая точка подтверждена: `PART["meta"] = _provenance()` добавлен в `PART.update` (:506-511),
т.е. ПОСЛЕ C4 (`run_pass("C4greedy")` :503) и после всех меток; PART — пишущий приёмник,
его единственные читатели — `dump_failure` (:121-123) и веховый `dump_json` (:515); в
`perm_keys` (:414) и в D-проходы (:479-503) PART не входит; `_provenance()` не потребляет
RNG и ничего не мутирует (читает файл, env, time). `_git()` на импорте исполняется только при пустом
env, в прогоне env задан ⇒ рантайм-эффекта на числа нет.

Q4. NO-GO пуша — по одному пункту, тому же Q1 (цена правки сейчас = 0 прогонов; цена после
прогона = новая ревизия машины + перепуск 9 ч GPU, прав.10). Точный список:
  (1) experiments/e16/sb6_tb8_alloc_k.py:109 и :657 — `local_script_sha` лежит в ОДНОМ узле с
      `script`=SELF_PATH ⇒ гейт привязывает sha СОСЕДНЕГО файла к этому скрипту и печатает
      P4_NESTED_SHA_NOT_RECONSTRUCTIBLE (замер: 1×штатный, 1×_partial, 2×_crash). Вынести в
      отдельный узел со своим `script` (пример замера: `"local_source": {"script":
      LOCAL_SCRIPT, "script_sha": loc_sha}`) либо убрать из meta вовсе (env TB8_LOCAL_SHA всё
      равно проверяется assert'ом :204-206 и печатается в лог :211-213).
  (2) experiments/e16/sb6_tb8_alloc_k.py:660 — `store_sha256` в том же узле: добавить рядом
      `"path": "/data/e16s_sb2/sb2_store_b4.pt"` (гейт уйдёт в data-ветку :266-273 и реально
      сверит файл) — в замерах это даёт data_sha_checked=1, 0 fails; либо убрать ключ.
  После (1)+(2) — GO: оба P1 круга 2 закрыты,wait/verify закрыты, числа не тронуты, дерево по
  объектам чистое (пуш-гейт :22-24 пройден бы сейчас), провенанс-тройка восстановима.
  Альтернатива «зааловлистить» отклоняется осознанно: tools/gate_allowlist.txt по правилу
  только уменьшается, а правка — 2 строки без числового эффекта.

NIT:
- tools/kaggle_tb8.sh:50 `exec "$0" wait` хрупко при вызове относительным путём из другой
  директории (замер на минимале: cwd сменился на корень репо, exec → «No such file», RC=127).
  Надёжнее: в начале скрипта `SELF=$(readlink -f "$0")` и `exec "$SELF" wait`.
- tools/kaggle_tb8.sh:78-95: в штатной ветке (маркер есть) не вычищаются `_partial`/`_crash`,
  оставшиеся в results/E16s/ от ПРЕДЫДУЩЕГО неудачного wait той же ревизии — т.е. «не тащим
  серединный partial» выполнено для нового харвеста, но старый мусор переживает успех
  (grep по файлу: очистки нет). Добавить `rm -f results/E16s/exp128_sb6_tb8_alloc_r3k_{partial,crash}.json`
  в ветку HARVEST_OK.
- tools/kaggle_tb8.sh:99 — единственный сетевой вызов без `timeout` (`kaggle datasets download`
  в verify); не блокер (verify — ручной шаг), но домашняя конвенция теперь одна: timeout на
  всех внешних вызовах.
- tests/test_tb8_crash_dump.py E5 (:73-88) проверяет gate-читаемость только для crash-дампа и
  только верхним уровнем (SHA_KEYS/COMMIT_KEYS в meta) — класс P4 (вложенный sha, Q1) тестом
  не покрыт и вылез бы только после пуша. Тест на месте (прогнан: pass, TB8_CRASH_DUMP_DONE),
  но в следующий ре-ревизии стоит добавить вызов gate_provenance.check_artifacts по всем трём
  формам дампа — тогда правка ключей снова ловится до пуша, а не ревью-глазами.
- Косметика: `local_script_sha` в PART/`_provenance()` берётся из env (:109), а в штатном
  obj — из переменной `loc_sha` (:657); значения равны (assert :204), но источник один и тот
  же стоит сделать одним (loc_sha в разовом env-чтении), чтобы при правке не разъехались.

Слепые зоны этой проверки (не проверяемo без пуша): побайтовое сохранение kernel.py на Kaggle
(иначе script_sha не сойдётся с git-блобом — тогда P2_SHA_NOT_RECONSTRUCTIBLE вместо P4),
фактический статус сессии при rc=2 (FAILED vs COMPLETE) и реальные стены T4. На форму
разбора wait это не влияет: харвест идёт при любом терминальном статусе.

TB8_K_CODE_REVIEW4_DONE
