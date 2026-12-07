# SB6-R3CODE — внешнее ревью КОДА обвязки (гейт G7 + рекордер + две машины)

sha256 reviewed (16): dd7fac1b1f7f3fef gate_provenance.py · f56009cfd3ee7632 test_gates.py ·
ef7e3e29db2d76de sb6_track.py · 45299f301c3116c6 sb6_tb4_ci_band.py · 181c8884753155ee
sb6_channel_matrix.py (в промпте 1fc6a606…; правка 12:57, в ходе ревью стал c14e6f3d541e71db —
сноска у M7) · 2ba8af55d961280b test_sb6_channel_matrix.py (в промпте 8d327f7f…) ·
7ede6d94eb7d6e9e sb6_tb4 тесты · 3b06b8bd8649e363 test_sb6_track.py (в промпте нет; есть, проходит).

VERDICT: FAIL

## FATAL

**F1. G7 не проверяет sha кода, породившего числа.** `gate_provenance.py:53-66`: `_fields()` ищет
только верхний уровень + `meta|provenance|scope`; вложенные `*_sha` невидимы.
Доказательство: в копии `results/E16s/exp117_sb6_tb4_ci_band_r1.json`
`meta.data_machine.script_sha` (это `e16s_sb5.py` — он считает KLD) заменён на `"f"*64`, а
`inputs.boot_ci_cluster_sha` на `"e"*64` → `checked=1 artifact_failures=0 RC=0`
(`gate_provenance.py /tmp/r3c/g2 2000-01-01T00:00:00`).
Чем опасно: r5-ловушка «числа без хозяйки» открыта ровно для того кода, что важнее всего; зелёным
выходит sha 6-КБ обёртки TB4, которая цифр не производила. Чинить: P4 — каждый ключ `*_sha` обязан
восстановиться (диск/блоб), для `data_machine` ещё и свой `git_commit`.

**F2. `write_artifact` записывает НЕ проверенный sha.** `experiments/e16/sb6_track.py:97-100`:
проверяется аргумент `meta`, а пишется `obj["meta"] = {**meta, **obj["meta"]}` — приоритет у sha,
пришедшего внутри объекта. Доказательство: `T.write_artifact({"meta":{"script_sha":"a"*64,...}},
path, meta=валидный)` → исключения нет, в файле `aaaaaaaa…`, проверен был `cc421550…`.
Чем опасно: обещанное «несоответствие = исключение, а не тихий файл» не исполняется; скрипт,
скопировавший `meta` из старого артефакта (r5 делал ровно это), тихо пишет чужой отпечаток.
Чинить: проверять собранный `obj["meta"]` (или `{**obj["meta"], **meta}`) и после записи
перечитать файл и снова прогнать `check_reconstructible`.

**F3. Зелёность гейта зависит от часовой зоны машины.** `gate_provenance.py:92,144`:
`fromisoformat(epoch).timestamp()` — наивная строка ⇒ локальный TZ, а `created_at` — UTC.
На боевом репо: `TZ=UTC tools/gate_provenance.py .` →
`checked=0 legacy_exempt=881 RC=0`; `TZ=Europe/Moscow` (зона бокса) → `checked=8
trackio_checked=7 artifact_failures=2 trackio_failures=5 RC=1`; при явном `…+03:00` и TZ=UTC —
снова 8/7. Чем опасно: Kaggle/CI в UTC = G7 зелёный, потому что ничего не проверил. Чинить: epoch
в UTC/с offset, created_at → `astimezone(utc)`, RC=1 если `checked==0` при непустом `results/**`.

## MAJOR

**M1. Grandfathering по mtime, а не по факту создания** (`gate_provenance.py:99`).
`touch -d 1970 results/a.json` → `checked=0 legacy_exempt=1 RC=0` (проверено). И в обратную
сторону: `git checkout`/rsync/HF-download ставят mtime по месту ⇒ один и тот же артефакт то
проверяется, то нет, `legacy_exempt` невоспроизводим. Чинить: дата первого коммита, добавившего
путь (`git log --diff-filter=A --format=%ct -- <path>`), mtime — лишь фолбэк.

**M2. Молчаливые пропуски не считаются.** `gate_provenance.py:102` (`>max_mb`) и `:109`
(`not isinstance(obj, dict)`) — ни в `checked`, ни в `exempt`, ни в итоге. В репо 22 файла >8 МБ
(до 228 МБ: `results/AT0/store/f7cc011ef856a6dc.json`) без проверки; обход — padding до 9 МБ.
Чинить: `skipped_size=`/`skipped_nonrecord=` в итог + RC=1 без явного allowlist.

**M3. `git_commit` не верифицируется; «диск» whitewashит грязный прогон.** Достаточно 40 hex:
`git_commit="0"*40` (`git cat-file -t` → could not get object) + sha=диск → RC=0. Артефакт с
`script="/tmp/oneoff_sb6.py"` (код вне репо) → RC=0: «прогон из кода, которого нет в истории»
проходит как восстановимый. В бою: `results/E16s/sb5_ckpt_r6_281821abf1bac45f.json` несёт
`git_dirty_at_launch=True`, `script_sha=7ad4d81a…`, `git_commit=859b4c0`, а 7ad4d81a — блоб
**следующего** коммита 6222421 (`git show 6222421:experiments/e16/e16s_sb5.py | sha256sum`), и
гейт сейчас краснеет по P2 вместо того чтобы краснеть за dirty+sha-вне-коммита. Само поле
`git_dirty_at_launch` не читается нигде (grep → только запись и один assert). Чинить:
`git cat-file -e <commit>^{commit}`; sha≠blob(commit) ⇒ P2_DIRTY по флагу; `script` — только путь
внутри репо.

**M4. Вырожденный CI читается как «вердикт возможен».** `e16s_sb5.py:968-969` возвращает
`(0.0,0.0,0.0,0)` при `k<1`/`cuts[-1]==0`; `band_for_pair` делает из этого `se=0, mde80=0`, а
`min_k_for_effect` — вердикт. Доказательство (stub вместо SB):
`rows=[{'k':8,'k_used':0,'se':0.0,'mde80':0.0}]` → `min_k_for_effect=8` →
`possible_at_measured_scope=True`: пустой срез (все `doc_pos=0`) даёт «бесконечно точную» полосу.
Чинить: `mde80=None` при `k_used<k` или `se<=0` (None уже корректно пропускается), + `assert
k_used == k`.

**M5. `quantile_representable` посчитан и не потреблён; контроль не может упасть.**
`sb6_tb4_ci_band.py:128` берёт первую строку без проверки представимости: в боевом артефакте
**17** строк с «0 вне CI» при `boot_support` 10/35 (<40), и все 3 oracle-попадания — на k=3;
контроль «ловился там, где в реальности» в коде = `any(v is not None)` по 3 кривым × 9 k
(`:141-142`). Плюс `return 0` независимо от `control["ok"]` (`:150`): TB4 провален — RC=0.
Чинить: требовать `k ≥ MIN_K_RULE и quantile_representable`, «реальность» задать числом (r6:
k=32, ℓ=3/11/23), `return 0 if control["ok"] else 13`.

**M6. Асимметрия сравнения в TB4.** `:126 eff = TARGETS.get(arm, TARGETS["D_chord"])` приписывает
`null_rand`/`null_wrong` эффект chord (0.039), тогда как их ожидаемый эффект 0, и
`expected_effect_nat=0.039` у нуля читается как «нулевой контроль разрешим». Знак игнорируется:
`null_wrong` ℓ=23 = −0.0300 [−0.0366,−0.0234] («подстановка ХУЖЕ») попадает в
`first_k_with_ci_excluding_zero` как успех. Чинить: 0 для null + `first_k_ci_gt0`/`_lt0` раздельно.

**M7. Мёртвые guard'ы и параметры (правило 2).** `sb6_tb4_ci_band.py:131`
`bool(kmin is not None and kmin <= max(ks))`: `kmin` всегда ∈ rows ⊆ ks ⇒ вторая ветка не
выполняется никогда, «на измеренном скоупе» — видимость проверки. В матрице мёртвы `k_used`,
`n_pos`, `quantile_representable` (записаны, не прочитаны) и был мёртв `channel_pair(..., nboot=0)`
— хозяин удалил его в 13:11, посреди ревью (sha 181c8884→c14e6f3d). Чинить остальное: удалить или
начать потреблять.

## minor

**m1.** `se_from_ci`=(hi−lo)/(2·1.96) верит в симметричный CI, cluster-percentile скошен (ℓ=3 chord
k=4 — 0.0435/0.0587, ℓ=23 k=4 — 0.0119/0.0207): назвать `mde80_from_width` + `shortcut:`.
**m2.** `sb6_channel_matrix.py:136` пишет обычным `open(...,"w")` мимо `dump_json_atomic`/
`write_artifact`, `meta` не проходит `check_reconstructible` (правило 4); вызовов нет — `grep -rn
build_matrix --include=*.py` вне файла и его теста пуст ⇒ §9 ещё ни разу не шёл по боевым числам.
**m3.** `zscale`+CCC не инвариантны к масштабу: один и тот же Δ при `se×3` → `ccc=0.576`,
`|BA|=20.19` → «CORRELATED_NOT_DUP»; CCC≥0.90 живёт лишь при отношении SE∈[0.627,1.596]
(2r/(1+r²)≥0.90), а `|BA|<1.0 z` меряет разницу SE, не согласие. В тестах у всех `se=0.01`.
**m4.** `classify(40, rho_s=0.5, ccc=0.95, ba=1.2)` → «INDEPENDENT» (`:95`) — низкий ρ при высокой
CCC; `build_matrix` из одного канала → `n_pairs=0, duplicates=[]` («нулевая избыточность» из
пустоты), а тест `…_requires_at_least_two_channels_shape` проверяет другую причину (`z.size<2`).
**m5.** `max_independent_set_hint` игнорирует класс: при n=10 (все пары UNMEASURED) вернул все 3
канала независимыми — ровно то, что запрещает §9 («пустота ≠ независимость»).
**m6.** `check_trackio` при `sqlite3.Error` → `([], 0)`: переименовал таблицу `configs` → `RC=0`
(проверено); нужны TK_DB_ABSENT / TK_DB_UNREADABLE и RC=1. **m7.** trackio-ветка сверяет sha
только с диском, без blob-fallback (у P2 есть) ⇒ правка скрипта навсегда красит прошлые раны;
`cmd.split()[1]` ломается на `-u`/`-m`.
**m8.** `test_sb6_channel_matrix.py:21` `rng=default_rng(0)` на уровне модуля — данные зависят от
порядка тестов, `assert dup == ["kld|…"]` хрупкий; нужен локальный seed.
**m9.** Нет тестов на F1–M4: вложенный `*_sha` с мусором → краснеет; `write_artifact` при чужом
`obj["meta"].script_sha` → исключение; TZ=UTC vs Europe/Moscow → одинаковый `checked`;
`band_for_pair` со stub-SB (`(0,0,0,0)`) → `mde80 is None`; `channel_pair(zscale(x,.01),
zscale(x,.03))` → DUPLICATE.

## Попробовал сломать — не сломалось

* Арифметика TB4: `comb(2k−1,k)`=10/35/6435 при k=3/4/8; `MDE80=2.8·SE`; строгость `<` на 0.5·эффекте.
* Границы доков: рез по `ends[k-1]` и `doc_pos[:k]` синхронно — докуку не режет; `nboot` одинаков
  у обеих сторон; длины kl_pos по всем плечам равны (2000/2000) — молчаливого усечения в r6 нет.
* CCC = Пирсон при равных моментах; NaN-маски симметричны; `n<3` → NaN, не 1.0; `den<=0` — только
  на двух равных константах.
* `dump_json_atomic`: tmp+fsync+replace, при отказе P2 файл не создаётся (тест проходит).
* G7-мелочи: symlink проверяется один раз; `.json.tmp.<pid>` glob не матчит; битый JSON →
  `ARTIFACT_UNREADABLE` (fail loud); блоб-ветка P2 работает (6222421 → 7ad4d81a45be).
* 28 тестов трёх файлов проходят за 0.8 с (+46 с `tools/test_gates.py`); схема БД —
  `configs(run_name,config,created_at)`, 419 строк; прогон гейта в бою честный (RC=1).
REVIEW_R3CODE_DONE
