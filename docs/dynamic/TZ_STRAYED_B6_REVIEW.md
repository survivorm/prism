# TZ-РЕВЬЮ STRAYED B6 (v1.0)

Ревьюер: внешний (prism-reviewer). Файл: `docs/dynamic/TZ_STRAYED_B6.md` (v1.0,
2026-11-29). Все числа — exec read-only (git/grep/python) в /home/survivor/work/prism
29.11, HEAD 257842e.

**VERDICT: REVISE** (1 MAJOR — правка формулировки, 3 MINOR, 4 NIT; метод, числа и
приёмка TZ верны и исполнимы, доработка — правки на 1–2 строки в TZ, без ре-скейпа)

## 0. Провенанс ревью и состояние задачи на момент ревью
- Артефакт `results/exp19_destruction.json` на диске = закоммиченный (blob
  9a11f025eedfa8e5bfe8ac442703e4efdf95e739, disk==HEAD, diff 72a50df..HEAD = 0 строк)
  ⇒ на диске ровно та версия, что реконструирована в 72a50df. git status по
  exp19_destruction.json / exp16_readout_pull.json / e11_20/exp19_destruction.py — чист.
- Скрипт B6 `experiments/_audit_checks/b6_exp19_provenance.py` УЖЕ существует на
  диске (21.5K, UNTRACKED, `??`); `results/exp19_provenance.json`,
  `STRAYED_B6_RESULT.md` отсутствуют ⇒ B6 не прогнана, TZ ревьюится до exec.
  Ревью — только TZ (скрипт вне скоупа); учтено: `script_sha256 (B6)` в провенансе
  будет хэшем untracked-файла на момент запуска.
- Инфраструктура, на которую ссылается TZ §2: `experiments/trackio_run.py` существует,
  CLI совпадает с командой запуска (docstring-пример той же формы: `<name> --rev --seed
  --device --model -- <cmd>`); `tools/artifact_io.py:15 def dump_json_atomic` ✓;
  `run_one.sh` существует, `$*` re-join в `bash -c` — одно строкой-командой передаётся
  корректно ✓. Run name `exp19_provenance_r1` — по паттерну `expNN_<имя>_r{ревизия}` ✓.

## 1. Exec-верификация фактов предпрогона (TZ §1/§2) — всё проверено числами

| # | Факт TZ | Exec-результат | Совпадение |
|---|---------|----------------|------------|
| 1 | `git rev-parse 72a50df` = 72a50df1b7db6beda536ec837300edc57c36d936 | `72a50df1b7db6beda536ec837300edc57c36d936` | ✓ |
| 2 | sha256 `git show 72a50df:experiments/exp19_destruction.py` = afb9b737e5e0…c2e152 | `afb9b737e5e095b1b61afd258be5b70c7ea5a602fb13a57a1925d20cc9c2e152` (466 строк файла) | ✓ |
| 3 | schema-match 72a50df = 10/14; в скрипте: description, status, completed, dose_norm, exp16_baseline_bridge, baseline_bridge, baseline_KL, scenarios, ranking_by_damage, params; НЕ в скрипте: norm_dJ, norm_dJ_gauge, norm_dJ_diff, note | Финальный dump скрипта (строки 405–446): ровно эти 10 ключей артефакта; 4 перечисленных — отсутствуют. Плюс 7 ключей ТОЛЬКО в скрипте: target_pair, pairing, n_layers_S, last_layer, K, device, elapsed_seconds (артефакт их не имеет — дополнительное доказательство, что артефакт не сырой dump скрипта) | ✓ |
| 4 | `git log --all -S"norm_dJ" -- experiments/exp19_destruction.py experiments/e11_20/exp19_destruction.py` → 0 совпадений | 0 коммитов (rev-list --count = 0). ВНИМАНИЕ: при пайпе git печатает один фантомный `\n` (проверено на control-строке, отсутствующей в репо: тоже 1 байт), поэтому `| wc -l` даст 1 вместо 0 — см. NIT-2 | ✓ (с оговоркой) |
| 5 | v6 (HEAD) пишет «Dose sweep v6», collapsed, doses, directions, collapse_threshold | grep e11_20/exp19_destruction.py: L363 «Dose sweep v6: …», L369 "doses", L370 "directions", L371 "collapse_threshold", L283+L372 "collapsed" | ✓ |
| 6 | Timeline: c2896e8 (08-31, v2) → 8db2753/2ef1efa/beeaaf9/3da4486 → 72a50df (09-10) → 8b4b166 (09-13, v6) → d9c9102 → d6ab76b (11-16, reorg) | git log --follow: 1bc4a30 (08-19) → a8f06d3 (08-19) → c2896e8 (08-31) → 8db2753 (09-07) → 2ef1efa (09-09) → beeaaf9 (09-10) → 3da4486 (09-10) → 72a50df (09-10) → 8b4b166 (09-13) → d9c9102 (11-04) → d6ab76b (11-16). Даты/порядок совпадают; c2896e8 = v2 подтверждено (docstring L1: «(v2, 2026-08-31)», dump L357 «(v2)») | ✓ (с оговоркой: 2 коммита 08-19 в списке TZ нет — MINOR-2) |
| 7 | ref = 0.5999650210142136 = `results/exp16_readout_pull.json` baseline.bridge | `baseline: {"bridge": 0.5999650210142136, "KL": 0.0}` | ✓ |
| 8 | measured = 0.599982738494873 = baseline_bridge артефакта exp19 | артефакт: `0.599982738494873` (14 ключей верхнего уровня — ровно список из TZ §1.2) | ✓ |
| 9 | gate = |measured−ref| ≤ 0.05 → pass (1.77e-05) | 0.599982738494873 − 0.5999650210142136 = **1.7717480659e-05** ≤ 0.05 → pass | ✓ |
| 10 | params.base_bridge = 0.75 → fail (|0.5999827−0.75| = 0.15) | 0.75 − 0.599982738494873 = **0.15001726151** > 0.05 → fail (артефакт: params.base_bridge=0.75 И exp16_baseline_bridge=0.75) | ✓ |
| 11 | 0.7543 — paper.md:597; ref-exp.md:1360/1364; карточка stray:1651/1663 | `docs/paper.md:597`: «bridge 0.599965 → 0.7543 за 100 шагов»; `docs/ref-exp.md:1360`: «bridge=0.599965 (= exp19 baseline — совпадает)», :1364 — строка step 0 «0.599965»; stray:1651 = заголовок «E-19 — Q5/метаданные…», :1663 = «0.5999827 (это и есть step-0 exp16 — в paper E-16a: 0.599965; 0.75 = финал 0.7543)». paper.md лежит в `docs/` (в корне нет — NIT-4) | ✓ |
| 12 | Цитата note: «per-token Jacobian (compute_jacobian_for_tokens) + direct cosine — no [D,D] analytical, so TPU-viable (exp16/17/18 are not)» | Цитата дословно = последняя фраза поля `note` артефакта ✓ (в `description` — только сокращённый вариант). TZ атрибутирует её note — верно | ✓ |
| 13 | 4 ручных поля «добавлены при реконструкции JSON из TPU-лога» (сообщение 72a50df) | Сообщение 72a50df: «…+ reconstruct JSON from...» — «...» ЛИТЕРАЛЬНО в сабже (cat -A), «log (device crash)» в репо отсутствует (git grep — 0). Значения ручных полей = строка 52 TPU-лога на 72a50df: «‖ΔJ‖=0.1521, ‖ΔJ_gauge‖=0.0000, ‖ΔJ_diff‖=0.1521» — точно совпадает с norm_dJ=0.1521 / norm_dJ_gauge=0.0 / norm_dJ_diff=0.1521. kaggle-сторона JSON на 72a50df norm_dJ НЕ содержит (grep rc=1) ⇒ история ручного дособора из лога подтверждена | ✓ (цитата в TZ — неточна, MINOR-1) |
| 14 | TZ §0: v6 «ни один ключ артефакта им не производит» | result-dict v6 (HEAD, строки 362–391) пишет 18 ключей: description, status, doses, directions, collapse_threshold, collapsed, **baseline_bridge, baseline_KL, scenarios, params** (+ target_pair, pairing, n_layers_S, last_layer, K, W_norm, device, elapsed_seconds) — **6 ключей артефакта v6 ПИШЕТ**. Утверждение ложно и противоречит самому же предложению («…пишет … description») | ✗ (MAJOR-1) |

## 2. Чек-лист (8 пунктов фокуса)

1. **Соответствие ранбуку/карточке** — ✓. Ранбук:288 (B6): «git log --follow по
   продюсеру v6; либо восстановить и перезапустить (тогда run_one.sh + trackio), либо
   зафиксировать VOID с причиной; эталон 0.599965 и gate — из артефакта. Артефакт:
   results/exp19_provenance.json (found, commit, sha256, rerun_path|void_reason)».
   TZ покрывает: git-археология (§1.1–1.3), продюсер найден в git (72a50df, пол. 1
   карточки «восстановить… версию скрипта-продюсера» исполняется идентификацией —
   перезапуск не обязателен), эталон+gate (§1.4, §3.baseline_gate), rerun_path (§1.5,
   §3), решение о перезапуске — заказчик (Kaggle-очередь B3→B6→K1, ранбук §8 — TZ §0/§1.5).
   «НЕ в scope» (перезапуск, правка артефакта/карточки, правка v6) не противоречит
   ранбуку и карточке (карточка: «не трогать карточку (правит заказчик)» — то же в
   ранбуке B5/B6-стиле). Единственный дефект — ложное «ни один ключ» (§0, MAJOR-1).
2. **Факты предпрогона** — ✓ (таблица §1, строки 1–14: 13 из 14 фактов подтверждены
   дословно; строка 14 — ложное утверждение, MAJOR-1; оговорки по NIT-2/NIT-4).
3. **Эталон/gate** — ✓. ref/measured/gate/base_bridge-чек сверены exec (таблица §1,
   строки 7–11): pass на 1.7717e-05, fail на 0.15002, источники (exp16_readout_pull.json,
   артефакт, docs/paper.md:597, ref-exp.md:1360/1364, stray:1663) — все на месте.
4. **Реран** — ✓ с оговоркой. Платформа Kaggle TPU v5e-8 — цитата note артефакта
   дословна (таблица §1, строка 12); `local_cpu: infeasible` обоснован адекватно
   (per-token Якобианы 4B→0.8B, K=256; в note TPU-viable обосновано). Дефект рецепта:
   в явных флагах только `--base-bridge 0.599965`, нет `--dose 0.1` (CLI скрипта 72a50df:
   `--dose` «overrides knee lookup», без явной дозы — knee-lookup + FATAL-ветка;
   params.dose=0.1 в артефакте ⇒ оригинальный прогон шёл с явной дозой) — MINOR-3.
5. **Артефакт-формат** — ✓. Ранбук-минимум {found, commit, sha256, rerun_path|void_reason}
   ⊂ TZ §3 (found, commit, script_path_at_commit, sha256, schema_match, timeline,
   baseline_gate, rerun_path, artifact_exp19, provenance). Все поля вычисляемы
   disk-only: git (rev-parse/show/log/hash), чтение двух JSON, часы прогона.
   Невычисляемых полей нет. (Опционально усилить: расхождение CONTENT params-диктов —
   NIT-3.)
6. **Приёмка (TZ §4)** — ✓ воспроизводима пунктами: 1) git rev-parse + git show|sha256sum;
   2) grep'ы §1.3/§1.4 (rev-list --count, см. NIT-2); 3) assert-пересчёт из чисел двух
   артефактов (1.7717e-05 / 0.15002 — воспроизведено ревьюером); 4) сводка с маркером
   B6_DONE + spot-check 5 + строки заказчика + git diff --numstat (ранбук п.10);
   5) git status по канону/store; 6) CJK-гейт. Все пункты исполнимы без прогонов.
7. **Стоп-условие (TZ §5)** — ✓ разумное: schema-match ≠ 10/14 → взять лучшую версию и
   зафиксировать расхождение; ни одной версии ≥10/14 → found=false + void_reason.
   Покрывает и ранбучный выход «VOID с причиной». Критерий «≥10/14» зафиксирован
   предпрогоном (72a50df = 10/14 — подтверждено ревьюером).
8. **Противоречия внутри TZ** — ✗ (3 места, см. замечания):
   a) §0 «ни один ключ» против собственного же перечня (v6 пишет description — ключ
      артефакта) и против exec (6 ключей) — MAJOR-1;
   b) §1.1 цитата сообщения 72a50df «reconstruct JSON from log (device crash)» ≠
      дословному «reconstruct JSON from...» — MINOR-1;
   c) §1.1 timeline (9 коммитов) ≠ §3 «timeline: все коммиты файла» (фактически 11;
      пропущены 1bc4a30, a8f06d3 от 08-19) — MINOR-2.
   Оптимистичных утверждений без exec-базы, кроме перечисленных, не найдено: все числа
   §1–§3 сверены (таблица §1).

## 3. Замечания

### MAJOR-1 — TZ §0: «ни один ключ артефакта им не производится» — ложно
- **Где:** TZ_STRAYED_B6.md §0, 3-е предложение (повторяет формулировку карточки
  stray:1660; карточка — канон заказчика, TZ её НЕ правит, но и не обязан копировать
  ошибку).
- **Что:** v6 (HEAD) пишет 6 из 14 ключей артефакта: description, status,
  baseline_bridge, baseline_KL, scenarios, params (result-dict, e11_20/
  exp19_destruction.py L362–391, проверено exec). Сказание само себе противоречит:
  в том же предложении v6 «пишет … description» — а description это ключ артефакта.
- **Почему:** это ключевой диагностический тезис задачи; без exec-базы (AGENTS п.8/п.11 —
  прецедент AT8_2b r5: комментарий без замера увёл внешнее ревью на раунд). Исполнитель
  перенесёт его в сводку/артефакт как факт.
- **Чинить:** заменить на schema-формулировку: «v6 не пишет СХЕМУ артефакта:
  отсутствуют completed, dose_norm, exp16_baseline_bridge, norm_dJ/norm_dJ_gauge/
  norm_dJ_diff, note; значения description/params не совпадают; НИ ОДНА версия скрипта
  в git не пишет все 14 ключей (максимум — 72a50df: 10/14, остальные 4 — ручные)».
  Серьёзность: правка одной фразы; на метод/числа TZ не влияет.

### MINOR-1 — TZ §1.3/§3: цитата сообщения 72a50df не дословная
- **Где:** §1.3 (и §3 `manual_evidence`): «сообщение 72a50df: "reconstruct JSON from
  log (device crash)"».
- **Что:** дословный субъект: «exp19 TPU COMPLETE: all 6 scenarios (gauge=null,
  target≈differential, damage ~linear in dose) + reconstruct JSON from...» — «...»
  литературные в сабже; «device crash» отсутствует во всём репо (git grep — 0).
- **Почему:** поле `manual_evidence` в артефакте будет содержать выдуманную цитату —
  прямой нарушение «цифры/цитаты из артефакта, не из прозы».
- **Чинить:** цитировать дословно «reconstruct JSON from...» + в manual_evidence
  добавить ПЕРВИЧНОЕ доказательство: строка 52 TPU-лога (72a50df): «‖ΔJ‖=0.1521,
  ‖ΔJ_gauge‖=0.0000, ‖ΔJ_diff‖=0.1521» (значения = norm_dJ/norm_dJ_gauge/norm_dJ_diff
  артефакта 1:1) + `git log --all -S"norm_dJ"` по обоим путям скрипта = 0.

### MINOR-2 — TZ §1.1 vs §3: timeline неполный против «все коммиты файла»
- **Где:** §1.1 «Ожидаемый (проверено предпрогоном): c2896e8 (08-31, v2) → …» (9
  коммитов) против §3 «timeline: [{commit, date, short} …] (все коммиты файла)».
- **Что:** полная история файла = 11 коммитов: 1bc4a30 (08-19), a8f06d3 (08-19)
  до c2896e8 (git log --follow, exec).
- **Почему:** внутренний конфликт: исполнитель по §3 запишет 11, по §1.1 «ожидаемо» 9 —
  при приёмке пункт 2 (проверяемость timeline exec'ом) зависит от явной формулировки.
- **Чинить:** в §1.1 дописать «полный список — 11 коммитов, включая 1bc4a30/a8f06d3
  (08-19); §1.1 перечисляет с v2» — либо расширить список.

### MINOR-3 — TZ §1.5/§3: рецепт рерана неполный (нет --dose 0.1; pair/K/n_samples —
не CLI-параметры)
- **Где:** §1.5 «запуск с теми же параметрами (pair 31_23, K=256, dose=0.1,
  n_samples=4; --base-bridge 0.599965)» и §3 `rerun_path.params`.
- **Что:** CLI скрипта 72a50df: --small-model, --device, --max-length, --min-length,
  --targets-dir, --results-dir, --dose, --base-bridge. Явных флагов только два:
  `--dose 0.1 --base-bridge 0.599965`. pair — выводится скриптом (last-layer pair,
  L237–243), K = len(token_set), n_samples = 2 if cpu else 4 (L202) — не передаются.
  Без `--dose 0.1` скрипт пойдёт по knee-lookup exp16 (FATAL-ветка; прецедент beeaaf9 —
  именно явная доза снимала этот FATAL), и реран не воспроизведёт dose=0.1 артефакта.
- **Почему:** rerun_path — это и есть часть артефакта (ранбук-минимум); рецепт, по
  которому невозможно воспроизвести прогон, = дефект deliverable.
- **Чинить:** в §1.5/§3: команда = `git show 72a50df:… > …; python3 … --device xla
  --dose 0.1 --base-bridge 0.599965`; pair 31_23 / K=256 / n_samples=4 помечить как
  «зашито в скрипт/таргетах, не CLI».

### NIT-1 — TZ §0: «(HEAD, v6, 8b4b166)»
- **Где:** §0, 2-е предложение.
- **Что:** содержимое файла в HEAD = 8b4b166 + d9c9102 (11-04, «audit v4 followups:
  exp19 KL sum», 4 строки; git diff 8b4b166..HEAD по файлу ≠ 0). 8b4b166 — коммит v6,
  не точный HEAD-контент.
- **Чинить:** «v6 (8b4b166; HEAD-контент = 8b4b166 + d9c9102)». Косметика: не влияет
  на schema-match (и в 8b4b166, и в HEAD те же 18 ключей).

### NIT-2 — TZ §1.3: команда проверки через пайп даёт «1» вместо «0»
- **Где:** §1.3 «git log --all -S"norm_dJ" -- … → 0 совпадений».
- **Что:** git (эта версия) при нулевом результате pickaxe печатает ОДИН символ `\n`
  в пайп (контрольный прогон на строке, отсутствующей в репо: тоже 1 байт);
  `| wc -l` / `| wc -c` → 1. Ревьюер сам поймал это на первой проверке.
- **Чинить:** в TZ задать устойчивую проверку: `git rev-list --all --count -S"norm_dJ"
  -- experiments/exp19_destruction.py experiments/e11_20/exp19_destruction.py` → 0
  (проверено: 0).

### NIT-3 — TZ §3: расхождение CONTENT params-диктов не зафиксировано
- **Где:** §3 `schema_match` / `manual_evidence`.
- **Что:** params артефакта = {device, pair, K, dose, base_bridge, n_samples} (6 ключей);
  params dump'а скрипта 72a50df = {small_model, device, max_length, min_length,
  targets_dir} (5 ключей); общий — только device. Description артефакта тоже
  урезанная/редактированная версия description скрипта (+добавлена TPU-фраза).
- **Чинить (опционально):** одна строка в manual_evidence: «params-дикт и description
  артефакта не совпадают по содержимому с dump'ом скрипта — тоже признак ручной
  реконструкции». Усиливает доказательную базу, не обязателен.

### NIT-4 — TZ: «paper.md:597» — файла paper.md в корне нет
- **Где:** TZ §1.4 (2 вхождения), §4.4.
- **Что:** файл — `docs/paper.md` (корневого paper.md нет, find — 0); строка 597 и
  числа (0.599965, 0.7543) на месте.
- **Чинить (опционально):** в артефакте `ref_source` — полный путь `docs/paper.md:597`.
  Внутри доков сокращение «paper.md» — устоявшееся, это только для machine-Readable
  полей.

## 4. Итог и re-check после правок
TZ исполним по существу: все 13 верифицируемых фактов предпрогона подтверждены
дословно exec'ом (таблица §1), арифметика gate пересчитана (pass 1.7717e-05 /
fail 0.15002), ранбук-минимум артефакта покрыт, приёмка и STOP воспроизводимы.
REVISE только из-за ложного тезиса «ни один ключ» (MAJOR-1) и трёх неточностей
рецепта/цитат (MINOR-1..3). Все правки — 1–2 строки в TZ; ре-скейп и повторное
ревью целиком не нужны. Re-check после правок: (1) формулировка §0 — только
schema-факты (6/18 ключей v6, 10/14 у 72a50df, 4 ручных); (2) цитата 72a50df дословная
+ лог-строка 52 в manual_evidence; (3) timeline — 11 коммитов; (4) реран-команда с
`--dose 0.1 --base-bridge 0.599965`; (5) NIT'ы — по желанию.

TZ_B6_REVIEW_DONE
