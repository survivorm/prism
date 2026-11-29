# TZ STRAYED B6 — E-19: восстановить продюсера (git-археология, disk-only)

**Ревизия v1.1** (2026-11-29): TZ-ревью REVISE применено: MAJOR-1 (§0: «ни
один ключ» → schema-формулировка: v6 пишет 6/14, недостающие 8), MINOR-1
(цитата 72a50df дословно «reconstruct JSON from...» + первичное доказательство
— TPU-лог:52), MINOR-2 (timeline — 11 коммитов, включая 1bc4a30/a8f06d3),
MINOR-3 (rerun-рецепт: CLI-флаги только --dose 0.1 --base-bridge 0.599965;
pair/K/n_samples — зашито в скрипт), NIT-1 (HEAD-контент = 8b4b166 +
d9c9102), NIT-2 (rev-list --count вместо пайп-подсчёта), NIT-3 (params/
description-mismatch в manual_evidence), NIT-4 (полный путь docs/paper.md).
Предыдущая: v1.0 (2026-11-29). Runbook: `docs/dynamic/STRAYED_RUNBOOK.md`,
задача B6 (строка 288). Карточка: `docs/strayed_experiments.md` — «E-19 —
Q5/метаданные: артефакт собран другой версией скрипта» (строка 1651).
**Карточки в `ref-exp` нет (заводит заказчик) — канон править НЕЛЬЗЯ.**

## 0. Суть и границы
`results/exp19_destruction.json` (артефакт: description «Destruction
scenarios at a controlled dose **(v2)**», params: device=xla, pair=31_23,
K=256, dose=0.1, base_bridge=0.75, n_samples=4; baseline_bridge=
0.599982738494873; status=complete) — собран НЕ тем скриптом, что закоммичен:
закоммиченный (v6, 8b4b166 «exp19 v6: dose sweep»; HEAD-контент = 8b4b166 +
d9c9102) **не пишет схему артефакта**: из 14 ключей артефакта он пишет 6
(description, status, baseline_bridge, baseline_KL, scenarios, params — с
ДРУГИМ содержимым description/params), не пишет 8 (completed, dose_norm,
exp16_baseline_bridge, norm_dJ, norm_dJ_gauge, norm_dJ_diff, note,
ranking_by_damage); description «Dose sweep v6» против «Destruction
scenarios (v2)». **Ни одна версия скрипта в git не пишет все 14 ключей**
(максимум — 72a50df: 10/14, остальные 4 — ручные, §1.3). Карточка: «числа
exp19 из репозитория не воспроизводятся».

B6 = git-археология (disk-only, БЕЗ прогонов):
1. идентифицировать продюсера артефакта (коммит + sha256 скрипта);
2. зафиксировать, какие поля артефакта НЕ производятся НИ ОДНОЙ версией
   скрипта из git (ручная реконструкция из TPU-лога);
3. записать эталон **0.599965** с явным полем `gate: pass|fail`
   (runbook: «эталон 0.599965 и gate — из артефакта»);
4. `rerun_path` — как перезапустить (Kaggle TPU; локально неосуществимо —
   причина в note артефакта); решение о перезапуске — заказчика (Kaggle-
   очередь B3 → B6 → K1, ранбук §8).

**НЕ в scope:** перезапуск exp19 (Kaggle TPU — решение заказчика); правка
артефакта exp19 (store не трогается — AGENTS p.10); правка карточки/ref-exp
(заказчик); v6-скрипт не чинить и не удалять.

## 1. Метод (всё — exec, read-only)
1. **Timeline** файла: `git log --all --format="%h %ad %s" --date=short
   --follow -- experiments/e11_20/exp19_destruction.py` (до reorg d6ab76b —
   старый путь `experiments/exp19_destruction.py`). Полный список — **11
   коммитов**: 1bc4a30 (08-19), a8f06d3 (08-19), c2896e8 (08-31, v2) →
   8db2753/2ef1efa/beeaaf9/3da4486 (XLA-фазы) → **72a50df (09-10, «exp19 TPU
   COMPLETE: … + reconstruct JSON from...»)** → 8b4b166 (09-13, v6) →
   d9c9102 (11-04, audit v4 followups) → d6ab76b (11-16, reorg git-mv).
   (Список выше — с v2; первые два коммита (08-19) предшествуют v2.)
2. **Schema-match**: для каждого коммитa в timeline — `git show <c>:<path>`
   и сравнение ключей, которые финальный dump пишет, с ключами артефакта
   (14: description, status, completed, dose_norm, exp16_baseline_bridge,
   baseline_bridge, baseline_KL, norm_dJ, norm_dJ_gauge, norm_dJ_diff,
   scenarios, ranking_by_damage, params, note). Ожидаемо: **72a50df — 10/14**
   (norm_dJ, norm_dJ_gauge, norm_dJ_diff, note — нет).
3. **Ручные поля**: `git log --all --format='%H' -S"norm_dJ" --
   experiments/exp19_destruction.py experiments/e11_20/exp19_destruction.py`
   → **пусто (0 строк; проверено в git 2.56.0: `rev-list -S` даёт RC=129,
   `git log -S` без `--format` может печатать фантомный \n через пайп —
   берём явный `--format='%H'`)** ⇒ 4 поля (norm_dJ, norm_dJ_gauge,
   norm_dJ_diff, note) не производит НИ ОДНА версия скрипта из git. **Первичное доказательство ручной реконструкции**:
   строка 52 TPU-лога на 72a50df
   (`kaggle_kernel/kernel-exp19-tpu/prism-exp19-destruction-tpu.log:52`):
   `‖ΔJ‖=0.1521, ‖ΔJ_gauge‖=0.0000, ‖ΔJ_diff‖=0.1521` — 1:1 совпадает с
   norm_dJ/norm_dJ_gauge/norm_dJ_diff артефакта; сообщение 72a50df
   дословно «…+ reconstruct JSON from...» (с «...» в сабже; «device crash»
   в репо отсутствует). **Усиление**: params-дикт артефакта
   ({device, pair, K, dose, base_bridge, n_samples}) и description не
   совпадают по содержимому с dump'ом скрипта (script params =
   {small_model, device, max_length, min_length, targets_dir}; общий только
   device) — тоже признак ручной реконструкции. В артефакте зафиксировать:
   `manual_fields` + `manual_evidence`.
4. **Эталон и gate** (числа из источников, assert-сверка):
   - эталон `ref = 0.5999650210142136` — факт из
     `results/exp16_readout_pull.json` (`baseline.bridge`, step-0; assert);
     сверить с docs/paper.md:597 (0.599965), docs/ref-exp.md:1360/1364
     (таблица step 0,
     «= exp19 baseline — совпадает»), карточкой (strayed:1663);
   - измеренный `measured = 0.599982738494873` — `baseline_bridge` артефакта
     exp19 (assert);
   - `gate = |measured − ref| ≤ 0.05` → **pass** (1.77e-05);
   - параллельно: `params.base_bridge = 0.75` — чек против эталона **fail**
     (|0.5999827 − 0.75| = 0.15 > 0.05) — это и есть баг карточки (эталон
     записан конечным значением exp16 v1: 0.7543, paper.md:597);
   - «detector calibration check ±0.05» (description артефакта) — проходит
     ПРОТИВ верного эталона 0.599965, не проходит против params.base_bridge
     (запись поле pass/fail в артефакте отсутствует — фиксируем в
     провенансе).
5. **rerun_path** (без запуска):
   - платформа: Kaggle TPU v5e-8 (note артефакта: «per-token Jacobian
     (compute_jacobian_for_tokens) + direct cosine — no [D,D] analytical, so
     TPU-viable (exp16/17/18 are not)»);
   - шаги: восстановить скрипт `git show 72a50df:experiments/
     exp19_destruction.py > <kernel>/exp19_v2.py`, запуск
     `python3 exp19_v2.py --device xla --dose 0.1 --base-bridge 0.599965`
     (CLI-флаги 72a50df: --small-model, --device, --max-length, --min-length,
     --targets-dir, --results-dir, --dose, --base-bridge; **явные нужны только
     --dose и --base-bridge** — без --dose скрипт пойдёт по knee-lookup
     exp16, FATAL-ветка (прецедент beeaaf9 — именно явная доза снимала этот
     FATAL));
   - **не CLI** (зашито в скрипт/таргетах): pair = last-layer pair 31_23
     (assert в скрипте), K = len(token_set) = 256, n_samples = 4 на TPU
     (`n_samples = 2 if device == "cpu" else 4`, L202);
   - локально: **неосуществимо** (per-token Якобианы 4B→0.8B, K=256;
     TPU-выбор обоснован в note) — в артефакте `local_cpu: infeasible` +
     причина.
6. **Провенанс артефакта**: sha256 exp19_destruction.json (не трогать),
   git_commit HEAD, script_sha (скрипт B6), started/finished.
   Note (P7, re-check): 3da4486 (XLA-фаза) → 72a50df (продюсер, 09-10).
   Текущая версия артефакта `results/exp19_destruction.json` бит-в-бит
   совпадает с версией 72a50df (sha256 3e2d64bd…, verify: `git show
   72a50df:results/exp19_destruction.json | sha256sum`) — артефакт не
   изменялся с коммита продюсера. Текст продюсерского скрипта сохранён
   только в git: `git show 72a50df:experiments/exp19_destruction.py`
   (afb9b737…); текущий experiments-скрипт НЕ бит-в-бит с 72a50df
   (v6 + d9c9102, sha256 0113d05b…).

## 2. Провенанс (обязательно)
- `machine = "exp19_provenance"`, `machine_subrevision = "r1"`.
- `found = true`, `commit = 72a50df1b7db6beda536ec837300edc57c36d936`
  (полный sha; verify: `git rev-parse 72a50df`),
  `sha256 = afb9b737e5e095b1b61afd258be5b70c7ea5a602fb13a57a1925d20cc9c2e152`
  (verify: `git show 72a50df:experiments/exp19_destruction.py | sha256sum`).
- trackio: `exp19_provenance_r1 --rev r1 --seed 0 --device cpu --model 0.8B`
  (disk-only; seed/device формальны).
- Запуск ТОЛЬКО через `./run_one.sh b6_exp19_prov "python3
  experiments/trackio_run.py exp19_provenance_r1 --rev r1 --seed 0 --device
  cpu --model 0.8B -- .venv/bin/python experiments/_audit_checks/b6_exp19_provenance.py"`.

## 3. Артефакт
`results/exp19_provenance.json` (через `tools/artifact_io.dump_json_atomic`):
- `found`: true; `commit`: 72a50df…; `script_path_at_commit`:
  `experiments/exp19_destruction.py` (старый путь; d6ab76b reorg →
  `experiments/e11_20/`); `sha256`: afb9b737…;
- `schema_match`: {from_script_keys: 10, artifact_keys: 14,
  manual_fields: [norm_dJ, norm_dJ_gauge, norm_dJ_diff, note],
  manual_evidence: «git log --all --format=%H -Snorm_dJ по файлу (оба пути) —
  пусто (0 строк); TPU-лог 72a50df (kaggle_kernel/kernel-exp19-tpu/prism-exp19-
  destruction-tpu.log:52): ‖ΔJ‖=0.1521, ‖ΔJ_gauge‖=0.0000, ‖ΔJ_diff‖=0.1521
  = norm_dJ* артефакта 1:1; сообщение 72a50df «reconstruct JSON from...»;
  params-дикт и description артефакта не совпадают с dump'ом скрипта»};
- `timeline`: [ {commit, date, short} … ] (все коммиты файла);
- `baseline_gate`: {ref: 0.5999650210142136, ref_source:
  results/exp16_readout_pull.json baseline.bridge (assert),
  measured: 0.599982738494873, measured_source: exp19_destruction.json
  baseline_bridge (assert), tol: 0.05, gate: "pass",
  params_base_bridge: 0.75, params_base_bridge_gate: "fail",
  params_base_bridge_explanation: «0.75 = финал exp16 v1 (0.7543,
  paper.md:597) — эталон записан конечным значением вместо step-0 (баг
  карточки)»};
- `rerun_path`: {platform: "kaggle TPU v5e-8", script_restore:
  "git show 72a50df:experiments/exp19_destruction.py",
  run_command: "python3 exp19_v2.py --device xla --dose 0.1 --base-bridge
  0.599965", params_cli: {dose: 0.1, base_bridge: 0.599965},
  params_hardcoded: {pair: "31_23 (last-layer, assert в скрипте)",
  K: 256 ("len(token_set)"), n_samples: 4 ("2 if cpu else 4")},
  local_cpu: "infeasible", local_cpu_reason: (цитата note
  артефакта), decision: "заказчик (Kaggle-очередь B3→B6→K1)"};
- `artifact_exp19`: {path, sha256, description, params, status};
- `provenance`: {script_sha256 (B6), git_commit, started_at, finished_at,
  duration_s}.

## 4. Приёмка
1. Артефакт на диске; `found/commit/sha256` верифицируемы
   (`git rev-parse`, `git show | sha256sum`).
2. `schema_match` и `manual_evidence` — проверяемы exec'ом (grep-и из §1).
3. `baseline_gate` — пересчёт из чисел артефактов (assert); gate = pass;
   params_base_bridge_gate = fail.
4. Сводка `docs/dynamic/STRAYED_B6_RESULT.md`: маркер `B6_DONE`; числа =
   артефакту (spot-check 5); строки для заказчика (карточка E-19 «Что
   делать»: п.1 — продюсер идентифицирован + 4 ручных поля + решение о
   перезапуске — заказчик; п.2 — эталон 0.599965 + gate записаны; п.3 —
   ref-exp — заказчик; paper.md:89/801 — проверить, нет ли там чисел,
   противоречащих найденному); git diff --numstat (runbook п.10).
5. Канон (paper/ref-exp/strayed_experiments/strayed_TZ) и store
   (exp19_destruction.json) — НЕ тронуты (git status чист по ним).
6. CJK-гейт по новым файлам.

## 5. Ограничения
- Disk-only (git + чтение JSON): ~1 мин. Никаких прогонов моделей.
- **STOP:** если schema-match 72a50df ≠ 10/14 (другая версия совпадает
  лучше) — взять её, зафиксировать расхождение в артефакте; если НИ ОДНА
  версия не даёт ≥10/14 — `found = false` + void_reason (но предпрогон
  дал 72a50df = 10/14).
