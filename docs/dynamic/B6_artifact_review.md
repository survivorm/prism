# B6_artifact_review — STRAYED B6 (E-19: продюсер exp19, machine exp19_provenance r1)

Ревьюер: prism-reviewer (внешний). Протокол: только чтение + exec (git/grep/
python read-only), без мутаций. Дата: 2026-11-29. Объект:
`experiments/_audit_checks/b6_exp19_provenance.py` + `results/exp19_provenance.json`
+ `docs/dynamic/STRAYED_B6_RESULT.md` (по `docs/dynamic/B6_artifact_review_prompt.md`;
TZ v1.1 + TZ-ревью + re-check).

**Прозрачность (AGENTS p.8):** все exec-проверки ниже выполнены внешним
ревьюером (prism-reviewer, run 9477c0a8-8d32-4d08-9910-c6c6cfe5fb9b); сессия
ревьюера завершилась по таймауту (1800 с) ДО записи файла. Файл транскрибирован
исполнителем из exec-вывода ревьюера дословно (источник:
`/tmp/pi-subagents-uid-1000/async-subagent-runs/9477c0a8-8d32-4d08-9910-c6c6cfe5fb9b/output-0.log`);
все числа ниже — из этого лога, без пересчёта.

## Провенанс (sha256 на момент ревью)

- `results/exp19_provenance.json` (артефакт): machine=exp19_provenance,
  machine_subrevision=r1; script_sha256 = 1c328e6724bddded0838ff426c04420759ad6bd89bdadc03cfee972b46b3b5de
  (= sha файла на диске, MATCH, ревьюером пересчитано).
- `results/exp19_destruction.json` (объект-артефакт): 3e2d64bd71b78c9020bb9d01bb1ecc61ad23f819bffe69dfcd68889ccffcc218
  (диск = git@72a50df, см. чек 2).
- git_commit артефакта = 257842e = HEAD репозитория.
- Файлы B6 не закоммичены (untracked) — штатное pre-ревью состояние.

## VERDICT: PASS (MAJOR 0, MINOR 0, NIT 1)

## Чек-лист

1. **found/commit/sha256 — ✓.**
   `git rev-parse 72a50df` → 72a50df1b7db6beda536ec837300edc57c36d936 (= поле
   `commit`); `git show 72a50df:experiments/exp19_destruction.py | sha256sum` →
   afb9b737e5e095b1b61afd258be5b70c7ea5a602fb13a57a1925d20cc9c2e152 (= поле
   `sha256`); found=true; script_path_at_commit = experiments/exp19_destruction.py
   (+ note про reorg d6ab76b → e11_20/).

2. **Идентификация продюсера — ✓.**
   (a) `git show 72a50df:results/exp19_destruction.json | sha256sum` =
   3e2d64bd71b78c9020bb9d01bb1ecc61ad23f819bffe69dfcd68889ccffcc218 = sha256 диска
   (бит-в-бит — продюсер зафиксирован коммитом артефакта);
   (b) ранняя версия 3da4486: status = "partial" (эволюция подтверждена);
   72a50df: status = "complete";
   (c) schema-match: 10/14 (ast-result-dict), missing = [norm_dJ, norm_dJ_gauge,
   norm_dJ_diff, note]; tied-коммиты [2ef1efa, beeaaf9, 3da4486, 72a50df] —
   идентичный schema-match (TPU-эра); tie_resolution = коммит артефакта;
   all_commits: 1bc4a30=1, a8f06d3=2, c2896e8=8, 8db2753=8, TPU-эра=10×4,
   v6-эра (8b4b166/d9c9102/d6ab76b)=6 — полная таблица в артефакте.

3. **Ручные поля — ✓.**
   `git log --all --format=%H -Snorm_dJ` по обоим путям (до/после reorg) → 0
   совпадений (3 формы команды, все 0; `norm_dJ` в HEAD-скрипте и в v6-blob
   8b4b166 — 0). TPU-лог 72a50df (строка 52):
   `{"stream_name":"stdout","time":378.3269386,"data":"‖ΔJ‖=0.1521,
   ‖ΔJ_gauge‖=0.0000, ‖ΔJ_diff‖=0.1521\n"}` = norm_dJ*/norm_dJ_gauge/
   norm_dJ_diff артефакта 1:1 (0.1521/0.0/0.1521). Сообщение 72a50df дословно
   «…+ reconstruct JSON from...» (с «...» в сабже; «device crash» в репо
   отсутствует). params-дикт и description артефакта не совпадают с dump-диктом
   скрипта (общий только device).

4. **Эталон/gate — ✓.**
   ref = 0.5999650210142136 (results/exp16_readout_pull.json baseline.bridge,
   step-0); measured = 0.599982738494873 (exp19_destruction.json baseline_bridge);
   Δ = 1.7717480659484863e-05 ≤ 0.05 → gate = **pass**; params.base_bridge = 0.75
   → gate = **fail** (Δ ≈ 0.15). Объяснение: 0.75 = финал exp16 v1 (0.7543,
   docs/paper.md:597: «bridge 0.599965 → 0.7543 за 100 шагов») — эталон записан
   КОНЕЧНЫМ значением вместо step-0 (баг карточки E-19); docs/ref-exp.md:1360/1364
   (таблица step 0: bridge=0.599965) — согласуется.

5. **v6 (HEAD) — ✓.**
   description «Dose sweep v6» (строка 359-блока result); ключи collapsed/
   directions/collapse_threshold — есть в result-дикте v6 (L271/280/369). Из 14
   ключей артефакта v6 пишет 6 (baseline_KL, baseline_bridge, description,
   params, scenarios, status — с ДРУГИМ содержимым description/params), не пишет
   8 (completed, dose_norm, exp16_baseline_bridge, norm_dJ×3, note,
   ranking_by_damage); содержательные ключи (dose_norm, ranking_by_damage) НЕ в v6.
   Формула «ни одна версия скрипта в git не пишет все 14» — верна
   (максимум 10/14).

6. **rerun_path — ✓.**
   platform = kaggle TPU v5e-8; script_restore = `git show 72a50df:experiments/
   exp19_destruction.py`; run_command = `python3 exp19_v2.py --device xla --dose
   0.1 --base-bridge 0.599965`; params_cli (dose 0.1, base_bridge
   0.5999650210142136) + note про FATAL-knee-lookup без --dose (прецедент
   beeaaf9); params_hardcoded (pair 31_23 assert, K 256 = len(token_set),
   n_samples 4 = «2 if cpu else 4»); local_cpu = infeasible + причина (цитата
   note: «per-token Jacobian (compute_jacobian_for_tokens) + direct cosine —
   no [D,D] analytical, so TPU-viable (exp16/17/18 are not)»); decision =
   заказчик.

7. **Провенанс — ✓.**
   machine = exp19_provenance, machine_subrevision = r1; script_sha256 = 1c328e67…
   (MATCH с диском); artifact_exp19.sha256 = 3e2d64bd… (MATCH с диском);
   git_commit = 257842e = HEAD; started_at 2026-11-29T10:37:11+0300 ≠
   finished_at 2026-11-29T10:37:16+0300; duration_s = 5.09. (Скрипт untracked
   в 257842e — штатно: pre-коммит.)

8. **Сводка — ✓.**
   `docs/dynamic/STRAYED_B6_RESULT.md`: маркер B6_DONE — последняя строка;
   timeline 11 коммитов (1bc4a30 → d6ab76b); spot-check 5 чисел = артефакту
   (10/14; 0.5999650210142136; 0.599982738494873; 1.77e-05; 3e2d64bd…);
   «Строки для заказчика» (карточка E-19 п.1–3; paper:89/801/597;
   ref-exp:1360/1364); git status-блок (numstat при коммите — допустимо:
   файлы untracked).

9. **Канон/store не тронуты — ✓.**
   `git status --short` по docs/paper.md, docs/ref-exp.md,
   docs/strayed_experiments.md, results/exp19_destruction.json — чистые.

10. **Скрипт — ✓.**
    CJK-гейт: чисто (grep \x{3000}-\x{9fff}, \x{3040}-\x{30ff} — пусто);
    dump_json_atomic: импорт из tools/artifact_io + единственный write артефакта
    через него; assert-ы: 32 шт., включая fail-loud STOP'ы (len(art_keys)==14,
    producer_commit == 72a50df, commits_with == [], TPU-лог/строка ‖ΔJ‖,
    prod_sha == EXPECTED_SHA256, v6_written == expected_v6, params∩script ==
    {device}, description не в prod_src); мёртвый код — не выявлено.

## Замечания

1. **NIT (бухгалтерия):** `rerun_path.decision` — «Kaggle-очередь B3→B6→K1,
   ранбук §8»; в ранбук §1 (таблица очереди) Kaggle-волны — **B2→B3→B6→K1**
   (B2 = spec кросс-модельной абляции, см. сводку B2). Не блокер: B2-волна
   добавлена после спецификации B6 и не влияет на порядок B3→B6→K1.
   Чинить при следующем касании (или не чинить — решение заказчика).

НОВЫЕ: нет (кроме перечисленного).

## Итог

10/10 чек-ов PASS с exec-числами; ключевое (идентификация продюсера)
подтверждено бит-в-бит: артефакт = версия 72a50df; 4 ручных поля
доказаны (git -S = пусто + TPU-лог 1:1 + «reconstruct JSON from...»).
TZ v1.1 + P7-note re-check — на месте (проверено ревьюером).

VERDICT: PASS

B6_REVIEW_DONE
