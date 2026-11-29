# АРТЕФАКТ-РЕВЬЮ STRAYED B6 (E-19: продюсер exp19, machine r1)

Роль: внешний ревьюер артефактов (prism-reviewer). Быстрые проверки
(≤15 tool-вызовов), только чтение + exec (git/grep/python read-only).

Объект:
- `results/exp19_provenance.json` (machine exp19_provenance **r1**)
- `experiments/_audit_checks/b6_exp19_provenance.py`
- `docs/dynamic/STRAYED_B6_RESULT.md` (сводка, B6_DONE)
TZ: `docs/dynamic/TZ_STRAYED_B6.md` (**v1.1**; TZ-ревью —
`docs/dynamic/TZ_STRAYED_B6_REVIEW.md`, re-check — `docs/dynamic/
TZ_STRAYED_B6_RECHECK.md` (REVISE, P7 — note провенанса в §1.6, ПРАВИЛА
ПРИМЕНЕНЫ; проверь их наличие в TZ)).

## Чек-лист
1. **found/commit/sha256**: found=true; commit =
   72a50df1b7db6beda536ec837300edc57c36d936 (exec: `git rev-parse`);
   sha256 = afb9b737e5e095b1b61afd258be5b70c7ea5a602fb13a57a1925d20cc9c2e152
   (exec: `git show 72a50df:experiments/exp19_destruction.py | sha256sum`).
2. **Идентификация продюсера (ключевое!)**:
   - артефакт `results/exp19_destruction.json` закоммичен в git;
   - текущая версия на диске **бит-в-бит** = версия из 72a50df
     (exec: `git show 72a50df:results/exp19_destruction.json | sha256sum`
     == sha256 диска);
   - ранняя версия (3da4486) — status=partial (эволюция подтверждена);
   - schema-match: 10/14, missing = [norm_dJ, norm_dJ_gauge, norm_dJ_diff,
     note]; tied-коммиты (2ef1efa/beeaaf9/3da4486/72a50df) +
     tie_resolution = коммит артефакта.
3. **Ручные поля**: `git log --all -Snorm_dJ --
   experiments/exp19_destruction.py experiments/e11_20/exp19_destruction.py`
   → 0 совпадений (exec); manual_evidence ссылается на сообщение 72a50df
   («reconstruct JSON from log (device crash)»).
4. **Эталон/gate**: ref = 0.5999650210142136 (exec:
   results/exp16_readout_pull.json baseline.bridge); measured =
   0.599982738494873 (exec: exp19 baseline_bridge); Δ ≈ 1.77e-05 ≤ 0.05
   → gate=pass; params.base_bridge = 0.75 → gate=fail (Δ ≈ 0.15);
   объяснение (0.7543 — финал exp16 v1, paper.md:597) — grep.
5. **v6 (HEAD)**: description «Dose sweep v6», keys collapsed/directions —
   grep; «ни одного ключа артефакта» — сверить (ожидаемо: общие
   description/params могут совпасть — проверить, что содержательные
   ключи (dose_norm, ranking_by_damage, collapsed…) НЕ в v6).
6. **rerun_path**: platform=kaggle TPU; local_cpu=infeasible + причина
   (цитата note); decision=заказчик; params (pair 31_23, K 256, dose 0.1,
   n_samples 4, base_bridge 0.599965).
7. **Провенанс**: machine=r1; script_sha256 = sha на диске;
   artifact_exp19.sha256 = sha exp19 на диске; started/finished;
   git_commit.
8. **Сводка**: B6_DONE; timeline 11 коммитов; spot-check 5 чисел =
   артефакт; «Строки для заказчика» (карточка E-19 п.1–3; paper:89/801/597;
   ref-exp:1360/1364); git status-блок.
9. **Канон/store не тронуты**: git status по paper.md/ref-exp.md/
   strayed_experiments.md/results/exp19_destruction.json — чистые.
10. **Скрипт**: CJK-гейт; dump_json_atomic; assert-ы (grep); мёртвый код.

## Формат
ПЕРЕЗАПИСАТЬ `docs/dynamic/B6_artifact_review.md`: заголовок, VERDICT,
чек-лист ✓/✗ с exec-числами, замечания (MAJOR/MINOR/NIT), финальный маркер
`B6_REVIEW_DONE` в конце файла. В конце вывода — `B6_REVIEW_DONE`.
