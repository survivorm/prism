# АРТЕФАКТ-РЕВЬЮ STRAYED B5 + Q1

Роль: внешний ревьюер артефактов (prism-reviewer). Проверять АКТУАЛЬНЫЕ файлы на
диске (sha256 в промте). Итог — файл `docs/dynamic/B5_Q1_artifact_review.md`
с VERDICT (PASS/REVISE/FAIL) и финальным маркером `B5_Q1_REVIEW_DONE` в конце
вывода И файла.

## Контекст
Runbook: `docs/dynamic/STRAYED_RUNBOOK.md` (задачи B5 №24, Q1 №29).
- B5: E-18 — объявить незавершённым. Требования: артефакт-манифест с
  `status="incomplete"`, перечнем `before`-значений и того, что отсутствует;
  НЕ трогать карточку — выдать точный список строк в сводке.
- Q1: E-33r — в `results/exp33r_fixp_L23.json` поле `verdict` заменить на пару
  `verdict_original` (дословно) + `verdict_current` (с пометкой ревизии) через
  НОВЫЙ файл `results/exp33r_fixp_L23_r2.json` (стор не перепускать) + короткий
  `*_note.md` в `results/`.

## Проверяемые файлы (sha256 — пересчитать и сверить)
1. `experiments/_audit_checks/b5_exp18_incomplete.py` (скрипт B5)
2. `results/exp18_incomplete_manifest.json` (артефакт B5)
3. `docs/dynamic/STRAYED_B5_RESULT.md` (сводка B5)
4. `experiments/_audit_checks/q1_e33r_verdict_remark.py` (скрипт Q1)
5. `results/exp33r_fixp_L23_r2.json` (артефакт Q1)
6. `results/exp33r_fixp_L23_r2_note.md` (note Q1)
7. `docs/dynamic/STRAYED_Q1_RESULT.md` (сводка Q1)
8. источники: `results/exp18_logit_kd.json`, `results/exp17_lora_distill.json`,
   `results/exp16_readout_pull.json`, `results/exp33r_fixp_L23.json` (НЕНАРУШЕН),
   `docs/strayed_experiments.md` (карточки E-18/E-33r), `docs/ref-exp.md`
   (блок E-33r, постскрипт E-33r.2).

## Чек-лист
### B5
1. Манифест: `status="incomplete"`; `reason` содержит все 3 факта (comparison
   null / missing before / degenerate formula) — каждый сверить с фактическими
   данными источников (exec: python).
2. `degenerate_check`: формула bridge = sum(bridge[p] for p in shared) −
   bridge[shared[0]] = 0 и kl = 0 при len(shared)=1 — воспроизвести вычислением
   на фактических данных exp17/exp18.
3. Провенанс: sha256 источников в манифесте совпадают с фактическими
   (sha256sum).
4. Сводка: точные строки для заказчика существуют (проверить каждую строку
   grep'ом: paper.md:84, paper.md:81/88, strayed_experiments.md ~1630,
   ref-exp.md — отсутствие ссылок).
5. Карточка/paper НЕ изменены скриптом (git status / git diff).
6. Скрипт: assert-ы соответствуют фактам; dump_json_atomic; маркер B5_DONE.

### Q1
1. `results/exp33r_fixp_L23.json` НЕ ИЗМЕНЁН: sha256 совпадает с git-версией
   (`git hash-object` или sha256sum из git show).
2. `exp33r_fixp_L23_r2.json`: тот же контент (все ключи layers/meta/depth/
   negative_control/verdict_gains идентичны источнику), кроме verdict →
   verdict_original + verdict_current + verdict_remark + verdict_provenance +
   machine/machine_subrevision/store/meta_q1.
3. `verdict_original` — ДОСЛОВНО совпадает с `verdict` источника (exec-сверка).
4. Числа в `verdict_current` и `verdict_provenance` = фактическим полям
   источника (Δ_gain −1.2696, Δ_raw 0.289, Δ_gf 1.567, Δ_fixP 0.152 — exec).
5. `verdict_current` согласован с постскриптом E-33r.2 в ref-exp.md
   (структура = (gauge-моды) × (per-position p_t); не «лист в gauge»).
6. note.md: содержит строки для заказчика + факт «docs/Exp33r2.md отсутствует
   в репозитории» (проверить: `ls docs/Exp33r2.md`).
7. Скрипт: assert-ы, dump_json_atomic, маркер Q1_DONE.

## Формат ответа
`docs/dynamic/B5_Q1_artifact_review.md`: заголовок, VERDICT (PASS/REVISE/FAIL),
чек-лист с ✓/✗ и exec-доказательствами (числа!), список замечаний (MAJOR/MINOR/
NIT), финальный маркер `B5_Q1_REVIEW_DONE`.

ПРАВИЛА: только чтение + exec-проверки (без мутаций); все числа — из файлов;
сомнение → зафиксировать в замечаниях, не додумывать.
