# TZ-РЕВЬЮ STRAYED B6 — E-19: восстановить продюсера

Роль: внешний ревьюер ТЗ (prism-reviewer). Все числа — из файлов на диске;
exec-проверки read-only (git/grep/python).

Проверяемый файл: `docs/dynamic/TZ_STRAYED_B6.md` (v1.0).
Runbook: `docs/dynamic/STRAYED_RUNBOOK.md`, задача B6 (строка 288): «git
log --follow по продюсеру v6; либо восстановить и перезапустить (тогда
run_one.sh + trackio), либо зафиксировать VOID с причиной; эталон 0.599965
и gate — из артефакта. Артефакт: results/exp19_provenance.json (found,
commit, sha256, rerun_path|void_reason)».
Карточка: `docs/strayed_experiments.md` «E-19 — Q5/метаданные» (строка 1651).

## Фокус (8 пунктов)
1. **Соответствие ранбуку/карточке**: TZ покрывает шаги B6 без пропусков;
   «НЕ в scope» не противоречит ранбуку.
2. **Факты предпрогона** (TZ §1/§2): сверить exec'ом:
   - commit 72a50df = 72a50df1b7db6beda536ec837300edc57c36d936
     (`git rev-parse`);
   - sha256 `git show 72a50df:experiments/exp19_destruction.py | sha256sum`
     = afb9b737e5e095b1b61afd258be5b70c7ea5a602fb13a57a1925d20cc9c2e152;
   - schema-match 72a50df = 10/14 (ключи: description, status, completed,
     dose_norm, exp16_baseline_bridge, baseline_bridge, baseline_KL,
     scenarios, ranking_by_damage, params — в скрипте; norm_dJ,
     norm_dJ_gauge, norm_dJ_diff, note — НЕ в скрипте);
   - `git log --all -S"norm_dJ" -- experiments/exp19_destruction.py
     experiments/e11_20/exp19_destruction.py` → 0 совпадений;
   - v6 (HEAD, 8b4b166) пишет «Dose sweep v6», `collapsed`, `doses`,
     `directions`, `collapse_threshold` (grep);
   - timeline: c2896e8 (08-31) → … → 72a50df (09-10) → 8b4b166 (09-13) →
     d9c9102 → d6ab76b (11-16 reorg) — даты и порядок (`git log --format`).
3. **Эталон/gate** (TZ §1.4): ref = 0.5999650210142136 —
   `results/exp16_readout_pull.json` baseline.bridge (exec); measured =
   0.599982738494873 — `results/exp19_destruction.json` baseline_bridge
   (exec); gate = |Δ| ≤ 0.05 → pass; params.base_bridge = 0.75 → fail
   (|0.5999827−0.75| = 0.15); 0.7543 — paper.md:597 (grep).
4. **Реран**: TZ честно фиксирует, что перезапуск = Kaggle TPU (note
   артефакта: «per-token Jacobian … TPU-viable (exp16/17/18 are not)»);
   local_cpu: infeasible — обоснование адекватно?
5. **Артефакт-формат** (TZ §3): покрывает ли ранбук-минимум (found, commit,
   sha256, rerun_path|void_reason)? Нет ли полей, которые TZ требует, но
   которые не могут быть вычислены disk-only?
6. **Приёмка** (TZ §4): воспроизводима ли каждый пунктом?
7. **Стоп-условие** (TZ §5): разумное (иначе found=false)?
8. **Противоречия внутри TZ**: числа в §2 (предпрогон) против §1 (метод) —
   согласованы? Нет ли «оптимистичных» утверждений без exec-базы?

## Формат
Файл `docs/dynamic/TZ_STRAYED_B6_REVIEW.md`: заголовок «TZ-РЕВЬЮ STRAYED
B6 (v1.0)», `VERDICT: PASS|REVISE|FAIL`, чек-лист 8 пунктов ✓/✗ + exec-
числа, «Замечания» (MAJOR/MINOR/NIT), финальный маркер `TZ_B6_REVIEW_DONE`
в КОНЦЕ файла. В конце вывода — `TZ_B6_REVIEW_DONE`.

ПРАВИЛА: только чтение + exec (git/grep/python read-only); числа — из
файлов; сомнение → в замечания; если TZ исполним как есть — PASS.
