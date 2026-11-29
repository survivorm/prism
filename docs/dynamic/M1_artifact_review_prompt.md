# АРТЕФАКТ-РЕВЬЮ STRAYED M1 (гейт CL3, machine strayed_params_check r1)

Роль: внешний ревьюер артефактов (prism-reviewer). Быстрые проверки
(≤15 tool-вызовов), только чтение + exec (git/grep/python read-only).

Объект:
- `results/_audit_checks/params_check.json` (machine strayed_params_check **r1**)
- `tools/strayed_params_check.py` (финальный скрипт)
- `docs/dynamic/STRAYED_M1_RESULT.md` (сводка, M1_DONE)
TZ: `docs/dynamic/TZ_STRAYED_M1.md` (**v1.1**; TZ-ревью —
`docs/dynamic/TZ_STRAYED_M1_REVIEW.md`: REVISE 1 MAJOR/5 MINOR/7 NIT —
проверь закрытие всех 13 в TZ v1.1 и скрипте).

## Чек-лист
1. **Машина/провенанс**: machine=strayed_params_check, machine_subrevision=r1;
   script_sha256 артефакта = sha tools/strayed_params_check.py на диске
   (exec); git_commit = HEAD; started_at ≠ finished_at; device cpu (disk-only).
2. **Замыкание чисел**: scanned=72, with_relevant_fields=57, len(checks)=107,
   mismatches=[] (RC=0 согласован); 107 = 2 pass + 0 mismatch + 105
   inconclusive (exec: Counter по (field,status)); dead_param_candidates=[].
3. **MAJOR-1 закрыт**: в скрипте layers — строгие паттерны (L-префикс /
   стрелка; голые числа НЕ слои — exec: grep `_layer_ids`); в TZ §2 —
   формулировка; e2_argmin_stability.json: layers status=pass, actual
   [6,12,18,22,23] (без ложных 8/32/64/128).
4. **MINOR-2 закрыт**: AST — 4 типа узлов (Name/Attribute/keyword/Constant-str)
   (exec: grep ast_used); exp6_nulls_power:n_samples и e2_argmin_stability:layers
   — ast_used=true (пре-ревью кандидаты сняты).
5. **MINOR-3/4/5 (TZ)**: run-name-допущение зафиксировано; зависимости полный
   список (hashlib/subprocess/dump_json_atomic); лимит ≤300 строк
   (exec: wc -l tools/strayed_params_check.py ≤ 300).
6. **MINOR-6 (spot-checks в сводке)**: (a) e2_argmin_stability layers —
   пересчитай вручную (строгие L-ключи, рекурсия ≤4) — [6,12,18,22,23];
   (b) exp01_coherence_v6.pinned.json n_samples=8 — inconclusive
   (n_docs/n_positions/n_draws = None, точных list'ов нет — вручную).
7. **NIT-7/8/9/10/11 закрыты** (TZ): token_set-тип; RC-приоритет (RC=2
   первым); знаменатель RC=2 = все 283; K/k-политика; n_samples-приоритет
   (точные имена первее substring — exec: порядок в check_n_samples).
8. **Trackio**: run `strayed_params_check_r2` — status ok, rc 0, config
   (revision r2, script_sha 386b209d…, model none); артефакт — от r2-прогона
   (script_sha256 артефакта == 386b209d…); r1-прогон помечен
   «не засчитывается» (сводка + TZ).
9. **Скрипт-качество**: CJK-гейт; без numpy/torch (exec: grep import);
   dump_json_atomic; RC-логика (2→1→0); только чтение (нет open('w') мимо
   dump_json_atomic).
10. **Канон не тронут**: git status --short по docs/paper.md, docs/ref-exp.md,
    docs/strayed_experiments.md, docs/strayed_TZ.md — пусто.
11. **Сводка**: M1_DONE — последняя строка; таблица 107 = 2/0/105;
    «Строки для заказчика» (mismatch'ов нет); промежуточные прогоны
    зафиксированы; git-блок.

## Формат
ФАЙЛ `docs/dynamic/M1_artifact_review.md`: заголовок, VERDICT
(MAJOR/MINOR/NIT счёт), чек-лист 1–11 ✓/✗ с exec-числами, замечания,
финальный маркер `M1_REVIEW_DONE` в конце файла. В конце stdout —
`M1_REVIEW_DONE`.
