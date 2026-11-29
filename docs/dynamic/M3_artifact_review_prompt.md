# АРТЕФАКТ-РЕВЬЮ STRAYED M3 (гейт CL6, machine strayed_dead_links r1)

Роль: внешний ревьюер артефактов (prism-reviewer). Быстрые проверки
(≤15 tool-вызовов), только чтение + exec (git/grep/python read-only).

Объект:
- `results/_audit_checks/m3_dead_links.json` (machine strayed_dead_links **r1**)
- `experiments/_audit_checks/m3_strayed_dead_links.py`
- `docs/dynamic/STRAYED_M3_RESULT.md` (сводка, M3_DONE)
TZ: `docs/dynamic/TZ_STRAYED_M3.md` (v1.0; TZ-ревью —
`docs/dynamic/TZ_STRAYED_M3_REVIEW.md`: PASS 0 MAJOR/3 MINOR/3 NIT —
проверь закрытие в TZ и скрипте: MINOR-1 out-of-scope smoke-M3 в §0,
MINOR-2 цитатный контекст + ручная триажа в §1, MINOR-3 params_only в
§2/§3; NIT-2 isdir-чек, NIT-3 сид = первые 3 в сортированном порядке).

## Чек-лист
1. **Машина/провенанс**: machine=strayed_dead_links, machine_subrevision=r1;
   script_sha256 = sha скрипта на диске (exec); git_commit; started_at ≠
   finished_at; source_sha256 = sha docs/strayed_experiments.md (exec).
2. **Замыкание чисел**: total_refs=73 (74 уникальных минус 1 dir —
   exec: grep -oE | sort -u); 68 exists + 4 prefix + 1 missing = 73;
   dead_links = [results/jcache]; dir_refs=[results/e94/]; 63 .json:
   self_meta 14 + params_only 22 + no_self_meta 27 = 63 (exec Counter).
3. **MINOR-3 закрыт**: в скрипте SELF_META = (meta, sources, machine,
   provenance) — БЕЗ params (exec: grep); params_only = 22 (артефакт);
   в TZ §2/§3 — формулировка; в сводке — отдельный список.
4. **MINOR-2 (ложная ссылка)**: results/jcache — md-строка 1688 —
   цитата «каталога нет» (exec: grep -n); сводка помечает как
   ложную ссылку-ловушку + «ручная триажа заказчика обязательна».
5. **MINOR-1/NIT-2**: TZ §0 — out-of-scope smoke-M3 (exec: grep);
   скрипт — isdir-чек (exec: grep); dir_refs = [results/e94/].
6. **Spot-check (NIT-3: первые 3 в сортированном порядке)**:
   (a) results/_audit_checks/audit_checks.json — exists, self_meta True
   (meta) — вручную (keys); (b) results/_audit_checks/e45b_blocknull.json
   — exists, self_meta False — вручную (keys); (c)
   results/_audit_checks/null_registry.json — exists, self_meta True
   (machine) — вручную; + dead link — `ls results/jcache` (не существует).
7. **Sweep-сверка no_self_meta/params_only**: 5 случайных (первые 5) из
   каждого списка — keys вручную: no_self_meta — нет meta/sources/
   machine/provenance; params_only — есть params, нет остальных 4.
8. **Trackio**: run strayed_dead_links_r1 — status ok, rc 0, config
   (revision r1, script_sha 2bae8591…, model none); артефакт — от r1.
9. **Скрипт-качество**: CJK-гейт; без numpy/torch; ≤150 строк (exec:
   wc -l); dump_json_atomic; только чтение (RC=0 всегда — отчёт).
10. **Канон не тронут**: git status --short по docs/paper.md,
    docs/ref-exp.md, docs/strayed_experiments.md, docs/strayed_TZ.md —
    пусто.
11. **Сводка**: M3_DONE — последняя строка; вердикт
    `dead_links_1_49_no_self_meta` согласован с артефактом (1 + 27+22=49);
    «Таблица для заказчика» (3 пункта); промежуточные/spot-checks; git-блок.

## Формат
ФАЙЛ `docs/dynamic/M3_artifact_review.md`: заголовок, VERDICT
(MAJOR/MINOR/NIT счёт), чек-лист 1–11 ✓/✗ с exec-числами, замечания,
финальный маркер `M3_REVIEW_DONE` в конце файла. В конце stdout —
`M3_REVIEW_DONE`.
