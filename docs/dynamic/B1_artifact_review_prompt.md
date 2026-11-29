# РЕ-ПОДТВЕРЖДЕНИЕ STRAYED B1 (r4) — закрытие замечаний r3-ревью

Роль: внешний ревьюер артефактов (prism-reviewer). Быстрая проверка
(≤10 tool-вызовов): предыдущее ревью (PASS_WITH_MINORS, 3 замечания)
проверено на r3; r4 — перепуск только с фиксами по этим замечаниям.
Проверить, что (a) фиксы применились, (b) числа не изменились.

Объект: `results/e2_argmin_stability.json` (machine e2_argmin_stability
**r4**), `experiments/_audit_checks/b1_e2_argmin_stability.py`,
`docs/dynamic/STRAYED_B1_RESULT.md`.

## Проверки
1. **machine_subrevision = r4**; script_sha256 = sha файла на диске
   (exec: sha256sum); started_at ≠ finished_at.
2. **Зам. 2 (мёртвый код)**: `from datetime import datetime, timezone`
   отсутствует; `pos_t` отсутствует (grep).
3. **Зам. 1 (diff-отчёт)**: в сводке секция «Отчёт о диффе» содержит вывод
   `git status --short` (блок ```...```), а не только прозу.
4. **Числа = r3 (бит-в-бит)**: stability_k64 = 1.0/1.0/1.0/0.933/1.0;
   flip_rate = 0.0/0.004/0.044/0.144/0.0 (±1e-9); verdict.status =
   argmin_stable; n_layers_pass_floor = 3; cross_check = 8.940696716308594e-08;
   summary — без литеральных скобок.
5. **Канон не тронут**: git status по paper.md/ref-exp.md/
   strayed_experiments.md — пусто.

## Формат
ПЕРЕЗАПИСАТЬ `docs/dynamic/B1_artifact_review.md`: заголовок «АРТЕФАКТ-
РЕВЬЮ STRAYED B1 (r4, ре-подтверждение)», VERDICT (PASS, если 1–5 ✓;
иначе REVISE с указанием), чек-лист ✓/✗, финальный маркер `B1_REVIEW_DONE`
в конце файла. В конце вывода — `B1_REVIEW_DONE`. Не больше 10 tool-вызовов.
