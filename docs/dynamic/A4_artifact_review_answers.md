# Ответ на артефакт-ревью STRAYED A4 (docs/dynamic/A4_artifact_review.md,
VERDICT: PASS, 1 MINOR + 2 NIT)

Принято. Все замечания закрыты:

- **MINOR (n_positions у sent-среза = 2019 вместо 2077):** баг
  `N - (n_sent if name != "all" else 0)` — формула давала N − n_sent и для
  sent, и для nonsent. Исправлено: `{"all": N, "nonsent": N - n_sent,
  "sent": n_sent}[name]`. Рерун r3 (машина e30_pr_abs r3): n_positions sent =
  2077 во всех 5 слоях; числовые поля бит-идентичны r1 (G1 diff = 0.0 —
  статистики среза были верны, ошибочно была только метка n_positions).
- **NIT (TZ §2.6/docstring: 4.627 вместо 4.5534):** TZ §2.6 — «4.5534 ≤ 5
  (JSON med; 4.6 — округление карточки)»; docstring скрипта — 4.5534.
- **NIT (docstring «r1» при r2):** docstring — «Machine: e30_pr_abs r1
  (revизии через --subrevision; r2 — фикс note, r3 — фикс n_positions sent,
  числовые поля бит-идентичны r1 в обоих случаях)».

r1-файл сохранён: results/e30_pr_abs_recalc_r1.json; текущий = r3.
Провенанс: script_sha r1/r2/r3 = 0c8b7abc / d99ba410 / 68eefe78; trackio
runs e30_pr_abs_r1/r2/r3.

A4_ARTIFACT_REVIEW_ANSWERS_DONE
