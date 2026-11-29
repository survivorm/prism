# Ответ на ревью STRAYED A5 (TZ: docs/dynamic/TZ_STRAYED_A5_REVIEW.md — PASS,
1 MINOR + 3 NIT; артефакт: docs/dynamic/A5_artifact_review.md — PASS, 1 NIT)

Принято, всё закрыто (рерун v2-r2, числовые поля слоёв бит-идентичны v2-r1):

- **MINOR (TZ-ревью): weighted-ветка `se_hc3_canonical` не была протестирована
  через саму функцию (self-test проверял формулу ручной сборкой).**
  Добавлен check `hc3_w2_fn_eq_manual`: равномерные w=2 — функция
  `se_hc3_canonical(w_wls=2.0)` обязана совпасть с ручной сборкой при wv=2
  (1e-12). Self-test: True. Прод-путь (W=I) не затронут.
- **NIT (TZ-ревью 1): A/C — строки без чисел в артефакте.** Согласовано: A/C
  не пересчитываются (не зависят от SE) — их числа живут в
  `results/exp32r3_layer_profile.json` (a_vs_ESG_cos_tail: L23 = 0.992 — (C)
  не требуется; d3-профили — (A) gauge-наследование). В TZ §1 зафиксировано
  «зафиксированы из layer_profile, не пересчитываются»; источник — в
  `store.layer_profile` артефакта.
- **NIT (TZ-ревью 2): нет assert cluster>=HC3 в проде.** Добавлен guard
  (runbook п.4): `assert se_c[1] >= se_h[1] - 1e-12` на каждом слое —
  скрипт падает, а не печатает другое число.
- **NIT (TZ-ревью 3): формулировка «32×4–69=1004».** TZ поправлен: «G=32
  документа, 4–69 позиций на документ, итого 1004 на слой».
- **NIT (артефакт-ревью): self_test.detail.G=30 — G синтетики, не прод-G=32.**
  Переименован в `G_synthetic` (чтобы не путать с прод-G=32 в слоях).

Провенанс: r1 = results/exp32r_hc3_v2_r1.json (script_sha 301a6f43), r2 =
results/exp32r_hc3_v2.json (script_sha 03403389); trackio runs
e32r_hc3_v2_r1/r2. Вердикт v2-r2 = v2-r1: B_old 0/6 (WITHDRAWN), B_hc3 5/6,
B_cluster 4/6 (окончательный); L23: HC3 p=0.0129 (значим) vs cluster p=0.0806
(не значим).

A5_REVIEW_ANSWERS_DONE
