# B2 r3 — re-verify

Лёгкий re-verify STRAYED B2 r3 (без прогонов; детерминизм — сверка артефакта со
строкой лога /tmp/b2_e3_r3.log).

- **Чек 1 (машина): PASS.** Артефакт `results/e3_scope_identity.json`:
  `machine = "e3_scope_identity"`, `machine_subrevision = "r3"`. Сводка:
  «Machine: **e3_scope_identity r3**».
- **Чек 2 (NIT-3 r2, log_md5): PASS.** В сводке, секция «Провенанс»:
  «log_md5 недоступен — trackio записал log_md5=null (лог /tmp/e3_scope_identity_r2.log
  не сохранён на момент re-verify; r3: аналогично, trackio config log_md5=null)».
- **Чек 3 (self-test HAAR): PASS.** Артефакт: `self_test.random_orth_generator` =
  «np QR + per-column sign-fix (diag(R) >= 0) = HAAR; математически то же, что
  exp3_ablation (torch QR + diag(R) >= 0 fix)» — без det-row-flip.
  `self_test_random_orth_cos.mean_50_draws = -0.001911120699160939` → |mean| = 1.91e-3 < 1e-2.
  Скрипт `b2_e3_scope_identity.py`:96-97 — цикл дро `Q, R = np.linalg.qr(rng.standard_normal(...))`
  + `d = np.sign(np.diag(R))` (Q = Q*d). Старого `np.linalg.det(Q)`/`Q[0] = -Q[0]` в активном
  коде нет: единственный `np.linalg.det` — строка 124, внутри намеренного референс-блока
  `signlock_reference` (строки 123–131).
- **Чек 4 (signlock_note): PASS.** Артефакт: `random_orthogonal_is_null.signlock_note`
  содержит finding + e3_unaffected + reference. `self_test.signlock_reference`:
  `det_row_flip_mean15 = -0.015059122645913118` (< 0, систематически),
  `per_column_fix_mean15 = -0.0003873457082529707` (≈ 0). Сводка: секция
  «Ключевой результат: QR sign-lock (r3)» с обеими цифрами (−1.51e-02 / 15 дро и
  −3.87e-04 / 15 дро; референс 40 дро −1.67e-2±7.6e-4 vs −1.5e-3±9.8e-3 (SE)).
- **Чек 5 (плечи бит-в-бит): PASS.** Артефакт: L0.with = -5.497136745802322e-09,
  L0.without = 0.62245824187994, L0.random = 1.000633418560028 — совпадают с заданными
  значениями и со строками 13–15 лога /tmp/b2_e3_r3.log бит-в-бит. Self-test-числа
  (log строка 8): cos_value -0.0023224396688960734, mean50 -0.001911120699160939,
  std50 0.006582397716464069, theory_sd 0.005524271728019902 — тоже бит-в-бит с
  артефактом ⇒ детерминизм подтверждён (р3 = р2-лок).
- **Чек 6 (вердикт): PASS.** Артефакт `verdict.status = "scope_identity_learnedW_removed"`;
  сводка «## Вердикт: `scope_identity_learnedW_removed`».
- **Чек 7 (r2-проверки не сломаны): PASS.** Скрипт: `t0 = time.time()` (строка 156, первые
  строки main), `started_at_str = strftime(..., localtime(t0))` (строка 157);
  `std_convention` «population (ddof=0)» (строка 234) на месте; `e11c_ref`-сплайс
  (строка 254) на месте; числовые assert-ы без изменений: `assert abs(l0_wc) < 1e-7`
  (строка 179), `assert 0.5 < l0_wo < 0.75` (строка 180).
- **Чек 8 (канон не тронут): PASS.** `git status --short docs/paper.md docs/ref-exp.md
  docs/strayed_experiments.md` — вывод пуст (чисто).

**Комментарий по sign-lock (из артефакта):** детект реальный и изолированный:
r1/r2-генератор self-test (np QR + flip одной строки при det<0) попадает в Householder
sign-lock — Q[0,0] = −|A₀₀|/‖A₀‖ всегда ≤ 0, диагональ Q смещена отрицательно (76%
диагональных ≤ 0 при D=256), E[cos(J·Rᵀ,J)] ≈ −1.7e-2 — в 20+ раз больше SE
сэмплирования (SE 7.6e-4). Fix (per-column sign-fix, diag(R) ≥ 0) даёт −3.9e-4 ≈ 0.
Числа E-3 не затронуты: exp3_ablation.py использует torch QR + per-column sign-fix = HAAR
(багфикс v6 F7), 1.002±0.007 не смещены; biased-генератор существовал только в self-test
скрипта B2. Аудит репо: единственный потребитель biased-паттерна — этот скрипт.

VERDICT: PASS

B2_REVERIFY_R3_DONE
