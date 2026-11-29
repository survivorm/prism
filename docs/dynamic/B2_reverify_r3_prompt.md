# B2 r3 re-verify (лёгкая, ≤10 tool calls)

Ты — ревьюер. НЕ запускай selftest/прогон (исполнителем подтверждено: артефакт
р3 бит-в-бит совпадает с локом /tmp/b2_e3_r3.log). Только 8 чек-ов ниже,
каждый ≤30 с (grep/JSON-чтение).

## Файлы
- TZ: docs/dynamic/TZ_STRAYED_B2.md
- Ревью r1: docs/dynamic/B2_artifact_review.md
- Re-verify r2: docs/dynamic/B2_reverify.md (REVISE — NIT-3 log_md5)
- Скрипт: experiments/_audit_checks/b2_e3_scope_identity.py (r3)
- Артефакт: results/e3_scope_identity.json (r3)
- Сводка: docs/dynamic/STRAYED_B2_RESULT.md (r3)
- Лог прогона: /tmp/b2_e3_r3.log (RUN_RC=0, B2_DONE)

## Чек-и
1. **Машина**: machine = e3_scope_identity, machine_subrevision = **r3**
   (артефакт + сводка).
2. **NIT-3 r2-ревью закрыт**: в сводке «Провенанс» есть пометка про log_md5
   (log_md5=null, log не сохранён).
3. **НОВЫЙ (r3) — self-test HAAR**: в артефакте
   `self_test.random_orth_generator` = «np QR + per-column sign-fix
   (diag(R) >= 0) = HAAR…» (НЕ det-row-flip); `self_test_random_orth_cos`
   (или аналог) — mean_50_draws ≈ 0 (|mean| < 1e-2); скрипт: цикл дро —
   `Q, R = np.linalg.qr(...)` + `d = np.sign(np.diag(R))` + `Q = Q * d`
   (grep), старого `np.linalg.det(Q)`/`Q[0] = -Q[0]` в активном коде НЕТ
   (кроме референс-блока signlock_reference — он намеренно хранит старый
   генератор для провенанса дефекта).
4. **НОВЫЙ (r3) — signlock_note**: в артефакте есть
   `random_orthogonal_is_null.signlock_note` (finding + e3_unaffected +
   reference); `self_test.signlock_reference` — det_row_flip_mean15 < 0
   (систематически), per_column_fix_mean15 ≈ 0; сводка — секция
   «Ключевой результат: QR sign-lock (r3)» с обеими цифрами.
5. **Числа плеч бит-в-бит (r1/r2/r3)**: L0.with = -5.497136745802322e-09,
   L0.without = 0.62245824187994, L0.random = 1.000633418560028 —
   в артефакте (и сверка self_test-чисел артефакта со строкой лога
   /tmp/b2_e3_r3.log — bit-for-bit, это и есть проверка детерминизма).
6. **Вердикт**: scope_identity_learnedW_removed (артефакт + сводка).
7. **Проверки r2 не сломаны**: started_at строится от t0 (первые строки
   main); std_convention (ddof=0) на месте; e11c_ref-сплайс на месте;
   assert-ы на числа (abs(l0_wc) < 1e-7 и т.д.) не изменены.
8. **Канон не тронут**: git status --short по docs/paper.md, docs/ref-exp.md,
   docs/strayed_experiments.md — пусто.

## Формат (ФАЙЛ — ОБЯЗАТЕЛЬНО)
docs/dynamic/B2_reverify_r3.md:
  # B2 r3 — re-verify
  - Чек 1..8: PASS/FAIL (+ строка/значение)
  - Комментарий по sign-lock (если видно из артефакта): …
  VERDICT: PASS|REVISE
  B2_REVERIFY_R3_DONE

Ограничение: ≤10 tool calls. После записи файла — немедленный финальный
маркер в stdout.
