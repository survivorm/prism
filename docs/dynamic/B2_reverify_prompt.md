# B2 r2 re-verify (лёгкая, ≤10 tool calls)

Ты — ревьюер. ВНИМАНИЕ: не пиши «58-чек-батареи», не запускай selftest
(он занимает ~300 с — это уже проверено исполнителем; не нужно).
Только 7 чек-ов ниже, каждый ≤30 с.

## Файлы
- TZ: docs/dynamic/TZ_STRAYED_B2.md
- Ревью r1 (ты его писал): docs/dynamic/B2_artifact_review.md
- Скрипт: experiments/_audit_checks/b2_e3_scope_identity.py
- Артефакт: results/e3_scope_identity.json
- Сводка: docs/dynamic/STRAYED_B2_RESULT.md

## Чек-и (grep/JSON-чтение, без прогонов):
1. **MINOR-1 закрыт**: в скрипте `started_at_str` строится от `t0`
   (time.strftime от t0 в начале main), а НЕ от момента сборки res.
   В артефакте `started_at` = начало прогона (2026-11-29T06:12:48+00:00),
   совпадает с trackio started_at.
2. **NIT-1 закрыт**: в артефакте/сводке есть явная пометка
   `std_convention = "ddof=0 (population)"`.
3. **NIT-2 закрыт**: e11c-числа (0.00764/0.00580/0.00544) имеют явный
   источник (docs/e11c_… или аналог) + пометка, что это НЕ результат B2,
   а только проверка порядка величин.
4. **NIT-3 закрыт**: в артефакте/сводке есть git-блок:
   script_sha f5ca9367…, git_commit 257842e, log_md5 (или пометка
   «md5 недоступен — log не пересоздан», если так).
5. **Числа бит-в-бит**: L0.with = -5.497136745802322e-09,
   L0.without = 0.62245824187994, L0.random = 1.000633418560028 —
   совпадают в артефакте И сводке.
6. **Вердикт**: scope_identity_learnedW_removed.
7. **Машина**: machine = e3_scope_identity, machine_subrevision = r2
   (в артефакте).

## Формат вывода (ФАЙЛ — ОБЯЗАТЕЛЬНО):
docs/dynamic/B2_reverify.md:
  # B2 r2 — re-verify
  - Чек 1..7: PASS/FAIL (+ строка/значение)
  - Комментарий по 2 FAIL предыдущего прогона (если видно из артефакта:
    selftest-значения — см. артефакт; исполнителем подтверждено бит-в-бит
    совпадение с fresh seed-0 прогоном): …
  VERDICT: PASS|REVISE
  B2_REVERIFY_DONE

Ограничение: ≤10 tool calls. После записи файла — немедленный финальный
маркер в stdout.
