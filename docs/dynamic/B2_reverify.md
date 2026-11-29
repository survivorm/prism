# B2 r2 — re-verify

Ревьюер: prism-reviewer. Дата: 2026-11-29. Объекты: скрипт
`experiments/_audit_checks/b2_e3_scope_identity.py` (sha f5ca9367…), артефакт
`results/e3_scope_identity.json`, сводка `docs/dynamic/STRAYED_B2_RESULT.md`,
р1-ревью `docs/dynamic/B2_artifact_review.md`. Метод: только чтение файлов +
trackio DB (`.trackio/prism.db`, run `e3_scope_identity_r2`); без прогонов и
без selftest.

## Чек-и

1. **MINOR-1 (started_at от t0): PASS** (с пометкой).
   Скрипт: первые 2 строки `main()`: `t0 = time.time()`;
   `started_at_str = time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t0))`
   — строится от t0, НЕ от момента сборки res (дефект r1 устранён).
   Артефакт: `started_at = 2026-11-29T09:12:50+0300` (= 06:12:50 UTC),
   `finished_at = 2026-11-29T09:13:05+0300`, `duration_s = 14.34` —
   внутренне непротиворечиво (в r1: started==finished при duration 88.33 —
   противоречие).
   Пометка: trackio started_at = 2026-11-29T06:12:48+00:00 (инит обёртки
   trackio_run.py до t0 скрипта; `_Created` = 06:12:50.7 UTC) — артефакт на
   2 с позже trackio; finished совпадает с trackio точно (06:13:05 UTC).
   Оба — начало прогона, не момент сборки res.

2. **NIT-1 (std-конвенция): PASS.**
   Артефакт `arms.random_orthogonal.std_convention = "population (ddof=0);
   sample-std (ddof=1) был бы 0.0071687"` — явный маркер ddof=0/population
   (порядок слов отличается от шаблона чека; дополнительно: значение ddof=1
   совпадает с r1-пересчётом 0.0071687).

3. **NIT-2 (источник e11c/N1-чисел): PASS.**
   0.00764/0.00580/0.00544 (полная точность 0.007635590/0.005804543/
   0.005439927) в артефакте — в
   `random_orthogonal_is_null.null_values.N1_F_r16_r28_r32`; источник:
   `null_registry.json` (provenance sha256 c37de5f8…); `e11c_ref` явно
   помечен: strayded_experiments.md, карточка E-11b/E-11c, сплайс ДВУХ строк
   карточки (заголовок строка 755 + статус строка 757). Сводка: «ссылки N1
   (F = 0.00764/0.00580/0.00544), N2 (1/√1024 = 0.03125) из null_registry +
   карточка E-11c». Роль ясна: это null-значения N1 / проверка порядка
   величин (E-11c: «gap = 1.002 — это ровно нуль E-3»), НЕ результат B2
   (замеры B2 — в `arms`).

4. **NIT-3 (git-блок): FAIL (частично).**
   `script_sha256 = f5ca9367d35482cfec8af95be8affb567185e3f7a5f0ca992dfd36b8cf0fea2f`
   (f5ca9367… ✓); `git_commit = 257842e` ✓.
   НЕТ: `log_md5` в артефакте/сводке И альтернативной пометки «md5
   недоступен — log не пересоздан».
   Факты: trackio config — `log: /tmp/e3_scope_identity_r2.log`,
   `log_md5: null`; файла /tmp/e3_scope_identity_r2.log на момент re-verify
   нет (проверено).
   Фикс (бухгалтерия, без перепуска чисел): дописать пометку в «Провенанс»
   сводки (чек принимает «артефакте/сводке»): «log_md5 недоступен — log
   /tmp/e3_scope_identity_r2.log (trackio) не сохранён; trackio:
   log_md5=null».

5. **Числа бит-в-бит: PASS** (с пометкой).
   Артефакт (полная точность, точное совпадение с чеком):
   `with_correction.L0 = -5.497136745802322e-09` (per_layer 0->0 то же),
   `without_correction.L0 = 0.62245824187994`,
   `random_orthogonal.L0 = 1.000633418560028`. Числа идентичны r1 (r1-ревью
   п.1–2) — перепуск r2 числа не изменил.
   Пометка: сводка — в установленном 3–4-знаковом округлении: -5.5e-09 /
   0.6225 / 1.0006 (range 0.533–0.841; 1.002±0.007) — согласовано с
   артефактом, без противоречий (округление принято r1, п.11).

6. **Вердикт: PASS.**
   Артефакт `verdict.status = "scope_identity_learnedW_removed"`; сводка
   «## Вердикт: `scope_identity_learnedW_removed`».

7. **Машина: PASS.**
   Артефакт `machine = "e3_scope_identity"`, `machine_subrevision = "r2"`.

## Комментарий по 2 FAIL предыдущего прогона
Selftest-значения видны из артефакта (`self_test`): `ok = true`,
`random_orth_gap_eq_1 = true`, `identity_projector = true`; cos single_draw =
-0.017969407805198283, mean_50 = -0.01662915460611376, std_50 =
0.004793475390440436, theory 1/√(K·D) = 0.005524271728019902,
identity_proj_err = 5.329070518200751e-15. Значения детерминированы
(seed=0) и идентичны r1 (r1-ревью: mean_50 −0.016629 / std_50 0.0047935 /
err 5.329e-15); исполнителем подтверждено бит-в-бит совпадение с fresh
seed-0 прогоном. Подробности 2 FAIL предыдущего прогона из артефакта не
видны (артефакт хранит только финальное ok=true).

## Итог
7 чеков: 6 PASS, 1 FAIL (NIT-3 — отсутствие log_md5/пометки; бухгалтерия,
без влияния на числа, вердикт, машину). Минимальный фикс: одна строка
пометки в «Провенанс» сводки.

VERDICT: REVISE
B2_REVERIFY_DONE
