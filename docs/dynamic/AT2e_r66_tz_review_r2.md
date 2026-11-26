# Ревью ТЗ r6.6 — РАУНД 2 (верификация REVISE-фиксов)

## Читано (файлы на диске, sha256)
- Ревью раунда 1: `docs/dynamic/AT2e_r66_tz_review.md` — sha256
  `72c12b4135d8a5188d795bdee55f25b561d85b360b721840d804092e92715d79`,
  `VERDICT: REVISE` + маркер `TZ_R66_REVIEW_DONE` (M1 + m1 + m2 + n1 + n2).
- Источник MINOR/NIT: `docs/dynamic/AT2e_artifact_review_r65.md` — sha256
  `538398e1ed5920117fa6abefb210ecf121eb81893fc10065429306ec1e6402db` (совпадает с
  заявленным), `VERDICT: PASS` + маркер `AT2E_ARTIFACT_REVIEW_R65_DONE`; состав
  замечаний: 1) MINOR — summary отсутствует; 2) MINOR — «21×3=63» vs 60;
  3) MINOR — m2 A_real = A_transfer (величина пула); 4) NIT — cos_sham_note «~63».
- TZ: `docs/AT2e_prereg.md` (working tree, +98/−… vs HEAD; r6.6-блок строки 595–664,
  правки r6.5 (б) строки ~511–522 и ~536–545).
- Генератор: `experiments/at2/at2e_artifact_summary.py` (working tree: +128/−2 =
  net +126 строк vs HEAD; единственный изменённый файл в `experiments/at2/`).
- Сводка: `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5_summary.json` (working tree,
  sha256 `18ca91aafb5cf2378b632df6851d318675f8a4ecbae2cbb8b2bc8df77c253e0c`,
  2263 строки, mtime 08:08 — перегенерация).
- Артефакт: `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.json` — sha256
  `f4099e0c3bc576e639b52faa7fe1f37c5c8e87ed2b5e0e37cdd569a2fd8880a4` (неизменен,
  mtime 00:12 — до перегенерации).
- Промты: `docs/dynamic/AT2e_r66_tz_review_prompt.md` (r1, обновлён),
  `docs/dynamic/AT2e_r66_tz_review_r2_prompt.md`.
- `docs/ref-exp.md` — r6.6-строка (строка 1975) + Коммиты/Доки (строки 2068–2090).

## Проверенные факты (пересчёт из артефакта / git, не из прозы)
- Перегенерация (копия артефакта в /tmp, working-tree-генератор, rc=0): вывод
  **побайтово идентичен working-tree-сводке кроме поля `artifact`** (чистая
  функция); **0 mismatch с артефактом**: cos_gate_r65 = 0.24865531420989737 = p90
  пересчёта по 60 cos_sham (точно); cos_sham_n = 60 (пересчёт n = 60: 20 клеток ×
  3); A_Q = 0.0 для всех 20; A_real c3/c11 = 0.072747/0.002791 (= A_transfer,
  real_tprime_no_steps=True, len(traj)=0); gain_tprime c3/c11 = 171.5396/346.0601;
  max A_sham = 137.9654 (все 20 клеток); qfut 14/14 (n_primary_found_sho=14,
  saturated=True); вердикты 10F+4SHO+2NT, global SCRATCHPAD_CANDIDATE, final
  ARCHITECTURE — идентичны `verdicts` артефакта.
- **Git-факт по сводке (важно для m3):** версия, закоммиченная в f7cbc3d/HEAD
  (sha256 `26da936011a2cd9e58f2b10815bd215e2bd650e7a90f30eaf688dc28abf145f3`,
  1956 строк), **НЕ содержит sham_fpr/qfut** (ключи run_summary кончаются
  pos_robustness/effort_test). Working-tree-сводка = f7cbc3d-версия + 307 строк
  (ровно блоки sham_fpr + qfut), т.е. **НЕ byte-identical с f7cbc3d**. Сводка с
  r6.5-блоками в git ещё НЕ закоммичена; r6.6-коммит обязан её включить (TZ (ж) —
  именно так и говорит).
- `git diff HEAD -- experiments/at2/AT2e.py experiments/kaggle_at2e/` = пусто
  (0.3-гейт-драйвер и T4-обёртки не тронуты).
- CJK-гейт: 0 CJK-символов в `docs/AT2e_prereg.md`, `docs/ref-exp.md`,
  `experiments/at2/at2e_artifact_summary.py`, сводке, обоих промтах.
- `python3 -m py_compile experiments/at2/at2e_artifact_summary.py` — OK.
- `cos_sham_note` «~63» на диске: `AT2e.py:2780`, `at2e_t4_main.py:2813`,
  `at2e_t4_canary.py:2813` — код НЕ изменён (по TZ (в) — фикс строки r6.7, сейчас
  только TZ-фиксация; артефакт не перепускается).

## Статус замечаний раунда 1

- **M1 — ЗАКРЫТ.** r6.6-блок атрибутирует строго по файлу ревью (sha 538398e1):
  «3 MINOR + 1 NIT … MINOR-1 (summary отсутствует), MINOR-2 («21×3=63» vs 60),
  MINOR-3 (m2-формулировка A_real), NIT (cos_sham_note «~63»)» (строки 598–603).
  (а) = настоящий MINOR-2 (63→60, recovery=0, НЕ do-fit; GLOBAL p90 — часть этого
  фикса, «p90 всех наличествующих cos_sham»); (б) = настоящий MINOR-3 (A_real =
  A_transfer = λ(v*(t);t′)/λ(B0max;t′), c3/c11 = 0.0727/0.0028, 0 шагов,
  gain_tprime 171.5/346.1 > max A_sham 137.97, величина пула явна); (в) = настоящий
  NIT (cos_sham_note «~63»: authorit. cos_sham_n=60, note устарел, код — r6.7).
  Фантомные атрибуции (GLOBAL p90 как «MINOR-3», machine_subrevision как «NIT-4»)
  устранены; machine_subrevision в TZ — только как провенанс (r6.5 (е), r6.6 (ж)).
  r6.5 (б) m2-примечание переписано (строки ~511–522: «A_real — это A_transfer …
  НЕ «значение t′-старта» … Величина пула явная (фикс MINOR-3)»); cos_gate-строка —
  «GLOBAL p90 … факт r6.5: recovery = 0 ⇒ n = 20×3 = 60 cos_sham (правка MINOR-2 …)»
  (строки ~536–545); «21×3 = 63» в TZ остался только как помеченное
  предположение/атрибуция. Все числа сверены с артефактом (см. выше).
- **m1 — ЗАКРЫТ** (по требуемым формулировкам; остаток — см. m3). (г): «блоки УЖЕ в
  working tree, +126 строк, незакоммиченны — закоммитить в r6.6» + «Перегенерация …
  — верификация (чистая функция, 0 mismatch с артефактом)» (строки 620–621, 631–633);
  (ж): «Коммит r6.6 включает experiments/at2/at2e_artifact_summary.py (+126 строк:
  r6.5-блоки + allow_nan=False) — иначе закоммиченная сводка невоспроизводима из
  закоммиченного кода (обрыв провенанса, p.10)» (строки 651–653).
- **m2 — ЗАКРЫТ.** Строка 1123: `print(json.dumps(res, ensure_ascii=False,
  indent=1, allow_nan=False))`; строка 1126: `json.dump(res, f, ensure_ascii=False,
  indent=1, allow_nan=False)` — allow_nan=False в print И file (фикс-вариант
  «1 строка: print + file», принятый в раунде 1; artifact_io не требуется).
- **n1 — ЗАКРЫТ.** TZ (г): `cos_sham_n` (=60), `A_Q_distribution {min, median, max,
  n}` (строки 626–628) — ровно имена генератора (`"cos_sham_n"`, `"A_Q_distribution"
  {min, median, max, n}`) и сводки; «n_cos_sham» нигде нет (TZ + генератор — grep
  пусто). (Опечатка `sham_fper` в том же списке — отдельный NIT n3.)
- **n2 — ЗАКРЫТ.** Промт (r1) п.4 теперь: «в HEAD — БЕЗ r6.5-полей; r6.6 — в working
  tree уже добавлены sham_fpr/qfut-блоки, +126 строк, незакоммиченны» (строка 20) —
  премисса «генератор сейчас БЕЗ r6.5-полей» устранена (HEAD vs working tree
  разделены). (В том же пункте осталась ложная f7cbc3d-фраза — см. m3.)

## Новые замечания (скан применённых фиксов)

### MINOR
- [m3, TZ (г), провенанс] **Ложное утверждение о f7cbc3d-сводке в том же абзаце,
  который m1 чинил.** Строки 632–633: «Перегенерация … (чистая функция, 0 mismatch
  с артефактом; **byte-identical с уже закоммиченной сводкой f7cbc3d, no-op — сводка
  с r6.5-блоками уже закоммичена в f7cbc3d**)» — неверно по git: f7cbc3d/HEAD-сводка
  (sha256 26da9360…, 1956 строк) НЕ содержит sham_fpr/qfut; working-tree-сводка
  (18ca91aa…, 2263 строки) = +307 (ровно эти блоки). Перегенерация — no-op
  относительно working-tree-файла (проверено: идентична кроме поля `artifact`),
  но НЕ относительно f7cbc3d; сводка с блоками в git ещё не закоммичена. Фраза
  противоречит (ж) того же блока («Новые артефакты r6.6 = перегенерированная
  at2e_s1_r6_5_summary.json + обновлённый TZ + генератор»). Источник — ложное
  утверждение раунда 1 в секции «Читано» («закоммичен в f7cbc3d … в working tree не
  модифицирован»), перенесённое в TZ-фикс и оба промта (r1 п.4 «сводка с ними уже
  закоммичена в f7cbc3d»; r2 п.3 «byte-identical с f7cbc3d»). Риск: если фразе
  поверить, r6.6-коммит может не включить перегенерированную сводку — именно тот
  обрыв провенанса, который m1 устранял. **Фикс (1 строка, TZ (г)):** заменить
  f7cbc3d-сказуемое фактом: «сводка в f7cbc3d — pre-block версия (без
  sham_fpr/qfut); перегенерация — no-op относительно working-tree-файла (0 mismatch
  с артефактом); r6.6-коммит включает перегенерированную сводку + генератор ((ж))».
  ref-exp.md корректен («перегенерирован в r6.6: r6.5-блоки sham_fpr/qfut», «[этот
  коммит: … + перегенерация сводки]») — править не нужно.

### NIT
- [n3, TZ (г)] `sham_fper.per_record` (строка 623) — транспозиция; имя поля в
  генераторе/сводке `sham_fpr` (следующая строка 626 — `sham_fpr` — верно). Фикс: 1
  слово. (Тот же класс, что n1: claim самообъясняющий, фактические имена полей.)
- [n4, TZ (в), на план r6.7] «Строка note в AT2e.py/at2e_t4_main.py исправляется …
  (r6.7)» — та же строка cos_sham_note есть и в `experiments/kaggle_at2e/
  at2e_t4_canary.py:2813` (плюс AT2e.py:2780, at2e_t4_main.py:2813). Фикс r6.7
  обязан закрыть все 3 файла, иначе canary оставит устаревший note. Не блокирует
  r6.6 (кодовик — r6.7).

## Регрессия (проверено)
1. **r6.5-артефакт не модифицирован:** sha256 f4099e0c… неизменён; mtime 00:12
   (до перегенерации 08:08).
2. **Verdict-машина r6.5 не меняется:** `git diff HEAD` по AT2e.py/kaggle_at2e —
   пуст; единственный код в диффе — `experiments/at2/at2e_artifact_summary.py`
   (report-only, net +126). 0.3-гейт-драйвер не тронут.
3. **T4 не запускается:** артефактов *r6_6* нет; в pulled-каталоге задет только
   summary (08:08).
4. **Вердикты не пересчитываются:** сводка 10F+4SHO+2NT / SCRATCHPAD_CANDIDATE /
   ARCHITECTURE = `verdicts` артефакта (побайтово по полям).
5. **CJK-гейт:** 0 CJK во всех файлах правки.
6. **Синтаксис генератора:** py_compile OK.
7. **Перегенерация:** чистая функция — byte-identical working-tree-сводке кроме
   поля `artifact`; 0 mismatch с артефактом (p90 точно, n=60, A_real, gain_tprime,
   max A_sham, A_Q=0×20, qfut 14/14). «Byte-identical с f7cbc3d» — НЕВЕРНО (m3).

## Итог
Все 5 замечаний раунда 1 закрыты по требуемым формулировкам и подтверждены
мерами (артефакт/git). Но в TZ (г) осталось (и в промты перенесено) ложное
провенанс-сказание о f7cbc3d — тот же класс дефекта (p.8/p.10), который m1
устранял; правится 1 строкой ДО r6.6-коммита. Плюс 2 NIT.

VERDICT: REVISE
M1 — закрыт (TZ строки 598–664: (а) MINOR-2, (б) MINOR-3, (в) NIT — атрибуция по файлу sha 538398e1; фантомов нет)
m1 — закрыт (TZ (г) строки 620–633 + (ж) строки 651–653; остаток — m3)
m2 — закрыт (генератор строки 1123/1126: allow_nan=False в print и file)
n1 — закрыт (TZ (г) строки 626–628 = имена генератора: cos_sham_n, A_Q_distribution {min, median, max, n})
n2 — закрыт (промт r1 строка 20: HEAD vs working tree разделены)
m3 (новый MINOR) — открыт: TZ (г) строки 632–633 «byte-identical с … f7cbc3d / уже закоммичена в f7cbc3d» — ложно (f7cbc3d-сводка 26da9360 без sham_fpr/qfut; 18ca91aa = +307)
n3 (новый NIT) — открыт: TZ (г) строка 623 «sham_fper» → «sham_fpr»
n4 (новый NIT) — открыт: TZ (в) — r6.7-фикс note обязан покрыть и at2e_t4_canary.py:2813

TZ_R66_REVIEW_R2_DONE
