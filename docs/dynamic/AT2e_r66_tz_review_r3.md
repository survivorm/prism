# Ревью ТЗ r6.6 — РАУНД 3 (верификация m3/n3/n4)

## Читано (файлы на диске, sha256)
- TZ: `docs/AT2e_prereg.md` — sha256
  `494976949c6d0bd308b1226fce8cc656f5b5ebaf4bff4b868991639e1b843e2c`
  (working tree; r6.6-блок строки 586–664).
- Ревью раунда 2: `docs/dynamic/AT2e_r66_tz_review_r2.md` — sha256
  `d39be2aecd89449f074a5747a2968133de99a2f714f1513cbcef899c3e5f4e01`,
  `VERDICT: REVISE` + маркер `TZ_R66_REVIEW_R2_DONE` (m3 + n3 + n4).
- Промт раунда 3: `docs/dynamic/AT2e_r66_tz_review_r3_prompt.md` — sha256
  `422f869c2f9caf9f6eabe782e420358c5caf9b0d48f97960b637066569e27501`.
- Генератор: `experiments/at2/at2e_artifact_summary.py` — sha256
  `8e090c8ad50b64489b2eb01956abcc3f95d9415d1d773c64221c314895941865`
  (working tree; diff vs HEAD = +128/−2 = net +126, тот же, что в раунде 2).
- Сводка: `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5_summary.json` — sha256
  `18ca91aafb5cf2378b632df6851d318675f8a4ecbae2cbb8b2bc8df77c253e0c`
  (2263 строки — идентично замеру раунда 2; файл не менялся с раунда 2).
- Артефакт: `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.json` — sha256
  `f4099e0c3bc576e639b52faa7fe1f37c5c8e87ed2b5e0e37cdd569a2fd8880a4`.
- `docs/ref-exp.md` — sha256
  `1c714c5acc6fc0d3f28ea82860796aa393cb1541f8c6cc78a1d2a869efcd8f67`
  (r6.6-строка 1988: «f7cbc3d-сводка была pre-block версией» — корректно).

## Проверенные факты (git / артефакт, не из прозы)
- **m3-факт (git):** `git show f7cbc3d:results/AT2e_t4_main_r65_pulled/
  at2e_s1_r6_5_summary.json` — 1956 строк, sha256
  `26da936011a2cd9e58f2b10815bd215e2bd650e7a90f30eaf688dc28abf145f3`,
  **0 вхождений `sham_fpr`/`qfut`** (grep). Working-tree-сводка — 2263 строки
  (= 1956 + 307), **содержит** `run_summary.sham_fpr` (20 per_record) и
  `run_summary.qfut` (14 per_cell). Т.е. TZ-сказание «Сводка в f7cbc3d —
  pre-block версия (БЕЗ sham_fpr/qfut); перегенерация — no-op относительно
  working-tree-файла» — ПРАВДИВО по git.
- **Имена полей (TZ (г) vs сводка, побайтово):** per-cell `sham_fpr.per_record`
  = {A_real, max_A_sham, A_real_gt_max_sham, A_Q, cos_real, cos_Q,
  would_be_1d_pass_sham, real_tprime_no_steps, n_sham} — ровно список TZ (строка
  625); global `sham_fpr` = {cos_gate_r65=0.24865531420989737, cos_sham_n=60,
  cos_gate_scope (GLOBAL p90), n_cells=20, A_Q_distribution {min=0, median=0,
  max=0, n=20}, n_AQ_ge75, all_AQ_zero=True, h1_check, m3_convention} — ровно
  список TZ (строки 628–630); `qfut.per_cell` = {qfut_pct, would_be_qfut_co}
  (14), global = {n_primary_found_sho=14, n_qfut_pass=14, n_qfut_pct_100=14,
  saturated=True, note} — ровно список TZ. `n_cos_sham` нигде нет (grep TZ —
  пусто).
- **n4-факт (кодовые строки):** `cos_sham_note` на диске ровно в 3 местах с
  заявленными номерами: `experiments/at2/AT2e.py:2780`,
  `experiments/kaggle_at2e/at2e_t4_main.py:2813`,
  `experiments/kaggle_at2e/at2e_t4_canary.py:2813` (grep -n) — код НЕ изменён
  (фикс — r6.7 по TZ (в)).
- **Вердикты не пересчитаны:** артефакт `verdicts` = 10F+4SHO+2NT
  (n_found=10, n_sho=4, n_not_testable=2), global SCRATCHPAD_CANDIDATE, final
  ARCHITECTURE — идентичны `run_summary` сводки (f4099e0c-артефакт не менялся,
  сводка byte-identical замеру раунда 2 → верификация «0 mismatch» раунда 2
  остаётся в силе).

## Статус замечаний раунда 2

- **m3 — ЗАКРЫТ.** Ложные фразы «byte-identical с f7cbc3d» / «уже закоммичена в
  f7cbc3d» УБРАНЫ из TZ (grep по TZ: единственное вхождение f7cbc3d — новая
  фактическая строка 635). Новая формулировка (TZ (г), строки 634–636) совпадает
  с требуемой в раунде 2: «Сводка в f7cbc3d — pre-block версия (БЕЗ
  sham_fpr/qfut); перегенерация — no-op относительно working-tree-файла;
  r6.6-коммит включает перегенерированную сводку (с r6.5-блоками) + генератор
  ((ж))». Факт подтверждён git (см. выше). (ж) (строки 654–657) не тронут:
  «Коммит r6.6 включает experiments/at2/at2e_artifact_summary.py (+126 строк:
  r6.5-блоки + allow_nan=False)» — согласованно.
- **n3 — ЗАКРЫТ.** TZ (г) строка 625: `sham_fpr.per_record` (было `sham_fper`).
  `sham_fper` в TZ/генераторе/сводке — 0 вхождений (grep по docs/+experiments/:
  встречается только в самих ревью/промт-файлах как описание NIT).
- **n4 — ЗАКРЫТ.** TZ (в) (строки 618–621): «Строка note в `AT2e.py`/
  `at2e_t4_main.py`/`at2e_t4_canary.py` (ВСЕ 3: AT2e.py:2780, at2e_t4_main.py:
  2813, at2e_t4_canary.py:2813) исправляется для следующего прогона (r6.7),
  сейчас — только TZ-фиксация». Все 3 файла + номера строк — проверены по коду
  (grep -n, см. выше).

## Регрессия (проверено)
1. **r6.5-артефакт не модифицирован:** sha256 f4099e0c… неизменён (перегенерация
   сводки не задевает артефакт; сводка byte-identical замеру раунда 2).
2. **0.3-гейт-драйвер и T4-обёртки не тронуты:** `git diff HEAD --
   experiments/at2/AT2e.py experiments/kaggle_at2e/` = пусто. Единственный код r6.6-скапа —
   `experiments/at2/at2e_artifact_summary.py` (report-only, net
   +126, diff идентичен замеру раунда 2).
3. **T4 не запускается:** артефактов *r6_6* нет (find по репо — пусто); в
   pulled-каталоге задета только сводка.
4. **Вердикты не пересчитываются:** см. «Проверенные факты» — идентичны
   `verdicts` артефакта.
5. **m1 не откатился:** TZ (г) строки 623–624 «блоки УЖЕ в working tree, +126
   строк, незакоммиченны — закоммитить в r6.6» + строки 634–635 «Перегенерация
   … — верификация (чистая функция, 0 mismatch с артефактом)» + (ж) строки
   654–657 (коммит включает генератор).
6. **m2 не откатился:** генератор строка 1123 `print(json.dumps(res, …,
   allow_nan=False))` и строка 1126 `json.dump(res, f, …, allow_nan=False)` —
   allow_nan=False в print И file.
7. **n1 не откатился:** TZ (г) строки 628–630: `cos_sham_n` (=60),
   `A_Q_distribution` {min, median, max, n} — имена совпадают со сводкой;
   `n_cos_sham` — 0 вхождений.
8. **n2 не откатился:** промт r1 пункт 4 (строка 20): «в HEAD — БЕЗ r6.5-полей;
   r6.6 — в working tree уже добавлены sham_fpr/qfut-блоки, +126 строк,
   незакоммиченны» — премисса «генератор сейчас БЕЗ r6.5-полей» не вернулась.
9. **CJK-гейт:** 0 CJK-символов в TZ, ref-exp.md, генераторе, сводке.
10. **Синтаксис генератора:** `python3 -m py_compile` — OK.

## Замечания (НЕ блокирующие, не новые дефекты)
- **Остаток f7cbc3d-сказания в разовых промт-файлах (вне скапа m3):**
  `AT2e_r66_tz_review_prompt.md` строка 21 («сводка с ними уже закоммичена в
  f7cbc3d») и `AT2e_r66_tz_review_r2_prompt.md` строки 17/38 («byte-identical с
  f7cbc3d») — устаревшие. Это файлы-задачи раундов 1/2 (не входят в r6.6-коммит —
  состав задан (ж): сводка + TZ + генератор; docs-hygiene — удаление >48ч), и
  фикс m3 в раунде 2 был явно ограниченный «1 строка, TZ (г)». Риск m3
  (r6.6-коммит без перегенерированной сводки) снят: (г)+(ж) теперь непротиворечивы
  и фактичны. Править не требуется; при закрытии эксперимента промты удаляются.
- **Чужой WIP в working tree:** в `git diff HEAD` есть файлы других экспериментов
  (AT0_2b/AT3/AT0-сторы, tools/*) — не часть r6.6-правок. При r6.6-коммите
  staged-набор = r6.6-файлы (TZ + генератор + сводка + ref-exp.md по (ж));
  на дефект r6.6 это не влияет.

## Итог
Все 3 замечания раунда 2 (m3/n3/n4) закрыты требуемыми формулировками и
подтверждены фактами (git: f7cbc3d-сводка 26da9360 без sham_fpr/qfut, 1956
строк; working-tree 18ca91aa = +307 с блоками; кодовые строки note — ровно 3
файла с заявленными номерами). Регрессий нет: артефакт/драйвер/вердикты не
тронуты, m1/m2/n1/n2 не откатились, CJK/py_compile чисты.

VERDICT: PASS
m3 — закрыт (TZ (г) строки 634–636: f7cbc3d-сказание заменено фактом «pre-block версия (БЕЗ sham_fpr/qfut); no-op относительно working-tree; коммит включает сводку + генератор»; git-факт подтверждён: 26da9360/1956 без блоков vs 18ca91aa/2263 с блоками)
n3 — закрыт (TZ (г) строка 625: `sham_fpr.per_record`; `sham_fper` в TZ/генераторе/сводке — 0 вхождений)
n4 — закрыт (TZ (в) строки 618–621: ВСЕ 3 файла с номерами AT2e.py:2780, at2e_t4_main.py:2813, at2e_t4_canary.py:2813 — сверено grep -n по коду)

TZ_R66_REVIEW_R3_DONE
