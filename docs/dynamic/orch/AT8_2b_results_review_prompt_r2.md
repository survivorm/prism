# Промт: внешнее ревью AT8_2b результатов — РАУНД 2

Ты — независимый ревьюер результата эксперимента AT8_2b (prism, /home/survivor/work/prism).
Раунд 1 (`docs/AT8_2b_results_review_r1.md`, VERDICT: REVISE, 10 находок N1–N10) закрыт:
исправлена машина (r1b → **r1c**), прогнан disk-only reanalysis, доки обновлены,
ответы по всем находкам + возражения — в `docs/AT8_2b_results_review_r1_answers.md`.
Твоя задача — **раунд 2**: проверить реализацию r1c, перепроверить ключевые числа,
**проверить возражения ответчика** (он мог оспорить часть раунда 1 — проверь, что
справедлив он или ревьюер) и найти НОВЫЕ дефекты. Петля идёт до PASS.

## Канон-файлы (sha256 — сверить первым делом)

| Файл | sha256 (16+) |
|---|---|
| `experiments/at8/AT8_2b.py` (машина r1c, 1866 стр) | b863bd01… |
| `results/AT8/AT8_2b.json` (claim r1c) | 6681b81d… |
| `results/AT8/AT8_2b.r1b.json` (r1b-claim, сохранённый) | f47a2c46… |
| `results/AT8/AT8_2b_manifest.json` | 66ed7366… |
| `results/AT8/AT8_2b_manifest.r1b.json` | e6146126… |
| `results/AT8/AT8_2b_store.json` (12.1 MB, НЕ перепускался) | 4a2328bf… |
| `docs/AT8_2b_TZ.md` (v1.6) | 63d5a6b0… |
| `docs/AT8_2b_results.md` | fb9c9754… |
| `docs/AT8_2b_results_review_r1.md` | ff870483… |
| `docs/AT8_2b_results_review_r1_answers.md` | 60dd56a1… |
| `docs/AT8_2b_review_r6.md` (пре-рег-раунд 6, переименован из AT8_2_review.md) | fb8dc46c… |

## Разрешённые действия

- read/grep/python-пересчёты из `results/AT8/AT8_2b_store.json` (read-only);
- один файл-результат: `docs/AT8_2b_results_review_r2.md`;
- НЕ запускать машину, НЕ `--reanalysis`, НЕ `--test-synth`, НЕ новые форварды;
- сомнение, чего нет в этом промте или в файлах → STOP + запись в NOTES (секция
  конца файла), не додумывать.

## Шаги

1. **Провенанс.** sha256 всех кан-файлов (таблица выше). Манифест:
   `machine=r1`, `machine_subrevision=r1c`, `script_sha256` = sha скрипта на диске,
   `claim_sha256` = sha claim, `prev_claim_sha256` = f47a2c46… (r1b),
   `store_file_sha256` = 4a2328bf… (не изменился). Вердикт в claim =
   `NO_2B_SPECIFIC_EFFECT`.

2. **Реализация 10 находок r1 (N1–N10) — по одной, «где/что/проверено?».**
   - N1: `manifest.full_run.wall_s = null`, `wall_source` начинается с «lost»;
     wall 14 s релаунч-лога НЕ опубликован.
   - N2: `manifest.prev_claim_sha256` = f47a2c46…; r1b-claim физически сохранён
     (`AT8_2b.r1b.json`).
   - N3: D2-нота в манифесте — «лог/стор» + trackio-provenance.
   - N4: `claim.cross_store.provenance` — smoke (pre-main), inherited per TZ §10.2 /
     F6-r6.
   - N5 (косметика): TZ-формулировка «анти-консервативен» — в ответах заявлено,
     что это про σ_L/σ_S-отношение, а правка TZ отложена в v1.7. Проверь, что ответ
     содержателен (не «принято» без разбора) и что в `docs/AT8_2b_results.md`
     блок чувствительности REP: δ n16-only ≈ 0.051632 (не fires), n2-only ≈
     0.043733 (fires), 4.5% сид-риск, «эффект >δ на 8/14 доках, нуль 2/14».
   - N6: `docs/AT8_2_review.md` больше не существует; `docs/AT8_2b_review_r6.md`
     существует и заканчивается маркером REVIEW_R6_DONE; ссылок на старый путь
     в доках (AT8_2b_results.md, ref-exp.md, PLAN.md, TZ) — нет (git-история —
     не считать).
   - N7 (косметика): «машина r1/r1c» — согласованно в results-доке и ref-exp.md.
   - N8: claim/manifest/decision — валидный JSON без NaN/Infinity (grep
     `NaN\|Infinity`); скрипт: все `json.dump` — `default=float`.
   - N9 (косметика): claim r1b (f47a2c46) упомянут как сохранённый в
     `docs/AT8_2b_results.md`.
   - N10: `claim.shuffle_table` — НЕ пустой: 140 записей (L2/S1/S2/S1p/S2p × 4 дока ×
     2 дозы); L2-записи `max_gram9 = 16`, S* — ≤ 1; `claim.gates` содержит
     S_stimulus и S_shuffle (full-run-факты 28/28, 112/112). Проверь по коду:
     таблица теперь читается из ТОП-УРОВНЯ стора (не `__config__`), и reanalysis
     пересобирает gates с фактами.

3. **Числовой путь (пересчёт из стора, как в раунде 1 — не доверяй claim):**
   7 пар near/far (E_phr, REP, e_spec1, e_spec2, e_null, N_PHR, N_perm) vs claim
   (≤1e-6); алгебра E_phr = e_spec1 − e_spec2 + e_null; δ per-контраст на своей
   наблюдаемой (E_phr → norm_delta@n2, REP → cos_raw@n16, пуллинг 14 док × 2 дозы);
   дерево вердикта → NO_2B_SPECIFIC_EFFECT; теги {DOSE_FLAT, CALIBRATION_WARN,
   layer-теги}. Идентичность r1b→r1c: все ЧИСЛОВЫЕ поля `AT8_2b.r1b.json` и
   `AT8_2b.json` равны (отличия — только machine_subrevision, shuffle_table,
   gates, cross_store.provenance).
   Дополнительно (новое в r2): **δ dose-split** из стора — per-dose δ для REP
   (n16-only и n2-only) и проверка заявленных в results-доке 0.051632 / 0.043733
   (до 6 знаков); per-doc: сколько доков имеют эффект REP > δ_REP (заявлено 8/14)
   и сколько доков имеют N_perm > δ_REP (заявлено 2/14).

4. **Возражения ответчика (главное отличие r2 от r1).** В
   `docs/AT8_2b_results_review_r1_answers.md` ответчик оспорил три числа
   ревьюера раунда 1. Проверь каждое из стора:
   (a) «8/14 доков» — это пер-доковый **эффект** REP, а не нуль N_perm
   (по нулю — 2/14); (b) 4.5% (9/200 сидов doc-bootstrap CI_low(REP near, n16) >
   δ) — сид-чувствительность на тех же данных, НЕ type-I (type-I требует
   симуляции под H0; 4.5% > 2.5% номинала); (c) расстояние δ от null-mean —
   ≈7–10 SE (не 5.8). Если хоть одно возражение неверно — это НАХОДКА.
   Также проверь его «самонайденный» баг (shuffle_table читался из `__config__`):
   действительно ли в r1b-claim (f47a2c46) `shuffle_table` был пустым и исправление
   не изменило чисел.

5. **Согласованность доков**: `docs/AT8_2b_results.md` (claim 6681b81d, машина
   r1/r1c, CHANGELOG r1/r1b/r1c, блок чувствительности, артефакты),
   `docs/ref-exp.md` (карточка AT8_2b: claim, r1c, чувствительность, ревью),
   `PLAN.md` (блок AT8_2b: DONE-строка внешнего ревью). Числа доков = числам
   claim/стора.

6. **Само-аудит машины r1c (AGENTS-чеклист):** ветки/guard'ы в изменённых местах
   (reanalysis-путь: чтение shuffle_table, gates-факты, default=float); каскад
   фиксов (все json.dump — default=float; нет NaN); артефакт ≠ stdout. Ищи
   случайные «мелочи» в r1c-патчах.

7. **Новые находки** — любые, где угодно.

## Формат

Файл `docs/AT8_2b_results_review_r2.md`:
- шапка: раунд 2, модель ревьюера, sha256 всех кан-файлов (фактические);
- §1 провенанс (OK/NOT);
- §2 N1–N10 по одной (принята/не принята/частично + где проверено);
- §3 числовой путь (таблица пересчётов);
- §4 возражения ответчика — по одному: «справедлив ответчик / справедлив ревьюер r1 /
  оба частично» с числами из стора;
- §5 доки; §6 само-аудит машины; §7 новые находки;
- каждая находка: где / что / почему / чинить (блокер/правка/косметика);
- секция NOTES (сомнения, STOP'ы) — можно пустая;
- финал: **VERDICT: PASS | REVISE | FAIL** (PASS = ни блокеров, ни правок),
- последняя строка файла: `REVIEW_R2_DONE`
