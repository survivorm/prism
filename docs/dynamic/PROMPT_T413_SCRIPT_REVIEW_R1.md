# PROMPT: T4.1-3 скрипт — ревью R1 (headless, obleth/ngenix-llm:low)

Ты — независимый ревьюер экспериментального скрипта (disk-only, CPU, без GPU).
Задача: **experiments/t4/t4_1_filter_null_cos.py** (817 строк, sha256[:16] =
`4b1d3ef950a4fa6a`, в /home/survivor/work/prism) против ТЗ
`docs/TZ_add_4-8.md` **v1.6-2** (§4.5 «T4.1-3 — cos-space фильтр-нуль» +
«Erratum v1.6-2 (a)-(e)» + §4.3 «три РАЗНЫХ объекта» + §4.4 п.8).

## ШАГ 0 (первым действием)
`cat /home/survivor/work/prism/docs/dynamic/PROMPT_T413_SCRIPT_REVIEW_R1.md`

## Контекст (почему этот скрипт существует)
T4.1-2 (`experiments/t4/t4_1_filter_null.py`, артефакт
`results/e64/T4_1_FILTER_NULL.json`, машина t4_1-filter-null-r1 1.1) null-тестировал
**алгебраический** C(k) (C_dot) на B=200 Фурье-суррогатах (сид-расписание
`default_rng(20261218 + d·200 + b)`). Вердикт: исход (ii) «C_dot велик и >
фильтр-нуля» опровергается; W16 k=1..8 системно ниже null-медианы (пятый исход).
Но доказательство T4 (A5: «cross(k=1) = −0.461 больше любого канала; плато k≥9»)
живёт в ДРУГОМ объекте (§4.3: cross_med_resid — двойные медианы косинусов
тангенциальных направлений; «−0.461 НЕ является прогнозом для C_dot»).
T4.1-3 = cos-space половина фильтр-нуля: тот же А5-объект + машинный C_cos
null-тестируются на ТЕХ ЖЕ суррогатах (paired-дизайн).

## Факты (не перепроверяй то, что уже измерено)
- Smoke-прогон (--smoke, 2 дока, B=20) пройден: self-test (a)-(g) PASS,
  G8′ max = 1.859e-16, артефакт /tmp/t413_smoke/T4_1_FILTER_NULL_COS_smoke.json
  + маркер T4_1_FILTER_NULL_COS_DONE.
  Ключевые числа smoke: (a) headline cross(k=1) = −0.460602 (|Δ| = 1.74e-07),
  round-репликация A5-style = −0.4607/0.5355 точно; (b) anchor D1 = 0.0;
  (c1) surrogate-детерминизм = 0.0; (c2) paired real C(k) vs T4_1_FILTER_NULL.json
  = 0.0 на 64 дока × W{4,16} × k=1..24; (d) S_x rel vs max-bin = 1.752e-16;
  (e) G8′ random = 2.082e-17; (f) G11 max_dropped = 0; (g) degenerate: 31/31 dropped.
- Pre-run замер (не smoke, 21.12): полный B=200 sample для wiki_0 W∈{4,16}
  max|Δ| dot-null агрегатов vs T4_1_FILTER_NULL.json = 0.000e+00 (побитово) ⇒
  сид-расписание и fourier_surrogate совпадают с T4.1-2.
- Ядро: `prism/core/masplit.py` (ma_cross_term: поля R/R_s/R_r/C/C_dot/C_cos +
  g8p_worst), `prism/core/surrogates.py` (fourier_surrogate),
  `prism/core/field.py` (smooth_ma, sha256_file). Читай их.
- A5 pipeline (источник AST-сплайнов): `experiments/e61_70/exp64_A5_thread.py`
  (dcurve, smooth_ma) и `experiments/e61_70/exp62_batt_lib.py` (curve_u) —
  оба закоммичены, shas в пинах скрипта (G1′).

## КРИТИЧЕСКИЙ математический контекст (проверь САМ — центр раунда)
1. **A5-объект.** `curve_u(u, ones)`: V[t] = (U[t+1] − ⟨U[t+1],U[t]⟩·U[t])/‖·‖
   (тангенциальное направление: следующая строка минус проекция на предыдущую;
   строки с ‖Vo‖ ≤ 1e-6 отбрасываются — G11). `dcurve(V)`: по k = 1..24 —
   median_t cos(V[t], V[t+k]) (строки V уже unit-norm; dcurve перенормирует — no-op).
   **Три РАЗНЫХ уровня, не смешивать** (TZ §4.5 T4.1-3):
   - per-doc: cross_doc(k,W) = medcos_t(Vu)_k − medcos_t(Vs)_k − medcos_t(Vr)_k;
   - pool-level headline (САМ A5-объект): cross_headline(k) = med_ok(full)_k −
     med_ok(smooth)_k − med_ok(resid)_k — медиана по ок-пулу на КАЖДЫЙ канал
     ОТДЕЛЬНО, потом разность. НЕ медиана по-доковых разностей.
   Измерено до прогона: full-precision ok36 headline cross(k=1) = −0.460602;
   A5_thread.json summary cross[0] = −0.4607 (4-знаковое округление);
   median per-doc cross(k=1) = −0.460103 (ДРУГОЙ агрегат).
   Твоё задание №1: независимо перепроверь, что скрипт считает именно
   double-median (headline_of: np.median по докам на каждый канал, затем разность),
   и что self-test (a) round-репликация воспроизводит A5-style
   (per-doc значения → round(·,4) → медиана на канал → разность → round(·,4))
   и даёт −0.4607/0.5355, а НЕ round(median full-precision) (который даёт −0.4601).
2. **Headline null.** B=200 пул-уровневых реализаций: для b = 0..199 взять b-й
   суррогат каждого дока ок-пула (seed = BASE + d·200 + b — то же расписание,
   что и у per-doc nulls) и по ним double-median по ок-пулу. Проверь, что
   main() делает именно это (head_b[b] = headline_of(cv_b по b-му суррогату
   каждого дока)) и что b-индекс не смешивается с d-индексом (seed = BASE_SEED
   + d_idx*N_SURR + b, где d_idx = позиция дока в ПОЛНОМ списке из 64 — не в
   smoke-списке; в smoke names = names_all[:2] сохраняет оригинальные индексы).
3. **Paired-дизайн.** Скрипт НЕ регенерирует dot-статистику заново для вердикта —
   он сверяет: (c2) real C(k) всех 64 доков бит-идентичен T4_1_FILTER_NULL.json;
   paired-null check (только full-режим, B=200): dot-null агрегаты wiki_0
   (mean/std/p05/p95, W∈{4,16}, k=1..24) vs тот же артефакт. Оцени: достаточно
   ли сверки на ОДНОМ доке (wiki_0) для вывода «те же реализации», или нужен
   полный 64-док-контроль? (Данные: pre-run замер B=200 wiki_0 = 0.0 побитово.)
4. **Семантика null на суррогате.** Машинный статистик (C_cos) считается на
   суррогате КАК ЕСТЬ (строки не unit-norm) — как в T4.1-2 для C; A5 pipeline
   нормирует строки ВНУТРИ curve_u (часть процедуры). Real: u unit-norm
   (row-renorm при загрузке, как в A5/T4.1-1/T4.1-2). Это осознанное решение TZ
   («Машинный статистик — на суррогате как есть (как в T4.1-2); A5 pipeline
   нормирует строки внутри curve_u (часть процедуры, применяется одинаково к
   real и surrogates)»). Найди ли это несимметрию: на real строки unit-norm
   (curve_u-ренорм = no-op), на суррогате curve_u-ренорм НЕ no-op ⇒ cos-space
   статистика на суррогатах измеряет «А5-процедура применена к суррогату»,
   а не «та же статистика на данных с теми же S_x». Это корректная семантика
   фильтр-нуля (процедура фиксирована, данные — generic) или дефект?
5. **Ratio при null_mean ≈ 0.** cross_doc_ratio = real/null_mean, None если
   mean == 0. Проверь каскад потребителей None (per_doc_aggregates, loopy_split,
   _pos_block): нет ли None−None / None-сравнения / median([None])?

## Задания
1. Математика A5-объекта и double-median агрегации (см. контекст 1):
   независимая проверка. Ошибки = MAJOR.
2. Headline null-конструкция (контекст 2): b/d-индексы, ок-пул, seed schedule.
   Ошибки = MAJOR.
3. Paired-дизайн (контекст 3): достаточность одного дока для сверки;
   корректность skip в smoke (B=20 — подмножество B=200 ⇒ агрегаты
   правомерно различаются — это эффект подмножества, не рассхождение сидов;
   pre-run замер B=200 = 0.0).
4. Семантика null на суррогате (контекст 4): оценка + аргумент.
5. Ratio/None каскад (контекст 5).
6. Соответствие ТЗ v1.6-2 §4.5 T4.1-3: объекты (cross_doc/cross_headline/C_cos),
   W∈{4,16}, k=1..24, ключевые позиции K1(k=1)/K2(k=16 + smooth dip)/K3(band
   k=9..24), исходы (α)/(β)/(γ) для K1, loopy-сплит secondary, G1′-пины (7 shas),
   имя машины t4_1-cos-filter-null-r1 / subrevision 1.0, артефакт-поля,
   trackio, measurement-only (status = NOT_INTERPRETED).
7. Гейты: self-test (a)-(g) — достаточны ли они как «гейт операций, ответ по
   которым известен заранее» (RULES_EXPERIMENT 11d)? Есть ли пропущенный
   known-answer? (Напр.: dcurve на известном входе? G8′ на cos-space
   статистике не применим — это dot-space тождество.)
8. Девиации от TZ: (i) self-test в smoke-режиме гоняется на ПОЛНОМ пуле
   (64 дока), а не на smoke-сужении — обосновано (якорь (a) = ok36)?
   (ii) K2_smooth_dip null = пул-уровневая b-распределение med_ok(smooth_b(k=16))
   — TZ называет его «дескриптором», скрипт считает full distribution — ок?
   (iii) W4-дескрипторы считаются на суррогатах полностью (TZ: «Остальные
   (k=2..8, W=4) — дескрипторы») — перерасход или обязанность?
9. Процесс: G7 (коммит до прогона — скрипт ещё не коммичен, это следующий шаг),
   run_one.sh (flock + mem-гейт), тред-лимит, артефакт ≠ stdout,
   mixed-script/hidden-unicode в доках (проверь скрипт на случайные токены).

## Формат ответа
Файл: **docs/dynamic/T413_SCRIPT_REVIEW_R1.md** (имя с номером раунда — ОБЯЗАТЕЛЬНО).
Структура:
- Шапка: что ревьюится (путь + sha256[:16]), по какому ТЗ (v1.6-2), дата.
- `VERDICT: PASS|REVISE|FAIL` — в первой трети файла.
- Замечания по пунктам: MAJOR / MINOR / NIT, каждое с явкой на строку/функцию
  и с аргументом (не «похоже», а «строка N: <что>, почему это ошибка/не ошибка»).
- Финальный маркер в последнюю строку файла: `REVIEW_T413_R1_DONE`.
