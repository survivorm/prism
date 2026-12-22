# Промпт внешнего приёмочного ревью D13-CT (артефакт + скрипт) R1

Ты — внешний ревьюер. ОДНО лёгкое ревью-проход (замороженный ТЗ §11: «НЕТ
много-раундового ревью-лупа (один лёгкий проход по числам)»). Объект = зонд
D13-CT (PROBE-level, «НЕ результат»): сверка АРТЕФАКТА со ЗМОРОЖЕННЫМ ТЗ и
СКРИПТА с ТЗ. Вердикты YES/NO в этом зонде НЕТ (пререг-шапка) — ревью смотрит
КОНСИСТЕНТНОСТЬ и ДОСЛОВНОСТЬ, не «правильность результатов».

## ОБЪЕКТЫ (первым делом сверь sha256; несоответствие = FAIL)
1. `results/E16s/sb11_d13_ct_r1.json` — ожидаемый sha256:
   `5af4015e95d821e0f04e1a52f94d9b4f015502c24e6cdf34966794fb350f6659` (661655 байт).
2. `experiments/e16/e16s_sb11_d13_ct.py` — ожидаемый sha256:
   `63d1bc2e0e759e26a61045c4237b3c9425cfdbcb11a7bab9e6731f5fd27e585a`
   (коммит a7d44522; meta.script_sha артефакта обязан совпадать).
3. `docs/dynamic/TZ_SB11_D13_CT_R1.md` (ЗАМОРОЖЕНО 22.12) — ожидаемый sha256:
   `99c48cbe14f8cf1884d4bfc137cd482e3a1adfca5535693ff19dc6a880bd9d31`.

## ЖЁСТКИЙ БЮДЖЕТ ЧТЕНИЯ (не выходить)
1. `results/E16s/sb11_d13_ct_r1.json` — ВЕСЬ, НО per_question читать через
   python-спотчеки (не raw-файл целиком): meta, gates, dose, prerogated_references,
   tables (1-5), statistics, decision, meta.counts — raw; per_question — выборочно.
2. `docs/dynamic/TZ_SB11_D13_CT_R1.md` — ВЕСЬ (объект сверки).
3. `experiments/e16/e16s_sb11_d13_ct.py` — только: константы (L~85-120),
   `gen_greedy_d13` + `loop_stop_tail` + `LoopStopTail`, `forward_path` +
   `resist_profile` + `correction_profile` + `n_corr_final`, фазы FP и учеников
   в `run()` (поиск по строкам «фаза FP», «плечо B», «плечо A»), `_finish_machine`
   (таблицы 1-5).
4. `results/E16s/sb11_splice_d12_r1.json` — ТОЛЬКО для пересчёта RAW-значений
   Таблицы 5 (meta.counts.hit_max_tokens_fp, meta.n_q, per_question[*].Q4.k,
   per_question[*].Q4.B0_free_gold, per_question[*].Q8.B0_free_gold,
   per_question[*].F_value/gold).
5. `logs/SB11/sb11_d13_ct_r1.log` — первые 10 + последние 15 строк + grep
   «УПАЛ|FATAL|FAIL».
ЗАПРЕЩЕНО читать: TRIZ_JOURNAL*, TRIZ_METHOD.md, D12-ревью, D12-скрипт целиком,
docs/RULES_*, /tmp, logs/ кроме указанного.

## ФОРМАТ РАБОТЫ (анти-отказный режим, ОБЯЗАТЕЛЕН)
1. ПЕРВЫМ tool call СОЗДАЙ файл `docs/dynamic/SB11_D13_CT_REVIEW_R1.md`
   (заглушка: заголовок + строка «sha256 объектов: проверяются»).
2. После каждого блока (A/B/C) ПЕРЕЗАПИШИ файл целиком (растёт на диске).
3. Запрещено завершать работу, пока в файле НЕТ строки
   `VERDICT: PASS|REVISE|FAIL` и маркера `SB11_D13_CT_REVIEW_R1_DONE` на
   ПОСЛЕДНЕЙ строке.
4. Объём финального файла <= 120 строк. Язык: русский, без CJK-символов.

## БЛОКИ РЕВЬЮ

### A. Артефакт ↔ замороженное ТЗ (главный блок)
- Имена наблюдаемых дословны оператора (first_common_len, n_corr_needed,
  med_common_len_start/_postcorr) и кодовые (resist_B/A) не подменили их.
- Правило −1: на вопросах с capped_F (q20, q29 по артефакту) у ВСЕХ учеников
  n_corr_needed = -1, n_corr_needed_trunc = число, ref_unreliable = true,
  frac = null. `count(n_corr_needed == -1)` в Таблице 2 совпадает с
  meta.counts.n_corr_minus1_per_student.
- R2-6: mean/median n_corr_needed_frac в Таблице 2 посчитаны ТОЛЬКО по парам
  с n_corr_needed >= 0 (n_pairs_n_corr_ge_0 + count_minus1 = n_pairs_defined).
- Вырожденные случаи: len_F=0 / len_S=0 = 0 по counts (len_F_zero, len_S_zero)
  → пар исключений нет, правило реализовано (проверить в скрипте).
- Таблица 3: med_common_len_postcorr = медиана horizon_j по ВСЕМ парам (p,j)
  (включая точки на ненадёжных путях) — пересчитать на спотчеке: сумма
  distribution (Таблица 2) + meta.counts.n_corr_points_on_unreliable_ref_per_student
  = n_horizon_pairs (у автора сходится: Q8 124+6=130, Q4 624+65=689 —
  перепроверить).
- P1-P5 (statistics.predictions_check): каждый measured-скаляр пересчитать из
  per_question (loop_F share, k0 Q4 share, median n_corr_needed_frac по ученикам,
  median mirror-frac, mean B0 Q8/Q4) и сравнить. Нарушение = finding, не фейл.
- Гейты: G0 C0 = 0.0 точно, G-live бит-идентичность, G-surface (48 > 36,
  im_start), G-dose (dev <= 5%, top-level pass), G-extractor (40/40).
- Таблица 5: RAW-значения извлечены из D12-артефакта (блок B ниже).

### B. Перекрёстная сверка артефакт ↔ лог ↔ источники
- meta.script_sha == sha256 файла скрипта == sha256 из коммита a7d44522.
- meta.git_commit == HEAD в момент запуска (a7d44522).
- wall_s (7327.8) ~= (последняя строка лога) — согласованность.
- Таблица 5 RAW: пересчитать 5 значений из sb11_splice_d12_r1.json (цифры
  выше).
- started_utc_note: поле = время писи, истинный старт = писи - wall_s
  (уточнить, что нота на месте).
- peak_rss_gb (10.666) vs peak_est_gb (10.0): расхождение опубликовано?
  (Это НАХОДКА по смете, не баг: ТЗ §9 «PEAK RAM <= 10 ГБ» — факт 10.666.)

### C. Скрипт ↔ ТЗ (дословность реализации)
- Носитель: ВСЕ генерации через S.prompt_of (TEMPLATE), НЕ raw_prompt_ids
  (grep raw_prompt_ids в скрипте = 0).
- max_new = 256 ЯВНО во все вызовы gen_greedy_d13 (не дефолт 192 из S).
- loop-stop: n=4, 6 НЕПЕРЕКРЫВАЮЩИХСЯ повторов на последних 24 токенах
  ПОЛНОЙ последовательности; флаг отдельно от capped и EOS (ended_eos-проверка).
- Off-by-one «свой токен»: логиты позиции plen-1+j предсказывают path_tokens[j]
  (проверить по коду forward_path).
- n_corr_final(-1-правило), len_F=0 → None + исключение из таблиц 2/3,
  len_S=0 → mirror = None (Ревью R2, R2-1).
- B2_dist = d_fwd(M на F_p, FP на F_p) — оба readout на F_p.
- Ответ-маркер AnswerStop(tk, plen) в StoppingCriteriaList (§7(g)).
- Гейты-стопы (G0/G-live/G-dose/G-surface/G-extractor) + G-ram (RULES_EXPERIMENT
  п.13, добавлен сверх ТЗ — допустимо).

### D. Вердикт
`VERDICT: PASS|REVISE|FAIL` + findings (первый порядок = блокирующие для
публикации). После — маркер на последней строке файла.
