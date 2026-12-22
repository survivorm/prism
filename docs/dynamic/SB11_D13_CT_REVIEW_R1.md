# SB11 D13-CT — внешнее приёмочное ревью R1 (артефакт + скрипт vs замороженное ТЗ)

Объекты и sha256 (все 3 СОВПАЛИ с ожидаемыми; артефакт = 661655 байт):
- results/E16s/sb11_d13_ct_r1.json: 5af4015e...0f6659 OK
- experiments/e16/e16s_sb11_d13_ct.py: 63d1bc2e...27e585a OK
- docs/dynamic/TZ_SB11_D13_CT_R1.md: 99c48cbe...9d31 OK

## A. Артефакт ↔ замороженное ТЗ

- Имена: операторские DOSЛОВНЫ и не подменены — `first_common_len`,
  `n_corr_needed`(_trunc/_frac/_A), `med_common_len_start/_postcorr`. Кодовые
  имена resist_B/A в артефакте отсутствуют (0 вхождений) — это алиасы для кода,
  публикация на операторских именах = согласно ТЗ §11/Р2-5. Несовместимостей НЕТ.
- Правило −1: capped/loop_stop F-вопросы = idx 20 и 29 (= meta.counts.capped_fp=2).
  На них у ВСЕХ 4 учеников n_corr_needed=-1, n_corr_needed_trunc = число
  (q20: 2/35/58/176), ref_unreliable=true, n_corr_needed_frac=null; вне q20/q29
  −1 и ref_unreliable отсутствуют. count(n_corr_needed==-1) из per_question = 2
  на ученика = meta.counts.n_corr_minus1_per_student = Таблица 2. СОШЛОСЬ.
- R2-6: mean/median n_corr_needed_frac пересчитаны ТОЛЬКО по парам >= 0:
  38 пар + 2 с −1 = 40 n_pairs_defined. Пересчёт по per_question совпадает с
  Таблицей 2 ТОЧНО на всех 4 учениках (mean_frac Q8 0.021086 / Q4 0.104215 /
  Q3.5 0.154631 / Q3 0.64355; mean_count и distribution — dist match True). СОШЛОСЬ.
- Вырожденные: meta.counts.len_F_zero=0, len_S_zero=0 → пар-исключений нет.
  counts кросс-проверка с per_question (k_zero, capped, loop_stop, len_diff)
  по всем 4 ученикам — ВСЕ СОШЛИСЬ.
- Таблица 3: med_common_len_postcorr = медиана horizon_j по ВСЕМ парам (p,j)
  (включая ненадёжные пути). Связка: точки по reliable (distribution Т2) +
  n_corr_points_on_unreliable_ref_per_student = n_horizon_pairs: Q8 124+6=130,
  Q4 624+65=689, Q3.5 929+94=1023, Q3 3861+345=4206 — все 4 СОШЛИСЬ (у автора
  Q8/Q4 заявлены верно; Q3.5/Q3 перепроверены дополнительно). med_postcorr по
  полным спискам horizons: 5.0/4/2/0 — СОШЛОСЬ. first_common_len == k или
  min(len_S,len_F) — 160/160 пар без расхождений.
- P1-P5 (statistics.predictions_check): каждый measured-скаляр пересчитан из
  per_question и ТОЧНО равен: P1 loop_F TEMPLATE = 2/40 = 0.05 < 0.175 (pass);
  P2 k0_Q4 = 30/40 = 0.75 (pass=null по ТЗ); P3 медианы frac (>=0 пары)
  0.020691 < 0.100336 < 0.14974 < 0.640452 = ordered; P4 зеркало
  0.022248 < 0.086764 < 0.178733 < 0.2 = ordered; P5 B0 Q8 0.875 > Q4 0.8.
  Нарушений НЕТ.
- Гейты: G0 C0 = 0.0 ТОЧНО (S23, S24; vacuous_pass_Fp_empty=false); G-live
  бит-идентичность true (196=196 токенов, флаги совпали); G-surface 48 > 36 +
  im_start=true; G-dose top-level pass (max dev 0.176% << 5%); G-extractor
  40/40, bad=[]. G-ram — сверх ТЗ (RULES_EXPERIMENT п.13), допустимо. Все pass=true.
- Таблица 1: loop_share, k0_share, mean/median B0_free_gold, class_S_dist по
  всем 4 ученикам + FP-строка (loop 0.05, F_eq_gold_share 0.875 = 35/40) —
  пересчёт из per_question ТОЧНО совпадает.
- Таблица 4: mean B2_dist S23/S24 пересчёт по 40 парам — СОШЛОСЬ (Q4 S23
  15.206366 vs 15.206365 — округление последнего знака, не значимо).

## B. Перекрёстная сверка артефакт ↔ лог ↔ источники

- meta.script_sha (63d1bc2e...) == sha256 файла на диске == sha256
  `git show a7d44522:experiments/e16/e16s_sb11_d13_ct.py` — три точки СОШЛИСЬ;
  скрипт после запуска не менялся.
- meta.git_commit = a7d44522 = HEAD в момент запуска (последний коммит до
  829bd242 «запуск завершён»). СОШЛОСЬ.
- wall_s = 7327.8; последняя строка лога [17:58:06|7327.8s] «артефакт ...
  findings=нет» — ТОЧНОЕ совпадение. grep УПАЛ|FATAL|FAIL = 0 хитов (234 строки).
- Таблица 5 RAW пересчитана из sb11_splice_d12_r1.json (только нужные поля):
  loop_F = 7/40 = 0.175; k0_Q4 = 25/40 = 0.625; B0_free_gold_Q4 = 0.3 (n=40);
  B0_free_gold_Q8 = 0.55 (n=40); FP_eq_gold = 27/40 = 0.675 — ВСЕ 5 значений
  СОШЛИСЬ с артефактом (prerogated_references.raw_reference_values = Таблица 5).
- started_utc_note на месте («поле = время ПИСИ артефакта... истинный старт =
  время писи - wall_s»): 2026-12-22T14:58:06Z - 7327.8с = 12:55:58 UTC; лог
  начался [15:56:00] (+03) = 12:56:00 UTC — СОШЛОСЬ (1.9s selftest-фазы).
- peak_rss_gb 10.666 vs peak_est_gb 10.0: оба числа опубликованы в meta, явной
  пометки «бюджет превышен» НЕТ. TZ §9 «PEAK RAM <= 10 ГБ» — факт 10.666 ГБ =
  превышение сметы на 6.7%. НАХОДКА по смете (не баг: прогон дошёл до маркера
  SB11_D13_DONE, OOM не было — avail на старте 39.983 ГБ). Классификация: правка.

## C. Скрипт ↔ ТЗ (дословность реализации)

- Носитель: все промпты генераций — `S.prompt_of(tk, q)` (L593) и q0 (L567);
  `raw_prompt_ids` в скрипте = 0 вхождений (raw_ids L568 — только для
  сравнения в G-surface). ВСЕ генерации через TEMPLATE. СОШЛОСЬ.
- max_new = 256 ЯВНО: все 3 вызова `gen_greedy_d13(..., MAX_NEW)` (L596, L648,
  L707); внутри `max_new_tokens=max_new` (L246). Дефолт S.gen_greedy = 192
  не задействован. СОШЛОСЬ.
- loop-stop: LOOP_STOP_NGRAM=4, LOOP_STOP_REPS=6 (L74-75); правило = последние
  24 токена ПОЛНОЙ последовательности (prompt+gen, L227-230) = 6 НЕПЕРЕКРЫВАЮЩИХСЯ
  4-грамм (`tail[r*n:(r+1)*n] == g0`). Флаг отдельно: loop_stop = (not capped)
  AND (not ended_eos) AND правило хвоста (L254-255) — проверка ended_eos есть. СОШЛОСЬ.
- Off-by-one «свой токен»: forward_path L271 `out.logits[0, plen-1+j].argmax()`
  предсказывает path_tokens[j], обусловленный (prompt + path[0..j-1]) — ВЕРНО.
- n_corr_final (L316-323): len_path==0 → None; ref_unterminated (capped OR
  loop_stop) → -1; иначе count. len_F=0 → None + исключение из таблиц 2/3
  (L734-745, таблица 2 берёт `is not None`). len_S=0 → mirror = None
  (L767-771, Р2-1). СОШЛОСЬ.
- B2_dist (L750-755): d_fwd(pts_M_F, pts_FP_F) — ОБА readout на F_p
  (forward_path(model_M, prompt, F_tokens) и общий forward FP на F_p L601-602). СОШЛОСЬ.
- AnswerStop(tk, plen) в StoppingCriteriaList([AnswerStop(tk, plen), LoopStopTail()])
  (L248-249) — §7(g). СОШЛОСЬ.
- Гейты-стопы G0/G-live/G-dose/G-surface/G-extractor + G-ram (п.13, сверх ТЗ,
  допустимо) — все стоп-ветки _dump_stopped + return 2. СОШЛОСЬ.

## D. Вердикт и findings

Findings (порядок = блокирующие для публикации):
- F-1 (правка, НЕ блокирует): TZ §9 «PEAK RAM <= 10 ГБ» vs факт peak_rss_gb
  10.666 ГБ (meta, опубликовано, но без пометки «бюджет превышен»). Чинить:
  добавить строку-пометку в meta или в доки при публикации чисел; машина и
  гейты не пострадали (G-ram — превентивный гейт avail >= 14G, pass).
- F-2 (косметика): в gen_greedy_d13 (L254) loop_stop-флаг не исключает случай
  «остановка AnswerStop/маркером + случайно повторяющийся хвост»; практически
  не достижим (loop_stop_S только у Q3 на реальных циклах 26/40), правка не нужна.
- Блокирующих findings НЕТ.

Вывод: артефакт дословно соответствует замороженному ТЗ (имена, −1-правило,
R2-6, таблицы 1-5, P1-P5, гейты — все пересчёты СОШЛИСЬ), скрипт дословно
реализует ТЗ (TEMPLATE, max_new=256 явный, loop-stop n=4/6, off-by-one, guards,
B2_dist, AnswerStop), артефакт↔лог↔источники согласованы, sha256 всех трёх
объектов и chain script_sha/коммит a7d44522 верны.

VERDICT: PASS

SB11_D13_CT_REVIEW_R1_DONE
