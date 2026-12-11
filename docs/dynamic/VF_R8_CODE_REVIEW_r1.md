VERDICT: REVISE

Объект: experiments/e16/vf_gen_r8_bank7.py (ревью ДО первого запуска).
Спека: docs/TZ_V_FACET.md ADDENDUM r8 + r8.1 + r8.2 + r8.3. Сверялось с
vf_gen_r6_t4.py (score/fold/looped/fake_quant/quant_targets, set_card ~L431),
vf_bank4_profile.py (p1_answer + p1-ветка), results/E16s/vf_bank7_seeds_profile.json,
/tmp/v6_smoke3.json (замер think-тегов байтами).

## P1 (ломает запуск или числа)

P1-1. L195-197 G-P1, кейсы 1-3: литералы БЕЗ угловых скобок (байты исходника
     `5c 6e 5c 6e 74 68 69 6e 6b` — нет 0x3c/0x3e), а в замерах /tmp/v6_smoke3.json теги
     `think`/`` (0x3c…0x3e, замерено). THINK_RE (со скобками) не сработает →
     p1_answer вернёт 'think' ≠ 'Птица' → assert убивает запуск на G-P1.
     Фикс: восстановить скобки в трёх литералах (дословно из замеров).
P1-2. L174 exec_fns: NS = {'re', 'math'} — нет torch → fake_quant_x/quant_targets_x
     дают NameError('torch') при ПЕРВОМ вызове (L234 G-fq, L288 qtargets) — запуск
     умрёт на G-fq. Фикс: передать torch в NS (импорт до exec).
P1-3. L356 run_k_gates() вызван ДО цикла токенизации `_pids` (L392-393) →
     KeyError '_pids' на L339 `probe = list(it0['_pids'])` — запуск умрёт на G-K.
     Фикс: перенести цикл токенизации выше run_k_gates().
P1-4. L387 nll_of: `lp[rows].gather(1, gids.unsqueeze(0))` — index (1,k) → вывод (1,k),
     берётся ТОЛЬКО первая строка logits (верифицировано численно: сумма 0.6866 при
     корректной −2.9728). NLL-2 для много-токенных кандидатов неверен (k=1 — ОК).
     Фикс: `gids.view(-1, 1)`.
P1-5. L500 stage H: `L0 = m.lm_head(H0)` вычисляется ПОСЛЕ set_card(q) — lm_head входит
     в quant_targets (Qwen3_5, tie_word_embeddings=True; квантуется in-place, факт из
     config.json) → L0 = квантованный head × fp-hidden ≠ TZ logits_fp → FR_prompt/FR_cont
     не совпадают с формулой TZ r8.3 (D_* не затронуты — только hidden).
     Фикс: fp-argmax (или L0) считать/кешировать в fp-состоянии до квант-цикла.
P1-6. L670-675 own_traj_D_cont: ключ `'%s_g:%d' % (q, i)` → 'b4blk128_g:7'/'b2blk128_g:7',
     а в trajs/hidmet_cross ключи 'b4_g:%d'/'b2_g:%d' → .get(...)={} → all/on_wrong/on_right
     = None: «метрика на собственной ошибочной траектории», требуемая TZ r8.3,
     молча пустая. Фикс: префикс 'b4_g'/'b2_g' (как при сборке trajs).

## P2 (поправить, не ломает)

P2-1. L572 Q2-FLIP-AGREE: скрипт добавляет `if i not in S_fp: continue`, а TZ r8 Q2
     говорит «на 18 нестабильных … для каждой НЕВЕРНОЙ карты q» (без S_fp-фильтра).
     Популяции совпадают только при fp=51/51 (замеренно); фильтр нигде не задокументирован
     в артефакте — привести к TZ либо зафиксировать в meta.
P2-2. L43 --limit: help обещает «артефакт в /tmp», но код НЕ перенаправляет A.out →
     смок без явного --out перезапишет results/E16s/vf_gen_r8_bank7.json.
P2-3. Отсутствует гейт G-FP-info (TZ r8 Гейты: |S_fp|<45 → метка «fp-деградация на
     CPU-ране») и Q-CLOSURE-проверка (|S_fp|<20 → UNANSWERABLE(power)) — в скрипте
     нет ни проверки, ни метки.
P2-4. L143-144 FATAL по memory-гейту → fatal() → dump() (L117-124) обращается к TIO,
     который связывается только после гейта (L147) → NameError: прописной FATAL-путь
     умирает traceback'ом без FATAL-артефакта, exit 1 вместо 2.

## P3 (мелочи, правило 9)

P3-1. L410 score_row(it, cont, full, trunc): параметр trunc не используется в теле (мёртвый).
P3-2. L182 лог «fns=8», а exec-ится 7 функций (fold/answer_line/extract/score/looped/
     fake_quant/quant_targets).
P3-3. L445-448 NLL-2: дедупликация кандидатов (seed-ответ, равный gold по fold или уже
     в cands, исключается) → меньше, чем TZ «4 варианта» (численно идентично);
     добавить примечание в meta.
P3-4. L490 HIDMET_BUILD-печать хардкодит «(51 fp_g + 51 b4_g + 51 b2_g + 54 fp_seeds на 18)»
     — вводит в заблуждение в --limit-смоке.
P3-5. TZ-описание машины упоминает fla-трюк (sys.modules['fla']=None ДО импорта
     transformers, «как r4.1») — в скрипте отсутствует; seeds-артефакт гонялся на той же
     модели без него — проверить только если импорт упадёт.
P3-6. dump() (L122-124) глотает исключения artifact_io (печатает DUMP_FAIL) — сбой JSON
     (allow_nan=False, NaN → raise) = молчальная потеря артефакта.
P3-7. В meta артефакта нет TZ-поля провенанса «seeds(=нет, greedy)».
P3-8. L198 G-P1 кейс 5 помечен «seeds i=4 s0», но фактический cont i=4 s0 =
     ' да\nВопрос: В каком году был открыт…' — мисатрибуция источника (ожидаемое 'да'
     само по себе корректно).
P3-9. L655-658 rest_b2/rest_b4 пересчитываются внутри цикла по метрикам (избыточно,
     безвредно).

## Проверено верно (кросс-чек)

- Скоринг дословно: exec_fns тянет fold/answer_line/extract/score/looped/fake_quant/
  quant_targets + ANCHOR/NUM_RE/GROUP из vf_gen_r6_t4.py (L61-63, L115-226) без переписывания;
  вызов `score_x('Ответ: ' + p1a, it['gold'], it['gtype'])` (L411-412) = дословная p1-ветка
  vf_bank4_profile.py (`p1_answer(cont)` + тот же синтезированный якорь).
- set_card локальный (L343-350) = семантика r6 (fp = restore orig, иначе
  fake_quant(orig[name], CARD_BITS[card], 128)) ✓.
- G-EXT/FQ ожидаемые ответы сверены с r6 score/looped/fake_quant — все 13+5 истинны.
- G-BANK/G-SEEDS константные sha256 = sha256 фактических файлов (замерено);
  вычисленный список нестабильных == UNSTABLE_18 (замерено по rows[]).
- Память: модель fp32 ~3.3G + orig-clone ~3.2G + overhead ~1.5G + батчи ~0.5G ≈ PEAK_GB=8.5,
  гейт 10.5 = 8.5+2.0 (p.13) ✓; base_cache = только hidden (logits НЕ кешируются) ✓;
  gens[...]['ids'] ≈ 23k ints — размер артефакта разумный ✓.
- AUC Mann-Whitney со средними рангами на связках — формула верна; guard n_pos>=5 И
  n_neg>=5 (L743-744, L757-758) ✓; сид 20261213 в артефакт (peer['seed_perm']) ✓.
- rel_l2 = ‖Hq−H0‖₂/(‖H0‖₂+1e-12) (L329) ✓; flip = argmax mismatch (L330) ✓;
  сегментация prompt/cont по n_p = len(it['_pids']) ✓; 207 = 51×3 + 18×3 ✓;
  группы stable33/unstable18/break_b2/break_b4 соответствуют TZ r8.3 ✓.
- F8: items[0]['i']==1 (замерено в банке), сравнение текста И ids ✓; gen_item
  возвращает 4 значения — все вызовы (L404-405 F8, L422 run_card) распаковывают 4 ✓.
- fp_seed-траектории из sart rows[].text с дисклеймером о токенизационном дрейфе в
  ART['hidmet']['note'] ✓; K1/K2/K3 соответствуют TZ r8.3 (при исправлении P1-3) ✓.

VF_R8_CODE_REVIEW_R1_DONE
