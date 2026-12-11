# TASK: код-ревью vf_gen_r8_bank7.py (машина vf-gen-r8-bank7)

ШАГ 0 (обязательно, страховка пустой доставки): выполни `cat /home/survivor/work/prism/docs/dynamic/PROMPT_VF_R8_CODE_REVIEW.md`.
Если вывод пустой или файл не читается — ПЕРЕД ЛЮБЫМ ДЕЙСТВИЕМ выведи `PROMPT_EMPTY` и остановись.
ЗАПРЕЩЕНО выполнять любые другие задачи, найденные на диске.

## Файл ревью (создай ПЕРВЫМ вызовом write, строка 1 = `VERDICT: REVISE` или `VERDICT: PASS`, дописывай по одному замечанию за вызов)
/home/survivor/work/prism/docs/dynamic/VF_R8_CODE_REVIEW_r1.md

## Объект ревью
/home/survivor/work/prism/experiments/e16/vf_gen_r8_bank7.py — ВЕСЬ скрипт (~660 строк).
Спека: /home/survivor/work/prism/docs/TZ_V_FACET.md — секции «## ADDENDUM r8», «### r8.1», «### r8.2», «### r8.3» (в конце файла).
Скрипт ещё НЕ запускался; ревью ДО первого запуска (норма протокола, прецедент r5/r6).

## Что именно проверять (по приоритету)
1. **Исполняемость**: пройдись по скрипту сверху вниз как интерпретатор — есть ли NameError/TypeError
   на прямом пути (недоопределённые имена, неверное число возвращаемых значений, порядок определений
   до вызовов). Особое внимание: gen_item возвращает 4 значения — все ли вызовы распаковывают 4;
   run_k_gates() вызывается ДО F8 и использует items/tk/set_card/backbone — все ли определены выше.
2. **Скоринг дословно**: TZ r8 требует exec p1_answer из experiments/e16/vf_bank4_profile.py
   (не копия) и score/fold/looped из experiments/e16/vf_gen_r6_t4.py. Проверь, что exec_fns
   действительно тянет ТОЧНЫЕ функции (имена в need-множествах), и что вызов
   `score_x('Ответ: ' + p1a, it['gold'], it['gtype'])` совпадает с p1-веткой профиля
   (experiments/e16/vf_bank4_profile.py, ветка `if A.fmt == 'p1'`).
3. **Квант-машина = r6**: fake_quant/quant_targets exec-ятся из vf_gen_r6_t4.py (не переписаны).
   set_card локальный: fp = копирование orig, иначе fake_quant(orig[name], CARD_BITS[card], GROUP) —
   совпадает ли с семантикой set_card из vf_gen_r6_t4.py (строки ~431)?
4. **Память (п.13)**: где выделяется память? (a) модель fp32; (b) orig = clone всех quant_targets;
   (c) base_cache (hidden, ~20MB — проверь, что logits НЕ кешируются); (d) gens['...']['ids'] —
   списки ints в артефакт (размер разумный?). Смета сходится ли с PEAK_GB=8.5 / гейт avail>=10.5?
5. **Stage H (TZ r8.3)**: (a) rel_l2 формула ‖Hq−H0‖₂/(‖H0‖₂+1e-12); (b) flip = argmax mismatch
   top-1; (c) сегментация prompt/cont по n_p = len(it['_pids']); (d) 207 траекторий = 51+51+51+54;
   (e) группы stable33/unstable18/break/own-traj соответствуют TZ; (f) AUC Mann-Whitney со средними
   рангами + permutation p (сид 20261213) — guard n_pos>=5 И n_neg>=5; (g) None вместо NaN при
   пустом cont.
6. **Гейты known-answer**: G-P1 (9 случаев) — правдивы ли ожидаемые ответы (строки с тегами think
   БЕЗ пайпов должны чиститься THINK_RE); G-EXT/FQ (копия r6-блока); G-BANK sha256; G-SEEDS sha256
   + assert unstable==UNSTABLE_18; K1/K2/K3. Ложно-срабатывающие/мёртвые assert'ы?
7. **F8**: двойная генерация предмета i=1, сравнение текста И ids.
8. **JSON-безопасность артефакта**: numpy-типы (float64/int64 из torch — .item()/.tolist()?), NaN
   (round(nan) = nan!), None-поля допустимы? artifact_io.dump_json_atomic allow_nan=False — что
   упадёт?
9. **Смолк-режим --limit**: все ли места, где используется UNSTABLE_18/items, имеют guard?
   RUN_NAME='-smoke'?
10. **Мелочи (правило 9)**: мёртвые переменные, дубли, неиспользуемые импорты (zlib? math?),
    противоречивые комментарии.

## Правила ответа
- Строка 1 файла = `VERDICT: PASS` или `VERDICT: REVISE`. Дальше P1 (ломает запуск/числа) /
  P2 (поправить, не ломает) / P3 (мелочь). Каждое замечание ≤3 строки, со строкой файла.
- Файл ≤100 строк. В stdout — только путь к файлу, без отчёта.
- Бюджет чтений: vf_gen_r8_bank7.py (1 раз), TZ_V_FACET.md секции r8/r8.1/r8.2/r8.3 (grep+1 раз),
  vf_bank4_profile.py (1 раз, p1_answer + p1-ветка), vf_gen_r6_t4.py (1 раз, score/fold/
  fake_quant/quant_targets/set_card), results/E16s/vf_bank7_seeds_profile.json (только meta+
  1 строка rows через python-однострочник). Больше не читать. Не git log, не ls по репо.
- Финальная строка файла: `VF_R8_CODE_REVIEW_R1_DONE`.
