<!-- PERSISTED BY PARENT 13.12: ревьюер без write-инструмента; тело дословно из subagent-artifacts/c7e27e2b...reviewer_output.md. Sha объектов родителем: vf_gen_r6b_lfm3_t4.py=32d0f7fbf3a56509…, test_vf_r6b_gates.py=8575fe3904101f45…, build_vf_r6b_kernel.py=afc2fd64b09aefc0…, _push_vf_r6b.sh=9e83c261f55ecf46… -->
VERDICT: REVISE — sha256 objects НЕ вычислен: у ревьюера нет shell-инструмента (только read/grep/ls).
Проверить и вписать первой строкой: .venv/bin/python -c "import hashlib as h;print(h.sha256(open('experiments/e16/vf_gen_r6b_lfm3_t4.py','rb').read()).hexdigest())" (плюс test_vf_r6b_gates.py, build_vf_r6b_kernel.py, _push_vf_r6b.sh). Числа sha в этом отчёте намеренно отсутствуют, а не припомнены (п.11b).

1. РАВЕНСТВО МАШИН (r6 ↔ r6b) — совпадает, незаявленных правок не найдено. Сверено полным
чтением обоих файлов: fold/answer_line/extract/score/looped/eff_correct/auc/binom_tails/binom_p/
fake_quant/parse_verdict и весь реестр гейтов — дословно; константы SEED/NPERM/MAX_NEW/FLOOR_BREAK/
AUC_TH/ACC_FP_G/FLOOR_SFP/CARDS/CARD_BITS/GROUP/ANCHOR/NUM_RE/CANON_BANK_SHA/BATTERY_SHA/JUDGE_*
идентичны. Заявленные дельты: quant_targets+B-1c (212), gen_item возвращает n_new, hidden_pass/B-0b
(449-452), patch_layer_types + 3 designed-гейта, порядок staged, PEAK_* (70-73), ART meta/subrevision,
доп. печать PHASE-A-GEN/S_FP-RAW и поле n_new в gens_fp/gens_cards (схема, на вердикт не влияет).
Знаменатели Д1, S_fp (raw-отбор), G_FP2, binom, AUC/perm, nll/pred, text_agree, acc-агрегаты — те же.

2. DETEMINISM СУДЕЙСТВА — множество вызовов равно. r6 fp: `G_JUDGE and (not ok) and not skip`
(r6:449) ↔ r6b pending `(not ok) and not skip` (524) + writeback под `if G_JUDGE` (634-640). r6 карты:
`G_JUDGE and not raw_ok`, judged_correct=(CORRECT and not trunc and not lp) (r6:545-551) ↔ r6b pending
`not raw_ok` (563) + writeback 641-648, берущий r['truncated']/r['loop'] из ТОГО ЖЕ rec (556-558) —
оба ключа всегда есть, свежих rec без них нет (rec создаётся одним dict()). Батарея 16 вызовов в обеих.
judged_states_gold только на картах — как в r6.Pending нигде не остаётся: безусловный pop 649-653
(в промежуточных dump('fp k/80') маркер виден — это нормальные незавершённые снапшоты, финальный
файл чист). Условий skip/looped между версиями не менялось, значит «pending без writeback» нет.

3. STAGED — чисто. После `del m, orig` (591) генератор не зовётся нигде: set_card/gen_item/
hidden_pass/margin_pass/pred_score/gold_nll исполняются только до 591, text_agree (484) — чистый
python. Замыкания держат ячейку, а не значение, поэтому del действительно освобождает: в
/tmp/r6b_cpu.log rss 13.7G (PHASE-A-GEN) → 2.0G (STAGE1_END). При G_JUDGE=false writeback молчит и
все потребители читают через .get (n_resc 658, S_fp_j 664, resc_by_facet, n_res_c карт,
eff_correct .get(...,False)) — сырой ярус живёт как в r6. Деградация S_fp=0 не роняет прогон:
auc→None, acc_fp_raw 0.0, text_agree None, np.mean под if → dump с NO_INTERPRETATION.
Крах stage2 не теряет stage1: ART['gens_fp']/['gens_cards'] записаны до границы, обработчик краша
дописывает CRASH и dump → тексты остаются в артефакте.

4. B-гейты: B-0 assert работает (лог: `@@LINE B0 | layer_types n=24 conv=13 lin=0` = config.json,
13/24 conv). Предупреждения `Unrecognized keys in rope_parameters` — НЕ молчаливая потеря:
configuration_lfm3.py:86-89 и modeling_lfm3.py:105-108 читают config.rope_parameters[layer_type]
сами, вложенный словарь уцелел (прогон дошёл до генерации без KeyError). n_qt=154 согласуется с
TZ: config `tie_word_embeddings: true` → embed_tokens.weight == lm_head.weight, эмбеддинг уже в
списке Linear-ей, добавка B-1c дедуплицируется — quant-область не сужена. B-1c FATAL на месте (212),
B-4 fp-assert на месте (528-532), но см. P1-1. smok-файл гейтов прогоняется отдельно (лог: 29 гейтов).

5. БИЛДЕР/ПУШ: sha-assert банка/батареи/скрипта в кернеле есть, out-пути
results/E16s/vf_gen_r6b_lfm3_{smoke,t4}.json с r6 не коллизируют, id/title отдельный,
HF_TOKEN value "" в kernel-metadata.json (толкач подставляет в tmp-копию) — в git токена нет.
`--rev`/BANK_V31 удалены, кроме одного хвоста (P2-1). В самом скрипте `'''` нет, поэтому
обёртка r'''...''' в билдере безопасна.

P1-1 (исполнимость). Не реализована вторая половина B-4 из аддендума — «n_tokens>0 по <90%»;
проверяется только `n_new == 0` (528-532), а реальная отказная мода — trunc/loop при n_new=256,
под которую гейт не срабатывает. Улика: /tmp/r6b_cpu.log `@@LINE PHASE-A-GEN | raw_ok=0 (n_att=0)
skipped=2` — 2/2 предмета skipped, B-4 молча пройден; при этом build_vf_r6b_kernel.py (клетка
FULL) гейтится ТОЛЬКО `r.returncode == 0`, т.е. кернел гарантированно догоняет полный ран
(80 fp + 3×|S_fp| карт до MAX_NEW=256) и получает NO_INTERPRETATION. Наименьшая правка — один
assert в smoke-клетке билдера: прочитать smok-артефакт и потребовать fp_summary.n_att > 0
(и len(S_fp) > 0). Машину не трогать → новой субревизии не нужно.

P2-1. Мёртвый хвост r7: строка 371 `(rev={A.rev})`, а `--rev` в r6b нет (23-42). Если гейт
canon-sha банка когда-нибудь сработает, вместо сообщения `G1 банк canon-sha ... != frozen` будет
AttributeError: 'Namespace' object has no attribute 'rev'. Падение остаётся громким (обработчик
краша дописывает CRASH), но диагностируется оно не по тому, что задумано. Правка — удалить `(rev=...)`.

P2-2. Разошёлся с предрегом VRAM-гейт: TZ B-3 «gate 14.2», код 9.0+1.0 = 10.0 (70-73), stage2
8.6 против 8.5 в TZ. Для staged логика кода вернее (14.2 — число совместной резидентности) и на
T4 14.56 безвредно, но по п.10 правило решения нельзя двигать молча: строка TZ читается как баг.
Правка — одна строка в аддендуме (гейт = max(stage-оценок)+1.0 = 10.0), не в коде.

P2-3. Маркер завершения — r6-овский: r6b печатает `VF_R6_T4_DONE` (702, 784), тот же, что
vf_gen_r6_t4.py (567, 713). По правилу «доказательство работы = маркер» grep по логам не отличает
машину; спасает только путь в той же строке. Правка: VF_R6B_LFM3_DONE в двух print.

P2-4. Карточная ветка судейства недостижима ни в одном смоке: run_cards (545) ложен ровно тогда,
когда срабатывает smoke-ранний return (699-705), а `--full` принудительно ставит n_items=80
(508-509). Значит writeback карт (641-648) и блоки NLL/PRED (574-588) впервые исполняются в полном
ране. Names в них я проверил — пусто (единственный undefined — A.rev выше), но по п.2 designed-тест
на новую инвариантность «множество pending = множество writeback» отсутствует:
test_vf_r6b_gates.py покрывает B-0/B-1c/fq/реестр и не трогает pending. Дешевле всего — exec точного
фрагмента writeback над фейковыми fp_res/card_res в том же файле гейтов (без рефакторинга main()).

P2-5. Mёртвый assert B-0b (449-452): если у выхода нет ни last_hidden_state, ни hidden_states,
`out.hidden_states[-1]` упадёт AttributeError раньше `assert hs is not None`. Для LFM3 недостижимо
(m.model есть — modeling_lfm3.py:811), поэтому report-only; правка — `hs = getattr(out,
'hidden_states', None)` перед [-1].

P2-6. V['axis_D'] (754) по-прежнему несёт r5-якорь acc_fp_raw_cpu_r5=0.4675 и r6-овскую оговорку
про tie-flips рядом с acc_fp_raw_t4, которое теперь про LFM3. Ничего не считается неверно, но поле
буквально приглашает сделать именно то cross-model сравнение, которое аддендум запрещает. Правка —
текст note: указать генератор (LFM3) и что 0.4675 — это Qwen/r5-CPU.

P2-7 (операционка, не код). Пуллера для r6b нет: _pull_vf_r6.sh жёстко зашивает slug
voroninmichael/prism-vf-r6-t4-judge-bank-v3 и r6-пути, т.е. артефакт r6b забрать нечем (коллизии
нет — пути разные, но шаг в плане отсутствует). Мелочь там же: docstring билдера говорит
«resolve_model не нужен», а код его обязательно извлекает и вставляет (безвредно — попутно едет
PYTORCH_CUDA_ALLOC_CONF=expandable_segments, для staged как раз полезен); правка — одна строка
docstring.

Не найдено: расхождений в формулах/гейтах/знаменателях сверх заявленных; текстов, помеченных
pending и не судьяхнувшихся; обращений к генератору после границы стадий; путей, где при
G_JUDGE=false читается отсутствующее judged-поле.

Не проверено (вне моего доступа): фактические sha256 объектов и равенство sha в
kaggle_kernel/kernel-vf-r6b/kernel.ipynb текущему файлу скрипта (толкач пересобирает кернел в
цикле ретраев, так что риск низкий); наличие репозитория LiquidAI/LFM3-1.7B на HF и совместимость
remote-кода с torch==2.5.1+cu121/transformers==5.15.1 из унаследованной pip-клетки AT8_7;
фактическая доля skipped на T4 (CPU-дроп — 2 предмета, это не оценка).
VF_R6B_CODE_R1_DONE
VF_R6B_CODE_REVIEW_DONE
