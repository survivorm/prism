VERDICT: REVISE (итог внизу файла)

## Q1. Дрейф копии — FAIL (1×P1, два пункта)
P1-1. **ANCHOR дрейф, НЕОБЪЯВЛЁН.** r6:62 `ANCHOR = 'ответ'` vs r5:78 `ANCHOR = 'ответ:'`.
  `answer_line`/`looped`(канал c) теперь матчат строки, начинающиеся «ответ» БЕЗ двоеточия
  («ответила: …», «Ответ — Париж»); в r5 такие строки НЕ были ответом (→ F2 format_error).
  Не в заявленном списке 7 отличий; TZ ADDENDUM: «правила/скоринг r5 не меняются»;
  шапка r6: «воспроизведены ДОСЛОВНО».
P1-2. **NUM_RE дрейф, комментарий лжет.** r6:63 `NUM_RE = r'-?\d+(?:[.,]\d+)?'` vs
  r5:77 `r'-?\d+(?:\.\d+)?'` — добавлена запятая; комментарий «r5» и meta extraction_spec
  «num: как r5 F3» — неверны. Поведение: «1,5» в r5 → число «1», в r6 → float("1,5")
  ValueError → (False, False).
PASS-части: тела score/extract/looped/auc/binom_tails/binom_p построчно = r5;
quant_targets/fake_quant = копия sb2_extract (у fake_quant только сокращён текст assert'а — косметика).
gen_item декодирует С промптом как r5: r6:428 `tok.decode(out[0], skip_special_tokens=True)`
(полная последовательность, комментарий подтверждает). set_card/hidden_pass/margin_pass/
pred_score/gold_nll — только device-адаптация (.to(DEV), orig на .cpu()); rndnorm-шум на
CPU-генераторе = заявленное отличие #6 ✓.
## Q2. Судейский контур — FAIL (1×P1, 1×P2)
P1-3. **При G_JUDGE=true raw-correct карты считаются break.** Судья вызывается только на
  raw-неверных (r6:556 `if G_JUDGE and not raw_ok:`), поэтому у raw-correct записей НЕТ
  поля 'judged_correct'; все key-агрегации берут `r.get(key)` БЕЗ OR-а с raw_correct:
  - r6:607 `labels = [0 if card_res['b2blk128'][i].get(key) else 1 for i in S_fp]` → n_break_b2/AUC/Q1/Q2;
  - r6:574 `nb = sum(1 for r in res.values() if not r.get(key))`;
  - r6:652 `acc_b2 = ...` / acc_rn (F1); r6:664 `accs[c]` → ART['acc'].
  Следствие: полностью здоровая b2-карта (все raw-correct, судьёв 0) даёт n_break=|S_fp|,
  Q1 может уйти в YES; ART['acc']['b2blk128']=0.0 при log acc_c=1.0. TZ Д1 формула
  «(raw_correct ИЛИ judged-CORRECT)» — код реализует «judged_correct или ничего».
  Путь G_JUDGE=false (key='raw_correct') консистентен — машина корректна ТОЛЬКО при
  отключённом судье.
P2-2. **Два разных «judged»-числа в одном ране.** Печатаемое acc_c (r6:572-573) считает
  rescues по `judged_states_gold` (НЕ гашено trunc/loop), а ART['acc']/n_break/F1 — по
  `judged_correct` (гашено). Несогласованность артефакт-числа и log-строки (AGENTS п.7).
PASS: parse_verdict == замороженной спеке (TZ ADDENDUM + D10; гейты G-jp покрыты:
голый/препамбл/пустые строки/регистр/мусор). Множества судьи: fp = raw-неверные non-skipped
✓ (r6:494); карты = ВСЕ raw-неверные вкл. петли/trunc ✓ (r6:556), judged_correct гасится
trunc/loop ✓ (r6:561). judged_states_gold только аддитивно, raw_correct не заменяет.
G_JUDGE=false → судья мёртв полностью ✓ (оба call-site под guard'ом). Батарея 8/8, sha
frozen ✓ (7ce6e63f… совпадает с файлом), гейт >=7/8 по обеим меткам ✓ (r6:402).
## Q3. Артефакт — PASS
- allow_nan=False: все пути публикации — python-типы или явные float()/int()-касты
  (nll_channel: float(np.mean(...)); binom_tail: float(p_le/p_ge); pred: float(p)).
  None → null (легально для json). np.float64/NaN-утечек на путях dump не найдено.
- Инкрементальный dump ДО первого долгого цикла ✓: dump('battery done') перед fp-циклом;
  далее каждые 10 fp-предметов (r6: «fp {k+1}/{n_items}»), после каждой карты (f'{card} done'),
  'final'.
- Ветка CRASH пишет артефакт ✓: except BaseException → ART['verdicts']['CRASH'] +
  meta.status='crash' + dump('crash') (в try/except).
- Заметка (не дефект): первый dump — после загрузки обеих моделей и батареи; краш раньше
  покрывается CRASH-веткой (артефакт = только meta).
- Meta extraction_spec «num: как r5 F3» — неточно в свете P1-2.
## Q4. Ветки/гейты — FAIL (2×P2)
- |S_fp|=0: защищено везде достижимом (text_agree → None; accs[c] → None; auc([],[]) →
  None → 'UNANSWERABLE(data)'; ветка G_FP2-fail срабатывает первой; else-ветка вердиктов
  достижима только при len(S_fp)>=20). Молчаливого div-by-zero нет ✓.
- n_att=0: `acc_fp_raw = ... if n_att else 0.0` ✓. A=auc None: se/perm/печать/артефакт
  guarded ✓. G_JUDGE=false: согласованный raw-путь ✓ (но см. P1-3 для true-пути).
P2-3. **F8: семантика гейта изменена не объявлено.** r5: mismatch double-gen →
  `FATAL ... sys.exit(3)` + артефакт («прогон НЕ ВАЛИДЕН»); r6:478/681 — только
  `ART['f8_determinism_ok']=bool(f8)` и прогон продолжается. TZ r6: «F8 ... слово в слово».
  Неозвученное ослабление валидностного гейта (на T4 greedy почти наверняка детерминирован —
  влияние мало, но правило решения изменилось без предрега).
P2-4. **Смок r5 удалён не объявлено.** r5 ШАГ 0 = 3 предмета × 4 карты (вкл. quant-карты)
  с ценой с/предмет по картам; r6 `--smoke N` гоняет ТОЛЬКО fp-предметы, цену карт
  экстраполирует коэффициентом ×1.5 (absent in TZ). TZ: «цена фиксируется смоком ... как
  r5 SMOKE_PRICE» — р5-смоk ценовал именно карты (дорогая фаза по мотивам TZ).
- m_name guard: в vf_gen_r6_t4.py отсутствует (grep) — проверка N/A.
## Q5. Kaggle-готовность — FAIL (1×P2)
- trackio: в коде отсутствует ✓ (упоминание только в docstring-правиле).
- Пути через аргументы ✓ (--bank/--battery/--out/--model/--judge-dir/--smoke/--full).
- PRISM_EXP_SCRIPT_SHA: env + fallback на sha файла + 'unrecoverable-inline' ✓; git_commit ✓.
- Судья с --judge-dir: AutoTokenizer/AutoModelForCausalLM.from_pretrained(локальная дир)
  → интернет не требуется ✓ (без --judge-dir → HF hub — заявлено TZ: «internet + HF_TOKEN»).
  jwsha считается по .safetensors с диска ✓ (fallback 'n/a-hub').
- fla: sys.modules['fla']=None НЕ ставится ✓ (заявленное Д3).
P2-5. **Резидентность judge+gen расходится с замороженным TZ.** Код: генератор fp32
  грузится ПЕРВЫМ, судья fp16 резидентно (PEAK_VRAM_GB=13.2, r6:69; шапка отличие #7),
  MIN_VRAM_GB=15.0. TZ ADDENDUM: «judge fp16 ~8.0G → серия verdict → del+empty_cache →
  генератор fp32 ~3.3G; пик ≤ ~9G < 15.8G T4» + STOP-условие «судья+генератор одновременно
  не нужны — последовательная загрузка, free между». Расхождение объявлено только в
  шапке скрипта, не в TZ — код расходится с предрег-машиной (п.10: изменение = новая
  ревизия + публикация). Функционально на T4 15.8G влезает, но запас ~2.6G, а не ~9G.

## ИТОГ (объект sha256 4da634ea…, 687 строк)
3×P1 + 4×P2:
- P1-1/P1-2 (Q1): ANCHOR 'ответ' vs 'ответ:' и NUM_RE +запятая — дрейф экстракции, не
  объявлен ни в TZ, ни в шапке, несмотря на «ДОСЛОВНО».
- P1-3 (Q2): при G_JUDGE=true все key-агрегации карт (labels/nb/acc_b2/acc_rn/ART['acc'])
  трактуют raw-correct (без поля judged_correct) как break — здоровая карта даёт
  n_break=|S_fp| и Q1=YES ложно; Ф1/AUC/ART['acc'] на judge-on пути биты.
Требование к фиксу ДО запуска: (1) ANCHOR/NUM_RE — вернуть r5 дословно либо объявить
новой ревизией в TZ; (2) effective-correct := raw_correct OR rec.get('judged_correct') во
всех key-агрегациях (или проставлять judged_correct=True на raw-correct карточках);
(3) P2-3..P2-5 — объявить в TZ (F8-flag, fp-only smoke, резидентная VRAM-смета) или
восстановить r5-поведение/план TZ.
VERDICT: REVISE
VF_R6_CODE_REVIEW_DONE
