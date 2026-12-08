# Внешнее ревью TB7c спеки r2 (повторное, 08.12)
Ревьюер: subagent prism-reviewer (внешний, до данных/кода). Объект: `docs/dynamic/SB6_TB7C_FWD_LADDER.md` (r2); контекст: `docs/dynamic/SB6_TB7C_SPEC_REVIEW.md` (r1: VERDICT REVISE, 3 MAJOR + 2 MINOR).
Метод: чтение файлов + read-пересчёт машинных фактов (загрузка модели `.venv/bin/python`, `AutoModelForCausalLM`, `quant_targets` из `experiments/e16/e16s_sb2_extract.py`, live-проверка).

## Часть А (A1..A5)

**A1 (M1) — FIXED.**
- (а) Подтверждено по коду И live-загрузкой: `quant_targets` (`e16s_sb2_extract.py:151-162`) — цикл по `named_modules`, ВСЕ `nn.Linear` с `numel()>1`, дедупликация по `data_ptr`, `embed_tokens` (nn.Embedding) добавляется только если его data_ptr не в `seen`; `quantize_model_` (:182-195) квантует весь список БЕЗ фильтра по kind (kind — только для отчёта). Live: readout-target в списке ровно один — `lm_head.weight`, классификатор kind даёт ему **`"mlp"`** (имя не содержит `embed_tokens`, q/k/v/o_proj) — проверено функцией-копией классификатора на загруженной модели.
- (б) Новый проход TB7c корректен: live-проверка — единственный target с `data_ptr == embed_tokens.weight.data_ptr()` — это `lm_head.weight`; условие `p.data_ptr() != model.model.embed_tokens.weight.data_ptr()` исключает ровно его; «`"lm_head" not in name`» эквивалентно на этой модели (имя target — `lm_head.weight`). Остаток — ровно 186 по-слойных Linears (live: `B2 per-layer total: 186, non-layer: ['lm_head.weight']`).
- (в) Критичный пункт: фильтр «kind ∈ {attn, mlp}» САМ ПО СЕБЕ НЕДОСТАТОЧЕН — подтверждено: `kind('lm_head.weight') = 'mlp'` (live), т. е. такой фильтр ВКЛЮЧИЛ бы lm_head. Утверждение §3 r2 истинно.

**A2 (M2) — FIXED.** `grep -o 'rss=…G' logs/E16s/e16s_sb3a_layers_r1.log | sort | tail` → максимум **`rss=10.61G`** (строки 68-69: `F 512/512 rss=10.61G t=645s` + `extract_F: 645s rss=10.61G`), совпадает с §0/§1 факт 4/§7 r2 («пик RSS = 10.61 G»). Это пик того же F-прогона, что и цитируемое время 23:00:52→(t=645s→23:11:37). «RSS ≤ 8 G» в спеке r2 отсутствует (grep `8 G`/`RSS ≤` по спеке — нет; §7 теперь: «ожидаемый пик < 10 G, ОБЯЗАН быть измерен в пилоте; лонч — только при avail ≥ 10 G (гейт run_one.sh)»).

**A3 (M3) — FIXED (с косметической оговоркой).** `grep -rn 'AWQ' experiments/ --include='*.py'` (без __pycache__) — ровно **3** вхождения: `e31_40/exp39k_gauge_importance.py:3`, `e31_40/exp39k_gauge_importance.py:467`, `e31_40/exp39b_ptq_perturbation.py:3` — совпадает с §1 факт 7 r2 (exp39b:3, exp39k:3, exp39k:467); все — docstring/комментарий, реализации нет. Косметика: источник факта указан как «grep «AWQ» по `experiments/*.py`» — небезопасно-неправильная нотация: `experiments/*.py` — НЕрекурсивный glob (файлы лежат в `experiments/e31_40/`), литерально он даёт 0; число и ссылки верны. См. MINOR-1.

**A4 (m1) — FIXED.** §7 r2: «Q2 — D(2)/D(4) вычисляется, **D(2)/D(8) — UNANSWERABLE (узла b=8 нет)**» — присутствует дословно; Q1 на b=4/b=2, Q3 на 2 битах, Q4 — 4 общих узла (порог ≥3) — согласовано с сеткой.

**A5 (m2) — FIXED.** `sed -n 355p experiments/e31_40/exp39b_ptq_perturbation.py` → `def _quantize_gptq(W, X, bits, group, damp_frac, device):` — совпадает со ссылкой §1 факт 6 r2 (`damp_frac`, не `damp`).

## Часть Б (B1..B6)

Все — live-проверка: `.venv/bin/python`, `AutoModelForCausalLM.from_pretrained('/data/Qwen/Qwen3.5-0.8B', dtype=torch.float32)`, `quant_targets` импортом `experiments/e16/e16s_sb2_extract.py`.

**B1 — OK.** `CLASS: Qwen3_5ForCausalLM`; text_config: `num_hidden_layers=24`, `hidden_size=1024`, `vocab_size=248320`, `tie_word_embeddings=True`; `layer_types`: **18** `linear_attention` + **6** `full_attention`. Всё совпадает с §1 факт 1 / §3 r2. (Нюанс: топ-уровневое `architectures` в config.json — `Qwen3_5ForConditionalGeneration`, но AutoModelForCausalLM инстанцирует `Qwen3_5ForCausalLM` — утверждение спеки про загруженный класс истинно; см. NOTES.)

**B2 — OK.** `N_TARGETS: 187` = 186 по-слойных + 1 `lm_head.weight`. Live: каждый из 18 linear-слоёв — ровно 8 Linears, каждый из 6 full-слоёв — ровно 7 (live: `all linear layers have 8: True | all full have 7: True`). Имена точно совпадают с перечнем §3: linear-слой 0: `in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj` + `mlp.gate/up/down_proj`; full-слой 3: `q/k/v/o_proj` + `mlp.gate/up/down_proj`. Арифметика 18×8 + 6×7 = 144+42 = 186 ✓.

**B3 — OK.** В загруженном `Qwen3_5ForCausalLM`: 0 модулей с подстроками vision/visual/mtp (`named_modules`), 0 таких targets. (В config.json есть `vision_config` и `mtp_num_hidden_layers=1` — но causal-LM-вариант их не инстанцирует; утверждение «в загруженном» истинно.)

**B4 — OK.** По shape всех 187 targets: 0 с `in-dim % 128 != 0` (live: `B4 in-dim not div 128: 0`) ⇒ group-128-ветка `fake_quant` везде, per-row-fallback не срабатывает — утверждение §3 истинно.

**B5 — OK.** `sum(p.numel())` по targets без readout (data_ptr ≠ embed) = **497.6148 M** → «497.6 M» ✓. (Все targets = 751.89 M; модель целиком 752.39 M; embed = 254.28 M — связно: 752.39 − 254.28 ≈ 498.1, разница — нормы, не входящие в Linears.)

**B6 — OK.** `lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()` → **True** (live).

## Часть В (V1..V4)

**V1 — OK.** §3: fp + rtn{8,4,3,2} + gptq{8,4,3,2} = 1+4+4 = 9 узлов = «1 fp + 8 квант» ✓. Бюджет: 9×21 мин = 189 мин + 4 GPTQ-подгонки × ~70 с = 280 с ≈ 4.7 мин → 193.7 мин ≈ 3.23 ч ∈ «3–3.5 ч» ✓ (якоря exp124: `t_fit_full_s=69.0`, `t_H_full_s=2.286` — проверены в r1 C7(b)).

**V2 — OK.** Перечень §3 (full: q/k/v/o_proj; linear: in_proj_qkv/z/b/a + out_proj; mlp: gate/up/down) побатонно совпадает с фактическими именами модулей (B2 live: списки layer0/layer3).

**V3 — OK.** Гейт 3 (§5): «побайто идентичны исходным fp + data_ptr-идентичность (один тензор) до и после — assert в коде + запись в артефакт»; §3: «`lm_head.weight.data_ptr() == embed_tokens.weight.data_ptr()` ДО и ПОСЛЕ прохода + побайто-идентичность общего тензора исходному fp + G-tied (п.3 гейтов)» — согласовано, dублей-противоречий нет.

**V4 — OK.** §9 «ни dense-архитектура»: модель — гибрид (18 linear + 6 full), т. е. НЕ plain dense Llama; фраза — в перечне «чего здесь НЕТ» (не включается в задачу dense-архитектура) — истинна в этой формулировке. Чуть неоднозначна при быстром чтении (можно понять как «модель не dense» — что тоже верно), но противоречия с B1 нет.

## ЗАМЕЧАНИЯ (FATAL / MAJOR / MINOR)

FATAL: нет. MAJOR: нет.

- **MINOR (косметика, A3/факт 7):** источник факта 7 записан «grep «AWQ» по `experiments/*.py`» — неточно: файлы лежат в `experiments/e31_40/`, а `experiments/*.py` — не-рекурсивный glob и буквально даёт 0 совпадений. Число (3) и file:line-ссылки верны. Фикс (1 строка): «grep -rn «AWQ» experiments/ (рекурсивно) — 3 вхождения: e31_40/exp39b:3, e31_40/exp39k:3, e31_40/exp39k:467».

## NOTES
- Нюанс B1: топ-уровневое `config.json` имеет `architectures: ["Qwen3_5ForConditionalGeneration"]`, `vision_config` и `mtp_num_hidden_layers=1`; загруженный через `AutoModelForCausalLM` класс — `Qwen3_5ForCausalLM` (live-проверено), vision/MTP не инстанцируются (B3). Утверждения r2 верны; для полноты можно в §1 факт 1 добавить «config-обёртка — ForConditionalGeneration, загружается causal-LM-вариант».
- Нюанс A2: максимум лога 10.61G (строки 68-69, F-прогон t=645s) — тот же прогон, что и цитируемое время 23:00:52; более поздний повторный F-прогон в том же логе (23:50) пикнул 10.60G. Влияния на цифру нет.
- Не проверено: «8 потоков — тот же порядок» (§7) — в логе sb3a только 6 потоков (недоказано, как и в r1).
- Не проверено: фактический пик RSS прогона TB7c без layer-стора — снимается обязательным пилотом (это и предписание r2-M2).
- r1-заявление «пик = 10.59G (строки 28-29)» относится к более раннему сегменту лога; по всему файлу максимум 10.61G — цифра r2 (10.61) точна.

## VERDICT: PASS

Все 5 замечаний r1 закрыты (A1–A5 FIXED). Новые машинные факты r2 (B1–B6) все подтверждены live-загрузкой модели и `quant_targets`: 187 targets, 18×8+6×7=186, 0 vision/MTP, все in-dim делимы на 128, 497.61 M без readout, tied data_ptr — True. Внутренняя согласованность (V1–V4) — OK. Один косметический MINOR (нотация grep в факте 7) — не блокирует PASS (REVISE/FAIL только при FATAL/MAJOR).

TB7C_R2_REVIEW_DONE
