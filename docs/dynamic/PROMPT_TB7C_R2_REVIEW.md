# Промпт внешнего ревью: TB7c спека r2 (повторное, после r1 REVISE)

РОЛЬ: ты — внешний ревьюер. Ревью r1 выдало VERDICT: REVISE (3 MAJOR + 2 MINOR, FATAL нет).
Автор применил r2. Твоя задача — проверить, что (А) все 5 замечаний r1 закрыты
корректно, и (Б) НОВЫЕ факты r2 (машинная структура модели) — правдивы. Ты НЕ знаешь
историю проекта; читай только файлы ниже.

## ШАГ 0 (обязателен)
```
cat /home/survivor/work/prism/docs/dynamic/PROMPT_TB7C_R2_REVIEW.md
```
Если пусто — напиши в файл результата «PROMPT_EMPTY: delivery failure» и остановись.

## Объекты
- Спека r2: `/home/survivor/work/prism/docs/dynamic/SB6_TB7C_FWD_LADDER.md`
- Ревью r1 (что требовали исправить): `/home/survivor/work/prism/docs/dynamic/SB6_TB7C_SPEC_REVIEW.md`
- Формат результата: `/home/survivor/work/prism/docs/dynamic/SB6_TB7C_R2_REVIEW.md`
- Финальный маркер (последняя строка): `TB7C_R2_REVIEW_DONE`

## Разрешено
- Чтение любых файлов (read/grep/sed).
- Python через `bash -c` heredoc — ТОЛЬКО read-сверка (load модели/тензоров, JSON, вычисления).
  Модель `Qwen3_5ForCausalLM` из `/data/Qwen/Qwen3.5-0.8B` загружается за ~2 с (0.8B).
- `git log`/`git show` — для проверки коммитов.

## Запрещено
- Изменять ЛЮБЫЕ файлы (ревью только в файл результата).
- Запускать эксперименты, git write, сеть.
- Угадывать: сомнение → NOTES «не проверено».

## Бюджет
~20 минут, ≤ 25 команд. Скелет (заголовки) — первым в файл результата.

## Чек-лист

### Часть А — закрытие 5 замечаний r1 (каждое: FIXED / NOT_FIXED + что именно)
- **A1 (M1).** §3 «Машинная деталь квантуемых параметров». (а) Подтверждено ли, что
  `quantize_model_`/`quant_targets` квантуют ВСЕ `nn.Linear` без фильтра и `lm_head`
  входит (kind `"mlp"`)? (б) Корректен ли новый проход TB7c: исключение readout по
  `p.data_ptr() != model.model.embed_tokens.weight.data_ptr()`? (в) **Критично:**
  действительно ли фильтр «kind ∈ {attn, mlp}» САМ ПО СЕБЕ НЕДОСТАТОЧЕН (включил бы lm_head)?
  Проверь: классификатор kind даёт `lm_head` какой kind?
- **A2 (M2).** §0/§1 факт 4/§7: пик RSS = 10.61 G (а не 6.6 G). Проверь по логу
  `logs/E16s/e16s_sb3a_layers_r1.log`: максимальное значение `rss=`? Бюджет §7 больше
  не требует «RSS ≤ 8 G»?
- **A3 (M3).** §1 факт 7: AWQ = 3 вхождения (exp39b:3, exp39k:3, exp39k:467), не 1.
  Проверь grep.
- **A4 (m1).** §7: в REDUCE (b∈{4,2}) D(2)/D(8) объявлено UNANSWERABLE (узла b=8 нет)?
- **A5 (m2).** §1 факт 6: сигнатура `_quantize_gptq(W, X, bits, group, damp_frac, device)`
  — параметр `damp_frac` (не `damp`)? Проверь `experiments/e31_40/exp39b_ptq_perturbation.py:355`.

### Часть Б — новые факты r2 (машинная структура; каждый: OK / WRONG / NOT_CHECKED)
- **B1.** Модель `Qwen3_5ForCausalLM`, гибридная: 18 linear_attn + 6 full_attn слоёв,
  num_hidden_layers=24, hidden 1024, V 248320, tied. Проверь `/data/Qwen/Qwen3.5-0.8B/config.json`
  (text_config.layer_types, num_hidden_layers, hidden_size, vocab_size, tie_word_embeddings).
- **B2.** Число targets = 187 = 186 по-слойных + 1 lm_head. Разбивка 18×8 + 6×7 = 144+42 = 186.
  Загрузи модель, вызови `quant_targets` (import из `experiments/e16/e16s_sb2_extract.py`),
  посчитай len() и разбивку по типам слоёв (linear_attn: in_proj_qkv/z/b/a + out_proj +
  gate/up/down = 8; full_attn: q/k/v/o_proj + gate/up/down = 7).
- **B3.** В загруженном `Qwen3_5ForCausalLM` нет vision-башни и MTP-слоёв (0 таких targets).
  Проверь по именам targets (нет подстрок vision/visual/mtp).
- **B4.** ВСЕ 187 targets имеют in-размер, делящийся на 128 (group-128-ветка fake_quant
  везде, per-row-fallback не срабатывает). Проверь по shape каждого target.
- **B5.** Квантуемые параметры (без readout) = 497.6 M. Пересчитай sum(p.numel()) по
  targets, исключив readout-тензор (data_ptr == embed).
- **B6.** `lm_head.weight.data_ptr() == embed_tokens.weight.data_ptr()` (tied). Проверь.

### Часть В — внутренняя согласованность r2 (без изменения чисел)
- **V1.** §3 «9 узлов» = 1 fp + 8 квант. §7 бюджет 9×21 мин + fit ≈ 3–3.5 ч — арифметика.
- **V2.** §3 сетка узлов: rtn/gptq «на по-слойных Linear (full-attention: q/k/v/o_proj;
  linear-attention: in_proj_qkv/z/b/a + out_proj; mlp: gate/up/down)» — совпадает с B2.
- **V3.** G-tied (гейт 3) теперь требует data_ptr-идентичность + побайто-идентичность
  общего тензора — согласовано с §3.
- **V4.** §9 «ни dense-архитектура» — модель НЕ dense (гибрид linear/full attention);
  корректна ли эта формулировка (она про то, что это не plain dense Llama)?

## Формат файла результата
```
# Внешнее ревью TB7c спеки r2 (повторное, 08.12)
(кто/что — 2 строки)

## Часть А (A1..A5)
каждое: FIXED / NOT_FIXED + доказательство (числа/команды)

## Часть Б (B1..B6)
каждое: OK / WRONG / NOT_CHECKED + доказательство

## Часть В (V1..V4)
OK / WRONG + пояснение

## ЗАМЕЧАНИЯ (FATAL / MAJOR / MINOR)
(номер чек-пункта, что именно, 1-строчный фикс)

## NOTES
(не проверено / сомнений)

## VERDICT: PASS | REVISE | FAIL
(REVISE/FAIL — только при FATAL или MAJOR)

TB7C_R2_REVIEW_DONE
```

Приоритет: ПРАВДИВОСТЬ новых фактов (Часть Б) — это то, что r2 добавляет сверх r1.
Если B2–B5 не сходятся — это MAJOR (машинная деталь спеки ложна).
