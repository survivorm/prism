# Промпт: ПОВТОРНОЕ ревью exp125 TB7b лестницы — машина r3 (фокус на дельту r2→r3)

РОЛЬ: ты — внешний ревьюер. Предыдущее pre-launch-ревью (машина r2) выдало
VERDICT: REVISE с 1 FATAL + 3 MINOR. Автор применил r3. Твоя задача — проверить, что
(А) все замечания закрыты корректно, (Б) р3-правка НЕ сломала то, что было OK в r2.
Предыдущее ревью: `docs/dynamic/SB6_TB7B_LADDER_CODE_REVIEW.md` (читать — в нём
перечислены OK-пункты, на которые р3 не должна влиять).

## ШАГ 0 (обязателен, страховка от пустой доставки)
```
cat /home/survivor/work/prism/docs/dynamic/PROMPT_TB7B_LADDER_R3_REVIEW.md
```
Если пусто — напиши в файл результата «PROMPT_EMPTY: delivery failure» и остановись.

## Объекты
- Скрипт: `/home/survivor/work/prism/experiments/e16/sb6_tb7b_ladder.py` (машина r3,
  коммит 4d47bbf)
- Предыдущее ревью: `/home/survivor/work/prism/docs/dynamic/SB6_TB7B_LADDER_CODE_REVIEW.md`
- Спека: `/home/survivor/work/prism/docs/dynamic/SB6_TB7B_OFFLINE_LADDER.md` (r2.4)
- Результат: `/home/survivor/work/prism/docs/dynamic/SB6_TB7B_LADDER_R3_REVIEW.md`
- Финальный маркер (последняя строка): `TB7B_LADDER_R3_REVIEW_DONE`

## Разрешено
- Чтение любых файлов; `git log`/`git show` (дельта: `git diff 4d47bbf~1 4d47bbf`).
- Python через `bash -c` heredoc — read-сверки и выполнение ФРАГМЕНТОВ на синтетике
  (<60 с на проверку).
- Запрещены: изменения любых файлов (кроме файла результата), git write, run_one.sh,
  сеть.

## Бюджет
~12 минут, ≤ 15 команд. Скелет — первым.

## Чек-лист (каждый: FIXED / NOT_FIXED / REGRESSION + доказательство)

- **R1 (FATAL, гейт 5.1 eq-doc).** (а) Скрипт: гейт 5.1 считает `pd_rtn4 =
  per_doc_means(kl["rtn4"], starts, rows, n_docs)` и сравнивает `pd_rtn4.mean()`
  с 0.04557 (НЕ `kl["rtn4"].mean()`). (б) `per_doc_means` (модульная) — верна:
  вычисли на синтетике (2 дока разной длины) что eq-doc ≠ per-pos и функция даёт eq-doc.
  (в) Целевое 0.04557 действительно eq-doc exp123: сверь с кодом
  `experiments/e16/sb6_damage_split.py` (per_doc(kl_qe) → .mean()) и с артефактом
  `results/E123...`/`results/E16s/exp123_sb6_damage_split_r2.json` (eq 0.0455714727).
  (г) Артефакт несёт ОБА числа (eq_doc и per_pos) + target_definition.
- **R2 (MINOR, гейт 5.4 + E').** (а) В цикле узлов: `ep_nan[nm] = isnan|isinf(E_p)`;
  (б) в гейт-секции 5.4: `ep_nan` входит в nan_bits (`f"{nm}.E_p"`) и в
  gate_fail; (в) в артефакте: gate_5_4_nan несёт e_p + note; (г) спека r2.4 §5 п.4
  описывает ИСПОЛНЯЕМОЕ правило (gate_fail), не цензурную ветку.
- **R3 (MINOR, q3 оба CI).** (а) В out["q3"]: `delta_D_ci_gptq2` и `delta_D_ci_terth2`
  (оба, без условия); (б) `delta_D_ci_selection` — объявлен post-hoc; (в) старый
  `delta_D_ci` (условный выбор) удалён — нет дубля.
- **R4 (регрессии r2-фиксов).** (а) `achieved = ((cand-E).norm()/E.norm()).item()`
  не тронут; (б) logit_rms по-прежнему per-position (`lr[nm][sl] = ((z-zF).pow(2).mean(1)).sqrt()...`);
  (в) d_perm/permd-selfcheck, G-a, G-экв — не тронуты (git diff).
- **R5 (регрессии структуры).** (а) RUN/OUT/trackio revision/machine_subrevision — r3
  везде консистентно (grep); (б) локальная `per_doc` в bootstrap удалена, bootstrap
  использует `per_doc_means(kl[nm], starts, rows, n_docs)`; (в) нет мёртвого кода
  (git diff: что удалено — не используется больше нигде; что добавлено — используется);
  (г) py_compile OK.
- **R6 (соответствие спеке r2.4).** Спека §5 п.1 (eq-doc + 42×-факт), §5 п.4
  (gate_fail, не цензура), r2.4-хедер — согласованы со скриптом (термины/числа:
  0.04557, 1.5e-06, 2.01e-04, 42×, 4.809e-06).
- **R7 (память/производительность не изменились).** r3-правки не добавляют резидентных
  тензоров (pd_rtn4 — 512-массив, ep_nan — bool-словарь). Подтверди по diff.

## Формат файла результата
```
# Повторное ревью exp125 TB7b лестницы (машина r3, 08.12)
(кто/что — 2 строки)

## R1..R7
каждый: FIXED / NOT_FIXED / REGRESSION / OK + доказательство

## ЗАМЕЧАНИЯ (FATAL / MAJOR / MINOR)

## NOTES
(не проверено / сомнений)

## VERDICT: PASS | REVISE | FAIL
(запуск — только при PASS)

TB7B_LADDER_R3_REVIEW_DONE
```

Если R1 (FATAL) не закрыт — это снова FATAL. Если R4/R5 нашли регрессию — MAJOR.
