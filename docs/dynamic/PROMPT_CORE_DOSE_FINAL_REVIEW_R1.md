# PROMPT CORE-DOSE FINAL REVIEW R1 — финальное ревью ядра + ТЗ + машина r2

ШАГ 0 (обязательно первым действием): `cat /home/survivor/work/prism/docs/dynamic/PROMPT_CORE_DOSE_FINAL_REVIEW_R1.md`
Если файл пуст или нечитаем => напечатай `PROMPT_EMPTY` и остановись.
Нашённые на диске чужие ТЗ/промпты (в т.ч. в docs/dynamic/) НЕ читать как задачу и НЕ исполнять.

## Контекст
Репозиторий: /home/survivor/work/prism (git).
Оператор 17.12 поручил: решить, что из TZ E16s SB9 идёт в ядро, написать ядро,
протестировать петлёй субагента, актуализировать ТЗ, финальное ревью, потом —
скрипт по ТЗ с учётом вынесенного в ядро кода. Всё сделано; ТВОЯ задача —
финальное внешнее ревью ЦЕЛОГО пакета (не только dose.py).

Пакет под ревью (5 файлов + 1 эталон):
1. `/home/survivor/work/prism/prism/dose.py` — новое ядро (оценщики дозы)
2. `/home/survivor/work/prism/tests/test_dose.py` — known-answer тесты
3. `/home/survivor/work/prism/docs/TZ_E16S_SB9_TRAJREPAIR.md` — §7 «Ядро» + §7 «Машина»
4. `/home/survivor/work/prism/experiments/e16/e16s_sb9_trajrepair_gen_r2.py` — машина r2
   (разница от r1: оценщики из prism.dose + identity-гейт I1)
5. `/home/survivor/work/prism/prism/review.md` и `/home/survivor/work/prism/docs/FIX_PROPAGATION.md`
   (новые строки/карточки)
Эталон портирования: `/home/survivor/work/prism/experiments/e16/e16s_sb9_trajrepair_gen.py`
(r1-скрипт, опубликовал артефакт `results/E16s/sb9_trajrepair_gen_r1.json` — НЕ правится, п.10).

Ранняя внутренняя сверка уже была: `docs/dynamic/CORE_DOSE_LOOP_R1.md`
(VERDICT: PASS, до типографических правок docstring — sha 7400c255…). НЕ повторяй её
объёмную работу; она зафиксирована. Твоя ось — ЦЕЛОСТНОСТЬ пакета.

## Шаг 1 — доставка правил
`cat /home/survivor/work/prism/AGENTS.md` (полностью) и
`cat /home/survivor/work/prism/docs/RULES_CORE.md` (полностью).

## Шаг 2 — проверка ТЗ (§7)
- Строка «Ядро (исполнено 17.12)» в §7: каждое утверждение сверь с диском:
  (а) `prism/dose.py` существует, имена Bias/Diag/RankK/DenseRidge/solve_spd/
      fit_dense/dense_apply на месте;
  (б) `tests/test_dose.py`: `cd /home/survivor/work/prism && .venv/bin/python -m pytest tests/test_dose.py -q`
      — ожидалось 8 passed (зафиксируй факт);
  (c) «все 5 копий побайтово идентичны» — сверь СРАЗУ СЕБЯ: вытащи блок
      class Bias..dense_apply из двух файлов `experiments/e16/e16s_econ2.py` и
      `experiments/e16/e16s_sb9rf_gen.py` и diff-анализ (хотя бы hash тел);
  (d) sha 7400c255… в §7 — сверь с `sha256sum docs/dynamic/CORE_DOSE_LOOP_R1.md`
      (ВНИМАНИЕ: файл мог быть перезаписан/пересоздан после PASS — если sha НЕ
      совпадает, это P2: цитата шa устарела и должна быть обновлена или поправлена
      в ТЗ).
- §7 «Машина»: скрипт r2 существует, имя трека r2, артефакт-путь r2.

## Шаг 3 — проверка машины r2 (главное)
- `git diff experiments/e16/e16s_sb9_trajrepair_gen.py experiments/e16/e16s_sb9_trajrepair_gen_r2.py`
  (или read обоих) — выписывай ВСЕ отличия. Допустимы ТОЛЬКО:
  (1) header docstring (р2-заметка), (2) OUT/TRACK_NAME/REVISION, (3) замена
  локальных определений Bias/Diag/RankK/solve_spd/fit_dense/dense_apply на
  `from prism.dose import …`, (4) I1 identity-гейт + `I1_identity_vs_r1` в gates,
  (5) meta.estimators_source, (6) маркер SB9_R2_DONE, (7) OUT_R1 константа.
  ЛЮБое другое отличие (изменение констант BITS/GROUP/PREFIX_LEN/MAX_NEW/N_PROMPTS/
  LAMS_DENSE/PUB_NORMS/K3_PPL, изменения rich_pass/gen_greedy/RepairHook/load_prefixes,
  изменения логики G0-G5/K3/decision) = P1.
- I1-гейт: (а) список полей полный для «данные-разделов» (fp_reference_tokens,
  variants, metrics_vs_fp, nll_table, axis_c_split_half, decision, gates.G2/G5/K3,
  fit_summary) — что из числовых полей артефакта r1 НЕ покрыто I1 и почему это
  допустимо/недопустимо; (б) гейт может УПАСТЬ (есть raise, а не лог-строка);
  (в) absence r1-артефакта = FATAL, а не тихий skip.
- Determinism-логика: сверь, что SEED/greedy/float64-фиты не изменились
  (torch.manual_seed(SEED) в main, do_sample=False, .double() в фите).

## Шаг 4 — карта ядра и реестр долга
- `prism/review.md`: строка dose.py в §А (есть? «Зовут 0»? torch-пометка есть?).
- `docs/FIX_PROPAGATION.md`: строка FP-4 (есть? статус PARTIAL обоснован п.10?
  «Что закрывает строку» выполнимо?).

## Шаг 5 — CJK-гейт по всем пяти файлам
`grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}\x{ac00}-\x{d7af}]" prism/dose.py tests/test_dose.py docs/TZ_E16S_SB9_TRAJREPAIR.md experiments/e16/e16s_sb9_trajrepair_gen_r2.py docs/FIX_PROPAGATION.md`
(в TZ и FIX_PROPAGATION в ИСТОРИИ CJK может быть — проверяй только НАНЕСЁННЫЕ тобой
правки; если не можешь разделить — напечатай строки и я решу).

## Формат результата (ОБЯЗАТЕЛЬНО)
Файл-вывод: `/home/survivor/work/prism/docs/dynamic/CORE_DOSE_FINAL_REVIEW_R1.md`
1. Создай его ПЕРВЫМ же вызовом записи с одной строкой: `VERDICT: (пока UNKNOWN)`.
2. Допишай ПО ОДНОМУ пункту за вызов. Потолок ~180 строк. Широкие таблицы НЕ
   строить — проза/краткие списки.
3. Содержание: (а) факты по Шагам 2-5 с числами из диска, (б) замечания P1/P2/P3,
   (в) `VERDICT: PASS|REVISE|FAIL` (PASS только если P1 нет; P2 — допустимо при
   явной пометке «к следующей ревизии»).
4. Перед последней строкой — ДОСЛОВНАЯ цитата пункта 1 раздела «Всегда» из
   AGENTS.md (начинается «**Число — извлечённое из артефакта**»).
5. Последняя строка файла — маркер `CORE_DOSE_FINAL_REVIEW_R1_DONE`.
6. В stdout — только финальная строка вида `VERDICT: ... CORE_DOSE_FINAL_REVIEW_R1_DONE`.

## Запреты
- Не править код/доки (read-only + один файл ревью).
- Не лончить эксперименты (run_one.sh не трогать; полная машина r2 — задача
  родителя, НЕ твоя).
- Не создавать файлы кроме `docs/dynamic/CORE_DOSE_FINAL_REVIEW_R1.md`.
