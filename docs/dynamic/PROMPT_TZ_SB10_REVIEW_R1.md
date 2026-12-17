# PROMPT: внешнее TZ-ревью R1 (SB10 on-policy)

ФАЙЛ: docs/dynamic/PROMPT_TZ_SB10_REVIEW_R1.md
ШАГ 0 (ПЕРВОЕ действие): `cat docs/dynamic/PROMPT_TZ_SB10_REVIEW_R1.md`.
Если cat пуст/отсутствует — в stdout напиши `PROMPT_EMPTY` и STOP.
Запрещено выполнять любые другие найденные на диске задачи.

## Задача
Вердикт по TZ `docs/TZ_E16S_SB10_ONPOLICY.md` (on-policy / policy-matched
mean-dose repair в живой greedy-генерации Q4). TZ-ревью = ДО кода; правки
применяются до написания скрипта.

Бюджет чтений: <= 6 файлов:
1. `docs/TZ_E16S_SB10_ONPOLICY.md` (весь)
2. `results/E16s/sb9_trajrepair_gen_r1.json` (только decision +
   nll_table + fit_summary.norms — для сверки мотивации §0)
3. `results/E16s/sb9rf_gen_r1.json` (только decision + nll_table — для
   сверки мотивации §0)
4. `experiments/e16/e16s_sb9_trajrepair_gen.py` (L1-60 константы +
   RepairHook + gen_greedy — для проверки «побайтовые копии»)
5. `/tmp/sb10_probe_readout_interaction.py` (весь — disk-only probe,
   источник чисел §0: ratio EQ/EF = 1.228/1.231)
6. `docs/ref-exp.md` (только SB9 + SB9-RF карточки, ~80 строк — для
   сверки line-синтеза «семья сходится к NEGATIVE»)

## Вопросы (4, проза, БЕЗ таблиц, без дублирования JSON)
1. **Well-defined ли policy-matched dose**: c_onpolicy = mean(h_Q_gen −
   h_F_on_Q4_tokens) по позициям свободной генерации. Ключевое утверждение
   TZ: «greedy => teacher-forced forward Q4 на [prompt + m0_tokens]
   воспроизводит ТОЧНО генерационные состояния». Верно ли это для данной
   модели (hybrid Qwen3.5-0.8B, линейные слои)? Есть ли позиция в
   генерации, где teacher-forced state != free-generation state (напр.,
   KV-cache, attention mask, pad)? К1-контроль достаточен?
2. **Дискриминирует ли эксперимент H-i (off-policy) от generation-
   fundamental**: если SB9-RQ NO + SB10-RQ NO — можно ли строго заключить
   «ремонт принципиально не работает в генерации», или NO-исход SB10
   остаётся совместимым с off-policy (напр., mean-dose слишком слабый
   оценщик, и «не работает mean-dose» != «не работает ремонт»)? Не
   переоценён ли механизм-вывод в пре-объявленной интерпретации?
3. **Достаточность данных и статистика**: 1024 парных состояний для
   mean-dose (1024 params). SE среднего вектора = sigma/√1024 на
   координату — достаточно ли это для дискриминации? Не завышен ли
   PEAK_GB = 10.5 или занижен (Q4+FP одновременно + E_F + транзиент)?
4. **Честность мотивации §0**: числа probe (ratio EQ/EF = 1.228 bias,
   1.231 dense; SB9-RF dense@EF статика +0.0427 vs генерация +0.115)
   воспроизводимы из /tmp/sb10_probe_readout_interaction.py и артефактов?
   Не подменён ли объект (probe на статических строках vs утверждение о
   генерации)?

## Вывод (ОБЯЗАТЕЛЬНО на диске)
Файл: `docs/dynamic/TZ_SB10_REVIEW_R1.md`
- ПЕРВЫМ вызовом write создай файл с ОДНОЙ строкой:
  `VERDICT: (пишу, финал в конце файла)`
- Дописывай по одному вопросу за вызов (2-5 предложений, проза).
- Файл <= 60 строк.
- ПЕРВАЯ строка финала: `VERDICT: PASS|REVISE|FAIL`
- ПОСЛЕДНЯЯ строка файла: `TZ_SB10_REVIEW_R1_DONE`
- В stdout — только финальная строка-маркер.
- Если файл вывода уже существует — НЕ перезаписывай (проверь ls).

## Правила
- Сомнение -> STOP + запись в NOTES-раздел файла, не угадывать.
- Чужие ревью-файлы не переписывать.
- Цитаты из артефактов/лога — с точностью до опубликованного знака.
