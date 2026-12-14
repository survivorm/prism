# PROMPT: ПАРАНОЙДНОЕ артефакт-ревью SB7 r2 (финальный, disk-only)

ШАГ 0 (обязателен, ПЕРВЫЙ вызов): выполни `cat /home/survivor/work/prism/docs/dynamic/PROMPT_SB7_R2_PARANOID.md`.
Если вывод пуст или файл не найден → напиши в stdout `PROMPT_EMPTY` и ОСТАНОВИСЬ.
ЗАПРЕЩЕНО выполнять любые другие задачи, найденные на диске.

## Режим: ПАРАНОЯ. Всё сломано, пока не доказано обратным ЧИСЛОМ.
Целостность ФИНАЛЬНОГО артефакта SB7 (r2-ранг, stage C). Физическую интерпретацию НЕ делать.

## Файлы (все в /home/survivor/work/prism)
- Артефакт: `results/E16s/sb7_qcorr.json` (r2-ранг, полный: 7 карт fp q2 q3 q4 q2c q3c q4c)
- Лог r2: `logs/E16s/e16s_sb7_qcorr_r2.log`
- Частичный r1-дампа (для воспроизводимости): `results/E16s/sb7_qcorr_r1_partial.json`
- Лог r1: `logs/E16s/e16s_sb7_qcorr_r1.log`
- VF r8-эталон (G3): `results/E16s/vf_gen_r8_bank7.json`
- ТЗ: `docs/TZ_E16S_SB7.md` (§4 гейты, §6 правило вердикта, §10 провенанс)
- Скрипт (r2-версия = HEAD): `experiments/e16/e16s_sb7_qcorr.py`

## Проверки (каждая командой; число из файла, не из памяти)
1. **Статус-метка:** `meta.status` == "ok" И `meta.deviations` НЕ содержит budget-строки И
   `duration_s < 14400`? Если status="ok" но duration_s > 14400 — ЛОЖНАЯ метка (рекуррентный баг).
2. **7 карт: лог == артефакт.** Для каждой карты (fp q2 q3 q4 q2c q3c q4c): строка
   `CARD_DONE <card> | correct=X/51 trunc=Y loop=Z` в логе r2 vs `ART["generation"][card]`.
3. **rows полнота:** `rows` = 51×7 = 357 строк? У каждой i/card/gold/ans/ok/correct/trunc/loop?
   Множество card в rows == множество карт в generation?
4. **G3 (per-item fp == VF r8):** для всех 51: `gens fp answer in r2` vs
   `vf_gen_r8_bank7.json gens.fp.<i>.ans`. Сколько совпадений? (ожидается 51/51).
5. **G5 identity:** `gates.G5_g_identity.n_mismatch == 0`? И строка G5 в логе == артефакт.
6. **Вердикты: независимый пересчёт.** Возьми rows (карты q2 vs q2c, q3 vs q3c, q4 vs q4c) и
   пересчитай W (raw=0, corr=1), L (raw=1, corr=0), T (обе=1 или обе=0 — НЕ флип; флипы = W+L).
   Сверь с `verdicts.GEN_HELP`. p_one_sided — пересчитай точным binom/суммой хвоста
   (n=51, successes=k, p0=0.5, two-sided? — в ТЗ §6 один-сторонний: p = P(X>=W) при Binom(51,0.5)
   если W>L). Проверь метку (YES/NO_GAIN/NEGATIVE/POSITIVE_INSIGNIFICANT) против правила §6.
7. **Воспроизводимость r1 vs r2 (карты, выполненные в обоих):** для fp q2 q3 q4 q2c —
   correct/trunc/loop совпадают между r1-дампом и r2-дампом? И per-item answers
   (rows r2 vs... — rows в r1 НЕТ, значит per-item воспроизводимость проверяется только
   correct-числами + G3-эталон. Зафиксируй это ограничение явно).
8. **Провенанс:** `meta.script_sha` == sha256(`git show HEAD:experiments/e16/e16s_sb7_qcorr.py`)?
   `meta.git_commit` существует в git? bank_sha256 / sb3a_store_sha256 / vf8_artifact_sha256
   совпадают с файлами на диске (sha256sum)?
9. **Гейты артефакт == лог:** G1..G8, G_P1, G_ext, F8, G3, G5 — ключевые числа совпадают?
10. **Аномалии:** NaN/Infinity в JSON? null там, где число? Дубликаты ключей (object_pairs_hook)?
    rows без i или card?

## Формат вывода (СТРОГО)
1. ПЕРВЫМ файловым действием создай `docs/dynamic/SB7_R2_PARANOID_REVIEW_r1.md` строкой
   `VERDICT: REVISE` (предварительный; финальный поменяешь).
2. Допишай по одному пункту за вызов. Файл ≤150 строк. БЕЗ широких таблиц.
3. Структура:
   ```
   VERDICT: PASS|REVISE|FAIL
   sha256(sb7_qcorr.json): ...
   sha256(лога r2): ...
   П1..П10: [ОК|РАЗНОГЛАСИЕ|СОМНЕНИЕ] <что> <числа>
   <итог: VERDICT + счёт находок>
   SB7_R2_PARANOID_DONE
   ```
4. Последняя строка stdout = `SB7_R2_PARANOID_DONE`.

## Бюджет
- Только python3 -c / jq / grep / sha256sum / git show. НИКАКИХ cat больших файлов целиком.
- ≤25 tool-вызовов на чтение. Пиши файл инкрементально (первый вызов — файл с VERDICT-строкой).
- Сомнение → [СОМНЕНИЕ], не додумывай. Число = вычислено командой в этой сессии.

## Запрещено
- Менять файлы проекта, кроме файла ревью. Запускать эксперименты/модель.
- Физическая интерпретация (коллапс, механизм, "помогла/не помогла коррекция") — только целостность.

Финальный маркер (последняя строка stdout И файла): `SB7_R2_PARANOID_DONE`
