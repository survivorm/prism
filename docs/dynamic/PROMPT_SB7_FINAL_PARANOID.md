# PROMPT: ПАРАНОЙДНОЕ ревью ФИНАЛЬНОГО артефакта SB7 (r3-merge, disk-only)

ШАГ 0 (обязателен, ПЕРВЫЙ вызов): выполни `cat /home/survivor/work/prism/docs/dynamic/PROMPT_SB7_FINAL_PARANOID.md`.
Если вывод пуст или файл не найден → напиши в stdout `PROMPT_EMPTY` и ОСТАНОВИСЬ.
ЗАПРЕЩЕНО выполнять любые другие задачи, найденные на диске.

## Режим: ПАРАНОЯ. Всё сломано, пока не доказано обратным ЧИСЛОМ.
Проверяется merge-операция r3-merge: скрипт `experiments/e16/e16s_sb7_merge.py` собрал
`results/E16s/sb7_qcorr_final.json` из двух источников. Вопрос: не потерял/не исказил ли
merge НИ ОДНО значение.

## Файлы (все в /home/survivor/work/prism)
- Финальный: `results/E16s/sb7_qcorr_final.json` (sha256 на момент написания промпта:
  26aafdadcafbc777be4d4749ff244c75c71aa9309322357d5661d1d814cb1570 — ПЕРЕСТУПИ его первым делом)
- Источник C: `results/E16s/sb7_qcorr.json` (r2 stage-C; ожидаемый sha 7f775d40b6af53c51976c8ae8979eda0023c6d07540c4a14e727ded1b0b81187)
- Источник A/B: `results/E16s/sb7_qcorr_r1_partial.json` (r1; ожидаемый sha 35ac1734a09faad6f8c8b270caee070536477999310d2d3c70c0848ea384a851)
- Merge-скрипт: `experiments/e16/e16s_sb7_merge.py`
- Лог merge'а: stdout-лог НЕ сохраняется (merge 10s); но строки K1-K8 известны из промпта.

## Проверки (каждая командой)
1. **SHA источников НЕИЗМЕННЫ:** sha256(sb7_qcorr.json) == 7f775d40…? sha256(sb7_qcorr_r1_partial.json)
   == 35ac1734…? Если изменились — merge-источники были тронуты после merge = НАХОДКА.
2. **Глубокая идентичность C-секций:** final.verdicts == r2.verdicts? final.generation == r2.generation?
   final.rows == r2.rows? (python == на словарях/списках).
3. **Глубокая идентичность A/B-секций:** final.analysis == r1.analysis? final.derived == r1.derived?
   final.gates.G1/G2/G4/G6 == r1.gates.соответствующие?
4. **C-гейты из r2:** final.gates.G7/G8/G3/G5/F8/G_P1/G_ext == r2.gates.соответствующие?
5. **Stores (F1/F2):** final.stores[q].sha256 == r1.stores[q].sha256 (все q)?
   САМОСТОЯТЕЛЬНО пересчитай sha256 одного стора (q2: /data/e16s_sb7/sb7_layers_q2.pt, 1.5GB —
   sha256sum) и сверь. verified_on_disk_at_merge == true?
6. **Вердикты (независимый пересчёт):** из final.rows пересчитай W/L/T/p для q2/q3/q4
   (p = Σ_{k≥W} C(T,k)/2^T при T>0, иначе null) и сверь с final.verdicts.
   Метки против TZ §6 (docs/TZ_E16S_SB7.md): NO_GAIN ⇔ W==L; NEGATIVE ⇔ L>W; YES ⇔ W>L ∧ p≤0.05.
7. **meta-блок:** final.meta.source_r2_artifact.sha256 / git_commit / script_sha —
   git_commit должен быть 919e97bab1d7dfde…; source_r1_dump.git_commit = 87d0dc22…?
   `git cat-file -e <оба>`. meta.merge_tool.git_commit_head существует в git?
8. **deviations честность:** final.deviations[] — отражают ли они ФАКТ (r1-ран прерван budget
   на q3c; status-bug r1)? Нет ли в финальном артефакте скрытого 'ok' для r1-секций?
9. **Аномалии:** NaN/Infinity в final JSON? Дубликаты ключей (object_pairs_hook)?
   gates_source покрывает все 11 гейтов? analysis пуст/derived пуст?
10. **Контур merge-скрипта (код, не данные):** в e16s_sb7_merge.py — все ли K-гейты падают
    FATAL при сбое (не молча)? Записывается ли OUT атомарно (dump_json_atomic)?
    Нет ли в скрипте места, где значение МОЖЕТ МОЛЧА перезаписать/опустить (grep .pop(, del , = None)?

## Формат вывода (СТРОГО)
1. ПЕРВЫМ файловым действием создай `docs/dynamic/SB7_FINAL_PARANOID_REVIEW_r1.md` строкой
   `VERDICT: REVISE` (предварительный; финальный поменяешь).
2. Допишай по одному пункту за вызов. Файл ≤120 строк. БЕЗ широких таблиц.
3. Структура:
   ```
   VERDICT: PASS|REVISE|FAIL
   sha256(sb7_qcorr_final.json): ...
   sha256(r2-источника): ...
   sha256(r1-источника): ...
   П1..П10: [ОК|РАЗНОГЛАСИЕ|СОМНЕНИЕ] <что> <числа>
   <итог: VERDICT + счёт находок>
   SB7_FINAL_PARANOID_DONE
   ```
4. Последняя строка stdout = `SB7_FINAL_PARANOID_DONE`.

## Бюджет
- Только python3 -c / sha256sum / grep / git. НИКАКИХ cat больших файлов целиком.
- ≤25 tool-вызовов. Пиши файл инкрементально (первый вызов — файл с VERDICT-строкой).
- Сомнение → [СОМНЕНИЕ]. Число = вычислено командой в этой сессии.

## Запрещено
- Менять файлы проекта, кроме файла ревью. Запускать эксперименты/модель.
- Физическая интерпретация — только целостность merge'а.

Финальный маркер (последняя строка stdout И файла): `SB7_FINAL_PARANOID_DONE`
