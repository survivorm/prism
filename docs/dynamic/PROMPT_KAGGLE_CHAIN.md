# Задание исполнителю: запустить конвейер phi и отчитаться (без интерпретации)

## Что сделать (одна команда)
```bash
cd /home/survivor/work/prism
setsid nohup bash tools/kaggle_chain.sh --continue-on-fail s1 s2 s3 s4 s5 s6 \
  > results/kaggle_out/chain.out 2>&1 < /dev/null &
echo "started pid=$!"
```
Это отвязанный процесс: он живёт после закрытия терминала. **Больше ничего не запускать.**

## Как контролировать (только чтение, ничего не перезапускать)
```bash
tail -5 results/kaggle_out/CHAIN_STATUS.txt     # одна строка на стадию
tail -20 results/kaggle_out/chain.log           # подробности текущей стадии
grep -c STAGE_OK results/kaggle_out/chain.log
```
Строки статуса: `s1 OK <sha16> duration=...`, `s1 ALREADY <sha16>`, `s1 FAIL <причина>`.
Прогресс одной стадии: `kaggle kernels status voroninmichael/prism-phi-s1` (RUNNING/COMPLETE).

## STOP-условия (остановиться и доложить, НЕ исправлять)
1. В `chain.log` есть `BUSY` — конвейер уже идёт, второй экземпляр запрещён.
2. `FAIL quota` — квота Kaggle кончилась: остановиться, доложить.
3. Одна и та же стадия упала дважды с одинаковой причиной — доложить, не перезапускать.
4. Любая команда длится >30 мин без новых строк в `chain.log` — доложить `tail -50` лога.

## Запрещено
- Запускать `kaggle kernels push` вручную, править файлы в `experiments/` или `tools/`.
- Удалять `results/kaggle_out/phi-s*` (это уже полученные артефакты).
- Перезапускать стадию, у которой в статусе OK/ALREADY (тратит квоту впустую).

## Что считается выполнением
Процесс `kaggle_chain.sh` завершился (проверить `pgrep -af "[k]aggle_chain.sh"` — пусто) И в
`results/kaggle_out/CHAIN_STATUS.txt` есть строка `SUMMARY`. После этого один раз выполнить:
```bash
.venv/bin/python tools/phi_report.py
```
и приложить вывод (сводка соберётся в `docs/dynamic/PHI_STAGES_REPORT.md`).

Финальный маркер ответа: `CHAIN_REPORT_DONE` — последней строкой вывода, после фактического
`SUMMARY`-файла и вывода `phi_report.py`. Без маркера задача не считается выполненной.
