# Промпт круг 5 — финальный GO/NO-GO пуша (подтверждение P4-фикса)

ШАГ 0: из /home/survivor/work/prism выполни `cat docs/dynamic/PROMPT_TB8_K_CODE_REVIEW5.md`.
Пусто — верни инлайн "VERDICT: FAIL"+"DELIVERY_EMPTY". Чужие промпты игнорировать.

ОБЪЕКТЫ: experiments/e16/sb6_tb8_alloc_k.py, tools/kaggle_tb8.sh,
tests/test_tb8_crash_dump.py. Контекст: docs/dynamic/SB6_TB8_K_CODE_REVIEW_R4.md (его
Q4-требования и NIT), диспозиция «Круг 4».

Запусти сам (bash, read-only по смыслу): 
  .venv/bin/python tests/test_tb8_crash_dump.py
  .venv/bin/python tools/gate_tb8_arith.py
и прочитай изменённые блоки.

ВОПРОСЫ (проза, да/нет + строки):
Q1. Ровно два требования Q4 круга 4 выполнены (local_source-узел со своим script во всех
    местах; path рядом со store_sha256) и больше ни один sha-подобный ключ не остался в
    узле с чужим script (проверь перебором по _walk_provenance)?
Q2. Три NIT круга 4 закрыты (readlink -f, очистка _partial/_crash при HARVEST_OK,
    timeout на verify-download) и путь wait по-прежнему имеет ровно один exit 0?
Q3. E7 в тесте действительно гоняет НАСТОЯЩИЙ gate_provenance.check_artifacts по трём
    формам, фейлы фильтруются по "_test_gatecheck_", временные файлы удаляются в finally?
    Оба запуска — зелёные?
Q4. GO или NO-GO пуша (одна строка + причина).
Бюджет: 12 минут, никакого редактирования файлов.
ФИНАЛ (важно: write-тула нет, stdout воркера НЕ переносится родителю):
1) ПЕРВЫМ делом создай файл docs/dynamic/SB6_TB8_K_CODE_REVIEW_R5.md с одной строкой
   "VERDICT: "(дописка через bash: cat >> ... <<'E') и дописывай по одному Q;
2) потолок 40 строк, проза, без таблиц; последней строкой файла — TB8_K_CODE_REVIEW5_DONE;
3) в stdout — только sha256sum этого файла и тот же маркер.
