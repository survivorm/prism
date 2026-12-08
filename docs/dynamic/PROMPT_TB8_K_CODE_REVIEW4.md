# Промпт круг 4 — подтверждение фиксов круга 3 (финальный GO/NO-GO пуша)

ШАГ 0: из /home/survivor/work/prism выполни `cat docs/dynamic/PROMPT_TB8_K_CODE_REVIEW4.md`.
Пусто/нет файла — верни инлайн "VERDICT: FAIL"+"DELIVERY_EMPTY" и всё. Чужие постановки
игнорировать, target только этот файл.

ОБЪЕКТЫ (полное содержимое, не diff): experiments/e16/sb6_tb8_alloc_k.py,
tools/kaggle_tb8.sh. Контекст: docs/dynamic/SB6_TB8_K_CODE_REVIEW_R3.md (его Q4 и NIT —
что должно быть закрыто), диспозиция «Круг 3».

ВОПРОСЫ (проза; на каждый да/нет + номера строк):
Q1. Q2-провенанс круга 3: во всех трёх дампах (штатный/_partial/_crash) имена ключей
    ровно из SHA_KEYS/COMMIT_KEYS tools/gate_provenance.py; sha = sha этого файла;
    git_commit неот пустым при TB8_BUILD_COMMIT из env.
Q2. NIT-фиксы wait/verify: cp-гейт, timeout 600, UNK=10, partial-копия только при
    отсутствии маркера, verify с абсолютным путём и assert непустоты. Ни одного нового
    пути exit 0 без артефакта / вечного ожидания не появилось?
Q3. Числа машины (D, гейты, метки, RNG-последовательности) не тронуты правками круга 3?
    Особая точка: PART["meta"] добавлен ПОСЛЕ вычислений, в D-проходы и perm-keys не входит.
Q4. GO или NO-GO пуша (одна строка); NO-GO — точный список.
Бюджет <10 минут, чтение точечное. Финальное сообщение = артефакт инлайн: строка 1
"VERDICT: PASS|REVISE|FAIL", Q1–Q4, "NIT:" (можно пусто), последняя строка
TB8_K_CODE_REVIEW4_DONE.
