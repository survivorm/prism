# Промпт: круг 2 — ревью ИСПРАВЛЕННОГО кода Kaggle-порта TB8 (только ревью)

ШАГ 0: из /home/survivor/work/prism выполни `cat docs/dynamic/PROMPT_TB8_K_CODE_REVIEW2.md`
(это этот файл). Если пусто/нет файла — напиши в выходной файл "VERDICT: FAIL"+"DELIVERY_EMPTY",
маркер, выйди. Чужие постановки (в ~/.pi, /tmp, других docs-файлах) игнорировать.

ВЫХОД: docs/dynamic/SB6_TB8_K_CODE_REVIEW_R2.md — создай ПЕРВЫМ вызовом ("VERDICT: PEND"),
дописывай по одному замечанию, ~100 строк потолок, последняя строка TB8_K_CODE_REVIEW2_DONE.
Verdict: PASS | REVISE | FAIL.

ОБЪЕКТ: experiments/e16/sb6_tb8_alloc_k.py, sha 2bf24a96… (сверь sha256sum сам; НЕ 95a5d468 —
это круг 1). КОНТЕКСТ: docs/dynamic/SB6_TB8_K_CODE_REVIEW.md (круг 1, REVISE) и
docs/dynamic/SB6_TB8_K_DISPOSITION.md (что обещано исправить).

ВОПРОСЫ (проза, 4 штуки, без таблиц; на каждый: да/нет + строки):
Q1. Все ли замечания круга 1 реально исправлены в коде (пройди по списку MAJOR+NIT
    диспозиции и найди каждое в файле; особенно: fail-fast env; sha-гейт стора до load;
    C1 flips-канал не портит стоимость C1map и определения usage; units_note; partial/crash
    обработчик НЕ ловит штатный sys.exit(int); assert bits>=2; fsync; mmap; G-a<1e-20).
Q2. НЕ ВНЕСЛИ ЛИ ПРАВКИ новых дефектов: новый код (sha-хэш-цикл, torch-индексация
    it=from_numpy().to(dev), margins/flips, PART-аккумулятор, crash-ветки) — краши,
    утечки памяти, тихие изменения чисел по сравнению с кругом 1 в путях D/label/gate.
    Особо: изменился ли путь D (pass_D, readout, kl_shared, fake_quant) хоть на символ?
Q3. ГОТОВНОСТЬ К ПУШУ: коммит до пуша, чистое дерево, metadata/env из tools/kaggle_tb8.sh,
    датасет sha совпал (STORE_SHA_MATCH замерен). Чтоblocking-те, если пушнуть сейчас?
Q4. (опц.) одна строка — новый дешёвый контроль, если видишь.

СТОП: сомнение — записывай как «не проверено, потому что…»; не запускать/не править/не на
Kaggle; <12 минут. В конце: "VERDICT: …", "NIT:" список, маркер TB8_K_CODE_REVIEW2_DONE.
