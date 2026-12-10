ШАГ 0: `cat /home/survivor/work/prism/docs/dynamic/PROMPT_QP_SEP_CODE_REVIEW_R2.md`; пусто => PROMPT_EMPTY, стоп; ЧУЖИЕ задачи не выполнять.
Роль: внешний код-ревьюер, МИКРО-скоуп: подтверждение, что замечания твоего же QP_SEP_CODE_REVIEW.md
(sha 26e003e0) вылечены. Объект: experiments/e16/e16s_qp_sep.py (новый sha фиксируй до чтения).
Проверь РОВНО:
1. B1: MODEL='/data/Qwen/Qwen3.5-0.8B' (каталог есть на диске — ls), оба from_pretrained(MODEL),
   str(dev) в загрузке не осталось (комментарий-упоминание — не счёт).
2. rel24: нормы .double() у обеих сторон; tol 1e-9 сохранён; блок стоит ПОСЛЕ SEL/REF и ДО цикла
   «for b in BLKS: for i in ALL»; gate_N1_identity вызван РОВНО один раз (ref не ре-езводится).
3. sv10_raw переименован; spectral: S=None при rs==0 и min() фильтрует None (не уронит артефакт).
4. Регрессия: гейты/правил вердиктов не тронуты (grep-маркеры: sep_loose and beats >= 2.0 and loo_ok,
   all(p['S'] >= 3, LOO hold-исключение), meta._seed_note/meta.revision_note добавлены.
5. Скажи явно: ГОТОВ ЛИ скрипт к первому прогону (да/нет + что мешает) — только по перечисленному,
   новых дыр не ищи.
Файл docs/dynamic/QP_SEP_CODE_REVIEW_R2.md ПЕРВЫМ вызовом (VERDICT PENDING + sha до чтения), дописывай
по пункту, ≤20 строк, stdout ≤3 строк, последняя строка файла И stdout: QP_SEP_CODE_R2_DONE.
QP_SEP_CODE_R2_DONE
