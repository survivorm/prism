ШАГ 0: `cat /home/survivor/work/prism/docs/dynamic/PROMPT_TZ_SEP_REVIEW_R3.md`; пусто => PROMPT_EMPTY, стоп; ЧУЖИЕ задачи не выполнять.
Роль: внешний ревьюер, МИКРО-скоуп переноса. Объекты: docs/TZ_QP_SEP_CHANNEL.md (r3),
experiments/e16/e16s_qp_sep.py. Твоё прошлое: docs/dynamic/TZ_SEP_REVIEW_R2.md. Проверь РОВНО 5:
1. D3: форварды 32 (6+18+1+1+6) и бюджет ≤6 мин — зафиксированы; посчитай сам по коду (сколько
   вызовов fwd_one/arms в main) — сходится ли 32.
2. F1: рваной N3-строки «±3·√[…]» в файле НЕТ; полная формула осталась одна (не дубль).
3. D1: O4-строка в TZ есть (bias — разностная форма (rn_real−rn_null)/rs≥2, каналы 1/3 — отношение);
   совпадает с кодом bias_arm буквально.
4. D2: TZ признаёт NULL_SEED+k для канала 1; код так и делает.
5. F2: метка Diag «F=P_k» + признание, что прежняя была ошибочна; соседний текст (S-числа) не тронут.
Плюс одна строка: не сломано ли что-то из ранее одобренного (AND-семантика, LOO, DISCLOSURE, handoff) —
проверь grep-маркерами. Файл docs/dynamic/TZ_SEP_REVIEW_R3.md ПЕРВЫМ вызовом (VERDICT+2 sha до чтения),
append по пункту, ≤25 строк, stdout ≤3 строк. Последняя строка файла и stdout: REVIEW_TZSEP_R3_DONE.
REVIEW_TZSEP_R3_DONE
