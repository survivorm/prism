# Промт: ревью ТЗ STRAYED S2 (решение: КОМПАКТНО, время-бокс 15 мин)

Ты — внешний ревьюер **текста ТЗ** (не исполнителя). Объект: `docs/dynamic/TZ_STRAYED_S2.md`
(задача №3 очереди `docs/dynamic/STRAYED_RUNBOOK.md`). У тебя нет памяти сессии.
Только чтение файлов + лёгкие пересчёты (python для арифметики из JSON). **Не грузи кэши,
не запускай форварды/скрипты прогонов.**

**ВРЕМЯ-БОКС: 15 минут.** Работай компактно: пиши ФАЙЛ ОТЧЕТА ПО МЕРЕ ПРОВЕРКИ (создай
файл сразу с шапкой и заполняй), а не в конце. Если времени заканчивается — обнови
VERDICT + маркер даже при неполных проверках (пометь «не проверено»).

## Файлы (sha256 пересчитай сам; читай выборочно, по делу)
1. `docs/dynamic/TZ_STRAYED_S2.md` — объект.
2. `docs/dynamic/STRAYED_RUNBOOK.md` — пункт S2 (строки ~120–127): буква runbook.
3. `results/exp01_coherence_v6.pinned.json` — поля `layers.{6,12,18,22}.C_at_sigma_d_b`
   (ожидание 0.0010292…/0.019631…/0.118710…/0.099864…) и `params.pool_fp = e36a3157767d555f`.
4. `prism/jacobian.py` — `softmax_jacobian` (gauge-free J): формула ТЗ §2.
5. `prism/spectral.py` — `snr_e14_parts`: формула SNR (signal/var, var = mean_sq − signal).
6. `results/_audit_checks/null_registry.json` — записи N1, N2 (ссылка ТЗ §4).
7. `docs/dynamic/TZ_STRAYED_S1.md` — формат-эталон (схема/STOP/маркер).

## Проверки (коротко; каждая — OK / PROBLEM + цифра/цитата)
1. Самодостаточность: пути точные, константы заданы (0.02, 2000, seed, 4096, 917504,
   3670016 — пересчитай произведения).
2. Формулы: gauge-free J = softmax_jacobian (код); SNR = snr_e14_parts (код);
   C_b_cs = Frobenius-косинус, скоуп пар diff_doc: 8×7×128×128/домен = 917504 (пересчитай);
   pred = SNR/(1+SNR).
3. Пре-регистр: pass/fail (|C_b_cs − pred| < 0.02) + decision rule причины
   (level → unexplained) однозначны, зафиксированы до прогона.
4. Каналы: formal = cross-sample (та же популяция); pinned = диагностика с заранее
   названными expected causes; L23 без pinned — учтено.
5. Нули: N1 (не N2) для матричного косинуса; оговорка K=64 vs K=128.
6. Бутстрап: юнит = документ (32), кратность r[a]·r[b] — сверь с кодом
   `experiments/_audit_checks/s1_self_bridge.py` (np.bincount/np.repeat по документам).
7. Схема артефакта §5: поля достижимы из §2–3 (c_b_pinned = null для L23; machine-поля).
8. STOP-ветки: кэш, pinned-json, NaN/inf, сомнение — контролируемы.
9. Противоречия внутри ТЗ и с runbook.
10. Память/время: «один слой за раз, пик 5–6 GB, 10–20 мин» согласуется с 2.1 GB/кэш.

## Выход — ФАЙЛ `docs/dynamic/TZ_STRAYED_S2_REVIEW.md` (создавай сразу, заполняй по ходу)
1. Шапка: дата, sha256 ТЗ (пересчитанный), «независимый ревьюер».
2. Таблица 1–10 (OK / PROBLEM + цифра/цитата; компактно).
3. Замечания: MAJOR / MINOR / NIT.
4. `VERDICT: PASS | REVISE | FAIL` (REVISE, если есть MAJOR).
5. Последняя строка: `TZ_S2_REVIEW_DONE`.
В stdout тоже напечатай `TZ_S2_REVIEW_DONE`. RC=0 без маркера и файла = не выполнено.
