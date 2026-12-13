# TASK: артефакт-ревью E16s SB4 r5 (sb4_mlp.json, run-4)

ШАГ 0 (обязательно): выполни `cat /home/survivor/work/prism/docs/dynamic/PROMPT_SB4_R5_ART_REVIEW.md`.
Пусто => выведи `PROMPT_EMPTY` и остановись. ЗАПРЕЩЕНО выполнять другие задачи с диска.

## Файл ревью (создай ПЕРВЫМ write-вызовом, строка 1 = `VERDICT: PASS` или `VERDICT: REVISE`, дописывай по одному замечанию за вызов)
/home/survivor/work/prism/docs/dynamic/SB4_R5_ART_REVIEW_r1.md

## Объекты
- Артефакт: /home/survivor/work/prism/results/E16s/sb4_mlp.json (~12 КБ, можно читать целиком или через python-однострочники)
- Лог машины: /home/survivor/work/prism/logs/E16s/e16s_sb4_mlp_r2.log (append-режим, в нём run-1..run-4; строки run-4 начинаются 2026-12-13 04:41)
- stdout-лог run_one: /tmp/sb4_r5_analyze.log
- Машина: /home/survivor/work/prism/experiments/e16/e16s_sb4_mlp.py (commit 3fc09c9)
- Спека: /home/survivor/work/prism/docs/TZ_E16S_SB4.md (секции §4 гейты, §5 метрики, §7 бюджет, §11 журнал — последние 4 записи: run-1..run-3 + фикс P1)

## Контекст (чтобы не тратить бюджет на историю)
- Машина r5: L1 LOO-ridge (носитель wiki n512, слой 24) + L2 нелинейная коррекция g: 1→32→32→1 tanh, E=60, wd ∈ {0, 0.01}, 8 фолдов.
- run-1 STOP (G-budget-preflight, t_1e=18.44s), run-2 STOP (то же, под Dr. Web-сканом, t_1e=88.54s), run-3 — все гейты прошли и вердикт вычислен, но артефакт НЕ опубликован: краш json-сериализации (g_noise_real возвращала обученную nn.Sequential в gates; RUN_RC=3).
- Фикс P1 (commit 3fc09c9): `nr_pub = {k: v for k, v in nr.items() if k != "l2_fold0"}` в обеих точках публикации; in-memory reuse `nr["l2_fold0"]` (L2 wd=0 fold 0) не тронут.
- run-4 (2026-12-13 04:41→07:58, trackio exp114_e16s_sb4_mlp_r2): RUN_RC=0, маркер E16S_SB4_DONE, артефакт status=ok, verdict=SB4_NL_NO, deviations=[].
- Машина детерминирована: G-determinism |ΔSSE|/SSE = 0.00e+00 (бит-в-бит), SSE run-4 = SSE run-3 (строки лога).

## Что проверять (по порядку)
1. **Проверка вердикта по правилу TZ §5**: nl_effect = 7.118118567195353e-05, nl_se = 3.410053158619081e-05, threshold = max(2·nl_se, 0.05) = 0.05. Peresчёт С АМУ из артефакта: sse1_t = sum(L1.sse_loo_by_fold), sse2_t = sum(L2.by_wd["0"]), nl_effect = 1 - sse2_t/sse1_t; v_k = 1 - sse2[k]/sse1[k]; nl_se = stdev(v_k)/sqrt(8). Расхождение > 1e-15 = P1.
2. **Числа артефакта = строки лога run-4**: 16 L2 SSE-строк (wd=0 фолды 0-7, wd=0.01 фолды 0-7), G-noise-real Δnl = 0.001236 (base = 0.000177, inj = 0.001413), preflight t_1e = 12.56s, G-determinism 0.00e+00. Расхождение = P1.
3. **G-noise-real гейт**: gate_thr обязан = max(0.25·var_inj_ratio, 0.0005). В артефакте var_inj_ratio = 0.002860958..., gate_thr = 0.0007152395... — пересчитай: 0.25 × var_inj_ratio. ok = dnl >= gate_thr. Расхождение = P1.
4. **Проверка фикса P1 (nr_pub)**: в experiments/e16/e16s_sb4_mlp.py — (a) `nr_pub` определена ПОСЛЕ вычисления nr (секция ~строка 530-536), (b) ОБЕ точки публикации (`STOP G-noise-real` ~строка 536 и финальный `gates` ~строка 690) используют `nr_pub`, а не `nr`, (c) in-memory ветка `nr["l2_fold0"]` (L2 wd=0 fold 0, ~строка 567) не тронута, (d) артефакт gates["G-noise-real"] НЕ содержит ключ "l2_fold0" (проверь в JSON). Любое нарушение = P1.
5. **Проверка "SB4_NL_NO" — это "нет значимого выигрыша", а не "MLP хуже"**: nl_effect = 7.12e-5 > 0 (MLP чуть лучше ridge), v_k диапазон -0.000076..0.000209 (по знакам смешанные, по величине << 0.05). Убедись, что claim-строка в артефакте корректно формулирует "не показала значимого выигрыша" (а не "MLP не работает"). Расхождение формулировки с фактическим знаком/величиной nl_effect = P2.
6. **Проверка "best_wd=0"**: L2.best_wd = "0" (wd=0). Проверь, что SSE sum wd=0 (39470531.5) < SSE sum wd=0.01 (39471121.5) — т.е. best_wd выбран по меньшему SSE. Это согласуется с TZ §11 F2 (выбор по eval-set, зафиксировано как ограничение). Расхождение = P1.
7. **Проверка "deviations=[]" и "status=ok"**: в артефакте meta.deviations = [] и meta.status = "ok". Все 6 гейтов ok=True. Если хоть один гейт ok=False, а deviations=[] — P1.
8. **JSON-здоровье**: артефакт зачитан json.load'ом (если бы были NaN/numpy — уже упало бы). Проверь presence ключей: meta, gates, preflight, L0, L1, L2, metrics, diagnostics, claim. Нет ключа = P1.
9. **Проверка "machine_subrevision"**: meta.machine_subrevision = "E60-2x32-wd(0.0, 0.01)". Это код машины (EPOCHS=60, HID=32, WDS=(0.0,0.01)). Согласуется с константами в скрипте? Расхождение = P2.
10. **Интерпретационные ловушки** (п.4, 11b, ОТВЕТ→НОВЫЙ ВОПРОС): (а) nl_effect_by_wd: wd=0 даёт 7.12e-5, wd=0.01 даёт 5.62e-5 — эффект выбора wd << 0.05 (согласуется с self-check (f): wd=1e-2 ≈ 0). Убедись, что в TZ §11 это зафиксировано как ограничение F2 (а не как баг). (б) G-determinism = 0.00e+00 — это "бит-в-бит", а не "мало". Убедись, что в TZ §11 run-3/run-4 это зафиксировано как "бит-в-бит" (а не как "малый разброс"). (в) "next_step: SB3b" в claim — это не "SB4 не работает", а "следующий шаг по TZ §7" (downstream-метка). Убедись, что claim не интерпретируется как "MLP бесполезен".

## Правила ответа
- Строка 1 = VERDICT (PASS/REVISE). Далее P1 (числа/баг) / P2 (поправить) / P3 (мелочь). Каждое ≤3 строки, со ссылкой на ключ/строку/файл. Файл ≤100 строк. В stdout — только путь.
- Бюджет: артефакт (1-2 чтения), лог (grep по строкам run-4), скрипт (2-3 секции: g_noise_real, analyze, _write_artifact), TZ (§5, §7, §11 последние 4 записи). Не читать скрипт целиком.
- Если сомнение → STOP + запись в NOTES (не угадывать).
- Финальная строка файла: `SB4_R5_ART_REVIEW_R1_DONE`.
