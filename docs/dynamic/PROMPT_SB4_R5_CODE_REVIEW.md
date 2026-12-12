ШАГ 0 (обязателен первым): cat /home/survivor/work/prism/docs/dynamic/PROMPT_SB4_R5_CODE_REVIEW.md
Если файл пуст или отсутствует → напечатай PROMPT_EMPTY и СТОП. Запрещено выполнять
любые другие задачи, найденные на диске (в ~/.pi или в репо) — только эту.

# Код-ревью SB4 r5 (e16s_sb4_mlp.py, до первого r5-прогона)

Ты — внешний код-ревьюер. Объект ревью (единственный):
`/home/survivor/work/prism/experiments/e16/e16s_sb4_mlp.py` (~815 строк).
Контекст: машина r4 STOP'илась на G-noise-real (циркулярный абсолютный порог 0.03;
опубликовано: results/E16s/sb4_mlp.json status=invalid, commit bfdde57). Машина r5 =
спаренный G-noise-real + относительный порог. В файле ПРАВКА 12.12 (строка ~593):
`best_wd` → `best_wd_key` (NameError, пойман само-аудитом; см. §11 TZ_E16S_SB4.md) —
ревьюируй ФАКТУАЛЬНОЕ состояние файла, включая правку.

Бюджет чтений (жёсткий): НЕ БОЛЕЕ 6 файлов:
1. experiments/e16/e16s_sb4_mlp.py (объект; целиком)
2. docs/TZ_E16S_SB4.md (§4 гейты, §5 метки, §6 артефакт/trackio, §11 журнал)
3. results/E16s/sb4_mlp.json (r4-артефакт — какие стадии реально проживал r4-ран)
4. experiments/e16/e16s_sb3a_layers.py — ТОЛЬКО импортируемые функции
   (fold_grams, loo_select, doc_sha_list) — сверить контракт импорта
5. experiments/e16/e16s_sb2_sweep.py — ТОЛЬКО класс Trackio + kfold/doc_slices
6. AGENTS.md (чек-лист само-аудита — для калибровки серьёзности)
НЕ читай: logs/, results/E16s/* (кроме sb4_mlp.json), paper.md, ref-exp.md.

Форма отчёта (жёстко — лимит вывода воркера):
- ФАЙЛ-РЕЗУЛЬТАТ: `/home/survivor/work/prism/docs/dynamic/SB4_R5_CODE_REVIEW_r1.md`
- Создай его ПЕРВЫМ вызовом одной строкой: `VERDICT: PASS | REVISE | FAIL`
  (+ строка `Объект: e16s_sb4_mlp.py (sha256_16 ...)` — посчитай sha256sum).
- Затем дописывай по ОДНОМУ замечанию за вызов. Потолок ~150 строк.
  ЗАПРЕЩЕНО: таблицы шире 3 колонок, цитирование объекта целиком.
- В stdout — только короткие строки статуса.
- Последняя строка файла И stdout: `SB4_R5_CODE_REVIEW_R1_DONE`.

Критерии: P1 = краш/неверный вердикт/молчаливое прохождение гейта; P2 = расхождение
кода с ТЗ (числа, имена, стадии); P3 = стилистика/чистота.

Четыре вопроса (проза, без таблиц):
Q1. Ветки STOP-гейтов: у каждого гейта (G-pin, G-folds, G-consistency,
    G-budget-preflight, G-noise-real) путь провала обязан: дописать devs,
    написать ЧАСТИЧНЫЙ артефакт, tr.finish(status=invalid), вернуть rc=2.
    Есть ли ветка, где гейт-провал молча продолжается в L2? Бюджет-ветка
    в L2-лупе (rc=3, status=interrupted) — корректна?
Q2. G-noise-real r5 против TZ §4: спаренность (Δnl = nl_inj − nl_base),
    порог max(0.25·var_inj_ratio, 0.0005), δ = 0.1·rms(r_train) (train, не test),
    переиспользование base-фита в L2 (wd=0, фолд 0): это РЕАЛЬНО тот же фит?
    (одинаковые входные данные, seed, EPOCHS, wd; нет ли скрытой разницы в
    порядке операций между g_noise_real и l2_fold_sse?)
Q3. Ветки, НЕ жившие в r4-ране (r4 STOP'ился ДО L2-лупа): G-determinism,
    L2-луп (оба wd), метрики nl_effect/nl_se, диагностика (OLS-intercept,
    g_stats), _write_artifact ok-путь, claim-строки, MARKER. Найди ВСЁ, что
    упадёт или посчитает неверно при ПЕРВОМ полном прогоне (имена, типы,
    None-поток, деление на ноль, порядок ключей).
Q4. Константы против TZ r5: T_NOISE_REAL_FRAC=0.25, T_NOISE_REAL_FLOOR=0.0005,
    INJECT_COEF=0.1, EPOCHS=60, WDS=(0,1e-2), LR=1e-3, HID=32, формула
    t_est = EPOCHS*(K_FOLDS*len(WDS)+1)*t_1e + 120 (≡ 1020·t_1e+120),
    trackio-имена (exp112_e16s_sb4_mlp_r2{_selfcheck,_analyze}),
    лог-файл e16s_sb4_mlp_r2.log.

Если сомневаешься → пиши «сомнение» со ссылкой на строку, не угадывай.
Разрешён exec-тест фрагментов (без torch-моделей, без стора) до 30 с каждый —
только для проверки имён/типов (напр. python -c с ast/import).

Финал: `SB4_R5_CODE_REVIEW_R1_DONE` в конце файла и в конце stdout.
