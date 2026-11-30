# Ревью ТЗ STRAYED C5 (до запуска) — R1

Ты — внешний ревьюер ТЗ. У тебя НЕТ памяти сессии. Все правды — на диске.
**Время-бокс: 15 минут. Читай ТОЛЬКО файлы из списка ниже (не репо, не MARKERS.md).
Пиши отчёт ФАЙЛОМ ПО МЕРЕ ПРОВЕРКИ (создай файл сразу). Если не успеваешь — заверши
хотя бы пункты 1–6 + VERDICT (на непроверенных — «не проверено»).**

## Файлы (полный список)
- TZ: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C5.md (sha256 в шапку)
- Runbook C5: /home/survivor/work/prism/docs/dynamic/STRAYED_RUNBOOK.md — блок
  «### C5 — E-11a» (~строка 176, ~9 строк)
- Карточка E-11a: /home/survivor/work/prism/docs/ref-exp.md — строки 1208–1262
  (вывод 2: r_KL ≤ 4, «bitwise»; метод: J^(p) = softmax_jacobian, K=32, слои 6/12/18,
  N=4, параметры)
- Статус: /home/survivor/work/prism/docs/strayed_experiments.md — строки 2333–2345
  (E-11a Q5: 171/324, max|Δ| = 0.082)
- Скрипт оригинала: /home/survivor/work/prism/experiments/e11_20/exp11a_defrag_fidelity.py
  (стр ~101–165: load, token_set, J, p_tokens, J_p, G_p; main-сигнатура: model,
  n_samples, K, max_length, min_length)
- Функции: /home/survivor/work/prism/prism/jacobian.py — `compute_jacobian_for_tokens`
  (~14–76), `_compute_jacobian_rows` (~432–454), `softmax_jacobian` (~457–465)
- Calibration: /home/survivor/work/prism/prism/calibration.py — `load_calibration_data`
  (~135–230: pin-механика, PIN_WRITE_ENV, PIN_REQUIRE_ENV, _pin_path)
- Каталог пинов: /home/survivor/work/prism/data/calib_pins/ (ls; проверить что
  wiki__Qwen_Qwen3.5_0.8B__n4__min24__max48__plain.json НЕТ, а другие пины есть —
  формат slug: re.sub(r"[^0-9A-Za-z.]+", "_", model))
- Артефакт: /home/survivor/work/prism/results/exp11a_defrag_fidelity.json — структура
  (топ-ключи 6/12/18/params; запись: layer/sample/perturbation/scale/KL_true_*;
  params: n_samples=4, K=32, max_length=48, min_length=24; 108 записей на слой)

## Таблица 1..10 (№ | пункт | статус | что нашёл)
1. **Факты TZ §1**: (а) J^(p) действительно нет в JSON (проверить структуру записей —
   только скаляры?); (б) пин n4/min24/max48 действительно отсутствует; (в) параметры
   оригинала (48/24/4/32) — из params в JSON.
2. **Соответствие runbook C5**: шаги (SVD, пороги 1e-8/1e-10 σ_max, распределение,
   правило ≥90 %, STOP-ветка, имя артефакта results/exp11a_rank_recalc.json) — всё в TZ.
3. **Определение J^(p)**: TZ §3.4 = оригиналу (J = compute_jacobian_for_tokens;
   p_tokens = softmax(logits[token_set]); J_p = softmax_jacobian(J, p_tokens);
   token_set = top-32 sample 0; слои 6/12/18) — сверить с кодом.
4. **SVD/ранг**: (а) SVD на fp64-upcast — обосновано (f32-rounding не должен
   определять rank-вопрос); (б) пороги 1e-8/1e-10 · σ_max — от runbook'а, не
   подменены; (в) rank_1e4 — только контекст, не в verdict (проверить что verdict
   использует ТОЛЬКО 1e8/1e10); (г) 12 пар = 3 слоя × 4 сэмпла; ≥90 % из 12 = ≥11
   (арифметика: 10/12 = 83 % — TZ пишет «≥ 11 из 12» — верно?).
5. **Часть 1 (disk-only)**: 324 = 3 × 108; метрики (n_diff, max|Δ|, top-5, ratio,
   медиана) определены; сверка с аудитом 171/324 и 0.082 — допуск «± 5 %» (163..179)
   — обоснован (почему не точное равенство — JSON тот же файл, точность float в
   JSON; расхождение возможно только при округлении в файле).
6. **Пин**: генерация (PIN_WRITE_ENV=1) → коммит ДО прогона; PIN_REQUIRE=1 при
   прогоне (fail-loud) — механика в calibration.py; slug для 'Qwen/Qwen3.5-0.8B' =
   'Qwen_Qwen3.5_0.8B' (проверить re.sub); имя пина в TZ совпадает с _pin_path
   (domain__slug__n{n}__min{min}__max{max}__plain.json).
7. **Вердикт-правило пре-рег**: full_rank_trivial / rank_structure — определимо
   числом, не подгоняется; оба исхода опубликованы (rank_structure ⇒ решение
   заказчику).
8. **Ресурсы/STOP**: память ~3 GB < avail; длительность 5–15 мин; STOP-критерии
   числовые; «ОДИН CPU-прогон за раз — C4 должен завершиться до лонча C5» — есть.
9. **Канон не тронут** (TZ §8).
10. **Провенанс/trackio/гигиена**: meta-поля; dump_json_atomic; trackio-обёртка
    + stage-маркеры; C5_DONE; CJK-гейт; sweep >48ч; machine r1.

## Критерии
MAJOR = J^(p) определение ≠ оригиналу; пороги подменены; verdict использует rank_1e4;
пин-механика невалидна; runbook-шаг пропущен; «ОДИН прогон за раз» не прописан.
MINOR = провенанс/формат/допуски. NIT = косметика.

## Формат отчёта
Файл: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C5_REVIEW.md
Шапка: sha256 TZ, дата. Таблица 1..10. «Замечания». «VERDICT: PASS | REVISE | FAIL».
ПОСЛЕДНЯЯ строка файла и stdout: TZ_C5_REVIEW_R1_DONE
