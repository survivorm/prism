# TZ-ревью: STRAYED C7 (E-6b λ-сетка на кросс-модельном мосту)

Ты — внешний ревьюер. Проверь ТЗ: `docs/dynamic/TZ_STRAYED_C7.md` (v1.1 — NIT
pre-run: имя пина `wiki___data_...` (три подчёркивания, сверено с
_pin_path); протокол/вердикт — v1.0).
ТЗ — пре-рег: после PASS исполниту нельзя менять протокол/правило вердикта без
новой ревизии. Читаешь ТОЛЬКО файлы на диске; каждое замечание — с цитатой
и ссылкой на строку.

## Контекст (источники)
- Runbook: `docs/dynamic/STRAYED_RUNBOOK.md` (задача C7, очередь №11:
  «6 пар × λ ∈ {1, 5, 20, 100}; тот же протокол, что в E-6b; CPU-прогон;
  trackio обязателен; артефакт results/exp6b_lambda.json + trackio run
  exp6b_lambda_r1»).
- Карточка E-6b: `docs/ref-exp.md:524` (identity κ=1684, «λ ≤ 0.01 не меняет»;
  «нужность λ для моста (кросс-модель) не проверялась вовсе… λ-сетка 6 пар ×
  {1,5,20,100} — открытый пункт, пакет C7»).
- Машинерия: `experiments/e01_10/exp6b_condition_number.py` (identity-протокол),
  `experiments/e01_10/exp6_kl_baseline.py` (кросс 4B→0.8B), `prism/bridge.py`
  (jacobian_gap, _valid_mask, _weighted_cosine_loss, _inverse_gramian),
  `prism/calibration.py` (uniform_layer_mapping, build_global_token_set,
  load_calibration_data, PIN_*-env), `prism/jacobian.py`
  (compute_jacobian_for_tokens), `experiments/trackio_run.py` (обёртка),
  `results/exp6b_condition_number.json` (артефакт E-6b).
- Правила проекта: `AGENTS.md` (само-аудит чек-лист, run_one.sh, trackio 7.2,
  машина/версионирование п.10).

## Что проверить (по пунктам)
1. **Соответствие runbook/карточке**: 6 пар × λ ∈ {1,5,20,100} (TZ добавляет
   λ=0 как базис — допустимо? «тот же протокол, что в E-6b» — сверка K=8, n=1,
   64/32, wiki с exp6b_condition_number.py params). Аргументация выбора пар
   (TZ §1.4: uniform_layer_mapping(32,24), шаг 32//5=6, пары (0,0),(6,4),(12,9),
   (18,13),(24,18),(30,22)) — пересчитай mapping[i]=round(i·23/31) для i ∈
   {0,6,12,18,24,30}; альтернатива (те же 6 индексов E-6b) обоснованно отклонена?
2. **Токен-сетка (TZ §1.5)**: build_global_token_set(S, n=1, K=8) — что даёт
   Counter.most_common(8) при n=1 (8 токенов, count=1 каждый — порядок)?
   Детерминизм? Выбор «по S, не по L» — последователен ли с «протокол E-6b»?
3. **Одинаковая статистика на ветках (AGENTS п.1)**: threshold=1e-6 общий в
   λ=0 (pinv) и λ>0 (ridge); сверка с audit-v6 заметкой в exp6b и
   prism.bridge._valid_mask/jacobian_gap (дефолт threshold=0.0 — TZ требует
   явной передачи 1e-6 — есть ли это в TZ §2?). Конвенция mask.sum()=0 → 1.0.
4. **Правило вердикта (TZ §3)**: Δrel ≤ 0.10 — воспроизводимо ли вычисление
   из артефакта (max/gap(0), 1e-12)? Масштаб планки обоснован (identity:
   изменения ~1e-3..1e-7 относительные при λ≤1)?
5. **Провенанс/детерминизм (TZ §1.6, §4)**: пин отсутствует в
   data/calib_pins/ (проверь список!); имя пина для model_name=
   /data/Qwen/Qwen3.5-4B по _pin_path: slug = re.sub(r"[^0-9A-Za-z.]+", "_",
   "/data/Qwen/Qwen3.5-4B") — пересчитай и сверь с TZ v1.1
   (`wiki___data_Qwen_Qwen3.5_4B__n1__min32__max64__plain.json`, три
   подчёркивания — как у существующих `___data_`-пинов); REQUIRE_PIN=1 в команде
   запуска; .gramians-кэш (pinv λ=0) — зафиксирован ли в sources (ключи)?
   seed=42 «формальный» — допустимо (нет RNG)?
6. **Запуск (TZ §5)**: run_one.sh только с путём к скрипту (инлайн не гонять),
   trackio-обёртка системным python3 (проверка: python3 -c "import trackio"),
   setsid nohup, память (free -g сейчас), --smoke флаг — не ломает ли trackio-
   обязательство (smoke без trackio — это прогон? правило 7.2).
7. **Память/форма**: 4B fp32 16G + 0.8B 3.2G + пик — реалистично при avail?
   J_L: K=8 × D_L=2560; E_L: V×2560 (V=248320?); J_L_proj = J_L @ E_L^T:
   (8×2560)@(2560×V) → 8×V — перепроверь формы в TZ §2 (E_L — embed_tokens
   [V, D_L], то есть J_L @ E_L.T = [K, D_L] @ [D_L, V] ✓).
8. **STOP-критерии (TZ §6)**: κ сверка 1684 ±1 % — достаточен ли порог
   (eigvalsh детерминирован)?
9. **Целостность ТЗ**: нет ли противоречий между §1–§7; артефакт-путь
   results/exp6b_lambda.json (runbook) = TZ §4; финальный маркер C7_DONE.

## Формат ответа (ФАЙЛ docs/dynamic/TZ_STRAYED_C7_REVIEW.md)
- Header: `# TZ STRAYED C7 review`, дата, sha256 проверенных файлов.
- Пункты 1–9: PASS/REVISE + выдержки.
- Замечания: MAJOR/MINOR/NIT с номерами.
- Итог: `VERDICT: PASS|REVISE|FAIL`.
- Финальная строка: `TZ_C7_REVIEW_DONE`

Стоп-условие: сомнение в воспроизводимости (пин/качество пар/качество токенов)
— REVISE, не PASS.
