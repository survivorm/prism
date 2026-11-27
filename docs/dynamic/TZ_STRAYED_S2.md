# TZ STRAYED S2 — `SNR_gf` и тождество `C_b ≈ SNR/(1+SNR)` (физическая замена порога 0.1)

> **Ревизия v1.1** (28.11): закрыты M1–M4 + N1–N2 из ревью (`docs/dynamic/TZ_STRAYED_S2_REVIEW.md`,
> VERDICT: PASS): fp64-формула (не вызов fp32-функции), таксономия причин §0=§3, F из r_eff_range
> (0.0055–0.0062), явное отклонение от формулировки runbook «два канала», seed=0, `se` определён.
>
> Задача №3 очереди `docs/dynamic/STRAYED_RUNBOOK.md`. Закрывает **E-0.1** (порог 0.1 как
> физическая величина) и **E-34**. Само-достаточная спека (у исполнителя нет памяти сессии).
> Числа — только из артефакта. Реанализ по jcache exp27b (без forward).

## 0. Вопрос и цель
`C_b` (коэффициент когерентности gauge-free поля Якобиана поперёк сэмплов, E-0.1:
0.0010/0.0196/0.1187/0.0999 на L6/12/18/22) сравнивался с абсолютным порогом 0.1.
S2 проверяет **проверяемое тождество** (runbook, E-9/E-14 F1):
`C_b ≈ SNR_gf/(1+SNR_gf)`, где `SNR_gf(L) = ‖E[J]‖²_F / E‖J − E[J]‖²_F` — на **gauge-free**
`J` (mean-field против флуктуации). Если тождество выполняется — порог 0.1 становится
физической величиной («доля сэмпл-независимого поля»: 0.1 ⟺ SNR = 1/9 ≈ 0.111), а не
магическим числом; если нет — артефакт обязан назвать причину по пре-регистрированной
таксономии §3 (`level` / `unexplained`; «базис/gauge/популяция» из формулировки runbook —
расшифровывается в этих двух ярлыках + публикацию чисел pinned-канала).
Выводы E-14 (SNR на сыро́м J: L22 = 5.5, L23 = 199) — отправная точка, но сырое J
доминирует gauge-направлением; S2 — на gauge-free.

## 1. Данные (проверено; точные пути)
- **Одна модель** `Qwen/Qwen3.5-0.8B`; D=1024; K=128 (пул токенов позиции, U128-freq-базис).
- **jcache exp27b** по слоям **6/12/18/22/23**:
  `/data/prism_kernels/exp27b/results/exp27b_jcache_L{6,12,18,22,23}.pt` (по ~2.1 GB;
  грузить **по одному слою за раз** — пик памяти ~5–6 GB; 10-ГБ-гейт run_one.sh).
- Структура: 4096 позиций = 4 домена (wiki/math/code/chat) × 8 документов × 128 позиций (t);
  `JR[(dom,doc,t)]` = `(128, 1024)` — **сырой** Якобиан (fp32); `P128[(dom,doc,t)]` = `(128,)`
  вероятности пула токенов позиции (нормированы, sum=1 — проверено).
- **Канон E-0.1 (pinned-канал):** `results/exp01_coherence_v6.pinned.json` —
  `layers.{6,12,18,22}.C_at_sigma_d_b` (= 0.0010/0.0196/0.1187/0.0999; `params.pool_fp` =
  `e36a3157767d555f`). **Прочитать только для этих полей**; файл не трогать.

## 2. Метрика
- **Gauge-free J** (определение E-0.1, тот же код, что `exp01_coherence.py`):
  `J_gf = softmax_jacobian(JR, P128)` из `prism/jacobian.py`:
  `J^(p) = (diag(p) − pp^T) @ J`, т.е. `J^(p)_k = p_k (J_k − Σ_l p_l J_l)`.
  Вызывать `prism.jacobian.softmax_jacobian` (НЕ переписывать формулу). fp32-вход,
  fp32-результат (метрика — отношение норм, fp32-шум на уровне 1e-7, не гейт).
- **Популяция (formal):** 4096 позиций (юнит = позиция `(dom,doc,t)` — «сэмплы» в
  терминах runbook). `E[J] = M = mean over 4096` (fp64-накопление);
  `mean‖J_gf‖²_F = mean over 4096`; `V = mean‖J_gf‖²_F − ‖M‖²_F`.
- **`SNR_gf(L) = ‖M‖²_F / max(1e-12, V)`** — формула E-14 (`snr_e14_parts`,
  `prism/spectral.py`), применённая к gauge-free J. **Реализация — в fp64** (накопление M и
  mean‖J_gf‖²_F в fp64; fp32-версию `snr_e14_parts` НЕ вызывать — она считает в fp32 и
  сложит 4096 матриц 2 GB fp32; формула та же, точность выше). **`pred(L) = SNR/(1+SNR)`**.
- **Robustness-вариант (публиковать рядом):** document-level — `J_d = mean over 128 t`
  (32 документа); `SNR_gf_doc(L)` по той же формуле на 32 док-средних.
- **`C_b_cs(L)` (cross-sample-канал, измерять в этом прогоне):** среднее
  **FROBENIUS-косинуса** gauge-free J по **упорядоченным парам позиций из РАЗНЫХ документов
  того же домена** (тот же скоуп пар, что S1 `diff_doc`; 8×7×128×128 = 917 504 пар/домен,
  3 670 016/слой): `cos_F(A,B) = ⟨A,B⟩_F/(‖A‖_F‖B‖_F)`. Kросс-доменные пары исключены
  (разные пулы токенов — строки = разные токены). Сентинел: пары с нулевой нормой на любой
  стороне исключаются (доля в артефакт).
- **CI для `C_b_cs`:** bootstrap, **юнит = документ** (32 юнита), 2000 ресэмплов,
  **seed = 0** (явно в meta); пара (a,b) входит с кратностью r[a]·r[b] (канонический resample
  с повторением). CI = 2.5/97.5 перцентили. **`se` = стандартное отклонение
  бутстрап-распределения средних** (ddof=1) — публикуется рядом с CI.

## 3. Каналы и проверка тождества (пре-регистрированное правило)
- **Отклонение от формулировки runbook (зафиксировано до прогона):** runbook S2 — «проверить
  тождество в двух каналах (pinned, cross-sample)». ТЗ ужесточает: **pass/fail — только
  cross-sample** (та же популяция, что SNR_gf — проверяемое тождество); **pinned — диагностика**
  с заранее названными `pinned_expected_causes` (pool / basis_K64_vs_128 / binned_estimator).
  Приёмка runbook «расхождение < 0.02 **или** названа причина» выполняется: для pinned-канала
  причина названа заранее (три причины, выбор одной не требуется). Формулировка runbook
  не обновлена — отклонение задокументировано здесь.
- **Formal-проверка (pass/fail) — cross-sample-канал, тот же слой и та же популяция:**
  `identity_holds(L)` ⟺ `|C_b_cs(L) − pred(L)| < 0.02`. Иначе `identity_fails(L)`
  и **причина** по пре-регистрированному decision rule (не ad-hoc):
  1. если `|C_b_cs(L) − SNR_gf_doc(L)/(1+SNR_gf_doc(L))| < 0.02` — причина `level`
     (идентичность выполняется на док-уровне; position-уровень включает intra-doc-флуктуации);
  2. иначе причина `unexplained` (числа публикуются, ярлык не подгонять).
- **Pinned-канал (диагностика, НЕ часть pass/fail):** для L6/12/18/22 публиковать
  `C_b_pinned` (из `results/exp01_coherence_v6.pinned.json`) и `|C_b_pinned − pred(L)|`.
  Ожидаемое расхождение зафиксировано заранее (cross-population проверка): другой пул
  текстов (E-0.1 calibration pool vs exp27b-корпус), базис K=64 vs K=128, биннованный
  estimator (крайний бин C(δ) vs среднее по всем парам). Эти три причины — в артефакте
  как `pinned_expected_causes`, без выбора одной.
- Вердикт по эксперименту: `verdict = "identity_confirmed"` если `identity_holds` на
  **всех 5 слоях**; иначе `"identity_partial"` (указать слои) — и для каждого fails
  слоя причина по п.3.

## 4. Нуль (null_registry)
- `C_b_cs` — **матричный** косинус (K×D) → корректный нуль: **N1**
  (`null_registry.json`: `F = 1/√(r_eff(K+D−r_eff))`, r_eff = 24.4–31.6 (E-27.6) →
  **F ≈ 0.0055–0.0062** (пересчёт из r_eff_range; сетка реестра r=16/28/32 даёт
  0.007636/0.005805/0.005440 — процитирована как реестр, а не вывод). Строка-ссылка на N1 —
  обязательна в артефакте и сводке.
  **Oговорка (зафиксировать):** N1 калиброван при K=64; при K=128 (кэш exp27b) r_eff и F
  иные (не посчитаны, open-item реестра) — сравнение C_b_cs с F из N1 — порядок-величин,
  не точный нуль. N2 (1/√D = 0.03125, пара векторов) **не** применяется к C_b (matrix
  ≠ vector — note N1 `not_applies_to`).

## 5. Артефакт — `results/_audit_checks/s2_snr_gf.json`
Только `tools/artifact_io.dump_json_atomic` (`allow_nan=False`). Схема:
```
meta: {script_sha256, seed (=0), n_boot, tolerance (=0.02), sources: [5 jcache-путей + путь
       pinned-json], model, D, K, pool_fp_pinned, layers: [6,12,18,22,23],
       started_at, finished_at, status, git_head,
       machine: "s2_snr_gf", machine_subrevision: "r1"}
per слой (6/12/18/22/23):
  snr_gf, mean_norm_sq, signal (‖M‖²_F), var (V),          # formal, популяция 4096
  snr_gf_doc,                                                # robustness, 32 док-средних
  pred,                                                      # = SNR_gf/(1+SNR_gf)
  pred_doc,
  c_b_cross_sample: {mean, se (sd бутстрап-распределения, ddof=1), ci95, n_pairs,
                     n_pairs_zero_norm_excluded},
  c_b_pinned: <число> | null,                                # L23 = null (канона нет)
  diff_cross_sample: |C_b_cs − pred|,
  diff_pinned: |C_b_pinned − pred| | null,
  identity_holds: bool,
  cause: null | "level" | "unexplained",
  pinned_expected_causes: ["pool", "basis_K64_vs_128", "binned_estimator"] (для L6/12/18/22;
                           L23 = null)
verdict: "identity_confirmed" | "identity_partial"
verdict_detail: {holds: [слои], fails: {слой: cause}}
null_registry_refs: ["N1"]
null_note: "C_b_cs — матричный косинус → N1 (F ≈ 0.0055–0.0062 из r_eff_range 24.4–31.6; сетка
             реестра r=16/28/32: 0.007636/0.005805/0.005440); K=128-калибровка не посчитана
             (open-item) — сравнение порядок-величин; N2 (векторный) не применяется"
```

## 6. Сводка — `docs/dynamic/STRAYED_S2_RESULT.md`
- Таблица per слой: SNR_gf, pred, C_b_cs (±CI), C_b_pinned, diff-ы, holds/cause.
- **Если `identity_confirmed`** — явно: «порог 0.1 = физическая величина: 0.1 ⟺
  SNR = 1/9 ≈ 0.111; слои с C_b < 0.1 имеют SNR < 0.111».
- **Если `identity_partial`/fails** — причина per слой по п.3 (level/unexplained) +
  что это значит для порога 0.1 (не «порог магический» без цифры).
- Строка-ссылка на **N1** (+ оговорка K).
- Pinned-канал: таблица с `pinned_expected_causes`.
- `git diff --numstat` по своим файлам; **последняя строка: `S2_DONE`**.

## 7. Приёмка
- `SNR_gf` + `pred` + `C_b_cs` (с CI) per 5 слоёв; pass/fail per слой подписан числом
  (diff < 0.02).
- Pinned-числа L6/12/18/22 совпадают с `exp01_coherence_v6.pinned.json` (проверка источника).
- Строка-ссылка на N1 в артефакте и сводке.
- CJK-гейт по своим файлам → пусто.

## 8. STOP
- Нет кэша слоя → STOP + пути в сводке (контролируемый STOP, не traceback).
- Нет `results/exp01_coherence_v6.pinned.json` → STOP (pinned-канал обязателен).
- NaN/inf в метрике → STOP.
- Сомнение в постановке → STOP (не «досчитывать на глаз»).

## 9. Жёсткие правила (runbook §0)
- **Не править канон**; воркер: скрипт `experiments/_audit_checks/s2_snr_gf.py`,
  артефакт `results/_audit_checks/`, сводка `docs/dynamic/STRAYED_S2_RESULT.md`.
- Только `dump_json_atomic`; numpy→`float()`/`int()`; числа из артефакта; assert на источник.
- Стор не перепускается. Долгие прогоны — `setsid nohup ./run_one.sh … &`.
- Маркер `S2_DONE` в конце вывода и сводки. RC=0 без маркера = не выполнено.

## 10. Запуск
- `setsid nohup ./run_one.sh s2_snr_gf '.venv/bin/python experiments/_audit_checks/s2_snr_gf.py' &`
  (реанализ, trackio не обязателен; лог `/tmp/s2_snr_gf.log`).
- Ожидаемое время: ~10–20 мин (5 × (загрузка кэша 2.1 GB + gauge-free по 4096 позиций +
  cross-doc BLAS-косинусы ~1 TFLOP/слой + бутстрапы)). Память: пик ~5–6 GB (один слой).
- **Не параллельно с другими CPU-прогонами** (одна CPU-задача за раз).
