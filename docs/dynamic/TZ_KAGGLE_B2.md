# TZ KAGGLE-B2: ядро `kernel-exp3-xmodel-tpu` — E-3 cross-model (цена G⁻¹ в боевом режиме)

Версия 1.2, 2026-11-30 (v1.2: §2 file:line-верификация + пометки «ОЦЕНКА» в §4 — ревью PASS 0M/2m/1n; v1.1: **полные E** — фикс дефекта v1.0, найденного само-аудитом ядра:
с 128-строками E identity-свойство (J Eᵀ) E (EᵀE)⁻¹ = J не выполняется (проектор на 128-dim),
и sanity-гейт gap_id < 0.01 недостижим; строки E не токен-сет). Задаёт: ядро Kaggle TPU
для кросс-модельной абляции E-3
(raw vs corrected vs random-orthogonal на E-2-парах 4B→0.8B). Локальная часть E-3
(B2, итер. 2) закрыта (identity-тавтология, «learned W ≠ R» снят); осталось
единственное немереное — кросс-модельный режим E_L≠E_S (spec —
`docs/dynamic/STRAYED_B2_RESULT.md` §«Spec кросс-модельной Kaggle-версии»).

## 0. Связь с ранбуком и бюджет

- Ранбук: очередь Kaggle-волн B2→B3→B6→K1, ≤20 ч суммарно, один kernel за раз.
- Бюджет B2: **≤8 TPU-часов** (оценка ниже). Строку бюджета в сводку пишет заказчик;
  воркер сообщает часы из лога.
- Канон (paper/ref-exp) не трогается; строки для заказчика — в RESULT-файле.

## 1. Научный вопрос и пре-рег вердикта

**Вопрос:** какова численная цена отбрасывания inverse Gramian (G⁻¹ = pinv(E_SᵀE_S))
в кросс-модельном режиме (E_L≠E_S), где мост реально ставится? (В identity G⁻¹ —
тавтология: gap≈0 для любого J.)

**Метрика** (дословно `prism/bridge.py`, uniform-веса по B1):
- corrected: `J_target = (J_L @ E_Lᵀ) @ E_S @ pinv(E_SᵀE_S)`, `gap_c = 1 − mean_k cos(row_k(J_S), row_k(J_target))`
- raw: `J_target = (J_L @ E_Lᵀ) @ E_S`, `gap_r` — та же формула
- random: `J_Lr = J_L @ Rᵀ` (R — D_L×D_L, QR + per-column sign-lock diag(R)≥0, seed 0,
  ОДНА матрица на все пары/слои — парный нуль, как E-3 F7), corrected-цепочка с J_Lr: `gap_rand`
- identity-sanity: self-corrected 0.8B (J_S vs J_S, E_S vs E_S) на каждом window-слое: `gap_id`
- Δ = gap_r − gap_c («цена G⁻¹»)

**Пре-рег вердикта** (зафиксирован до вида чисел):
1. `sanity_pass` = (max_l gap_id < 0.01) И (cross-check J_S vs jcache: max rel. diff < 1e-3 на
   8 док × p=0 × L23). НЕ sanity_pass → прогон VOID (машина сломана), вердикт не выносится.
2. `price_significant` = на ≥3 из 5 valley-пар (P1) mean(Δ) CI95 (bootstrap, unit=док, B=2000,
   seed 0) не накрывает 0 И mean(Δ) > 0 → «цена G⁻¹ в cross-model реальна, численно Δ».
3. Иначе → «G⁻¹ в cross-model не несёт значимой цены на valley-парах» (с числами).
4. gap_rand — публикуется рядом как ортогональный нуль (не вход в вердикт).

## 2. Машина

- Kaggle TPU (v5), transformers==5.15.1 (пин, как exp19), torch XLA, eager attention.
- Модели (оба на TPU, bf16/fp16 — как в exp19):
  - 4B: `Qwen/Qwen3.5-4B` (32 слоя, D_L=2560, vocab 248320, Qwen3_5ForConditionalGeneration —
    text в `model.model.language_model`, tie_word_embeddings)
  - 0.8B: `Qwen/Qwen3.5-0.8B` (24 слоя, D_S=1024)
- Ядро: `kaggle_kernel/kernel-exp3-xmodel-tpu/` (script-ядро, как exp19-tpu),
  механика J-обратных ходов — ПЕРЕНОС (не переписывание) из
  `kaggle_kernel/kernel-exp19-tpu/exp19_destruction.py` (8 функций, точные строки:
  `_run_prefix_pass`:73, `_extract_hidden_state`:87, `_run_decoder_pass`:215
  (внутри: `start = layer_idx + 1`:230, `for i in range(start, n_layers)`:237 —
  decoder от слоя l, для layer_idx=0: start=1, слои 1..23),
  `_deep_clone_cache`:101, `_clone_gdn_states_on_entry`:170, `_build_causal_masks`:253,
  `_compute_jacobian_rows`:274, `_lm_module`:532, `_n_layers`:544, `_layer_types`:554,
  `extract_embeddings`:1106 — см. ревизию: в ядре extract_embeddings ПЕРЕПИСАН
  через `_lm_module` (exp19:1106 — latent-баг для 4B-wrapper), + GDN-кэш-механика).
  F7 (QR sign-lock) — дословно из `experiments/e01_10/exp3_ablation.py`.

## 3. Данные (dataset `voroninmichael/prism-b2-pool`)

1. `exp27b_pool_ids_L23.pt` (13KB, sha256 из локального файла): 32 док = 4 домена × 8,
   окна S=128; `pool_fp` (wiki 0cc16ec344e2, math e71cc282c85d, code 209e83b1898b,
   chat 2afac288344a) — ядро ПРОВЕРЯЕТ pool_fp дословно (STOP-гейт).
2. `u128_ids.json`: 128 token-id (из jcache `U128`, порядок кэша) — токен-сет (СТРОКИ J),
   один набор на обе модели (общий vocab). НЕ строки E (v1.1).
3. `jcache_L23_subset.pt`: jcache L23 (0.8B) — только 8 док (по 2 первых на домен,
   порядок пула) × p∈{0,1,2,3} (jcache-конвенция: p=0 = последняя позиция 128-окна)
   × JR [128,1024] ≈ 17MB — для cross-check.
   Кросс-чек: J_S ядра (0.8B, L23, p=0, все 8 док) vs subset: max rel. diff < 1e-3
   (TPU vs CPU float32). p=1..3 — только для статистики.

## 4. Сетка измерений

- Н док = 8 (по 2 первых на домен, порядок пула), P = 4 позиции (p∈{0,1,2,3}),
  32 (док, pos) на модель.
- 4B anchor-слои (J_L [128, 2560]): {0, 6, 8, 12, 16, 18, 24, 30} (8 слоёв)
- 0.8B window-слои (J_S [128, 1024]): {0, 2, 4, 6, 9, 12, 13, 17, 18, 22} (10 слоёв)
- Пары:
  - P1 (E-2 valley-минимумы, 5, дословно из карточки E-2: small_2/6/12/17/22):
    (0,2), (8,6), (16,12), (24,17), (30,22)
  - P2 (E-4 proportional, 6, из Params E-4: 0→0, 6→4, 12→9, 18→13, 24→18, 30→22):
    (0,0), (6,4), (12,9), (18,13), (24,18), (30,22)
  - уникальных пар: 10 ((0,0) общая)
- E_L = **полные** эмбеддинги 4B [248320, 2560] (fp16, 1.27GB); E_S = **полные** 0.8B
  [248320, 1024] (fp16, 0.5GB) — из моделей в ядре (через `_lm_module(model).embed_tokens`;
  для 4B-wrapper `Qwen3_5ForConditionalGeneration` — `model.model.language_model.embed_tokens`;
  `extract_embeddings` из exp19 — мёртвый код с latent-багом для wrapper — в ядре НЕ использовать).
  **Почему полные (v1.1):** identity-свойство (J Eᵀ) E (EᵀE)⁻¹ = J·(EᵀE)(EᵀE)⁻¹ = J
  выполняется только при полном ранге E (V=248320 > D). С 128-строками E — проектор P₁₂₈,
  gap_id ≠ 0 → sanity-гейт §1 недостижим. «128» в TZ = только токен-сет (строки J) и веса
  метрики (uniform, B1) — не строки E. Провенанс E: путь + sha256 HF-safetensors файла с
  эмбеддингами (из кэша ядра).
- J-вычисление на (док, pos, слой): prefix-проход (pos+1 токенов) ОДИН раз на (док, pos,
  модель), full-проход с hidden_states всех слоёв ОДИН раз на (док, pos, модель) —
  h_l для всех слоёв за раз; затем на слой: clone кэша → decoder-pass от слоя l →
  128 backward-строк (mechanism exp19). 4B: 8 док × 4 pos × 8 слоёв = 256 J;
  0.8B: 8 × 4 × 10 = 320 J.
- Оценка времени — **ОЦЕНКА (экстраполяция, не лог)**: якорь exp19-TPU-лог
  (12 `bridge=` = 6 сценариев × 2 модели; сценарий 4B+0.8B ~171–494 с на multi-J),
  4B J 256 токенов ≈ 100–150 с/док: 4B ≈ 3.5–5.5 ч, 0.8B ≈ 1–1.5 ч, загрузка/разное
  ≈ 0.5 ч → **≈5–7.5 ч ≤ 8 ч**. Память 14–16GB — **оценка** (слагаемые §4; прецедент
  exp19: 4B+0.8B+полные E на 1 TPU v5 — факт из лога).
- **Память (1 TPU v5, 16GB):** 4B fp16 8.4 + 0.8B 1.6 + E_L fp16 1.27 + E_S fp16 0.5 +
  J-кэш (256×[128,2560]+320×[128,1024] fp32) ≈ 0.5 + R/A-матрицы ≈ 0.07 + активации ≈ 2–3
  ≈ **14–16GB (впритык)**. Прецедент: exp19-tpu гонял 4B+0.8B + полные E (fp16) на одном
  TPU v5 (лог: bridge-расчёт, [OK]) — факт влезания. Митигация: A_CR/A_CL считать чанками
  по 4096 строк E (fp32-аккумуляция, темп. <100MB, без fp32-копии E); J-кэш fp32 (не fp16).

## 5. Агрегация и артефакт

- На (док, pos, пара): gap_c/gap_r/gap_rand/gap_id (uniform-веса, mask: строки с norm>0
  с обеих сторон; если mask пуст → запись 1.0 + флаг).
- На (пара): среднее по 32 (док, pos) + bootstrap CI95 (unit=док, B=2000, seed 0).
- На (домен): среднее по (док, pos) домена (8) — контроль доменных эффектов.
- **Артефакт** `results/e3_xmodel_gap.json`:
  - `machine: e3_xmodel_gap, machine_subrevision: r1`
  - `verdict` + `verdict_rule` (дословно §1)
  - `pairs`: per-pair {gap_c, gap_r, gap_rand, Δ, CI95 Δ, per-domain means}
  - `identity_sanity`: gap_id per window-слой; `cross_check`: max rel. diff, n сравнений
  - `params`: {models, D_L/D_S, V, pool_fp, u128 sha256 (списка id),
    E_L/E_S provenance (путь HF-safetensors + sha256, v1.1),
    N/P, pairs P1/P2, seed, dtype, transformers version, device}
  - `provenance`: {script_path, script_sha256, git_commit, started_at, finished_at,
    duration_s, status: ok|crash, dataset sha256s, model snapshots sha256 (из HF-хэша
    каталога ядра — если недоступен, mtime-фingerprint + note)}
  - `log_md5` (лога ядра, если доступен; иначе null + note)
  - запись через `json.dump(allow_nan=False)`; артефакт в ядре пишется в /kaggle/working,
    вытаскивается после прогона.
- **Лог** (stdout ядра): маркеры `STARTED_AT=`, `STAGE: <имя>`, `FINISHED_AT=`,
  `STATUS: ok|crash` (для backfill trackio migration, прецедент AGENTS «trackio»);
  финальный баннер `[OK]`/`[FAIL]` (прецедент auto_chain: Kaggle COMPLETE ≠ успех).
- Крах — не молча: try/except на main → `STATUS: crash` + traceback в лог (ядро всё равно
  завершается с баннером; partial-результаты, если есть — пишутся).

## 6. Само-аудит (перед пушем, локально без TPU)

1. F7: `--check-qr` контроль (max|QQᵀ−I|<1e-4, ненулевые столбцы 100%) — дословно exp3.
2. Формулы на синтетике (CPU, tiny): corrected self-bridge (J_S=J_S, E_S=E_S) → gap≈0
   (1e-6); raw self-bridge → gap≈0 ТОЖЕ (identity — E-3-тавтология, самопроверка кода);
   cross-model синтетика (2 случайные E, фикс J): gap_c ≠ gap_r (разные числа, без NaN).
3. Пустой mask → 1.0 + флаг (exec-фрагмент).
4. pool_fp STOP-гейт: exec с подменённым pool_fp → ядро останавливается ДО моделей.
5. CJK-гейт на ядре: `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"` = пусто.
6. Нумерика: chunked A_CR = (E_Lᵀ @ E_S) fp32-аккумуляция — на синтетике сверить с
   прямым fp32-произведением (max rel. diff < 1e-5); A_RL = Rᵀ @ A_CL (алгебраически
   (J L Rᵀ) E_Lᵀ = J (E_L R)ᵀ — сверить на синтетике с прямым (J @ R.T) @ E_L.T @ E_S);
   E — полные (V=248320): assert E_L.shape == (248320, 2560), E_S.shape == (248320, 1024);
   fp: J в float32, E в fp16 (математика через fp32-чанки).
7. git: `script_sha256` в артефакте = sha256 файла на момент пуша (ядро само не знает
   git — git_commit/provenance дописываются локально при сборке артефакта; в ядре —
   только script_sha256 (self-hash не нужен: пуш фиксирует версию; git_commit = HEAD на
   момент пуша, записывается в RESULT-док)).

## 7. Прогон

- `kaggle kernels push kaggle_kernel/kernel-exp3-xmodel-tpu` (после создания dataset).
- Мониторинг: `kaggle kernels status` (poll 60–120 с); BUSY/QUEUE = ждать, не перезапускать.
- После COMPLETE: `kaggle kernels logs` → лог в git; вынуть артефакт (kernel output →
  локально `results/e3_xmodel_gap.json`); sanity-проверка файла; если ERROR/нет `[OK]` —
  НЕ перезапускать слепо: читать лог, фиксировать, новая ревизия.
- Часы (из лога: finished−started) → в сводку (строку пишет заказчик).

## 8. Выходные для заказчика (в RESULT-файле)

- Числа: Δ (цена G⁻¹) на 5 valley-парах + 5 proportional-парах, gap_rand рядом.
- Строки канона (правит заказчик): E-3-карточка (ref-exp) — добавка «cross-model:
  raw vs corrected = ...»; paper §4.1 (E-3/E-8-блок) — пометка, что кросс-модельный
  режим измерен (с числами).

## 9. Стоп-условия

- pool_fp ≠ ожидаемый → STOP до моделей.
- transformers ≠ 5.15.1 → STOP до моделей.
- OOM/краш TPU → STATUS: crash, баннер [FAIL], читать лог; пересчёт бюджета.
  OOM — не пересматривать сетку молча: новая ревизия с фиксом памяти (уменьшение
  J-кэша / fp16 J), записанная в TZ.
- Время > 10 ч без STAGE-прогресса > 30 мин → считать зависшим, CANCEL (новый слот),
  ревизия с уменьшенной сеткой (P=2).
