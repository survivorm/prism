# TZ KAGGLE-B2 r7 addendum: split-run (per-session TPU лимит)

Версия r7.1, 2026-12-04. Аддандум к `TZ_KAGGLE_B2.md` (v1.2, PASS). Меняет ТОЛЬКО
механику исполнения; §1 (вопрос, метрика, правило вердикта, sanity) — НЕ ТРОНУТ.
r7.1 — правки по TZ-ревью r7 (REVISE: 2 MAJOR закрыты: датасет-v2 механика,
j2-CANCEL сценарии; NOTE: арифметика oценок, второй латентный баг r6,
self-hash, смоки §6, §7/§9 ссылок).

## 0. Причина (факты, не предположения)

- B2 v6 (машина r6) запущен 2026-12-03, **CANCEL через ~2ч10м–2ч16м сессии**
  (факты: лог-процесса `b2_v6_r6.log` — последняя строка при t=7832s ≈ 2ч10м32с;
  watcher `/tmp/b2_wave.log` — RUNNING 23:22:44 → CANCEL 01:38:25 = 2ч15м41с;
  точный момент килла не измеряем — между последней строкой лога и CANCEL).
  Все 4 фикса r2–r6 работали (path ✓, device ✓, precision
  `G@G_inv-I=1.01e-04` ✓, clone ✓ — jacobians-стадия пошла). Сделано 24 из 32
  (dom,doc,p)-пар.
- Темп v6: 7772с / 24 пары = **324 с/пара (верхняя граница)** — 7772с включает
  ~220с load+gramian до J-фазы (jacobians-стадия началась при t=219.9с);
  чистая J-фаза: (7772−220)/24 ≈ 315 с/пара (лог-факты). Полный прогон:
  32 × 324 ≈ 2.9ч + J23 + метрики ~2мин ≈ 3.0ч > наблюдаемого лимита сессии.
- Квота TPU на момент CANCEL: `kaggle quota` = 2.49h/20h (reset 2026-12-05) —
  факт CLI-вывода (не воспроизводится из файлов репо; зафиксирован в
  сессионной истории). Квота НЕ исчерпана → CANCEL = **per-session лимит
  Kaggle TPU v5-8** (гипотеза по факту: килл в пределах 2ч10м–2ч16м сессии
  при свободной квоте; напрямую не измерен).
- **Латентный баг r6 (найден при ревизии):** cross-check читает `JS[k][23]`
  (exp3_xmodel.py:433), но `WINDOWS = [0,2,4,6,9,12,13,17,18,22]`
  (строка 82) — слоя 23 нет, JS считается только по WINDOWS (вызовы
  compute_j_for_layers: строки 418/419) → KeyError в cross_check-стадии
  (v6 к ней не дошёл). TZ §3 требует cross-check
  "J_S (0.8B, L23, p=0, 8 док) vs jcache_L23_subset" — в r6 L23 не
  вычислялся вовсе.
- **Второй латентный баг r6 (найден TZ-ревью):** `del E_L, E_S, E_L_c,
  E_S_c, G, G_inv, A_CR` (строка 404) — A_CR удалён ДО метрик-стадии, где он
  используется (строки 452, 465, 512) → r6-метрики упали бы с NameError
  (v6 до них не дошёл). В r7 A_CR — в списке сохранения j1.pt, метрики —
  новый код, читающий bridges из .pt — баг не выживает.

## 1. Что НЕ меняется (пре-рег)

- §1 дословно: вопрос, метрика (uniform gap, Delta = gap_r − gap_c), правило
  вердикта (sanity → n_sig из 5 P1-пар → price_significant /
  price_not_significant / VOID_sanity_fail), sanity (gap_id < 0.01 И
  cross-check max rel < 1e-3, n ≥ 8).
- Все константы: ANCHORS/WINDOWS/PAIRS/POSM/DOMAINS/DOCS_PER_DOMAIN/S/
  EXPECTED_POOL_FP/B_BOOT/SEED/CHUNK/DT — побайтово как в TZ §4.
- Формулы A_CL/A_CR/A_RL/A_ID, F7 (QR sign-lock seed 0), gap_metric — как в TZ §1.
- Cross-check: тот же (J_S L23, p=0, 8 док vs jcache, max rel < 1e-3, n ≥ 8) —
  r7 только ДОСЧИТЫВАЕТ L23 (фикс бага машины, не смена правила).
- Модифицируются только пункты основного TZ: §7 (один kernel → два
  последовательных: j1 → j2, один за раз — ранбук «один kernel за раз» не
  нарушен) и §9 стоп «время > 10ч без STAGE-прогресса» — недостижим в r7
  (каждый kernel ≤ 1.7ч), дремлет. «OOM — новая ревизия» — неизменен, действует.

## 2. Механика r7 (split-run)

### 2.1 j1 (TPU, slug `voroninmichael/prism-b2-j1`)

- load моделей (4B+0.8B, TPU), грамий/пинв/bridges на CPU (r5-фикс точности),
  J для `DOCPOS[0:16]` (wiki+math, 8 док × 4 pos) + J23 (0.8B L23) для p=0
  (4 дока). Сохраняет `/kaggle/working/results/b2_J_j1.pt`:
  {J4, JS, J23, bridges (A_CL/A_CR/A_RL/A_ID), gi_err, E_prov, pool_fp,
  u128_meta, phase meta (started/finished/duration/script_sha256_self)}.
- **Оценка (ОЦЕНКА, верхняя граница):** 16 × 324с ≈ 1.44ч (324 с/пара уже
  включает пропорциональную долю ~220с load+gramian — не добавлять повторно)
  + J23 ≈ 5–10мин + save ≈ 1мин ≈ **1.55–1.65ч** < наблюдаемого лимита сессии
  (~2ч10м): запас ≥25мин.

### 2.2 j2 (TPU, slug `voroninmichael/prism-b2-j2`)

- load моделей, **загружает `b2_J_j1.pt` из датасета v2** (см. 2.4) ДО
  J-расчёта: sha256-гейт (2.4) — mismatch → STOP до J-расчёта.
- J для `DOCPOS[16:32]` (code+chat) + J23 p=0 (4 дока).
- **Чекпоинт:** после КАЖДОГО (doc,pos) — атомарная перезапись
  `b2_J_j2_partial.pt` (tmp+rename, накопленный store) — дешёвая, защита от килла.
- **Тайминг-гейт:** после первых 4 пар: per_pair = elapsed/4;
  predicted_phase = per_pair × 16. Если predicted_phase > 1ч50м → сохранить
  чекпоинт (все 4 пары уже в .pt) + чистый STOP: banner `[STOP]`,
  `STATUS: stopped_timing`, FINISHED_AT — сессия завершается сама ДО килла.
- Сохраняет `b2_J_j2.pt` (provenance, kernel-output — в датасет не идёт),
  затем **метрики на CPU** (все J и bridges — CPU fp32;
  `torch.set_num_threads(4)`): cross-check (L23, n=8), per_pair (10 пар,
  bootstrap B=2000 seed 0, unit=doc), identity sanity, per-domain,
  verdict (§1-правило), артефакт `e3_xmodel_gap.json`.
- **Оценка (ОЦЕНКА, верхняя граница):** 1.55–1.65ч + метрики ~1–2мин ≈
  **1.6–1.7ч**; запас до ~2ч10м ~15–30мин — мал, поэтому чекпоинт +
  тайминг-гейт обязательны (2.2).

### 2.3 Генератор и константы

- Один исходник `exp3_xmodel.py` (r7) + локальный генератор `gen_r7.py`
  (в git, на Kaggle не идёт). Плейсхолдеры в исходнике:
  `PHASE` ("j1"|"j2"), `EXPECTED_S1_SHA` (j2: sha256 b2_J_j1.pt, введённый
  оператором при генерации; j1: неиспользуемая плейсхолдер-константа),
  `SOURCE_SHA256` (sha256 исходника, gen считает на лету).
  gen_r7.py: аргументы `<phase> <expected_sha> <out_dir>`, подставляет
  литералы, пишет `script.py` + `kernel-metadata.json` в каталог.

### 2.4 Датасет-поток (механика v2 — оператор, не ядро)

1. До j1: датасет `voroninmichael/prism-b2-pool` = v1 (pool/u128/jcache) —
   существует.
2. j1 читает v1 (mount: `/kaggle/input/datasets/voroninmichael/prism-b2-pool/`
   — r3 mount-path-фикс, latest version).
3. **После COMPLETE j1 (оператор):** `kaggle kernels output` →
   `b2_J_j1.pt` локально → `sha256sum` → **SHA_J1** → сборка каталога
   (pool-файлы v1 + b2_J_j1.pt) → `kaggle datasets version
   voroninmichael/prism-b2-pool -m "v2: +b2_J_j1.pt (r7)"` → датасет v2.
   j1.pt ≈ 280MB (в пределах Kaggle dataset-лимитов).
4. **Оператор генерирует j2:** `gen_r7.py j2 <SHA_J1> kaggle_kernel/
   kernel-b2-r7-j2/` → EXPECTED_S1_SHA = SHA_J1 (константа в скрипте, не
  runtime-расчёт). j2 metadata: dataset_sources тот же slug (v2 = latest —
   b2_J_j1.pt смонтирован).
5. j2 читает `/kaggle/input/datasets/voroninmichael/prism-b2-pool/b2_J_j1.pt`,
   считает sha256 файла и сверяет с EXPECTED_S1_SHA — mismatch → STOP.
6. j2.pt — только kernel-output (для provenance), в датасет не идёт.

### 2.5 Провенанс и машина

- Метрики на CPU (не XLA): fp32-class точности; ULP-разница vs XLA ~1e-7 —
  ОЦЕНКА (не замер), на 5–6 порядков меньше масштаба сигналов gap (0.01–0.1).
  Часть машины r7 (задокументировано, не смена правил).
- **Машина:** `machine_subrevision: r7` (r6 + split + L23-fix + metrics-CPU +
  j2-checkpoint + timing-guard).
- Провенанс артефакта: started_at = старт j1, finished_at = финиш j2,
  `split_run: {j1: {...}, j2: {...}}` (queue-время в duration НЕ входит —
  зафиксировано в note), sha256 j1.pt (= EXPECTED_S1_SHA) / j2.pt (self-calc),
  **script_sha — два компонента:** (a) `script_sha256_self` — sha256
  `/kaggle/src/script.py`, посчитан ЯДРОМ в рантайме при старте фазы (self-hash
  = саморасчёт в рантайме, не инжекция); (b) `source_sha256` — sha256 исходника
  `exp3_xmodel.py`, инжектирован генератором (SOURCE_SHA256). Один исходник,
  PHASE-инжекшн при генерации j1/j2.
  pool/u128/jcache sha — как TZ §5. Базовые поля TZ §5 (git_commit, status,
  duration_s, model snapshot, log_md5) унаследованы от неизменного TZ §5/§6.
- Часы для заказчика: sum(j1.duration, j2.duration) + очереди (отдельно, note).

## 3. Смоки (до пуша)

1. py_compile сгенерированных j1/j2 (PHASE-инжекшн).
2. Метрики-фаза на синтетике (CPU): фейковые J4/JS/J23/bridges → run_metrics →
   проверка verdict-логики (value-independent), полей артефакта,
   bootstrap-детерминизма (seed 0: два запуска = идентично).
3. torch.save/load .pt-структуры (J4/JS/J23/bridges) roundtrip + sha.
4. CJK-гейт на сгенерированных файлах.
5. Смоки основного TZ §6 (F7 --check-qr, пустой mask → 1.0 + флаг, pool_fp
   STOP-гейт, нумерика chunked A_CR/A_RL) — действуют и на r7-исходник
   (J-механика/формулы не тронуты), перечислены здесь для полноты.

## 4. Стоп-условия r7

- j1 CANCEL/ERROR до сохранённого .pt → читать лог, не менять правила;
  если per-session лимит < 1.55ч (неожиданно) → дальнейший сплит 8+8 (r8),
  решение — отдельно.
- j2: j1.pt sha mismatch → STOP до J-расчёта.
- j2 тайминг-стоп (predicted_phase > 1ч50м) → чистый STOP + чекпоинт (2.2).
- **j2 CANCEL/стоп ДО метрик:**
  (a) `b2_J_j2.pt` сохранён (стоп в метриках/после save) → метрики
  пересчитываются **disk-only** из j1.pt + j2.pt (store — единственный
  источник, вердикт — disk-only-реанализ; правило машины AGENTS п.10),
  артефакт собирается локально, прогон не перепускается;
  (b) kill/стоп во время J (j2.pt не сохранён) → читать лог; чекпоинт
  `b2_J_j2_partial.pt` (≥4 пар — после тайминг-чека) доступен для
  частичного use; повторный ре-ран j2 слепой НЕ делать (лимит уже проявился —
  вероятен второй килл); решение (сплит 8+8 → r8) — отдельно.
- Вердикт-логика — ТОЛЬКО §1 (review-промт проверяет value-independent).
