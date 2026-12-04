# TZ KAGGLE-B3 r2 addendum: split-run (per-session TPU лимит)

Версия r2.1, 2026-12-04. Аддандум к `TZ_KAGGLE_B3.md` (v1.1, PASS). Меняет ТОЛЬКО
механику исполнения; §1 (вопрос, метрика, правило вердикта, sanity) — НЕ ТРОНУТ.
r2.1 — правки по TZ-ревью r2 (VERDICT: PASS, 0 MAJOR / 1 MINOR / 4 NOTE; правки:
205MB→40MB, s2 dataset_sources, timing elapsed-точка, pool-ша из mounted s2,
бюджет-формулировка, s2-CANCEL сценарий, §9-сохранение).

## 0. Причина (факты, не предположения)

- Per-session лимит Kaggle TPU v5-8 установлен B2 v6 (2026-12-03): CANCEL через
  ~2ч10м–2ч16м сессии при свободной квоте (2.49h/20h) — см.
  `TZ_KAGGLE_B2_r7_addendum.md` §0 (лог-факты: последняя строка t=7832s;
  watcher RUNNING→CANCEL = 2ч15м41с).
- Оценка B3 v1 (TZ §4, ОЦЕНКА): 160 J × 30–90с ≈ 1.3–4ч + load/gramian ≈ 1.4–4.2ч.
  Верхняя граница > 2ч10м → одна сессия не гарантирована.
- Ядро r1 уже несёт все 3 фикса B2 (device=xdev XLA device-object; грамий/eigh/Gk
  на CPU — строки 274–283; _deep_clone_cache/_clone_gdn_states_on_entry дословно
  exp19 — строки 124–179). r2 не трогает J-механику.

## 1. Что НЕ меняется (пре-рег)

- §1 дословно: вопрос, метрика (truncated inverse G_k, gap_k weighted 1−cos
  probs-веса, mask 1e-6), n_components {16,32,64,128,256,512,1024}, правило
  вердикта (full_rank_needed_at ≥3/5 → full_rank_needed; ≤1 → not_needed; 2 →
  layer_dependent; sanity gap(1024)<0.1 → VOID), bootstrap B=2000 seed 0
  unit=док.
- Все константы: LAYERS/NCOMP/POSM/DOMAINS/DOCS_PER_DOMAIN/S/EXPECTED_POOL_FP/
  B_BOOT/SEED/THRESH — побайтово как в TZ §3–4.

## 2. Механика r2 (split-run, 2 TPU-фазы)

- **s1 (TPU, slug `voroninmichael/prism-b3-s1`):** load 0.8B, extract E (fp32,
  E_prov: путь HF-safetensors + sha256), грамий/eigh/Gk на CPU, J [128,1024] для
  `DOCPOS[0:16]` (wiki+math, 8 док × 4 pos) × 5 слоёв = 80 J + probs (softmax
  финальных логитов по 128 token, общие для слоёв — TZ §4).
  Сохраняет `/kaggle/working/results/b3_J_s1.pt`:
  {J: {(dom,doc,p): {l: J fp32 CPU}}, probs: {(dom,doc,p): [128] fp32},
  E_prov, pool_fp, u128_meta, timing, phase meta (started/finished/duration,
  script_sha256_self — sha256 /kaggle/src/script.py, посчитан ядром в рантайме;
  source_sha256 исходника exp8_svd.py — инжект генератора; self-hash =
  саморасчёт в рантайме, не инжекция}).
  Размер ≈ 80×128×1024×4 ≈ 40MB (41.9MB десятичных; + probs/meta ~0.5MB).
  Чекпоинт: после КАЖДОГО (doc,pos) — атомарная перезапись
  `b3_J_s1_partial.pt` (tmp+rename, тот же контингент) — дешёвая (≤1с),
  защита от килла.
- **Оператор (между фазами):** pull `b3_J_s1.pt` из kernel-output → sha256 →
  **SHA_S1** → новый dataset `voroninmichael/prism-b3-s1out` (содержит
  b3_J_s1.pt) → генерация s2-скрипта: `gen_r2.py s2 <SHA_S1>
  kaggle_kernel/kernel-b3-r2-s2/` (EXPECTED_S1_SHA = SHA_S1 — константа в
  скрипте, введённая оператором при генерации; не runtime-расчёт) → push
  `prism-b3-s2`.
- **s2 (TPU, slug `voroninmichael/prism-b3-s2`):**
  **dataset_sources = ["voroninmichael/prism-b2-pool",
  "voroninmichael/prism-b3-s1out"]** (с2 читает pool-файлы для doc-идов И
  s1.pt; оба latest). load 0.8B, extract E, E_prov-гейт (должен совпадать с
  E_prov из s1.pt — иначе STOP до J-расчёта), грамий/eigh/Gk
  на CPU, загружает `b3_J_s1.pt` из
  `/kaggle/input/datasets/voroninmichael/prism-b3-s1out/` (sha256-гейт:
  EXPECTED_S1_SHA — иначе STOP до J-расчёта), J для `DOCPOS[16:32]`
  (code+chat) × 5 слоёв = 80 J + probs,
  чекпоинт `b3_J_s2_partial.pt` (tmp+rename, каждый docpos), сохраняет
  `b3_J_s2.pt` (provenance, только kernel-output — в датасет не идёт), затем
  **метрики на CPU**
  (torch.set_num_threads(4)): gap_k по ВСЕМ 32 (doc,pos) из store
  (J s1 + J s2 + E + Gk + probs) → bootstrap (B=2000, seed 0, unit=док) →
  sanity → verdict (§1) → артефакт `e8_rank_sweep.json`.
- **Тайминг-гейт (замена 8ч-стопа TZ §4, который недостижим в сессии):**
  после первых 4 (doc,pos) фазы: **elapsed — от начала jacobians-стадии**
  (`timing["t0"]` r1, без load/gramian); per_docpos = elapsed/4;
  predicted_phase = per_docpos × 16. Если predicted_phase > 1ч50м →
  чекпоинт (все 4 docpos уже в .pt — чекпоинт пишется после КАЖДОГО docpos)
  + чистый STOP (banner `[STOP]`, `STATUS: stopped_timing`, FINISHED_AT) —
  сессия завершается сама ДО килла. Чек — одноразовый (после 4-го), не
  каждый шаг. Дальнейший сплит 8+8+8+8 (r3) — отдельное решение.
- **Оценки (ОЦЕНКИ, не замеры):** с/J из TZ §4 (30–90с): 80 J ≈ 40мин–2ч;
  + load 2мин + gramian <1мин → s1 ≈ 42мин–2ч02мин, s2 ≈ +1–2мин метрики.
  Верхняя граница (~2ч02мин) < наблюдаемого лимита (~2ч10м) с запасом ~8мин —
  МАЛЫЙ запас: поэтому тайминг-гейт (1ч50м) и чекпоинт — обязательны.
- **Машина:** `machine_subrevision: r2` (r1 + split + timing-guard 1ч50м +
  metrics-CPU + checkpoint). Метрики на CPU: fp32-class, ULP-разница vs XLA
  ~1e-7 — ОЦЕНКА, на 5–6 порядков меньше масштаба gap.
  Провенанс артефакта: started_at = старт s1 (из phase meta s1.pt),
  finished_at = финиш s2,
  `split_run: {s1: {...}, s2: {...}}` (queue-время в duration НЕ входит — note),
  sha256 s1.pt (= EXPECTED_S1_SHA) / s2.pt (self-calc), script_sha — два
  компонента: (a) `script_sha256_self` — sha256 /kaggle/src/script.py,
  посчитан ядром в рантайме; (b) `source_sha256` — инжект генератора.
  **pool-ша: s2 считает сам из своего mounted prism-b2-pool** (s2 монтирует
  pool для doc-идов; sha256_file(POOL) — как в r1); u128-ша — из u128_meta
  s1.pt (совпадает с mounted). E_prov (совпадение фаз — гейт).
- Часы для заказчика: sum(s1.duration, s2.duration) + очереди (отдельно, note).
  Бюджет ≤4 TPU-ч (TZ §0): верхняя граница 2×2ч02мин = 4ч04мин (4ч06мин с
  учётом метрик s2) — **превышает бюджет на 4–6мин** (формулировка р2-ревью);
  тайминг-гейт (predicted > 1ч50м → STOP) держит фактические часы < 4ч.

## 3. Смоки (до пуша)

1. py_compile сгенерированных s1/s2 (PHASE-инжекшн).
2. Метрики-фаза на синтетике (CPU): фейковый store (32 (doc,pos) × 5 слоёв × 7 nc
   + J + probs + E) → run_metrics → проверка: verdict-логика (value-independent:
   4 синтетических сценария → full_rank_needed / not_needed / layer_dependent /
   VOID_sanity_fail), bootstrap-детерминизм (seed 0: два запуска = идентично),
   полей артефакта (список ключей §5 TZ).
3. torch.save/load roundtrip структуры b3_J_s1.pt (J/probs/E_prov/meta) + sha.
4. Чекпоинт: атомарная перезапись (tmp+rename) — exec-фрагмент.
5. CJK-гейт на сгенерированных файлах.

## 4. Стоп-условия r2

- s1/s2: CANCEL/ERROR до сохранённого .pt → читать лог, не менять правила;
  если чекпоинт доступен и J-пары ≥ 8 → решение о частичном use/сплите 8+8+8+8
  (r3) — отдельно.
- s2 CANCEL/стоп до метрик: (a) b3_J_s2.pt сохранён (стоп в метриках/после
  save) → метрики пересчитываются **disk-only** из s1.pt + s2.pt (store —
  единственный источник, вердикт — disk-only-реанализ; AGENTS п.10),
  артефакт — локально, без перепуска; (b) килл во время J (s2.pt не
  сохранён) → читать лог, чекпоинт b3_J_s2_partial.pt (≥4 docpos после
  тайминг-чека) — для частичного use; слепой ре-ран s2 — НЕ делать (лимит
  уже проявился); решение (сплит 8+8+8+8 → r3) — отдельно.
- Правило TZ §9 «>4ч без STAGE-прогресса >30мин → CANCEL» остаётся в силе
  как операторский контроль (в сплите недостижимо: фаза ≤ ~2ч04мин).
- Вердикт-логика — ТОЛЬКО §1 (review-промт проверяет value-independent).
