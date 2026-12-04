# Код-ревью: B3 r2 split-run (ядро + gen_r2 + смоки)

Ты — внешний ревьюер КОДА (чистый файл, без памяти сессии). Рецензуешь
исполнение TZ `docs/dynamic/TZ_KAGGLE_B3_r2_addendum.md` (r2.1, PASS):
переработанное ядро B3 (r1 → r2 split-run), генератор gen_r2.py, смоки.
Твоя задача — найти, где код ОТКЛОНЯЕТСЯ от TZ (правило §1, константы,
механика §2), где баги, и где смоки не закрывают риск.

## Файлы (только чтение)

- `kaggle_kernel/kernel-exp8-svd-tpu/exp8_svd.py` — r2-исходник (650 строк).
  sha256: c0c3d2d506c7b34d1ff0a02780999611d870b0a30e8c7c15852a0fabbd2875de
- `kaggle_kernel/gen_r2.py` — генератор.
  sha256: 4a9b3ab97e490655c48839644b33fa38e83208695d3bad77fcbb29453950c653
- `kaggle_kernel/kernel-b3-r2-s1/script.py` — сгенерированный s1.
  sha256: fb2b00c4a7f57dd5cd75184a10397c397a8336a3daddc6d8b8f61b7637d4bd24
- `kaggle_kernel/kernel-b3-r2-s2/script.py` — сгенерированный s2.
  sha256: 586e653a63e1d80073e172d9e5069df31681bf82f2ff06ab6798e1265bc7d3a7
  (NOTE: EXPECTED_S1_SHA здесь — ПЛЕЙСХОЛDER 0*64; финальная генерация при
  пуше с реальным SHA_S1 — подстановка gen_r2.py, код идентичен)
- `kaggle_kernel/kernel-b3-r2-s1/kernel-metadata.json`,
  `kaggle_kernel/kernel-b3-r2-s2/kernel-metadata.json` — metadata (slugs
  prism-b3-s1/prism-b3-s2; dataset_sources: s1 = [prism-b2-pool], s2 =
  [prism-b2-pool, prism-b3-s1out]).
- `kaggle_kernel/smoke_b3_r2.py` — смоки (33 чека).
  sha256: 6fd17bf685bc7d2a3eee81f48d5a6b20e7accc8b6efa585071ae3dc1100e55a7
- `docs/dynamic/B3_R2_SELF_AUDIT.md` — само-аудит исполнителя (10 пунктов).
  sha256: af57eec74c0706e88c4966779edc8a848ed6778005d88563fad76cfde41592de
- **Канон:** `docs/dynamic/TZ_KAGGLE_B3.md` (v1.1, §1/§3/§4/§5),
  `docs/dynamic/TZ_KAGGLE_B3_r2_addendum.md` (r2.1, §2/§3/§4).
- **Референс r1:** `git show 437aebc:kaggle_kernel/kernel-exp8-svd-tpu/exp8_svd.py`
  — diff-сравнение «что изменилось».

`sha256sum` всех файлов; несовпадение с промтом → STOP + VERDICT: FAIL.

## Чек-лист (каждый пункт — номер + PASS/FAIL/NOTE)

1. **§1-нерушимость в коде:** G_k = V_k diag(1/(λ_k+1e-12)) V_kᵀ (top-k по
   eigh ascending, idx = [n-k..n)), n_components {16,32,64,128,256,512,1024},
   gap_k = weighted(1−cos) (probs-веса = softmax финальных логитов по 128
   token, общие для слоёв; mask 1e-6; пустой mask → 1.0+False), bootstrap
   (B=2000, seed 0, unit=док), verdict-правило (full_rank_needed_at: gap(1024)
   < gap(k)−0.05 для ВСЕХ k И CI не пересекаются; ≥3/5 → full_rank_needed;
   ≤1 → not_needed; 2 → layer_dependent; sanity gap(1024)<0.1 → VOID) —
   дословно r1. Diff-сравни r1 и r2: каждый изменённый блок обязан быть
   механикой r2 (split/save/load/checkpoint/timing/metrics-CPU), а не
   математикой.
2. **Константы:** LAYERS=[0,6,12,18,22], NCOMP, POSM=[0,1,2,3], DOMAINS,
   DOCS_PER_DOMAIN=2, S=128, EXPECTED_POOL_FP, B_BOOT=2000, SEED=0,
   THRESH=1e-6 — побайтово r1.
3. **PHASE-срезы:** DOCPOS[:16] / DOCPOS[16:]; s1 НЕ входит в метрики, s2 НЕ
   сохраняет s1.pt повторно (exec-ветки, не «глазами»).
4. **E_prov:** embedding_safetensors_sha (донор из B2 r7); вычисляется в
   gramian_eigh_stage (после load_model); в s2 — гейт: E_prov != s1_store
   E_prov → чистый STOP ДО J-расчёта (не fail/assert).
5. **Чекпоинт (обе фазы):** после КАЖДОГО (docpos), tmp+os.replace
   (атомарно), накопленный store {J, probs} + статичные части
   (E_prov/pool_fp/u128_meta — «тот же контингент», addendum §2); fp32 CPU.
6. **Тайминг-гейт (обе фазы):** после первых 4 (docpos) (i==3, одноразовый):
   elapsed от jacobians-старта (без load/gramian); per_docpos = elapsed/4;
   predicted = per_docpos × 16; > 6600 (1ч50м) → [STOP] +
   STATUS: stopped_timing + FINISHED_AT + sys.exit(0) ПОСЛЕ чекпоинта
   (порядок строк!); чекпоинт пишется после КАЖДОГО docpos ДО гейта.
   Старый 8ч-стоп r1 УДАЛЁН (не два guard'а).
7. **Финал s1 / загрузка s2:** s1 → /kaggle/working/results/b3_J_s1.pt
   (контингент: J/probs/E_prov/pool_fp/u128_meta/timing/phase_meta со
   script_sha256_self); s2: путь
   `/kaggle/input/datasets/voroninmichael/prism-b3-s1out/b3_J_s1.pt`
   (+legacy fallback). Оба гейта ДО J-расчёта (порядок в impl:
   load_s1 + sha-гейт (mismatch → чистый STOP, не assert) → load_model →
   gramian → E_prov-гейт → J): sha256 ≠ EXPECTED_S1_SHA → STOP;
   torch.load(map_location="cpu", weights_only=False).
8. **Метрики (s2, CPU):** torch.set_num_threads(4); store = s1.J + s2.J
   (32 docpos) + probs; E/G/Gk — пересчитаны в s2 (CPU).
   **Задокументированное отклонение:** gap считается как J @ G @ G_k, где
   G = EᵀE (та же формула TZ §1, другая ассоциация: (J @ Eᵀ) @ E ≡ J @ (Eᵀ E);
   E [248320,1024] не нужен в метриках на CPU; ULP ~1e-7 — addendum §2).
   Проверь: ассоциация корректна и E в метриках действительно не нужен
   (ничего, кроме J_target, от E не зависит). bootstrap/sanity/verdict —
   дословно r1.
9. **Артефакт:** machine_subrevision r2; split_run {s1, s2}; started_at =
   старт s1 (из s1.pt), finished_at = финиш s2; duration = сумма фаз
   (queue не входит — note); script_sha: script_sha256_self (рантайм
   /kaggle/src/script.py) + source_sha256 (инжекция gen); sha s1.pt =
   EXPECTED_S1_SHA, s2.pt — self-calc; **pool-ша: s2 считает сам из своего
   mounted prism-b2-pool** (sha256_file(POOL)); u128_sha256 — из u128_meta
   s1.pt; E_prov; allow_nan=False; float() scalar; log-маркеры
   STARTED_AT/STAGE/FINISHED_AT/STATUS + [OK]/[FAIL]/[STOP].
10. **gen_r2.py:** 3 плейсхолдера (count != 1 → sys.exit, не тихий skip);
    SOURCE_SHA256 — sha256 r2-ИСХОДНИКА (до подстановки); metadata: slugs
    + dataset_sources (s2 — ОБОИХ датасета: pool И prism-b3-s1out!);
    валидация expected_sha (64 hex / s1: unused_s1).
11. **Смоки:** smoke_b3_r2.py закрывает addendum §3 (py_compile сгенерированных;
    метрики на синтетике — 4 сценария verdict: full_rank_needed /
    full_rank_not_needed / layer_dependent / VOID_sanity_fail +
    bootstrap-детерминизм (seed 0: 2 запуска идентичны) + ключи артефакта;
    torch save/load roundtrip + sha; атомарный чекпоинт — exec-фрагмент
    j_stage_s (фейковые модели, time-патч); CJK). Проверь: смоки РЕАЛЬНО
    вызывают run_metrics из сгенерированного скрипта (импорт), а 4 сценария
    реально дают 4 разных verdict'а.
12. **Само-аудит исполнителя:** B3_R2_SELF_AUDIT.md — 10 пунктов с
    строками; проверь 2–3 пункта выборочно (факт в коде, не «я проверил»).
13. **CJK-гейт:** grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" на
    исходнике, gen_r2.py, script.py (оба), smoke.py, self-audit — пусто.
14. **Мёртвый код/«мелочи» (AGENTS п.9):** placeholder-константы, дубли,
    assert'ы на ключи — вычищены или осмысленны.

## Формат результата

Пиши в `docs/dynamic/B3_R2_CODE_REVIEW.md`:
- Заголовок, sha256 всех файлов, дата.
- По каждому пункту: номер, PASS/FAIL/NOTE, 1–3 строки (строки кода).
- Раздел «Дифф r1→r2: изменённые блоки» — список с оценкой (механика/математика).
- Сводка: MAJOR / MINOR / NOTE.
- Строка `VERDICT: PASS|REVISE|FAIL` (PASS = нет MAJOR).
- В конце файла и в конце stdout — маркер `B3_R2_CODE_REVIEW_DONE`.

Правила: читать только файлы из списка (git show — разрешён для референса
r1); писать — только свой ревью-файл; никаких CJK; не выдумывать
(не проверено = NOTE). Ответы держи короткими (по одному файлу за
tool-вызов, без больших выводов в текст).
