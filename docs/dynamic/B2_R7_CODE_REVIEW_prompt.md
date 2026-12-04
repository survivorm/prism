# Код-ревью: B2 r7 split-run (ядро + gen_r7 + смоки)

Ты — внешний ревьюер КОДА (чистый файл, без памяти сессии). Рецензуешь
исполнение TZ `docs/dynamic/TZ_KAGGLE_B2_r7_addendum.md` (r7.1, PASS):
переработанное ядро B2 (r6 → r7 split-run), генератор gen_r7.py, смоки.
Твоя задача — найти, где код ОТКЛОНЯЕТСЯ от TZ (правило §1, константы §4,
механика §2), где баги, и где смоки не закрывают риск.

## Файлы (только чтение)

- `kaggle_kernel/kernel-exp3-xmodel-tpu/exp3_xmodel.py` — r7-исходник (787 строк).
  sha256: 8d4b7afc3cd69a73eebbf55501d59898919c2698530a22badb4fae31265792dc
- `kaggle_kernel/gen_r7.py` — генератор.
  sha256: 7164538a9bb5955e6763ec8825c4d3085e0a4c74ab9bee47a6f3401979a6152d
- `kaggle_kernel/kernel-b2-r7-j1/script.py` — сгенерированный j1.
  sha256: fa144b308c5f29cdddc7871ffc16e5116405967c44b562af32b75a5e7f4c1648
- `kaggle_kernel/kernel-b2-r7-j2/script.py` — сгенерированный j2.
  sha256: 3aada7b00b6c48a4c252fb7ee315b2bd1125d59d08e4e09a698c5f53b1af3257
  (NOTE: EXPECTED_S1_SHA здесь — ПЛЕЙСХОЛDER 0*64; финальная генерация при
  пуше с реальным SHA_J1 — подстановка gen_r7.py, код идентичен)
- `kaggle_kernel/kernel-b2-r7-j1/kernel-metadata.json`,
  `kaggle_kernel/kernel-b2-r7-j2/kernel-metadata.json` — metadata (slugs,
  dataset_sources).
- `kaggle_kernel/smoke_b2_r7.py` — смоки (38 чеков).
  sha256: 49a333c9b28f73bcc6b8af295fe89fef3b0d6c7133617c5cf1ab5e30af62c4fa
- `docs/dynamic/B2_R7_SELF_AUDIT.md` — само-аудит исполнителя (10 пунктов).
  sha256: 05b380799c4ce6dcaffb3cc747b568873feca28df0a2e23a22cdbc8b9da1c807
- **Канон:** `docs/dynamic/TZ_KAGGLE_B2.md` (v1.2, §1/§4/§5/§6),
  `docs/dynamic/TZ_KAGGLE_B2_r7_addendum.md` (r7.1, §2/§3/§4).
- **Референс r6:** `git show 437aebc:kaggle_kernel/kernel-exp3-xmodel-tpu/exp3_xmodel.py`
  — для diff-сравнения «что изменилось».

`sha256sum` всех файлов; несовпадение с промтом → STOP + VERDICT: FAIL.

## Чек-лист (каждый пункт — номер + PASS/FAIL/NOTE)

1. **§1-нерушимость в коде:** формулы gap_c/gap_r/gap_rand/gap_id, Δ,
   bootstrap (B=2000, seed 0, unit=doc), verdict-правило (sanity → n_sig ≥3
   из 5 P1 → price_significant; иначе price_not_significant; sanity fail →
   VOID) — дословно r6. Diff-сравни r6 и r7-код: что ИЗМЕНИЛОСЬ и каждый
   изменённый блок обязан быть механикой r7 (split/J23/save/load/
   checkpoint/timing), а не математикой.
2. **Константы §4:** ANCHORS/WINDOWS/PAIRS (P1: (0,2),(8,6),(16,12),(24,17),
   (30,22); P2: (0,0),(6,4),(12,9),(18,13),(24,18),(30,22))/POSM/DOMAINS/
   DOCS_PER_DOMAIN/S=128/EXPECTED_POOL_FP/B_BOOT=2000/SEED=0/CHUNK/DT —
   побайтово r6.
3. **PHASE-срезы:** DOCPOS[:16] / DOCPOS[16:]; J23 — 4 дока p=0 на фазу;
   в j1 НЕ входит в метрики, j1 НЕ сохраняет j2.pt; в j2 НЕ сохраняется
   j1.pt повторно. Проверь ВЕТКИ (j1 не может дойти до run_metrics, j2 не
   может дойти до j1-save) — exec-ветки, не «глазами».
4. **J-цикл:** 0.8B — один prefix+full на (doc,pos), per-layer-декодер для
   WINDOWS; J23 — отдельный вызов compute_j_for_layers(mS, ..., [23], ...)
   для p=0-доков (математика дословно r6: h = full.hidden_states[l+1][:,
   -1:, :].to(dtype).detach().requires_grad_(True), _run_decoder_pass,
   _compute_jacobian_rows). J4 — ANCHORS. J23 — НЕ из JS (r6-баг: слой 23 не
   в WINDOWS).
5. **Грамии/bridges:** CPU (r5-фикс точности); r7: bridges НЕ двигаются на
   device (метрики на CPU, bridges сохраняются в j1.pt как CPU fp32).
   `del A_CR` r6-бага НЕ выжил (A_CR в j1.pt; в j2 — загружается из j1.pt).
6. **save j1 / load j2:** структура .pt (J4/JS/J23/bridges/gi_err/E_prov/
   pool_fp/u128_meta/n_L,n_S,D_L,D_S/phase_meta); fp32 CPU; mount-путь
   `/kaggle/input/datasets/voroninmichael/prism-b2-pool/b2_J_j1.pt` (+legacy
   fallback как в r6); sha-гейт ДО J-расчёта и ДО load_models (чистый STOP,
   не assert); torch.load(map_location="cpu", weights_only=False).
7. **Чекпоинт j2:** после КАЖДОГО (doc,pos), tmp+rename (атомарно),
   накопление; **тайминг-гейт j2:** после первых 4 пар (i==3, одноразовый),
   elapsed от jacobians-старта, predicted = per_pair×16 > 6600 (1h50m) →
   [STOP] + STATUS: stopped_timing + sys.exit(0) ПОСЛЕ чекпоинта (порядок
   строк!); j1: чекпоинта/гейта НЕТ (checkpoint_path=None).
8. **Метрики (j2, CPU):** torch.set_num_threads(4); cross-check по J23
   (8 ключей, НЕ JS[k][23]), формула дословно r6:
   `(J_kernel - J_ref).abs().max() / (J_ref.abs().max() + 1e-8)`,
   max_rel < 1e-3 И n >= 8; per_pair/bootstrap/identity/per-domain/verdict —
   дословно r6.
9. **Артефакт:** machine_subrevision r7; split_run {j1, j2}; started_at =
   старт j1 (из j1.pt), finished_at = финиш j2; duration = сумма фаз
   (queue не входит — note); script_sha: script_sha256_self (рантайм
   sha256 /kaggle/src/script.py, self-hash) + source_sha256 (SOURCE_SHA256,
   инъекция gen); sha j1.pt = EXPECTED_S1_SHA, j2.pt — self-calc;
   allow_nan=False; float() scalar; log-маркеры STARTED_AT/STAGE/
   FINISHED_AT/STATUS + [OK]/[FAIL]/[STOP].
10. **gen_r7.py:** подстановка 3 плейсхолдеров (count != 1 → sys.exit, не
    тихий skip); SOURCE_SHA256 считается на лету (sha256 r7-ИСХОДНИКА, не
    сгенерированного script.py); metadata slugs prism-b2-r7-j1/j2 +
    dataset_sources prism-b2-pool; валидация expected_sha (64 hex / j1:
    unused_j1).
11. **Смоки:** smoke_b2_r7.py закрывает TZ §3 (addendum): py_compile
    сгенерированных; метрики на синтетике (импорт run_metrics из
    сгенерированного скрипта, НЕ копия): 2 verdict-сценария
    (VOID_sanity_fail + constructed price_significant 5/5), поля артефакта,
    bootstrap-детерминизм (seed 0: 2 запуска идентичны); torch save/load
    roundtrip + sha; CJK; TZ §6 (F7 QR/sign-lock, empty mask → 1.0+False,
    matmul_chunks, pool_fp-гейт); designed-сценарии guard'ов (timing-gate
    STOP+чекпоинт, sha-mismatch, j1 missing) — exec точных фрагментов.
12. **Само-аудит исполнителя:** B2_R7_SELF_AUDIT.md — 10 пунктов с
    строками; проверь 2–3 пункта выборочно (факт в коде, не «я проверил»).
13. **CJK-гейт:** grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" на
    исходнике, gen_r7.py, script.py (оба), smoke.py, self-audit — пусто.
14. **Мёртвый код/«мелочи» (AGENTS п.9):** placeholder-константы, дубли,
    assert'ы на ключи — вычищены или осмысленны.

## Формат результата

Пиши в `docs/dynamic/B2_R7_CODE_REVIEW.md`:
- Заголовок, sha256 всех файлов, дата.
- По каждому пункту: номер, PASS/FAIL/NOTE, 1–3 строки (строки кода).
- Раздел «Дифф r6→r7: изменённые блоки» — список с оценкой (механика/математика).
- Сводка: MAJOR / MINOR / NOTE.
- Строка `VERDICT: PASS|REVISE|FAIL` (PASS = нет MAJOR).
- В конце файла и в конце stdout — маркер `B2_R7_CODE_REVIEW_DONE`.

Правила: читать только файлы из списка (git show — разрешён для референса
r6); писать — только свой ревью-файл; никаких CJK; не выдумывать
(не проверено = NOTE). Ответы держи короткими (по одному файлу за
tool-вызов, без больших выводов в текст).
