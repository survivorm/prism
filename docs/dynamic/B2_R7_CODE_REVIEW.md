# Код-ревью: B2 r7 split-run (ядро + gen_r7 + смоки)

Внешний ревьюер (чистый прогон). Канон: `TZ_KAGGLE_B2.md` v1.2 + `TZ_KAGGLE_B2_r7_addendum.md` r7.1.
Референс r6: `git show 437aebc`. Дата: 2026-12-04.

## SHA256 (все совпали с промтом; metadata — без хэша в промте)

| файл | sha256 | статус |
|---|---|---|
| kernel-exp3-xmodel-tpu/exp3_xmodel.py | 8d4b7afc3cd69a73eebbf55501d59898919c2698530a22badb4fae31265792dc | OK |
| gen_r7.py | 7164538a9bb5955e6763ec8825c4d3085e0a4c74ab9bee47a6f3401979a6152d | OK |
| kernel-b2-r7-j1/script.py | fa144b308c5f29cdddc7871ffc16e5116405967c44b562af32b75a5e7f4c1648 | OK |
| kernel-b2-r7-j2/script.py | 3aada7b00b6c48a4c252fb7ee315b2bd1125d59d08e4e09a698c5f53b1af3257 | OK (0*64 плейсхолдер — по NOTE промта) |
| kernel-b2-r7-j1/kernel-metadata.json | d3eb9d6f5fd939d61eb502ddd2770fc3ffd2b22bda6a32aed771d9b93aafd778 | OK |
| kernel-b2-r7-j2/kernel-metadata.json | 89e1ace45200519cc1300335af1008079175d735eebd2ea85e73683125eb8684 | OK |
| smoke_b2_r7.py | 49a333c9b28f73bcc6b8af295fe89fef3b0d6c7133617c5cf1ab5e30af62c4fa | OK |
| B2_R7_SELF_AUDIT.md | 05b380799c4ce6dcaffb3cc747b568873feca28df0a2e23a22cdbc8b9da1c807 | OK |

## Чек-лист

1. **§1-нерушимость в коде — PASS.**
   Mетрик-тело r6 vs r7 diff: только 3 НЕ-математических изменения: cross-check `JS[k][23]` → `J23[k]` (:533), `J_ref` без `.to(device)` (:534), удалена мёртвая `ci = [float(min(boots)), float(max(boots))]`. Формулы gap_c/gap_r/gap_rand/gap_id, Δ, bootstrap (B=2000, seed 0, unit=doc, quantile 0.025/0.975), verdict-цепочка (sanity → n_sig≥3 из 5 P1 → price_significant / else price_not_significant / VOID) — побайтово r6. J-механика/F7/gap_metric/matmul_chunks — `diff` пуст (J-MECH/F7+GAP/MATMUL IDENTICAL).

2. **Константы §4 — PASS.**
   Блок `LARGE=`..`DT=` побайтово идентичен r6 (diff пуст). P1: (0,2),(8,6),(16,12),(24,17),(30,22); P2: (0,0),(6,4),(12,9),(18,13),(24,18),(30,22); PAIRS = 10 уникальных (30→22 дубль); S=128, B_BOOT=2000, SEED=0, CHUNK=4096, DT=fp16, EXPECTED_POOL_FP — 4 fp как в TZ §3.

3. **PHASE-срезы — PASS.**
   j1: `data["DOCPOS"][:16]` (:711) = wiki+math (порядок DOCPOS: dom×doc×p); j2: `DOCPOS[16:]` = code+chat (:749). J23 — цикл по pairs c `if p != 0: continue` (:501) = 4 p=0-дока на фазу. Ветки: `run_metrics(` единственный call-site :771 (внутри `elif PHASE == "j2"` :734) — j1 к метрикам не доходит; `_atomic_save(store, J1_OUT)` только :729 (j1-ветка :707-733) — j2 j1.pt не пересохраняет; j1 j2.pt не пишет. Exec: смоки 6b/6c прогоняют j2-`main()` (log: stop до `STAGE: load_models`); j1-ветка — структурно (save+banner, нет call-сайтов метрик).

4. **J-цикл — PASS.**
   `compute_j_for_layers` (:349): один prefix-pass + один full-pass (hidden_states всех слоёв) на (doc,pos), per-layer декодер для WINDOWS — побайтово r6. J23 — отдельный вызов `compute_j_for_layers(mS, input_ids, attn, [23], token_ids)[23]` (:505), p=0: `ids` целиком (prefix_len=S). h = `full.hidden_states[l+1][:, -1:, :].to(model_dtype).detach().requires_grad_(True)` (:357). J23 НЕ из JS (баг r6 закрыт). J4 — ANCHORS (:478).

5. **Грамии/bridges — PASS.**
   gramian_stage (:427): E→CPU fp32, G/pinv/A_CR/A_CL/A_ID — CPU (r5-фикс), `R = random_orthogonal_matrix(..., torch.device("cpu"), seed=0)` (:450), A_RL = R.T @ A_CL — CPU; r6-строк `.to(device)` НЕТ. Bridges в j1.pt как CPU fp32 (store :720-733); в j2 — `bridges = {... j1_store["A_CR"] ...}` (:768). `del E_L, E_S, E_L_c, E_S_c, G, G_inv` (:453) — `A_CR` НЕ del (р6-баг не выжил), возвращается (:460).

6. **save j1 / load j2 — PASS.**
   j1-store полон: J4/JS/J23/A_CL/A_CR/A_RL/A_ID/gi_err/E_prov/pool_fp/u128_meta/n_L,n_S,D_L,D_S/phase_meta (:713-732). Mount: `J1_DS = os.path.join(_DS, "b2_J_j1.pt")`, `_DS` = `/kaggle/input/datasets/voroninmichael/prism-b2-pool` + legacy `/kaggle/input/<slug>` fallback (:126-133, как в r6). Sha-гейт: isfile → sha256 → mismatch → `sys.exit(0)` (чистый STOP, не assert) — ДО `load_models()` и ДО `j_stage` (:737-748); exec: смок 6b, в log отсутствует `STAGE: load_models`. `torch.load(J1_DS, map_location='cpu', weights_only=False)` (:749).

7. **Чекпоинт/тайминг-гейт j2 — PASS.**
   Чекпоинт после КАЖДОЙ пары (:487) и после каждого J23-дока (:508), `_atomic_save` = tmp+`os.replace` (:398-402), накопление в J4/JS/J23. Гейт: `if timing_gate_s is not None and i == 3` (:488, одноразовый); `per_pair = (time.time()-t0)/4.0` — t0 = старт jacobians (:469); `predicted = per_pair*16.0 > 6600.0` (1h50m, :118) → `[STOP]` + `FINISHED_AT` + `STATUS: stopped_timing` + `sys.exit(0)` — строка чекпоинта (:487) ПЕРЕД sys.exit (:496): порядок верен, в partial 4 пары. Exec: смок 6a (log: checkpoint (4 pairs) → STOP, exit 0, ckpt содержит 4 пары). j1: `j_stage(m4, mS, data, DOCPOS[:16])` без аргументов → checkpoint_path/timing_gate_s = None → ни чекпоинта, ни гейта (:711).

8. **Метрики (j2, CPU) — PASS.**
   `torch.set_num_threads(METRIC_THREADS=4)` в первой строке run_metrics (:516). Cross-check по J23: 8 ключей (p=0 из 32 DOCPOS), формула `(J_kernel - J_ref).abs().max() / (J_ref.abs().max() + 1e-8)` дословно (:535), `pass = max_rel < 1e-3 AND n_cmp >= 8` (:537). per_pair/bootstrap/identity/per-domain/verdict — тело побайтово r6 (diff п.1).

9. **Артефакт — PASS.**
   machine_subrevision: r7 (:645); split_run {j1, j2} с per-фаза started/finished/duration/script_sha256_self/source_sha256/sha256 (:682-700); started_at = j1_meta (старт j1), finished_at = j2_meta (финиш j2), duration_s = round(j1+j2, 1) + `duration_note` (queue вне — note) (:669-672); script_sha256_self = рантайм-sha256 /kaggle/src/script.py (:391-396), source_sha256 = SOURCE_SHA256 (инъекция gen); sha j1.pt = EXPECTED_S1_SHA (:691), sha j2.pt = self-calc `sha256_file(J2_OUT)` (:762); `json.dump(..., allow_nan=False)` (:773); скаляры — Python float (gap_metric → float(), sum/len, float(quantile)); log-маркеры STARTED_AT/STAGE/FINISHED_AT/STATUS + [OK]/[FAIL]/[STOP] во всех путях (stop-пути печатают FINISHED_AT).

10. **gen_r7.py — PASS.**
    3 плейсхолдера: `n = src.count(ph); if n != 1: sys.exit` (не тихий skip). `source_sha = sha256(src)` — ИСХОДНИК, не сгенерированный скрипт; в сгенерированных j1/j2 `SOURCE_SHA256 = 8d4b7afc...` = sha256sum исходника (сверено). Подставлены только строки 114-116 (diff source↔script.py: 3 строки). Metadata: `id: voroninmichael/prism-b2-r7-{j1|j2}`, `dataset_sources: ["voroninmichael/prism-b2-pool"]` — совпадает с файлами на диске. expected_sha: 64 hex ИЛИ `unused_j1` только для j1.

11. **Смоки — PASS** (2 MINOR ниже).
    Запущено: `.venv/bin/python kaggle_kernel/smoke_b2_r7.py` → 45/45 `[PASS]`, `SMOKE_OK` (2026-12-04, ~90с). Py_compile сгенерированных ✓. Метрики — `importlib` из сгенерированного j2 script.py (не копия) ✓. Verdict-сценарии: run #1 (seed 0, A_ID = I+randn/64) фактически даёт `VOID_sanity_fail` (log: `[PASS] verdict in 3 (VOID_sanity_fail)`), сценарий 2b — constructed `price_significant` 5/5 (n_sig=5, gap_c≈0.000, gap_r=1.015) ✓. Поля артефакта ✓ (split_run/duration/started/finished), bootstrap-детерминизм (2 запуска идентичны) ✓, save/load roundtrip + sha ✓, CJK ✓, TZ §6: F7 QR ortho (5.96e-07) + sign-lock/determinism, empty mask → 1.0+False, matmul_chunks (6.1e-05, 2 чанка), pool_fp-гейт — текст-чек в исходнике (см. MINOR-2). Guard-сценарии exec: timing-gate STOP+чекпоинт 4 пары (6a), sha-mismatch STOP до load_models (6b), j1 missing (6c) ✓.

12. **Само-аудит исполнителя — PASS (выборочно).**
    П.2: строки подтверждены — sha-гейт :741, чекпоинт :487 → гейт :488 (порядок верен), ветки :704-781, pool_fp-гейт до моделей (load_data в main :705 до load_models) — факт в коде, не «я проверил». П.9: мёртвая `ci = [min,max]` реально удалена (diff p.1). П.10: machine_subrevision :645, provenance-блоки — совпадает. Неточности: «38 чеков» (фактически 45); «VOID_sanity_fail»-сценарий — истин де-факто (seed 0), но чек — membership, не assertion (см. MINOR-1).

13. **CJK-гейт — PASS.**
    `grep -cP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"`: исходник 0, gen_r7.py 0, j1/script.py 0, j2/script.py 0, smoke_b2_r7.py 0, B2_R7_SELF_AUDIT.md 0.

14. **Мёртвый код/«мелочи» — PASS.**
    Мёртвая `ci = [min,max]` (r6-артефакт) вычищена. Placeholder-константы осмысленны (механика gen, addendum §2.3; в git-исходнике `__PHASE__` → `fail("unknown PHASE")` при прямом пуше — guard). Assert'ы — валидация (len U128/DOCPOS, shapes E, gi_err), не «на ключи». Безосновных дублей нет. Найдено косметическое: неиспользуемый `hi` в `lo, hi = ...` (:630) — дословно r6, само-аудит это признаёт; `fail()` печатает `NoneType: None` (traceback.format_exc() вне исключений, путь j1-missing) — косметика, наследие r6.

## Дифф r6→r7: изменённые блоки (600 → 788 строк)

| # | блок | оценка |
|---|---|---|
| 1 | docstring: описание split-run, r7-механика | механика |
| 2 | импорты: безусловный `import sys`; IS_KAGGLE-ветка (Kaggle: pip/XLA; local: CPU-режим для смоков) | механика (смоки) |
| 3 | +константы: PHASE/EXPECTED_S1_SHA/SOURCE_SHA256/METRIC_THREADS/J2_TIMING_GATE_S/J1_OUT/J2_OUT/J2_PARTIAL/J1_DS | механика |
| 4 | load_data: inline → функция (порядок гейтов сохранён) | механика |
| 5 | +helpers: script_sha256_self, _atomic_save (tmp+rename), load_models, gramian_stage (сплит main) | механика |
| 6 | bridges: без `.to(device)`, R на CPU, `del A_CR` убран, +E_prov, return bridges | механика (device) + фикс р6-бага NameError |
| 7 | j_stage: параметризованные pairs, J → `.cpu()`, +J23 ([23]), +checkpoint, +timing-gate | механика + фикс р6-бага (L23 не вычислялся) |
| 8 | cross-check: `J23[k]` вместо `JS[k][23]`, оба CPU | механика (тот же фикс) |
| 9 | −мёртвая строка `ci = [float(min(boots)), float(max(boots))]` | мёртвый код |
| 10 | E_prov перенесён в gramian_stage | механика |
| 11 | артефакт: r7, metrics_device, split_run{j1,j2}, provenance из phase_meta | механика |
| 12 | main: PHASE-ветвление j1/j2/else→fail | механика |

Математика (J-механика, F7, gap_metric, matmul_chunks, формулы A_*, per_pair/bootstrap/identity/per-domain/verdict, все константы §4) — побайтово r6; ни одного изменённого математического блока.

## Сводка

**MAJOR:** нет.

**MINOR:**
1. `smoke_b2_r7.py:107` — VOID_sanity_fail-сценарий не зафиксирован assertion'ом: чек `"verdict in 3"` — membership; при seed 0 первый run детерминированно даёт VOID (лог подтверждает), но при смене шума A_ID чек пройдёт и с price_not_significant. Ветка `else` (price_not_significant) не покрыта ни одним сценарием. Где: smoke §2. Что: два вердикта-ветвы закрываются, но одна — de-факто. Почему риск мал: логика value-independent и дословна r6, обе ветвы исполнялись в log. Чинить: `check("verdict VOID", art1["verdict"] == "VOID_sanity_fail")` + опционально третий сценарий на price_not_significant. Серьёзность: правка (MINOR).
2. `smoke_b2_r7.py:352` — pool_fp STOP-гейт проверен текстовым grep'ом (`"pool_fp != EXPECTED_POOL_FP" in source`), а не exec с подменённым pool_fp (TZ §6.4 требует exec). Митигация: код гейта дословно r6 и проэкзаменирован боевым v6-прогоном (load_data прошёл, jacobians-стадия началась). Чинить: фейковый pool-файл с чужим pool_fp + `mod.main()` (PHASE=j1) → SystemExit до load_models (паттерн уже есть в §6b/6c). Серьёзность: правка (MINOR).

**NOTE:**
1. j1-missing в j2 → `fail()` = `STATUS: crash` + `[FAIL]`, а не [STOP]-статус (addendum §4 определяет только `stopped_sha_mismatch`); поведение разумно, naming-несоответствие. Косметика.
2. `fail()` печатает `NoneType: None` (traceback вне исключений) — косметика, наследие r6.
3. TZ §6.1 QR-допуск <1e-4 vs код/смок <1e-3 — дословно r6, не r7-регрессия.
4. Само-аудит: «38 чеков» (факт: 45); CJK-чек смока не включает сам smoke.py и self-audit (проверены отдельно — чистые).
5. Partial-чекпоинт после тайминг-стопа содержит J23 = {} (J23-цикл после основного) — согласуется с addendum §2.2 «накопленный store», оператору при r8 это надо знать.
6. Непроверено (NOTE, не дефект): поведение на реальном TPU (XLA `.cpu()`, TPU-тайминги), Kaggle-mount датасета v2 в j2 — не воспроизводимо локально.

## VERDICT: PASS

(нет MAJOR; 2 MINOR — покрытие смоков, не математика и не TZ-отклонение ядра)

B2_R7_CODE_REVIEW_DONE

## Post-review (исполнитель, 2026-12-04)

MINOR-замечания применены ПОСЛЕ ревью (машина/математика/вердикт не тронуты):
- MINOR-1: смоки — VOID_sanity_fail ассертирован; pool_fp-гейт — exec-смок
  (tampered pool_fp → exit 0). 47/47 PASS, SMOKE_OK.
- MINOR-2: finished_at j2 в артефакте = финиш ПОСЛЕ метрик (ядро ~строки 776–783);
  j1: лог FINISHED_AT = после save (NOTE в коде + duration_note).
- MINOR-3: fail() — traceback только в except-контексте (строки 83–90).
Новые SHA (после фиксов): core 71eca2edc31cdb6eed3bf001dba436d05af30c9599aa1e71d3754d756f1e0ffc;
gen_r7.py d51c795bc196d0d24a5042ad8c0e3e46a5067052c8c31e95dba88a60a150d8e7;
smoke_b2_r7.py 2d71fa3839fe0fbdb7fde5d47e4fb1196e7eb179588d170bc3b7e7a62f0c9615;
j1/script.py 6383e91d1ccc6cd34eb224537d1dd8534a85e31ea620b321edca9b712200da97;
j2/script.py 79549cfdb478a60077bbfa045be5917b01ad1a609475b7b2d02a2d439077a6d5.
VERDICT: PASS (без изменений — фиксы не затрагивают reviewed-математику/машину).
