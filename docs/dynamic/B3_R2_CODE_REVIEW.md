# Код-ревью: B3 r2 split-run (ядро + gen_r2 + смоки)

Дата: 2026-12-04. Ревьюер: внешний (чистый прогон). Канон: TZ_KAGGLE_B3.md v1.1 + TZ_KAGGLE_B3_r2_addendum.md r2.1. Референс r1: `git show 437aebc`.

## SHA256 (все совпадают с промптом)

| Файл | sha256 |
|---|---|
| kaggle_kernel/kernel-exp8-svd-tpu/exp8_svd.py | c0c3d2d506c7b34d1ff0a02780999611d870b0a30e8c7c15852a0fabbd2875de |
| kaggle_kernel/gen_r2.py | 4a9b3ab97e490655c48839644b33fa38e83208695d3bad77fcbb29453950c653 |
| kaggle_kernel/kernel-b3-r2-s1/script.py | fb2b00c4a7f57dd5cd75184a10397c397a8336a3daddc6d8b8f61b7637d4bd24 |
| kaggle_kernel/kernel-b3-r2-s2/script.py | 586e653a63e1d80073e172d9e5069df31681bf82f2ff06ab6798e1265bc7d3a7 |
| kaggle_kernel/kernel-b3-r2-s1/kernel-metadata.json | e459156b1ffe27b92ed16256c77a774d77d02ecfe57a0759d30792eb66febf5d |
| kaggle_kernel/kernel-b3-r2-s2/kernel-metadata.json | 445322fc1ed870998263bf808181b13dada7683470ca189e0802ec834a9b1516 |
| kaggle_kernel/smoke_b3_r2.py | 6fd17bf685bc7d2a3eee81f48d5a6b20e7accc8b6efa585071ae3dc1100e55a7 |
| docs/dynamic/B3_R2_SELF_AUDIT.md | af57eec74c0706e88c4966779edc8a848ed6778005d88563fad76cfde41592de |

Доп. верификация: регенерация `gen_r2.py s1 unused_s1` / `gen_r2.py s2 0*64` → byte-в-byte совпадает с закоммиченными script.py и kernel-metadata.json (cmp, S1_MATCH/S2_MATCH/META1_MATCH/META2_MATCH); source_sha256 в генерации = c0c3d2d5… = sha256 текущего исходника.

## Чек-лист

**1. §1-нерушимость в коде — PASS.** eigh ascending + idx=arange(n−k, n) + 1/(λ+1e-12) + Gk=(vk·dinv)@vk.T (стр. 360–366); NCOMP={16..1024} (стр. 86); gap = weighted(1−cos), probs = softmax финальных логитов по 128 token, один раз на docpos, общие для слоёв (стр. 396–406); mask (n1>1e-6)&(n2>1e-6), пустой → 1.0+False (стр. 290–292); bootstrap B=2000 seed 0 unit=док (стр. 448–468); verdict: gap(1024)<gap(k)−0.05 для ВСЕХ k И CI не пересекаются, ≥3/5/≤1/2 → 4 исхода, sanity gap(1024)<0.1 → VOID (стр. 471–495). Diff r1→r2: bootstrap/verdict/mask/cosine — context-строки без изменений; единственный изменённый математический блок — ассоциация gap_truncated (J@Eᵀ@E → J@(EᵀE), см. 8).

**2. Константы — PASS.** Блок SMALL..DT (стр. 85–94) побайтово r1 (sed+diff: CONSTANTS_IDENTICAL); LAYERS=[0,6,12,18,22], NCOMP, POSM=[0,1,2,3], DOMAINS=['wiki','math','code','chat'], DOCS_PER_DOMAIN=2, S=128, EXPECTED_POOL_FP, B_BOOT=2000, SEED=0, THRESH=1e-6 — все на месте, EXPECTED_POOL_FP в diff — context (не тронут).

**3. PHASE-срезы — PASS.** s1: `data["DOCPOS"][:16]` (стр. 561); s2: `data["DOCPOS"][16:]` (стр. 614). DOCPOS строится DOMAINS×docs×POSM → первые 16 = wiki+math, последние 16 = code+chat (addendum §2). run_metrics вызывается только в s2-ветке (стр. 633); S1_OUT сохраняется только в s1 (стр. 585), s2 пишет только S2_OUT (стр. 626) — exec-ветки проверены, не «глазами». NOTE: s1-ветка main() целиком не exec-тестится смоками (покрывается фрагментами: j_stage_s/чекпоинт/roundtrip — smoke §3/§4).

**4. E_prov — PASS.** embedding_safetensors_sha (стр. 297–322, донор из B2 r7: HF-кэш, weight_map → embed_tokens, sha256 по файлам); вычисляется в конце gramian_eigh_stage после load_model (стр. 371, вызовы 566/606 — обе фазы). s2-гейт (стр. 608): `E_prov != s1_store["E_prov"]` → FINISHED_AT + STATUS: stopped_e_prov_mismatch + [STOP] + sys.exit(0) — чистый STOP ДО j_stage_s, не fail/assert. NOTE: если HF-кэша нет → None (None==None пройдёт); если embed-файлы не найдены → files=[] (пустое==пустое пройдёт); на Kaggle с HF_HOME файлы есть — риск низкий.

**5. Чекпоинт (обе фазы) — PASS.** j_stage_s: после КАЖДОГО (docpos) — `store = {"J": J, "probs": probs}; store.update(extra_store); _atomic_save` (стр. 408–412); _atomic_save = tmp + os.replace (стр. 332–337, атомарно); extra_store = E_prov/pool_fp/u128_meta («тот же контингент», addendum §2); J = .float().cpu() (стр. 402–405), probs = .float().cpu() (стр. 406) — fp32 CPU. s1 → S1_PARTIAL, s2 → S2_PARTIAL (стр. 560–562, 613–615).

**6. Тайминг-гейт (обе фазы) — PASS (1 NOTE).** `i == 3` одноразовый (стр. 413); t0 — начало j_stage_s (стр. 377): elapsed от jacobians-старта, без load/gramian; per_docpos = elapsed/4; predicted = per_docpos×16; > 6600 (TIMING_GATE_S=6600.0, 1ч50м, стр. 103) → [STOP] + FINISHED_AT + STATUS: stopped_timing + sys.exit(0) (стр. 415–421). Чекпоинт i==3 пишется ДО гейта (блок 408–412 предшествует 413) — на момент exit файл с 4 docpos на диске (см. smoke §4: ckpt = 4 docpos × 5 слоёв + статичные). Старый 8ч-стоп r1 УДАЛЁН: grep 3600/8ч — пусто, diff показывает удаление блока r1 — guard один. NOTE (косметика): порядок строк лога — FINISHED_AT до STATUS (addendum перечисляет STATUS → FINISHED_AT); все маркеры на месте, функционально нейтрально.

**7. Финал s1 / загрузка s2 — PASS.** s1 → RES/b3_J_s1.pt = /kaggle/working/results/b3_J_s1.pt (стр. 104); контингент {J, probs, E_prov, pool_fp, u128_meta, timing, phase_meta со script_sha256_self + source_sha256 + transformers_version} (стр. 576–584). s2: S1_DS = /kaggle/input/datasets/voroninmichael/prism-b3-s1out/b3_J_s1.pt + legacy fallback /kaggle/input/prism-b3-s1out (стр. 119–124). Порядок: load_data(pool_fp-гейт, стр. 556) → isfile (595) → sha-гейт (597: mismatch → FINISHED_AT + STATUS: stopped_sha_mismatch + [STOP] + exit(0), не assert) → torch.load(map_location='cpu', weights_only=False) (603) → load_model (605) → gramian (606) → E_prov-гейт (608) → j_stage_s (614) — оба гейта ДО J-расчёта, точно по impl-порядку addendum.

**8. Метрики (s2, CPU) — PASS.** torch.set_num_threads(METRIC_THREADS=4) (стр. 102, 432); store = {**s1_store["J"], **Jb} + probs (стр. 630–631) — 32 docpos; G/Gk пересчитаны в s2 на CPU (стр. 606). Ассоциация: (J@Eᵀ)@E = J@(Eᵀ@E) — точная ассоциативность умножения; в fp32 — ULP-разница порядка ~1e-7 (задокументировано: docstring стр. 283–288, addendum §2). E в метриках не нужен: сигнатура run_metrics без E (стр. 427), J_target = J@G@G_k (стр. 289) — J_target от E не зависит (G/Gk — предвычислены из E в gramian_eigh_stage). bootstrap/sanity/verdict — дословно r1 (diff: context-строки).

**9. Артефакт — PASS (1 MINOR, см. сводку).** machine_subrevision "r2" (стр. 506); split_run {s1, s2} (стр. 532–551); started_at = s1_meta["started_at"] (СТАРТ s1, из s1.pt, стр. 526); finished_at = s2_meta["finished_at"] (стр. 527); duration_s = round(s1+s2, 1) + duration_note «queue-время НЕ входит» (стр. 528–529); script_sha: script_sha256_self = sha256 /kaggle/src/script.py в рантайме (стр. 325–330) + source_sha256 = инжект gen (стр. 101); sha s1.pt = EXPECTED_S1_SHA (константа, равна SHA_S1 оператора — sha-гейт её верифицирует, стр. 541); sha s2.pt = self-calc (стр. 627, 548); pool_sha256 = sha256_file(POOL) — s2 считает сам из mounted (стр. 531); u128_sha256 = s1_u128_meta.get("source_sha256") — из s1.pt (стр. 523); E_prov в params (стр. 525); json.dump allow_nan=False (стр. 638); скаляры — float()/.tolist()/round (mean стр. 456, ci стр. 468); лог-маркеры STARTED_AT/STAGE/FINISHED_AT/STATUS + [OK]/[FAIL]/[STOP] — все на месте. MINOR: в params нет transformers version (TZ §5 его перечисляет); r2 кладёт его только в phase_meta (s1.pt/s2.pt), не в артефакт — предсуществующий с r1 (r1 тоже не имел).

**10. gen_r2.py — PASS.** 3 плейсхолдера, count != 1 → sys.exit с сообщением (стр. 38–41, не тихий skip); SOURCE_SHA256 = sha256 r2-исходника, посчитан ДО подстановки (стр. 42, 44–46); metadata: id = voroninmichael/prism-b3-s1 / prism-b3-s2 (стр. 55), dataset_sources: s1 = [prism-b2-pool], s2 = [prism-b2-pool, prism-b3-s1out] — ОБОИХ (стр. 49–50); валидация expected_sha: 64 hex, или (s1, "unused_s1") (стр. 33–35). Регенерация byte-в-byte совпадает с закоммиченными (см. шапку).

**11. Смоки — PASS.** Запущено: `SMOKE_OK`, 33 чека, RC=0. run_metrics — вызов из СГЕНЕРИРОВАННОГО s2-скрипта через importlib (smoke стр. 84–86, `spec_from_file_location("b3r2_s2", .../d_s2/script.py)`). 4 сценария реально дают 4 разных verdict'а: A full_rank_needed (5/5), B full_rank_not_needed (0/5, gap(1024)<0.01), C layer_dependent (2/5), D VOID_sanity_fail (gap(1024)=1.0). Bootstrap-детерминизм: 2 запуска A → sweep+sanity идентичны. Ключи артефакта (TZ §5), machine_subrevision=r2, split_run sha-поля, duration=5400+5460. torch save/load roundtrip (J/probs/E_prov) + sha. Чекпоинт: exec j_stage_s с фейковыми моделями + time-патч (+500с/вызов → predicted 18000с > 6600с → SystemExit code 0; ckpt = 4 docpos × 5 слоёв + E_prov/pool_fp). CJK на сгенерированных + исходнике + gen. Бонус (addendum §4): designed-сценарии guard'ов реального main() s2 — sha-mismatch (exit 0), s1 missing (exit 0), E_prov-mismatch (exit 0).

**12. Само-аудит исполнителя — PASS (выборочно).** Проверено 3 пункта по факту кода: (a) п.2 — timing-gate i==3 стр. 413 ПОСЛЕ чекпоинта стр. 408 ✓; (b) п.3 — единственный потребитель gap_truncated = run_metrics (стр. 442) ✓; (c) п.10 — machine_subrevision стр. 506, split_run 532–551, pool-ша стр. 531, u128-ша стр. 523, started_at = старт s1 ✓. NOTE: две строковые неточности в самом аудите — п.6 «E_prov-гейт — строка 601» (факт: 608; п.2 того же документа говорит 608 — верно), п.4 «артефакт (строка 629)» (факт: json.dump стр. 638). Факты не искажены.

**13. CJK-гейт — PASS.** `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"` по exp8_svd.py, gen_r2.py, script.py (s1 и s2), smoke_b3_r2.py, B3_R2_SELF_AUDIT.md — 0 строк во всех 6 файлах.

**14. Мёртвый код/«мелочи» — PASS (2 NOTE).** Placeholder-константы PHASE/EXPECTED_S1_SHA/SOURCE_SHA256 (стр. 99–101) — осмысленны (механика gen, addendum §2); дублей констант нет (S1_DS/_DS3 — отдельный slug prism-b3-s1out, не дубль DS_SLUG); все параметры run_metrics используются; assert'ы — конфиг/данные (n_S==24 and D==1024, len(U128_IDS)==128, len(DOCPOS)==32, len(ids)==S) — те же что r1, осмысленны. NOTE: S1_DS/_DS3/DS_OWNER_3 вычисляются на module-level и не используются в s1-ветке (одни исходники на две фазы — осознанно); G/Gk в s1-ветке вычисляются, но в s1 не потребляются (gramian-стадия обязательна addendum §2 — E_prov считается внутри неё).

## Дифф r1→r2: изменённые блоки

| Блок | Стр. (r2) | Оценка |
|---|---|---|
| Docstring: TZ v1.1+r2, машина, схема split-run | 1–31 | механика (доки) |
| IS_KAGGLE: local-CPU режим (импорт без pip/XLA) | 38–58 | механика (смоки) |
| Константы r2: PHASE/EXPECTED_S1_SHA/SOURCE_SHA256/METRIC_THREADS/TIMING_GATE_S/S1_OUT/S2_OUT/*_PARTIAL | 98–107 | механика (split) |
| DS_OWNER_3/DS_SLUG_3/_DS3/S1_DS (датасет prism-b3-s1out + legacy) | 118–124 | механика (load s1.pt) |
| load_data() — модульный код r1 → функция, gate-логика без изменений | 133–148 | механика (факторизация) |
| gap_truncated: (J@Eᵀ)@E → J@(EᵀE)=J@G | 283–295 | **математика (задокументированное отклонение, addendum §2): ассоциация точна, fp32 ULP ~1e-7; всё остальное (mask/cosine/w/1.0+False) — побайтово r1** |
| embedding_safetensors_sha (E_prov) | 297–322 | механика (provenance) |
| script_sha256_self / _atomic_save / load_model (→D, assert D==1024) / gramian_eigh_stage (Gk остаётся CPU, E_prov) | 325–370 | механика (save/checkpoint/CPU) |
| j_stage_s: pairs-аргумент, J/probs → CPU, чекпоинт после каждого docpos, timing-гейт i==3 (замена 8ч-стопа), STAGE per-docpos | 372–425 | механика (split/checkpoint/timing) |
| run_metrics: вынесен из main, torch.set_num_threads(4), sweep/bootstrap/verdict/artifact — bootstrap и verdict дословно r1 | 427–552 | механика (metrics-CPU); math-часть r1 |
| artifact: machine_subrevision r1→r2, params +metrics_device/+E_prov/+u128-из-s1.pt, provenance: started_at=старт s1, finished_at=финиш s2, duration=sum+note, split_run {s1,s2} | 503–551 | механика (артефакт r2) |
| main(): PHASE s1 (J DOCPOS[:16] + save b3_J_s1.pt) / s2 (sha-гейт → load → load_model → gramian → E_prov-гейт → J DOCPOS[16:] → save b3_J_s2.pt → метрики) / else fail | 554–641 | механика (split/save/load/gates) |

Математика §1 (eigh/idx/λ+1e-12/mask/probs/bootstrap/verdict/sanity) — НЕ тронута (diff: context-строки); единственное изменение формулы — ассоциация, задокументирована в 3 местах (docstring, addendum §2, само-аудит п.10).

## Сводка

**MAJOR:** нет.

**MINOR (1):**
1. Артефакт: `params` не несёт transformers version (TZ §5 его перечисляет; r2 кладёт только в phase_meta s1.pt/s2.pt). Предсуществующее с r1 (r1 аналогичен); правка — одна строка: `"transformers_version": s2_meta["transformers_version"]` в params (и/или в split_run). Где: exp8_svd.py, run_metrics, params. Чинить: добавить поле до первого пуша (не блокирует — данные есть в .pt).

**NOTE (5):**
1. Timing-STOP: порядок строк лога FINISHED_AT → STATUS (addendum перечисляет STATUS → FINISHED_AT); косметика, все маркеры и exit(0)-после-чекпоинта на месте (exp8_svd.py стр. 415–421).
2. E_prov-гейт: деградация при пустом HF-кэше — None==None и []==[] проходят гейт (exp8_svd.py стр. 303, 322, 608); на Kaggle с HF_HOME файлы существуют, риск низкий; усилить можно бросом при E_prov is None / files пуст.
3. `V = int(mS.config.vocab_size)` (r2, стр. 631) против `int(E.shape[0])` (r1): локально не проверено (нет TPU/модели, smoke не доходит до этой строки); если config композитный (text_config) — AttributeError → STATUS: crash (не молча). Риск мал (B2-ядра работали с config), но отметить.
4. Само-аудит: две строковые неточности (601→608, 629→638) — факты верны.
5. Мёртвые в s1-ветке: S1_DS/_DS3 (module-level, с2-only), G/Gk в s1 (стадия обязательна addendum — ради E_prov); `ok` из gap_truncated не используется — как в r1.

## VERDICT

VERDICT: PASS

B3_R2_CODE_REVIEW_DONE

## Post-review (исполнитель, 2026-12-04)

MINOR/NOTE-замечания применены ПОСЛЕ ревью (машина/математика/вердикт не тронуты):
- MINOR-1: params.transformers_version добавлен (exp8_svd.py строка 525).
- NOTE-2: E_prov-гейт усилен — None/пустые files → fail ДО J (строка 371,
  gramian_eigh_stage, обе фазы); exec-смок 6d.
- NOTE-3: V — robust-getter с fallback на _lm_module(mS).config.vocab_size
  (строка 637); exec-смок 6e.
- NOTE-1: порядок FINISHED_AT/STATUS оставлен (все маркеры на месте).
Смоки: 38/38 PASS, SMOKE_OK.
Новые SHA (после фиксов): core 622cd789feaae7a1bf8f45dfa4d517c5b62b56b37cff5b17c04515f4c5d640c0;
gen_r2.py 4977503c098ecee67e7c9a2e11dce18a944e91ef9337817f21b08b2a34ea2601;
smoke_b3_r2.py 34fb41c82847d9af396355807b6adcd018a65f7e184e69704a4129877cce6a02;
s1/script.py 8031b09753051512d902d06515ba7270c041179fc0fb49a5b6d7d14aacebec3d;
s2/script.py 1463b0029f51ff55c048f9cd7222b0eb30eeb2d5c92aa3f967ee31fd57512ab3;
B3_R2_SELF_AUDIT.md c529254a7b3d4a820cff1d276f63da992011696a32bf40fb3e4c6e632c715396.
VERDICT: PASS (без изменений — фиксы не затрагивают reviewed-математику/машину).
