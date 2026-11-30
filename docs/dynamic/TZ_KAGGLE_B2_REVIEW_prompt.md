# TZ-ревью: TZ_KAGGLE_B2.md (E-3 cross-model Kaggle-ядро)

Ты — внешний ревьюер ТЗ. Проверяешь `docs/dynamic/TZ_KAGGLE_B2.md`. Результат — ФАЙЛ
`docs/dynamic/TZ_KAGGLE_B2_REVIEW.md` с `## VERDICT: PASS|REVISE|FAIL` и финальной строкой
`TZ_B2_REVIEW_DONE` (и в выводе, и в файле). Бюджет ≤ 25 bash-команд.

## Проверки (exec-доказательства)

1. **Формулы**: §1 corrected/raw — сверить с `prism/bridge.py` (порядок матриц:
   (J_L @ E_Lᵀ) @ E_S @ pinv(E_SᵀE_S); raw — без pinv). Random: J_L @ Rᵀ, R — D_L×D_L
   QR sign-lock seed 0 (сверить с `experiments/e01_10/exp3_ablation.py` random_orthogonal_matrix
   и F7). Gap = 1 − mean_k cos(...) — uniform-веса (B1-протокол: `results/e2_argmin_stability.json`
   params.metric).
2. **Модели/конфиги**: `Qwen/Qwen3.5-4B` — 32 слоя, D=2560, vocab 248320,
   Qwen3_5ForConditionalGeneration (config из ~/.cache/huggingface: text_config);
   0.8B — 24 слоя, D=1024. Слои-анкоры {0,6,8,12,16,18,24,30} ≤ 31; window {0,4,6,9,12,13,17,18,22} ≤ 23.
3. **Пары**: P1 (TZ: (0,2),(8,6),(16,12),(24,17),(30,22)) — сверить дословно с `docs/ref-exp.md`
   карточкой E-2 (minimum-колонка: small_2/small_6/small_12/small_17/small_22). P2 (TZ: (0,0),(6,4),
   (12,9),(18,13),(24,18),(30,22)) — с Params E-4 (0→0, 6→4, 12→9, 18→13, 24→18, 30→22).
   Уникальных пар: 5+6−1 ((30,22) общая) = 10 — сверить с TZ §4. 4B anchor-набор = {0,6,8,12,16,18,24,30}
   (все ≤31), 0.8B window = {0,2,4,6,9,12,13,17,18,22} (все ≤23) — сверить с TZ §4.

4. **Пул/dataset**: `exp27b_pool_ids_L23.pt` — структура (ids по доменам, S=128, 8 док/домен),
   pool_fp в файле = pool_fp в TZ; `U128` в jcache — 128 id; jcache L23 keys (domain, doc, pos),
   JR [128, 1024]; размер subset (8 док × 4 pos × 128 × 1024 × 4B) — реально ≤ ~20MB?
5. **Экономика**: оценка 4B J (256 токенов ≈ 100–150 с/док) — сверить с
   `kaggle_kernel/kernel-exp19-tpu/prism-exp19-destruction-tpu.log` (время baseline-сценария,
   сколько там 4B J-счётов); сетка 256 4B-J + 288 0.8B-J → 5–7.5 ч — реалистично?
   Kaggle-лимиты: 12 ч на kernel, TPU v5 — поместятся ли 4B+0.8B (bf16: 8GB+1.6GB + активации)?
6. **Механика**: перечисленные в TZ функции СУЩЕСТВУЮТ в `kaggle_kernel/kernel-exp19-tpu/exp19_destruction.py`
   (grep по именам). Prefix-pass один на (док,pos,модель) + full-pass hidden_states всех слоёв —
   совместимо ли с GDN-кэшами (linear_attention слои: state — функция только префикса? — проверить
   в `_clone_gdn_states_on_entry`/`_run_decoder_pass`).
7. **Вердикт-правило**: §1 — детерминировано ли (все пороги/условия конкретны; нет «по смыслу»);
   sanity-гейты (gap_id < 0.01, cross-check < 1e-3) — достижимы ли (0.8B self-corrected identity —
   сколько gap_id в identity-прогонах E-3/B1? — проверить по `results/e3_scope_identity.json` /
   `results/exp3_ablation.json`: corrected L0 ≈ -5e-9 — ОК; cross-check TPU vs CPU < 1e-3 rel —
   реалистично для bf16/fp16 моделей + float32 J?).
8. **Артефакт/провенанс**: поля §5 — против AGENTS (machine/machine_subrevision/script_sha256/
   started/finished/status; allow_nan=False; trackio не в ядре — JSON-лог с маркерами для
   backfill). `log_md5` — как ядро может вычислить md5 СВОЕГО stdout? (проблемное поле —
   оценить, корректно ли в TZ).
9. **CJK-гейт** на самом TZ-файле (должен быть чистый; это русская типографика, не CJK —
   проверить, что нет иероглифов).
10. **Сопровождение**: dataset `voroninmichael/prism-b2-pool` — новый; push-механика
    (`kaggle datasets create` — есть ли в репо прецедент: поиск git log / скриптов).

## Формат
`## Проверки` (нумерованный PASS/FAIL + exec-вывод), `## MAJOR`, `## MINOR`, `## NIT`,
`## NOTES`, `## VERDICT: PASS|REVISE|FAIL`, финальная строка `TZ_B2_REVIEW_DONE`.
PASS = 0 MAJOR. Только чтение + exec.
