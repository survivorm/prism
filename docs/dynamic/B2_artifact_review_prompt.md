# АРТЕФАКТ-РЕВЬЮ STRAYED B2 (E-3: identity-скоуп, снятие «learned W ≠ R»)

Роль: внешний ревьюер артефактов (prism-reviewer). Проверять АКТУАЛЬНЫЕ файлы
на диске (sha256 — пересчитать и сверить). Итог — файл
`docs/dynamic/B2_artifact_review.md` с VERDICT (PASS/REVISE/FAIL) и финальным
маркером `B2_REVIEW_DONE` в конце вывода И файла.

## Контекст
TZ: `docs/dynamic/TZ_STRAYED_B2.md` (v1.1 — TZ-ревью PASS + MINOR-1/2 +
NIT-1 применены). Runbook: `docs/dynamic/STRAYED_RUNBOOK.md`, задача B2 (№21).
B2 = док-артефакт + reanalysis (disk-only): фиксация скоупа E-3
(identity-режим), снятие «learned W ≠ R», random_orthogonal рядом с N1/N2,
кросс-модельная часть — not_done (spec в сводке).

## Проверяемые файлы
1. `experiments/_audit_checks/b2_e3_scope_identity.py` (скрипт)
2. `results/e3_scope_identity.json` (артефакт)
3. `docs/dynamic/STRAYED_B2_RESULT.md` (сводка, маркер B2_DONE)
4. источники: `results/exp3_ablation.json` (sha обязан = `7f740bb0006e887a1661587b9952d910d375e4fde16984356278d0232863ec06`),
   `results/_audit_checks/null_registry.json`, `prism/bridge.py`,
   `experiments/e01_10/exp3_ablation.py`, `docs/strayed_experiments.md`
   (карточки E-3 ~390, E-11b/c ~755), `docs/ref-exp.md` (386–405, 3032),
   `docs/paper.md` (439–441).

## Чек-лист
1. **Скоуп**: 24 пары l→l (все identity), params (0.8B, N=4, K=32) — сверить
   exec с exp3_ablation.json; `scope = identity_regime` в артефакте.
2. **Числа плеч (assert-сверка с exec)**:
   - with_correction: L0 = −5.497e-09 (max abs 9.34e-08), медиана ≈ 5.84e-09;
   - without_correction: L0 = 0.6225, range 0.533–0.841, медиана ≈ 0.717;
   - random_orthogonal: L0 = 1.0006, mean ± std = 1.0017±0.0072,
     медиана ≈ 1.0002, range 0.9883–1.0151.
   Сверить каждое поле артефакта (per_layer + агрегаты) с exec.
3. **random_orthogonal = нуль**: `gap_1p0_is_null = true`; null_ref =
   [N1_matrix_cosine_floor_F, N2_pair_vector_cosine_floor]; null_values
   (N1: 0.00764/0.00580/0.00544; N2: 0.03125 = 1/√1024); e11c_ref
   дословно из карточки; self_test: 50 дро cos(J·Rᵀ,J) — mean ≈ 0 (|mean| <
   10·sd_теор), std ≈ 1/√(K·D) (K=32, D=1024 → 0.00552) в пределах 2·sd_теор;
   identity-цепочка J·P: err < 1e-6 (P = G·pinv(G) = I при полном ранге).
4. **Снятие «learned W ≠ R»**: `learned_W_claim = false`; reason — нет
   параметра W в jacobian_gap (сверить с prism/bridge.py); режим =
   cos(J·Rᵀ,J) (сверить с exp3_ablation.py:73–100: J_rand = J@R.T,
   _weighted_cosine_loss); «только E-16» — согласуется с карточкой E-3 (а).
5. **Кросс-модельная часть**: `cross_model = not_done`; сводка содержит
   spec для Kaggle (что мерить, что нужно — 4B cross-model Якобианы,
   прецедент A2, очередь B2→B3→B6→K1).
6. **Threshold-несогласованность**: `threshold_mismatch = true`; detail
   (0.0 vs 1e-6) — сверить grep'ом prism/bridge.py:18 и
   exp3_ablation.py:36/76; `active_on_current_data = null` (None в JSON) +
   note «вероятно неактивно, замера нет» (MINOR-2 TZ v1.1 — не факт).
7. **Строки для заказчика (§4 TZ v1.1, 8 строк)**: проверить grep'ом, что
   каждая существует и содержит заявленное:
   - ref-exp:402 (вывод 2 learned W≠R);
   - ref-exp:403 (вывод 3 «learned W убирает rotation»);
   - ref-exp:390 (цель «отличить learned W»);
   - paper:440–441 (нуль 1.002±0.007, три режима);
   - ref-exp:401 (числа СТАРОЙ версии: «0.700 (L0; 0.533–0.861)»);
   - ref-exp:3032 (реестр: «−1.4×10⁻⁸ / 0.700 / 1.02±0.01»);
   - paper:439 («0.533–0.861»);
   - ref-exp:386 (не менять).
   Числовая сверка (MINOR-1 TZ v1.1): git show 5256a4c:results/exp3_ablation.json
   (старая: L0 = −1.45e-08/0.6998/1.0213, range 0.5332–0.8612) vs HEAD
   (−5.5e-09/0.6225/1.0006, range 0.533–0.841).
8. **Канон не тронут**: git status/diff по paper/ref-exp/strayed_experiments/
   strayed_TZ — пусто.
9. **Провенанс**: sha256 exp3_ablation + null_registry = фактические;
   script_sha256 = файл на диске; git_commit; started/finished.
10. **Скрипт**: assert-ы соответствуют фактам; dump_json_atomic; self-test;
    маркер B2_DONE в stdout и последней строке сводки; CJK-гейт по файлам.
11. **Сводка**: B2_DONE; spot-check 5 чисел сводка = артефакту; git diff
    --numstat в конце (runbook п.10).

## Формат ответа
`docs/dynamic/B2_artifact_review.md`: заголовок, VERDICT, чек-лист с ✓/✗ и
exec-числами, замечания (MAJOR/MINOR/NIT), финальный маркер `B2_REVIEW_DONE`.

ПРАВИЛА: только чтение + exec-проверки (без мутаций); все числа — из файлов;
сомнение → зафиксировать в замечаниях.
