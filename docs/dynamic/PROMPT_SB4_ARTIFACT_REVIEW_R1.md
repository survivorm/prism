# Внешнее ревью артефакта `results/E16s/sb4_mlp.json` (E16s SB4)

Ты — внешний ревьюер (обязательный, до интерпретации и коммита). Ревью только
по ФАЙЛАМ на диске (чата/уведомления не считаются). НЕТ доступа к памяти
сессии — опирайся только на файлы.

## Вводные

ТЗ: `docs/TZ_E16S_SB4.md` (r4, post R3-A PASS; sha256 `009e4dd717435d97b2b2af7666f4f725fa3a094d80a09f9fe222c9a1093e196b`
— сверь). Критерии: §5 (метрики), §9 (правила меток, ДО данных), §3 (машина),
§4 (гейты). Скрипт: `experiments/e16/e16s_sb4_mlp.py`
(sha256 `0e35634dbb7da02b2af7616df84bd558e7c38602d2571bb45c4013aa35ca62a7` —
сверь; код r4: R3-B ревьюил r3-код `a7d285ab…`, r4-фиксы сделаны по его
замечаниям — проверь, что в r4-коде они реально есть, см. пункт 9). Лог: `logs/E16s/e16s_sb4_mlp_r1.log` (md5 — в config артефакта; сверь
с файлом). Self-check: `results/E16s/sb4_selfcheck_r1.json`. Калибровка E:
`results/E16s/sb4_e_calib.json`. SB3a-артефакт (для SSE_1):
`results/E16s/sb3a_layers.json`. Store: `/data/e16/e16v5_store.pt` (n=32,
d=1024, seed 0, hash `588d023e2911464e`; md5 store 8720e5d2...).

## Артефакт (ждёт заполнения — проверишь по факту)

Файл: `results/E16s/sb4_mlp.json`. Ожидаемая структура (ТЗ §6):
`{status, machine{subrevision, tz_sha, script_sha, seed, store, n, d, k, e,
lambda_rel, pool_rule, log, md5_log, selfcheck_ref}, config, gates{pin,
folds, consistency, budget, noise_real, noise}, l1{r2_loo, best_lam, ...},
l2{by_wd{0.0: {nl_effect, nl_se, nl_ci, by_fold}, 1e-2: {...}}, determinism,
g_noise, e_sensitivity, by_fold...}, labels{nl_significant, nl_effect_size,
nl_directional, mechanism_confirmed, sb3a_direction, verdict, scope},
deviations[], started_at, finished_at}`.

## Ключевые проверки (своими командами, не «на глаз»)

1. **Провенанс (числа только из артефакта/лога, не из прозы)**:
   - `machine.md5_log` = md5 файла `logs/E16s/e16s_sb4_mlp_r1.log`;
   - `machine.tz_sha` / `script_sha` = реальные sha;
   - `nl_effect` (pooled) = 1 − sum(SSE_L2,k)/sum(SSE_L1,k) из by_fold —
     пересчитай по пофолдовым SSE;
   - `nl_se` = sd(v_k)/√8, v_k = 1 − SSE_L2,k/SSE_L1,k — пересчитай;
   - `nl_ci` = [nl_effect ± 1.96·nl_se] (z-аппроксимация, n=8) — пересчитай;
   - SSE_1 из SB3a: `results/E16s/sb3a_layers.json` — per-fold sse_k,
     pooled SSE_1 = sum; сверь с l1 в артефакте (должно совпасть,
     один и тот же store/seed).
2. **Эффект-сиз гейт (ТЗ §5/§9, обязательный)**: `nl_significant` ИМЕТСЯ
   только при p < 0.05 И effect_size_ratio = nl_effect/0.015 ∈
   [0.05; 20]. Проверь обе части по числам артефакта. Если nl_significant —
   `nl_effect_size` обязателен.
3. **Правила меток (ТЗ §9)**:
   - `mechanism_confirmed = (nl_significant == true) AND (nl_directional == true)`;
   - `nl_directional` при nl_significant: знак nl_effect = знак SB3a
     readout (из sb3a_layers.json: readout_kl_share ≈ 0.14, hidden ≈ 0.81 —
     перенос скрытого представления, направление — «нелинейный слой НЕ лучше
     ridge», т.е. nl_effect ≤ 0 ожидаем при отсутствии нелинейности; если
     nl_effect > 0 — нелинейная коррекция реально снижает SSE);
   - `verdict` по матрице §9: significant + directional → NONLINEAR_EFFECT;
     significant + non-directional → NONLINEAR_SIGNAL_ONLY;
     not significant → NO_NONLINEAR_EFFECT (power: NL_EFFECT_DETECTABLE_IF_GE).
   - **Q-CLOSURE**: `scope` обязан содержать НАЗВАННЫЙ канал
     (MLP-коррекция на Q-предсказании F в store v5, seed 0, d=1024,
     8-fold) + null и позитивный контроль ЧИСЛАМИ.
4. **Гейты (ТЗ §4)**: все `gates` present; G-pin (r2_loo_syn ≈ 0.997),
   G-consistency (rel_diff < 1e-6), G-budget (t_est ≤ 5.0 h — из preflight
   в логе), G-noise-real (a=0.0995/b=0.0894 ≥ 0.03 — из self-check).
   Если гейт провален — status ≠ "ok" + deviations; проверь согласованность.
5. **Детерминизм**: `l2.determinism.rel_diff < 1e-6` (из by_fold rerun).
6. **Согласованность метки с числами**: если nl_significant=false —
   mechanism_confirmed обязателен false; verdict = NO_NONLINEAR_EFFECT;
   `scope` содержит power-оценку (порог обнаружения). Если nl_significant=true
   — mechanism_confirmed может быть true только при directional.
7. **Не-халтурка**: `deviations[]` не скрывает проваленный гейт; `status`
   честен; числа в `by_fold` не «округлены» до совпадения с ожиданием.
8. **Trackio**: `.trackio` (gitignored) — проверь наличие ран
   `exp112_e16s_sb4_mlp_r1_analyze` с финальной точкой (status/finished_at);
   crash → status=crash + заглушка-артефакт. (Trackio — query-слой, не
   источник чисел; но отсутствие финальной точки = незавершённость.)
9. **R3-B-фиксы в r4-коде** (R3-B ревьюил r3-код; r4-фиксы — мои, по его
   MAJOR/MINOR): сверь с `docs/dynamic/SB4_TZ_REVIEW_R3B.md`:
   - MAJOR 1: `--self-check` в одиночку → rc=0 при успехе, `tr.finish({"status": "ok"})`,
     отдельное trackio-имя `_selfcheck` (не дубль с analyze);
   - MAJOR 2: preflight замеряет `t_1e` на реальных данных (машинный путь fit_g),
     `t_est = 60·8·2·t_1e + 120 + 660`, STOP при > 5.0 h;
   - MINOR: G-noise-real профал → return 2 + частичная публикация (invalid);
     имена стадий L2_wd0/L2_wd1e2; crash-stub; `torch.isin` (не intersect1d);
     `sse_loo_artifact_by_fold` в L1-артефакте.
   (Полный список — в `docs/TZ_E16S_SB4.md` §11, r3 → r4.)

## ВЕРДИКТ

- **PASS** — все пункты держатся, метки согласованы с числами и ТЗ,
  провенанс цел, Q-CLOSURE закрыт.
- **REVISE** — конкретные исправимые проблемы (MAJOR/MINOR списком).
- **FAIL** — метка противоречит числам, провенанс сломан, гейт скрыт,
  механизм подтверждён без effect-size/направленности.

Формат: `VERDICT: PASS|REVISE|FAIL`, затем MAJOR/MINOR списком (если есть)
с номерами и доказательством (команда + вывод), затем «Проверено» (что
пересчитано). В самом конце маркер: `SB4_ARTIFACT_REVIEW_R1_DONE`.

## Ограничения

- Только чтение + bash-подсчёт (python/awk для пересчёта). НЕ править файлы.
- НЕ запускать эксперимент.
- Если артефакт отсутствует или `status != "ok"` — это НЕ авто-FAIL:
  проверь, что status честен (invalid/interrupted/crash + deviations +
  частичная публикация) и что вопрос закрыт как UNANSWERABLE/NOT_RESOLVED
  с next_step (Q-CLOSURE). Метка может быть честной при провале.
