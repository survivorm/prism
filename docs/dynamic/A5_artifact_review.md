# Артефакт-ревью STRAYED A5 (machine `hc3_sandwich` v2)

Объект: `results/exp32r_hc3_v2.json`. Входы: TZ `TZ_STRAYED_A5.md`, скрипт `experiments/e31_40/exp32r_hc3_v2.py`, сводка `docs/dynamic/STRAYED_A5_RESULT.md`, r1 `results/exp32r3_hc3_reanalysis.json`, `results/exp32r3_checkpoint.pt`, `results/exp32r3_layer_profile.json`.
Пересчёт: свой независимый exec (sorted-доки из checkpoint, X=[1,x], beta=(XᵀX)⁻¹Xᵀy, u=y−Xβ, S_g по документам, V=(XᵀX)⁻¹[(G/(G−1))Σ S_g S_gᵀ](XᵀX)⁻¹, p=2·t.sf).

## 1. Provenance — PASS
Где: `store.*_sha256`, `meta`. Что: sha256 checkpoint/r1/скрипта сверены `sha256sum`: 746b3544…8ddf / ec954427…8ec3 / bbb7927f…e436 — все 3 совпадают. `git_commit=06ef586` = HEAD (rev-parse). `started_at=finished_at=2026-11-29T05:39:34+0300`, duration 0.04 s — правдоподобно для disk-only пересчёта (не пересчёт модели).

## 2. Repro vs r1 — PASS
Все 24 записи `reproduction_of_r1.per_field` (6 слоёв × alpha/alpha_se_hc3/alpha_p_hc3/alpha_se_buggy): `mine == store_r1 == значение в файле r1` побайто, `rel_err` везде ровно 0.0; заявленное `max_rel_err=0.0` подтверждено. Критично: canonical HC3 (W=I) воспроизводит r1 — да (р1==mine==art побайто на 24/24).

## 3. Cluster-SE (независимый пересчёт) — PASS
L6, L12, L18, L23 пересчитаны вручную из checkpoint: `se_cluster` совпадает с артефактом на rel ≤ 1.3e-14 (лимит 1e-9); `p_cluster` — на rel ≤ 1.2e-12 (t-CDF); `t_cluster` rel ≤ 1e-13; `alpha` rel ≤ 8.6e-14. Чувствительность `se_cluster_full` (фактор G/(G−2)=32/30) пересчитана, rel ≤ 1.3e-14. `cluster_se >= hc3_se` на всех 6 слоях (по артефакту: 1.2116≥0.7668, 1.3301≥0.8394, 0.3751≥0.1513, 0.2356≥0.1164, 0.1009≥0.0542, 0.0013951≥0.0010119) — проверено.

## 4. Buggy-SE (независимый пересчёт) — PASS
L6: моя формула `se_j = sqrt(diag(XᵀX⁻¹)_jj · Σ u_i²/(1−h_i)²)` даёт j=1: 25.56145524243157 — ровно артефакт и r1 (rel 0). Published `alpha_se` в `layer_profile` (L6) = 25.56145524243166, rel 3.5e-13 к arтефакту — согласовано (r1 уже верифицировал store на rel ≤ 8.3e-13). Формула совпадает с TZ §2.

## 5. Вердикты — PASS
Пересчёт p из alpha/se артефакта (df=n−2=998, df=G−1=31, t-dist): p_old/p_hc3/p_cluster на всех 6 слоях совпадают с артефактом (6 знач. цифр); decision = p<0.05 — все 18 вердиктов согласованы. `n_B_sig`: old=0/6, hc3=5/6, cluster=4/6 — подтверждено. L23: p_hc3=0.01293421388609319 (<0.05, значим) и p_cluster=0.08062174062104042 (>0.05, НЕ значим) — оба p подтверждены пересчётом (t=−2.49003, df=998 / t=−1.80610, df=31). `old_verdict_status="WITHDRAWN in revision v2 (багованная SE)"` присутствует.

## 6. A/B/C — PASS
`ABC_old`/`ABC_new`/`ABC_cluster` присутствуют (18 записей). A="gauge_inherited (A)" и C="no_separate_modality (C not required)" идентичны во всех трёх блоках (не зависят от SE — как в TZ §1); B меняется только по SE (L23: hc3 accept, cluster reject).

## 7. rule в словах и формулах — PASS
`rule` содержит: model, se_old, se_new_hc3 (канон. взвешенный HC3, W=I→HC3 r1), se_cluster (S_g, G/(G−1), df=G−1, чувствительность G/(G−k), k=2), decision_rule ("two-sided p < 0.05 => (B) accepted"), alpha_level=0.05, `perm_p="removed (degenerate в r1)"`; perm_p-полей в слоях нет.

## 8. self_test — PASS
`self_test.ok=true`; `cluster_ge_hc3=true`, `hc3_W1_matches_r1_formula=true`, `wls_weighted_differs_from_ols=true`, `hc3_wls1_eq_manual_w1=true` (+ weighted_hc3_runs, synthetic_beta_recovered). NIT: `detail.G=30` — это G синтетики, не прод-G=32; не мешает, но не путать.

## 9. JSON строгий — PASS
Рекурсивный скан: 0 не-finite чисел; в сыром тексте нет токенов NaN/Infinity; `json.load` (strict) читает без ошибок.

## 10. Сводка == артефакту — PASS
Таблица (6 строк × n/G/alpha/3×SE/3×p/3×B) по клеткам совпадает с артефактом на заявленное число знаков; verdict (0/6, 5/6, 4/6, flips [6,12,18,22,23] / [6,12,18,22], summary-текст) и provenance (sha×3, commit, started/finished, 0.04s) совпадают. Последняя строка файла = `A5_DONE` (проверено `od`).

## 11. n/G — PASS
Все 6 слоёв (пересчёт из checkpoint): n=1004, G=32, n_positions_per_doc min=4/max=69; `cluster_factor`=32/31=1.032258064516129, `cluster_df`=31 — везде совпадает.

## Вердикт: PASS
Расхождений нет: пересчёт cluster/buggy SE сходит с артефактом на ≤1.3e-14, repro-vs-r1 побайто (24/24), вердикты и t/p согласованы, provenance/сводка/строгость JSON без замечаний. Серьёзных замечаний: 0; NIT: 1 (self_test.detail.G=30 — синтетика, не прод).

A5_ARTIFACT_REVIEW_DONE
