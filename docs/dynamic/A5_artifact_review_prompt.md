# Промт: артефакт-ревью STRAYED A5

Ты — внешний ревьюер. Задача: проверить артефакт STRAYED A5 (E-32r.2/3:
canonical HC3 + cluster-SE). Читай ТОЛЬКО перечисленные файлы (и exec python
для пересчёта). НЕ читай .trackio/, /data/, не запускай git log, не читай
другие эксперименты.

## Файлы
- Артефакт: results/exp32r_hc3_v2.json (проверяемый)
- TZ: docs/dynamic/TZ_STRAYED_A5.md
- Скрипт: experiments/e31_40/exp32r_hc3_v2.py
- Сводка: docs/dynamic/STRAYED_A5_RESULT.md
- Store: results/exp32r3_checkpoint.pt, results/exp32r3_layer_profile.json
- Ориентир r1: results/exp32r3_hc3_reanalysis.json

## Чек-лист (исполни, пересчитывая)
1. **Provenance**: sha256 checkpoint / r1 / скрипта в артефакте — сверь
   sha256sum; git_commit; started/finished.
2. **Repro vs r1**: для ВСЕХ 6 слоёв alpha, alpha_se_hc3, alpha_p_hc3,
   alpha_se_buggy — сверь с results/exp32r3_hc3_reanalysis.json (max_rel_err
   в артефакте = 0.0 — подтверди). Критично: canonical HC3 (W=I) обязан
   совпасть с r1.
3. **Cluster-SE (независимый пересчёт)**: возьми results/exp32r3_checkpoint.pt,
   для L6, L18, L23 (и ещё один на выбор) пересчитай ВРУЧНУЮ:
   X=[1,x] по sorted-докам, beta=(XᵀX)⁻¹Xᵀy, u=y−Xβ, S_g=Σ_{i∈g}x_i u_i
   (группа=документ), Meat=Σ_g S_g S_gᵀ, V=(XᵀX)⁻¹[(G/(G−1))Meat](XᵀX)⁻¹,
   se=sqrt(V[1,1]), p=2·t.sf(|beta[1]/se|, G−1). Сравни с артефактом (1e-9).
   Проверь cluster>=hc3 на всех 6 слоях.
4. **Buggy-SE (независимый пересчёт)**: se_j=sqrt(diag(XᵀX⁻¹)_jj·Σu²/(1−h)²)
   для L6 — сравни с артефактом (и с published alpha_se в layer_profile).
5. **Вердикты**: B_old/B_hc3/B_cluster — сверь с p-значениями (p<0.05).
   old_verdict_status = "WITHDRAWN in revision v2" присутствует.
   n_B_sig: old=0/6, hc3=5/6, cluster=4/6 — подтверди.
   L23: hc3 значим (p=0.0129) но cluster НЕ значим (p=0.0806) — проверь оба p.
6. **A/B/C**: A и C неизменны (gauge / no_separate_modality); B меняется по SE.
   ABC_old / ABC_new / ABC_cluster присутствуют.
7. **rule в словах и формулах**: se_old/se_new_hc3/se_cluster/decision_rule
   описаны; perm_p="removed".
8. **self_test.ok = true**; cluster_ge_hc3, hc3_W1_matches_r1_formula,
   wls_weighted_differs_from_ols, hc3_wls1_eq_manual_w1 — все true.
9. **JSON строгий**: без NaN/Inf (json.load strict), все числовые поля finite.
10. **Сводка == артефакту**: таблица, verdict, provenance совпадают;
    A5_DONE — последняя строка.
11. **n/G**: n=1004, G=32 на всех слоях; n_positions_per_doc min/max.

## Формат
КОМПАКТНО: файл с чек-листом (PASS/ISSUE/NIT по пункту), чат 5-10 строк.
Вердикт PASS/REVISE/FAIL. Финальный маркер A5_ARTIFACT_REVIEW_DONE — в конце
вывода И последней строке файла. Лимит 12 минут.

Файл-результат: docs/dynamic/A5_artifact_review.md
