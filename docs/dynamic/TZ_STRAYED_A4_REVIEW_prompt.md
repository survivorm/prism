# TZ-ревью: STRAYED A4

Ты — внешний ревьюер ТЗ (prism, /home/survivor/work/prism). Эксперимент
STRAYED A4: disk-only реанализ кэша exp27b — пересчёт PR_modes/PR_abs
(|Δoff²|-веса) + срезы all/sentinel + сравнение ρ_gf с нулём N3. Лимит —
12 минут.

## Читаешь (только эти файлы)
1. docs/dynamic/TZ_STRAYED_A4.md — проверяемое ТЗ.
2. docs/dynamic/STRAYED_RUNBOOK.md — ТОЛЬКО §A4 (заказ).
3. docs/ref-exp.md — ТОЛЬКО «### E-30» и «### E-30b».
4. results/exp30_mode_decomposition.json — только: params, layers[L].PR_modes,
   layers[L].rho_gf_r["128"], sentinel_* поля, meta.
5. results/_audit_checks/null_registry.json — только N3_rho_gf_operator_random_J.
6. experiments/e21_30/exp30_mode_decomposition.py — формулы (decompose_batched,
   per_sample_stats, PR, sentinel, full spectrum).
7. experiments/e31_40/exp34_p1_coupling.py — только SENTINEL_SUM, make_Qs,
   null_rho_batched, batched_layer (подписи).
8. docs/AGENTS.md — не читай, правила знает заказчик.

НЕ читать: .trackio, git log, /data, /tmp, docs/dynamic/*REVIEW*.md, другие
results/*.

## Чек-лист
1. **Целостность vs runbook §A4**: все шаги runbook на месте (PR на
   w_r = |Δoff²|/Σ|Δoff²|; сравнение с PR_modes; ρ_gf отдельно all/sentinel
   (маска P128_RAW); сравнение ρ_gf/ρ_null с N3 (0.0201/0.0322)); приёмка
   runbook (меняет ли PR_abs вердикт «топ-моды» L22 = 4.6 и какой срез
   использован) отражена в TZ (гейты/формат/приёмка).
2. **Определения**: PR_abs = 1/Σw_abs² (w_abs = |Δ|/Σ|Δ|) — согласуется с
   PR_modes E-30 (w = Δ/off²(K), PR = (Σw)²/Σw²); guard Σ|Δ| < 1e-30 → inf
   (как в E-30); Δ consecutive (Δ(1) = off²(1)) — как в E-30 (d_full[:,0] =
   off2f[:,0]).
3. **Срезы**: all (4096) / nonsent (sum(P128_RAW) ≥ 0.5) / sent (< 0.5) —
   конвенция совпадает с E-30 (sentinel = sum < 0.5, mask = ~sentinel);
   агрегация: all = per_sample_stats E-30 дословно (G1-воспроизведение);
   nonsent/sent = per-(dom,si) медиана по имеющимся позициям + блоки с 0
   позиций пропускаются — корректно (нет смещения от пропуска)? n_blocks_used
   публикуется.
4. **Гейты**: G1 REPRO (PR_modes и rho_gf(128) per слой vs published, tol
   1e-4, детерминизм: тот же кэш/seed/threads=1) — воспроизведимо ли (артефакт
   2026-11-10 посчитан на том же кэше — подтверждено мtime); G2 (N3 из
   реестра + assert 1e-12 vs 0.020055348547548767/0.03222620331167561);
   G3 (0 < sent_frac < 1 per слой) — L6 sent_frac = 0.507 (проверено);
   возможны ли слои с degenerate срезом (L23 — все sentinel/ни одного?) —
   есть ли guard/запас в TZ?
5. **Приёмка** (runbook): «названо, меняет ли PR_abs вердикт «топ-моды»
   (L22 = 4.6) и какой срез использован» — отражена в TZ: top_mode_verdict
   (changed + значения PR_modes/PR_abs L22) + срезы all/nonsent/sent все
   показаны, основной = all (опубликованный вердикт E-30 по all).
   STOP-условия (кэш без RAW / N3 / import) на месте.
6. **Числа TZ**: PR_modes published (14.918/21.865/9.412/4.627/20.546) и
   rho_gf(128) (0.0643/0.0614/0.0570/0.0557/0.0593) — сверить с JSON
   (точность округления TZ допустима); N3-значения — сверить с реестром;
   SENTINEL_SUM = 0.5.
7. **Протокол**: run_one.sh только; trackio (run a4_e30_pr_abs_r1,
   stage-маркеры, started/finished); self-audit ДО запуска (список: одинаковая
   статистика срезов, ветки/guard'ы, json.dump, калибровки первыми); смоук
   (1 слой, sample-cap 2, sanity); порядок (TZ-ревью → фиксы → скрипт →
   self-audit → смоук → run → self-review → внешнее → коммит).
8. **Формат артефакта**: поля (params/slices/top_mode_verdict/
   sentinel_stats/published_comparison/meta/verdict) — полнота, allow_nan,
   machine/machine_note, sources (5 кэшей + 2 JSON + 2 скрипта).
9. **Свободные наблюдения**: что-то противоречит самим себе (целенаправленно
   не искать).

## Формат
Файл: docs/dynamic/TZ_STRAYED_A4_REVIEW.md
- ВЕРДИКТ: PASS | REVISE | FAIL (дословно)
- По пунктам 1-9: PASS/ISSUE + MAJOR/MINOR/NIT + конкретика
- Ponytail: 1-2 строки
- Последняя строка: TZ_A4_REVIEW_DONE

Маркер — в конце вывода И в файле.
