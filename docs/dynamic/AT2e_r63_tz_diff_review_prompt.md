# TZ r6.3 DIFF-ревью (повторный чек после MINOR-фиксов)

Ты — независимый ревьюер. Предыдущее полное ревью: `docs/dynamic/AT2e_r63_tz_review.md`
(VERDICT: REVISE, 9 MINOR, ядро подтверждено). После него: (1) все MINOR-фиксы применены;
(2) **блок (а) κ-гейта ЗАМЕНЁН** (старый фикс «3·S_floor в относительных» — новым r_D-
дискриминатором — по въедливому аудиту §4/§5, который показал, что S_floor структурно не
шумовая шкала s_k). Это ревью — **только diff**: MINOR-фиксы + новый (а) + связанные
изменения. Полное перечитывание не требуется (ревьюер предыдущего раунда так и сказал).

## Что смотреть

1. **MINOR-фиксы применены (6 пунктов из предыдущего ревью):**
   - MINOR-1: `_finite_derived` реализован в `experiments/at2/AT2e.py` (grep) + вызов в
     arтефакт-дампе (audit_nonfinite).
   - MINOR-2: (н) — одна непротиворечивая смета (база — wall 79.8 мин; ≈80 min main + 10 canary ≈ 90).
   - MINOR-3/4/5/6: cited-числа в (м): S_floor 1e-6…9.9e-3 (max c2 k1); rel_dev main
     5.9e-4…2.3e-2; margin 0.0001…0.3887; measured>quant 13/16; floor_global Δ ≤ +0.021%;
     gap_null p50 = 0.545…3.404.
   - MINOR-7: §3.10 тела TZ — B4-декларация («фильтр, не свидетельство») + «граница вывода»
     (eff-N≈8) добавлены; комментарий S_FLOOR_NOISE-константы (теперь R_D_SYS) — актуален.
   - MINOR-8: (к) — «Fisher exact — опция, не машина; rate-сравнение (null_rate ≥ trained_rate)».

2. **НОВЫЙ (а) κ r_D-дискриминатор — главное:**
   - TZ-формула: решательный ⟺ s_hi,k > 0.5 И r_D,k = D_hi,k/max(D_lo,k, floor_q) ≥ 6.75,
     D_k(a) = |2κ_k(a) − q_k(a)|; s_hi — на a_hi.
   - Код: `kappa_gate_r63(D_lo, D_hi, s_vals_hi, floor_q)` (L1186+) — идентичность TZ↔код;
     вызов в `verify_vstar` (L743+): D_lo/D_hi из q_plus_one/q_minus_one/kappa/
     kappa_minus обеих амплитуд (обе — из verify-проб, 0 доп. форвардов); floor-гард
     max(D_lo, floor_q); S_FLOOR_NOISE из гейта удалён (S_floor — report-only);
     аналитический диагностик — D_hi/floor vs A'_k (абс. vs абс.).
   - Теоретические полосы: шум ≈1 (изм. ≤4.1), a² ≈ 11.1 = (10/3)², a³ ≈ 37 = (10/3)³;
     6.75 = sqrt(4.1·11.1). Проверить: (10/3)² = 11.11…, sqrt(4.1×11.11) = 6.755 ≈ 6.75.
   - S16-тесты a–k (S16-блок в конце AT2e.py): исполнены в смоке (PASS, лог
     results/AT2e/at2e_smoke_r6.log); проверить соответствие TZ-обещаниям: S16a-c шум
     (не блокирует), S16d-g a² в окне (блокирует), S16h-i r6-регрессия, S16j D_lo=0 edge,
     S16k sub-threshold (s<0.5 не флаг), S16f A' (без p_max), S16g degenerate-гард.
   - r6-реанализ (disk-only): `results/AT2e_t4_main_r6_pulled/reanalysis_r6_audit.json` —
     c1 k8 r_D=1.18, c4 k8 1.06, c12 k8 0.74 (шум → сняты), c14 k4 r_D=18.6 (a² → держится);
     вердикты 9F+4SHO+3NT; c9 k8 r_D=31.1 при s₈=0.4944 (a³-класс, s<0.5 — не флаг).
     Пересчитать r_D для c1 k8 и c14 k4 по артефакту `at2e_s1_r6.json` и сверить.

3. **(в) не-нейтральность A3**: TZ декларирует цену старта (median gain t=4.04 vs t′=24.88,
   6.2×; проекция P=1.3; «0 флипов» на r6.3 НЕ переносится). Сверить с
   `docs/AT2e_review_response.md` R1 (таблица 10/10) — числа совпадают.

4. **(м)**: сверить с реанализ-файлом (gap_null 0.545…3.404; A ∈ [0.25, 0.97], медиана 0.52;
   контрфактуал — только c9; 9F+4SHO+3NT).

5. **Контрактность**: TZ-блок r6.3 vs код — нет расхождений (каждая «r6.3:»-декларация в
   коде; каждый фикс из MINOR-списка — в коде).

## Как работать
- Только чтение + `.venv/bin/python` для пересчёта (0 запусков модели).
- Файлы: `docs/AT2e_prereg.md` (блок r6.3 — ищи «r6.3 — TZ-блок»), `experiments/at2/AT2e.py`,
  `experiments/at2/at2e_artifact_summary.py`, `docs/AT2e_review_response.md`,
  `docs/dynamic/AT2e_r63_tz_review.md`, `results/AT2e_t4_main_r6_pulled/reanalysis_r6_audit.json`,
  `results/AT2e_t4_main_r6_pulled/at2e_s1_r6.json` (для пересчёта r_D),
  `results/AT2e/at2e_smoke_r6.log` (S16-строки).
- Сомнение → STOP, запись в NOTES, вердикт REVISE/FAIL.

## Формат результата
Файл `docs/dynamic/AT2e_r63_tz_diff_review.md`:
- Разделы: MINOR-фиксы (применён/нет по пунктам), (а) r_D (TZ↔код, полосы, S16,
  реанализ-пересчёт), (в)/(м) (сверка), контракты, находки (BLOCKER/MAJOR/MINOR/NIT).
- Строка `VERDICT: PASS|REVISE|FAIL` + финальный маркер `AT2E_R63_TZ_DIFF_REVIEW_DONE`
  (последняя строка файла).
