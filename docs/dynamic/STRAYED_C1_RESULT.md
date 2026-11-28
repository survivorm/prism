# STRAYED C1 — результат: E-36, D2/D5 на согласованной популяции + тест u₁

- Скрипт: `experiments/_audit_checks/c1_sentinel_medians.py` (sha256 `70326ea14d32b6501b3bacd19c4fec458f89325d15014a32dfa24b5900fc7ab1`), git head `2ca2087e1fe2df8835e2323c11cc92da13d9f750`, seed 0.
- Машина: `exp36_sentinel_medians` r2. sentinel: P128_RAW.sum < 0.5 (E-33r); возмущение 1e-6·N(0,1), default_rng(0).
- Кросс-сверка со старым артефактом: max |diff| D2 per-позиция = 2.839e-05 (< 1e-3); D2-медианы: LL6 9.09e-08, LL12 4.09e-07, LL18 4.18e-07, LL22 1.41e-07, LL23 1.26e-07; D5-медианы: LL6 1.73e-10, LL12 8.04e-08, LL18 2.41e-08, LL22 7.28e-09, LL23 4.00e-10 (все < 1e-3).

## Per слой: 3 популяции × (D2-u1, D5 |β|, устойчивость)

| слой | популяция | n | coverage | D2-u1 med [IQR] | D5 med [IQR] | frac_stable | min_abs_cos | n_svd_fail |
|---|---|---|---|---|---|---|---|---|
| L6 | all | 4096 | 1.000 | 0.6487 [0.4324, 0.7673] | 2.67e-02 [1.29e-02, 4.51e-02] | 1.0000 | 1.000000 | 0 |
| L6 | non_sentinel | 2019 | 0.493 | 0.6231 [0.3521, 0.7604] | 2.61e-02 [1.29e-02, 4.40e-02] | 1.0000 | 1.000000 | 0 |
| L6 | sentinel_only | 2077 | 0.507 | 0.6710 [0.4899, 0.7714] | 2.70e-02 [1.28e-02, 4.62e-02] | 1.0000 | 1.000000 | 0 |
| L12 | all | 4096 | 1.000 | 0.7707 [0.6309, 0.8415] | 2.10e-02 [9.93e-03, 3.61e-02] | 1.0000 | 1.000000 | 0 |
| L12 | non_sentinel | 2019 | 0.493 | 0.7584 [0.5924, 0.8413] | 1.97e-02 [9.19e-03, 3.27e-02] | 1.0000 | 1.000000 | 0 |
| L12 | sentinel_only | 2077 | 0.507 | 0.7796 [0.6705, 0.8424] | 2.29e-02 [1.08e-02, 3.90e-02] | 1.0000 | 1.000000 | 0 |
| L18 | all | 4096 | 1.000 | 0.8080 [0.6940, 0.8780] | 3.23e-02 [1.84e-02, 4.71e-02] | 1.0000 | 1.000000 | 0 |
| L18 | non_sentinel | 2019 | 0.493 | 0.7951 [0.6802, 0.8701] | 3.52e-02 [2.21e-02, 5.00e-02] | 1.0000 | 1.000000 | 0 |
| L18 | sentinel_only | 2077 | 0.507 | 0.8189 [0.7080, 0.8858] | 2.87e-02 [1.56e-02, 4.37e-02] | 1.0000 | 1.000000 | 0 |
| L22 | all | 4096 | 1.000 | 0.5184 [0.2697, 0.6666] | 2.70e-02 [1.29e-02, 4.36e-02] | 1.0000 | 1.000000 | 0 |
| L22 | non_sentinel | 2019 | 0.493 | 0.4626 [0.2445, 0.6397] | 3.24e-02 [1.82e-02, 4.94e-02] | 1.0000 | 1.000000 | 0 |
| L22 | sentinel_only | 2077 | 0.507 | 0.5439 [0.2950, 0.6845] | 2.18e-02 [9.25e-03, 3.79e-02] | 1.0000 | 1.000000 | 0 |
| L23 | all | 4096 | 1.000 | 0.7436 [0.7333, 0.7506] | 3.41e-08 [1.62e-08, 5.77e-08] | 1.0000 | 1.000000 | 0 |
| L23 | non_sentinel | 2019 | 0.493 | 0.7379 [0.7267, 0.7473] | 3.48e-08 [1.70e-08, 5.79e-08] | 1.0000 | 1.000000 | 0 |
| L23 | sentinel_only | 2077 | 0.507 | 0.7467 [0.7399, 0.7521] | 3.32e-08 [1.58e-08, 5.75e-08] | 1.0000 | 1.000000 | 0 |

### Разница популяций (all vs non_sentinel) — приёмка (старое ТЗ §4.2)

- L6: D2-u1 all = 0.6487, non_sentinel = 0.6231 (Δ = 0.0256), sentinel_only = 0.6710
- L12: D2-u1 all = 0.7707, non_sentinel = 0.7584 (Δ = 0.0123), sentinel_only = 0.7796
- L18: D2-u1 all = 0.8080, non_sentinel = 0.7951 (Δ = 0.0129), sentinel_only = 0.8189
- L22: D2-u1 all = 0.5184, non_sentinel = 0.4626 (Δ = 0.0558), sentinel_only = 0.5439
- L23: D2-u1 all = 0.7436, non_sentinel = 0.7379 (Δ = 0.0057), sentinel_only = 0.7467

### Verdict u₁: **stable_all** (правило TZ §4 v1.2: stable_all — все 15 (L,pop); arbitrary_on_sentinel — non_sentinel стабилен ∀L и ≥1 sentinel_only нестабилен; arbitrary — иначе)
- stable: ['L12.all', 'L12.non_sentinel', 'L12.sentinel_only', 'L18.all', 'L18.non_sentinel', 'L18.sentinel_only', 'L22.all', 'L22.non_sentinel', 'L22.sentinel_only', 'L23.all', 'L23.non_sentinel', 'L23.sentinel_only', 'L6.all', 'L6.non_sentinel', 'L6.sentinel_only']
- unstable: []

### Провенанс

git diff --numstat (свои изменения): — (свои файлы новые)
untracked (свои):
  ?? docs/dynamic/STRAYED_C1_RESULT.md
  ?? experiments/_audit_checks/c1_sentinel_medians.py

Канон (`docs/paper.md`, `docs/ref-exp.md`) не тронут.

C1_DONE
