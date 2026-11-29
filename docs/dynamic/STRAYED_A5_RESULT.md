# STRAYED A5 — результат (E-32r.2/3: canonical HC3 + cluster-SE)

Machine: **hc3_sandwich v2** — disk-only. Артефакт: `results/exp32r_hc3_v2.json`.

## Per слой: три версии SE (alpha = nb ~ alpha·|dp| + beta)
| слой | n | G | alpha | SE_old (buggy) | SE_new (HC3) | SE_cluster | p_old | p_hc3 | p_cluster | B_old | B_hc3 | B_cluster |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L6 | 1004 | 32 | 5.2681 | 25.5615 | 0.7668 | 1.2116 | 8.368e-01 | 1.127e-11 | 1.376e-04 | B_rejected | B_accepted | B_accepted |
| L12 | 1004 | 32 | 3.4142 | 25.2513 | 0.8394 | 1.3301 | 8.925e-01 | 5.125e-05 | 1.531e-02 | B_rejected | B_accepted | B_accepted |
| L18 | 1004 | 32 | 1.3141 | 5.2003 | 0.1513 | 0.3751 | 8.006e-01 | 1.496e-17 | 1.421e-03 | B_rejected | B_accepted | B_accepted |
| L19 | 1004 | 32 | 0.0924 | 3.9090 | 0.1164 | 0.2356 | 9.812e-01 | 4.275e-01 | 6.977e-01 | B_rejected | B_rejected | B_rejected |
| L22 | 1004 | 32 | -0.4535 | 1.6227 | 0.0542 | 0.1009 | 7.800e-01 | 1.963e-16 | 9.073e-05 | B_rejected | B_accepted | B_accepted |
| L23 | 1004 | 32 | -0.0025 | 0.0338 | 0.0010 | 0.0014 | 9.406e-01 | 1.293e-02 | 8.062e-02 | B_rejected | B_accepted | B_rejected |

## Verdict (registered rule: two-sided p < 0.05 => B accepted)
- **B_old (buggy, WITHDRAWN in v2):** значим на 0/6
- **B_new (canonical HC3):** значим на 5/6
- **B_cluster (cluster=документ, G/(G−1), df=G−1):** значим на 4/6 — окончательный вердикт по (B)
- flips old→HC3: ['6', '12', '18', '22', '23']
- flips old→cluster: ['6', '12', '18', '22']
- **v2: cluster-робастный SE (cluster=документ, G=32) консервативнее канонического HC3: (B) position-dependent значим на 4/6 слоях у cluster против 5/6 у HC3 и 0/6 у багованной (отозвано v2). Cluster-SE >= HC3-SE на всех слоях (кластеризация по документам завышает SE); окончательный вердикт по (B) — по cluster-SE (независимая единица = документ). HC3-SE опубликован как промежуточный (канонический, без кластеров).**

## Self-test (формулы)
- ok: True
- cluster>=hc3: True; HC3(W=I)==r1-формула: True; WLS(w≠1)≠OLS: True; HC3(w=1)==ручная: True; HC3(w=2) через функцию==ручная: True

## Repro-check
- vs r1 (HC3): max_rel_err = 0.000e+00 (ok = True, допуск 1e-6)

## Provenance
- machine_note: v2-r2: рерун после ревью (MINOR: weighted-ветка se_hc3_canonical теперь проверяется через саму функцию (w=2) в self-test; NIT: assert cluster>=HC3 в проде, G_synthetic в self_test.detail, формулировка n/G); числовые поля бит-идентичны v2-r1
- script_sha256: 03403389be1fb82e138012304787fb1acfacaa31fc3c829967ecdd590306a8f5
- checkpoint_sha256: 746b35442162780fbd2bb093b3d9579367ce1d159f5701a80f4c811115ea8ddf
- r1_sha256: ec9544276c6559a7e9a1ba4ff9ee2a2bc230176f23b6dbdfd91db6b90dd28ec3
- git_commit: 06ef586
- started/finished: 2026-11-29T05:50:52+0300 / 2026-11-29T05:50:52+0300, 0.03s

A5_DONE
