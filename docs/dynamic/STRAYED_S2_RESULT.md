# STRAYED S2 — результат: `SNR_gf` и тождество `C_b ≈ SNR/(1+SNR)`

- Скрипт: `experiments/_audit_checks/s2_snr_gf.py` (sha256 `06cf78f1c8cbf250a92b2c966945a66da8e199ee8124da2956f56d4860047cb9`), git head `73842a3268870f2aecc80eda6fb9f657a6c2bc73`, seed 0, n_boot 2000, порог тождества 0.02. Машина: s2_snr_gf r3 (архивы: s2_snr_gf_r1.json, s2_snr_gf_r2.json; r1→r2→r3 — только текст, числа идентичны).

| слой | SNR_gf | pred=SNR/(1+SNR) | C_b_cs (95% CI) | C_b_pinned | \|C_b_cs−pred\| | holds | cause |
|---|---|---|---|---|---|---|---|
| L6 | 0.0063 | 0.0062 | 0.0110 [0.0088, 0.0130] | 0.0010292971746821422 | 0.0048 | **holds** | — |
| L12 | 0.0125 | 0.0123 | 0.0201 [0.0150, 0.0242] | 0.019631716842923197 | 0.0078 | **holds** | — |
| L18 | 0.0390 | 0.0375 | 0.0596 [0.0451, 0.0704] | 0.11871038890967611 | 0.0221 | fail | unexplained |
| L22 | 0.0760 | 0.0706 | 0.0937 [0.0765, 0.1068] | 0.09986407074611633 | 0.0231 | fail | unexplained |
| L23 | 0.0854 | 0.0786 | 0.0999 [0.0848, 0.1111] | null | 0.0213 | fail | unexplained |

### verdict: **identity_partial**

- L18: fail, cause = **unexplained**
- L22: fail, cause = **unexplained**
- L23: fail, cause = **unexplained**

**Что это значит для порога 0.1:** тождество C_b ≈ SNR/(1+SNR) подтверждено на L6, L12; на L18, L22, L23 C_b_cs − pred = 0.0213–0.0231 (3–4× N1-null 0.0055–0.0062) — тождество не выполняется, и порог 0.1 на этих слоях **не** интерпретируется как «доля сэмпл-независимого поля» (0.1 ⟺ SNR = 1/9 ≈ 0.111).

### Pinned-канал (диагностика)

| слой | C_b_pinned | pred (formal, 4096 позиций) | \|diff\| | expected causes |
|---|---|---|---|---|
| L6 | 0.0010 | 0.0062 | 0.0052 | pool, basis_K64_vs_128, binned_estimator |
| L12 | 0.0196 | 0.0123 | 0.0073 | pool, basis_K64_vs_128, binned_estimator |
| L18 | 0.1187 | 0.0375 | 0.0812 | pool, basis_K64_vs_128, binned_estimator |
| L22 | 0.0999 | 0.0706 | 0.0293 | pool, basis_K64_vs_128, binned_estimator |

### Нуль: **N1** — матричный косинус F = 1/√(r_eff(K+D−r_eff)): из r_eff_range 24.4–31.6 (E-27.6) следует F ≈ 0.0055–0.0062; сетка реестра r=16/28/32: 0.007636/0.005805/0.005440. Оговорка: K=128-калибровка не посчитана (open-item реестра) — сравнение C_b_cs с F из N1 порядок-величин. N2 (векторный 1/√D = 0.03125) к C_b **не** применяется (matrix ≠ vector).

### Провенанс

git diff --numstat (свои изменения): — (свои файлы новые)
новые файлы (untracked):
  ?? experiments/_audit_checks/s2_snr_gf.py
  ?? results/_audit_checks/s2_snr_gf.json
  ?? docs/dynamic/STRAYED_S2_RESULT.md
  ?? results/_audit_checks/s2_snr_gf_r1.json
  ?? results/_audit_checks/s2_snr_gf_r2.json

Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments*.md`) не тронут.

S2_DONE
