# STRAYED A1 — результат (E-0.1: метки F/3F для C_b, докстринг, cos_p_mean)

Machine: **e01_labels_F3F r1** — disk-only реанализ 2 артефактов E-0.1 + N1. Артефакт: `results/e01_labels_F3F.json`.

## F (одно определение, N1)
- F = N1(r_eff = 28) = **0.005804543252657151** (формула 1/√(r_eff·(K+D−reff)), K=64, D=1024, r_eff ∈ [24.4, 31.6] — E-27.6 T6); 3F = 0.0174136298
- 1/√D = 0.03125 = 5.3837× F — это пол пары ВЕКТОРОВ, НЕ пол матричного косинуса (N1 not_applies_to); в A1 1/√D — только legacy-цитата (verdict_b) и ratio-констатация

## Таблица: 4 слоя × 2 канала × 2 ряда меток
| слой | канал | C_b | C_b/F | метка C_b | C_a (pos-pk) | C_a/F | метка C_a | legacy verdict_b |
|---|---|---|---|---|---|---|---|---|
| L6 | pinned | 0.00103 | 0.1773 | <F | 0.02731 | 4.71 | >=3F | ORTHOGONAL |
| L6 | unpinned | 0.03257 | 5.6108 | >=3F | 0.07734 | 13.32 | >=3F | n/a (нет в v6) |
| L12 | pinned | 0.01963 | 3.3821 | >=3F | 0.07662 | 13.20 | >=3F | ORTHOGONAL |
| L12 | unpinned | 0.06953 | 11.9784 | >=3F | 0.09939 | 17.12 | >=3F | n/a (нет в v6) |
| L18 | pinned | 0.11871 | 20.4513 | >=3F | 0.25116 | 43.27 | >=3F | WEAK |
| L18 | unpinned | 0.10947 | 18.8588 | >=3F | 0.05916 | 10.19 | >=3F | n/a (нет в v6) |
| L22 | pinned | 0.09986 | 17.2045 | >=3F | 0.13025 | 22.44 | >=3F | WEAK |
| L22 | unpinned | 0.12019 | 20.7060 | >=3F | 0.22369 | 38.54 | >=3F | n/a (нет в v6) |

## cos_p_mean
- **cos_p_mean_check = scalar_broadcast**: значение 0.18980849519118692 одинаково (exact) на всех 4 слоях pinned-
  артефакта (64 пары/слой).
- Продюсер: `experiments/e01_10/exp01_coherence.py:263` — `p = torch.softmax(f["logits"][-(pos + 1)], dim=-1)`
  логиты ПОСЛЕДНЕГО слоя для gauge на всех слоях → per-position величина, per-layer-представление невалидно; пересчёт из сырья = GPU-forward (вне disk-only A1).

## Докстринг vs код (сообщено заказчику; правит заказчик)
- докстринг L38-41: Screening labels ONLY (thresholds calibrated to v3's projector-artifact scale — NOT a field-character verdict; recalibrate vs 1/sqrt(D) noise floor ~0.03 before interpreting): C_b>0.5 SMOOTH / >=0.1 WEAK / <0.1 & C_a>=0.…
- код L486-500: # v5: three-convention summary (no field-character verdict — thresholds # below are v3-scale screening labels, recalibrate vs 1/sqrt(D) noise). # v6: verdict per layer per convention vs 1/sqrt(D) noise floor (D=hidden # …
- Расхождение: докстринг (L38-41) = v3 4-ярус (SMOOTH/WEAK/FIBERED/FRACTAL-RISK, пороги 0.5/0.1/0.3, с участием C_a, «recalibrate vs 1/sqrt(D) ~0.03»); код (L486-500) = v6 3-ярус (ORTHOGONAL < 1/√D / WEAK < 0.15 / COHERENT, NOISE_FLOOR = 1/√D = 0.03125, без C_a); оба пола не совпадают с N1: 1/√D = 5.3837× F (F = 0.0058045433)

## Гейты (пре-рег TZ §3)
- G1 ACCEPTANCE (допуск max(0.01, 0.05×target) к [0.17, 3.4, 20, 17]): **True** (фактические: 0.1773, 3.3821, 20.4513, 17.2045)
- G2 NO_1SQRTD_FLOOR (все метки — из F): **True**
- G3 COS_P_BROADCAST (scalar_broadcast + продюсер): **True**
- **VERDICT: e01_F3F_labels_assigned**

## Что НЕ доказано
- cos_p_mean не пересчитан из сырья (требует GPU-forward E-0.1; disk-only скоуп A1) — факт broadcast и продюсер зафиксированы, значение 0.189808… приводится как есть.
- E-27.5/27.6 C_a (K=128, 8–41×F) и E-0.1 C_a (K=64) — одна метрика, но разные K/выборки: совпадение рядов чисел не проверялось (не входило в runbook §A1).

A1_DONE
