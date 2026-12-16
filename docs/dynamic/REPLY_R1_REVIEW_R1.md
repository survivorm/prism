

VERDICT: REVISE

Файл, проверенный: `docs/dynamic/ASK_OUTSIDE_STUCKPOINTS_REPLY_R1.md` (sha не пересчитывался — доступа к shell нет; проверено содержимое). Источники: `results/E16s/sb8_q8_vs_fp2_paired.json` (r7), `results/E16s/sb8_outside_answers_check.json`, `docs/dynamic/ASK_OUTSIDE_STUCKPOINTS_ANS.md`, `docs/METHODOLOGY_REDUNDANCY.md §2.4`, `docs/dynamic/ASK_OUTSIDE_STUCKPOINTS_DISPOSITION_R1.md`.

## Задача 1 — полнота: все вопросы ANS.md отвечены
- Метка REPLICATED(4) → REPLY §1. OK.
- Estimand четырёх каналов → REPLY §2 (dose_rows==dose_paired проверено числом, см. Задача 2). OK.
- Q8-vs-FP2 «закрытый замер» → REPLY §3 (r7). OK.
- LOPO-проекция (Затыка 3) → REPLY §6 (принято, статус «не начат»). OK.
- Object-slippage список (3 объекта) → REPLY §4. OK.
- gate_core_import / REVOKED_NUMBERS → REPLY §5 (бэклог, не начато). OK.
- Sequencing question → REPLY §7 (порядок 1–4). OK.
- Предложение NumPy-скелета + self-test → REPLY §7 (последний абзац). OK.
- Фрейм «не значима ≠ отсутствует» (п.6.3 ANS) → REPLY §3.3. OK.
Неотвеченных прямых вопросов нет. P1 по полноте нет.

## Задача 2 — числа из источника: сверено 12+, расхождений нет
(`sb8_q8_vs_fp2_paired.json`, файл:ключ)
- Заголовок: r7 / 80013be1 / f002f647bf24 / 38.86s / 0.364GB — совпадает с `meta`. OK.
- Q8−FP2 nll: dose −0.09676, t −2.65, p 0.0125, CI [−0.1705,−0.0256], 22/10 — совпадает (`pairs.Q8_minus_FP2_mean_nll_live`). OK.
- Строки таблицы §3.2 (Q8−FP2 ent/margin, Q8−FP nll/margin, FP2−FP nll, Q4−FP nll = 0.19736, t 4.72, p 4.8e-05, CI [+0.1174,+0.2767]) — все совпадают с `pairs.*_mean_nll_live` / `_mean_ent_live` / `_mean_margin_live`. OK.
- sign-test p=0.05 (JSON 0.05010), randomization p=0.011 (0.011149), split-half −0.1113/−0.0822 — совпадают. OK.
- `gates.align_identical_token_prompts` = 0 ✓; `gates.nll_FP_vs_Q8` rho_aligned 0.8817 / rho_perm_max 0.5987 / p_perm 0.005 ✓ (JSON 0.8817212 / 0.5986870 / 0.0049751 = 1/201, т.е. «бьёт 200 перестановок» верно); «по энтропии 0.74–0.93 против 0.44–0.55» ✓ (ent_* гейты: aligned 0.739–0.927, perm_max 0.438–0.545). OK.
- `equivalence.ratio_dose_over_seed_sd` = 0.490 (0.4902418), `sd_seed_shift_per_prompt` = 0.19736 (0.19736333) — совпадает. OK.
- `by_slab_speed`: Q8−FP2 L4 t=−0.42 p=0.68, L8 −0.94/0.35, L12 −0.53/0.60, L18 +1.57/0.13, L23 +1.19/0.243; Q8−FP −2.37/−3.84/−4.15/−4.68/−4.40 (p 0.024/5.7e-4/2.4e-4/5.3e-5/1.2e-4); FP2−FP L18 −3.62/0.001, L23 −3.79/0.00066 — все совпадают. OK.
- `sb8_outside_answers_check.json`: `layers.4/18/23` dose_rows == dose_paired = −0.09166 / −0.18907 / −0.