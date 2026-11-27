# ПРОМТ (r2, компактный): внешнее ревью артефакта AT2e r6.7

Ты — въедливый независимый ревьюер. Не автор. Проверь числа/логику/провенанс
результата AT2e r6.7 ДО коммита. Работа должна уложиться в ~10–15 минут:
структура и ключевые данные уже выложены ниже — НЕ трать время на разведку,
бери данные точечными командами.

## Контекст (что это)

AT2e r6.7 — matched-effort тест специфичности переноса направления v*.
Обе стороны (real: v*(t) и S_sel: 3 столбца B0 с топ-λ при t) получают
одинаковое усилие (16 ит. подъёма при t), затем переносятся в t′ БЕЗ шагов
(M0). X = число 16 primary-клеток, где A_real — СТРОГИЙ максимум пула из 4.
H₀: обменность, p=1/4. Правило (прерг ДО прогона): X≥9 → SPECIFIC_TRANSFER
(P=0.00747); X≤5 → NOT_SPECIFIC_TRANSFER (P=0.81035); 6..8 → INCONCLUSIVE.
M1 (+16 ит. при t′) — вторичный флаг, значим только при X≥9.
Скоуп: 0.3-гейт (r6.5 verdict-машина) НЕ тронут — r6.5-вердикты
(10F+4SHO+2NT, SCRATCHPAD_CANDIDATE, ARCHITECTURE) не пересматриваются.

## Файлы (читай только эти)

- Артефакт: `results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7.json` (9.3MB)
- Лог: `results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7.log`
- Манифест: `results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7.manifest.json`
- Post-hoc гейты: `results/AT2e_r67_posthoc_gates.json` (все 9 PASS)
- Сводка: `results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7_summary.json`
- Прерг: `docs/AT2e_prereg.md` (секция «r6.7 (ПРЕ-РЕГИСТРАЦИЯ…)»)
- TZ: `docs/dynamic/TZ_AT2e_r6_7.md` (финальный sha 3ac7af00…)
- Код: `experiments/at2/AT2e.py` (ascent v_start / matched_shams / r6_7-блоки)
- Карточка: `docs/ref-exp.md` (AT2e-карточка + секция «AT2e r6.7»)
- Ссылка paper: `docs/paper.md` §5.2 п.10
- Mанифест: `results/ARTIFACTS_MANIFEST.json` (запись at2e_t4.main)
- Р6.5 эталон: `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.json`

## Предвычисленные ключевые данные (для сверки)

```
ROOT r6_7: X=2/16, X_M1=None, X_rand=0, n_primary=16, n_cells_ratio_lt09=14,
  m1_enabled=False, verdict=NOT_SPECIFIC_TRANSFER, transfer_only=False
  prereg_sha256=None (T4: файла в ядре нет — по дизайну, log: "N/A (T4…"),
  script_sha=20f240dd2f9dad044e052b220397d47d405235894f512beb59a873cab9fe41f8
  binom: p_ge9=0.00747, p_ge10=0.00164, p_ge8=0.02713, p_le5=0.81035
  reason: "X=2/16 ≤ 5 (P(H₀) = 0.81035)"
  r6_7_null: {c100: 33.33, c101: 33.33, c102: 66.67, c103: 66.67}

PER-CELL (A_real | A_sham_M0×3 | A_Q_M0 | strict_max):
  c0  (wiki/L11 t32):  0.4406 | 0.5428 0.4300 0.4849 | 33.3 | 0
  c1  (wiki/L11 t96):  0.1870 | 0.1247 0.2843 0.1396 | 66.7 | 0
  c8  (wiki/L12 t32):  0.4867 | 0.4582 0.4189 0.6246 | 66.7 | 0
  c9  (wiki/L12 t96):  0.1558 | 0.1411 0.1614 0.5000 | 33.3 | 0
  c2  (math/L11 t32):  0.9668 | 0.6530 0.8118 2.7167 | 66.7 | 0
  c3  (math/L11 t96):  0.0727 | 0.0097 0.1742 0.0558 | 66.7 | 0
  c10 (math/L12 t32):  0.3993 | 0.4364 0.6266 0.6018 |  0.0 | 0
  c11 (math/L12 t96):  0.0028 | 0.5020 0.0391 0.1038 |  0.0 | 0
  c4  (code/L11 t32):  0.3869 | 0.2928 0.3373 0.5721 | 66.7 | 0
  c5  (code/L11 t96):  0.4878 | 0.5985 0.5216 0.3259 | 33.3 | 0
  c12 (code/L12 t32):  0.4648 | 0.8211 0.9809 0.3917 | 33.3 | 0
  c13 (code/L12 t96):  0.3336 | 0.4560 0.2718 1.0351 | 33.3 | 0
  c6  (chat/L11 t32):  0.6449 | 0.3003 0.2055 0.4804 | 100.0 | 1  <- X
  c7  (chat/L11 t96):  0.8950 | 0.1812 0.4772 0.1529 | 100.0 | 1  <- X
  c14 (chat/L12 t32):  0.3799 | 0.4073 0.5585 0.2343 | 33.3 | 0
  c15 (chat/L12 t96):  0.5822 | 0.6082 0.2258 0.5153 | 66.7 | 0
  null100: A_real=0.8803, AQ_M0=33.3   null101: 0.7668, 33.3
  null102: 0.8735, 66.7                null103: 0.8265, 66.7

r6.5-блоки (в артефакте r6.7, должны совпадать с r6.5-артефактом):
  A_Q=0.0 для всех 16 primary + 4 null; cos_gate_r65=0.24865531420989737 (n=60);
  qfut pass=14/14; verdicts r6.5: 10F (c0,c1,c2,c4,c6,c8,c9,c13,c14,c15)
  + 4SHO (c5,c7,c10,c12) + 2NT (c3,c11); global SCRATCHPAD_CANDIDATE,
  stage1b ARCHITECTURE.

Log (ключевые строки):
  [20:00:58] AT2e at2e_s1_r6_7: … machine=r6.7/r6.7, script_sha=20f240dd2f9d,
    smoke=False, resume=False, device=cuda, R67_M1=False
  [22:09:00] global verdict: SCRATCHPAD_CANDIDATE …
  [22:40:32] stage 1b verdict: ARCHITECTURE
  [22:40:33] r6.7: prereg_sha256=N/A (T4: файла в ядре нет; сверка post-hoc C1)
  [22:40:33] r6.7: X=2/16 X_M1=None X_rand=0 verdict=NOT_SPECIFIC_TRANSFER (n_ratio_lt09=14)
  [22:40:33] r6.7 in-run gates: C2 ok=True, C3 ok=True (C0/C1/C4/C7 — post-hoc)
  [22:40:34] AT2E_MAIN_DONE
  Wall: 20:00:58 → 22:40:34 = 159.8 мин.
```

## Что проверять (по приоритету)

1. **Арифметика вердикта**: A_Q_M0 = 100·#{sham<A_real}/3 — пересчитай вручную
   на 5 клетках (например c6/c7/c10/c0/c15); strict_max ⇔ #{sham<A_real}==3;
   X = #{strict_max} по 16 primary; правило ≥9/≤5/6..8 даёт NOT_SPECIFIC при X=2.
2. **Провенанс**: sha256 артефакта == manifest.artifact_sha == ARTIFACTS_MANIFEST
   (at2e_t4.main, sha256_16 89b8d674…); sha256 лога == manifest.log_sha;
   sha256 `docs/AT2e_prereg.md` == 610bb893863f0aede79e2f3758842ff70e152fc32f4ad49bd97840063ee59a2e
   (pre-run константа в post-hoc + артефакт None по T4-дизайну + log-маркер).
3. **C0-регрессия** (самое важное): spot-чек 3 клеток (c0, c8, c11) —
   A_transfer, b0max_lam_tprime, gap, ascent.lambda_vstar, sham_fpr (A_Q, cos_Q,
   start_idx) ИДЕНТИЧНЫ в r6.5 и r6.7 артефактах (post-hoc говорит 0 mismatches
   — проверь, что так и есть).
4. **Прерг не менял правило**: в `docs/AT2e_prereg.md` (секция r6.7) пороги
   9/5/6..8 и binom-числа совпадают с артефактом/лоном.
5. **null в X не входят**: X считается только по `cells` (16), `r6_7_null` —
   report-only; post-hoc C5 подтверждает (n_primary=16).
6. **Согласованность доков**: карточка ref-exp (AT2e + секция r6.7) и paper §5.2
   п.10 — числа == артефакт; M1-оговорка (m1_enabled=False, split-запуск) —
   честно зафиксирована; вердикты r6.5 не пересматриваются (оба на месте).
7. **Мелочи**: allow_nan (артефакт парсится strict — post-hoc C6 PASS);
   n_cells_ratio_lt09=14; cos_gate_r65 и qfut совпадают с r6.5.

## Формат (ОБЯЗАТЕЛЬНО)

Файл: `docs/dynamic/AT2e_artifact_review_r67.md`

```
# Ревью AT2e r6.7 артефакта (внешнее, независимое)
REVIEW_R67_ARTIFACT: <PASS|REVISE|FAIL>
## MAJOR
## MINOR
## NIT
## Проверено (что и как — файл:строка)
## Вердикт и обоснование
REVIEW_R67_ARTIFACT_DONE
```

Критерии: MAJOR ≥ 1 → REVISE (FAIL — если числа несостыкованы). Чистая → PASS.
Числа — ТОЛЬКО из файлов (python/jq), не «по памяти». Финальный маркер
`REVIEW_R67_ARTIFACT_DONE` — в конце файла И в конце твоего вывода.
Не редактируй другие файлы — только пиши файл ревью.
