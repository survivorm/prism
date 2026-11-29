# TZ-РЕВЬЮ STRAYED B2 (E-3: identity-скоуп, снятие «learned W ≠ R»)

Роль: внешний ревьюер ТЗ (prism-reviewer). Итог — файл
`docs/dynamic/TZ_STRAYED_B2_REVIEW.md` с VERDICT (PASS/REVISE/FAIL) и финальным
маркером `TZ_B2_REVIEW_DONE` в конце вывода И файла.

## Проверяемый файл
`docs/dynamic/TZ_STRAYED_B2.md` (v1.0).

## Источники сверки
- Runbook: `docs/dynamic/STRAYED_RUNBOOK.md` (задача B2 №21; жёсткие правила п.0).
- Карточка E-3: `docs/strayed_experiments.md` (запись «### E-3 — Q1 (+Q5)»:
  суть (а) нет learned W, (б) только identity-режим, (в) threshold-несогласованность;
  рекомендация (1)–(3)).
- Карточка E-11c: `docs/strayed_experiments.md` (запись «### E-11b / E-11c»:
  «gap = 1.002 — это ровно нуль E-3»).
- Артефакт: `results/exp3_ablation.json` (3 плеча × 24 пары l→l; params: 0.8B,
  N=4, K=32).
- Нули: `results/_audit_checks/null_registry.json` (N1_matrix_cosine_floor_F,
  N2_pair_vector_cosine_floor).
- Метрика: `prism/bridge.py` (jacobian_gap, threshold=0.0 default; _valid_mask),
  `experiments/e01_10/exp3_ablation.py` (jacobian_gap/jacobian_gap_random,
  threshold=1e-6).
- Канон (для строк заказчику): `docs/ref-exp.md` (блок E-3 ~388–405; блок
  «Граница вывода» ~386; реестр ~3032), `docs/paper.md:440–441`.

## Чек-лист
1. **Соответствие runbook/карточке.** B2 = «снять «learned W ≠ R» (identity —
   тавтология), привести random_orthogonal рядом с N1/N2 (gap≡1.0 = нуль, см.
   E-11c); cross-model — только по решению заказчика (Kaggle)». TZ покрывает
   всё. Артефакт `results/e3_scope_identity.json` (числа + ссылки на нули) —
   есть в TZ §2/§5.
2. **Скоуп identity-режима.** TZ: scope=identity_regime, 24 пары l→l, E_L=E_S,
   J_L=J_S. Проверить (exec): exp3_ablation.json — все 24 пары l→l, params
   (0.8B, N=4, K=32).
3. **Снятие «learned W ≠ R».** TZ: learned_W_claim=false; режим random_orthogonal
   = cos(J·Rᵀ,J) (свойство косинуса, E[cos]=0⇒gap=1), НЕ сравнение learned vs
   random карты; только E-16 может показать W≠random. Проверить, что это
   согласуется с сутью (а) карточки E-3 и с `jacobian_gap_random`
   (exp3_ablation.py:73–100 — J_rand = J@R.T, cos(J·Rᵀ,J)).
4. **random_orthogonal = нуль.** TZ: 1.002±0.007 = ортогональный нуль
   (gap≡1.0 ⇔ cos≈0), null_ref=[N1,N2], e11c_ref. Проверить (exec):
   random_orthogonal mean±std из exp3_ablation.json; N1/N2 в null_registry
   (косинусные нули); карточка E-11c «gap=1.002 = нуль E-3». Убедиться, что
   связь «gap≈1 ⇔ cos≈0 ⇔ N1/N2» корректна (gap=1−cos; N1/N2 — малые
   косинусные нули ~0.005–0.03, т.е. cos≈0 ⇒ gap≈1).
5. **Кросс-модельная часть.** TZ: cross_model=not_done; критичность G⁻¹ только
   в identity; spec для Kaggle в сводке (не в артефакте). Проверить, что TZ НЕ
   мерит кросс-модельное (disk-only) и что spec-требование в §5.2.
6. **Threshold-несогласованность.** TZ: corrected 0.0 vs raw/random 1e-6
   (AGENTS.md #1). Проверить (exec/grep): prism/bridge.py:18 (threshold=0.0
   default), exp3_ablation.py:36/76 (threshold=1e-6). Убедиться, что TZ
   зафиксировал это как ограничение, а не «чинит».
7. **Числа (assert).** with_correction ≈5.8e-9 (max abs 9.3e-8),
   without_correction ≈0.717 (range 0.533–0.841), random ≈1.0002
   (1.002±0.007). Проверить, что TZ-числа совпадают с exec (сверить
   медианы/средние).
8. **Точные строки (§4).** 5 строк: ref-exp:402 (вывод 2 learned W≠R),
   ref-exp:403 (вывод 3 «learned W убирает rotation»), ref-exp:390 (цель),
   paper:440–441, ref-exp:386 (не менять). Проверить (grep/sed), что эти строки
   реально содержат заявленное (номера могут сдвинуться — TZ обязан сказать
   «сверить grep'ом»).
9. **Self-test (§2.8).** random_orthogonal≈1.0 для случайной J/R (D=1024);
   identity with_correction≈0 (проектор GG⁺); assert на источники. Проверить
   корректность (свойство косинуса; проектор).
10. **Приёмка/запреты (§5/§6).** Артефакт+сводка+маркер B2_DONE; канон не
    тронут; disk-only; STOP если exp3 повреждён; не утверждать «W». CJK,
    dump_json_atomic, assert.
11. **Честность.** TZ не переобещает (не «E-3 опровергнут/подтверждён W»);
    скоуп + снятие + нули. n=4/K=32 — ограничения не скрыты.

## Формат ответа
`docs/dynamic/TZ_STRAYED_B2_REVIEW.md`: заголовок, VERDICT, чек-лист 1–11 с
✓/✗ и exec-доказательствами, замечания (MAJOR/MINOR/NIT), финальный маркер
`TZ_B2_REVIEW_DONE`.

ПРАВИЛА: только чтение + exec-проверки (без мутаций); все числа — из файлов;
сомнение → зафиксировать в замечаниях.
