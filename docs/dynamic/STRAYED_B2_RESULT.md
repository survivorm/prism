# STRAYED B2 — результат (E-3: identity-скоуп, снятие «learned W ≠ R»)

Machine: **e3_scope_identity r3** — disk-only заметка. Артефакт: `results/e3_scope_identity.json`.

## Вердикт: `scope_identity_learnedW_removed`

- **Скоуп: identity-режим.** 24 пары l→l (0→0 … 23→23), E_L=E_S, J_L=J_S; 0.8B, N=4, K=32 (params артефакта). Числитель моста J·G·G⁺·Eᵀ — проектор на row(G): gap≈0 для ЛЮБОГО J (тавтология — ref-exp:386).
- **Плеча (текущий артефакт, sha 7f740bb0006e887a…):** with_correction L0 = -5.5e-09 (медиана 5.8e-09); without L0 = 0.6225 (range 0.533–0.841); random_orthogonal L0 = 1.0006 (mean±std 1.002±0.007 (std: ddof=0, population)).
- **Снятие «learned W ≠ R»**: в E-3 нет параметра W; режим random_orthogonal = cos(J·Rᵀ, J) — свойство косинуса (E[cos]=0 ⇒ gap=1), динамический диапазон [0,2] и неинвариантность к повороту hidden-пространства. Только E-16 может показать W ≠ random.
- **random_orthogonal = ортогональный нуль**: gap≡1.0 ⇔ cos≈0; ссылки N1 (F = 0.00764/0.00580/0.00544), N2 (1/√1024 = 0.03125) из null_registry + карточка E-11c («gap = 1.002 — это ровно нуль E-3»). Self-test (r3, HAAR-генератор — QR + per-column sign-fix, как в exp3_ablation): cos(J·Rᵀ, J) по 50 дро: mean = -0.0019 (E = 0), std = 0.0066 (теория 1/√(K·D) = 0.0055) ⇒ gap ≈ 1.000; identity-цепочка J·P: err = 5.3e-15

## Ключевой результат: QR sign-lock (r3)

- **Дефект self-test r1/r2:** `np.linalg.qr` + flip одной строки (det<0) НЕ даёт HAAR-ортогональную: Householder sign-lock — Q[0,0] = −|A₀₀|/‖A₀‖ всегда ≤ 0, диагональ Q смещена (76% диагональных ≤ 0 при D=256). Измеренный bias: mean cos = -1.51e-02 (15 дро, D=1024, K=32) — в 20+ раз больше SE сэмплирования; референс 40 дро: −1.67e-2±7.6e-4 (SE) против теории 0.
- **Фикс (r3):** per-column sign-fix (diag(R) ≥ 0) — то же, что в exp3_ablation (багфикс v6 F7) — HAAR: mean cos = -3.87e-04 (15 дро; 40-дровый референс: −1.5e-3±9.8e-3 (SE) ≈ 0).
- **Числа E-3 не затронуты:** оригинальный exp3_ablation.py использует torch QR + per-column sign-fix = HAAR; 1.002±0.007 не смещены. Смещённый генератор был только в self-test скрипта B2 (r1/r2). Аудит репо: единственный потребитель biased-паттерна (np QR + det-flip для поворота фиксированной матрицы) — этот скрипт; остальные np-QR-использования — базисы/столбцовые пространства (sign-invariant).
- **Кросс-модельная абляция — not_done**: raw vs corrected на E-2-кросс-модельных парах (E_L≠E_S) не мерено; критичность G⁻¹ — только в identity. Spec для Kaggle ниже.
- **Threshold-несогласованность** (AGENTS.md #1): corrected 0.0 vs raw/random 1e-6; вероятно неактивно (замера норм строк J нет — disk-only).

## Точные строки для заказчика (канон не правлю)

1. `docs/ref-exp.md:402` — вывод 2 «Learned bridge matrix ≠ случайная ортогональная матрица: … learned W даёт loss ≈ 0…» → снять (W в E-3 нет).
2. `docs/ref-exp.md:403` — вывод 3 «…Gramian correction убирает bias, а learned W убирает rotation» → снять «learned W убирает rotation» (оставить порядок corrected < raw < random).
3. `docs/ref-exp.md:390` — «Цель: … отличить learned W от случайной ортогональной» → исправить цель.
4. `docs/paper.md:440–441` — «нуль «случайная ортогональная R» = 1.002±0.007 — три режима упорядочены…» → пометить, что random = нуль ортогональности (gap≡1.0), не «W ≠ R».
5. `docs/ref-exp.md:401` — вывод 1 «без него loss 0.700 (L0; 0.533–0.861 по 24 слоям)» — числа СТАРОЙ версии артефакта (коммит 5256a4c: L0 = −1.45e-08 / 0.6998 / 1.0213, range 0.5332–0.8612); текущий артефакт: L0 = −5.5e-09 / 0.622 / 1.0006, range 0.533–0.841 → обновить.
6. `docs/ref-exp.md:3032` (реестр) — «gap(L0): −1.4×10⁻⁸ / 0.700 / 1.02±0.01 (без: 0.533–0.861 по слоях)» — та же старая версия → обновить на текущие числа.
7. `docs/paper.md:439` — «0.533–0.861» (старая версия) → 0.533–0.841.
8. `docs/ref-exp.md:386` (блок «Граница вывода») — уже говорит об identity-тавтологии — согласовано, не менять.

## Spec кросс-модельной Kaggle-версии (решение заказчика)

- **Что мерить:** raw (J·E_LᵀE_S без pinv) vs corrected (с pinv(E_SᵀE_S)) на кросс-модельных парах E-2 (4B-якорь → 0.8B-окно), тот же базис и веса (фикс. U128 + uniform, как B1) — цена отбрасывания G⁻¹ там, где оно реально ставится.
- **Что нужно:** 4B cross-model Якобианы (не кэшированы — jcache = single-model 0.8B; прецедент A2 — новый 4B forward → Kaggle). Порядок Kaggle-волн: B2→B3→B6→K1 (ранбук §1).
- **Что даст:** численная цена G⁻¹ в боевом режиме (сейчас — только identity-тавтология); не влияет на снятие «learned W ≠ R».

## Провенанс
- exp3_ablation sha256: 7f740bb0006e887a1661587b9952d910d375e4fde16984356278d0232863ec06
- null_registry sha256: c37de5f874f9232ee7153f2aac2e2a16f4b9206071caa36e2d85a6c8909d1a00
- script_sha256: 2fa67ae706095293dcfd009c1ab3faec6d1776cf33f0e324d11f60436402aaaf
- git_commit: 257842e
- started/finished: 2026-11-29T20:38:37+0300 / 2026-11-29T20:38:56+0300, 18.83s
- log_md5 недоступен — trackio записал log_md5=null (лог /tmp/e3_scope_identity_r2.log не сохранён на момент re-verify; r3: аналогично, trackio config log_md5=null)

## Отчёт о диффе (runbook п.10)
Канон (paper/ref-exp/strayed_experiments/strayed_TZ) не тронут — только заказчик. Свои файлы: скрипт + артефакт + сводка.

B2_DONE
