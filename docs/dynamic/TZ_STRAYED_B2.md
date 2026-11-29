# TZ STRAYED B2 — E-3: identity-скоуп, снятие «learned W ≠ R»

**Ревизия v1.1** (2026-11-29): применено TZ-ревью (PASS): MINOR-1 (числовые
строки канона ref-exp:401/3032, paper:439 — числа СТАРОЙ версии артефакта;
дополнен список §4), MINOR-2 («неактивно» → «вероятно неактивно, замера нет»
в §2.6), NIT-1 (1.002±0.01 в §0 — округление карточки).
**Заметка о машине (2026-11-29, после артефакт-ревью PASS):**
machine_subrevision r1 → **r2** — артефакт-ревью: MINOR-1 (started_at писался
при сборке res, а не от t0 — противоречие с duration_s), MINOR-2 (diff-отчёт —
проза, а не вывод команды; закрытие при коммите), NIT-1 (std-конвенция ddof=0
помечена), NIT-2 (e11c_ref — сплайс двух строк карточки — помечен). Числа
пер-слоевые бит-идентичны r1 (детерминированный диск-стрим). Правила решения
не менялись. Run name: `e3_scope_identity_r2`. Runbook:
`docs/dynamic/STRAYED_RUNBOOK.md`, задача B2 (№21). Карточка E-3 (`docs/strayed_experiments.md`): «третий режим
мерит не то, что заявлено, и всё мерено только в identity-режиме».

## 0. Суть и границы
E-3 (`results/exp3_ablation.json`, N=4, K=32, 24 пары — **все l→l**, 0.8B) —
абляция inverse Gramian в **identity-режиме** ($E_L=E_S$, $J_L=J_S$). Три
плеча: `with_correction` (≈0), `without_correction` (≈0.717),
`random_orthogonal` (1.002±0.007). Карточка E-3:
- (а) **Никакого learned W в E-3 нет**: метрика моста не имеет параметра W;
  «случайная ортогональная R» — это `cos(J·Rᵀ, J)` = косинус матрицы со своим
  случайным поворотом (E[cos]=0 ⇒ gap=1), а **не** сравнение «learned vs
  random карта моста». `1.002±0.01` (округление карточки; точное
  1.002±0.007 — §2.3) — свойство косинуса, не «W ≠ R».
- (б) всё мерено только в identity-режиме; **кросс-модельная** абляция
  (raw vs corrected на E-2-парах, $E_L\ne E_S$) не делалась.
- (в) нарушение «одинаковой статистики» (AGENTS.md #1): corrected
  `threshold=0.0`, raw/random `threshold=1e-6`.

B2 = **док-артефакт + реанализ (disk-only)**: зафиксировать скоуп E-3
(identity-режим), снять «learned W ≠ R» (выдать точные строки заказчику),
привести `random_orthogonal` рядом с нулями N1/N2 (gap ≡ 1.0 = нуль
ортогональности, см. карточку E-11c). Кросс-модельная часть — **только по
решению заказчика (Kaggle)** — spec в сводке.

## 1. Фактические исполняемые правила
- `machine = "e3_scope_identity"`, `machine_subrevision = "r1"`.
- Данные: `results/exp3_ablation.json` (3 плеча × 24 пары l→l; `params`),
  `results/_audit_checks/null_registry.json` (N1/N2), карточки E-3/E-11c
  (`docs/strayed_experiments.md`), `prism/bridge.py` (jacobian_gap, threshold) —
  **только чтение**.
- Не править канон (paper/ref-exp/strayed_experiments/strayed_TZ) — точные
  строки заказчику — в сводке.

## 2. Содержание артефакта `results/e3_scope_identity.json`
1. **Скоуп**: `scope = "identity_regime"` (все 24 пары l→l, $E_L=E_S$,
   $J_L=J_S$); `params` из exp3_ablation.json (model 0.8B, N=4, K=32).
2. **Числа (из exp3_ablation.json, assert)**:
   - `with_correction` (медиана по 24 парам ≈ 5.8e-9; per-layer),
   - `without_correction` (медиана ≈ 0.717; per-layer),
   - `random_orthogonal` (медиана ≈ 1.0002, mean±std ≈ 1.002±0.007; per-layer).
3. **random_orthogonal = нуль**: `random_orthogonal` ≈ 1.002±0.007 =
   **ортогональный нуль** (gap ≡ 1.0 ⇔ cos ≈ 0). Ссылки:
   - `null_registry` N1 (`matrix_cosine_floor_F`, F≈0.005–0.007) и N2
     (`pair_vector_cosine_floor`, 1/√D≈0.031) — косинусные нули, к которым
     сводится gap≈1;
   - карточка E-11c (`strayed_experiments.md`): «`gap = 1.002` — это ровно
     нуль E-3 (`random_orthogonal` L0 = 1.0006, E-1 baseline = 1.0000), а не
     «разрушенный мост»».
   → `null_ref = ["N1_matrix_cosine_floor_F", "N2_pair_vector_cosine_floor"]`
   + `gap_1p0_is_null = true` + `e11c_ref`.
4. **Снятие «learned W ≠ R»**: `learned_W_claim = false` — в E-3 нет
   параметра W; режим `random_orthogonal` = `cos(J·Rᵀ, J)` (свойство косинуса,
   динамический диапазон [0,1]/[0,2], неинвариантность к повороту
   hidden-пространства), **не** сравнение learned vs random карты. Только E-16
   (где W действительно меняется) может показать «W ≠ random».
5. **Кросс-модельная часть**: `cross_model = "not_done"` — raw vs corrected на
   E-2-кросс-модельных парах ($E_L\ne E_S$) не мерено; критичность $G^{-1}$
   утверждена только в вырожденном (identity) случае. **Spec для Kaggle** — в
   сводке (не в артефакте).
6. **Threshold-несогласованность**: `threshold_mismatch = true` (corrected
   `0.0` vs raw/random `1e-6`) — зафиксировано как ограничение (AGENTS.md #1);
   **вероятно** неактивно на текущих данных (замера норм строк J в артефакте
   нет — disk-only; если часть строк J имеет нормы в (0, 1e-6], маски плеч
   различаются и «одинаковая статистика» реально нарушена).
7. **Provenance**: sha256 exp3_ablation.json + null_registry.json,
   script_sha256, git_commit, started/finished.
8. **Self-test** (на синтетике): воспроизвести `random_orthogonal` ≈ 1.0 для
   случайной J и случайной ортогональной R (D=1024, cos(J·Rᵀ,J)≈0 ⇒ gap≈1);
   identity `with_correction` ≈ 0 для произвольной J (проектор $GG^+$);
   assert на источники (exp3 params/плеча).

## 3. Вердикт
`scope_identity_learnedW_removed`: E-3 — identity-скоуп; «learned W ≠ R»
снят (нет W в эксперименте); `random_orthogonal` = ортогональный нуль
(gap≡1.0, N1/N2, E-11c); кросс-модельная абляция — не мерена (Kaggle,
решение заказчика). Числа E-3 публикуются как есть (3 плеча), без «learned W».

## 4. Точные строки для заказчика (канон не правлю)
1. `docs/ref-exp.md:402` — вывод 2 «Learned bridge matrix ≠ случайная
   ортогональная матрица: … learned W даёт loss ≈ 0. Это strong evidence, что
   W выполняет …» → **снять** (в E-3 нет learned W; режим — свойство косинуса).
2. `docs/ref-exp.md:403` — вывод 3 «…Gramian correction убирает bias, а
   learned W убирает rotation» → **снять** «learned W убирает rotation»
   (оставить фактический порядок corrected < raw < random).
3. `docs/ref-exp.md:390` — «Цель: … отличить learned W от случайной
   ортогональной» → **исправить цель** (отличить нечего — W нет).
4. `docs/paper.md:440–441` — «нуль «случайная ортогональная R» = 1.002±0.007 —
   три режима упорядочены corrected < raw < random (E-1, E-3)» → допустить,
   но пометить, что random = **нуль ортогональности** (gap≡1.0), не «W ≠ R».
5. `docs/ref-exp.md:401` — вывод 1 «без него loss 0.700 (L0; 0.533–0.861 по
   24 слоям)» — числа СТАРОЙ версии артефакта (коммит 5256a4c); текущий
   артефакт (HEAD, sha 7f740bb0): L0 = −5.5e-09 / 0.622 / 1.0006, range
   0.533–0.841 → обновить числа.
6. `docs/ref-exp.md:3032` (реестр) — «gap(L0): −1.4×10⁻⁸ / 0.700 / 1.02±0.01
   (без: 0.533–0.861 по слоях)» — та же старая версия → обновить на числа
   текущего артефакта (L0 = −5.5e-09 / 0.622 / 1.0006; range 0.533–0.841).
7. `docs/paper.md:439` — «0.533–0.861» (range без коррекции, старая версия) →
   0.533–0.841 (текущий артефакт).
8. `docs/ref-exp.md:386` (блок «Граница вывода») — уже говорит об
   identity-тавтологии — согласовано, не менять.
(Строки 1–4 сверить grep'ом перед выдачей; номера могут сдвинуться; строки
5–7 — числа, сверить exec'ом с git show 5256a4c и HEAD-версией.)

## 5. Приёмка
1. Артефакт `results/e3_scope_identity.json` — все 8 пунктов §2, JSON строгий
   (`dump_json_atomic`), self-test пройден.
2. Сводка `docs/dynamic/STRAYED_B2_RESULT.md` — вердикт, точные строки
   (§4), **spec кросс-модельной Kaggle-версии** (что мерить: raw vs corrected
   на E-2-кросс-модельных парах; что нужно: 4B cross-model Якобианы — прецедент
   A2), провенанс, маркер `B2_DONE`.
3. Канон не тронут (git diff по канону пуст).

## 6. Запреты / STOP
- Не править канон. Стор не перепускать (exp3_ablation.json, null_registry —
  только чтение).
- Disk-only (без forward). Если exp3_ablation.json повреждён/нет плеч — **STOP**.
- Не утверждать «E-3 подтверждает/опровергает W» — только скоуп + снятие
  формулировки + ссылка на нули.
- CJK-гейт, маркер `B2_DONE`, assert на источники.

B2_TZ_DONE
