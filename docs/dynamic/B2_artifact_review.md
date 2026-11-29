# B2_artifact_review — STRAYED B2 (E-3: identity-скоуп, снятие «learned W ≠ R»)

Ревьюер: prism-reviewer (внешний). Протокол: только чтение + exec-проверки, без
мутаций. Дата: 2026-11-29. Объект: `experiments/_audit_checks/b2_e3_scope_identity.py`
+ `results/e3_scope_identity.json` + `docs/dynamic/STRAYED_B2_RESULT.md` (по
`docs/dynamic/B2_artifact_review_prompt.md`; TZ v1.1 + runbook B2/№21).

## Провенанс (sha256 на момент ревью)

- `results/e3_scope_identity.json` (артефакт): 1789fb9c2be09c6fd646082563f20e14d938057c058580aa6cc783e13d061304
- `experiments/_audit_checks/b2_e3_scope_identity.py`: 2b959d65910e09e95fe18a55939e46a5b81a4f25ba2bec1cf15b195da47c9b49 (= script_sha256 артефакта ✓)
- `docs/dynamic/STRAYED_B2_RESULT.md`: d014d39e95cb855064989147e3615ce9260e5b953d9e58210f603a0cb774a191
- `docs/dynamic/TZ_STRAYED_B2.md`: c5a06c5e125f022a244c4ef8615840f83f323e83cbd59a5500e67c0ac716b393 (v1.1 ✓)
- `results/exp3_ablation.json`: 7f740bb0006e887a1661587b9952d910d375e4fde16984356278d0232863ec06 (= обязательный sha ТЗ ✓ = provenance артефакта ✓ = сводка ✓; файл не менялся с 11-05, be732ea)
- `results/_audit_checks/null_registry.json`: c37de5f874f9232ee7153f2aac2e2a16f4b9206071caa36e2d85a6c8909d1a00 ✓
- HEAD: 257842e (2026-11-29 06:49:12 +0300) = `git_commit` артефакта ✓; прогон B2
  (started 07:29:25+0300) — позже HEAD ✓.
- Все 4 файла B2 не закоммичены (untracked; `results/*.json` в .gitignore:47) —
  штатное pre-ревью состояние, коммит — после ревью.

## VERDICT: PASS (MAJOR 0, MINOR 2, NIT 2)

Числа, скоуп и вердикт подтверждены exec'ом; оба MINOR — бухгалтерия
(провенанс started_at, формат diff-отчёта), не касаются чисел и вердикта —
закрыть в r2-артефакте / при коммите.

## Чек-лист

1. **Скоуп — ✓.** exp3_ablation.json: params = {model: Qwen/Qwen3.5-0.8B,
   n_samples: 4, K: 32, max_length: 64, min_length: 32} (exec); 24 пары, ВСЕ
   l→l (identity=True для всех трёх плеч, exec: n=24 identity=True ×3, key-наборы
   совпадают); артефакт `scope.scope = identity_regime`, params дословно = params
   источника. per_layer артефакта = значениям exp3_ablation.json ПОБИТОВО
   (exec: per_layer identical: True ×3).

2. **Числа плеч — ✓ (per_layer + агрегаты, exec-пересчёт):**
   - with_correction: L0 = −5.497136745802322e-09 (= якорь −5.497e-09 ✓);
     max abs = 9.3378e-08 (= якорь 9.34e-08 ✓); median = 5.8434e-09 (= якорь
     5.84e-09 ✓).
   - without_correction: L0 = 0.62245824188 (= 0.6225 ✓); range =
     [0.5332119, 0.8408694] (= 0.533–0.841 ✓); median = 0.7165937 (= ≈0.717 ✓).
   - random_orthogonal: L0 = 1.0006334 (= 1.0006 ✓); mean = 1.0016850
     (= 1.0017 ✓); median = 1.0001972 (= ≈1.0002 ✓); range = [0.9883358,
     1.0150906] (= 0.9883–1.0151 ✓); std = 0.0070178 (см. NIT-1 про ddof).
   Все агрегаты артефакта совпали с моим независимым пересчётом (np.median/
   mean/std/min/max) — расхождений нет.

3. **random_orthogonal = нуль — ✓.** `gap_1p0_is_null = true`; null_ref =
   [N1_matrix_cosine_floor_F, N2_pair_vector_cosine_floor]; null_values: N1 =
   0.007635590/0.005804543/0.005439927 (exec из null_registry.json — дословно;
   округления 0.00764/0.00580/0.00544 ✓), N2 = 0.03125 = 1/√1024 ✓ (assert в
   скрипте: n2 == 1/np.sqrt(1024)). Self-test: mean_50 = −0.016629,
   |mean| = 0.0166 < 10·sd_теор = 0.055243 ✓; std_50 = 0.0047935,
   |std−теория| = 0.000731 < 2·sd_теор = 0.011049 ✓; теория 1/√(32·1024) =
   0.0055243 (пересчитано ✓). Identity-цепочка: identity_proj_err = 5.329e-15 <
   1e-6 ✓. e11c_ref — см. NIT-2 (сплайс двух строк одной карточки, числа
   вербальные: strayed_experiments.md:755/757).

4. **Снятие «learned W ≠ R» — ✓.** `learned_W_claim = false`. prism/bridge.py
   `jacobian_gap`: параметра W нет — цепочка J_L @ E_L^T @ E_S @ (E_S^T @ E_S)^-1
   (docstring bridge.py:27-28, сигнатура без W ✓). exp3_ablation.py:73-100
   (`jacobian_gap_random`): `J_rand = J @ R.T` (~:90) и
   `_weighted_cosine_loss(J_rand, J, probs_L, mask)` (~:98) ✓ — режим =
   cos(J·Rᵀ, J). Карточка E-3 (а) (strayed_experiments.md:396-404): «последнее
   может показать только E-16 (где W действительно меняется)» ✓ —
   «только E-16» согласовано.

5. **Кросс-модельная часть — ✓.** Артефакт: `cross_model.cross_model =
   not_done`. Сводка содержит spec: «Что мерить» (raw vs corrected на
   E-2-кросс-модельных парах, фикс. U128 + uniform как B1), «Что нужно» (4B
   cross-model Якобианы; jcache = single-model 0.8B; прецедент A2 — новый 4B
   forward → Kaggle; порядок Kaggle-волн B2→B3→B6→K1 — сверено с runbook:86
   «Порядок: B2 → B3 → B6 → K1.» ✓), «Что даст» (цена G⁻¹ в боевом режиме).

6. **Threshold-несогласованность — ✓.** Артефакт: `threshold_mismatch = true`,
   detail «corrected 0.0 (bridge.py:18) vs raw/random 1e-6 (exp3_ablation.py:
   36/76)» — exec-сверка: bridge.py:18 `threshold: float = 0.0` ✓,
   exp3_ablation.py:36 `threshold: float = 1e-6` ✓, :76 `threshold: float = 1e-6`
   ✓. `active_on_current_data = null` (None в JSON) ✓ + note «вероятно
   неактивно (… disk-only — замера нет)» — формулировка MINOR-2 TZ v1.1
   (не факт) ✓, совпадает с TZ §2.6 (строка 68: «вероятно неактивно на текущих
   данных (замера норм строк J в артефакте…»).

7. **Строки для заказчика (8 строк, §4 TZ v1.1) — ✓ (все grep'ом по текущим
   файлам):**
   - ref-exp:386 — блок «Граница вывода (аудит strayed-exp): identity-тест
     тавтологичен…» ✓ (не менять — согласовано ✓).
   - ref-exp:390 — «Цель: … отличить learned W от случайной ортогональной» ✓.
   - ref-exp:401 — «без него loss 0.700 (L0; 0.533–0.861 по 24 слоям)» ✓
     (числа СТАРОЙ версии ✓).
   - ref-exp:402 — вывод 2 «Learned bridge matrix ≠ случайная ортогональная
     матрица: … learned W даёт loss ≈ 0…» ✓.
   - ref-exp:403 — вывод 3 «…Gramian correction убирает bias, а learned W
     убирает rotation» ✓.
   - ref-exp:3032 — реестр, строка E-3: «gap(L0): −1.4×10⁻⁸ / 0.700 / 1.02±0.01
     (без: 0.533–0.861 по слоях…)</td>» ✓.
   - paper:439 — «без обратного Грамиана 0.533–0.861» ✓.
   - paper:440–441 — «нуль «случайная ортогональная R» = 1.002 ± 0.007 — три
     режима упорядочены corrected < raw < random (E-1, E-3)» ✓.
   - §4 TZ v1.1 содержит ровно эти 8 строк (MINOR-1: числовые 401/3032/paper:439
     в списке ✓). Числовая сверка old vs new (exec, git show 5256a4c vs HEAD):
     old L0 = −1.4460e-08 / 0.6998 / 1.0213, range 0.5332–0.8612 ✓ (сводка:
     «−1.45e-08/0.6998/1.0213, range 0.5332–0.8612» — совпадает); текущий
     −5.497e-09 / 0.6225 / 1.0006, range 0.5332119–0.8408694 ✓ (сводка:
     «−5.5e-09 / 0.622 / 1.0006, range 0.533–0.841» ✓).

8. **Канон не тронут — ✓.** git status --short / git diff --stat HEAD по
   docs/paper.md, docs/ref-exp.md, docs/strayed_experiments.md — пусто (никаких
   M/D). `strayed_TZ.md` в docs/dynamic отсутствует — канонический набор = 3
   файла, все чистые. Сводка: «Канон … не тронут — только заказчик» ✓.

9. **Провенанс — ✓, за вычетом MINOR-1.** sha256 exp3_ablation + null_registry
   = фактические на диске ✓; script_sha256 = файл на диске ✓; git_commit =
   HEAD 257842e ✓; started/finished/duration присутствуют. ПРОБЛЕМА: started_at
   == finished_at == 2026-11-29T07:29:25+0300 при duration_s = 88.33 —
   внутренне непротиворечивы быть не могут (см. MINOR-1).

10. **Скрипт — ✓.** assert-ы соответствуют фактам (проверены поперек моего
    пересчёта: model/K/N, 24 identity-пары, совпадение key-наборов,
    |L0_wc|<1e-7, 0.5<L0_wo<0.75, |L0_ro−1.0006|<1e-3, 1.0<mean<1.02, std<0.02,
    N2==1/√1024 — все проходят); dump_json_atomic из tools/artifact_io.py
    (def dump_json_atomic, artifact_io.py:15 ✓); self-test — детерминирован
    (seed=0), синтетика честно помечена; `print('B2_DONE')` в stdout (последняя
    строка) ✓ + B2_DONE — последняя строка сводки ✓ (tail -1 = B2_DONE);
    CJK-гейт по 4 файлам: grep -nP «[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]» →
    пусто (rc=1) ✓.

11. **Сводка — ✓ по числам и маркеру, ✗ по формату diff-отчёта (MINOR-2).**
    B2_DONE ✓. Spot-check 5 чисел сводка = артефакту (все ✓):
    (1) with L0 −5.5e-09 = −5.497e-09; (2) медиана 5.8e-09 = 5.843e-09;
    (3) without L0 0.6225, range 0.533–0.841; (4) random L0 1.0006,
    mean±std 1.002±0.007 = 1.00169±0.00702 (округление до 3 знаков);
    (5) self-test mean −0.0166 / std 0.0048 / теория 0.0055 / err 5.3e-15.
    sha + git_commit в сводке = артефакту ✓. «git diff --numstat в конце»
    (runbook п.10) — ВМЕСТО вывода команды — проза («Свои файлы: скрипт +
    артефакт + сводка»), см. MINOR-2.

## Замечания

- [MINOR-1] Провенанс: `started_at == finished_at == 2026-11-29T07:29:25+0300`
  при `duration_s = 88.33` — противоречие. Причина в скрипте: `started_at`
  пишется при сборке `res` (ПОСЛЕ ~88-с self-test), а не в момент `t0`;
  фактическое начало = finished − 88.33 s ≈ 07:27:57. Где:
  experiments/_audit_checks/b2_e3_scope_identity.py (блок `'provenance': {...
  'started_at': time.strftime(...)}`) → results/e3_scope_identity.json.
  Чинить: сохранять `time.strftime` от `t0` (или isoformat(t0)) в started_at.
  На числа и вердикт не влияет.
- [MINOR-2] Diff-отчёт (runbook п.10: «git diff --numstat по своим файлам в
  конце сводки»): в сводке проза, не вывод команды. Все 4 файла B2 untracked →
  `git diff --numstat` против HEAD и так пуст, поэтому корректный отчёт —
  `git status --short` по своим файлам (или numstat коммита после коммита).
  Где: docs/dynamic/STRAYED_B2_RESULT.md «## Отчёт о диффе (runbook п.10)».
  Чинить: дописать реальный вывод при коммите. На числа и вердикт не влияет.
- [NIT-1] Конвенция std: артефакт `random_orthogonal.std = 0.0070178` (ddof=0,
  population), а якорь ревью-промта «1.0017±0.0072» соответствует ddof=1
  (пересчёт: 0.0071687). Оба дают «1.002±0.007» при округлении до 3 знаков —
  paper:440 не затрагивается. Пометить конвенцию в поле (std_pop vs std_samp)
  или оставить как есть.
- [NIT-2] `e11c_ref` артефакта — сплайс из ДВУХ строк карточки E-11b/E-11c
  (заголовок :755 «gap = 1.002 — это ровно нуль E-3» + статус :757 «(random_
  orthogonal L0 = 1.0006, E-1 baseline = 1.0000), а не «разрушенный мост»»);
  составная строка дословно в одной строке карточки не существует, но все
  числа вербальны от карточки. Не фабрикация; допустимо с пометкой источника
  (карточка, 2 строки).

## Итог

Все 11 пунктов чек-листа подтверждены exec'ом/грепом; MAJOR — ноль. Числа
плеч, скоуп, null-ссылки, снятие «learned W ≠ R», threshold-факты, 8 строк
заказчика и канон-чистота — без расхождений с фактами на диске. 2 MINOR
(провенанс started_at, формат diff-отчёта) + 2 NIT — закрыть в r2-артефакте
/ при коммите.

VERDICT=PASS
B2_REVIEW_DONE
