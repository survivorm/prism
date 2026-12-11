# T0.8 — v_tangent period-p: локализация T0.1-плато (пререгистрация r2)

Дата: 17.11.2026. Статус: ПРЕ-РЕГИСТРАЦИЯ r2 (ревизия r1: (1) самокоррекция supervisor —
смок драфта показал инверсию r1-метрики frac_narrow; (2) ревью r1 — по итогам внешнего
ревью). Канон: `prism/field.py` (sha256: `bcc607c561f95e3ed7aaf07677d088159aeb572b804c2f32fc9c5f4c26396532`,
закреплён в G1' артефакта T0.1; гейт G5b в скрипте).
Сторона: **v_tangent|L23** — v̂ (ортогональный остаток `vpath`, tangent_frame = u_t).
Не смешивать с du_unit/h_raw (T0.3/T0.6/T0.7 — все на du_unit).

## Самокоррекция r1 → r2 (дизайн-баг, найден смоком драфта)
r1-метрика `frac_narrow = peak3/S_doc` — отношение средних, не доля: на плоском плато
(rho_Tk ≈ L по всем 88 лагам) peak3/S_doc ≈ **1**, а на узкой линии — **≫1** (смок: loopy-док,
p_vt=4: 240). Пороги r1 (narrow: ≥0.5; broad: <0.25) были **инверсны** и избыточны: детект
T0.3 (ρ(p)≥0.9 И ρ(2p)≥0.81) находит только сильные линии, и для любого детектированного дока
line-ratio автоматически велик (ρ≈0.9 при S_doc≈0.005 → ~180). **Замена:** primary =
**детект-рейт** (arm-уровень, binomial vs dir-matched false-detection rate) +
**line_ratio** (descriptive/guard, median per arm); peak3/p_peak убраны из estimand'ов.

## 1. Вопрос (T0.1, открытая часть)
T0.1: P4-клетка (v_tangent, 51 clean-док): plateau k≥9, **est 0.00194**, CI [0.00069, 0.00338],
null E −0.00222, p_perm 0.0164. Локализация по k не делалась (T0.3/T0.5 — на du_unit;
спектр v_tangent не мерился). T0.8: **структура k≥9-плато v_tangent — узкие period-p линии
(как loopy du_unit T0.3) или широкая структура?**

## 2. Estimator'ы (per-doc, v_tangent|L23, ACF k≤96)
1. `S_doc` = mean_{k=9..96} (rho_Tk(k) − f_dc) — **T0.1 P4 per-doc статистика verbatim**
   (анкор G1). rho_Tk = c(k)/Σ_{t<N−k}‖x_t‖² (T-норм, поле `acf_moments`, field.py).
2. `p_vt` = `detect_period(rho, K=96, thr=0.9, hthr=0.81)` — **вербати T0.3**
   (AT0_3_area.py:405): p = наименьший k≥2 с rho(k)≥0.9 И rho(2k)≥0.81; K=96 ⇒ p∈2..48.
   (rho — c(k)/c(0) нормировка, та же, что в T0.3.)
3. `line_ratio` = (rho_Tk(p_vt) − f_dc) / S_doc — только при p_vt ∧ S_doc > 0 (иначе None).
   Плоское плато: ≈1. Узкая линия: ≫1 (детект-доки: ≥~50). Descriptive + guard-роль в вердикте.
4. `k*` = argmax_{k∈[9,96]} rho_Tk(k) (первый при равенстве); `R_acf(k*)` = rho_Tk(k*)/
   max(mean(rho_Tk(k*−1), rho_Tk(k*+1)), 1e-9) — узость max-лаг (T0.6-C1-аналог в ACF-домене).
   Описательная: медиана per arm + сравнение с null-p99 (без вердикт-роли).

## 3. Пулы (81 док = 96 − 15; оба рука disjoint)
- **arm A (30, референс «loop channel»)**: loopy-detected T0.3 (p-map из
  `results/AT0/AT0_3_AREA.json`, sha16 `8fe61affb13b443f`; p 7..32). Все N_vt=383 → K=96.
  degen-доки T0.1 (43 = loopy 41 + remainder 2) — **закрытый цикл** (scope-факт: degen =
  loopy ∪ remainder; верифицируется G2: любой nondegen-док ∉ arm A).
- **arm B (51, primary «clean pool»)**: P4-пул T0.1 = nondegen ∩ (K_vt=K_dh=K_du=96).
  **100% clean-классов T0.3** (per_doc T0.3: 53 clean + 2 remainder; ни одного loopy) —
  disjoint с arm A by construction (верифицируется G4).
- SMOKE: arm A[:2] + arm B[:1], B=19, без анкорных гейтов (G1–G3, G5, G6).

## 4. Null'ы (первичный уровень: per-doc, как в T0.1 G10; мультипликативность не заявляется)
1. **dir-matched (первичный)**: G ~ N(0,I) per row, unit-нормы (строки V — unit'ны ⇒
   нормы/маргиналы сохранены, направления рандом — content-matched null по paper §6 п.23;
   operator-null неприменим: оператора нет, это чистый data-функционал). B=199 на док.
   Сиды: `2026 + doc_idx·1009 + s` (sorted(81), конвенция T0.6/T0.7). На каждом суррогате:
   S_null, p_detect (тот же detect_period), line_ratio_null (при p_vt дока, S_null > 0),
   k*_null, R_acf(k*_null). Band-ACF (k≤96) — тождественна acf_moments (гейт G6, бит-чек
   на 3 дока × 1 сид).
2. **pair-block (вторичный, механический)**: verbatim T0.1 P4 (`_perm_stat`, blk=2,
   сиды `(s+1)·1009 + i`, где **i = индекс в sorted(53 nondegen) (T0.1 pool5)** — T0.1
   считает null-матрицу по 53 nondegen и `_null_sel` выбирает 51 строк; воспроизведено
   bit-eq супервизором 17.11) — только arm B, только S_pb.
   Должна **бит-в точности** воспроизвести финальный T0.1 (T0_ACCOUNTING.json, NNULL=199):
   G1b: E = −0.002227762750210529, p_perm = 0.005 (нужно: store 1af1e9f3c1f14ba8 несёт
   СТАРЫЙ r4-снимок — E −0.0022211 / p 1/61 — не использовать; est/CI в store и финальном
   совпадают).

## 5. Гейты (fail-loud, до вердикта)
- G1: P4-анкор: per-doc S_doc (51) == store (abs diff < 1e-12); est_median/CI bit-eq
  (0.0019385052599123764 / [0.0006869265851350281, 0.003384692508133957]; boot: seed 117,
  B=1000, resample-by-doc — вербати T0.1 boot_diffs).
- G1b: pair-block null (arm B, сиды по pool5=53 nondegen) бит-в точности = финальный T0.1
  (E = −0.002227762750210529, p_perm = 0.005; T0_ACCOUNTING.json, NNULL=199).
- G2: du_unit p-map (все 96 доков, detect_period verbatim) бит-идентичен T0.3
  (30 detected, p 7..32; остальные 66 → None).
- G3: v_tangent ACF (rho, rho_Tk, f_dc, r) == store per_doc (abs diff < 1e-12, arm B,
  поле-в-поле).
- G4: |arm A| = 30, |arm B| = 51, disjoint.
- G5: sha256 `AT0_3_AREA.json` начинается с `8fe61affb13b443f` (полный — в манифесте).
- G6: band_acf == acf_moments (3 дока × 1 сид, max|diff| < 1e-12).

## 6. Вердикты (записаны до прогона)
Детект-значимость arm: n_det (доки с p_vt) vs false-detection rate dir-matched (per-doc
доля, средний по arm) — двусторонний binomial (точный, math.comb; p0=0 ⇒ p = 0 при
n_det ≥ 1, p = 1 при n_det = 0), α = 0.05. line_ratio arm: медиана по докам с p_vt
(None-доки исключены; arm без детектов → None).

- **(a) LOOP_CHANNEL**: arm A значим ∧ median line_ratio_A ≥ 5 ∧ arm B незначим.
  Чтение: v_tangent-линии живут в loop-канале; clean-плато — широкое.
- **(b) NON_SPECIFIC_NARROW**: arm B значим ∧ median line_ratio_B ≥ 5 (arm A — любой).
  Чтение: линии в clean-пуле — не loop-specific.
- **(c) BROAD**: arm B незначим ∧ не (b).
  Чтение: k≥9-плато v_tangent — широкая структура (T0.1 подтверждается как «не линии»).
- Иначе: **NOT_RESOLVED** (вердикт не выносится; факты — в артефакте; щель партиции
  фиксируется в отчёте — прецедент AT3 F1).

## 7. Отчёт и артефакты
`experiments/at0/AT0_8_vtanp.py` → `results/AT0/AT0_8_VTANP.json` (claim: вердикт, гейты,
per-doc, arm-агрегаты, суррогат-суммарии; gitignored) + `_store.json` (полные
распределения суррогатов) + `_manifest.json` (sha256: артефакт, store, скрипт, T0.1-store,
T0.3, field.py, лог). `logs/AT0_8_run.log`. Отчёт: `docs/AT0_8_results.md` (числа,
сверка с T0.1/T0.3, интерпретация по пре-регу, границы). **trackio**: `at0_8_vtanp_r2`
(обязателен, AGENTS: CPU-прогон; имя = ревизия пре-рега). MARKERS.md: M12 (имена метрик r2).

## 8. Границы (не менять)
- Канон field.py — file-pinned import; detect_period — вербати T0.3; pair-block — вербати
  T0.1. Не выносить в общий модуль (одноразовая клетка).
- paper.md — не трогать (правило: без явной директивы).
- T0.3/T0.6/T0.7 артефакты — read-only.
- Интерпретация = только по §6; «механизм»-выводы запрещены (конвенция T0).
