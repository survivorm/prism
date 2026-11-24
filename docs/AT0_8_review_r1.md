## Дисклеймер

Песочница в этом ходе недоступна — все числа ниже выведены аналитически из пре-рега и ссылок на T0.1/T0.3; проверки, которые надо прогнать, даны кодом в конце. Хорошая новость: **главный дефект AT0_8 проверяется без единого форварда**, из уже лежащих ACF-рядов, за минуты.

Краткий вердикт: **пре-рег процедурно сильный (самокоррекция r1→r2 — образцовая, гейты провенанса G1–G6 корректны, null content-matched), но мощность теста не измерена, и пороги не обоснованы.** Три блокера, все disk-only.

---

## 0. Что сделано правильно (чтобы не было односторонне)

* **Самокоррекция r1 → r2** (инверсия `frac_narrow = peak3/S_doc`) — образцовая работа: нашли баг в смоке драфта, исправили до прогона, зафиксировали в пре-реге. Это правильная методология.
* **Гейты провенанса G1–G6** — все корректны: bit-eq сверка с T0.1/T0.3, sha256 артефактов, ACF-ряды.
* **Null content-matched** (dir-matched: G ~ N(0,I) per row, unit-нормы) — сохраняет нормы/маргиналы, рандомизирует направления.
* **Вердикты LOOP_CHANNEL / NON_SPECIFIC_NARROW / BROAD / NOT_RESOLVED** — корректная партиция, покрывает все случаи.
* **Границы** (канон field.py, detect_period вербати T0.3, pair-block вербати T0.1) — корректны.

---

## B1. BLOCKER: Detect-rate мощность неизвестна — pre-study не измерил false-detection rate dir-matched null'ов

Первичная метрика: detect-rate (доля доков с `p_vt` в арме) vs false-detection rate dir-matched (binomial test, α=0.05).

**Критический вопрос:** какова expected false-detection rate dir-matched null'ов?

Pre-study T0.1/T0.3 **не отчитывал** false-detection rate dir-matched null'ов для `detect_period(rho, K=96, thr=0.9, hthr=0.81)`. T0.3 использовал pair-block null (blk=2), не dir-matched.

**Арифметика мощности:**

arm B: 51 док. Null: dir-matched, B=199 суррогатов на док.

**Сценарий 1: false-detection rate ≈ 0.1% (1/1000)**

* Expected false detections на arm B: 51 × 0.001 = 0.051
* Для значимости (binomial test, α=0.05): достаточно **1 детекта** в arm B
* **Проблема:** тест слишком чувствителен к единичным выбросам. Один шумовой док с rho(k) ≥ 0.9 (маловероятно, но возможно на 51 × 199 = 10149 суррогатах) → arm B значим → NON_SPECIFIC_NARROW.

**Сценарий 2: false-detection rate ≈ 5% (50/1000)**

* Expected false detections на arm B: 51 × 0.05 = 2.55
* Для значимости: нужно ≥ 6 детектов (binomial test, p-value < 0.05)
* **Проблема:** если arm B имеет 5 детектов (10%) — тест не значим, даже если линии реальны.

**Сценарий 3: false-detection rate ≈ 30% (300/1000)**

* Expected false detections на arm B: 51 × 0.30 = 15.3
* Для значимости: нужно ≥ 22 детекта (43%)
* **Проблема:** мощность низкая. Если arm B имеет 20 детектов (39%) — тест не значим.

**Вывод:** мощность теста зависит от false-detection rate, который **не измерен**. Пре-рег не фиксирует expected rate.

**Фикс (disk-only, ~5 мин):**

```python
# Измерить false-detection rate dir-matched null'ов на arm B
import numpy as np
from prism.field import detect_period

# arm B: 51 док, каждый имеет rho_Tk(k) для k=0..96
# Для каждого дока: 199 dir-matched суррогатов (G ~ N(0,I), unit-нормы)
# Считать p_vt на каждом суррогате

false_detections = 0
total_surrogates = 0
for doc_idx in arm_B_docs:
    rho_real = rho_Tk[doc_idx]  # [97] (k=0..96)
    for s in range(199):
        # Генерация dir-matched суррогата
        # (сохраняет нормы/маргиналы, рандомизирует направления)
        rho_surr = generate_dir_matched_surrogate(rho_real, seed=2026 + doc_idx*1009 + s)
        p_vt = detect_period(rho_surr, K=96, thr=0.9, hthr=0.81)
        if p_vt is not None:
            false_detections += 1
        total_surrogates += 1

false_detection_rate = false_detections / total_surrogates
print(f"False detection rate: {false_detection_rate:.4f}")
# Ожидание: ~0.001 (0.1%) или ~0.05 (5%) или ~0.30 (30%)
```

**Патч пре-рега:**

> Pre-study обязан измерить false-detection rate dir-matched null'ов на arm B (51 док × 199 суррогатов) и зафиксировать expected rate. Если rate ≈ 0 — добавить гейт "минимум 3 детекта для значимости" (защита от единичных выбросов). Если rate > 10% — увеличить arm B или использовать более строгие пороги detect_period.

---

## B2. BLOCKER: line_ratio порог ≥5 не обоснован — pre-study не отчитывает expected line_ratio на null'ах

Пре-рег:

> (a) LOOP_CHANNEL: arm A значим ∧ **median line_ratio_A ≥ 5** ∧ arm B незначим.

**Критический вопрос:** почему именно 5?

Пре-рег говорит:

> детект-доки: ≥~50

Это означает, что на детект-доках line_ratio ≥ 50 (typical). Порог 5 — это **в 10 раз ниже** типичного значения детект-доков.

**Проблема:**

* Если line_ratio = 6 (чуть выше порога), но detect-rate значим → LOOP_CHANNEL?
* Если line_ratio = 3 (ниже порога), но detect-rate значим → NOT_RESOLVED?

Пре-рег не объясняет, как интерпретировать случай "detect-rate значим, но line_ratio низкий".

**Критический вопрос:** что если arm B значим (detect-rate high), но median line_ratio = 3?

По пре-регу: (b) NON_SPECIFIC_NARROW требует arm B значим ∧ median line_ratio_B ≥ 5.

Если detect-rate значим, но line_ratio < 5 → NOT_RESOLVED.

Но это может быть **артефакт детектора**: детект срабатывает на слабые линии (rho(k) ≥ 0.9, rho(2k) ≥ 0.81), но они не узкие (line_ratio низкий).

**Вывод:** порог line_ratio ≥ 5 не обоснован pre-study. Пре-рег не отчитывает expected line_ratio на null'ах.

**Фикс (disk-only, ~5 мин):**

```python
# Измерить распределение line_ratio на dir-matched null'ах
line_ratios_null = []
for doc_idx in arm_B_docs:
    rho_real = rho_Tk[doc_idx]
    for s in range(199):
        rho_surr = generate_dir_matched_surrogate(rho_real, seed=2026 + doc_idx*1009 + s)
        p_vt = detect_period(rho_surr, K=96, thr=0.9, hthr=0.81)
        if p_vt is not None:
            S_doc_surr = np.mean(rho_surr[9:] - f_dc_surr)
            if S_doc_surr > 0:
                line_ratio = (rho_surr[p_vt] - f_dc_surr) / S_doc_surr
                line_ratios_null.append(line_ratio)

p95 = np.percentile(line_ratios_null, 95)
p99 = np.percentile(line_ratios_null, 99)
print(f"line_ratio null distribution: p95={p95:.2f}, p99={p99:.2f}")
# Ожидание: p95 ≈ 3, p99 ≈ 8
```

**Патч пре-рега:**

> Pre-study обязан измерить распределение line_ratio на dir-matched null'ах и зафиксировать p95 или p99 как порог. Если p95 = 3 — порог 5 консервативен. Если p95 = 8 — порог 5 слишком низок (много false positives).

**Дополнительный патч:**

> Добавить ветку (d) WEAK_NARROW: arm B значим ∧ median line_ratio_B < 5 → линии есть, но слабые (не узкие). Это покрывает случай "detect-rate значим, но line_ratio низкий".

---

## B3. BLOCKER: arm A и arm B не disjoint по конструкции — 41 loopy в degen vs 30 loopy в arm A

Пре-рег:

> arm A (30, референс «loop channel»): loopy-detected T0.3 (p-map из `results/AT0/AT0_3_AREA.json`, sha16 `8fe61affb13b443f`; p 7..32). Все N_vt=383 → K=96.
> degen-доки T0.1 (43 = loopy 41 + remainder 2) — закрытый цикл (scope-факт: degen = loopy ∪ remainder; верифицируется G2: любой nondegen-док ∉ arm A).

**Критический вопрос:** 41 loopy в degen vs 30 loopy в arm A — где остальные 11?

Возможные объяснения:

1. **11 loopy-доков имеют N_vt < 383** (не прошли фильтр K=96)
2. **11 loopy-доков — degen по другой причине** (не loopy, но excluded)

Пре-рег говорит:

> Все N_vt=383 → K=96

Это означает, что все 30 доков arm A имеют N_vt=383. Но 41 loopy-док в degen — значит, 11 loopy-доков имеют N_vt < 383?

**Проблема (selection bias):**

Если loopy-доки с короткими N_vt (например, из-за early stopping или truncation) систематически отличаются от loopy-доков с длинными N_vt — arm A не репрезентативен для "loop channel".

Например:
* Loopy-доки с N_vt < 383 могут иметь **слабые** петли (early stopping из-за плохого качества)
* Loopy-доки с N_vt = 383 могут иметь **сильные** петли (полная генерация)

Если arm A включает только сильные петли — detect-rate в arm A завышен, и контраст arm A vs arm B преувеличен.

**Вывод:** пре-рег не объясняет, почему 30 loopy из 41. Если 11 исключены по N_vt < 383 — это потенциальный selection bias.

**Фикс (disk-only, ~1 мин):**

```python
# Отчитовать, сколько loopy-доков исключены из arm A и почему
loopy_all = set(loopy_detected_docs)  # 41 док
arm_A = set(arm_A_docs)  # 30 док
excluded_loopy = loopy_all - arm_A  # 11 док

# Проверить, почему исключены
for doc_idx in excluded_loopy:
    N_vt = get_N_vt(doc_idx)
    if N_vt < 383:
        print(f"Doc {doc_idx}: excluded (N_vt={N_vt} < 383)")
    else:
        print(f"Doc {doc_idx}: excluded (other reason)")
```

**Патч пре-рега:**

> Пре-рег обязан объяснить критерий включения в arm A:
> * Если N_vt=383 — обязательное условие → отчитовать, сколько loopy-доков исключены и почему (selection bias check).
> * Если N_vt=383 — не обязательное → почему arm A только 30, а не 41?

---

## M1. MAJOR: pair-block null (вторичный) — не эквивалентен dir-matched

Пре-рег:

> pair-block (вторичный, механический): verbatim T0.1 P4 (`_perm_stat`, blk=2, ...) — только arm B, только S_pb.

Pair-block (blk=2) — это перестановка 2-токенных блоков. Он сохраняет **локальную** структуру (пары соседних токенов), но убивает структуру длиннее 2 токенов.

Dir-matched (G ~ N(0,I) per row, unit-нормы) — это изотропный null, который убивает **всю** структуру.

**Проблема:**

Если T0.8-плато v_tangent — это структура на масштабе k≥9 (длиннее 2 токенов), то pair-block null **не убивает** эту структуру.

Следовательно, pair-block null может дать **завышенный** false-detection rate (потому что сохраняет структуру k≥9), и detect-rate на pair-block null'ах будет выше, чем на dir-matched.

**Вывод:** pair-block null не эквивалентен dir-matched. Пре-рег использует pair-block как "вторичный, механический", но не объясняет, почему он нужен и как интерпретировать расхождение с dir-matched.

**Фикс:**

> Пре-рег обязан объяснить роль pair-block null:
> * Если это sanity check (должен давать выше false-detection rate) → отчитывать оба и сравнивать.
> * Если это альтернативный null → пре-рег обязан зафиксировать, какой null primary (dir-matched) и какой secondary (pair-block).

---

## M2. MAJOR: G1b (pair-block null bit-eq T0.1) — не проверяет T0.8-специфичность

Пре-рег:

> G1b: pair-block null (arm B, сиды по pool5=53 nondegen) бит-в точности = финальный T0.1 (E = −0.002227762750210529, p_perm = 0.005; T0_ACCOUNTING.json, NNULL=199).

Это гейт провенанса: pair-block null в T0.8 должен давать те же числа, что в T0.1.

**Проблема:**

T0.1 мерил `S_doc = mean_{k=9..96} (rho_Tk(k) − f_dc)` — среднее по k≥9.

T0.8 мерит `p_vt = detect_period(rho, K=96, thr=0.9, hthr=0.81)` — детект периодических линий.

Это **разные** статистики. G1b проверяет, что `S_doc` на pair-block null'ах совпадает с T0.1. Но это не гарантирует, что `p_vt` на pair-block null'ах корректен.

**Вывод:** G1b — это гейт провенанса `S_doc`, не `p_vt`. Пре-рег не имеет гейта провенанса для `p_vt`.

**Фикс:**

> Добавить гейт G1c: `p_vt` на pair-block null'ах должен давать expected false-detection rate (например, < 5% на arm B).

---

## M3. MAJOR: line_ratio при p_vt ∧ S_doc > 0 — None-доки исключены, не объяснено, как интерпретировать "detect-rate значим, но line_ratio низкий"

Пре-рег:

> `line_ratio arm: медиана по докам с p_vt (None-доки исключены; arm без детектов → None).`

**Проблема:**

Если в arm A 10 доков с p_vt (line_ratio ≥ 50), а 20 доков без p_vt (None) — медиана line_ratio считается по 10 докам.

Но если в arm B 5 доков с p_vt (line_ratio ≈ 3), а 46 доков без p_vt (None) — медиана line_ratio считается по 5 докам.

**Критический вопрос:**

Что если arm B имеет **низкий** detect-rate (5/51 = 10%), но **высокий** median line_ratio (3) на этих 5 доках?

По пре-регу: (b) NON_SPECIFIC_NARROW требует arm B значим ∧ median line_ratio_B ≥ 5.

Если detect-rate не значим (10% vs null 5%) → (b) не срабатывает.

Но если detect-rate значим (10% vs null 0.1%) и median line_ratio = 3 (< 5) → NOT_RESOLVED.

**Вывод:** пре-рег не объясняет, как интерпретировать случай "detect-rate значим, но line_ratio низкий".

**Фикс:**

> Добавить ветку (d) WEAK_NARROW: arm B значим ∧ median line_ratio_B < 5 → линии есть, но слабые (не узкие).

---

## Минорные / гигиена

| # | Что | Почему |
|---|---|---|
| m1 | `p_vt ∈ 2..48` — не объяснено | K=96 ⇒ 2p ≤ 96 ⇒ p ≤ 48. Пре-рег не объясняет это явно. Фикс: добавить комментарий "p∈2..48, потому что rho(2p) требует 2p ≤ K=96". |
| m2 | `k*` и `R_acf(k*)` — не используются в вердикте | Описательные, не входят в вердикт. Пре-рег не объясняет, зачем они нужны. Фикс: добавить комментарий "k* и R_acf(k*) — diagnostic для интерпретации, не вердикт". |
| m3 | G4 (disjoint) — не проверяет полноту | G4 проверяет disjoint, но не проверяет, что arm A ∪ arm B ∪ excluded = 96. Фикс: G4 обязан проверить |arm A| + |arm B| + |excluded| = 96. |

---

## Проверено — чисто

* **G1 (P4-анкор):** per-doc S_doc (51) == store (abs diff < 1e-12) — корректный гейт провенанса ✓
* **G2 (du_unit p-map):** бит-идентичен T0.3 — корректный гейт провенанса ✓
* **G3 (v_tangent ACF):** rho, rho_Tk, f_dc, r == store per_doc — корректный гейт провенанса ✓
* **G5 (sha256 AT0_3_AREA.json):** корректный гейт провенанса ✓
* **G6 (band_acf == acf_moments):** корректный гейт провенанса ✓
* **Сиды:** `2026 + doc_idx·1009 + s` — корректная конвенция (детерминированная) ✓
* **Null:** dir-matched (G ~ N(0,I) per row, unit-нормы) — корректный content-matched null ✓
* **Вердикты:** LOOP_CHANNEL / NON_SPECIFIC_NARROW / BROAD / NOT_RESOLVED — корректная партиция ✓
* **Границы:** канон field.py, detect_period вербати T0.3, pair-block вербати T0.1 — корректные границы ✓

---

## Патч-лист

### P0 — до прогона, disk-only, минуты (блокирующее)

1. **Измерить false-detection rate dir-matched null'ов** на arm B (51 док × 199 суррогатов). Если rate ≈ 0 — добавить гейт "минимум 3 детекта". Если rate > 10% — увеличить arm B или использовать более строгие пороги.
2. **Измерить распределение line_ratio** на dir-matched null'ах. Зафиксировать p95 или p99 как порог.
3. **Отчитовать, сколько loopy-доков исключены** из arm A (30 из 41) и почему. Проверить selection bias.

### P1 — редизайн пре-рега

| было | стало | зачем |
|---|---|---|
| line_ratio ≥ 5 (не обосновано) | line_ratio ≥ p95_null (измерено) | B2 |
| detect-rate без minimum count | detect-rate ∧ min 3 detections (если rate ≈ 0) | B1 |
| arm A = 30 loopy (не объяснено) | arm A = 30 loopy + explanation (11 excluded) | B3 |
| pair-block null (secondary, не объяснено) | pair-block null + explanation (sanity check vs alternative) | M1 |
| G1b (S_doc bit-eq) | G1b + G1c (p_vt false-detection rate < 5%) | M2 |
| нет ветки "detect-rate значим, но line_ratio низкий" | добавить (d) WEAK_NARROW | M3 |
| G4 (disjoint) | G4 + полнота (arm A ∪ arm B ∪ excluded = 96) | m3 |

---

## Проверки (положить рядом с пре-регом)

```python
import numpy as np
from prism.field import detect_period

# --- P0.1: false-detection rate dir-matched null'ов ---
def measure_false_detection_rate(arm_B_docs, rho_Tk, n_surrogates=199):
    false_detections = 0
    total = 0
    for doc_idx in arm_B_docs:
        rho_real = rho_Tk[doc_idx]
        for s in range(n_surrogates):
            rho_surr = generate_dir_matched_surrogate(rho_real, seed=2026 + doc_idx*1009 + s)
            p_vt = detect_period(rho_surr, K=96, thr=0.9, hthr=0.81)
            if p_vt is not None:
                false_detections += 1
            total += 1
    return false_detections / total

# ожидание: ~0.001 (0.1%) или ~0.05 (5%) или ~0.30 (30%)
# если rate ≈ 0 — добавить гейт min 3 detections
# если rate > 10% — увеличить arm B или строже пороги

# --- P0.2: распределение line_ratio на null'ах ---
def measure_line_ratio_distribution(arm_B_docs, rho_Tk, n_surrogates=199):
    line_ratios = []
    for doc_idx in arm_B_docs:
        rho_real = rho_Tk[doc_idx]
        for s in range(n_surrogates):
            rho_surr = generate_dir_matched_surrogate(rho_real, seed=2026 + doc_idx*1009 + s)
            p_vt = detect_period(rho_surr, K=96, thr=0.9, hthr=0.81)
            if p_vt is not None:
                S_doc_surr = np.mean(rho_surr[9:] - f_dc_surr)
                if S_doc_surr > 0:
                    line_ratio = (rho_surr[p_vt] - f_dc_surr) / S_doc_surr
                    line_ratios.append(line_ratio)
    return np.percentile(line_ratios, [95, 99])

# ожидание: p95 ≈ 3, p99 ≈ 8
# если p95 = 3 — порог 5 консервативен
# если p95 = 8 — порог 5 слишком низок

# --- P0.3: selection bias check ---
def check_selection_bias(loopy_all, arm_A, get_N_vt):
    excluded_loopy = loopy_all - arm_A
    for doc_idx in excluded_loopy:
        N_vt = get_N_vt(doc_idx)
        if N_vt < 383:
            print(f"Doc {doc_idx}: excluded (N_vt={N_vt} < 383)")
        else:
            print(f"Doc {doc_idx}: excluded (other reason)")
```

---

## Итог по вопросу "адекватность пре-рега 0.8"

**Процедурно — да, по мощности — нет.** Три блокера, все проверяются disk-only за минуты:

1. **Detect-rate мощность неизвестна:** pre-study не измерил false-detection rate dir-matched null'ов. Если rate ≈ 0 — тест слишком чувствителен к единичным выбросам (1 детект → значимость). Если rate ≈ 30% — мощность низкая (нужно 22+ детекта для значимости). Фикс: измерить rate на arm B (51 × 199 суррогатов), добавить гейт min 3 detections если rate ≈ 0.

2. **line_ratio порог ≥5 не обоснован:** pre-study не отчитывает expected line_ratio на null'ах. Пре-рег не объясняет, почему 5, а не 10 или 20. Фикс: измерить распределение line_ratio на null'ах, зафиксировать p95 или p99 как порог.

3. **arm A и arm B не disjoint по конструкции:** 41 loopy в degen vs 30 loopy в arm A — где остальные 11? Если исключены по N_vt < 383 — это selection bias (слабые петли исключены). Фикс: отчитовать, сколько loopy-доков исключены и почему.

Плюс три мажорные проблемы:
* pair-block null не эквивалентен dir-matched (сохраняет структуру k≥9)
* G1b проверяет S_doc, не p_vt (разные статистики)
* line_ratio при p_vt ∧ S_doc > 0 — None-доки исключены, не объяснено, как интерпретировать "detect-rate значим, но line_ratio низкий"

**Хорошая новость:** все три блокера закрываются **disk-only**, без новых форвардов, за ~10 минут CPU. Самокоррекция r1 → r2 (инверсия frac_narrow) — образцовая работа. Пре-рег нашёл баг в смоке драфта и исправил до прогона. Это правильная методология. Но мощность теста не измерена, и это блокер.

**Честный статус:** пре-рег готов к прогону **после** P0-проверок (5-10 мин disk-only). Если false-detection rate ≈ 0.1% и line_ratio p95 ≈ 3 — пре-рег адекватен. Если rate ≈ 30% или p95 ≈ 8 — нужен редизайн (увеличить arm B или строже пороги).