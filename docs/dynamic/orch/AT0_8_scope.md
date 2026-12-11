# S1: scope-аудит AT0_8 — T0.8 «v_tangent period-p» (17.11, supervisor — факты собраны до лонча воркеров)

Цель: фиксация ФАКТОВ для пре-рега T0.8 — восьмой клетки блока T0. Вопрос: **плато
v_tangent|L23 при k≥9 (T0.1 P4) — узкие period-p линии (лоопы/copy-paste) или широкая
структура?** T0.1 передал «локализацию по k» в T0.3; T0.3/T0.6/T0.7 выполнены на du_unit/h,
на v_tangent период-анализ НЕ делался.

## Факты (все проверены пробами 17.11, /tmp/t08_scope_probe.py, python /opt/miniconda3)

### Данные (read-only)
- `gen_layers_qwen.npz` = /data/prism_kernels/exp62/gen_layers_qwen.npz (64 gen-дока,
  u+hn+tok, LAYERS 1/5/11/17/23).
- `P1_own.npz` / `P2_corpus.npz` = results/e64/tpu_v8/ (по 16; raw fp16 h, hn=‖row‖;
  tok: P1_own 16/16, P2_corpus 0/16 — не на токенах).
- Канон объектов: `experiments/at0/AT0_1_accounting.py` (load_source, L138–140; vpath из
  `prism/field.py` через file-pinned importlib — G1′ ТЗ: пин файла, не пакета).
- v_tangent: `V, dropped = vpath(U, hn)`, U = u/‖u‖ (per-position unit), tangent_frame = u_t
  (T0.1: «ортогонализованный v̂»). V — unit-строки (нормы 1), N_vt = N − dropped.
- K_ALPHABET = (24, 32, 96); K = k_of(n) = max{K ∈ alphabet: K ≤ n−1}.

### T0.1 P4-якорь (store `results/AT0/store/1af1e9f3c1f14ba8.json`, `/prereg/4_plateau_vs_fDC/v_tangent`)
- пул = **51 док** = nondegen ∩ {K=96 на всех 3 объектах} (L23);
  est_median = 0.0019385052599123764, CI [0.0006869265851350281, 0.003384692508133957]
  (парный бутстрап медиан, seed 117, B=1000); null_block2: E = −0.0022211325679422143,
  sd 0.0001653, p_perm 0.01639344262295082; DELTA_MIN 2e-4; α 0.05.
- per-doc статистика S_doc = mean_{k=9..96} rho_Tk(k) − f_dc (T-k-нормировка).
- вердикт T0.1: «refuted: структура сверх DC+MA(1)… локализовать по k, AT0_2» (старая
  нумерация; фактически T0.3).

### КРИТИЧЕСКИЙ ФАКТ: P4-пул = 100% clean
- degen-флаг T0.1 (degen(vcurve_L23, toks): max_{k≥2} med cos ≥ 0.95 ∨ max_token_share ≥ 0.90)
  = 43 дока = 41 loopy (T0.3-классификация) + 2 remainder {own_w0, own_w4}.
- P4-пул (51) ⊂ clean (53): вне пула только cor_w8 и cor_w11 (K=32, N_vt 82/94).
- **Т.е. T0.1-плато (+0.00194, 25σ) измерено на НЕ-петлевых доках.** Это меняет рамку:
  «плато = ли loopy-линии» не проверяется на самих лооп-доках в P4-пуле.

### T0.3 (frozen, `results/AT0/AT0_3_AREA.json`, sha16 8fe61affb13b443f)
- пул 96 = 41 loopy (30 detected, p ∈ 7..32; 11 undetected) + 53 clean + 2 remainder.
- детектор: `detect_period(rho, K, thr=0.9, hthr=0.81)` — мин. k≥2: ρ(k)≥0.9 ∧ ρ(2k)≥0.81
  (гармоника). ACF — du_unit|L23.
- 30 loopy-detected: все K_vt=96, N_vt=383 (проверено пробой), все degen=True.
- p_values: [7,8,9,11,13,13,14,14,15,15,15,15,16,16,17,17,17,17,18,18,18,18,19,19,20,24,27,31,31,32].

### T0.6/T0.7 (контекст, не входы)
- T0.6: спектральные линии NON-SPECIFIC — узкие линии есть и в clean (пример: math_14 clean,
  узкий период-8, R(4)=119.7, ρ_T0.3 0.895 < 0.9 — пороговый промах детектора T0.3).
  Урок C1: на автокоррелированных данных плоский нуль анти-консервативен для max-статистик →
  статистика УЗОСТИ (R(p) = Q(p)/mean(Q(p±1))) + content-matched null.
- T0.7: repeat necessary не sufficient; per-doc disk-only тест НЕ разделяет copy-paste и
  динамический p-режим (тождество). 80 уникальных текстов (16 own = TPU-дубли wiki gen).

### Механика (вербати из кода, не переписывать)
- `acf_moments(x, K)` (prism/field.py): c(k) = Σ_{t<N−k} ⟨x_t, x_{t+k}⟩; rho = c/c0;
  rho_Tk = c/Σ_{t<N−k}‖x_t‖² (T−k-норм); r = ‖Σx‖²/c0; gram_resid (аудит G1 по всем N−1 лагам).
  Стоимость полного ACF: O(N²·D) ≈ 0.15–0.3 с при N=383, D=1024.
- `detect_period` / `concentration_test` (AT0_3_area.py): per-doc seed (seed + doc_idx·
  SEED_STRIDE, r3.2-фикс), B=1000 для concentration.
- T0.1 pair-block null: block-2 перестановка приращений (сохраняет чётные пары (x_{2i},x_{2i+1}),
  рандомизирует нечётный лаг-1 и лаги ≥2; хвост n mod 2 остаётся в конце), NNULL=199.
- dir-matched null (paper §6 п.23): V_t → g_t, g_t ~ N(0,I)/√D (unit-нормы сохранены — все
  строки V unit'ны) — содержательный нуль; operator-null неприменим (оператора нет).
- Суррогатный ACF только по k≤96 (без gram-аудита): O(N·96·D) ≈ 0.02–0.04 с → все суррогаты
  (~81 док × B=199) ≲ 10 с.

### Среда
- /opt/miniconda3/bin/python (py3.12.9, torch 2.14.1 CPU, 4 треда); .venv сломан (не чинить);
  RAM avail ~25G; CPU-пробег клетки ~1–3 мин.

## Решение по дизайну (фиксация для пре-рега)
Двухручная клетка:
- **Arm A (референс, 30 док)**: loopy-detected T0.3 — что выглядит v_tangent ACF, когда
  loopy-структура есть (калибровка «loop-сигналы в v_tangent»).
- **Arm B (primary, 51 док)**: P4-пул T0.1 — сам вопрос: объясняют ли period-p линии
  T0.1-плато в clean-доках.
Null'ы: dir-matched (первичный, содержательный) + pair-block (механический, контекст T0.1).
Вердикты (a)/(b)/(c) — в пре-реге.

S1_DONE (supervisor; воркер-фактчекинг не потребовался — все факты проверены прямыми пробами)
