# TZ E16s SB7 (r3) — послойная коррекция S+E(i) на q∈{2,3,4}; embeds НЕ квантуются; обязательная проверка реальной генерацией (bank_v7)

**Статус:** r3 (14.12), ДО данных, ДО кода. r1 → r2 по внешнему ревью r1
(`docs/dynamic/SB7_TZ_REVIEW_r1.md`, VERDICT: REVISE, 1×P1+3×P2+3×P3); r2 → r3 по
внешнему ревью r2 (`docs/dynamic/SB7_TZ_REVIEW_r2.md`, VERDICT: REVISE, 1×P2+1×P3 — P2-NEW
метка 4-го исхода, P3-NEW G6/N_POS_ANCHOR). Все замечания применены, журнал §13.
**Родитель линии:** SB2 (машина LOO-ridge), SB3a (послойный профиль), SB5 (in-network применение),
VF r8 (генерация на bank_v7). Схема S+E(i) — `docs/THEORY_E_MESH.md` §1.
**Нормы:** `docs/METHODOLOGY_REDUNDANCY.md` (Р-правило), `docs/METHODOLOGY_QUESTION_CLOSURE.md` (Q-CLOSURE),
AGENTS.md п.8/10/11/13/14/15.

## §0. Вопрос и статус

**Вопрос (оператор, 14.12):** при q∈{2,3,4} (embeds≡lm_head НЕ квантуются) работает ли послойная
линейная коррекция по схеме S+E(i) — (а) уменьшает ли она послойное расхождение E(i)_ℓ = h_ℓ^Q − h_ℓ^F,
и (б) **(первично)** улучшает ли она РЕАЛЬНУЮ генерацию на bank_v7.

Передыстория (зачем этот эксперимент): линия SB2→SB4 проверяла коррекцию только при b=4, и SB4
деградировал в вопрос о нелинейном readout-среза, а не в «послойную коррекцию S+E(i) на разных q».
Кроме того, legacy-сторы SB2/SB3a квантовали embeds (`e16s_sb2_extract.quant_targets:159-161`), а
текущая машина серии (SB6 TB7c, `sb6_tb7c_fwd_ladder.py:116-124`) embeds исключает — deployment-режим.
SB7 закрывает обе щели: ось q∈{2,3,4} × слои, embeds-fp, и обязательная генерация на банке.

**Ответы-статусы (пре-рег):**
- Первичный ответ (генерация): `GEN_HELP(q) ∈ {YES, NO_GAIN, NEGATIVE, POSITIVE_INSIGNIFICANT}`
  на q∈{2,3,4} (§6, правило ДО данных; 4-й исход — W>L ∧ p>0.05, метка P2-NEW р2-ревью).
- Вторичный (hidden-space, диагностика, прецедент SB3a `DIAGNOSTIC_NO_VERDICT`: меток НЕ выдаёт):
  профиль rel_gap/r2_loo/rescue_disk по (q,ℓ) публикуется без порогов-ярлыков.
- Расхождение генерационного и hidden-space вердиктов ⇒ `NOT_CONCORDANT` + указать, какой канал под подозрением.

## §1. Факты-основания (только из артефактов/кода на диске)

| Факт | Значение | Источник (файл:место) |
|---|---|---|
| модель | Qwen3.5-0.8B, fp32, 24 блока (0..23), hidden 1024, V=248320, **tie_word_embeddings=true** | `/data/Qwen/Qwen3.5-0.8B/config.json` |
| носитель корпуса | pin wiki n512: 512 доков, n_pos=30748, cap=64, rowmin=2, sha256 `b10d053d…16ed2` | `/data/e16s_sb3a/sb3a_layers_manifest.json` |
| FP-референс (не зависит от q) | `/data/e16s_sb3a/sb3a_layers.pt`: `h_F [25,30748,1024] fp16`, sha256 `e0bc8a39…01f`, 3148611885 B | manifest + `torch.load` (проверено 14.12) |
| legacy h_Q (b4, **embeds-QUANTIZED**) | тот же файл, ключ `h_Q` — машиной SB2 `quantize_model_` (embeds ВКЛЮЧАЛСЯ в квант) | `experiments/e16/e16s_sb2_extract.py:151-162` |
| текущая конвенция embeds-fp | `path_targets()`: tied-тензор (embed≡lm_head) исключён по data_ptr; 186 по-слойных Linears; G-tied гейт | `experiments/e16/sb6_tb7c_fwd_ladder.py:116-124` |
| квант-машина | RTN симм, group=128, `fake_quant` (bits≥2 guard) | `experiments/e16/e16s_sb2_extract.py:165-182` (используется VF r6/r8 exec'ом) |
| банк | `data/vfacet/bank_v7_simple.json`, sha256 `14777d88…68191`, 51 предметов {i, q, gold, gtype∈{num,str}, prompt(one-shot)} | файл + `docs/TZ_V_FACET.md` r8 |
| fp-эталон генерации | fp=51/51 (greedy, MAX_NEW=64, P1-извлечение, r6-score) | `results/E16s/vf_gen_r8_bank7.json` (commit f97d134), `docs/TZ_V_FACET.md` r8/r8.5 |
| правила генерации | greedy, MAX_NEW=64, P1-извлечение (первое слово первой непустой строки), r6 `score()`, **correct:=ok** (trunc/loop — свойство формата, на correct не влияют) | `docs/TZ_V_FACET.md` §r8.5; `experiments/e16/vf_bank4_profile.py:187` (`p1_answer`), `experiments/e16/vf_gen_r6_t4.py:125-150` (`extract`,`score`) |
| LOO-ridge машина | kfold=8 по ДОКАМ, gram-форма, λ по pooled-LOO-R² на фиксированной сетке, id_dense `A = I + (G+λI)⁻¹(B−G)`, zero_dense-контроль, guard (sst>0 ∧ SSE(I)>0 иначе null) | `experiments/e16/e16s_sb2_sweep.py` (kfold/solve_ridge), `experiments/e16/e16s_sb3a_layers.py:380-476` (`loo_select`,`analyze_layer`) |
| метрики слоя (определения) | `rel_gap = SSE(I)/SST`; `r2_loo = 1−SSE_loo/SST`; `rescue_disk = 1−SSE_loo/SSE(I)`; SSE(I)=‖H_F−H_Q‖², SST=tr(G_Y) | `e16s_sb3a_layers.py:444-476` (цитируются дословно в коде SB7) |
| slice↔блок | `hs[ℓ]` = residual на ВХОДЕ блока ℓ (ℓ∈0..23); `hs[24]` = после последнего блока (вход head; блока 24 нет) | `docs/TZ_E16S_SB5.md` §0 [R1-F2] (запинено assert конфига) |
| in-network применение | pre-hook на `core.layers[ℓ]`: `z_in' = z_in · A_ℓ` (без транспонирования) | `docs/TZ_E16S_SB5.md` §1 (машина SB5) |
| цена рана (аналог) | VF r8: 3 карты × 51 предметов + диагностика = 3063.8 s, peak_rss 10.0G | `results/E16s/vf_gen_r8_bank7.json` |

## §2. Объекты и схема S+E(i)

- **S** — «идеальный ответ»: fp32-модель как предельная дискретизация (определение, не онтология).
  Операционализацию даёт `h_F` из стора SB3a (bit-width-независимый FP-референс).
- **E(i)_ℓ(q) := h_ℓ^Q(q) − h_ℓ^F** — разность сеток на уровне residual-slice ℓ при битности q.
  Полностью наблюдаема. Коррекция = карта `A_ℓ(q): h_ℓ^Q(q) → ≈h_ℓ^F`.
- **Коррекция в генерации** — та же карта применяется in-network (pre-hook) на срезе ℓ перед блоком ℓ.

## §3. Машина `e16s_sb7-qcorr` (3 стадии, один скрипт `experiments/e16/e16s_sb7_qcorr.py`)

### Stage A — экстракция h^Q по слоям (CPU)
- Для q∈{2,3,4}: загрузить fp32-модель, квантовать in-place `fake_quant(w,q,128)` **только 186 по-слойных
  Linears** (tied embed/lm_head исключён по data_ptr, конвенция TB7c §1), прогнать 512 доков pina,
  собрать 25 residual-slices `h^Q_q [25, n_pos, 1024]` fp16.
- Сторы: `/data/e16s_sb7/sb7_layers_q{2,3,4}.pt` + манифесты (`sha256`, `T_d`, `doc_sha`, `n_pos`).
- `h_F` переиспользуется из SB3a-стора (FP-референс не зависит от q) — гейты G4/G6 фиксируют валидность.
- Запрещено: квантовать embed/lm_head (G1, G2 падают до чисел, если это произошло).

### Stage B — послойный анализ (disk-only, по стору)
- Для каждой q∈{2,3,4}, ℓ∈0..24: `analyze_layer(HF[ℓ], HQ_q[ℓ], folds)` дословно из SB3a
  (kfold=8 по докам pina, та же сетка λ, id_dense + zero_dense, guard). Метрики: `rel_gap`, `abs_gap`,
  `rms_F`, `r2_loo`, `rescue_disk(±se)`, `rescue_disk_zero(±se)`, `dist_I`, `deff_ridge`, `deff_H_F`, `lam_rel`.
- **Диск-онли производные (пре-рег, п.4 прецедент 09.12):**
  - **D1 (монотонность):** для каждого ℓ — монотонно ли rel_gap_ℓ по q: 4→3→2 (рост с падением битов)?
    Публикуются нарушения (ожидаемое поведение — по прецеденту E-MESH 2.1: 36/36 на last-slice).
  - **D2 (wrong-layer, ось E):** для q∈{2,3,4}, ℓ∈{1,23}: rescue карты A_ℓ, ПРИМЕНЁННОЙ к данным
    среза ℓ+1 (cross-SSE). **Пре-рег ожидаемое отношение:** `cross_rescue_ℓ(q) ≤ 0.5 × same_rescue_ℓ(q)`.
    При нарушении (cross > 0.5×same) — публикуется наблюдение «карта переносит структуру между
    слоями»; D2 остаётся диагностикой без меток (§0 правило), НЕ гейтит Stage C и НЕ меняет вердикт.
  - **D3 (head-input доля):** rescue_disk_24(q) — доля расхождения на входе head, линейно
    переносимая, по q (сравнение с b4-числом legacy-стора — только cross-machine наблюдение).
- **Валидация машины (G4):** та же Stage-B машина на legacy-срезе (H_F, H_Q_b4_embedsQ) из SB3a-стора
  обязана воспроизвести опубликованные `sb3a_layers.json` `rescue_disk` на ℓ∈{0,1,6,11,16,23,24}
  с точностью ≤1e-9. Несоответствие ⇒ FATAL ДО Stage C (машина карт не валидна).

### Stage C — ОБЯЗАТЕЛЬНАЯ проверка реальной генерацией (bank_v7, CPU)
- Карточки (7): `fp`, `q2`, `q3`, `q4`, `q2c`, `q3c`, `q4c`.
  - `qN` — модель с RTN-qN (embeds-fp), генерация без интервенции.
  - `qNc` — то же + in-network карты: pre-hooks на блоках ℓ∈{1..23} (блок ℓ ест hs[ℓ]);
    `A_ℓ(q)` = id_dense-карта, подогнанная по ПОЛНЫМ (pooled, все 512 доков) граммам raw-Q траектории
    Stage A, **λ = λ_best(q,ℓ) из Stage B** (`loo_select`, pooled-LOO-R², `e16s_sb3a_layers.py:395-434`);
    fit без LOO допустим: bank_v7 — holdout по п.15 (ни в фите карт, ни в порогах).
    Банк bank_v7 — новые документы (ни в фите, ни в порогах — holdout по п.15).
  - Slices 0 и 24 НЕ интервенируются: hs[0] в embeds-fp машине не несёт ошибки (G2),
    hs[24] = вход head (блока 24 нет — SB5 R1-F2); их карты существуют только offline (Stage B).
  - Последовательное применение = аппроксимация 1-го порядка (каскадные эффекты не в фите;
    прецедент машины SB5).
- Генерация: дословно правила VF r8/r8.5 (greedy, MAX_NEW=64, P1-извлечение exec из
  `vf_bank4_profile.py`, r6-score exec из `vf_gen_r6_t4.py`, correct:=ok).
- Метрика: `correct(card)/51` + per-item ответы в артефакт.

## §4. Гейты (ответ известен заранее; падают до чисел, до/в процессе стадии)

| Гейт | Ответ | Механика |
|---|---|---|
| G1 G-tied/embeds-fp | после кванта: `data_ptr(lm_head)==data_ptr(embed)` И `max|Δembed|==0` | exec в коде Stage A/C (прецедент TB7c G-tied) |
| G2 G-slice0-zero | `max|h_0^Q(q) − h_0^F| == 0` для всех q | сравнение среза 0 экстракции с h_F стора |
| G3 G-fp-card | fp-карта на bank_v7 = **51/51 correct** и per-item ответы == VF r8 fp-ответов | сверка с `results/E16s/vf_gen_r8_bank7.json`; иначе FATAL (генерационная машина сломана) |
| G4 G-machine-vs-SB3a | Stage B на legacy-срезе воспроизводит `sb3a_layers.json` rescue_disk (ℓ∈{0,1,6,11,16,23,24}) ≤1e-9 | disk-only, ДО Stage C |
| G5 G-identity | карта W=I (все hooks=I) ⇒ генерация token-в-token == raw-карта q | сравнение token-ID последовательностей |
| G6 G-field/n_pos | n_pos==30748 на каждой экстракции; `T_d[:8]` == anchor; позиции первых 8 доков `Σ(T_d[:8] − ROWMIN) == 460` (N_POS_ANCHOR); doc_sha совпадает с манифестом SB3a | assert в коде Stage A |
| G7 G-degenerate | нулевой слой H_Q ⇒ guard=True, rescue=null (не NaN) | self-check exec ДО основного пути (прецедент SB3a §6.1) |
| G8 G-bits | self-тесты `fake_quant` r6 (known-answer на arange-матрице; bits=1 ⇒ явный guard) | exec ДО первого кванта |

Приоритет исходов (SB3a): любой G1..G8 FAIL ⇒ стадия стоп, артефакт со статусом `invalid`,
перепуск только после фикса (новая ревизия машины + публикация обоих).

**Определение anchor для G6 (P2-3 р1-ревью):** anchor = `T_D_ANCHOR = [64, 64, 42, 64, 64, 64, 50, 64]`
— длины в токенах первых 8 доков pina-корпуса (поле SB1, константа `e16s_sb2_extract.py:38`),
плюс `N_POS_ANCHOR = 460` позиций в этих 8 доках (`e16s_sb2_extract.py:39`).

## §5. Контроли (ось E)

1. `fp`-карта — референс; G3 фиксирует её на 51/51 (положительный контроль генерационного пути).
2. identity-карта == raw-карта (G5) — нулевой контроль интервенции.
3. wrong-layer rescue (D2) — нулевой контроль машины карт (карта не того слоя не должна «чинить»).
4. Воспроизведение SB3a-чисел (G4) — положительный контроль Stage-B машины на данных с известным ответом.
5. `rescue_disk_zero` (zero_dense) — параметрический контроль (карта «в ноль» против карты «в Δ»).

## §6. Правило решения (пре-рег, ДО данных; r2 по P1-1 р1-ревью)

Для каждого q∈{2,3,4} пара карт `(qN, qNc)` на bank_v7 (51 предмет, greedy — детерминированно).
Парные флипы: **W** = #предметов (corr верен ∧ raw неверен), **L** = #предметов (raw верен ∧ corr
неверен), **T = W+L**. Заметка: `c_corr(q) − c_raw(q) = (W − L)/51`, то есть «c_corr > c_raw»
эквивалентно «W > L» — это один и тот же сдвиг, а не два независимых наблюдения.

**Статистика (пре-рег, до данных):** односторонний binomial sign-test на парных флипах
(та же конвенция, что VF r8 `verdicts.rule`): при T>0
`p_one_sided = Σ_{k≥W} C(T,k)·2^(−T)`; при T=0 p не определена (публикуется `n/a`).

- **`GEN_HELP(q)=YES`** ⇔ `W > L` И `p_one_sided ≤ 0.05`.
- **`GEN_HELP(q)=POSITIVE_INSIGNIFICANT`** ⇔ `W > L` И `p_one_sided > 0.05` (наблюдаемое
  превышение, значимость на пре-рег уровне α=0.05 НЕ утверждается — публикуется как
  наблюдение; метка P2-NEW р2-ревью).
- **`GEN_HELP(q)=NO_GAIN`** ⇔ `W == L`.
- **`GEN_HELP(q)=NEGATIVE`** ⇔ `L > W`.
- **Обязательная публикация рядом с любым вердиктом:** W, L, T, p_one_sided, per-item пары флипов
  (предмет i: raw-ответ → corr-ответ), и c_raw/c_corr. «YES при p>0.05» — не вердикт, а
  «наблюдаемое превышение, значимость не утверждается» (публикуется как наблюдение).

**Ответ на вопрос SB7:** «послойная коррекция S+E(i) восстанавливает генерацию при q» =
`GEN_HELP(q)=YES` (для конкретного q). Aggregation по трём q публикуется как 3 числа, без усреднения.
Hidden-space профиль (§3 Stage B) — диагностика: НЕ поднимает и НЕ снимает вердикт;
расхождение с вердиктом ⇒ `NOT_CONCORDANT`.

**Скоуп ответа:** bank_v7 (51 предмет, one-shot, KNOW-фацет), greedy, CPU fp32-машина, embeds-fp.
Ноль (NO_GAIN/NEGATIVE) скоупится названной наблюдаемой (correct/51 на этом банке), не «коррекция не
работает вообще».

## §7. Р-правило: каналы и статус

- **Генерационный вердикт по q:** ось A (readout = answer-correctness, объективная метрика N1) +
  ось A2 (readout = hidden-space rescue, другой readout той же машины) + внутренний контроль G3
  (fp-репродукция VF r8). Ось D (машина): CPU fp32, один ран; T4-реплика НЕ планируется в SB7
  (Qwen3.5 — гибрид линейного внимания; GPU-реплика требует flash-linear-attention — прецедент
  VF r8.8: отложено как рискованное).
- **Статус генерационных чисел:** `MULTI_READOUT_SINGLE_MACHINE` (readout-space покрыт, ось D/C —
  нет; публиковать как есть, прецедент VF r8.8).
- **Hidden-space профиль:** один ран, один стор ⇒ `SINGLE_METHOD`-диагностика (не опора вердикта).

## §8. Бюджет (память — ПО ФОРМУЛЕ ДО загрузки, п.13)

- **Stage A (на q):** модель fp32 ≈3.3G + накопление h^Q [25×30748×1024×2B] = 1.57G + tokenizer/overhead
  ≈0.5G ⇒ **PEAK_A ≈ 5.5G** (копии orig-весов НЕ держим: квант in-place, originals не нужны после).
- **Stage B (disk-only), формула (P3-2 р1-ревью):** PEAK_B = 2·n_pos·D·8B (fp64-срезы H_F,H_Q:
  2×30748×1024×8 = 503 MB) + 4·D²·8B (граммы G,B + производные: 4×1024×1024×8 = 34 MB) + 0.5G
  (интерпретатор/overhead) ≈ **1.0G** (r1-оценка «4G» была не формулой — исправлено).
- **Stage C, формула (P3-3 р1-ревью):** PEAK_C = fp32-модель Σ_all_params numel×4B ≈ 3.3G
  (включая tied-тензор 248320×1024×4B ≈ 1.0G, который НЕ дублируется) + orig-копии 186
  квантуемых весов Σ numel(w)×4B ≈ 3.3−1.0 ≈ 2.3G + overhead/батчи ≈ 1.5G ⇒ **PEAK_C ≈ 7.1G**
  (r8-факт peak_rss=10.0G включал полные orig-копии r6-машины с embeds — наша машина меньше).
- В скрипте — `peak_estimate()` с ЯВНОЙ формулой и константой PEAK_GB (п.13а); фактический
  `peak_rss_gb` в артефакт (расхождение оценки и факта — тоже число, его читать).
- **Гейт входа каждой стадии:** `avail RAM ≥ 10.5G` (падение FATAL, не попытка).
- **Диск:** +3 стора ≈4.7G на `/data/e16s_sb7/` (свободно 69G).
- **Время (оценка):** A ≈ 15–20 мин/q (SB3a extraction F+Q брал ~22 мин на 2 модели); B ≈ 15–30 мин;
  C ≈ 60–120 мин (VF r8: 3 карты + диагностика = 3064 s; здесь 7 карт без диагностики). Жёсткий
  потолок 4 ч; трек по trackio-этапам.

## §9. Trackio (обязательно, AGENTS.md §trackio)

- Run name: `exp130_e16s_sb7_qcorr-r1` (ревизия в имени; повторный init с тем же именем = дубль).
- `step` = wall-секунды от старта. Первая точка `t=0` с config: `device=cpu`, `model`,
  `log=logs/E16s/e16s_sb7_qcorr_r1.log`, `md5` лога, `revision=r1`, `script_sha`, `seed=0`,
  `bits=[2,3,4]`, `group=128`, `bank_sha256`, `pin_sha256`, `sb3a_store_sha256`, `started_at` (ISO).
- Этапы (обязательные точки `stage`/`stage_s`): `load`, `extract_q2`, `extract_q3`, `extract_q4`,
  `analyze`, `gen_fp`, `gen_q2`, `gen_q3`, `gen_q4`, `gen_q2c`, `gen_q3c`, `gen_q4c`.
- Финиш: `finished_at` + `status: ok|crash|interrupted`; краш — `finally`/`atexit` (run не висит).

## §10. Провенанс и артефакт (G7, п.10)

- **Сначала коммит (скрипт + TZ), потом прогон** (иначе `git_commit` ссылается в никуда).
- Артефакт `results/E16s/sb7_qcorr.json` (через `tools/artifact_io.dump_json_atomic`, allow_nan=False):
  - `meta`: `script`, `script_sha`, `git_commit`, `machine='e16s_sb7-qcorr'`, `machine_subrevision`,
    `peak_est_gb`, `peak_rss_gb` (факт), shas: pin / bank / sb3a-стор / 3 новых стора, `started_at`/`finished_at`.
  - `gates{G1..G8}` с числами и pass/fail.
  - `analysis[q][ℓ]`: все метрики Stage B (+`lam_rel`, `lam_at_boundary`).
  - `derived{D1_monotonicity, D2_wrong_layer, D3_head_input}`.
  - `generation[card]`: `correct`/51, `trunc`/`loop` счётчики, per-item `rows[]` (ответ, ok).
  - `verdicts{GEN_HELP(q)}` + `deviations[]`.
- Машина версионируется: любое изменение правил после старта = новая ревизия `machine_subrevision`
  + пересчёт + публикация обоих вердиктов (п.10).

## §11. Q-CLOSURE

- **Q-SB7:** «Восстанавливает ли послойная линейная коррекция (LOO-ridge, схема S+E(i)) генерацию
  при q∈{2,3,4} при embeds-fp?» — наблюдаемая: `correct/51` на bank_v7 (greedy, one-shot, P1).
  **Маппинг (пре-рег, P2-NEW р2-ревью):** `ANSWER_YES(q)` ⇔ `GEN_HELP(q)=YES`;
  `ANSWER_NO(q)` ⇔ `GEN_HELP(q) ∈ {NO_GAIN, NEGATIVE, POSITIVE_INSIGNIFICANT}` (с подметкой
  конкретного исхода; POSITIVE_INSIGNIFICANT несёт опубликованные W/L/T/p + flip-пары —
  «ноль на пре-рег уровне значимости, превышение наблюдаемо»).
- Если `GEN_HELP(q)=YES` хотя бы на одном q — вопрос линии «нужна ли коррекция вообще» переводится в
  «при каких q» (новый вопрос, карточка в ref-exp).
- `NOT_RESOLVED` не допускается без `next_step` + `budget` (Q-CLOSURE).

## §12. Ограничения (публикуются с числами)

1. Карты fit-ованы на wiki-512 корпусе; bank_v7 — OOD по замыслу (п.15: банк — holdout, ни в фите, ни в порогах).
2. Последовательное in-network применение карт = аппроксимация 1-го порядка (каскад не в фите).
3. Карта `A_24` (вход head) измеряется offline, в генерацию не вносится (блока 24 нет) ⇒ генерационный
   вердикт не покрывает чистую head-input-коррекцию.
4. `q4-embeds-fp` карточка НЕ сопоставима с VF r8 `b4blk128` (embeds-q) — разные машины;
   cross-machine наблюдение публикуется отдельно.
5. `h_F` из SB3a-стора fp16 (rounding-ошибка стора зафиксирована в `round_err` стора; на FP-референсе
   все q-карточки сидят на одном и том же h_F ⇒ сравнение q между собой чистое).

## §13. Журнал ревью

- r1: черновик ТЗ, ДО данных, ДО кода. Внешнее ревью r1 (`docs/dynamic/SB7_TZ_REVIEW_r1.md`,
  sha256 `707f161d…e4d4`, VERDICT: REVISE, TZ-sha на момент ревью `98e7a06d…ad4` = актуальный файл):
  - **P1-1** (§6, порог 1 предмет при n=51): применено — пре-рег binomial sign-test
    (W/L/T, p_one_sided ≤ 0.05 + W>L для YES; обязательная публикация W,L,T,p,flip-пар).
  - **P2-1** (λ карт Stage C не назван): применено — λ = λ_best(q,ℓ) из Stage B, fit на pooled
    граммах без LOO (оправдание: bank_v7 — holdout по п.15).
  - **P2-2** (D2 без порога): применено — пре-рег отношение cross_rescue ≤ 0.5×same_rescue,
    исход при нарушении опубликован (наблюдение, не гейт).
  - **P2-3** («anchor» не определён): применено — anchor = T_D_ANCHOR = [64,64,42,64,64,64,50,64]
    + N_POS_ANCHOR=460 (`e16s_sb2_extract.py:38-39`).
  - **P3-1** (sha h_F не проверено ревьюером): без правки — sha из манифеста стора
    (`/data/e16s_sb3a/sb3a_layers_manifest.json`), манифест-поля сверены ревьюером.
  - **P3-2/P3-3** (PEAK_B/PEAK_C не по формуле): применено — явные формулы + `peak_estimate()`
    в скрипт (§8).
- r2: пересмотр после правок (`docs/dynamic/SB7_TZ_REVIEW_r2.md`, sha256 `1c10f5f5…a161c8`,
  VERDICT: REVISE, TZ-sha на момент ревью `f657753f…a337` = актуальный файл r2): замечания r1
  закрыты 6/6 (P1-1, P2-1, P2-2, P2-3, P3-2, P3-3). Новые:
  - **P2-NEW** (§6/§0/§11, метка 4-го исхода): применено — `POSITIVE_INSIGNIFICANT` ⇔ W>L ∧ p>0.05
    (§6 правило + §0 пространство меток + §11 маппинг в ANSWER_NO с подметкой).
  - **P3-NEW** (§4 G6, N_POS_ANCHOR в определении anchor но не в механике): применено —
    механика G6 теперь проверяет `Σ(T_d[:8] − ROWMIN) == 460`.
- r3: версия после правок r2-ревью. PASS-досмотр (`docs/dynamic/SB7_TZ_REVIEW_r3.md`,
  sha256 `0124d399…e18f`, **VERDICT: PASS**, TZ-sha на момент ревью `9aeaaddc…c23367`):
  P2-NEW ЗАКРЫТО, P3-NEW ЗАКРЫТО, новых P1/P2 нет; P3=1 (косметика, не блокирует).
  После PASS применены две косметические правки (машина и правила НЕ меняются):
  (a) H1-заголовок «(r1)» → «(r3)»; (b) строки G6/G7 в §4-таблице разделены
  (ранее слились в одну строку при правке r1→r2 — баг формата). TZ-sha после
  косметики ≠ sha на момент ревью (запись о нём же меняет файл — фиксируется
  в коммите, не в самом файле).
