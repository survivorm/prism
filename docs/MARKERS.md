# MARKERS — реестр метрик и конвенций (R9-8)
> Гейт программы: имя метрики без записи здесь = анализ невалиден. Каждая запись: формула,
> реализация (файл), конвенция, пины/допуски. Дополняется, не переопределяется молча —
> правка записи = строка CHANGELOG внизу.

## M1. dip (V-оценщик)
- Формула: u_t=h_t/‖h_t‖; V_t=u_{t+1}−(u_{t+1}·u_t)u_t; dip=median cos(V_t,V_{t+1}).
- Реализация: curve_u в exp62_batt_lib.py (dip инлайн в run()/dip1); dcurve — копии в exp63_t17_dipnull.py/exp64_*; пин восстановленного
  оригинала results/e64/ESTIMATOR_PIN.json (sha pyc 3/3 совпадение).
- **Границы (r1-D1): при <2 пар — nan (fail-loud). Ноль — только результат, не default.**
- Канон-уровень: corpus real dip=−0.0722 (L23, pooled nonwiki, ladder v2b); регресс-допуск
  прогона ±0.002. Контрасты-пины: iid-вход 0.000; AR(1)+0.414.

## M2. null-конвенции (три, не смешивать)
- perm-mean2: ядерные K(k) — 2 пермутации/док, среднее (e83/baseline v2).
- iid-sign floor≈0.07: R-ряды/послесвечение (e82b).
- cluster-bootstrap по докам (сида внутри дока = кластер) для попарных дельт;
  moving-block (блок16) для рядов с автокорреляцией. IID-позиционный bootstrap запрещён.

## M3. lift^state vs lift^incr (два объекта! — B5)
- lift^state: V=состояния−mean, SVD, lstsq, r=48, без ridge (exp64_lambda1.py).
- lift^incr: V=H[1:]−H[:-1], ridge 1e-3, r=64 (exp67_quantolike.py).
- Числа между ними не сравнивать; λ₁ отчитывать только с субскриптом.

## M4. plateau (три окна — не путать)
- readmatrix: mean(k=9..24); P3: median(k=9..96); TPU-ядро: med(8..96). В новых доках
  только с субскриптом окна.

## M5. seam_delta (лестница v2b, r1-C1)
- По доку: unmasked−(1−1/b)·masked; репорт = медиана per-doc (cluster bootstrap по докам,
  axis=1!). Разность пуловых медиан отличается до 0.0014 (blk16 знак меняется) — ручной
  чек по pole: поле seam_pooled в results/e90/LADDER_V2.json.

## M6. post-novelty cost kernel (бывш. «novelty», r1-D4)
- Формула: mean(cost[i+k] по i∈first-occurrence, i>4) / mean(cost[4:]), k≤12
  (exp85a_mdl.py:29). КОРПУС-калибр ≡1.0; own-ген ≡1.0 = результат, не тавтология.
  Запрещённое имя: «novelty/доля новизны».

## M7. engine-determinism pass (бывш. «REPLAY r») 
- Реплей greedy на тех же id: r=1.000 — пин детерминизма движка, НЕ доказательство
  лупов. Доказательство луп: rep8/onset8 (e81b: rep8=1.0 у 14/16, onset8≈17).

## M8. HEAT направление (пре-рег r2)
- Порог «подавление нагревом»: ≥12/16 доков с rep8(T)↓ при T∈{0.7,1.0} (p=0.038);
  фолбэк n=8: ≥7/8 (p=0.035). fdr по докам. T>0 междвижковое сравнение — только
  дистрибуционное (побитовой пин доказан для greedy).

## M9. random-init сид (R9-2)
- torch.manual_seed(S) перед from_config; S=11,12 (exp91); значение фиксируется до
  прогона и пишется в артефакт. Вердиктная клетка — half-random (обученные emb/norms).

## M10. E94 Q1 id-поток/повтор (SYCL vs CPU-реплей)
- Формулы (ТЗ E94 §2.1, дословно exp81b через exp94_sycl_common): prefix_len = длина общего
  префикса llama-gen vs REPLAY.gen_ids, norm /384; rep8 = mean(12 сегментов по 32, off=64)
  по конкатенации 64+384 id обеих сторон (тот же реплай на CPU-стриме); главная = медиана |Δrep8|
  + bootstrap 10000 (seed 8181, 2.5/97.5); Spearman avg-ranks + перм-null 2000 (seed 8181);
  repro_rate = доля совпавших id r1/r2 (тот же сервер/тело/флаги), гейт медианы ≥0.95, иначе
  метка `non-interpretable (determinism)`.
- Реализация: experiments/sycl/exp94_q1.py (запуск: exp94_sycl_stream.py --phase q1), артефакт
  results/e94/Q1.json, raw /tmp/e94raw/q1_*.json. RUN_RC: 0/10/11/13/1 (ТЗ §3).
- Поля сводки (ревью r1, 12.11): `n_docs_repro_identical` (r1≡r2, экс-`n_identical_docs`),
  `n_docs_prefix_full` (prefix_len==384), `spearman.p_definition` (two-sided на |rho|, MC-доля
  без +1, n_perm=2000, seed 8181, avg-ranks, пермутируется llama-массив против фикс. cpu),
  `spearman.p_mc_se` = sqrt(p(1-p)/n_perm), `interpretability`/`interpretability_reason`
  (CI медианы |Δrep8| накрывает 0 ⇒ "not interpretable as an effect"), `bifurcation_note`
  (w4 — единичная бифуркация 1/16: f16/SYCL vs fp32/CPU, не «iGPU теряет повторы»),
  `idempotence` (2 пересборки из raw, canonical sha256 сводки+per_doc).
- Конвенция: только числа+гейты, «механизм»-выводы запрещены (ТЗ §2.1, M4-аналог: CI накрывает 0 →
  эффект не формулируется).

## M11. E94 Q3/Q3cpu: margin top1−top2 vs rep8, две руки (llama + CPU)
- Q3.json `summary.d_per_doc_rho` {median, ci_2.5_97.5, n_docs, n_positive} + `summary.p_note` (MAJOR-1
  ревью r1: первичная единица — ДОК; bootstrap 10000, seed 8181; пульный p_perm оптимистичен —
  цитировать только как p<=1/(B+1)). Значения этого прогона: median 0.3453, CI [0.2982, 0.4715], 15/16.
- Q3cpu.json (experiments/sycl/exp94_q3cpu.py): один HF fp32 forward на док (448 id: prompts.json docs[i].ids
  + REPLAY.gen_ids), teacher-forcing на замороженном потоке. Новые имена: per_doc.repro_max_abs_d_p1/
  repro_pass/n_argmax_ne_gen (гейт: max|Δp1| < 1e-3 на первых 3 доках, иначе rc=2), summary.repro_gate,
  summary.pooled_positions (справочно, p_note о 1/(B+1)), summary.lags_per_doc (L 1/4/8/16, нескорректированные),
  summary.delta_median_margin, summary.cross_engine {cpu, llama, paired_diff_cpu_minus_llama, reading, caveat};
  rc 0/1/2/−1 (−1 = частичный прогон, артефакт после каждого дока, НЕ результат).
- Запуск HF-рук: системный python3 тоже годится, если ДО импорта transformers сделать
  `sys.modules["fla"]=None` + `USE_HUB_KERNELS=NO` (иначе fla тянет triton и на CPU «0 active drivers»);
  подтверждено: финальный прогон exp94_q3cpu.py шёл на системном python3 и воспроизвёл замороженный
  REPLAY.gen_p1 на 16/16 (max|Δp1|=1.67e-4). .venv/bin/python3 — альтернатива, не требование.

## M12. T0.8 v_tangent period-p (AT0_8, 17.11)
- `S_doc` = mean_{k=9..96} rho_Tk(k) − f_dc — per-doc статистика T0.1 P4 (окно M4 «P3: median(k=9..96)» —
  здесь mean-по-лагам per-doc, агрегатор по докам — медиана; не путать с pooled).
- `p_vt` = detect_period(rho, 96, thr=0.9, hthr=0.81) — вербати AT0_3_area.py (du_unit-детектор,
  применён к v_tangent-ACF; K=96 ⇒ p∈2..48).
- `line_ratio` = (rho_Tk(p_vt) − f_dc)/S_doc — только при p_vt ∧ S_doc > 0 (иначе None).
  Плоское плато → ≈1, узкая линия → ≫1 (r2: замена r1-метрики frac_narrow, которая была
  инверсна — отношение средних, не доля).
- `k*` = argmax_{k∈[9,96]} rho_Tk(k) (первый при равенстве) + `R_acf(k*)` = rho_Tk(k*)/
  max(mean(rho_Tk(k*−1), rho_Tk(k*+1)), 1e-9) — статистика узости (T0.6 C1; описательная,
  null-калиброванная).
- Реализация: experiments/at0/AT0_8_vtanp.py, артефакт results/AT0/AT0_8_VTANP.json (gitignored;
  sha в docs/AT0_8_results.md). Null'ы: dir-matched (первичный, B=199, сид 2026+doc_idx·1009+s)
  + pair-block (вторичный, T0.1 P4 verbatim). Вердикты (a) LOOP_CHANNEL / (b) NON_SPECIFIC_NARROW
  / (c) BROAD — в docs/AT0_8_prereg.md §6 (r2).

## M13. AT3 (T3.1) margin-conditional dip — имена метрик (16.11 r5, 17.11 r6)

- `dip|Q_k(margin)` — условный dip(1) = cos(Vo[t], Vo[t+1]) (vpath-канон) по квантилям
  маржи (top1−top2, точный хэд pre-norm); primary Δ = dip|Q1 − dip|Q4 (per-doc медианы →
  медиана по докум; paired bootstrap B=1000, seed 0). Скрипт experiments/AT3.py,
  артефакт results/AT3/AT3.json (gitignored; r5 sha c5c387c2).
- `resolution`/`resolution_local` — {margin_iqr, noise, resolvable}: разрешённость бина
  (критерий noise < IQR; r5/B4 — единый для всех блоков). `p1.resolvable_extremes` =
  δp1 < IQR (входит в вердикт по Δ(Q1−Q4)); `p1.resolvable_all_bins` = δp1 < min-ширина
  средних бинов (r5/B2 — два отдельных критерия).
- `margin_noise_fp16_{gen,tf}` — аналитический fp16-шум маржи 2·√D·2⁻¹²·|E|med
  (≈2.0e-4; r5/B3: вместо p95|mgw−saved| — это систематический масштаб 1.29×, не шум).
  r6/M2: gen — saved fp64 → `resolution.noise = 0` + `noise_if_recomputed` (описательный);
  r6/M3: TF — per-позиция граница ‖(E_{k1}−E_{k2})⊙w‖·2⁻¹²·√D: `margin_noise_tf_perpos`
  {median, p95} (окно bin_boundary_frac — per-позиция; в resolution — медиана).
- `margin_diff_diag` — диагностика |mgw−saved|: ratio_saved_over_surr, signed_fit
  (slope/intercept → мультипликативность), frac_argmax_eq_tok, diff_at_argmax_match,
  corr_diff_mgw/corr_diff_hnorm. `flip_threshold` — {ci_high, thresh_used,
  flips_to_a_below, prereg_overhead}: критический порог обращения вердикта (r5/F2).
- `ci_stability` — MC-шум CI (B∈{1000,10000} × seeds 0–4; r4/F1). `min_n_sensitivity` —
  подвыборки {3,20,50}: delta/n_docs/docs/sign k/p/p_two/margin_iqr (r3/N1, r4/F3, r5/B1
  — p через sign_test_twosided). `shift_sensitivity` — F7 ±1 margin-shift (mg[j+1]).
  `gates_headroom` — {S3b, S4}: threshold/exact_min/no_w_min/headroom/discriminator (N4).

## M14. AT0_12 / AT0_13 — имена метрик и конвенции нулей (27.11, по внешнему ревью)

- `rho_trend` (AT0_12 блок B2) — тренд CE по позициям: `rho_di = Spearman(p, CE_t)` внутры
  дока на полном окне 128..254, пул = среднее per-doc, вердикт по `z` при `|z| ≥ 3`
  (реализация: `experiments/_audit_checks/at0_12_r3_analysis.py`).
  **Нуль: ТОЛЬКО зависимость-сохраняющий** — circular shift (min-lag 8) или moving-block
  8/16/32; iid-перестановка позиций **запрещена** (M2): измеренная lag-1 корреляция
  `CE_t` внутры дока = +0.04…+0.18 по слоям (32 дока), iid-нуль занижает sd в 1.3–1.9×.
  Пины: `results/_audit_checks/at0_12_b2_shiftnull_diagnostic.json` (math L6 z +3.46→+2.69,
  math L18 +3.11→+2.71, chat L23 −4.44→−2.75, math L23 −1.28→−0.62, pooled −2.88→−1.71).
- `delta_CE_path_post` (AT0_12 блок A) — средняя CE на greed-шагах после diverg-точки;
  z по null с кластерным по докам разбросом (`null_perdoc_sd`), единица анализа — док.
- `lag1_cos` (AT0_13) — cos между последовательными шагами скрытого состояния (lag-1) и
  парный Δ `D = |lag1_cos(модель) − lag1_cos(человек)|` по докам; вердикт — точный парный
  sign-тест + Holm, margin 0.05 (примарная L23); единица анализа — док (не позиция).

## M15. AT0_14 — ранг/наклон/спектр наклона (27.11, машина at0_14 r1b)

- `info_l` — `lnV − CE` (натуральные логарифмы, V=248320); конвенция: log-sum-exp **устойчивый**
  (`rowmax + log Σ exp`, сумма в float64), НЕ `np.logaddexp.reduce` в f32 (тот даёт сдвиг ~1e-3 нат
  на 248320 термах — варт AT0_11f). Реализация: `experiments/_audit_checks/at0_14_tilt_rank.py`.
- `acc_l` — доля пар (док × позиция), где `argmax_v z_l(p) = y(p)`. **Нуль — перестановка позиций
  внутри дока** (`null_pos_p99`, B=64, сид `2100+doc_idx`); сравнение только с p99, не со средним.
  Эквивалентность: `acc == P(rank=1)` (гейт G4, допуск = доля позиций с ничьей).
- `lean_l` — z-оценка логита ответа `(z_y − z̄)/‖t‖`, `t = z − z̄`, `z̄ = mean_v z`;
  `‖t‖ = sqrt(Σ_v z² − V z̄²)`. Безразмерна, сравнима между слоями; НЕ косинус в R^V (строка `E[y]`
  D-мерная — размерная ошибка черновика r1, см. ТЗ §9 r1a). Нуль — `CTRL_aniso`: h заменяется
  гауссовым шумом той же нормы (сид `3100+doc_idx*7+L`).
- `PR` (participation ratio) наклона при p=127: `PR = (Σλ)²/Σλ²` по собственным числам Грама
  32×32 (32 дока); `top_share = λ₁/Σλ`; `PR_norm` — то же по нормированным наклонам. Контроль —
  `PR` под `CTRL_aniso` (изотропная опорная точка ≈ `n(1−1/V)`, у Qwen-таблицы 29–31).
  **Порог `PR ≤ 3` = «одно направление»; вердикт по правилу ТЗ §5, а не по величине PR.**
- `g` (усиление последнего блока) = `(z_y − z̄)_{L23} / (z_y − z̄)_{L22}` при p=127, только доки со
  знаменателем > 0; медиана и `#{g>1}` против порогов ТЗ §5.

## M16. AT0_15 — label-free «готовность» и её калибровка (27.11, машина at0_15 r1c)

- **`d1_L[d][p]`** = `z_(1) − z_(2)` — отрыв первого логита от второго (label-free; `tie_frac_d1`
  публикуется, на L6–L23 = 0.0). `pmax` = `exp(z_(1) − lse)`, `H` = `lse − E_p[z]` (энтропа softmax,
  устойчивый `lse`, суммы в f64). `a1` = `argmax`.
- **`c`** = `[a1 == y]` — ЕДИНСТВЕННАЯ связь score с меткой; `auc[score] = {obs, ci_low, ci_high
  (доковый перцентильный bootstrap, B=2000, seed 15), ci_iid_low/high (B=2000), null_perm:{B,mean,p50,
  p95,p99}, null_perm_p95, null_perm_p999, null_shuf}`. AUC — Mann–Whitney с тай-брейком 0.5
  (одна функция `_auc` для наблюдаемых и всех нулей).
- **`risk_coverage[q]`** (`q ∈ {0.05,0.10,0.25,0.50}`): `prec`, `err = 1 − prec`, `abstain_frac = 1 − q`,
  `lift = prec/base`, `NI = (prec − base)/(1 − base)`, CI (доковый и iid), нуль — та же `_prec_at_k`
  на случайном score. `base_acc = mean(c)`, `testable = (n_correct ≥ 20)`.
- **`stability[l]`** (`l → 23`): `agree_frac`, `n_agree`, `auc_stab = AUC([a1_l == a1_23]; c_l)`,
  `auc_stab_ci_low/high`, **`auc_stab_vs_c23`** (тот же признак против ЧУЖОЙ метки — детектор
  тавтологии), **`n_agree_c_l_ne_c23`** (на множестве согласия `c_l ≡ c_23`, замер = 0),
  `p_correct_if_agree/disagree`.
- **`N3_foreign`**: `auc` (score соседнего дока того же домена), `auc_next_domain` (roll на 8 = другой
  домен), `auc_own` — report-only, ни один вердикт не читает.
- **Вердикты** (правила §5 пре-рег): `V1 READINESS_RANKED|READINESS_WEAK|READINESS_NOT_RANKED`,
  `V2 READINESS_SELECTIVE|SELECTIVE_MARGINAL|SELECTIVE_NULL`, `V3 STABILITY_IS_ENOUGH|SCORE_NEEDED`,
  `V4 CONFIDENCE_APPEARS_WITH_DECISION|CONFIDENCE_NOT_RANKED|CONFIDENCE_DECOUPLED`; любой вердикт
  `NOT_TESTABLE` при `n_correct < 20` или `None`-величине. Служебные поля: `_Lstar`, `_V3_by_layer`,
  `_V4_layers_tested`, `_V4_note` (ρ по 4 точкам ⇒ «≥0.9» = «=1» = проверка монотонности),
  `_spearman_auc_base`.
- **Ревизии:** `r1a` (первый прогон), `r1b` (V3 → AUC-форма, V4 → тестируемые слои, V1 → p99.9,
  iid-CI, N3, err/abstain), `r1c` (гигиена по ревью артефакта: `auc_stab_vs_c23`,
  `auc_next_domain`, реальный G6, ранний ABORT, замер 6.1x в комментарии). Числа r1a = r1b = r1c
  бит-в-бит (`verdicts_match_r1a: true`).

## M17. AT11 (T11.0) — нить_Г: B/S-чтения, нули, E-избыток (28.11, машина at11_t110 r1)
- **`real_B(l,l')`** = медиана по ok-докам per-doc `median_{t=0..382} cos(g(t), g(t+1))`,
  `g(t) = nrm(h_{l'} − h_l)`, **`nrm` = нормировка к единичному вектору** (A4-код стр. 96), `h = u·hn`.
- **`real_S(l)`** = то же на одном слое: `s_l(t) = nrm(h_l(t+1) − h_l(t))`, t=0..382,
  `median_{t=0..381} cos(s(t), s(t+1))`. Одна форма оценщика с `real_B` (медиана cos соседних единичных).
- **Нули (per-pair B и per-layer S):** `NB_cd/NS_cd` — crossdoc по eligible-35 (wiki_13 исключён),
  `NB_bs/NS_bs` — bigshift по 36; 20 reps × 300 idx, пулы `n_cd=700`, `n_sh=720`, медиана по (rep, doc).
  Сиды: B-нули — один `default_rng(2024)` на все 4 пары (crossdoc→bigshift), S-нули — `default_rng(2025)`
  на все 5 слоёв. Порядок вызовов rng = пин-код; другой порядок = другие значения (гейт нулей ±0.01).
- **`excess_pair`** = `real_B − max(NB_cd, NB_bs)`; **`excess_single(l)`** = `real_S(l) − max(NS_cd, NS_bs)`;
  **`E(l,l')`** = `excess_pair − max(excess_single(l), excess_single(l'))` — база по МАКСИМУМУ двух концов (D7,
  подавляющий конец не прощает пару). Per-doc `d^(n)` — то же по доку; CI = percentile-бутстрап
  по ok-докам (B=2000, seed 2024, [2.5,97.5]) медианы `d^(n)`, кластер = док.
- **`floor` = 0.045** (AGENTS п.1): «ось жива» = `CI_low > 0 И E ≥ floor`; `CI_low>0` при `E<floor` =
  метка «жива (слабо)». Исходы пары: `alive|alive_weak|ci_includes_0|suppression`; блок `a|b|c|d` (TZ r2 §1).
- **Санити имена:** `rw_increment` (S-когерентность на iid Δh, пин +0.0013, чек ±0.05) и
  `white_state` (на iid h, пин −0.5003, референс-не-чек). `f_dc_S[l]` — f_DC серий `s_l` (`prism/field.py:f_dc`).
- **Статусы-гейты:** `anchor_mismatch` (real_B ±1e-3), `s_anchor_mismatch` (real_S ±1e-3),
  `null_mismatch` (пины нулей ±0.01), `rw_increment_fail` — артефакт без вердикта, STOP.
- Реализация: `experiments/at11/AT11_t110.py`, артефакт `results/AT11/T11_SINGLE_LAYER_NULL.json`.

## M18. AT11 (T11.1) — разведение определений: A / A-F / A-perp / B (29.11, машина at11_t111 r1)
- **`real_A(l,l')`** = медиана по **16 math**-докам per-doc `median_{t=0..382} cos(Δh_l(t), Δh_{l'}(t))`,
  `h = u·hn`, `Δh_l(t) = h_l(t+1) − h_l(t)`; корпус — `gen_layers_qwen_ext.npz` (слои {1,4,5,10,11,16,17,22,23}).
- **`real_A_F`** = то же на `ΔF_l = Δh_l − Δh_{l−1}` (соседние 4/10/16/22 — только в ext-npz, патч r2.3);
  `Δh_0 := EΔx` (эмбеддинг-слой, в npz отсутствует).
- **`real_A_perp`** = то же на `p_l(t) = ΔF_l(t) − (ΔF_l(t)·ê_t)ê_t`, `ê = EΔx_t/‖EΔx_t‖`; `‖EΔx_t‖ < 1e-8` ⇒
  строка БЕЗ проекции + счётчик (`edx.zero_norm_by_doc`; равенство счётчику повторов токена
  `full[t]==full[t+1]`, иначе STOP). Проекция — ТОЛЬКО ΔF, не raw-A (TZ §2 кол. 3).
- **`EΔx_t = E[full[t+1]] − E[full[t]]`**, `full = [prompt_last] + tok` (385), `x_t = full[t]`, t=0..382;
  `E` = `model.language_model.embed_tokens.weight` (bfloat16 → float; грузится только этот тензор).
- **Нули A** (новые, НЕ пинены): crossdoc — ОДИН `default_rng(2024)` на все 12 (чтение, пара), порядок
  пары→[A, A-F, A-perp]→репы→цели; bigshift — отдельный `default_rng(2025)`, тот же порядок; цели = все
  16 math-доков (15 партнёров), reps=20, 300 idx ⇒ `n_cd = n_sh = 320` на (чтение, пара), пул — медиана
  по (rep, цель). `v1` — серия слоя l дока n, `v2` — серия слоя l' дока m (crossdoc) / того же дока (bigshift);
  A-perp проецируется по токенам СВОЕГО дока — нуль считается на уже спроецированных сериях.
- **Нули B** — дословно T11.0/M17 (один rng 2024 на 4 пары, eligible 35/36); hard-гейт `b_nulls_drift`
  = равенство артефакту T11.0 ≤1e-6 + пины §0 ±0.01.
- **`d^(n) = real^(n) − max(null_cd, null_bs)`**, `d_pool = median_n d^(n) = excess`; CI — percentile-бутстрап
  по докам корпуса (A:16, B:36; B=2000, seed 2024, [2.5,97.5]); **`alive` ⇔ `d_pool > 0` И `ci_low > 0` И
  `excess ≥ floor 0.045`** (пороги как в T11.0).
- **Исходы блока (A-чтения; B — контекст, в блок не входит):** `object_is_reading:<r>` (ровно одно живо на
  ≥3/4 пар, остальные мертвы всюду) | `two_objects` (≥2 живы на ≥3/4) | `no_excess` (ни одного живого) | `mixed`.
- **`ref_pair`** = D4-референсы `√(l/l')` — 0.4456/0.6723/0.8044/0.8599 ±1e-3 (`experiments/at11/d4_synth_ref.py`,
  артефакт хранит `d4.ref` + sha скрипта до вердикта). Это арифметические БАЗЫ, не нули.
- **`f_dc(g)`** — f_DC межслойного тангенса B (`prism/field.py:f_dc` по `g(t)`, 384 точки) — отчёт, не гейт.
- **Статусы-STOP:** `ext_npz_unverified` (meta ok_all 16 math + маркер), `d4_mismatch` (±1e-3),
  `anchor_mismatch` (real_B ±1e-3), `b_nulls_drift` (≤1e-6), `null_mismatch` (пины ±0.01), `edx_align_mismatch`.
- Реализация: `experiments/at11/AT11_t111.py`, артефакт `results/AT11/T11_THREAD_SPLIT.json`.

## M19. S11 (T35) φ-теория r2c: оси, нуль, MDE, гейты (30.11)
- **φ-сетка** — `fit_phi` (phi_lib.py): `np.arange(0.005, 0.95, 0.0025)` (шаг 0.0025,
  нижняя граница 0.005 — не 0.005-шаг, см. TZ-ревью r4); пересчёт φ из доковых
  распределений attention, без доп. forward.
- **Ось A (перестановочный нуль):** носители `perm_w4` = окна (1,2,3,4), `perm_w4k` =
  sink4, `perm_w4s` = (0,1,2,3); P=8 перестановок ключей на носитель, seed =
  crc32(doc) % 2^31 + 17 (seed_base=17). **Механизм r2c.3:** key-gather
  `p_new[i,j] = p[i, plan[i,j]]` — мультимножество весов на строке строго
  сохраняется (dim-2 `gather(p,2,·)` — дефект спеки r2c §2.1, зафиксирован в
  TZ_S11_fix_r2c_r2.md; юнит U2b + mutation-проверка U2B_MUT в s11_units.py).
  Статистика: d_med (медиана per-doc φ_act − φ_perm), sd_perm, Z/Z_norm, sign_pos.
- **Ось B (форма профиля):** парные контрасты `P34_minus_P25` = pair34−pair25, `P23_minus_P14`,
  `P25_minus_P14`, `P34_minus_P23` (pair34=(3,4)@k4, pair25=(2,5)@k5, pair14=(1,4)@k4,
  pair23=(2,3)@k4); t-тест per-doc (d_med, sd, t, p_t, sign_pos, rows).
- **MDE (машина r2c, из данных финального прогона; n_model = n_docs_r2c факт):**
  `mde_80_perm = 2.4866·sd·sqrt(1+1/P)/sqrt(n)`; `mde_80_t = (t.ppf(0.95,n-1)+0.8416)·sd/sqrt(n)`;
  `mde_80_sign = norm.ppf(0.8^(1/n))·sd`. Кап: MDE > 0.03 → «не идентифицировано»
  (мощности не хватает, не отрицание).
- **Пороги решения (TZ §6.3):** |Z| ≥ z_crit=1.96 И Δ ≥ floor 0.03 И MDE ≤ 0.03
  → H_alloc; ось B: p_t ≤ 0.05 → T35_shape. Агрегат: 3/3 одинаковых исхода →
  универсальный; 2/3 → «модельно-зависимо»; <2 разрешённых → «вердикта нет»;
  truncated → «частичный прогон». G7_dose — публикуется, в гейты не входит.
- **Гейты (G4a_chain — live-цепочка):** (a) fp32: `identity_max_dev ≤ 0.0` (абсолютно);
  bf16: `identity_max_dev_rel ≤ 1e-3` (относительное, TZ §6.2(a); детект по
  нормализованной строке dtype — "torch.bfloat16" НЕ содержит "bf16", ревью r3
  MAJOR-2; без rel-поля — absolute_fallback ≤ 1e-3); (b) `multiset_dev ≤ 1e-6`
  (max по всем строкам с ≥2 слотами, все 3 PERM_ARMS); (c) `synth_recovery.
  max_abs_err ≤ tol 0.05`. Прочие: G1_sel_size, G2_vs_s7, G3_fp32, G6_grid_complete.
- **n_model (пилот, TZ §5.4):** min n∈[8,40] с mde_80_perm(n,P=8,sd_max.perm_w4) ≤ 0.03
  И mde_80_t(n,sd_max.P34_minus_P25) ≤ 0.03; r2c.3: 26/40/40 (gpt2/opt/smol) из
  sd_max по платформам (cpu:fp32 + cuda:bf16) — merged s11_pilot_r2c.json (a5f76015).
- Реализация: стадия `experiments/_audit_checks/phi_s11_importance.py`
  (r2c-режимы: env S11_R2C_MODE=8|full, S11_R2C_NMODEL), машина
  `tools/phi_s11_analysis.py` (r1/r1b/r2c, machine_subrevision), чекер
  `tools/phi_s11_artifact_check.py` (гейт по реальным полям ok/data_ok/truncated/
  device/dtype/stage_sha256_16 — done_marker/platform в артефакте стадии НЕТ,
  маркер S11_DONE — stdout-only, ревью r7/r8), обёртка T4 `tools/kaggle_s11_r2c_full.sh`
  (artifact_ok единый гейт, slug из URL push-лога, wait-only/resume; 9 ревью-раундов).

## CHANGELOG
- 30.11: +M19 (S11 T35 r2c: φ-сетка arange(0.005,0.95,0.0025), ось A key-gather
  perm_w4/w4k/w4s P=8 seed_base=17, ось B парные контрасты P34−P25 и др., MDE
  2.4866·sd·sqrt(1+1/P)/sqrt(n) и t-варианты + кап 0.03, пороги z_crit 1.96/floor
  0.03/p_tol 0.05, агрегат 3/3|2/3|<2, гейты G1–G6 (G4a_chain: fp32 abs 0 / bf16
  rel 1e-3 + multiset 1e-6 + synth 0.05), n_model из пилота §5.4 = 26/40/40).
- 29.11: +M18 (AT11 T11.1: real_A/real_A_F/real_A_perp на 16 math, нули A по цели-16 (seeds 2024/2025,
  n_cd=n_sh=320), d^(n)/d_pool/excess + CI/alive, ref_pair √(l/l'), f_dc(g), edx-счётчик, статусы
  ext_npz_unverified/d4_mismatch/b_nulls_drift/edx_align_mismatch).
- 28.11: +M17 (AT11 T11.0: real_B/real_S, NB_cd/bs + NS_cd/bs, excess_pair/excess_single, E с
  базой по максимуму концов, floor 0.045, rw_increment/white_state, статусы-гейты).
- 27.11: +M16 (AT0_15: d1/pmax/H/a1 как label-free score, AUC с доковым и iid-CI, risk–coverage
  prec/err/NI, stab с проверкой «тот же признак против чужой метки», N3_foreign same-domain/next-domain).
- 27.11: +M15 (AT0_14: info/acc/lean/PR/PR_norm/g; устойчивый log-sum-exp; нули — перестановка
  позиций для acc и CTRL_aniso для lean/PR).
- 27.11: +M14 (AT0_12/AT0_13: rho_trend с обязательным зависимость-сохраняющим нулём,
  delta_CE_path_post, lag1_cos; по внешнему ревью артефактов AT0_12 r3 / AT0_13 r2, F2/F14).
- 11.11: создан по r1/r2 ревью (D1,D4,C1,H1,H6,E3; B5,H4 — старые долги).
- 17.11: +M13 (AT3 T3.1 margin-conditional dip: dip|Q_k(margin), resolution/resolvable_*,
  margin_noise_fp16/tf_perpos, margin_diff_diag, flip_threshold, ci_stability, min_n_sensitivity,
  shift_sensitivity, gates_headroom — AT3.py r5+r6; долг r5 закрыт в r6).
- 17.11: +M12 (T0.8 v_tangent period-p: S_doc/p_vt/line_ratio/k*/R_acf, AT0_8_vtanp.py; r2).
- 12.11: +M10 (E94 Q1: prefix_len/rep8-Δ bootstrap/Spearman-perm/repro_rate, exp94_q1.py).
- 12.11: M10 hygiene (ревью r1): n_docs_repro_identical/n_docs_prefix_full, p_definition/p_mc_se,
  interpretability, bifurcation_note, idempotence (exp94_q1.py --from-raw ×2).
- 12.11: E94 Q2b/Q2c диагностика флипа (experiments/sycl/exp94_q2b.py, exp94_q2c.py;
  results/e94/Q2b.json, Q2c.json): новые имена — счётчики A.emitted_ids/A.distinct,
  C.per_position, D.flips_with_probs/D.flips_no_probs/D.first_diff, E.emitted/E.top1,
  Q2c.verdict_shift (результаты, не гейты); итог — флип детерминирован (A 5/5),
  кэш-/наблюдатель-инвариантен (B, D), top_k=1 эмитит тот же (E), сдвиг списка отвергнут (Q2c).
- 12.11: +M11 (E94 Q3/Q3cpu: summary.d_per_doc_rho + p_note в Q3.json; CPU-рука Q3cpu.json —
  один forward на док, repro-гейт gen_p1, cross_engine; .venv/bin/python3, fla→triton workaround).
- 12.11 (MINOR Q2, review 2_REVIEW_E94_Q2_exec_r1): D.flips_no_probs →
  D.stream_identity_no_vs_with_probs (+D.note: без запроса вероятностей флипы не
  вычислимываемы — метрика = тождественность потоков); переименование вступает в силу
  на следующем прогоне Q2b (артефакт Q2b.json с прежним ключом не перегонялся, GPU).
  Q2 (experiments/sycl/exp94_q2.py): g2_violations/g2_violations_n ({doc,k,prompt_n}, мягкий
  G2 основной фазы — нарушения фиксируются, прогон не останавливается),
  g2_offline_check (max prompt_n со 2-го запроса документа, медианы wall last32/first32),
  device_gate_source ("live"/"reused_raw", рядом с fd_first_request), --from-raw с
  idempotence (2 пересборки, canonical sha256).

## M20. S11 v3 r3: influence T35 (машина s11_v3_influence, 02.12)

- TZ: `docs/TZ_S11_r3_influence.md` (machine_subrevision r3; ревью R1..R6 —
  `docs/dynamic/TZ_S11_r3_REVIEW_R*.md`; вердикт TЗ — из R6, маркер TZ_R6_REVIEW_DONE).
- Код: `experiments/s11/s11_v3_influence.py` (замеры, статистика, MC, вердикт, claim),
  `experiments/s11/s11_pool_structure.py` (model-free структура (doc,d)-пар, STRUCTURE_OK),
  `experiments/_audit_checks/s11_v3_reanalyze.py` (disk-only реанализ, REANALYZE_OK),
  `experiments/_audit_checks/s11_v3_units.py` (юниты + негативные тесты G1/G2/G6/G8,
  S11_V3_UNITS_DONE), `docs/dynamic/S11_V3_SELF_AUDIT.md` (само-аудит по 10 пунктам,
  S11_V3_SELF_AUDIT_DONE).
- Заморожено (r3): SEED=20261202, SEED_MC=20261203, B_MC=20000, K_FLOOR=0.1, WIN=32,
  t ∈ {128,224,320}, d ∈ {1,2,4,8,16,32}, пул sha 251ea70a…, main доки 6..15, пилот 0..3,
  класс-бакеты B1/B2/B3, основной тест — 2^10 sign-permutation стандартизованного S
  (p_min = 0.00195), FLOOR r_d = 0.1·median|inf|(d), mde_global — MC, SmolLM2-1.7B T4/bf16
  (noise-гейт).
- Артефакты: results/local_probe/s11_v3_influence_{pilot,main}.json (+_machine.json),
  logs/S11/s11_v3_{pilot,main}.log (маркеры S11_V3_PILOT_DONE / S11_V3_MAIN_DONE),
  trackio expS11_v3_influence_{pilot,main}_r3.

## M21. S11 r5: «тривиальный вычет» (машина s11-v3-probe-r5, 02.12)

- TZ: `docs/TZ_S11_R5_TRIVIAL.md` v6 (ревью R1–R5, R5 = PASS,
  `docs/dynamic/TZ_S11_R5_REVIEW_R*.md`; комм. верс. 67f9f6a7…36ea, рабочая
  6729fcfb…f9e8 — diff 1 строка карты §10, declared в deviations[6]).
- Код: `experiments/_audit_checks/s11_v3_probe_r5.py` (e21265de…; стадии A/B/D/E,
  гейты G5-1..G5-13, Q1/Q2/Q5 + Q3/Q4/Q6, trackio expS11_probe_r5_r1).
- Артефакты: results/local_probe/s11_v3_probe_r5.json (37752bfb…b7959f;
  attempt-1 — s11_v3_probe_r5_attempt1.json, 839f8968…, не канон),
  logs/S11/s11_v3_probe_r5.log (md5 d21d91b3…, маркер S11_V3_PROBE_R5_DONE
  первая/последняя строка).
- Вердикт: `S11_RESIDUAL` (Q1 POSITION_NOT_TOKEN 11/22, P=7.056e-09; Q2
  THRESHOLD_NOT_RARE d8 0.0469 / d16 0.125 > 0.02; Q5 PRIOR_DOES_NOT_EXPLAIN
  rho_s=-0.0994 <= -0.8 не выполнен); Q3 — r4-b DETECTED_STABLE без изменения;
  Q4 описательная (13+4+9, ярлык не публикуется — INSTRUMENT_TOO_COARSE);
  Q6 NOT_WINDOW_SPECIFIC (вторичный).
- Доки: отчёт S11_R5_REPORT.md, claim S11_R5_CLAIM.md, само-аудит
  S11_R5_SELF_AUDIT.md, внешнее ревью R1 PASS + ответка
  (S11_R5_REVIEW.md / S11_R5_REVIEW_ANSWERS.md), заметки S11_R5_NOTES.md.
- Инциденты: G5-5 буквальная форма ТЗ арифметически невыполнима (off-by-one в
  формулировке ТЗ; исполняемое правило не менялось, g5_5_tz_literal_form);
  первый лонч — двойной дескриптор лога (md5-инвариант, артефакт не опубликован).

## M22. S11 r6: «важность против близости» — probe операционализации (машина s11-v3-probe-r6, 02.12)

- TZ: `docs/TZ_S11_R6_IMPCLOSE.md` v2.1 (b2cbec62…; TZ-ревью R1–R4, R4 = PASS,
  `docs/dynamic/TZ_S11_R6_REVIEW_R*.md`). Предел охвата (§0): r6 — только
  операционализация T31/T35 (замена, наты, A = mean 12 слоёв × 12 голов); без
  масок/phi; не закрывает и не reopen'ит исходный вопрос.
- Код: `experiments/_audit_checks/s11_v3_probe_r6.py` (69548278…; стадии:
  scan/support/measure/analyze, гейты G6-1..G6-10, trackio expS11_probe_r6_r2).
- Артефакты: results/local_probe/s11_v3_probe_r6.json (9758d2d1…; attempt-1 —
  s11_v3_probe_r6_attempt1.json, ebb7aa25…, вердиктные блоки байт-идентичны),
  logs/S11/s11_v3_probe_r6.log (md5 98b81bc9…, маркер S11_V3_PROBE_R6_DONE —
  последняя строка), 332 forward (16 скан + 16 identity + 50×k6),
  бюджет 4000, оценка напечатана до измерения (dev=0).
- Вердикт: `NOT_DECIDABLE_Q_A_UNTESTABLE` (Q_A = NO_CARRIER(BAND_EMPTY):
  7/16 док с T3+T1 в far, порог 8; Q_D = UNKNOWN(POWER_SUPPORT): на [2,4]
  NO_CARRIER_D (14/16 док ratio > 1.5) → объявленная деградация [2,8] (D-9):
  22 пары/10 док, порог 24 не пройден; с9_mandatory = true; значимых контрастов
  нет).
- Доки: отчёт S11_R6_REPORT.md, claim S11_R6_CLAIM.md (4 зафиксированных
  значения v2.1), само-аудит S11_R6_SELF_AUDIT.md, внешнее ревью R1
  (S11_R6_REVIEW.md) + ответка (S11_R6_REVIEW_ANSWERS.md).
- Инциденты: пред-чек [2,4] (триггер деградации D-9) не сохранялся в артефикте
  — фикс (narrow_precheck в support.q_d), перепуск с идентичным вердиктом
  (attempt-1 сохранён); trackio-дубль имени expS11_probe_r6_r2 (trackio 0.45.1:
  attempt-1 6c204390 / финал 9aac7ee5 — финальный = meta.script_sha256).

## M23. S11 r7 стадия −1: сборка пула n48 (s11_v3_pool48, 03.12)

- Маркер: `S11_POOL48_DONE` — последняя строка `logs/S11/s11_v3_pool48.log` (sha16
  `5c7748611884b0a1`; лог written via /tmp → cp в logs/S11).
- Скрипт: `experiments/_audit_checks/s11_v3_pool48.py` (идемпотентен: повтор только верифицирует).
- Продукт: `data/calib_pins/wiki___data_Qwen_Qwen3.5_0.8B__n48__min384__max512__plain.json`
  (sha256 `ed567c6426c27b79…`, pool_fingerprint `f2202b3bfdbc8aac`).
- Гейты сборки: G7-0 super-set (`texts[:16] == n16` побайтово, n16 sha `251ea70a…`) PASS;
  F-TOKENS: min 380 gpt2-токенов (док 9), max 5503, медиана 644, <226 — ноль.
- TZ: `docs/TZ_S11_R7_GRAFT.md` §1 F-POOL/§3 стадия −1 (v3).
- r2 (MINOR-24): явный `add_special_tokens=False` в скрипте; верификация перечитана —
  `logs/S11/s11_v3_pool48_r2.log` (sha16 `768da4c27656e65a`), пин/счётчики идентичны r1.
