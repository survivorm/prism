РОЛЬ: ты — внешний ревьюер. Твоя задача — проверить РЕЗУЛЬТАТЫ (утверждения и числа)
автора, приведённые ниже. У ТЕБЯ НЕТ доступа к файлам и исполнению кода: ты видишь ТОЛЬКО
доказательства, приведённые в этом сообщении. Всё, чего нет в доказательствах, — UNVERIFIABLE.

ПРАВИЛА:
1. По каждому утверждению C1–C12: вердикт CONFIRMED / CONTRADICTED / PARTIAL / UNVERIFIABLE
   + обоснование 1–3 предложениями со ссылкой на конкретную строку/число из доказательств.
   CONFIRMED — только если доказательства прямо поддерживают. Если цифра не сходится
   с арифметикой — CONTRADICTED, покажи свой пересчёт.
2. ВНИМАНИЕ на арифметику: пересчитай самостоятельно все max/доли/проценты/соотношения
   (B_mach, residual %, 2·B_mach, t_first, n_pos_rev_inf).
3. После списка — раздел «Внутренние противоречия»: расхождения МЕЖДУ разделами доказательств
   (если число в логе 0.3108, а в артефакте 0.3109 — это противоречие).
4. Раздел «Недостаточные оговорки»: что заявлено как факт, но по доказательствам — оценка
   (и наоборот).
5. Строго: сомневаешься — пиши PARTIAL/UNVERIFIABLE, не угадывай в пользу автора.
   Твоя работа — ловить ошибки, а не хвалить.

КОНТЕКСТ (что такое этот эксперимент, один абзац):
E2 r2 измеряет «полосу машины» B_mach (оценщик машинного шума) на ОБЪЕКТЕ ЛИНИИ: по-позиционный
KL(p_Q‖p_F) (p = softmax float64 от логитов; Q — квантованная модель, F — полная; readout — полный
E), статистика equal-doc (среднее по документам по-документных средних), скоуп: 16 документов,
939 позиций, V=248320, d=1024, CPU-only (torch, 12 потоков). B_mach = max|arm − baseline| по
«вооружённым» классам возмущений (MACHINE_ARMS: doc_order_rev, seed_perm_rows, threads_1,
threads_4, store_fp16_read, inv_lam0, pinv_lam0, baseline_rerun — по 8 на канал measure и fit).
λ-армы (solve_lam_x3/div3) ИСКЛЮЧЕНЫ из полосы как чувствительность метода — ОБЪЯВЛЕННО
как ревизия правила (machine_subrevision r2, до данных). deliberate_wrong_op (Θ = I + N(0,1),
seed 20261214) — положительный контроль, тоже вне полосы. Порог «2×B_mach» — конвенция TZ
(machine floor), НЕ статистическая значимость и НЕ CI (объявлено в rule артефакта).
Канал fit: линейный ridge-оператор Θ: h_Q→h_F (восстановление скрытого состояния); baseline_fit
— оценка после применения Θ; армы — возмущения на том же канале.

УТВЕРЖДЕНИЯ (проверяй каждое):
C1: B_mach(линия, measure) = 1.5038e-05 nat, worst arm = store_fp16_read.
C2: B_mach(линия, fit) = 4.480e-07 nat, worst arm = store_fp16_read.
C3: B_mach max = 1.5038e-05; 2·B_mach = 3.008e-05 nat.
C4: baseline(линия, equal-doc) = 0.31077387; position-weighted = 0.31113971.
C5: equal-doc инвариантен к порядку доков: baseline = baseline_rerun = doc_order_rev
    (все 0.31077387, Δ = 0.0).
C6: Все 5 pre-гейтов прошли: G-экв = 0.0 (порог ≤1e-12), uniform-identity = 7.105e-15 (≤1e-12),
    zero-op = 1.599e-14 (≤1e-9), manual-synthetic = 4.441e-16 (≤1e-14), index-integrity = 0.0 (≤1e-12).
C7: Положительный контроль: Δ = 19.208 nat ≥ порога 1e-3 (порог объявлен ДО данных).
C8: Все 8 проверяемых претензий ABOVE_BAND (|value| > 3.008e-05); covered_by_this_band = true
    ровно у 2 (exp123 hidden = 0.26648870; exp123 ceiling_hidden = 0.28352548); остальные 6
    (head, total, interaction, D_chord ×3) — covered_by_this_band = false с объявленными причинами.
C9: Fit-канал: ridge Θ снижает line-KL с 0.31077387 до 0.01663198 (остаток 5.35 %);
    λ÷3 → 0.00738918 (2.38 %); λ×3 → 0.03867079 (12.44 %).
C10: Стоимость 443.3 с ≤ бюджета 2040 с (17 arm × 120 с); t_first = 22.1 с < 240 с (M7-STOP не сработал).
C11: у arm deliberate_wrong_op rev_equal_doc = "inf" опубликован СТРОКОЙ (заявленный результат,
     не баг: float64-андерфлоу p_Q = 0.0 в точках, где p_F > 0; измерение причины: 347 из 939
     позиций = 36.95 %); line-метрика конечна (19.2248), гейты используют line-метрику.
C12: Краш первого прогона (r2) и успешный повтор (r2b) оба записаны в trackio-реестр:
     status=crash (finished 23:00:53) и status=ok (finished 23:26:08) — краш не молча.

════════════════════════════════
ДОКАЗАТЕЛЬСТВО 1: полный лог прогона r2b (45 строк, коммит-лог)
════════════════════════════════
[23:18:47] store: n_all=30748 d=1024 V=248320 | скоуп 16 доков ⇒ 939 позиций [0,939) | sha=c8da78f76c0004b5 commit=b0ecb60a6 dirty=True r1: sha=e1d730fa1aff3f6d commit_r1=b0ecb60a6
[23:18:49] гейт G-экв (field_metrics, 64 поз): max|KL_mine − KL_line| = 0.000e+00 (порог 1e-12)
[23:18:49] гейт uniform (raw-softmax, 3 поз): max|KL(p‖uniform) − (logV − H)| = 7.105e-15 (порог 1e-12)
[23:18:49] гейт нулевого оператора (64 поз): max|KL(Θ=0) − (−logV − mean log p_F)| = 1.599e-14 (порог 1e-9)
[23:18:49] гейт ручной счётчик (V=128, 2 поз): max|Δ| = 4.441e-16 (порог 1e-14)
[23:18:49] гейт index-integrity (64 поз): max|KL| = 0.000e+00 (порог 1e-12)
[23:18:49] канал measure (обе ориентации; primary = line equal-doc):
[23:19:14]   [measure] baseline                   thr=12  line_eq_doc=0.31077387 line_pos=0.31113971 rev_eq_doc=0.28690037 (22.1 с)
[23:19:35]   [measure] baseline_rerun             thr=12  line_eq_doc=0.31077387 line_pos=0.31113971 rev_eq_doc=0.28690037 (21.2 с)
[23:19:56]   [measure] doc_order_rev              thr=12  line_eq_doc=0.31077387 line_pos=0.31113970 rev_eq_doc=0.28690037 (21.3 с)
[23:20:19]   [measure] seed_perm_rows             thr=12  line_eq_doc=0.31077389 line_pos=0.31113972 rev_eq_doc=0.28690038 (22.7 с)
[23:20:47]   [measure] threads_1                  thr=1   line_eq_doc=0.31077385 line_pos=0.31113968 rev_eq_doc=0.28690033 (40.0 с)
[23:20:47] гейт threads: t(1)/t(12) = 1.854 (порог 1.2, до данных)
[23:21:11]   [measure] threads_4                  thr=4   line_eq_doc=0.31077387 line_pos=0.31113971 rev_eq_doc=0.28690037 (24.2 с)
[23:21:32]   [measure] store_fp16_read            thr=12  line_eq_doc=0.31078891 line_pos=0.31115575 rev_eq_doc=0.28691003 (20.8 с)
[23:21:32] канал fit (ridge Θ: h_Q→h_F; обе ориентации):
[23:22:00]   [fit] solve_lam0                 thr=12  line_eq_doc=0.01663198 line_pos=0.01662575 rev_eq_doc=0.01666103 (27.5 с)
[23:22:21]   [fit] inv_lam0                   thr=12  line_eq_doc=0.01663198 line_pos=0.01662575 rev_eq_doc=0.01666103 (21.0 с)
[23:23:09]   [fit] pinv_lam0                  thr=12  line_eq_doc=0.01663198 line_pos=0.01662575 rev_eq_doc=0.01666103 (34.1 с)
[23:23:31]   [fit] solve_lam_x3               thr=12  line_eq_doc=0.03867079 line_pos=0.03868192 rev_eq_doc=0.03873480 (21.8 с)
[23:23:53]   [fit] solve_lam_div3             thr=12  line_eq_doc=0.00738918 line_pos=0.00737965 rev_eq_doc=0.00740345 (22.1 с)
[23:24:21]   [fit] doc_order_rev              thr=12  line_eq_doc=0.01663198 line_pos=0.01662575 rev_eq_doc=0.01666103 (27.8 с)
[23:24:51]   [fit] seed_perm_rows             thr=12  line_eq_doc=0.01663204 line_pos=0.01662582 rev_eq_doc=0.01666110 (30.0 с)
[23:25:12]   [fit] store_fp16_read            thr=12  line_eq_doc=0.01663243 line_pos=0.01662625 rev_eq_doc=0.01666154 (20.8 с)
[23:25:49]   [fit] threads_1                  thr=1   line_eq_doc=0.01663198 line_pos=0.01662575 rev_eq_doc=0.01666103 (37.0 с)
[23:26:08]   [fit] deliberate_wrong_op        thr=12  line_eq_doc=19.22478967 line_pos=19.26782860 rev_eq_doc=inf (18.7 с)
[23:26:08] гейт положительный контроль: Δ = 19.208158 nat (порог ≥ 0.001 — до данных)
[23:26:08] гейт повтор baseline: |Δ| = 0.000e+00 (порог ≤ 1e-09, до данных)
[23:26:08] нефинитные значения в артефакте (заявлены строкой): res.arms[16].rev_equal_doc=inf, res.arms[16].rev_pos=inf
[23:26:08] B_mach(линия) measure 1.504e-05 (store_fp16_read) | fit 4.480e-07 (store_fp16_read) | max 1.504e-05 | 2·B_mach = 3.008e-05
[23:26:08] baseline(линия): measure eq_doc=0.31077387 pos=0.31113971 | fit eq_doc=0.01663198
[23:26:08] baseline(rev r1-метрика): measure eq_doc=0.28690037 pos=0.28545976 | fit eq_doc=0.01666103
[23:26:08] претензий 8, ABOVE_BAND: 8 (covered_by_this_band: 2) | cost 443 с (IN_BAND)
[23:26:08] артефакт /home/survivor/work/prism/results/E16s/sb6_e2_bmach_r2.json
E2_BMACH_DONE
RUN_RC=0

════════════════════════════════
ДОКАЗАТЕЛЬСТВО 2: поля артефакта (JSON, точные значения)
════════════════════════════════
meta: script_sha=c8da78f76c0004b5cce70d335c59e150edb536c40d30e364288c87ffcefa4882 (sha исполненного
скрипта; закоммичен побайто в git в том же коммите), git_commit=b0ecb60a6, machine_subrevision=r2,
revision=r2, duration_s=443.3, n_pos_scope=939, n_docs_scope=16, V=248320, d=1024,
metric_object="line = KL(p_Q‖p_F) ≡ field_metrics (e16s_sb1), equal-doc (primary); rev = KL(p_F‖p_Q) — вторично"

B_mach (артефакт):
  measure: B_mach_nat=1.5038430553504512e-05, worst_arm=store_fp16_read, baseline_line_equal_doc=0.31077387
  fit:     B_mach_nat=4.4802152891071367e-07, worst_arm=store_fp16_read, baseline_line_equal_doc=0.01663198
  max:     1.5038430553504512e-05
  (арм-значения measure из лога: baseline_rerun Δ=0, doc_order_rev Δ=0, seed_perm_rows Δ=2.2e-08
   (0.31077389−0.31077387), threads_1 Δ=2.9e-08 (0.31077385−0.31077387), threads_4 Δ=0,
   store_fp16_read Δ=1.5038e-05 (0.31078891−0.31077387))
  (арм-значения fit из лога: inv Δ=0, pinv Δ=0, doc_order_rev Δ=0, seed Δ=6e-08,
   store_fp16_read Δ=4.48e-07 (0.01663243−0.01663198), threads_1 Δ=0)

gates (артефакт): G_equiv_line_max_abs=0.0, uniform_identity_indep_max_abs=7.105427357601002e-15,
  zero_op_max_abs=1.5987211554602254e-14, manual_synthetic_max_abs=4.440892098500626e-16,
  index_integrity_max_abs=0.0, threads_branch_time_ratio_1v12=1.854,
  positive_control_delta=19.208157695511165, baseline_rerun_dev=0.0

claims_vs_2Bmach (артефакт; all passes_gt_2Bmach=true, all status=ABOVE_BAND):
  1. exp123 cells[hidden]: 0.2664887015454505, ci95=[0.25878259, 0.27432094], covered_by_this_band=true
  2. exp123 cells[head]: 0.04557146859202159, ci95=[0.04475691, 0.04641656], covered=false
     (reason: readout через E_Q=fake_quant(E); baseline и arm'ы — полный E)
  3. exp123 cells[total]: 0.32909695142405426, ci95=[0.32111212, 0.33724558], covered=false (reason: E_Q-readout)
  4. exp123 interaction: 0.017036781286582217, ci95=[0.01574583, 0.01835936], covered=false
     (reason: разность двух величин; полоса разности ≠ полоса одной величины)
  5. exp123 ceiling_hidden: 0.2835254828320327, ci95=[0.27581876, 0.29179946], covered=true
  6. exp118 D_chord ℓ=3: 0.026469, covered=false (reason: in-network машина exp118 + разность)
  7. exp118 D_chord ℓ=11: 0.023042, covered=false (reason: то же)
  8. exp118 D_chord ℓ=23: 0.021872, covered=false (reason: то же)
  two_B_mach = 3.0076861107009023e-05 (у всех 8)

lambda_sensitivity_nat (артефакт; ВНЕ полосы, объявлено): solve_lam_x3: 0.02203881, solve_lam_div3: 0.00924280
solver_devs_nat (артефакт; ВНЕ полосы): inv_vs_solve=0.0, pinv_vs_solve=0.0

tz_cost_check (артефакт): tz_arm_budget_s=120, n_arms=17, tz_total_budget_s=2040,
  measured_total_s=443.3, t_first_arm_s=22.1, stop_rule="t_first > 2×120 с ⇒ STOP", verdict=IN_BAND

arms[16] (deliberate_wrong_op): rev_equal_doc="inf" (строка), rev_pos="inf" (строка),
  n_pos=939, line_equal_doc=19.22478967
meta.nonfinite_published_as_strings = ["res.arms[16].rev_equal_doc=inf", "res.arms[16].rev_pos=inf"]
Измерение причины (отдельный диагностический прогон, тот же seed 20261214 и скоуп 939 позиций):
  347 из 939 позиций (36.95 %) имеют хотя бы один v с p_Q(v) = 0.0 при p_F(v) > 0
  (float64: log(0) = −inf ⇒ вклад p_F(v)·(log p_F(v) − log p_Q(v)) = +inf в сумму rev-KL)

trackio-реестр (SQLite .trackio/prism.db, таблица metrics, run_name=sb6_e2_bmach_r2):
  прогон 1 (краш):  последняя точка step=1962.86 status=crash, finished_at=2026-12-07T23:00:53
  прогон 2 (r2b):   последняя точка step=443.3  status=ok,    finished_at=2026-12-07T23:26:08

rule (артефакт): "эффект публикуется только при |эффект| > 2·B_mach(линия); иначе MDE_BOUND.
  2× — конвенция TZ (machine floor), НЕ доказательство статистической значимости и НЕ включает
  статистический шум (CI). Полоса — lower bound по вооружённым классам возмущений, не CI."

════════════════════════════════
ФОРМАТ ФИНАЛЬНОГО ВЫВОДА (строго):
<по C1–C12: вердикт + обоснование>
## Внутренние противоречия
<список или «не найдено»>
## Недостаточные оговорки
<список или «не найдено»>
## Итог
<2–4 предложения>
VERDICT: PASS|REVISE|FAIL
REVIEW_QWEN4_DONE

PASS = существенных ошибок нет (незначительные стилистические — не блокируют).
REVISE = есть поправки к числам/формулировкам, но направление верное.
FAIL = ключевое утверждение опровергнуто доказательствами или арифметика не сходится.
