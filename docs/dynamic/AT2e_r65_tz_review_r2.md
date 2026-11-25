# Ре-ревью ТЗ r6.5 (r2)
1. M1: да — (б): старты = «3 высших λ среди 32 B0-направлений по cand_lam_tprime, исключив v0_idx, если B0»: v0_idx<32 → ранги 2,3,4; v0_idx=32 (pencil) → 1,2,3, «ровно 3 старта в обоих случаях».
2. M2: да — (а) явно: null (L12 t32) `gqr_seed = SEED_NULL + doc_idx*2 + L_idx`, «отдельный namespace 1235..1241 — НЕ пересекается с trained 0..7, ref 1000..1015».
3. M3: да — (б): «Фиксированная конвенция (M3)»: A_Q = 100·#{i: A_sham_i<A_real}/3, A_Q≥75 ⇔ A_real = strict-max пула, FPR(H₀)=1/4=0.25.
4. m1: да — (б): «r6.5-пасс pos_robustness остаётся по 0.95 (не меняется); cos_gate_r65 — отдельное report-поле»; (е): то же в invariants (r6_4_pos_robustness=True, «r6.5-пасс остаётся по 0.95; cos_gate_r65 — отдельное report-поле»).
5. m2: да — (б): примечание (m2) про c3/c11 (eta_floor i=1, len(traj)=0 ⇒ A_real — значение СТАРТА) + флаг `real_tprime_no_steps = (len(traj)==0)`; продублировано в (д) отчёта.
6. m3: да — (б): «Слабый пилот (m3): 63 выборки, внутриклеточно коррелированы… report-only, точечное значение; r6.6-пререг — bootstrap-CI, не точка».

VERDICT: PASS
AT2E_R65_TZ_REVIEW_R2_DONE
