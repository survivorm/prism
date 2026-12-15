<!-- ПОСТАВКА: ревьюер выдал тело только в stdout своего запуска, файл в репозитории не создан.
     Тело извлечено родителем дословно из output-0.log запуска 19dab23c-497b-46ed-a6c4-29848015477e,
     начиная с последней строки «VERDICT: REVISE» (предыдущие вхождения — текст промпта).
     Дефект доставки, содержание не правилось. Объект: experiments/e16/e16s_trajlens_metrics.py
     sha256(16)=f1b188b5cf0a05d5, commit b2902d67. -->

VERDICT: REVISE
Гейт обязан иметь известный ответ, зафиксированный до данных
TRAJLENS_METRICS_R1_DONE
Review delivered to `/tmp/tlj_metrics_r1_out.log` (58 lines, first line `VERDICT: REVISE`, last line `TRAJLENS_METRICS_R1_DONE`, 8 findings, sha256(16) of the object verified as `f1b188b5cf0a05d5` = prompt's value, selftest 9/9 confirmed green).
**Two blockers, all refuted with own numbers:**
1. **SA7 publishes a fabricated constant.** Artifact says `bias_at_real_n_over_d = 8.3` (extrapolated from the 1/n law measured at n/d ∈ [31, 500]). Direct measurement in the code's *own* setup (d=48, same u/v spectra, same `bures_w2`, n=9 → n/d=0.188, reps=400, SE≤0.41): **dev = +117.83**, and `dev·(n/d)` = 22.1 there vs the const ≈ 40 the gate asserts — the law breaks exactly where the real data live. The escape hatch printed next to it («только парная разность при равном n») is unverified, and since the bias depends on (ΣA, ΣB) at 70× the analytic W2²=1.675, equal n does not cancel it.
2. **`cka_debiased` recomputes γ per cloud** (numerator γ_A, denominator √(γ_A γ_B)) → not scale-invariant and can exceed 1: dCKA(A, 1.2A) = **1.1529**, (A, 2A) = 0.9126, (A, 5A) = 0.0012, while true CKA = 1 for every isotropic map. In a search for the metric with the largest dose response, norm drift enters at the same order as the signal, non-monotonically. Song coefficients themselves are correct: cka(A,A)=1, independent E[dCKA]=+0.00031±0.00100, mean-shift→1.
**Also:** pairing confound (two mutually independent clouds sharing only the row index give paired dCKA **+0.719**, shuffled **+0.225**; SA5's i.i.d. null has zero power against it); SA3's "PR инвариантен" clause is **vacuous** (PR is scale-invariant for *any* correction coefficient) — MC does verify the correction is right (−1.14% at n=160 vs naive −18.87%), so no blocker on axis A; `spectral_tail_share` promised in the docstring exists nowhere in the repo, and at n=256/d=1024 the `lam[:64]` slice drops **57.04%** of spectral energy irrecoverably; `peak_rss_gb` is **1036× low** (`ru_maxrss` is KB on Linux — published 0.0 for a true 0.031 GB); multiplicity quantified (Bonferroni-75 MDE = 0.817 paired SD at n=32; max-T crit95 = 3.42/3.38/3.19 for ρ = 0/0.6/0.9, cost measured 0.02 s → freeze the candidate list in a commit, one hold read with max-T over the frozen 75); `stratified(cap=256)` is a no-op at K·H=256 (smoke never exercises it) and at 512 keeps all 8 seeds but aliases the step axis, while chamfer/spread and mmd/hsic then run on different samples; cost is not the bottleneck (176 ms/cell → ~1 min for 32×5×2; 0.47 GB for three arms).
```acceptance-report
{
  "criteriaSatisfied": [
    {
      "id": "criterion-1",
      "status": "satisfied",
      "evidence": "Review file /tmp/tlj_metrics_r1_out.log: VERDICT: REVISE first line, TRAJLENS_METRICS_R1_DONE last line, 8 findings in где/что/почему/чинить/серьёзность format, every published number paired with its measurement source; residual risks listed below."
    }
  ],
  "changedFiles": [
    "/tmp/tlj_metrics_r1_out.log"
  ],
  "testsAddedOrUpdated": [],
  "commandsRun": [
    {
      "command": "sha256sum experiments/e16/e16s_trajlens_metrics.py | cut -c1-16",
      "result": "passed",
      "summary": "f1b188b5cf0a05d5 = prompt's value; file is at commit b2902d67"
    },
    {
      "command": ".venv/bin/python MC: PR on diag(1..48), dCKA identities/scale/pairing, spec tail share, metrics_for_pair timing, bures bias curve",
      "result": "passed",
      "summary": "E[pr_u]=-1.14% vs PR_true; dCKA(1.2A)=1.153; paired trend null dCKA=+0.719; tail_share=0.5704; 176 ms/cell; bures dev=+117.83 at n/d=0.188"
    },
    {
      "command": "python max-T sign-flip + Bonferroni power calc (scipy)",
      "result": "passed",
      "summary": "t_crit(0.05/75,df=31)=3.782, MDE80=0.817, max-T crit95 3.19-3.42, cost 0.02 s"
    },
    {
      "command": "grep -cP CJK / grep -nP mixed-script on the review file",
      "result": "passed",
      "summary": "0 CJK matches, 0 mixed-script matches (exit codes taken from grep, not from head)"
    }
  ],
  "validationOutput": [
    "lines=58 verdict=VERDICT: REVISE last=TRAJLENS_METRICS_R1_DONE; findings=8; words preserved across re-wrap (1430 -> 1430)",
    "artifact selftest: gates 9/9, status=ok, peak_rss_gb=0.0 (bug: ru_maxrss/1024**3, true VmHWM 32316 kB)",
    "d=48 n=9 n/d=0.188 dev=+117.8262+-0.4082 vs published 8.3"
  ],
  "residualRisks": [
    "Delivery-path conflict: the program prompt demands docs/dynamic/TRAJLENS_METRICS_CODE_REVIEW_R1.md, the run's authoritative output path is /tmp/tlj_metrics_r1_out.log; I wrote only the latter, so the parent must relocate/copy it or rule 9 (review-exists-as-file-in-repo) is unmet.",
    "Tool-call budget exceeded: 17 calls vs the stated <=14 (one failed script and the final line-wrap/scan pass).",
    "The two blocking numbers are computed on synthetic diag-sigma setups at the code's own n/d ratio; bias/behaviour at the real d=1024 bundles is not measured (magnitude transfers only through the n/d argument).",
    "Pairing-confound control uses a synthetic index-trend construction; the real co-drift magnitude on FP/Q8 bundles is unknown until data exist.",
    "Did not verify from e16s_trajlens_gen.py whether step t=0 hidden states are identical across seeds (the dedup decision in finding 8), and n_prompts=32 was taken from the prompt, not from the (absent) bundles.",
    "Files were not committed; review artifact lives in /tmp only."
  ],
  "noStagedFiles": true,
  "diffSummary": "No repository files touched; created /tmp/tlj_metrics_r1_out.log (58-line review: 2 blockers, 6 non-blockers).",
  "reviewFindings": [
    "blocker: experiments/e16/e16s_trajlens_metrics.py:425 (SA7) - published bias_at_real_n_over_d=8.3 is a 160x extrapolation outside the measured range; direct measurement at the same d=48, n/d=0.188 gives +117.83+-0.41, and the 1/n law's const=40 becomes 22.1, so the paired-difference escape hatch is unverified",
    "blocker: experiments/e16/e16s_trajlens_metrics.py:120-145 (hsic1/cka_debiased) - gamma recomputed per cloud, so CKA is not scale-invariant and exceeds 1: 1.1529 at s=1.2, 0.0012 at s=5 while true CKA=1; fix by passing one gamma into all three hsic1 calls",
    "правка: cka_debiased measures co-drift along the shared (seed,step) index, not cloud similarity: paired +0.719 vs shuffled +0.225 on independent clouds; SA5 null has no power against it",
    "правка: SA3_scale_log_tr cannot detect a wrong PR correction (PR scale-invariant for any coefficient); spec_w1 has no known-answer gate at all and promised spectral_tail_share is computed nowhere while lam[:64] drops 57.04% of energy irrecoverably",
    "правка: main() peak_rss_gb divides ru_maxrss (KB on Linux) by 1024**3 -> 1036x under-report (published 0.0 vs true 0.031 GB)",
    "правка: 75 candidates at unit=prompt need a frozen pre-registered list plus max-T over the family (MDE 0.817 vs 0.509 uncorrected); noise floor must use the same max-T",
    "правка: stratified(cap=256) is a no-op at K*H=256 (smoke never exercises it), aliases the step axis at 512, and chamfer/spread vs mmd/hsic/bures then run on different sample sizes",
    "правка: irreversible pre-first-number decisions (freeze list, dedup of step 0, deterministic seed split, per-prompt aggregation over layers, R=e4/e8 naming) + duplicated work: mmd_rbf twice (16.5 of 176 ms/cell), t_loop three times"
  ],
  "manualNotes": "PR U-statistic correction (axis A) was checked and is CORRECT (-1.14% / -0.78% vs PR_true at n=160/256; naive -18.87% / -12.74%), so I did not raise it as a blocker - only the vacuity of its gate. HSIC1 coefficients match Song et al. (verified by three known answers). Cost axis F is not the bottleneck: ~1 min and 0.47 GB for 32 prompts x 5 layers x 2 arms; the real risk in that axis is the fake RSS counter. Parent should move the file to docs/dynamic/TRAJLENS_METRICS_CODE_REVIEW_R1.md, since the run-specific /tmp path conflicts with the program's delivery rule."
}
```
TRAJLENS_METRICS_R1_DONE
