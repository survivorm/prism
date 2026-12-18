#!/usr/bin/env python3
"""Push one or more kernels to Kaggle.

Usage:
    uv run python3 push_all.py              # push nothing (default)
    uv run python3 push_all.py --exp exp13  # push kernel-exp13
    uv run python3 push_all.py --exp exp13 exp15  # push both
    uv run python3 push_all.py --all        # push all
"""

import argparse
import subprocess
import sys
import os

KAGGLE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(KAGGLE_DIR)

KERNELS = {
    # --- AT8_1 T8.1 (пороговое возбуждение; formerly AT0_8) ---
    "at08_threshold": {
        "dir": "kernel-at08",
        "slug": "prism-at08-threshold",
        "id": "voroninmichael/prism-at08-threshold",
        "title": "Prism: at08-threshold",
        "exp_file": "experiments/at8/AT8_1_threshold.py",
        "note": "T8.1: 13 λ × 3 сида × (6 main + 4 holdout + генерация) + бисекция; "
                "torch-fallback (без fla — численная согласованность с CPU-смоуком), "
                "T4 GPU fp32; артефакты в /kaggle/working/results (pull: kaggle kernels "
                "pull --kernel voroninmichael/prism-at08-threshold).",
    },
    # --- Mandatory / optional GPU re-runs (audit GPU-queue items 1-6) ---
    # runner_extra = Python kwargs lines injected into runner_<exp>(...) by
    # build_kernel (it auto-passes model/device/results). NOT CLI flags.
    # id/slug are PROVISIONAL for never-pushed kernels: after the first
    # successful push kaggle derives the canonical slug from the title —
    # update id/slug to match (re-push 409-conflicts otherwise, see exp17).
    "exp6_l18_snr": {
        "dir": "kernel-exp6l18",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp6-l18-snr",
        "title": "Prism: exp6-l18-snr",
        "exp_file": "experiments/exp6_l18_snr.py",
        "runner_extra": "kwargs['n_samples'] = 8\nkwargs['K'] = 256\nimport os as _os; _os.environ['PRISM_CALIB_PIN_WRITE'] = '1'; _os.environ['PRISM_CALIB_PIN_DIR'] = '/kaggle/working/calib_pins'\n",
        "note": "строка была устаревшей: артефакт НЕ терялся — он восстановлен ещё в 969ad49 "
                "(проверять `git log -- results/<файл>`, а не верити заметке в реестре). "
                "Пересъёмка 05.11 (v4) воспроизвела его на ДРУГОМ пуле до 4-7 значащих: "
                "SNR 27531.65088→27531.65063, gauge_share 0.602→0.198 (r=4→64), "
                "PR 2.149→16.912. Вывод: метрики E-6/L18 при N=8 нечувствительны к "
                "выборке пула; новый прогон лежит отдельным файлом "
                "results/exp6_l18_snr_redo0511.json, канонический не перезаписан.",
    },
    "exp2_heatmap": {
        "dir": "kernel-exp2",
        "slug": "prism-exp2-heatmap",
        "id": "voroninmichael/prism-exp2-heatmap",
        "title": "Prism: exp2-heatmap",
        "exp_file": "experiments/exp2_heatmap.py",
        "runner_extra": "kwargs['n_samples'] = 8\nkwargs['K'] = 64\nkwargs['max_length'] = 64\nkwargs['min_length'] = 32\nkwargs['dtype'] = 'float16'\nimport os as _os; _os.environ['PRISM_CALIB_PIN_WRITE'] = '1'; _os.environ['PRISM_CALIB_PIN_DIR'] = '/kaggle/working/calib_pins'\n",
        "note": "optional: full 32x24 heatmap, n=8, K=64 (was thin n=3/K=8).",
    },
    # --- аудит v6: перегенерации, у которых обвязка уже есть или тривиальна ---
    "exp3_ablation": {
        "dir": "kernel-exp3",
        "slug": "prism-exp3-ablation",
        "id": "voroninmichael/prism-exp3-ablation",
        "title": "Prism: exp3-ablation",
        "exp_file": "experiments/exp3_ablation.py",
        "runner_extra": "kwargs['n_samples'] = 4\nkwargs['K'] = 32\n",
        "note": "аудит v6 F7: null-столбец «случайная ортогональная R» (1.02 ± 0.01) "
                "посчитан дефектной матрицей (clamp(min=0) обнулял ~53 % столбцов, "
                "max|QQᵀ−I| = 0.67) и без seed. Код починен (seed=0, одна R на все "
                "слои); без перегенерации опубликованное число неизвлекаемо из текущего "
                "кода. Протокол как в закоммиченном exp3_ablation.json (N=4, K=32).",
    },
    "exp2a_cka_identity": {
        "dir": "kernel-exp2a",
        "slug": "prism-exp2a-cka-identity",
        "id": "voroninmichael/prism-exp2a-cka-identity",
        "title": "Prism: exp2a-cka-identity",
        "exp_file": "experiments/exp2a_cka_identity.py",
        "runner_extra": "kwargs['n_samples'] = 5\n",
        "note": "аудит v6 F15 + F3: артефакта exp2a никогда не было, потому что CLI "
                "падал с TypeError (main(**vars(args)) получал self_check). Починено, "
                "--self-check проходит (CKA(X,X)=1.000000, инварианты масштаба/сдвига/"
                "перестановки). Нужен эмпирический identity-контроль 4B→4B и 0.8B→0.8B, "
                "на котором висит интерпретация низких CKA у E-2/E-2a.",
    },
    "exp4_k_sensitivity": {
        "dir": "kernel-exp4k",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp4-k-sensitivity",
        "title": "Prism: exp4-k-sensitivity",
        "exp_file": "experiments/exp4_k_sensitivity.py",
        "runner_extra": "kwargs['n_samples'] = 4\n",
        "note": "fixed: cross-bridge 4B->0.8B (v1 broken self-bridge) + K->256, n=4.",
    },
    "exp11c_defrag_bridge": {
        "dir": "kernel-exp11c",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp11c-defrag-bridge",
        "title": "Prism: exp11c-defrag-bridge",
        "exp_file": "experiments/exp11c_defrag_bridge.py",
        "runner_extra": "kwargs['n_samples'] = 8\n",
        "note": "n=8 (was n=1): bridge degradation vs defrag r.",
    },
    "exp10b_gauge_bridge": {
        "dir": "kernel-exp10b",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp10b-gauge-bridge",
        "title": "Prism: exp10b-gauge-bridge",
        "exp_file": "experiments/exp10b_gauge_bridge.py",
        "runner_extra": "kwargs['n_samples'] = 8\n",
        "note": "n=8 (was n=1): gauge/bridge.",
    },
    "exp4_top_p_tokens": {
        "dir": "kernel-exp4topp",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp4-top-p-tokens",
        "title": "Prism: exp4-top-p-tokens",
        "exp_file": "experiments/exp4_top_p_tokens.py",
        "runner_extra": "kwargs['n_samples'] = 4\n",
        "note": "optional: token-set-bias claim (never ran).",
    },
    "exp13": {
        "dir": "kernel-exp13",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp13-domain-esg",
        "title": "Prism: Domain-specific ESG",
        "sources": ["voroninmichael/prism-exp13-domain-esg"],
    },
    "exp14": {
        "dir": "kernel-exp14",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp14-snr-pr",
        "title": "Prism: SNR & Participation Ratio",
        "sources": ["voroninmichael/prism-exp14-snr-pr"],
    },
    "exp15": {
        "dir": "kernel-exp15",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp15-gdn-anchors",
        "title": "Prism: GDN Anchor Shifts",
        "sources": ["voroninmichael/prism-exp15-gdn-anchors"],
    },
    "exp6": {
        "dir": "kernel-exp6",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-kl-baseline",
        "title": "Prism: KL Baseline",
        "sources": ["voroninmichael/prism-kl-baseline"],
    },
    "exp16_stage0": {
        "dir": "kernel-exp16",
        # Canonical slug on Kaggle (title-derived). The old slug
        # 'prism-exp16-stage0-targets' is a stale handle: `kernels pull`->404,
        # not in `kaggle kernels list`, rejected as a kernel source by the
        # server. Only the legacy `kernels output` path still resolves it.
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/exp16-stage-0-target-jacobian-cache",
        "title": "Exp16: Stage 0 - Target Jacobian Cache",
        "exp_file": "experiments/exp16_stage0_targets.py",
        # Producer: no kernel source (models via HF, targets computed fresh).
        "sources": [],
    },
    "exp16_readout": {
        "dir": "kernel-exp16r",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-readout-pull",
        "title": "Prism: Readout Pull",
        "exp_file": "experiments/exp16_readout_pull.py",
        "sources": ["voroninmichael/exp16-stage-0-target-jacobian-cache"],
        # Dataset fallback: targets also as a dataset (kernel-outputs mount
        # of the stage0 kernel has been unreliable — new slug never mounted).
        "datasets": ["voroninmichael/prism-exp16-targets"],
    },
    "exp17": {
        "dir": "kernel-exp17",
        # Live kernel slug: title 'Prism: LoRA Distillation' resolves to
        # prism-lora-distillation (kaggle derives the handle from the title).
        # The old prism-exp17-lora-distill id 409-conflicts (title != id).
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-lora-distillation",
        "title": "Prism: LoRA Distillation",
        # Explicit: glob exp17_*.py now also matches exp17_grad_sanity.py.
        "exp_file": "experiments/exp17_lora_distill.py",
        "sources": ["voroninmichael/exp16-stage-0-target-jacobian-cache"],
        "datasets": ["voroninmichael/prism-exp16-targets"],
        # Pending push (audit): pairs 4_3, 1000 steps (~9.2h, fits one 12h
        # quota); default order (1st + 2nd HVP). 300-step both-orders anchor
        # JSON already committed.
        "runner_extra": (
            "kwargs['pairs'] = '4_3'\n"
            "kwargs['steps'] = 1000\n"
        ),
    },
    "exp16_4_3": {
        # B2 mini-kernel: exp17 v23 on a single pair (4,3) + finite-diff
        # spot check. 0.8B student (fp32 J chain); 4B targets come from
        # the stage0 cache (4B never loaded).
        "dir": "kernel-exp16_4_3",
        # Actual Kaggle slug is title-derived: prism-exp16-4-3-v23-single-pair-fd-check
        # (registry id must match it or re-push 409-conflicts, like exp17 did).
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp16-4-3-v23-single-pair-fd-check",
        "title": "Prism: Exp16 4_3 (v23 single pair + FD check)",
        "exp_file": "experiments/exp17_lora_distill.py",
        "sources": ["voroninmichael/exp16-stage-0-target-jacobian-cache"],
        "datasets": ["voroninmichael/prism-exp16-targets"],
        "runner_extra": (
            "if 'pairs' in params: kwargs['pairs'] = '4_3'\n"
            "if 'steps' in params: kwargs['steps'] = 300\n"
            "if 'fd_check' in params: kwargs['fd_check'] = 0  # v23.2b: FD off-kernel (OOM-killed T4); run locally\n"
        ),
    },
    "exp18": {
        "dir": "kernel-exp18",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp18-logit-kd",
        "title": "Prism: Logit KD Control",
        "exp_file": "experiments/exp18_logit_kd.py",
        "sources": ["voroninmichael/exp16-stage-0-target-jacobian-cache"],
        "datasets": ["voroninmichael/prism-exp16-targets"],
    },
    "exp01": {
        "dir": "kernel-exp01",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp01-coherence",
        "title": "Prism: exp01-coherence",
        "exp_file": "experiments/exp01_coherence.py",
        "calib_pins": ["wiki", "math", "code", "chat"],
        "runner_extra": "kwargs['n_samples'] = 8\nkwargs['K'] = 64\n",
        "note": "Exp 0.1 coherence length: C(delta) curves, 4 domains x 4 layers {6,12,18,22}, n=8/K=64. Kill-switch for ESG/Exp 0.2. GPU after quota reset (~09-14).",
    },
    "exp7_cka": {
        "dir": "kernel-exp7",
        "slug": "prism-exp7-cka-baseline",
        "id": "voroninmichael/prism-exp7-cka-baseline",
        "title": "Prism: exp7-cka-baseline",
        "exp_file": "experiments/exp7_cka_baseline.py",
        "runner_extra": "import json as _j, os as _o, os as _os\n_gap_prev = {\"0->0\": 1.026447, \"3->2\": 0.976696, \"6->4\": 0.970848, \"9->7\": 0.923365, \"12->9\": 0.877483, \"15->11\": 0.7959, \"18->13\": 0.730435, \"21->16\": 0.712299, \"24->18\": 0.687682, \"27->20\": 0.69311, \"30->22\": 0.500969}\n_o.makedirs('/kaggle/working/prev', exist_ok=True)\n_j.dump({'gap': _gap_prev}, open('/kaggle/working/prev/exp7_cka_baseline.json', 'w'))\nkwargs['reuse_gap_from'] = '/kaggle/working/prev/exp7_cka_baseline.json'\nkwargs['n_samples'] = 1024\nkwargs['dtype'] = 'float16'\nkwargs['max_length'] = 64\nkwargs['min_length'] = 32\n_os.environ['PRISM_CALIB_PIN_WRITE'] = '1'\n_os.environ['PRISM_CALIB_PIN_DIR'] = '/kaggle/working/calib_pins'\n",
        "note": "R14: E-7 на настоящем CKA (standard) при N=1024 — при N=5 метрика вырождена (нуль 0.99713 против контроля 0.99790), а посаженный общий фактор даёт над perm-нулём +0.18 только при N=1024. 4B в fp16: в fp32 16 ГБ весов не влезает на T4 рядом с 0.8B. Шаг gap не пересчитывается (fp16-автограду нет доверия), берётся из закоммиченного артефакта, те же 11 пар слоёв. Пин пула (N=1024, min32/max64) пишется в вывод.",
    },
    "exp27": {
        "dir": "kernel-exp27",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp27-noise-floor",
        "title": "Prism: exp27-noise-floor",
        "exp_file": "experiments/exp27_noise_floor.py",
        "runner_extra": "",
        "note": "Exp 27: noise-floor calibration (r_eff -> F) + S/K/position sweeps, layers {6,12,18,19,22,23} (19,23 full-attention), 256-token pool, nested U128. ~5.4k J, ~2.5-3h T4.",
    },
    # exp27c = the SAME producer as exp27b with column_mode="positional"
    # (audit4 Q10, strict): every position's J columns are ITS OWN top-128, so `p`
    # is a real softmax truncation instead of a corpus-frequency basis. Writes
    # exp27c_jcache_L*.pt (never touches the published exp27b cache) and carries
    # UTOP [(dom,si)] -> [S,K] plus column_mode for fail-loud reader checks.
    # Expect several pushes: ~12-16 h of T4 total, per-layer ckpts + self-source
    # mount make each push resume where the previous one was cut off.
    "exp27c": {
        "dir": "kernel-exp27c",
        "slug": "prism-exp27c-positional-cache",
        "id": "voroninmichael/prism-exp27c-positional-cache",
        "title": "Prism: exp27c-positional-cache",
        "exp_file": "experiments/exp27b_dense.py",
        "runner_extra": "kwargs['column_mode'] = 'positional'\n",
        "note": "Q10 strict: per-position top-K columns (new basis). Gate for the "
                "whole cache-dependent recompute: sentinel rate must collapse and "
                "g_uni must become 'uniform over this position's top-K'.",
    },
    "exp27b": {
        "dir": "kernel-exp27b",
        "slug": "exp27b-dense-profile",
        "id": "voroninmichael/prism-exp27b-dense-profile",
        "title": "Prism: exp27b-dense-profile",
        "exp_file": "experiments/exp27b_dense.py",
        "note": "Exp 27b: dense J-profile cache S=128 t=0..127, 24,576 J, per-layer ckpt files. Same exp27 pools/model; feeds exp28 post + future dense analysis.",
        # FULL: n_samples=8 x 4 domains x 128 t x 6 layers = 24,576 J (no smoke overrides).
        # ~3.3h T4 IF fla triton kernels work (v9: 0.48 s/J); ~90h at torch fallback — v10 FLA probe decides.
    },
    "exp38d": {
        "dir": "kernel-exp38d",
        # Provisional id (never pushed): Kaggle derives the slug from the
        # title. After the first successful push, verify the canonical slug
        # (`kaggle kernels list`) and update here (re-push 409 otherwise).
        "id": "voroninmichael/prism-exp38d-holonomy-spectrum",
        "title": "Prism: exp38d-holonomy-spectrum",
        "exp_file": "experiments/exp38d_holonomy_spectrum.py",
        "sources": ["voroninmichael/prism-exp27b-dense-profile"],
        # The 13 GB producer outputs do NOT mount as kernel sources;
        # the cache is published as two datasets (exp32r31 split):
        # jca: L6/12/18, jcb: L19/22/23 (2026-10-25).
        "datasets": [
            "voroninmichael/prism-exp27b-jcache-jca",
            "voroninmichael/prism-exp27b-jcache-jcb",
        ],
        "extra_modules": ["prism.model.spectral"],
        "extra_local": ["_e38_cache"],
        "note": "E-38d v2: vectorized holonomy matrix H_012 + spectrum, "
                "R-sweep (16, 32, 64, 128). Reads the exp27b cache from the "
                "two datasets voroninmichael/prism-exp27b-jcache-jca (L6/12/18) "
                "and -jcb (L19/22/23) — the 13 GB kernel-source mount does not "
                "attach. ONE fp32 SVD per layer, all R are slices of the same "
                "decomposition (v5: the fp64-per-R version was killed at ~5.5h). "
                "r=16 headline reproduces the local CPU run (1.1h) + the "
                "r>16 sweep (~30-60 min T4). 38d is the ONLY 38-series "
                "experiment needing Kaggle (38a/b/c/e/g/h/i run in seconds "
                "on CPU — docs/E38_fixes2.md).",
    },
    "exp39m": {
        "dir": "kernel-exp39m",
        "id": "voroninmichael/e-39m-flat-carrier-vs-ptq",
        "title": "E-39m flat carrier vs PTQ",
        "exp_file": "experiments/exp39m_flat_ptq.py",
        "sources": ["voroninmichael/prism-exp27b-dense-profile"],
        # prism-exp-code = обычные импорты соседей (exp39d/exp39a/exp39f/_e38_cache + пакет
        # prism): инлайнить их через --extra-local нельзя, у них `if __name__ == "__main__"`
        #выполнился бы прямо в ноутбуке.
        "datasets": [
            "voroninmichael/prism-exp-code",
            "voroninmichael/prism-exp27b-jcache-jcb",
        ],
        "note": "E-39m (docs/E39m.md, разбор docs/E39m_critique.md): носитель честного floor "
                "E-39d (λ=0.01, λo=1.0, seed 0, κ'=0.009206 при corr_f 0.9992) против базы, "
                "обеих через один и тот же tied GPTQ (4-bit g128 + 3-bit g128). Гейт на "
                "СУММАРНЫЙ урон: cmp(floor)=PPL(floor+Q)/PPL(base+Q) и d_inc, оба по верхней "
                "границе парного bootstrap CI на 32 документах, порог 0.5 п.п. cheat "
                "(λo=0) — разделитель H_flat / H_any_low_κ, не sanity.",
    },
    "e38e_true_J": {
        "dir": "kernel-e38e-carrier",
        # Canonical slug (выведен Kaggle из заголовка при первом пуше): несверенный id
        # даёт HTTP 409 на каждом следующем пуше.
        "id": "voroninmichael/e-38e-true-j-l23-vs-e-39m-carriers",
        "title": "E-38e true J L23 vs E-39m carriers",
        "exp_file": "experiments/exp38e_true_J_L23.py",
        # выход ядра E-39m = три exp39m_carrier_*.pt (W_rows + rec для сверки κ')
        "sources": ["voroninmichael/e-39m-flat-carrier-vs-ptq"],
        "datasets": [
            "voroninmichael/prism-exp-code",
            "voroninmichael/prism-exp27b-jcache-jcb",
        ],
        "runner_extra": "kwargs['docs'] = 8\n"
                        "kwargs['carrier'] = 'cheat,floor_pearson,floor_pairwise'\n",
        "note": "E-38e (docs/E39.md, коммиты 0a18733/6f3f711/58b5de3): JR(L23) в кэше exp27b — "
                "формула финальной нормировки, вычисленная на ЕЁ ЖЕ выходе (замер в ядре: "
                "формула на h_post[S-1-t] равна JR[t] до 1.7e-07). Здесь на настоящем "
                "∂logits/∂h считаются κ (E-38d/E-39a), Δ_SVD и голономия E-28, shares "
                "E-39-suppl — и то же для трёх носителей E-39m (cheat / floor_pearson / "
                "floor_pairwise): переносится ли плоскость с суррогатного оператора на "
                "настоящий. Носитель меняет 128 строк связной матрицы → J носителя есть та же "
                "закрытая форма с M = W_rows·g, новых backward-прогонов нет. Метрики считаются "
                "на CPU (GPU только форварды): якоря E-28 (0.266/0.018) и κ=0.0162 обязаны "
                "сойтись побитово; на полном корпусе дополнительно сверяется κ' носителя из .pt "
                "(допуск 3 %, fail-loud). Локальный смоук --docs 1 пройден перед пушем.",
    },
    "exp39b": {
        "dir": "kernel-exp39b",
        # Canonical slug (derived from the title on the first push): a mismatched
        # id here makes every `kaggle kernels push` fail with HTTP 409.
        "id": "voroninmichael/e-39b-ptq-perturbation-gate-gptq-4-bit-lm-head",
        "title": "E-39b PTQ perturbation gate (GPTQ 4-bit lm_head)",
        "exp_file": "experiments/exp39b_ptq_perturbation.py",
        "sources": ["voroninmichael/prism-exp27b-dense-profile"],
        # Same two datasets as exp38d (27b jcache: jca L6/12/18, jcb L19/22/23).
        "datasets": [
            "voroninmichael/prism-exp27b-jcache-jca",
            "voroninmichael/prism-exp27b-jcache-jcb",
        ],
        # prism.jstruct/_interventions are NOT in build_kernel's default inline
        # list (relative cross-imports) — build_M_K/_resolve_lm_head_weight/
        # _lm_module are inlined directly in the exp file instead. No extra
        # modules needed (top_r_svd was an unused import, removed).
        "extra_local": ["_e38_cache"],
        "note": "E-39b (docs/E39.md §2): κ(L23) + M_K structure under GPTQ-4bit. "
                "Levels: fp16 baseline / int8 RTN / GPTQ 4-bit (group 128, desc_act, "
                "damp 0.01, IST-DASLab port). Hand-rolled GPTQ on lm_head.weight only "
                "(151936×1024); activations frozen (û_t from 27b jcache H fields). "
                "Self-check: rebuild base J at L23 from cached H (rel err ~1e-7, "
                "local 7.8e-7) BEFORE any quantized metric. Gate on κ(L23) r=16: "
                "<0.02 pass / 0.02–0.10 moderate / >0.10 catastrophic (base 0.0162). "
                "PPL via h_normed @ W_q.T (tied weights — no in-place lm_head replace). "
                "C4: Hessian train skip 8192 (128 docs × 128 tok), PPL val 32 docs.",
    },
    "exp19": {
        "dir": "kernel-exp19",
        "slug": "exp4-top-p-tokens",
        "id": "voroninmichael/prism-exp19-destruction",
        "title": "Prism: Destruction Detector",
        "sources": [
            "voroninmichael/exp16-stage-0-target-jacobian-cache",
            "voroninmichael/prism-readout-pull",
        ],
        "datasets": ["voroninmichael/prism-exp16-targets"],
    },
    # --- AT8_7 main (logika kak atrakator; TZ docs/TZ_AT8_7.md r1) ---
    "at8_7_main": {
        "dir": "kernel-at8-7",
        # Provisional id (never pushed): Kaggle derives the canonical slug from the
        # title. After the first successful push, verify `kaggle kernels list` and
        # update here (re-push 409 otherwise).
        # Pushed v1 (04.12): Kaggle slugifies the title to -main (title's "(main)").
        # Canonical id below; re-push with the provisional id 409s.
        "id": "voroninmichael/prism-at8-7-logic-as-attractor-main",
        "title": "Prism: AT8_7 logic-as-attractor (main)",
        "exp_file": "experiments/at8/AT8_7_main.py",
        # Machine (gen_one/classify/chain-rules/trackio) inlined as a cell. extra_local
        # is resolved as experiments/<name>.py, so the at8/ subdir is part of the name.
        # Its prism/tools imports carry try/except fallbacks and __file__ is guarded,
        # so the inlined cell is self-contained (no prism-exp-code dataset needed).
        "extra_local": ["at8/at8_7_feas"],
        # 0.8B model arrives via the readout-pull kernel output (qwen35-08b).
        "sources": ["voroninmichael/prism-readout-pull"],
        # Bank v2 64 tasks (preflight r1: n_pos_rule_40=8 < 10 -> expand, TZ S1).
        # K=K0=8 (pre-reg), max_new=192. Machine at8_7-main-r1.
        "runner_extra": "kwargs['n_bank'] = 64\n"
                        "kwargs['k'] = 8\n"
                        "kwargs['k0'] = 8\n"
                        "kwargs['max_new'] = 192\n",
        "note": "AT8_7 main (docs/TZ_AT8_7.md r1, after R1 review REVISE): logic as an "
                "attractor. Bank v2 = 64 tasks (32 v1 + 8 new + 24 new; index 24 = 30-4*5 "
                "with the inter_eq_gold trap removed). Base: greedy + K0=8 (T=0.7, seeds "
                "6000+100*i+s) -> q0/q_var. Conditions C1-C7 x K=8 (before-site C1-C7, "
                "before-task C1/C7, after-site C2 if arith>=3). flip_correct = explicit "
                "answer-statement AND ans==gold (primary); flip_any = diagnostic. Phrases "
                "C1-C7 from the gold_expr tree with TZ S2 asserts (gold not in C1-C6, "
                "equal length = tokens +/-2). Preflight r1 (local, nice): C7 calibrated "
                "(m=9, task_flip 9/9, before-site 75%), position ok (8/9), bank 64. GPU T4 "
                "(rule: gpu-variants to kaggle); CPU-only preflight already done. Verdict "
                "recomputed disk-only (AT8_7_analyze.py); the store is the single source.",
    },
    # --- AT8_7 correction (SC/VR/SCf/VRf; PLAN request 16) ---
    "at8_7_corr": {
        "dir": "kernel-at8-7-corr",
        # Pushed v1 (08.12): Kaggle slugifies the title to -correction-sc-vr.
        # Canonical id below; re-push with the provisional id 409s.
        "id": "voroninmichael/prism-at8-7-correction-sc-vr",
        "title": "Prism: AT8_7 correction (SC/VR)",
        "exp_file": "experiments/at8/AT8_7_corr.py",
        "extra_local": ["at8/at8_7_feas"],
        # 0.8B model via the readout-pull kernel output (qwen35-08b).
        "sources": ["voroninmichael/prism-readout-pull"],
        # The AT8_7 main store (disk-only source; sha256 pinned in the artifact).
        "datasets": ["voroninmichael/prism-at8-7-store"],
        "note": "AT8_7 correction (PLAN request 16): practical line. SC = in-moment "
                "self-recheck (no info), VR = retrospective verification, SCf/VRf = the same "
                "on correct tasks (negative impact / break_rate), per-strata S1-S5. Reads the "
                "AT8_7 main store from the prism-at8-7-store dataset (disk-only, no regen). "
                "Machine at8_7-corr-r1. T=0.7, K=8, seeds 300k/400k/600k/700k + 1000*i + s.",
    },
    # --- AT8_7 nudge text sweep (PLAN request 17) ---
    "at8_7_nudge": {
        "dir": "kernel-at8-7-nudge",
        # Provisional id (never pushed): Kaggle slugifies the title; verify with
        # `kaggle kernels list` after the first push and update here (409 otherwise).
        "id": "voroninmichael/prism-at8-7-nudge-text-sweep",
        "title": "Prism: AT8_7 nudge text sweep",
        "exp_file": "experiments/at8/AT8_7_nudge.py",
        "extra_local": ["at8/at8_7_feas"],
        # 0.8B model via the readout-pull kernel output (qwen35-08b).
        "sources": ["voroninmichael/prism-readout-pull"],
        # The AT8_7 main store (disk-only source; sha256 pinned in the artifact).
        "datasets": ["voroninmichael/prism-at8-7-store"],
        "note": "AT8_7 nudge sweep (PLAN request 17): the TEXT axis of in-moment nudges — "
                "N0 continue / N1 recheck last step (=SC, replication) / N2 reread problem / "
                "N3 model of the problem / N4 think step by step; C5 (filler) from the store. "
                "17 error + 34 correct with a moment, in-moment cut (pos_char), T=0.7, K=8, "
                "max_new=192, AnswerStop; primary = flip_correct per condition (perm vs N0, "
                "unit=task); H1-H4 prereg; machine at8_7-nudge-r1; seeds 800k..1.2M (err) / "
                "1.3M..1.7M (correct) + 1000*i + s.",
    },
}


def build(exp_name: str):
    meta = KERNELS[exp_name]  # type: ignore[index]
    meta_dict: dict = meta  # type: ignore[assignment]

    # Resolve exp file
    if "exp_file" in meta_dict:
        exp_path = os.path.join(KAGGLE_DIR, "..", meta_dict["exp_file"])
    else:
        import glob as _glob

        exp_file_path = os.path.join(
            KAGGLE_DIR, "..", "experiments", f"{exp_name}_*.py"
        )
        matches = _glob.glob(exp_file_path)
        if not matches:
            print(f"Error: no file matches {exp_file_path}", flush=True)
            return
        exp_path = matches[0]

    kernel_dir = os.path.join(KAGGLE_DIR, meta_dict["dir"])  # type: ignore[index]
    cmd = [
        sys.executable,
        os.path.join(KAGGLE_DIR, "build_kernel.py"),
        "--exp",
        exp_path,
        "--out",
        kernel_dir,
        "--id",
        meta_dict["id"],  # type: ignore[index]
        "--title",
        meta_dict["title"],  # type: ignore[index]
    ]
    # An empty nargs="+" flag would swallow the NEXT flag as its value (same trap
    # the --datasets comment below documents) — so only pass --sources when set.
    if meta_dict.get("sources"):  # type: ignore[arg-type]
        cmd += ["--sources"] + list(meta_dict["sources"])  # type: ignore[union-attr]
    if meta_dict.get("datasets"):  # type: ignore[arg-type]
        cmd += ["--datasets"] + list(meta_dict["datasets"])  # type: ignore[arg-type]
    # NB: an EMPTY --datasets flag (nargs="+") would swallow the NEXT flag
    # as its value — build_kernel's argparse misparses everything after it.
    if meta_dict.get("extra_modules"):  # type: ignore[union-attr]
        cmd += ["--extra-modules"] + list(meta_dict["extra_modules"])  # type: ignore[union-attr]
    if meta_dict.get("extra_local"):  # type: ignore[union-attr]
        cmd += ["--extra-local"] + list(meta_dict["extra_local"])  # type: ignore[union-attr]
    if meta_dict.get("calib_pins"):  # закреплённые calibration-пулы в ядро (R1b)
        cmd += ["--calib-pins"] + list(meta_dict["calib_pins"])
    if "runner_extra" in meta_dict:
        re_ = meta_dict["runner_extra"]
        if isinstance(re_, (list, tuple)):
            re_ = "".join(f"{x}\n" for x in re_)
        cmd += ["--runner-extra", re_]
    subprocess.run(cmd, check=True)


def push(exp_name: str):
    meta = KERNELS[exp_name]  # type: ignore[index]
    kernel_dir = meta["dir"]  # type: ignore[index]
    subprocess.run(
        [
            "kaggle",
            "kernels",
            "push",
            "-p",
            os.path.join(KAGGLE_DIR, kernel_dir),
        ],
        check=False,  # kaggle CLI is noisy
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", nargs="+", default=[])
    parser.add_argument("--all", action="store_true", help="Build and push all kernels")
    args = parser.parse_args()

    if args.all:
        targets = list(KERNELS.keys())
    else:
        targets = args.exp

    if not targets:
        print("No targets specified. Use --exp exp13 or --all")
        return

    for name in targets:
        if name not in KERNELS:
            print(f"Unknown kernel: {name}. Available: {list(KERNELS.keys())}")
            continue
        print(f"\n=== Building + pushing {name} ===")
        build(name)
        push(name)


if __name__ == "__main__":
    main()
