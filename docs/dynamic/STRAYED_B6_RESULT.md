# STRAYED B6 — E-19: продюсер идентифицирован (git-археология)

Machine: **exp19_provenance r1** — disk-only (git + чтение JSON), без прогонов.

## Ключевой результат

- **Продюсер найден**: commit `72a50df` (72a50df1b7db6beda536ec837300edc57c36d936), путь `experiments/exp19_destruction.py` (до reorg d6ab76b), sha256 `afb9b737e5e095b1b61afd258be5b70c7ea5a602fb13a57a1925d20cc9c2e152`.
- **Schema-match: 10/14** ключей артефакта производит скрипт 72a50df (ast-result-dict); **4 ключа — ручная реконструкция** из TPU-лога: norm_dJ, norm_dJ_gauge, norm_dJ_diff, note (git log --format=%H -Snorm_dJ по файлу — пусто (0 строк); TPU-лог 72a50df ‖ΔJ‖-строка = norm_dJ* 1:1; сообщение 72a50df «reconstruct JSON from...»).
- **Эталон + gate**: ref = 0.5999650210142136 (exp16_readout_pull.json baseline.bridge), measured = 0.599982738494873 (exp19 baseline_bridge), Δ = 1.77e-05 ≤ 0.05 → **gate = pass**. params.base_bridge = 0.75 → **fail** (0.75 = финал exp16 v1, 0.7543 — docs/paper.md:597; баг карточки: эталон записан конечным значением).
- **v6 (HEAD) не пишет схему артефакта**: из 14 ключей пишет 6 (baseline_KL, baseline_bridge, description, params, scenarios, status — с другим содержимым description/params), не пишет 8; ни одна версия скрипта в git не пишет все 14 — факт карточки E-19 подтверждён.
- **Результат**: found = true; **перезапуск — Kaggle TPU** (per-token Якобианы 4B→0.8B, K=256, xla; локально infeasible) — решение заказчика (Kaggle-очередь B3→B6→K1).

## Timeline файла (git log --all --follow)

- `1bc4a30` (2026-08-19): feat: add runtime params to all experiment JSON outputs
- `a8f06d3` (2026-08-19): fix(exp16-19): add Kaggle targets_dir fallback and description to JSON
- `c2896e8` (2026-08-31): audit: exp16 v1 = design bug (alpha was trust-region cap, not dose) — v2 rebuilt (one unclamped run, knee); ex
- `8db2753` (2026-09-07): TPU prep: exp17 (LoRA, xla branch + xm.step() loop wrap) and exp19 (destruction, xla branch) XLA-ready alongsi
- `2ef1efa` (2026-09-09): TPU causal chain: exp16+exp19 TPU-safe kernels + exp19 handoff params
- `beeaaf9` (2026-09-10): exp19: skip exp16-calibration FATAL on explicit-dose path
- `3da4486` (2026-09-10): exp19: build_ΔW handles [1,D] gauge (expand to [K,D]) — was OOB at d_gauge + unblock: calibration guard skips 
- `72a50df` (2026-09-10): exp19 TPU COMPLETE: all 6 scenarios (gauge=null, target≈differential, damage ~linear in dose) + reconstruct JS
- `8b4b166` (2026-09-13): exp19 v6: dose sweep (0.1/1/10/100/500/1000 × target/anti/gauge/random) + ΔW .pt save; exp16: 1000 steps, log 
- `d9c9102` (2026-11-04): audit v4 followups: exp19 KL sum (not mean over vocab), exp12b clamp_diag recorded per-entry
- `d6ab76b` (2026-11-16): Reorg experiments/ по сериям: e01_10/e11_20/.../e71_80, e81_91, at0, at2, at16, sycl (283+19 файлов git-mv). S

## Строки для заказчика (канон не тронут)

- `docs/strayed_experiments.md` (карточка E-19, «Что делать»): п.1 — продюсер идентифицирован (72a50df, 10/14 ключей, 4 — ручная реконструкция); перезапуск — решение заказчика (Kaggle TPU). п.2 — эталон 0.599965 + gate = pass записаны в артефакт. п.3 — карточки в ref-exp нет — заводит заказчик.
- `docs/paper.md`:89 (P3, Exp 19 — гипотеза), :801 (exp16/exp19 не сопоставимы — разная сборка) — противоречий с найденным нет; числа 0.599965/0.7543 — :597.
- `docs/ref-exp.md`:1360/1364 — «база при ΔW=0: bridge=0.599965 (= exp19 baseline — совпадает)» — согласуется с gate=pass.
- `results/exp19_destruction.json` — store не тронут (AGENTS p.10).

## Провенанс

- artifact exp19 sha256: 3e2d64bd71b78c90…
- script_sha256 (B6): 1c328e6724bddded…
- git_commit: 257842e
- started/finished: 2026-11-29T10:37:11+0300 / 2026-11-29T10:37:16+0300, 5.09s

## Отчёт о диффе (runbook п.10)

Канон не тронут. Свои файлы: b6_exp19_provenance.py, results/exp19_provenance.json, эта сводка. git status --short (момент прогона; numstat — при коммите):
```
?? docs/dynamic/STRAYED_B6_RESULT.md
?? experiments/_audit_checks/b6_exp19_provenance.py
```

B6_DONE
