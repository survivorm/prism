VERDICT: REVISE
## FATAL
нет.
## MAJOR
1. **Бюджет-потолок 3600 s не исполняем** (TZ §8c.4 «превышение = STOP»): в коде `BUDGET_ANALYZE` — только лог-константа (e16s_sb5.py:72, сейчас 21600; :982 — печать t_est), ветки STOP нет. Единственный временной стоп — SESSION_BUDGET (env `SB5_SESSION_BUDGET`, :71, :877), но ТЗ не фиксирует его значение для S5 (S5 «SB5_SESSION=s1» — это id сессии, не бюджет). До кода: в §8c.4/6 зафиксировать механизм — либо код-чек (elapsed/t_est > 3600 → ckpt_save + выход с RC≠0), либо явное `SB5_SESSION_BUDGET=3600` в S5-обёртке; и указать, что r4-константа 21600 меняется на 3600.
2. **G1 не в гейте preflight** (TZ S1: «G1 forward-vs-forward НА GPU (детерминизм GPU-прогона)»): выражение `ready` (e16s_sb5.py:637) = hook_ok ∧ zrel<1e-2 ∧ value-anchor — `rel_g1` (:621) только в логе. Сломанный/недетерминированный GPU даёт зелёный S1 (PREFLIGHT_OK, RC=0). До кода: включить `rel_g1 < порог` в `ready` (порог калибровать первым S1-прогоном, до данных) либо в ТЗ явно записать, что G1 — диагностика, не гейт.
## READY_TO_RUN
Нет. До кода: (1) механизм исполнения 3600 s (MAJOR-1); (2) G1 в `ready` или явная диагностика (MAJOR-2). Плюс: в первой ячейке ядра опубликовать total RAM + torch-baseline — порог 6 GB = оценка footprint (3.2+1+torch), «torch» не замерен, модель идёт через CPU-RAM (e16s_sb5.py:497). Законно отложено в preflight: факт device-расхождения (S1/S4), фактический t/док (t_est S5), vram_peak при двух моделях.
## CHECKS_EXECUTED
- e16s_sb5.py: :394 (docs[:8] детерм.), :833 (Qrand — CPU-generator, device-независим), :826-830 (Wf — fp64 CPU fit), :935-971 (13 fwd/15 метрик/16 матмуль = 13×0.058+16×0.0084+15×0.0172=1.15 s), :309 (dev в scope_hash), :72/:982 (BUDGET log-only), :637-639 (ready/RC), :621 (G1 log-only), :1059 (E16S_SB5_DONE только по успеху; краш = нет маркера + RC≠0, отличим от SB5_KAGGLE_SESSION_DONE), :494-498 (load через CPU-RAM), :414-483 (self_check CPU)
- T4_SB5_cost_probes.md: §3 (0.058 s/8.4 ms/17.2 ms — совпадают с TZ), §1 (5 device-точек), §4.1 (r4 machine_sha)
- sha256 e16s_sb5.py = 47801d2a… = r4 machine_sha; коммит d23c468, дерево чистое → откат на r4 исполним из git
- parity: S2/S3 — один r5-скрипт, различие только SB5_DEV; τ=5e-3 < D_chord=0.0922; ожидаемое 1e-5..1e-4 честно помечено оценкой, превышение = STOP+откат (§8c.5/8)
REVIEW_R5_DONE
