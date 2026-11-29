# STRAYED B4 — E-17: FD-гейт (central eps 1e-2 + WARN) — сводка

Machine: **exp17_fd_gate_v2 r4** — CPU, живой граф 0.8B (l_S=3, seq 64, seed 42).

## Ключевой результат

- **Гейт v2** (центральная, eps 1e-2, порог 1e-2): fd_central = -9.136079e-02, analytic = -9.138116e-02, rel_central = 2.229e-04 → PASS
- **Сравнение с прошлым прогоном** (односторонняя 1e-4): rel_fwd(1e-2) = 2.772e-03 (было 1.639e-01); rel_central(1e-4) было 1.225e-01 → улучшение
- **Вторично (уровень h_norm, не гейт)**: rel = 1.335e-04
- **Self-test (1D-элемент)**: worst_rel = 2.36e-13 OK
- **pool_fp**: 58d0612d6a2f3b27 (прошлый прогон: 58d0612d6a2f3b27) — тот же пул — сравнимо

## Что исправлено в ядре (exp17_lora_distill.py, блок fd_check)

- односторонняя → центральная разность; eps 1e-4 → 1e-2;
- `os._exit(3)` → WARN (print + продолжение) — «включить проверку и получить результат» теперь возможно;
- остальные `os._exit(3)` (OOM/probe-гейты) не тронуты.

## Строки для заказчика (канон не тронут)

- `docs/strayed_experiments.md` (карточка E-17, «Что делать» п.1): закрыт — центральная + eps 1e-2 + WARN; артефакт results/exp17_fd_gate_v2.json.
- `docs/ref-exp.md`: карточки E-17 нет — заводит заказчик (ранбук B4).
- `docs/paper.md`: не трогать (Q1-часть карточки — отдельная задача, не в scope B4).

## Провенанс

- kernel sha256 (after): 0fca4db7481e1a9c…
- script_sha256: 32c138ccaf1cbcb5…
- git_commit: 257842e09cd53e1596f41c62111c58d30777a192
- started/finished: 2026-11-29T09:33:32+0300 / 2026-11-29T09:36:34+0300, 181.79s

## Отчёт о диффе (runbook п.10)

Канон не тронут. Свои файлы: exp17_lora_distill.py (fix), b4_exp17_fd_gate_v2.py, results/exp17_fd_gate_v2.json, эта сводка. git status --short / numstat — дописать при коммите (untracked-файлы: numstat против HEAD пуст до коммита)

B4_DONE
