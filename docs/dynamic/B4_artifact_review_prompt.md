# АРТЕФАКТ-РЕВЬЮ STRAYED B4 (E-17: FD-гейт v2, machine r3)

Роль: внешний ревьюер артефактов (prism-reviewer). Быстрые проверки
(≤10 мин exec суммарно), без полномасштабного репрогона модели.

Объект:
- `results/exp17_fd_gate_v2.json` (machine exp17_fd_gate_v2 **r3**)
- `experiments/_audit_checks/b4_exp17_fd_gate_v2.py`
- `experiments/e11_20/exp17_lora_distill.py` (фикс ядра, working tree)
- `docs/dynamic/STRAYED_B4_RESULT.md` (сводка, B4_DONE)
TZ: `docs/dynamic/TZ_STRAYED_B4.md` (v1.1 + заметка о машине r3). TZ-ревью:
PASS (N1–N5).

История машины: r1 crash (h_norm 2D [0,0,0]), r2 crash (PREV-тупл в
сводке; артефакт r2 был сохранён — числа обязаны совпасть с r3), r3 — текущий.

## Чек-лист
1. **Gate-числа (артефакт)**: method=central, eps=1e-2, threshold=1e-2,
   on_fail=warn; fd_central=-0.09136079461313784, analytic=-0.09138116240501404,
   rel_central=2.229e-4, gate_passed=True; fd_fwd_eps1e2=-0.09112784173339605
   (rel_fwd 2.77e-3). Пересчёт rel = |fd−analytic|/|analytic| (exec, 5 строк).
2. **Сравнимость с прошлым прогоном**: pool_fp = 58d0612d6a2f3b27 =
   pool_fp_previous_run (тот же сэмпл — seed 42 + тот же pool). Числа
   прошлого: fd_fwd=-7.640815e-02, fd_central=-8.018722e-02,
   analytic=-9.138116e-02, rel_central=1.225e-01 (карточка
   `docs/strayed_experiments.md` ~1598). ВНИМАНИЕ: analytic прошлый =
   −9.138116e-02 — обязан совпасть с analytic r3 (тот же сэмпл, та же
   модель); если нет — MAJOR.
3. **Фикс ядра** (grep, без exec): в `exp17_lora_distill.py` блок
   `if fd_check > 0:` содержит `eps = 1e-2`, `pert_plus - pert_minus`,
   `WARN, no FATAL (B4/E-17)` и НЕ содержит `os._exit(3)`; остальные
   `os._exit(3)` (322/337/366/613 — OOM/probe) на месте.
4. **Провенанс**: machine=r3; script_sha256 = sha на диске;
   kernel_fix.sha_before = `git show HEAD:experiments/e11_20/exp17_lora_distill.py
   | sha256sum` (exec-сверка); sha_after = sha working tree; git_commit;
   started_at ≠ finished_at.
5. **Self-test**: 1D-элемент, 50 trials, worst_rel ≤ 1e-12 (f64) — из
   артефакта (self_test.worst_rel ~2.4e-13).
6. **Вторично**: secondary_h_norm_level.rel = 1.335e-4 (не гейт); note —
   «не гейт».
7. **Сводка**: B4_DONE; spot-check 5 чисел = артефакт; «Строки для
   заказчика» (карточка E-17 «Что делать» п.1 закрыт; ref-exp — заказчик;
   paper — не трогать); git diff --numstat.
8. **Канон не тронут**: git status по paper.md/ref-exp.md/strayed_experiments.md
   — пусто. exp17_lora_distill.py — ИСКЛЮЧЕНИЕ (это fix-файл, M в git status
   ожидается).
9. **Скрипт**: CJK-гейт; dump_json_atomic; assert-ы (grep: card_numbers,
   pool_fp, self-test, kernel-fix-assert'ы).
10. **TZ-соответствие**: все поля §3 TZ в артефакте; WARN-семантика
    (gate_passed=True, но даже False был бы rc=0).

## Формат
ПЕРЕЗАПИСАТЬ `docs/dynamic/B4_artifact_review.md`: заголовок, VERDICT,
чек-лист ✓/✗ с exec-числами, замечания (MAJOR/MINOR/NIT), финальный маркер
`B4_REVIEW_DONE` в конце файла. В конце вывода — `B4_REVIEW_DONE`.

ПРАВИЛА: только чтение + быстрые exec; числа — из файлов; сомнение → в
замечания. Не больше 30 tool-вызовов.
