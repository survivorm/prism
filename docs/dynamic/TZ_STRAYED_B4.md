# TZ STRAYED B4 — E-17: FD-гейт починить (central eps 1e-2 + WARN)

**Ревизия v1.1** (2026-11-29): TZ-ревью PASS + замечания применены:
N1 (MINOR: фикс мог уже быть в working tree — сверить grep'ом, НЕ применять
повторно; `sha_before = git show HEAD:exp17_lora_distill.py | sha256sum`),
N2 (№22 → №23 — B4 в таблице ранбука = строка 23), N3 (Q1-часть — «вне
scope B4, в ранбуке не назначена — заказчик»), N4 (self-test: rel ≤ 1e-6
(f32) / ≤ 1e-12 (f64); наш — f64/numpy), N5 (поле `pool_fp` в артефакте —
сравнимость с прошлым прогоном на одном сэмпле).
**Заметка о машине (2026-11-29):** machine_subrevision r1 → **r4** —
r1 crash (h_norm (1,D) 2D-тензор, индекс [0,0,0]), r2 crash (сводка: PREV-
тупл vs float), r3 — gate_passed=True (rel_central 2.23e-4, pool_fp =
58d0612d6a2f3b27 = тому же пулу, что прошлый прогон), r4 — фиксы по
артефакт-ревью (self-test порог 1e-6 → 1e-12 (f64, TZ N4), docstring r1/№22
→ r4/№23, цитата «B2 MINOR-2» убрана, block_lines — оба диапазона);
числа бит-в-бит c r3. Правила решения не менялись. Run name:
`exp17_fd_gate_v2_r4`.
Предыдущая: v1.0 (2026-11-29). Runbook: `docs/dynamic/STRAYED_RUNBOOK.md`,
задача B4 (№23). Карточка: `docs/strayed_experiments.md` — «E-17 — Q5 (+Q1):
FD-гейт непроходим по построению» (строка 1598). **Карточки в `ref-exp` нет
(заводит заказчик) — канон править НЕЛЬЗЯ.**

## 0. Суть и границы
FD-спот-чек в `exp17_lora_distill.py` (блок `fd_check`, ~строки 373–402)
сегодня: **односторонняя** разность, `eps = 1e-4`, порог `rel < 1e-2`, при
сбое — `os._exit(3)` (FATAL, v23 «no degrade»). Факт (карточка, прогон
`exp17_fd_local.py`, l_S=3, seq 64, log `/tmp/e17_fd_check.log`):
`fd_fwd=-7.640815e-02`, `fd_central=-8.018722e-02`, `analytic=-9.138116e-02`,
`rel_fwd=1.639e-01`, `rel_central=1.225e-01` → MISMATCH, **RUN_RC=3**,
324.9 s. Т.е. `--fd-check > 0` **всегда** уходит в FATAL: «включить проверку
и получить результат невозможно». Диагностика (docstring
`exp17_fd_local.py`): rel~0.16 — FD-тронка, усилённая ~1000× decoder-tail
gain; центральная при eps 1e-4 не спасает (0.1225); нужен **eps ~1e-2**.

B4 делает ровно два действия из ранбука:
1. **В `exp17_lora_distill.py`** (блок fd_check): центральная разность
   `(h_norm(h+eps) − h_norm(h−eps)) / (2·eps)` с `eps = 1e-2`; при сбое —
   **WARN** (print + продолжение), НЕ `os._exit(3)`. **Если блок уже
   зафиксирован (grep-верификация) — НЕ применять повторно**: сверить с TZ
   и зафиксировать; провенанс — `sha_before = git show HEAD:experiments/
   e11_20/exp17_lora_distill.py | sha256sum` (факт из git, НЕ из working
   tree — иначе sha_before = sha_after).
2. **Прогон на живом графе** (локально, CPU, живой 0.8B — как в
   `exp17_fd_local.py`, без 4B-таргета): FD-чек с новыми настройками;
   результат — в артефакт.

**НЕ в scope:** Q1-часть карточки (разведение «граф живой» vs «лосс убывает»,
`paper.md:648` «P2 валидирован») — **вне scope B4, в ранбуке не назначена —
заказчик**; правка карточки (ref-exp) — заводит заказчик; правка других
`os._exit` в exp17 (OOM-гейты) — не трогать.

## 1. Метод
1. **Фикс ядра** (`experiments/e11_20/exp17_lora_distill.py`, блок
   `if fd_check > 0:`):
   - `eps = 1e-4` → `eps = 1e-2`;
   - односторонняя `(pert − base)/eps` → **центральная**
     `(h_norm(h+eps) − h_norm(h−eps)) / (2·eps)`;
   - `if not ok_fd: os._exit(3)` → `print('[WARN] finite-diff spot check
     failed (rel ≥ 1e-2) — FD gate: WARN, no FATAL (B4/E-17)')` и
     продолжение (никакого exit);
   - остальной блок (analytic через `compute_hidden_jacobian`, формула
     `W0 @ J_norm[:, 0]`) — НЕ менять.
2. **Прогон на живом графе** — новый скрипт
   `experiments/_audit_checks/b4_exp17_fd_gate_v2.py`:
   - тот же код-путь, что `exp17_fd_local.py` (0.8B, CPU, fp32, eager,
     `load_calibration_data`, l_S=3, seq 64, seed 42 — как прошлый прогон),
     НО с новыми настройками гейта: **центральная, eps 1e-2, порог 1e-2,
     сбой = WARN (rc 0)**;
   - для провенанса считать и одностороннюю при eps 1e-2 (вторично, не
     гейт);
   - **вторично (не гейт)**: сравнение на уровне h_norm — FD
     (h_norm(h+eps)−h_norm(h−eps))[0,0,0]/(2eps) против `J_norm[0,0]`
     (элемент (0,0) без умножения на W0) — карточка упоминает его как
     альтернативный путь; в артефакте — поле `secondary_h_norm_level`,
     отдельное от гейта;
   - **pool_fp**: записать `pool_fp` пула калибровки (из [calib]-строки
     `load_calibration_data`) в артефакт — для run-vs-run сравнимости с
     прошлым прогоном (seed 42 + тот же pool = тот же сэмпл; прошлый
     `pool_fp=58d0612d6a2f3b27`);
   - само-тест: на чистом 1D-элементе (a·x + b, случайный x) центральная
     FD должна совпадать с аналитикой с точностью **rel ≤ 1e-6 (f32) /
     ≤ 1e-12 (f64)** (sanity самой процедуры, без модели; наш — numpy f64);
   - выход: артефакт + сводка + маркер.
3. **Гейт в артефакте**: `gate_passed = rel_central < 1e-2` — но даже
   `False` **НЕ** является ошибкой прогона (WARN-семантика, rc=0): гейт
   теперь фиксирует число, а не убивает прогон. Вердикт в сводке — по
   фактическому rel_central.

## 2. Провенанс (обязательно)
- `machine = "exp17_fd_gate_v2"`, `machine_subrevision = "r1"`.
- `script_sha256` (фикс ядра: sha `exp17_lora_distill.py` ПОСЛЕ фикса +
  sha `b4_exp17_fd_gate_v2.py`), `git_commit`, `started_at/finished_at`.
- `exp17_fd_local_log` — числа прошлого прогона (fd_fwd/fd_central/analytic
  из карточки; assert-сверка со строкой в `docs/strayed_experiments.md`).
- trackio: run name `exp17_fd_gate_v2_r1 --rev r1 --seed 42 --device cpu
  --model 0.8B`.
- Запуск ТОЛЬКО через `./run_one.sh b4_exp17_fd "python3
  experiments/trackio_run.py exp17_fd_gate_v2_r1 --rev r1 --seed 42 --device
  cpu --model 0.8B -- .venv/bin/python experiments/_audit_checks/b4_exp17_fd_gate_v2.py"`.

## 3. Артефакт
`results/exp17_fd_gate_v2.json` (через `tools/artifact_io.dump_json_atomic`):
- `gate`: {method: central, eps: 1e-2, threshold: 1e-2, on_fail: warn,
  fd_fwd_eps1e2, fd_central, analytic, rel_fwd, rel_central, gate_passed};
- `secondary_h_norm_level`: {fd_central_hnorm, analytic_hnorm (J_norm[0,0]),
  rel, note: не гейт};
- `kernel_fix`: {file, block_lines (старые/новые), eps_old: 1e-4, eps_new:
  1e-2, exit_old: os._exit(3), exit_new: warn, sha_before (= git show HEAD),
  sha_after (= working tree на момент прогона)};
- `pool_fp` + `calib_line` (полная [calib]-строка);
- `self_test`: (1D-элемент: rel);
- `previous_run`: числа из карточки (assert-сверка);
- `provenance`.

## 4. Приёмка
1. `exp17_lora_distill.py` собирается (`py_compile`); в блоке fd_check:
   центральная + eps 1e-2 + WARN (grep-верификация: `os._exit(3)` в блоке
   fd_check отсутствует; остальные `os._exit(3)` в файле на месте).
2. Прогон завершён rc=0 (даже если gate_passed=False — WARN-семантика),
   артефакт на диске.
3. Сводка `docs/dynamic/STRAYED_B4_RESULT.md`: маркер `B4_DONE`; числа =
   артефакту (spot-check 5); строки для заказчика (карточка E-17 в
   `strayed_experiments.md` — «Что делать» п.1 закрыт; ref-exp — карточки нет,
   заказчик заводит; paper — не трогать); git diff --numstat по своим файлам
   (runbook п.10).
4. Канон (paper/ref-exp/strayed_experiments/strayed_TZ) — НЕ тронут
   (git status чист по ним).

## 5. Ограничения
- CPU-only; один прогон ~5–10 мин (загрузка 0.8B + форварды, как прошлый
  прогон 324.9 s).
- Память: 0.8B fp32 ≈ 3.5 GB — свободно 20+ GB.
- CJK-гейт по новым файлам.
- **STOP:** если `compute_hidden_jacobian`/`h_norm_at_perturbed_h`
  изменили сигнатуру с момента `exp17_fd_local.py` — сверить и зафиксировать
  в NOTE (не гадать).
