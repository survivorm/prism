# S11 r2c — ПИЛОТ, часть CPU/fp32 (исполнители: один воркер, один шаг)

**Задача:** написать пилот-скрипт, само-аудит, запуск через `./run_one.sh` (ОДИН лонч),
отчёт по артефакту. Пилот — ОБЯЗАТЕЛЕН ДО основного прогона (TZ §4).

## Канон-файлы (читать ДО кода; у тебя НЕТ памяти сессии — только это)

1. **TZ:** `/home/survivor/work/prism/docs/TZ_S11_fix_r2c.md` (патч r2c.1, 29.11). Разделы:
   §2 (ось A: носители, нуль, статистика, решение), §3 (ось B, ROWMIN_arm, вырожденные строки),
   §4 (пилот: что мерим, платформы, STOP-точки), §5 (MDE-формулы), §9 (порядок/бюджет/запреты).
2. **Пречек (механизм УЖЕ ПРОВЕРЕН — копировать, НЕ переписывать):**
   `/home/survivor/work/prism/experiments/_audit_checks/precheck/s11_precheck_perm.py`.
   В нём: `prism_perm` attention-функция (STATE-механизм), `carrier_allow`, `perm_plan`,
   `fwd`, live-контроли (`same_out_eager`, `perm_changes_H`, `multiset_dev`),
   seed-формула `np.random.default_rng(zlib.crc32(dname.encode()) % (2**31) + 17)`.
3. **Библиотека:** `/home/survivor/work/prism/experiments/_audit_checks/phi_lib.py`
   (`TEXTS` — 8 доков; `load_model`, `phi_of_hidden`, `hidden_ctl`, `mask_from_allow`,
   `blocks_of`, `model_dtype`, `window_mask`).
4. **Числа, которые обязан воспроизвести** (fp32/CPU, глобальный ROWMIN=4 — пречек):
   `results/local_probe/s11_perm_{gpt2,opt,smol}.json` и `s11_perm_smol_W4K.json` (и gpt2/opt W4K —
   в `s11_perm_{gpt2,opt}_W4K.json`). Ожидаемо: gpt2 W4 φ_act_med=0.1962, Δ_med=+0.1108, mean z +4.81;
   opt W4 φ_act_med=0.3262, Δ=+0.1783; smol W4 φ_act_med=0.3562, Δ=+0.3156; W4K Δ=+0.0931/+0.1170/+0.1734.
   Ось B (пречек, ROWMIN=4): P34−P25 = +0.3812/+0.4987/+0.2000 (знак + у всех трёх — STOP 2).
5. **Само-аудит пречека (что уже проверено):** `/home/survivor/work/prism/docs/dynamic/S11_SELF_AUDIT.md`.
6. **trackio-обёртка:** `/home/survivor/work/prism/experiments/trackio_run.py` (запуск — шапка файла).

## Спецификация скрипта `experiments/_audit_checks/phi_s11_pilot_r2c.py`

**Платформа этого шага: CPU/fp32** (`load_model(path, dtype=torch.float32, dev="cpu")`, как в пречеке).
Скрипт ДОЛЖЕН быть платформо-агностичным (тот же файл пойдёт на T4: `dev="cuda"`, dtype авто) —
но запускать сейчас только CPU.

**Модели** (пути — как в пречеке): `gpt2` → "gpt2"; `opt` → "facebook/opt-125m";
`smol` → "HuggingFaceTB/SmolLM2-1.7B". mid = `max(1, min(n_layers-1, round(0.5*n_layers)))` (как в пречеке).

**Доки:** `phi_lib.TEXTS` (8 шт.), `tokens_of(tok, text, 320)` (MAXLEN=320, как в пречеке).

**Плечи (7):**
- `win` — окно k=4: allow = `(j <= i) & (i - j < 4)` (сравнить с `window_mask`/`select_window` — семантика `0 <= i-j < k`);
- `pair34` offsets {3,4}, `pair25` {2,5}, `pair14` {1,4}, `pair23` {2,3} — `carrier_allow` (копировать из пречека);
- `perm_w4` — носитель W4 = {1,2,3,4}, P=8 перестановок + 1 факт (план identity);
- `perm_w4k` — носитель "sink4" (копировать `carrier_allow` из пречека), P=8 + 1 факт.

**ROWMIN_arm = max(4, max(offsets)):** win=4, pair34=4, **pair25=5**, pair14=4, pair23=4, perm_w4=4, perm_w4k=4.
(В TZ-таблице стояло «P23 → 3» — опечатка, патч r2c.1 исправил на 4; использовать формулу.)
φ для каждого плеча — по строкам `i >= ROWMIN_arm` (`H[ROWMIN_arm:]`), как в пречеке `H_id[ROWMIN:]`.

**Контрасты оси B — на ОБЩИХ строках** (медиана по-доковых разностей, НЕ разность медиан):
- `P34_minus_P25`: строки i >= max(4,5) = 5 — ПЕРВИЧНЫЙ (STOP 2);
- `P23_minus_P14`: i >= max(4,4) = 4 (контроль offset-1);
- `P25_minus_P14`: i >= 5; `P34_minus_P23`: i >= 4.
(Для пары (a,b) с общими строками i0: φ_a, φ_b считать на `H[i0:]` у обоих — один и тот же срез.)

**Статистика оси A на (док, носитель)** (формулы TZ §2.3, дословно):
- φ_act = `phi_of_hidden(H_id[ROWMIN_arm:])["phi"]` (модуль "perm", план identity — то же, что в пречеке `H_id`);
- P=8 перестановок: `perm_plan(allow, rng)` с rng = `default_rng(crc32(dname) % 2**31 + 17)` на (док, носитель)
  (ТОТ ЖЕ seed, что пречек — числа обязаны совпасть с пречек-JSON);
- `mean_perm, sd_perm_d = mean, std(ddof=1)` по 8; `z_d = (φ_act - mean_perm)/sd_perm_d` (sd=0 → z_d=None);
- `p_d = (1 + #{perm: φ_perm >= φ_act})/(P+1)`;
- `d_d = φ_act - mean_perm`.

**Агрегаты по модели:**
- ось A (по носителю): `Z = mean(z_d по определённым) * sqrt(n_defined)`; `Z_norm = Z / sqrt(1 + 1/P)`;
  `Δ = median_d(d_d)` (все доки); `sign_pos = k/n_defined` (z_d > 0); `sd_perm = std(все 8×8 значений
  (док, перестановка), ddof=1)` — как `sd_full_perm(для MDE)` в пречеке; `z_excluded` = список доков с sd=0;
  `p_doc_min`.
- ось B (P34−P25): `d = [φ_pair34(d) - φ_pair25(d) по докам]` (общие строки i>=5);
  `sd_shape = std(d, ddof=1)`; `t_shape = mean(d)/(sd_shape/sqrt(n))`; `Δ_shape = median(d)`; `sign_pos`.
- `deg_frac[arm]` = доля строк `i < ROWMIN_arm`, где маска == окно win@k=4 (TZ §3.3);
- `floor_frac[arm]` = доля доков с φ(arm) == 0.005 (пол сетки; для perm-плеч — φ_act) (TZ §4.1, U10);
- `t_per_forward` — медианное время одного forward (замерить time.time() вокруг fwd, все плечи).

**Контроли (live, как в пречеке, на каждом доке):**
- `same_out_eager = max|H(identity, полное причинное allow=tril, prism_perm) - H(eager)|` (fp32: обязан быть 0.0);
- `multiset_dev` — max по носителям/докам (обязан быть 0.0);
- `perm_changes_H = max|H(perm) - H(identity)| / mean|H(identity)|` (диапазон по носителям/докам).

**STOP-точки — ПЕЧАТАТЬ в лог значениями (вердикт НЕ твой, не выносить):**
- STOP 1: `max(same_out_eager)`, `max(multiset_dev)`;
- STOP 2: знак `Δ_shape(P34−P25)` по моделям (ожидаемо +/+/+);
- STOP 3: `floor_frac[pair25]`, `floor_frac[pair34]` (порог 0.25 — в лог, не решение).

**Артефакт:** `results/local_probe/s11_pilot_r2c_cpu.json` через
`tools/artifact_io.dump_json_atomic` (allow_nan=False; `None` — не NaN). Поля:
`platform: "cpu:fp32"`, `per_model: {model: {path, mid, n_layers, dtype, per_doc: {doc: {T,
phi по 7 плечам, z/p по 2 perm-плечам, t_per_forward}}, axis_a: {perm_w4, perm_w4k: {Z, Z_norm, Δ,
sd_perm, sign_pos, n_defined, z_excluded, p_doc_min}}, axis_b: {4 контраста: {Δ, sd, t, sign_pos, rows}},
deg_frac, floor_frac, live, t_per_forward_med, duration_s}}, `stop_points: {stop1_identity_max,
stop1_multiset_max, stop2_signs, stop3_floor_frac}`, `stage_sha256_16` (sha256 скрипта, 16),
`python: sys.executable`, `seed_base: 17`, `done_marker: "S11_PILOT_R2C_CPU_DONE"`.

**trackio** (обязателен, CPU-прогон): запускать через обёртку (шапка `trackio_run.py`):
`python3 experiments/trackio_run.py exp93c_s11_pilot_r2c_cpu --rev r2c --seed 17 --device cpu
--model "gpt2,opt-125m,SmolLM2-1.7B" -- .venv/bin/python experiments/_audit_checks/phi_s11_pilot_r2c.py`
(обёртка сама пишет t=0 config и finish; внутри скрипта trackio НЕ нужен).

## Запуск (ТОЛЬКО так; AGENTS.md)

1. Памярь: `free -g` avail ≥ 10G (гейт run_one.sh) + `tail /tmp/prism_watch.log`; один CPU-прогон за раз.
2. `cd /home/survivor/work/prism && setsid nohup ./run_one.sh s11_pilot_r2c_cpu "python3 experiments/trackio_run.py exp93c_s11_pilot_r2c_cpu --rev r2c --seed 17 --device cpu --model 'gpt2,opt-125m,SmolLM2-1.7B' -- .venv/bin/python experiments/_audit_checks/phi_s11_pilot_r2c.py" < /dev/null &`
3. BUSY = читать лог `/tmp/s11_pilot_r2c_cpu.log`, НЕ перезапускать. После abort — `ps`, не двойной лонч.
4. Бюджет: ~23 forward/док × 8 × 3 ≈ 550 forward ≈ 30–40 мин (3.35 с/forward — замерено в r1) + загрузка моделей.

## Само-аудит ДО запуска (10 пунктов, сокращённо — записать в отчёт)

1. Одинаковая статистика: факт и перестановки — один `fwd`, одна маска, один слой (по коду).
2. Ветки/guard'ы: `STATE` сбрасывается на каждый `fwd` (plan/mode/carrier — до forward); ветка sd=0.
3. Каскад: `z=None` → `z_excluded` (не падает в `Z`); `floor_frac` — доля, не сумма.
4. JSON: `dump_json_atomic` (allow_nan=False), без numpy-типов (float()-касты); артефакт ≠ stdout.
5. Долгий прогон: `setsid nohup` + `run_one.sh` только; память до лонча.
6. Калибровки читаются первыми: `same_out_eager = 0.0` на смоуке (1 модель, 1 док) ДО полного прогона;
   `multiset_dev = 0.0`.
7. Числа артефакта: после прогона пересчитать таблицу ОТЧЁТА из JSON, не из лога по памяти.
8. (внешнее ревью — после основного прогона, TZ §9.8; до пилота не требуется).
9. Мёртвого кода/параметров нет (проверить: каждое поле артефакта заполняется; неиспользуемые переменные — убрать).
10. Машина: артефакт несёт `stage_sha256_16` (исполнявшийся файл), `python`, `seed_base`.

**Смоук ДО полного прогона:** 1 модель (gpt2), 1 док — `PHI_PILOT_SMOKE=1` (env-var в скрипте:
прогонять только gpt2 × 1 док, все 7 плеч) → `same_out_eager = 0.0`, `multiset_dev = 0.0`, все 7 φ не None,
артефакт пишется в `/tmp`-путь (НЕ в results/), маркер `S11_PILOT_SMOKE_OK`. Только потом полный.

## STOP-критерии (сомнение → STOP + запись в `docs/dynamic/S11_R2C_NOTES.md`, НЕ домысливать)

- пречек-JSON не читаются / механизм не сходится (same_out_eager ≠ 0 на смоуке);
- модели недоступны (локальные пути gpt2 / opt / SmolLM2 — как в пречеке);
- `run_one.sh` BUSY не от твоего процесса; память < 10G и не растёт;
- любое расхождение твоих чисел пречека с §4 канона СВЕДЁНО к конкретной строке кода — ок;
  НЕ СВЕДЁНО — STOP.
- **НЕ менять:** TZ, формулы, пороги, P, ROWMIN_arm, seed-формулу, список доков. НЕ добавлять плечи.

## Финал (обязательно)

1. `RUN_RC=0` + маркер `S11_PILOT_R2C_CPU_DONE` в stdout лога И в артефакте.
2. Отчёт (в `docs/dynamic/S11_R2C_PILOT_CPU_REPORT.md`): таблица по моделям (§4.1 поля: sd_perm по
   носителям, sd_shape, Δ, Z, Z_norm, sign, deg_frac, floor_frac, t_per_forward) + значения STOP-точек
   + воспроизведение пречек-чисел (gpt2/opt/smol W4: φ_act_med, Δ, mean z — должно совпасть с §4 канона
   до 4 знака; W4K — с `s11_perm_{gpt2,opt}_W4K.json`) + sha256 артефакта + само-аудит (10 пунктов).
3. CJK-гейт по своим файлам: `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" <файлы>` — чисто.
4. Финальная строка вывода И отчёта: `S11_PILOT_R2C_CPU_EXEC_DONE`.
