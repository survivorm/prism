# T11.1 — Разведение определений (disk-only). Исполнитель.

Ты — один исполнитель на один эксперимент. Прочитай этот файл целиком, потом TZ §2 (T11.1) и §0.
Работай МЕЛКИМИ шагами: каждый bash-вызов короткий; код пиши append-ом ≤30 строк; НЕ пиши длинные текстовые ответы.

## Канон-файлы (чтение строго по списку)
1. `/home/survivor/work/prism/docs/dynamic/TZ_AT11_r2.md` — §0 (нули, пул, CI) + §2 (T11.1) + патч r2.3 (data-презумпция).
2. `/home/survivor/work/prism/experiments/at11/AT11_t110.py` — референс стиля: nulls(), boot_ci(), med_cos(), finish_early(), machine(), trackio-блок (копируй конструкции, не переизобретай).
3. `/home/survivor/work/prism/results/AT11/T11_SINGLE_LAYER_NULL.json` — B-якоря и B-нули (пины для assert).
4. `/home/survivor/work/prism/experiments/at11/d4_synth_ref.py` — D4-референс (hard-гейт; прогнать его и разобрать выходы).
5. `/home/survivor/work/prism/prism/field.py` — f_dc (загружать ДИРЕКТ через importlib, как T11.0 строки 75–78: `spec_from_file_location("prism_field_t111", FA)` — НЕ `from prism.field import`, это тащит prism/__init__ → matplotlib).

НЕ читать: git, .trackio, docs (кроме 1), experiments (кроме 2,4), results (кроме 3).

## Данные (шa-проверять в скрипте ДО чего-либо)
- `NPZ = /data/prism_kernels/exp62/gen_layers_qwen.npz` (64 дока, слои {1,5,11,17,23}, `tok` = 384 сгенерированных токенов; h = u·hn, (384,1024)).
- `NPZ_EXT = /data/prism_kernels/exp62/gen_layers_qwen_ext.npz` (16 math-доков, слои {1,4,5,10,11,16,17,22,23}, `tok`, `prompt_last` (int32)).
  **HARD-ГЕЙТ (до любого расчёта):** `gen_layers_qwen_ext_meta.json` — `ok_all=True` на всех 16 math_0..15 (иначе STOP `ext_npz_unverified`), И маркер `AT11_T111_NPZ_EXT_DONE` в `/tmp/at11_t111_npz_ext.log`.
- `T25 = results/e63/t25_ekurve.json` — loopy-фильтр ok-пула (36; `loopy(n)` как в T11.0 строка 100).
- `EMBED = /data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors` — ключ `model.language_model.embed_tokens.weight` (248320×1024, **bfloat16** — грузить `safe_open(..., framework="pt")` → `.float().numpy()`, numpy-фреймворк bfloat16 не понимает; только этот тензор, модель не грузить).

## Определения (дословно)
h_l(t) = u·hn из npz (t=0..383). Δh_l(t) = h_l(t+1) − h_l(t), t=0..382 (383 вектора).

**Чтения (пары P = {(1,5),(5,11),(11,17),(17,23)}):**
1. **A** (raw-Δh): `real_A^(n) = median_{t=0..382} cos(Δh_l^(n)(t), Δh_{l'}^(n)(t))`. Корпус: **16 math** (NPZ_EXT).
2. **A-F**: `ΔF_l(t) = Δh_l(t) − Δh_{l−1}(t)`; для пары (1,5): Δh_0(t) = EΔx_t (эмбеддинг-инкремент, см. ниже). Корпус: 16 math.
3. **A-perp** (TZ-колонка 3 = ΔF⊥EΔx): `e_t = EΔx_t`, `ê = e/‖e‖` (если ‖e_t‖ < 1e-8 — без проекции, счётчик); `p_l(t) = ΔF_l(t) − (ΔF_l(t)·ê_t) ê_t`; `real = median_t cos(p_l(t), p_{l'}(t))`. Корпус: 16 math. (Проекция — ТОЛЬКО ΔF, не raw-A — дословно TZ §2 колонка 3; имя в реестре = A-perp, декларируй в артефакте.)
4. **B**: `g^(n)(t) = nrm(h_{l'}^(n)(t) − h_l^(n)(t))` (t=0..383), `real_B^(n) = median_{t=0..382} cos(g(t), g(t+1))`. Корпус: **ok-пул 36** (NPZ). **HARD-ГЕЙТ якорей ±1e-3: 0.350/0.518/0.608/0.548.**

**EΔx_t (для A-F l=1 и A-perp):** `EΔx_t = E[x_{t+1}] − E[x_t]`, t=0..382, где последовательность токенов доков: `full = [prompt_last] + list(tok)` (длина 385); state_t ↔ full[t] (t=0..383), поэтому x_t = full[t], x_{t+1} = full[t+1]. E — эмбеддинги (bfloat16→float32). Δh_0(t) := EΔx_t (слоя 0 в npz нет — это и есть эмбеддинг-слой).

**Нули (каждое чтение, каждая пара):** конструкция T11.0 (`nulls()` из AT11_t110.py), на длинах 383 (A/A-F/A-perp) и 384 (B):
- A-колонки: **цели = все 16 math-доков** (у каждого 15 партнёров в math-пуле), **reps=20, nidx=300**; crossdoc rng = `default_rng(2024)` (ОДИН rng на все 3 колонки × 4 пары, порядок: пары P, внутри пары колонки [A, A-F, A-perp], внутри репа — цели по порядку корпуса; на цель: m, off, idx); bigshift rng = `default_rng(2025)` (тот же порядок, все 16 целей). **n_cd = 20×16 = 320 на (чтение, пара); n_sh = 20×16 = 320**; фактические счётчики — в артефакт. (Старая строка «n_cd=3600/300» — опечатка, канон — это.)
- B: дословно T11.0 (eligible 35, alls 36, seed 2024/2025) на 36-пуле из NPZ. **Assert: |null_B − nulls из T11_SINGLE_LAYER_NULL.json| ≤ 1e-6** (иначе STOP `b_nulls_drift`); плюс гейт ±0.01 vs пины TZ §0.
- A-нули — НОВЫЕ (не пинены): значения фиксируются в артефакт как `nulls_A_*` (сиды заявлены выше). В нулях A-perp проекция — по токенам СВОЕГО дока (v1 — doc n, v2 — doc m; bigshift — того же дока), как в определении чтения.

**f_dc межслойного тангенса (D11):** `f_dc` из `prism/field.py` по `g(t)` (384 точки, ok-пул 36, как в B) — per-pair медиана по докам + per-doc. Отчёт, не гейт.

**CI [TZ §0]:** per (чтение, пара): `d^(n) = real^(n) − max(null_cd, null_bs)` (нули — константы); пул = `median_n d^(n)`; CI — percentile-бутстрап по докам корпуса (A: 16, B: 36), B=2000, seed 2024, статистика = медиана в ресемпле, [2.5, 97.5]. (Одна форма на все чтения; B совпадёт с T11.0-конструкцией.)

**D4-референс (HARD-ГЕЙТ до вердикта):** прогнать `python3 experiments/at11/d4_synth_ref.py` (таймаут 300 с) → 4 значения; каждый = 0.4456/0.6723/0.8044/0.8599 ±1e-3 (иначе STOP `d4_mismatch`). sha скрипта — в артефакт ДО вердикта (pins). Референсы — арифметические базы (не нули): `ref_pair` в артефакт наряду с real A.

## Пре-рег исходов (канон §2 + TZ §2, дословно; точная механика — как ниже, зафиксировать в артефакт)
- Пара: чтение «живое» ⇔ `d_pool > 0 И ci_low > 0 И excess ≥ floor 0.045` (excess = d_pool; те же пороги, что T11.0 — декларируй).
- Блок (по A-чтениям {A, A-F, A-perp} на 4 парях): ровно одно A-чтение живо на ≥3/4 пар, остальные мертвы на всех парях ⇒ «объект — это чтение» (имя: нить_Г-A / A-F / A-perp); ≥2 A-чтения живы на ≥3/4 пар ⇒ «два объекта»; ни одно не живо ни на одной паре ⇒ «избытка нет — A-семейство не несёт»; смешанно ⇒ отчёт по парам.
- B-контроль: жив (T11.0 подтвердил 4/4) — декларируется как контекст, в блок-вердикт не входит.
- A ниже референса √(l/l') на всех парях — ожидаемый фон (D4); вердикт — по избытку над нулями, не по референсам.

## Скрипт и прогон
1. `experiments/at11/AT11_t111.py` (системный `python3`, numpy+torch+safetensors; venv не нужен — модель не грузится, только тензор эмбеддинга).
2. Само-аудит ДО запуска (чек-лист AGENTS 1–11; guard-ветки exec-ом; `--smoke` = 2 math-дока, без гейтов — как T11.0).
3. Лонч: `setsid nohup ./run_one.sh at11_t111 "python3 experiments/at11/AT11_t111.py" < /dev/null &` (BUSY = читать лог).
4. trackio: `at11_t111_r1` (протокол T11.0; t=0 config со started_at/script_sha/seed/revision/device/model/log+md5; этапы — фактический порядок кода: load/ext_gate/D4/A/B/nulls_A/nulls_B/verdict; finally/atexit crash).
5. machine: {script_sha, python: sys.executable, numpy, torch, machine_subrevision: 0}.
6. Артефакт: `results/AT11/T11_THREAD_SPLIT.json` via `tools/artifact_io.dump_json_atomic` (allow_nan=False): 4 чтения × 4 пары × {per-doc, пул, CI} + нули (per-pair per-reading + n_cd/n_sh + seeds) + f_dc + D4 (4 ref + fact гейта + sha скрипта) + корпус (list 16 math + list 36 ok) + B-якоря/гейты + pins (sha: NPZ, NPZ_EXT, T25, A4-скрипт, field.py, d4_synth_ref, T11.0-артефакт, скрипт T11.1) + prereg (исходы + точные правила) + verdict (self-describing statement) + machine + trackio + duration + `done_marker`.
7. Провенанс: `prereg` = «docs/dynamic/TZ_AT11_r2.md (патч r2.3, sha <замерить>), TZ r2 §2».

## STOP-критерии (сомнение → STOP + NOTES, не домысливать)
- ext-npz гейт (meta/mark); D4; B-якоря; b_nulls_drift; n_ok≠36 / math16 не все в NPZ_EXT; ‖EΔx_t‖=0 строки, не совпадающие с повтором токена full[t]==full[t+1] (код: равенство счётчиков per-doc, иначе STOP `edx_align_mismatch`); sha-несоответствие; run_one.sh BUSY не от своего.

## Финал (обязательно)
- В stdout (1 строка в конце): `AT11_T111_DONE`.
- В артефакте: `done_marker: AT11_T111_DONE`.
- Короткий отчёт (≤20 строк): tabлица 4 чтения × 4 пары (real, excess, CI, исход) + факт гейтов.
