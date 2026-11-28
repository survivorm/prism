Ты — исполнитель ОДНОГО эксперимента prism: **T11.0 — Однослойный нуль совместной оси** (disk-only, ~20–30 мин).

## Канон (читать, не изменять)
1. `docs/dynamic/TZ_AT11_r2.md` — **ТЗ r2** (обязательный пре-рег; если ТЗ и твой код расходятся — СОМНЕНИЕ → STOP + запись в NOTES в конце этого файла).
2. `docs/TZ_add_9-12.md` §3 (строки ~392–480) — канон T11 (v1.4).
3. `AGENTS.md` — чек-лист само-аудита (п.1–11) и правила субагентов.
4. `docs/dynamic/AT11_TZ_REVIEW_r2.md` — вердикт ревью ТЗ r2 (PASS — исполнять; REVISE/FAIL — STOP, сообщать).

## Задача (строго по ТЗ r2 §1)
Написать `experiments/at11/AT11_t110.py`, который:
1. Загружает `/data/prism_kernels/exp62/gen_layers_qwen.npz` (sha `f142f297ec16209d…` — сверить, assert) + `gen_layers_qwen_meta.json` + `results/e63/t25_ekurve.json` (sha `b7f865bc74378abc…` — assert).
2. **ok-пул = 36 доков** (фильтр A4 дословно, код `experiments/e61_70/exp64_A1246.py`: `loopy(n) = max(real k1-кривой [1:])>0.95` или n∈{wiki_0,wiki_4}; n=36 assert; состав: math_0…15, chat_1,2,4,5,6,7,8,11,12,13,14, code_2,4,5,7,9,11,12,15, wiki_13).
3. **HARD-ГЕЙТ якорей (до любого вердикта, детерминирован, без rng):** real_B для пар (1,5),(5,11),(11,17),(17,23) = **0.350/0.518/0.608/0.548 ±1e-3**. Чтение B: `g(t)=nrm(h_{l'}−h_l)`, где **nrm = нормировка к единичному вектору** (A4-код строка 96); real = `median_t cos(g(t), g(t+1))`, per-doc → медиана по ok-пулу; h = u·hn из npz. При провале — артефакт с причиной `status: anchor_mismatch`, БЕЗ вердикта, STOP.
3a. **HARD-ГЕЙТ real_S [R2-2]:** real_S для L1/L5/L11/L17/L23 = **−0.4366/−0.3677/−0.3263/−0.3117/−0.3455 ±1e-3** (та же медиана per-doc по ok-пулу; симметрично real_B — E наполовину состоит из S-чтения). При провале — `status: s_anchor_mismatch`, БЕЗ вердикта, STOP.
4. **Чтение B + nulls B (per-pair, TZ r2 §0):**
   - crossdoc: rep × doc n ∈ ok **с eligible-условием**: eligible(n) = не пусто `ok ∩ dom(n) \ {n}` → **35 eligible (wiki_13 исключён из crossdoc)**; m = случайный eligible того же домена; off ~ U(0, len); 300 idx; статистика = `median_t cos(g1[idx], g2[(idx+off) % len])`; пул = медиана по (rep, n) → n_cd = 700 per pair.
   - bigshift: rep × doc (все 36, intra-doc): s ~ U(40, len−100); 300 idx из [0, len−s−50); статистика = `median_t cos(g[idx], g[idx+s])`; пул = медиана → n_sh = 720.
   - **20 reps. Сиды: ОДИН `rng = np.random.default_rng(2024)` на ВСЕ 4 пары B (порядок PAIRS = (1,5),(5,11),(11,17),(17,23); внутри пары: сначала весь crossdoc-цикл rep×doc, затем весь bigshift-цикл rep×doc).**
   - **ГЕЙТ НУЛЕЙ:** per-pair пины (TZ r2 §0, таблица): (1,5) cd 0.0688 / bs 0.1090; (5,11) 0.0615 / 0.1032; (11,17) 0.1503 / 0.2204; (17,23) 0.0948 / 0.1988. |вычислено − пин| ≤ 0.01, иначе `status: null_mismatch` + STOP (артефакт с причиной, без вердикта).
5. **Чтение S + nulls S (per-layer, TZ r2 §1):** `s_l(t) = nrm(h_l(t+1) − h_l(t))`, t = 0..382; `real_S(l) = median_{t=0..381} cos(s_l(t), s_l(t+1))` per-doc → медиана по ok. Nulls — та же конструкция (crossdoc eligible-35 / bigshift-36), **отдельный `rng = np.random.default_rng(2025)` на ВСЕ 5 слоёв (порядок LAY = 1,5,11,17,23; внутри слоя: сначала crossdoc, затем bigshift)**. **ГЕЙТ:** пины L1 −0.0030/−0.0052; L5 −0.0061/−0.0109; L11 −0.0063/−0.0099; L17 −0.0053/−0.0105; L23 −0.0031/−0.0080; |выч. − пин| ≤ 0.01 иначе `null_mismatch` + STOP.
6. **Estimand ТЗ r2 §1 дословно:** excess_pair(l,l') = real_B − max(NB_cd(p), NB_bs(p)); excess_single(l) = real_S(l) − max(NS_cd(l), NS_bs(l)); E(l,l') = excess_pair − max(excess_single(l), excess_single(l')) (максимум по ДВУМ концам, D7); per-doc d^{(n)}; CI — percentile бутстрап по ok-докам (B=2000, seed 2024, [2.5,97.5]) медианы d^{(n)}.
7. **Минимальный эффект [m2]:** «ось жива» = CI_low > 0 И E ≥ 0.045; CI_low > 0 при E < 0.045 → «жива (слабо)». В артефакт: E per-pair + факт превышения/непревышения floor.
8. **Пре-рег исходов ТЗ r2 §1** (pair: CI_low>0 / ∋0 / CI_high<0; блок (a)–(d)) — вычислить и записать.
9. **Санити ТЗ r2 §1 (до вердикта):** (1) якоря — п.3; (2) **RW-INCREMENT (основной чек):** S-когерентность на iid-приращениях (Δh ~ iid N(0,I_1024), T=384, seed 2024) ≈ 0 (замер 27.11: +0.0013) — вычислить, записать, отклонение > 0.05 → STOP; (3) **WHITE-STATE (референс, НЕ чек):** S-когерентность на iid-состояниях (h ~ iid N(0,I_1024)) ≈ −0.5 (замер 27.11: −0.5003) — только отчитывать; (4) f_DC серий s_l via `prism/field.py` (sha `bcc607c561f95e3ed7aaf07677d088159aeb572b804c2f32fc9c5f4c26396532` — assert) — отчитывать; (5) состав ok-пула + eligible (35) в артефакт.
10. **Артефакт** `results/AT11/T11_SINGLE_LAYER_NULL.json` через `tools/artifact_io.dump_json_atomic` (allow_nan=False): все real/null/excess/E/CI per-pair + per-doc (d^{(n)} для всех 36), якоря real_B **и** real_S + факты всех гейтов, пины нулей + факт гейта, **seeds (2024/2025) + eligible (35) + npz_sha + t25_sha + A4-скрипт-ша** [R2-4], RW/WHITE-замеры, f_DC, состав пула, eligible, пины (sha npz/t25/A4-скрипт/field.py/скрипт T11.0), machine {script_sha, python (факт `sys.executable`), torch, numpy, machine_subrevision: 0}, trackio-ref, пре-рег исходов и ожидаемого исхода (D2-preview: real_S −0.4366/−0.3677/−0.3263/−0.3117/−0.3455; ожидаемый исход (a) «ось жива», E ≈ 0.60–0.73).
11. **trackio по AGENTS.md + TZ r2 §0:** run name `at11_t110_r1`; первая точка t=0 с config: device=cpu, model=Qwen3.5-0.8B, log (путь), md5 лога, revision=r1, script_sha, seed=2024, started_at (ISO); этапы — точки {"stage","stage_s"}: load, B, S, nulls_B, nulls_S, verdict; последняя точка t=duration: finished_at + status ok|crash|interrupted (краш — finally/atexit, не молча). TRACKIO_DIR экспортирует run_one.sh — скрипт не задаёт.
12. **Интерпретатор [R2-6]:** системный `python3` (3.12.9) — тот, на котором пересчитаны все пины; НЕ venv (3.13). Факт — в machine.артефакта `sys.executable`.

## Протокол (не нарушать)
- **САМО-АУДИТ кода ДО запуска** (AGENTS.md п.1–11). Особое внимание: (а) одинаковая статистика B и S — одна форма оценщика (медиана по t cos соседних единичных векторов), одинаковые nulls-конструкции, одинаковые per-doc медианы; (б) порядок вызовов rng — строго по п.4/п.5 (B: пары в порядке PAIRS, в паре crossdoc→bigshift; S: слои в порядке LAY, в слое crossdoc→bigshift) — другой порядок = другие значения = null_mismatch; (c) guard-ветки anchor_mismatch/s_anchor_mismatch/null_mismatch — протестировать exec-ом точного фрагмента; (d) numpy-типы → json (dump_json_atomic); (e) f16→f64 при загрузке npz (как в A4-коде).
- **Смоук:** `python3 experiments/at11/AT11_t110.py --smoke` (2 дока, якоря/гейты НЕ проверяются, пайплайн проходит end-to-end) — обязателен до полного прогона.
- **Запуск: ТОЛЬКО** `setsid nohup ./run_one.sh at11_t110 "python3 experiments/at11/AT11_t110.py" < /dev/null &` из /home/survivor/work/prism. BUSY = читать лог, не перезапускать. Логи: `results/AT11/at11_t110.log`.
- После артефакта: self-review (ВСЕ числа артефакта сверить со строками лога; grep-verify якорей и гейтов в артефакте).
- Файлы — CJK-clean: `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" <файлы>` = пусто.

## STOP-критерии (сомнение → STOP + NOTES, НЕ домысливать)
- якорь real_B ИЛИ real_S не воспроизводится; n_ok ≠ 36; eligible ≠ 35; sha-несоответствие; гейт нулей срабатывает; RW-INCREMENT вне ±0.05; run_one.sh BUSY не от своего процесса; ТЗ неоднозначно.

## Финал
Маркер в конце вывода И в конце лога/артефакта: **AT11_T110_DONE**
RC=0 без маркера = задача не выполнена.
