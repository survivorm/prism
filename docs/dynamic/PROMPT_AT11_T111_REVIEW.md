# Внешнее ревью: T11.1 (код + артефакт + TZ r2.3). Ревьюер r1.

Ты — внешнее ревью. Задача: проверить КОД, АРТЕФАКТ и TZ-патч T11.1. НЕ правь файлы (только чтение + disk-only numpy-перекомпы из npz). В конце — ФАЙЛ-вердикт.

## Файлы (все на диске, sha ниже — сверь ПЕРЕД чтением)
| файл | sha256 (полный) |
|---|---|
| `/home/survivor/work/prism/experiments/at11/AT11_t111.py` | c4efdf80825c4f99ce8960250a9a6af4cc2ec8a705760097bdc3552d6e5dad88 |
| `/home/survivor/work/prism/experiments/at11/at11_t111_gen_ext.py` | (замерь сам; исполнялся, не меняется после) |
| `/home/survivor/work/prism/docs/dynamic/TZ_AT11_r2.md` | bc3cfbf38d4aa97ddbaf73e463219e87c1ce20223aec40da9b793b188dc0dfb2 |
| `/home/survivor/work/prism/results/AT11/T11_THREAD_SPLIT.json` | (замерь сам; = исполненный артефакт) |
| `/home/survivor/work/prism/results/AT11/T11_SINGLE_LAYER_NULL.json` | 69004e10413d3ec33eac1cf164e1582a7d51f9ca804c6062bc3be19bdad5dbf8 |
| лог исполнения: `/home/survivor/work/prism/results/AT11/at11_t111.log` (и `/tmp/at11_t111.log` — wrapper-лог; REPO-лог переписан детерминизм-перепуском `at11_t111_det` — тот же скрипт, те же цифры, md5 артефакта `1089ee3…` — снапшот на момент создания, паттерн = T11.0) |
| лог gen: `/tmp/at11_t111_npz_ext.log` |

## TZ: `/home/survivor/work/prism/docs/dynamic/TZ_AT11_r2.md` §0, §2 + патч r2.3. Канон: `/home/survivor/work/prism/docs/TZ_add_9-12.md` (§3.3 ΔF) — читать только §3.3-окрестности.

## Чек-лист (каждый пункт — факт/цитата, не мнение)
1. **Формулы против TZ §2 (дословно):**
   - A: `median_t cos(Δh_l(t), Δh_{l'}(t))`, t=0..382, корпус 16 math.
   - A-F: `ΔF_l(t) = Δh_l(t) − Δh_{l−1}(t)`; для (1,5): Δh_0 = EΔx; корпус 16 math.
   - A-perp: проекция `p = v − (v·ê)ê` — ТОЛЬКО ΔF (не raw-A), по e_t = EΔx_t, без проекции при ‖e_t‖<1e-8 + счётчик; median cos(p_l, p_{l'}).
   - B: g(t)=nrm(h_{l'}−h_l), t=0..383, median_{t=0..382} cos(g(t),g(t+1)), корпус ok-пул 36.
   - EΔx: `full=[prompt_last]+tok`, x_t=full[t], x_{t+1}=full[t+1], t=0..382.
   - Nulls: A-колонки — цели=все 16 math, партнёры 15, reps=20, nidx=300, seed 2024/2025 (crossdoc/bigshift), n_cd=n_sh=320; B — дословно T11.0 (36-пул, seed 2024/2025).
   - CI: per-doc d^(n)=real−max(nulls), percentile bootstrap B=2000 seed 2024 [2.5,97.5], статистика=медиана; кластер=док.
   - Гейт пары: d_pool>0 И ci_low>0 И excess≥0.045.
2. **Hard-гейты до вердикта:** ext_npz (meta ok_all×16 + маркер в /tmp-логе), D4 (4 ref ±1e-3, sha скрипта), B-якоря (±1e-3), b_nulls_drift (≤1e-6 vs T11.0-артефакт). В коде: гейты ВЫПОЛНЯЮТСЯ ДО записи verdict (не после)?
3. **Артефакт против лога (цифры из строк лога, не из памяти):** выбери ≥6 ячеек (например A|1->5, A-F|17->23, A-perp|5->11, B|11->17 + 2 нуля) и сверь real/nulls/CI в JSON со строками лога.
4. **Независимая перекомпа (disk-only, numpy, только чтение npz):** выбери ОДНУ ячейку (рекомендую A|5->11, doc math_7) и пересчитай её с нуля из `/data/prism_kernels/exp62/gen_layers_qwen_ext.npz` (h=u·hn, Δh, cos, median) → сверь с `rows['A|5->11'].real_by_doc.math_7` (±1e-9). И одну A-F-ячейку (например math_0, 1->5) — понадобится EΔx: `/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors`, ключ `model.language_model.embed_tokens.weight`, bfloat16 (torch framework, .float()).
5. **TZ r2.3:** патч консистентен с канон §3.3 (ΔF — литеральное определение, Δh_0=EΔx); это data-презумпция, а не смена решения/гейтов; sha в артефакте = sha файла (bc3cfbf3…).
6. **gen_ext.py:** верификация-гейт (sha токенов == оригинал; median cos > 0.999 на {1,5,11,17,23}); оригинальный npz не трогается; лог /tmp/at11_t111_npz_ext.log — 16/16 tok_ok + AT11_T111_NPZ_EXT_DONE.
7. **Механика:** trackio-блок (stages, finally/atexit crash); machine.script_sha = sha исполнявшегося файла (c4efdf80…); dump_json_atomic; done_marker в stdout и JSON; стоп-критерии в коде (сомнение → STOP, не домысел).
8. **Вердикт-блок в артефакте:** пре-рег исходы (pair_alive, block_*) зафиксированы ДО расчёта? Итог «mixed» следует из правил при A=4, A-F=1, A-perp=1 (проверь логику: «ровно одно чтение живо на ≥3/4, остальные мертвы на всех» НЕ выполняется — A-F/A-perp живы на 17->23 ⇒ mixed — корректно?)

## Выход (ФАЙЛ, обязательно)
`/home/survivor/work/prism/docs/dynamic/AT11_T111_REVIEW_r1.md`:
- заголовок, sha всех ревьюемых файлов (измеренные), дата;
- чек-лист 1–8: каждый пункт → OK/PROBLEM + факт/цитата (числа!);
- замечания по серьёзности (мажор/минор) с точным местоположением (файл:строка);
- финальные строки (последние в файле, дословно):
  `VERDICT: PASS` / `VERDICT: REVISE` / `VERDICT: FAIL`
  `AT11_T111_REVIEW_R1_DONE`
Критерии: PASS = нет мажорных замечаний; REVISE = есть мажорные; FAIL = цифры не сходятся/гейты не выполнялись до вердикта.

## Ограничения
- Только чтение + disk-only numpy/torch-перекомпы (npz, safetensors-тензор). Не запускать эксперименты, не менять файлы (кроме вывода), не читать git/.trackio.
- Работай мелкими bash-вызовами. Сомнение в цифре → пересчитай, не угадывай.
