# TZ STRAYED C4 — E-32r.3: quad_frac при рабочем ε и честный нуль для d_3,gf

> **v1.1 (2026-11-28):** TZ-ревью R2 PASS (2 MINOR + 4 NIT, 0 MAJOR). MINOR-1: знак ветки below_random_systematic (z_single > +2; obs ниже нуля ⇒ z > 0). MINOR-2: stage-точки trackio пишет сам скрипт (прецедент at2b_diag_c2c1_r1), finish — обёртка. NIT: нормальные уравнения (не lstsq), гард max(|s2|,1e-12), peak ~3.8 GB, ключи S/D в meta. Ревью: docs/dynamic/TZ_STRAYED_C4_REVIEW.md.


## 0. Контекст
Runbook `docs/dynamic/STRAYED_RUNBOOK.md`, задача C4 (очередь №8, «реанализ» — но часть
шага 1 требует перепуска forward-фита, т.к. a1/a2 per-doc в кэше не хранятся: проверено
по `results/exp32r3_checkpoint.pt` — там только агрегаты per_doc_layer).

Карточка E-32r.3 (docs/ref-exp.md:853–875, строка «Глубинный профиль…»: `d_3,gf(1)`
флэт ≈ 1.48–1.50 на всех слоях — gauge-free подпространство неструктурировано (≈ случайный)»).
Q1/Q5 (docs/strayed_experiments.md, E-32r.3): quad_frac — при ε=5 % (не на рабочем 15 %) и
по строкам (не по Фробениусу); null для d_3,gf — «1.556» (ошибка источника; верный нуль —
π/2, N7 реестра).

## 1. Цель
1. Опубликовать `quad_frac` при рабочем ε = 15 % (`eps_canon`) И в норме Фробениуса
   (по блоку, не по строкам) — рядом со старым значением (ε=5 %, по строкам).
2. Нуль для `d_3,gf` — Монте-Карло (10⁴ пар случайных единичных векторов в R^1024,
   seed 0), а не цитата; сверить с **N7** реестра (`results/_audit_checks/null_registry.json`,
   запись N7_angle_random_1d_subspaces: null 1.5708142, sd 0.0312547, MC 2e6, D=1024).
   Опубликовать оба значения (наблюдённое и нуль) и зазор в %.

## 2. Входы (sources, до прогона)
- `results/exp32r3_layer_profile.json` (tracked, 081cd32; 1.24 MB) — наблюдённое
  `layers.L.d3_by_r.gf.1` (median/iqr/boot_ci), старое `layers.L.quad_frac` (median/iqr),
  meta (eps_rel, eps_canon=0.15, model Qwen/Qwen3.5-0.8B; T=128, n_docs=32, layers; D/K/S =
  1024/128/128 — ключей S/D в meta нет, значения из §6).
- `results/exp32r3_checkpoint.pt` (tracked, 53f49b0; 0.47 MB) — `per_doc_layer` (192
  записи: quad_frac_median, quad_frac_iqr per doc×layer) — кросс-сверка перепущенного фита.
- `/data/prism_kernels/exp27b/results/exp27b_jcache_L{l}.pt`, l ∈ {6,12,18,19,22,23}
  (gitignored store, mtime Oct 2–6; 2.17 GB каждый) — JR [128,1024] f32, P128 [128],
  P128_RAW [128], H [1024], U128 [128], 4096 позиций (32 док × 128 t).
- `/data/Qwen/Qwen3.5-0.8B` (локальная HF-копия, 1.7 GB, mtime Aug 21) — decoder tail:
  RMSNorm (norm.weight, eps) + lm_head (W_U = lm_head[U128]).
- `results/_audit_checks/null_registry.json` (tracked) — N7.
- Оригинал протокола: `experiments/e31_40/exp32r3_layer_profile.py` (tracked) —
  формулы: `EPS_REL = logspace(log10(0.05), log10(0.70), 16)` (round 6), `EPS_CANON=0.15`,
  inject `h' = H + eps_abs·Jn` (Jn = JR/||JR|| по строкам, f32), forward
  (rmsnorm(g)→matmul W_U, f32), `dz32` f32, кубический фит f64
  `dz = a1·e + a2·e² + a3·e³` (без const), `quad = (||a1||_row − ||a1 + 2·a2·(ε0·||h_t||)||_row)/|s2|`,
  median по всем (t,i) строкам → per-doc median → median/IQR по докам (E-34 aggregation).

## 3. Алгоритм (скрипт `experiments/_audit_checks/c4_quad_frac_recalc.py`)
1. **Перепуск фита** (протокол §2-оригинал БЕЗ изменений формул): per (doc, layer):
   - load JR/H/U128 из jcache слоя (одна запись на слой в памяти; 2.2 GB peak — ок);
   - forward-обёртка: `x·rsqrt(mean(x²)+eps)·g @ W_Uᵀ` (f32, torch, CPU,
     `torch.set_num_threads(12)`; BATCH = 4096 строк);
   - inject: `h_inj[t,i,e] = H_t + eps_abs[e,t]·Jn_t,i` (f32), 262144 строки на (doc,layer);
   - base = forward(H) per t; `dz32[t,i,j,e] = L[i,j,e] − base[t,j]` (f32);
   - фит: `fit_all` дословно (f64 upcast; нормальные уравнения `inv(A₀ᵀA₀)` +
     einsum — НЕ lstsq, эквивалентно на 16-точечной сетке; a1/a2/a3 f32) → a1, a2 [T,K,K].
2. **Кросс-сверка (контроль калибровки — читать ПЕРВЫМ):**
   - per-doc: `quad(ε=5 %, по строкам)` median per (doc,layer) vs
     `checkpoint.per_doc_layer[dom|si].quad_frac_median` (192 записей).
     Допуск: **max |diff| < 1e-3** (fp32-матмат на другой машине; T4→CPU).
     Если > 1e-3 → **STOP** (запись в сводку, артефакт без verdict).
   - per-layer: median по докам vs `layer_profile.json layers.L.quad_frac.median`
     (допуск 1e-3; запись в meta.crosscheck).
3. **Новые метрики** (из a1/a2, БЕЗ новых форвардов):
   - per-row, оба ε: `quad_eps[ε] = (s1 − ||a1 + 2·a2·(ε·||h_t||)||_row)/max(|s2|, 1e-12)`
     (гард оригинала, код строка 322), ε ∈ {0.05, 0.15}; per-doc median → median/IQR по докам;
   - Фробениус (по блоку, per t): `s1_t = ||a1_t||_F`,
     `s2_t(ε) = ||a1_t + 2·a2_t·(ε·||h_t||)||_F`,
     `quadF_eps[ε]_t = (s1_t − s2_t)/max(|s2_t|, 1e-12)`; per-doc median по t → median/IQR по докам.
   - Все 4 комбинации (row/frob × 5%/15 %) на все 6 слоёв — публикуются ВСЕ,
     независимо от verdict.
4. **Null d_3,gf:**
   - наблюдённое: `layer_profile.json layers.L.d3_by_r.gf.1` (median, iqr, boot_ci)
     для 6 слоёв;
   - MC: `rng = np.random.default_rng(0)`; 10⁴ пар: u, v ~ N(0, I_D) → нормализация →
     θ = arccos(u·v) (радианы); mean, sd, q01, q99;
   - сверка с N7: |MC_mean − N7_null| < 3·sd_MC (sd_MC = sd/√10⁴ ≈ 3.1e-4) —
     иначе запись о расхождении;
   - зазоры: `gap_%(L) = (N7_null − obs_L)/N7_null × 100`;
     `z_single(L) = (N7_null − obs_L)/N7_sd` (честное примечание: obs — медиана по
     128 парам токенов/доку, т.е. эффективная точность выше одиночного угла; z_single —
     консервативная граница).
5. **Сводка** `docs/dynamic/STRAYED_C4_RESULT.md`: таблицы (слой × 4 комбинации quad;
   слой × d_3,gf obs/null/gap_%/z), оба значения null (MC + N7), trackio, provenance.

## 4. Вердикт (пре-рег, правило НЕ менять после вида чисел)
- **d3gf_verdict** ∈ {consistent_with_random, below_random_systematic, mixed}
  (z_single = (N7_null − obs)/N7_sd: obs НИЖЕ нуля ⇒ z > 0):
  - consistent_with_random — |z_single| ≤ 2 на ВСЕХ 6 слоях;
  - below_random_systematic — z_single > +2 на ВСЕХ 6 слоях;
  - mixed — иначе.
- **quad**: verdict-метки нет (задача — публикация значений); в сводке — сравнение
  «5 % row» vs «15 % row» (фактор) и «row» vs «frob» (фактор) per слой + явно:
  вывод E-32r.3 «второй порядок мал везде» — при рабочем ε=15 % значение ×3 (оценка
  карточки 0.028–0.093) — опубликовать фактические числа.

## 5. Приёмка (runbook C4)
- зазор d_3,gf против N7 назван числом (gap_% per слой + z_single);
- в сводке — явно, что вывод «подпространство неструктурировано» **слабеет**
  (1.48–1.50 против 1.5708 — около 5 %);
- артефакт `results/exp32r3_quad_frac_recalc.json` (gitignored; git add -f — по решению
  заказчика, прецедент C2/C3).

## 6. Провенанс (meta артефакта)
script_sha256, sources (7 путей + sha256 каждого: 2 tracked + 6 jcache — sha256 jcache
считать ПЕРЕД прогоном, 2.2 GB × 6 ≈ 2–4 мин — ок), git_head, started_at/finished_at,
status, machine = `exp32r3_quad_frac_recalc` r1, machine_note (r1 — первый прогон;
forward-перепуск: a1/a2 не в кэше — проверено), model, D/K/S (1024/128/128),
eps_rel (16 значений), eps_canon, seed (0), device cpu, n_threads 12,
torch/numpy/scipy версии, crosscheck (per-doc max|diff|, per-layer table),
mc {n, seed, mean, sd, q01, q99}, null_N7 {value, sd, source_path}.
json через `tools/artifact_io.dump_json_atomic` (allow_nan=False).

## 7. Запуск (ТОЛЬКО run_one.sh + trackio-обёртка — урок C1 r1)
`setsid nohup ./run_one.sh exp32r3_quad_frac_r1 "python3 experiments/trackio_run.py exp32r3_quad_frac_r1 --rev r1 --seed 0 --model Qwen/Qwen3.5-0.8B -- .venv/bin/python experiments/_audit_checks/c4_quad_frac_recalc.py" &`
- trackio: run name `exp32r3_quad_frac_r1`, t=0 config (started_at, revision, script_sha,
  seed, device, model, log) — trackio run (start/finish/status/rc/duration) создаёт обёртка;
  stage-точки per слой — САМ СКРИПТ маркерами `[C4] STAGE <имя> t=<wall_s>` в лог
  (лог = source of truth для этапов; в DB — backfill после прогона — регенерируемый кэш).
  Учтено: trackio.log требует init в том же процессе — дочерний скрипт НЕ может писать
  в run обёртки (проверено: RuntimeError) — поэтому маркеры в лог.
- Ожидаемая длительность: ~10–25 мин (6 слоёв × 32 док × 262K строк GEMM [4096,1024]@[1024,128];
  12 cores; 12.9 TFLOP total). Память: peak ~3.8 GB (jcache слой 2.07 GB + h_inj 1.07 GB +
  a1/a2 256 MB×2).
- Лог: /tmp/exp32r3_quad_frac_r1.log. В конце — `C4_DONE`.
- Память до лонча: avail ≥ 10 GB (гейт run_one.sh) + watchdog.

## 8. Стоп-критерии
1. Кросс-сверка per-doc > 1e-3 → STOP (фит не воспроизводится).
2. jcache/модель отсутствуют или corrupt → STOP.
3. Сбой forward (NaN/inf) → STOP.
4. MC null ≠ N7 > 3 sd_MC → зафиксировать (не STOP — но в сводке).

## 9. Правила
- AGENTS.md: self-audit ДО запуска (чек-лист 10 пунктов), run_one.sh только,
  trackio обязателен (7.2), интерпретационный гейт (p.6: эффект-size; z_single —
  консервативная граница, не «механизм»), машина (p.10: store не перепускается ради
  вердикта; jcache — store, mtime до прогона), CJK-гейт до коммита.
- Канон (paper.md, ref-exp.md, strayeds) не трогать — только артефакт + сводка + скрипт.

## 10. Чистка
После коммита: prompt/ревью-файлы C4 (docs/dynamic/TZ_STRAYED_C4_REVIEW*.md,
C4_artifact_review*.md) — sweep >48 ч по AGENTS.md docs-hygiene.
