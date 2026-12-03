# ТЗ E16s SB3a — послойный профиль переноса Q→F (диагностика, без метки)

Ревизия: r4 (2026-12-04; r2 было PASS R1→R2→R3; r2→r3 — NOTE-2 §7 пик RAM, §6.4 stage-точки;
 r3→r4 — ненормативные по внешнему ревью R1-A1/A2: §2.2 метка guard-события, §3 assert-инвариант,
 §4 семантика «до прогона» для G-h24). Предшественники:
SB2b r3 (`sb2b_relation_r3.json`), SB2c c1
(`sb2c_relation_c1.json`). Машина r3/c1 **не меняется и не перепускается**.

## 0. Вопрос и статус

c1 закрыл вопросы **внутри одного среза** (`last_hidden_state`, после финальной нормы):
плотная карта нужна целиком (`LOWRANK_NO`), композит не собирается (`COMPOSITE_NO`).
Открыт вопрос, который c1 сознательно не считал (§8 ТЗ SB2c): **где в стеке возникает
расхождение Q↔F и на каких слоях оно линейно переносимо**.

SB3a отвечает на **описательный** вопрос и **метки-вердикта не выдаёт**:

1. профиль относительного расхождения `rel_gap(l) = ‖H_F(l)−H_Q(l)‖²_F / ‖H_F(l)‖²_F` и абсолютного
   `abs_gap(l) = ‖H_F(l)−H_Q(l)‖_F/√(n_pos·D)` (рядом с `rms_F(l)` — норма residual-потока растёт
   с глубиной, без них `rel_gap` не читается), `l = 0…24`;
2. профиль качества линейного переноса на каждом слое: `r2_loo(l)` и `rescue_disk(l)`
   (L2-аналог rescue, **не KL**), `deff_ridge(l)`/`deff_H_F(l)`, `‖A_l − I‖`;
3. фиксированный (до данных) список **кандидатов-слоёв** для SB3b (downstream-проверка).

**Status:** `DIAGNOSTIC_NO_VERDICT` — на вопрос-да/нет A-A не отвечает; он готовит SB3b, который
несёт метку (`SB3B_LAYER_YES/NO/UNKNOWN_POWER`). `next_step` = SB3b, `budget` = §9.

## 1. Факты-основания (только из артефактов r3/c1)

| факт | значение | поле |
|---|---|---|
| позиций / доков / строк | 30 748 / 512 / 2 609 | `store_manifest.n_pos`, `.n_docs`, `.n_rows` |
| расхождение на срезе 24 | `rescue(EF) = 0.1773…0.1936` | `points[N].rescue.EF` |
| потолок плотной карты | `rescue(id_dense) = 0.2900…0.3338` | `points[N].rescue.id_dense` |
| эффективная размерность | `d_eff(h_F) = 7.15…7.93` | `points[N].d_eff` |
| шум (парная SE) | `two_se(N=512) = 0.0026…0.0077` | `points[N].se_effect.*.two_se` |
| стор | sha256 `10a492ca…55d80a`, 1 589 919 356 B | `store.sha256` |
| экстракция 1 среза | 3 874 с (Kaggle 4 vCPU, включая `z_F_rows`) | trackio `exp107_e16s_sb2_extract_r1` |

Конфигурация модели (config.json): `num_hidden_layers = 24`, `hidden_size = 1024`,
`vocab_size = 248320`, `tie_word_embeddings = true`, `layer_types` — 18 linear + 6 full attention.

## 2. Прибор

### 2.1 Экстракция послойного стора (`experiments/e16/e16s_sb3a_layers.py --extract`)

Тот же носитель, что r3/c1, без изменений: пин `wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json`,
первые 512 доков, `CAP = 64`, `ROWMIN = 2`, `n_pos = 30 748`, `doc_sha` — как в сторе r3.
Две модели: **F** = `Qwen3.5-0.8B` в fp32; **Q** = та же модель после симметричного RTN
`b=4, group=128` (`quantize_model_` из r3 — импортируется, не копируется).

Один форвард на документ с `output_hidden_states=True`; для `l = 0…24` сохраняется `H(l) =
hidden_states[l][0, ROWMIN:]` — **как есть, без нормировок и без приведения масштаба**.
`l = 0` — выход эмбеддингов, `l = 24` — после финальной нормы (якорь §4 G-h24).

**Замер (03.12, эта машина, transformers 5.15.1, `Qwen3.5-0.8B` fp32):** `output_hidden_states=True`
даёт **25** тензоров; `hs[0]` совпадает с входом первого слоя (maxdiff `0.0`), `hs[24]` совпадает с
`norm(выход последнего слоя)` (maxdiff `0.0`). Вызов: `AutoModelForCausalLM` (как в r3),
`core = m.model`, `len(core.layers) == 24`.

**Обязательная блокировка fla (G-fla, без неё прогон падает).** В этом окружении установлен пакет
`fla`: `modeling_qwen3_5.torch_chunk_gated_delta_rule` — обёртка
`use_kernel_func_from_hub_with_fallback(..., "fla")` (`hub_kernels.py:764-801`), которая берёт fla
**независимо** от `USE_HUB_KERNELS`; fla-путь требует triton-драйвер и падает
`RuntimeError: 0 active drivers`. Рабочий приём (проверен): до импорта transformers —
`sys.modules["fla"] = None` (import падает ⇒ fallback на torch-реализацию); в лог — строка
`fla blocked: torch path`. **Замер (probe r2, `experiments/e16/e16s_sb3a_probe.py`,
`results/E16s/sb3a_probe.json` sha256 `8438c232…d886f`):** `fla_blocked` rc=0; все три
`fla_unblocked*` (включая `USE_HUB_KERNELS=NO` и `TRITON_INTERPRET=1`) — rc=1 с тем же
`0 active drivers`. Все цифры SB3a обязаны быть с строкой `fla blocked: torch path` в логе.

Активации считаются в fp32 и **при записи** конвертируются в fp16; ошибка округления измеряется в том
же прогоне и публикуется: `round_err(l) = max|h_fp32 − h_fp16| / max|h_fp32|` по слою; там же
считается опорное `rel_gap_fp32(l)` (из fp32-активаций, без сохранения) — против него проверяется
P-round (§4).
Выход (store): `/data/e16s_sb3a/sb3a_layers.pt`:
`{"h_F": [25,30748,1024] fp16, "h_Q": [25,30748,1024] fp16, "T_d", "doc_sha", "layers": [0..24],
"dtype": "float16", "round_err": [25] fp64, "rel_gap_fp32": [25] fp64}`
(последние два — опора P-round, читаются `--analyze` диск-онли без fp32-активаций).
≈ 3.1 ГБ (25 × 30 748 × 1024 × 2 B × 2 модели). Store — **единственный** источник для
`--analyze` (правило 10: вердикт пересчитывается диск-онли); в git не кладётся, публикуется в
`artifacts/registry.json` (HF, >10 MB). Профиль считается **из fp16-стора**, а не из fp32-активаций:
одна арифметика у store и реанализа (AGENTS п.1), известный шум округления публикуется (§4 P-round).

### 2.2 Диск-онли анализ (`--analyze`)

**Оценщик (одна формула, id-прайор машины r3 — `Estimator(kind="id_dense")`):**
`A_l = I + (G(l)+λ_l I)⁻¹(B(l) − G(l))`, где `G(l) = H_QᵀH_Q`, `B(l) = H_QᵀH_F` — **все** метрики
слоя (`r2_loo`, `rescue_disk`, `dist_I`) считаются **от этой** карты и только от неё.
Второй столбец — диагностика `zero_dense`-прайора `A_l⁰ = (G+λI)⁻¹B` (тот же λ): публикуется
`rescue_disk_zero(l)` отдельно и в отбор §3 не входит. Причина: прайор меняет число не на шум —
при N=512 `rescue(zero_dense) = 0.30206` против `rescue(id_dense) = 0.33381` (`Δ = 0.032` ≈ 12×
узчайшей `two_se = 0.0026`, поля `points[512].rescue.*` в r3), т.е. выбор прайора способен
перевернуть ранжирование слоёв.

Для каждого `l` и каждого из **8 доковых фолдов** (`K_BLOCKS = 8`, `M.kfold`,
`M.doc_to_fold` — импорт из машины r3): `G_k(l)`, `B_k(l)`, `sst_k(l) = ‖H_F(k)‖²`, **все в fp64**
(как `gram()` в sweep.py; fp32 даёт дрейф, несовместимый с c1). `lambda_rel` выбирается по
`LAM_GRID_REL = (1e-4,…,1e3)` pooled-LOO по 8 фолдам, критерий — R² против `H_F(l)` (конвенция
`loo_curve`); `lambda_l = lambda_rel·mean(diag G)`. Свой λ на слой — часть определения прибора
(слои физически разные), а не подгонка; сетка значений публикуется как `r2_loo_grid(l)`.

Метрики слоя (все — по фолдам; где есть пара — парная SE по 8 фолдам, `sd/√n`):

| имя | определение |
|---|---|
| `rel_gap(l)` | `1 − 2·tr(B)/tr(G_Y) + tr(G)/tr(G_Y)`, `G_Y = H_FᵀH_F` (≡ `‖H_F−H_Q‖²/‖H_F‖²`) |
| `abs_gap(l)` | `‖H_F−H_Q‖_F/√(n_pos·D)` — абсолютный размер расхождения (рядом с `rel_gap`: норма residual-потока растёт с глубиной) |
| `rms_F(l)` | `‖H_F‖_F/√(n_pos·D)` — масштаб слоя (чтобы `rel_gap` читался) |
| `r2_loo(l)` | `1 − SSE_loo/‖H_F‖²`, out-of-fold по 8 фолдам |
| `rescue_disk(l)` | `1 − SSE_loo(A_l)/SSE_loo(I)`; `rescue_disk_se` — `sd/√8` по фолдовым значениям величины (не парная разность); `SSE(I) = ‖H_F−H_Q‖²` |
| `rescue_disk_zero(l)` | то же от `A_l⁰` (диагностика, в отбор не входит); `sse_zero_by_fold` — для её SE |
| `deff_ridge(l)` | `d_eff_ridge(G, lambda)` — функция машины c1 (`e16s_sb2c_relation.py:181`), ось мощности **этого** регрессора |
| `deff_H_F(l)` | `deff(H_F(l))` (`sweep.py:216`, participation ratio по `hᵀh`) — только дескрипция |
| `dist_I(l)` | `‖A_l − I‖_F/√D` |

**Грамм-форма (обязательна, а не оптимизация).** Все SSE — из граммиц, без материализации предикта:
`SSE_k(A) = tr(G_Y,k) − 2·tr(AᵀB_k) + tr(AᵀG_k A)`, где `A` фита на `train` фолда, а `G_k/B_k/G_Y,k` —
**test**-часть (вычитание из полной Граммицы, как `g_diff` в c1). Причина — цена:
`loo_curve` из c1 считает SSE через `est.predict64(h_Q[te], …)` (8 λ × 8 фолдов × предикт
3 843×1024 @ 1024×1024 ≈ 8 GFLOP) ⇒ 25 слоёв × 64 = 1 600 предиктов ≈ **12.8 TFLOP**, что больше
всей сметы §7 (3.2 TFLOP). В грамм-форме тот же набор — 25 × 8 × 8 × 2·1024² ≈ **3.4 GFLOP**.
Тождество проверяется в `--self-check` побитово-эквивалентно: `|SSE_gramm − SSE_predict| ≤ 1e-4·SSE`
на синтетике (прецедент c1: `lowrank.g1_states_bitwise_equal_fit` — две реализации обязаны
сравниваться в коде, а не словами).

**Guard'ы (до метрик):** `tr(G_Y) > 0`, `SSE(I) > 0` — иначе слой публикуется с `null` в затронутых
полях (метка события — `null_reason = zero_denominator_l` в записи слоя), а не `NaN`/`inf` в
арифметике (r4: метка — в `null_reason`/гейте, не в `meta.deviations`; в обычном пути guard ⇒
G-degenerate ⇒ STOP ⇒ null-слой не публикуется — см. приоритет исходов ниже). **Приоритет исходов (один
и тот же случай не может быть и STOP, и `null`):** guard гасит арифметику → `G-degenerate` видит
`null` → STOP. Т.е. `null` — как выглядит событие, STOP — что с прогоном; ни один слой не
публикует «частичные» метрики в обход этого.

**Запрет на смешение шкал (AGENTS п.1).** `rescue_disk` — L2-величина в пространстве hidden;
она **не сравнима** с KL-`rescue` из r3/c1 (`rescue = 1 − KL(C)/KL(Q)`, шкала KL). Ни один порог
`0.02`/`0.01` из c1 к `rescue_disk` не применяется; числа r3/c1 в таблицах SB3a фигурируют только
как справочные и в расчётах не участвуют.

## 3. Кандидаты для SB3b (процедура фиксируется ДО данных)

Процедура — три шага, каждый берёт один слой; коллизии разрешаются **внутри своего диапазона**,
а не «следующим по глобальному списку» (в глобальном `argmax` кандидат `l = 24` съел бы контроль):

```
S = []
для (lo, hi) в [(1,24), (1,12), (13,23)]:
    cand = [l ∈ [lo,hi] \ S], отсортированные по rescue_disk(l) убыв., tie → меньший l
    assert rescue_disk[l] is not None для l=1..24   # (r4) поломка данных ⇒ G-degenerate ⇒ STOP ⇒
    assert len(cand) >= 3      # инвариант мощности: 24 / 12 / 11 слоёв при ≤2 занятых,   функция не вызывается;
                               # недостижимость проверена арифметикой (пустой диапазон ⇒   последняя линия защиты,
                               # STOP только при поломке данных — тогда это G-degenerate,  self-check её exec'ит)
    l* = cand[0]
    если l* == 24:             # коллизия: кандидат 24 (контроль SB3b) не может быть кандидатом
        l* = cand[1];  collisions.append(24)   # 24 — контроль SB3b, а не кандидат
    S.append(l*)
кандидаты = S (всегда 3 элемента)
```

Диапазоны `[1,12]` и `[13,23]` фиксированы (граница 12/13 произвольна; `layer_types` — 18 linear +
6 full attention — публикуется рядом с профилем, чтобы SB3b не читал скачок как «эффект слоя 13»).
Контроли SB3b — **всегда** `l = 24` (текущий срез, коррекция пост-хок) и «без коррекции» (Q); они
не тратят forward-прогонов: получаются из того же прогона Q-модели без хука.
Публикуется: `candidates = {s1, s2, s3, ranges: [[1,24],[1,12],[13,23]], collisions, rescue_disk_rank}`
(все три диапазона, включая `s1`).
**Отбор noise-blind:** `rescue_disk` слоя — точечная величина без гейта значимости (парная SE
публикуется, но не используется в правиле); это записано в `claim`, метку несёт только SB3b.

## 4. Гейты и публикуемые проверки (STOP-гейты отделены от диагностики)

**STOP-гейты** (провал ⇒ `status=invalid`, метрики не публикуются):

| гейт | правило |
|---|---|
| **G-pin** | `doc_sha[:8]` и `T_d[:8]` совпадают с пином n512 / якорем `T_D_ANCHOR`; `n_pos = 30748`; `n_docs = 512` |
| **G-bits** | `max|E_Q − fake_quant(E_F, 4, 128)| == 0` (тем же кодом, что r3) |
| **G-h24** | `‖H_F(24) − h_F^{r3}‖_F/‖h_F^{r3}‖_F ≤ 1e-3` и то же для `H_Q(24)` против `h_Q^{r3}`, где `h^{r3}` — `sb2_store_b4.pt` (`/data/e16s_sb2/sb2_store_b4.pt`, sha256 `10a492ca…55d80a`, сверен 03.12); относительный порог (абсолютный `max|Δ|` даёт ложный провал при \|h\| ≈ 32); **порог проверяется на 1 доке до прогона (preflight)**: измеренная ошибка > 1e-3 ⇒ STOP **до** полного прогона (порог нельзя подбирать после данных). «До прогона» = до полного прогона **данной модели** (r4): `h24_f` — до F-прогона; `h24_q` — после F (Q-модель существует только после квантизации), но до полного Q-прогона. Там же `assert len(hidden_states) == num_hidden_layers+1 == 25` и `assert ‖norm(hook[23]) − hs[24]‖_F == 0` (замерено `0.0`) |
| **G-fla** | в логе есть `fla blocked: torch path` (§2.1); без неё модель падает на triton-драйвере — это STOP, а не флаки |
| **G-power** | позиций в каждом фолде ≥ 2 000 (30 748/8 ≈ 3 843) |
| **G-degenerate** | `tr(G_Y(l)) > 0` и `SSE(I,l) > 0` для всех `l`; иначе STOP (деление на ноль — не результат) |

**Публикуемые проверки** (провал ⇒ строка в `deviations`, профиль публикуется):

| проверка | правило |
|---|---|
| **P-curve** | `rel_gap(l) > 0`; `rescue_disk(l)` публикуется **как есть**, включая отрицательные (identity может быть лучше ridge на out-of-fold — это результат, а не сбой); `lambda_rel` внутри сетки, край ⇒ `deviations[lam_at_boundary_l]` |
| **P-round** | `round_err(l) ≤ 2e-3`: для round-to-nearest без overflow неравенство аналитически верно (`2⁻¹¹ = 4.88e-4`), поэтому это **не гейт** (прецедент c1 m1: мёртвый `G-degen` удалён), а публикуемая диагностика; fall-able часть — влияние fp16 на `rel_gap(l)`: `|rel_gap_fp16 − rel_gap| ≤ 5e-4`, иначе `deviations[fp16_effect_l]` |

## 5. Артефакт `results/E16s/sb3a_layers.json`

```
{meta: {machine: "e16s_sb3a", revision: "r1", marker: "E16S_SB3A_DONE", tz: "docs/TZ_E16S_SB3A.md",
        tz_sha256, started_at, finished_at, status: "ok|invalid|interrupted|crash", t_s,
        script_sha, script_sha_start, threads: 6, reanalyze_cmd,
        store:{path, sha256, bytes}, pins: {pin_sha256, pin_n8_sha256},
        store_manifest: {n_pos, n_docs, doc_sha_sha256, T_d}, layers: [0..24], d: 1024,
        k_blocks: 8, lam_grid: [...], thresholds: {...}, deviations: [...]},
 gates: {pin: {ok, rule, values}, bits: {...}, h24_f: {...}, h24_q: {...}, fla: {ok, rule, values},
         power: {...}, degenerate: {...}},
 checks: {round: {l: round_err}, fp16_effect: {l: drel_gap}, curve: {rescue_disk_neg_l: [...]}},
 layers: {l: {rel_gap, abs_gap, rms_F, r2_loo, r2_loo_grid, rescue_disk, rescue_disk_se,
              rescue_disk_zero, rescue_disk_zero_se, deff_ridge, deff_H_F, lam_rel, lam,
              lam_at_boundary, dist_I, n_pos,
              sse_loo_by_fold: [...8], sse_identity_by_fold: [...8], sse_zero_by_fold: [...8]}},
 maps: {l: {path: "results/E16s/sb3a_map_l{l}.pt", sha256, shape: [1024,1024], dtype: "float32",
            fit: "pooled G,B по всем 30 748 при λ_l; применение h @ A (Estimator.apply)"}}
       // для 3 кандидатов + l=24
 candidates: {s: [s1,s2,s3], ranges: [[1,24],[1,12],[13,23]], collisions: [...], rescue_disk_rank: [...]},
 diagnostics: {seq: [{l, rel_gap, abs_gap, rms_F, r2_loo, rescue_disk, deff_ridge, deff_H_F}],
               rel_gap_argmax, rescue_disk_argmax, layer_types: [...24]},
 claim: {status: "DIAGNOSTIC_NO_VERDICT", selection: "noise-blind по §3",
         next_step: "SB3b по 3 кандидатам §3",
         budget: "SB3b: 1 базовый forward Q + 3 forward с хуком на Kaggle"},
 manifest: {log:…, log_md5, trackio_run: "exp111_e16s_sb3a_layers_r1"}}
```

Артефакт пишется `tools/artifact_io.dump_json_atomic`, `allow_nan=False`. Граммицы в артефакт
**не кладутся**: пофолдово это 25·8·2·1024² fp64 ≈ 3.4 ГБ и невыполнимо для JSON/≤10 MB-гейта, а
парные SE и λ-кривая уже пересчитываются из `sse_*_by_fold` + `r2_loo_grid` (уточнение M3 сводит
представление к этим ключам). Карты `sb3a_map_l*.pt` — **pooled-фит** по всем 30 748 при `λ_l`
(та же ветка `id_dense`), fp32 ≈ 4 МБ × 4 = 16 МБ — в git можно; применение в SB3b — правое
умножение `h @ A` (`Estimator.apply`), без пересчёта λ.

## 6. Регламент

1. Скрипт: `experiments/e16/e16s_sb3a_layers.py`; `--extract` → store (**+ `rel_gap_fp32(l)`** — опора
   для P-round, считается из fp32-активаций на ходу), `--analyze` → артефакт,
   `--self-check` (синтетика: 3 слоя, известные сдвиги; проверка `rel_gap`/`r2_loo` против
   аналитики; `rescue_disk(I) == 0`; отбор §3 на синтетическом профиле — коллизия `l=24` и
   дубликаты проверяются exec-фрагментом правила, а не глазами).
2. **Preflight (до полного прогона):** 1 док → `t_1doc`; экстраполяция `t_est = t_1doc·1024·1.2`;
   `t_est > 7 200 ⇒ STOP` + `deviations[budget_preflight]`. Там же — замер `G-h24` на 1 доке,
   `len(hidden_states) == 25` и строка `fla blocked: torch path` (§2.1, G-fla).
3. Локально: `setsid nohup ./run_one.sh e16s_sb3a ./experiments/e16/e16s_sb3a_layers.py --all &`
   (BUSY ⇒ читать лог, не перезапускать; `pkill -f [e]16s_sb3a` при необходимости).
4. trackio `exp111_e16s_sb3a_layers_r1`: config `device=cpu, model, log, md5, revision=r1,
   script_sha, script_sha_start, seed=0, store_sha256_at_start, threads=6`; этапы `preflight`,
   `extract_F`, `extract_Q`, `grams`, `profile`; `finally` → `status=crash` + `finish()`.
   Семантика точек (r3): `grams` — старт analyze-фазы (гейты pin/h24/fla/power/bits + fused-луп),
   `profile` — старт fused-лупа (на слой: Граммы фолдов + λ + метрики; Граммы и профиль — одна
   фаза, R2-решение).
5. Лог `logs/E16s/e16s_sb3a_layers_r1.log`; финальный маркер `E16S_SB3A_DONE` — в логе и артефакте.
6. `tools/gate_all.sh`, CJK-гейт и `sha256sum` артефакта/карт — до коммита.

## 7. Смета

Считается по членам, а не одной цифрой; `TORCH_THREADS = 6` фиксирован (как в экстракции r1),
12 vCPU доступны.

| член | формула / замер | оценка |
|---|---|---|
| `extract` | 2 модели × 512 доков × forward с `output_hidden_states` | **preflight**: 1 док → `t_1doc·1024·1.2`; `t_est > 7 200 ⇒ STOP до прогона` |
| `grams` | 25 слоёв × 2 матрицы × 30 748 × 1024² × 2 flop ≈ 3.2 TFLOP fp64 | при эффективных 4.7 GFLOP/s (замер c1) ≈ 690 с |
| `profile` | 25 × 8 фолдов × 8 λ × (Cholesky `1024³/3` + solve `2·1024³` ≈ 2.15 GFLOP; верхняя оценка) ≈ 3.4 TFLOP | ≈ 730 с |
| `deff` | `deff_ridge` + `deff_H_F`: 2 × 25 × `eigvalsh(1024)` ≈ 0.45 TFLOP | ≈ 95 с |
| **итого** | | **analyze ≈ 1 500 с (верхняя оценка), потолок 1 800 с**; `extract` — по preflight-замеру, потолок 7 200 с |

STOP при `t_s > 7 200` (весь прогон) или `t_analyze > 1 800` (только анализ): публикуется частичный
профиль (слои, успевшие посчитаться), `status=interrupted`, `deviations[budget]`.
**Память/диск (NOTE-2; r3 — фактический замер прогона r1 2026-12-03):** пик RSS ≈ 10.6 G
(fp32-модель ~3.2 G + fp32-активации F на все 512 доков × 25 слоёв ~3.2 G — живут через фазу Q
для `rel_gap_fp32` (ТЗ §2.1) + fp16-сторы F/Q ~3.2 G + буферы). Гейт `run_one.sh` (avail ≥ 10G)
проходит с маржем ~0.6 G — для запуска требовать **avail ≥ 12G**. Диск: store 3.1 ГБ + `.tmp`
3.1 ГБ на `/data` под `os.replace` (нужно ≥ 7 ГБ свободно).

## 8. Вне скоупа

- **SB3b** (downstream rescue с хуком на слое — единственный носитель метки по слоям).
- **SB4** (нелинейный перенос h_Q→h_F, диск-онли на сторе r3).
- N-сетка: SB3a считается **только на N=512** (максимум данных; профиль по слоям не требует
  мощности по N). Точки N < 512 в этом ТЗ не публикуются.
- ξ/новизна — на этом носителе ≡ 0 при N ≥ 32 по построению (факт c1).
- Пересчёт KL и любых меток r3/c1 — запрещён (машина r3 не перепускается, правило 10).

## 9. Q-CLOSURE карточка

`SB3a`: **Status:** `DIAGNOSTIC_NO_VERDICT` (не ответ, а прибор); `next_step`: SB3b
(1 базовый forward Q + 3 forward с хуком на Kaggle, кандидаты §3); `budget`: SB3a — 1 экстракция
(≤ 7 200 с) + 1 анализ (потолок §7: 1 800 с); SB3b — 4 forward-прогона на Kaggle, ≤ 1 сутки.
