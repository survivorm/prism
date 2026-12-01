# S11 v3 — внешнее ревью **КОДА** (P2), раунд C1

**Ревизор:** внешний (headless-сессия). **Дата:** 02.12.2026.
**ТЗ:** `docs/TZ_S11_r3_influence.md`, sha256 `48aa22b29e8ec72245a38d65d32964d41be9db5da289628e21e97b7914228483`
(сверено в начале и в конце ревью — **не изменился**).
**Проверяемый код (sha256_16 считается при прогоне; здесь — рабочее дерево):**

| файл | строк |
|---|---|
| `experiments/s11/s11_v3_influence.py` | 832 |
| `experiments/s11/s11_pool_structure.py` | 69 |
| `experiments/_audit_checks/s11_v3_reanalyze.py` | 205 |
| `experiments/_audit_checks/s11_v3_units.py` | 293 |

**Что реально исполнено ревьюером** (модели не грузились):

1. `python experiments/_audit_checks/s11_v3_units.py` → `S11_V3_UNITS_DONE`, 47/47 `[ok]`, 0 FAIL.
2. Сверка `COEF_FROZEN` со scipy (`stats.t.ppf`) — все 6 значений совпали (<1e-4).
3. Сверка `sha256` пула о диск — совпадает с `POOL_SHA`/ТЗ §1.
4. Короткие синтетические прогоны `analyze()` (YES/NO/UNDETERMINED/G6-провал, `med_abs(d)=0`),
   `mc_mde_global(B=20..300)`, `global_sign_perm_test`, `_spearman_exact_p`.
5. Round-trip `recompute()` (reanalyze) против `analyze()` на одном синтетическом профиле.
6. **Прямое воспроизведение** вызова `dump_json_atomic` так, как он написан в коде.

---

## 1. Константы vs ТЗ

| константа | ТЗ (§) | код (строка) | совпадает |
|---|---|---|---|
| `SEED` | 20261202 (§2) | `SEED = 20261202` (37) | ДА |
| `SEED_MC` | 20261203 (§5) | `SEED_MC = 20261203` (38) | ДА |
| `B_MC` | 20000 (§5) | `B_MC = 20000` (39) | ДА |
| `ALPHA` | p < 0.05 (§5) | `ALPHA = 0.05` (40) | ДА |
| `K_FLOOR` | 0.1 (§5) | `K_FLOOR = 0.1` (41) | ДА |
| `WIN` | 32 (§2) | `WIN = 32` (42) | ДА |
| `TGRID` | (128,224,320) (§1) | `TGRID = (128, 224, 320)` (43) | ДА |
| `DGRID` | (1,2,4,8,16,32) (§3) | `DGRID = (1, 2, 4, 8, 16, 32)` (44) | ДА |
| `POOL_SHA` | `251ea70a…692ca` (§1) | `POOL_SHA = "251ea70a…176692ca"` (45) | ДА (проверено `sha256sum` о диск) |
| `MAIN_DOCS` | 6…15 (§1) | `MAIN_DOCS = (6,…,15)` (48) | ДА |
| `PILOT_DOCS` | 0…3 (§1) | `PILOT_DOCS = (0, 1, 2, 3)` (49) | ДА |
| `COEF_FROZEN` | 9.9579/3.0965/2.0805/1.6625/1.4248/1.2672 (§5) | одна строка (51), значения те же | ДА (проверено scipy: 9.957893/3.096510/2.080459/1.662476/1.424838/1.267169) |
| `NPAIR_MAIN` | {1:5,2:7,4:6,8:5,16:4,32:2} (§3) | `NPAIR_MAIN = {1: 5, 2: 7, 4: 6, 8: 5, 16: 4, 32: 2}` (53) | ДА (+ assert в драйвере: `assert per_d_main == NPAIR_MAIN`, 664) |
| `REPOS["smol"]` | `HuggingFaceTB/SmolLM2-1.7B` (§5) | `"HuggingFaceTB/SmolLM2-1.7B"` (78) | ДА |
| `p_min` 2/1024 | §5 | не константа, следствие `1 << n_docs` (385) | ДА |
| сетка δ: k=1…300, шаг 0.01·sd_pooled | §5 | `for k in range(1, 301)`, `delta = k * 0.01 * sd_pooled` (418–419) | ДА |
| мощность ≥ 0.80 | §5 | `if power >= 0.80` (435) | ДА |

Константы **заморожены верно**; ни одна не читается из env. Все — литералы в начале файла.
Замечание: `300`, `0.01`, `0.80` — литералы внутри `mc_mde_global` (418/419/435), а не именованные
константы (стилевое, см. CODE-NOTE-3).

---

## 2. Статистика (построчная сверка с ТЗ §5)

### 2.1 ЕДИНАЯ формула замены (§2)

- Бакеты (§2 «B1: cnt=1, B2: cnt∈{2,3}, B3: cnt≥4») — `bucket()`: `if cnt == 1: return "B1"`,
  `if cnt <= 3: return "B2"`, `return "B3"` (103–108). Совпадает.
- Кандидаты — **уникальные отсортированные** id: `cand = sorted({v for v, c in cm.items() if v != tok and bucket(c) == b})` (137).
  Совпадает с §2 (NEW-MINOR-7 R4).
- rng: `key = zlib.crc32(f"{doc}|{j}{salt}".encode("utf-8")) % 100003` / `np.random.default_rng(SEED + key)` (127–128).
  `%` связывает крепче `+` ⇒ `SEED + (crc % 100003)` — как в ТЗ. **Для main `salt=""` ⇒ формула дословная.**
- Выбор: `cand[int(rng.integers(len(cand)))]` (141) — как в ТЗ.
- Классовое равенство бакета в G2: `assert bucket(cm.get(jp, 0)) == b` (259) — та же ЕДИНАЯ формула (§6).
- N3: `pick_swap_k` — ближайшая `> j`, иначе ближайшая `< j` по классу бакета (144–155); assert
  `ids[k] != ids[j]` реализован как ветка `elif ids[k] == tok: flag_n3 = "noop_swap"` (283–286).
- N2: `v != ids[j] and v not in visible` в цикле (164) + `assert jp2 not in cm` (277).
- IDREM: `for k in range(t + 1): if ids[k] == tok: ids_idrem[k] = jp` (269–271) — все вхождения одного `j'`.
- N1: `denom = t + 1 + 0.5 * V_t`, `V_t = len(cnt_map)` **до** замены (171–172); `p_bag` по (180–181).
  Второй дизъюнкт мёртв (знаменатель константен) — код это и реализует.

### 2.2 Оценки

- `Δ_{doc,d} = median_t(high) − median_t(low)`: `dh = float(np.median(arms["high"]))`;
  `delta_units.append({... "delta": dh - dl ...})` (466–472). Пара ⇔ оба крыла: `if "high" not in arms or "low" not in arms: continue` (468).
- `median|inf|(d)` по ВСЕМ ok-измерениям d: `absinf = {d: [abs(m["inf_main"]) …]}` (474–475);
  «ok» = есть `inf_main` (нет `no_bucket_substitute`) — соответствует §7.1.
- `r_d = Δ_w(d)/median|inf|(d)`: `r_d = dw / med_abs[d] if med_abs[d] > 0 else 0.0` (483).
- `S = Σ Δ/median|inf|(d)` — **стандартизованный**: `units = [(u["doc"], u["d"], u["delta"], med_abs[u["d"]]) …]` (492)
  + `vals = [u[2] / u[3] for u in units]` (375). Совпадает с §5 (NEW-MINOR-10 R3).
- Шаблоны документа: `doc_sum[doc_idx[doc]] += v` (377–378), `signs` 2^10 (379–380),
  `S_all = signs.T @ np.array(doc_sum)` (382), `S_obs = S_all[0]` (383).
- `p_global = #{|S_t| ≥ |S_obs|}/1024`: `p = float(np.mean(np.abs(S_all) >= abs(S_obs) - 1e-12))` (384).
  Синтетика подтверждает минимум `p=2/1024=0.001953125` (юнит `synthetic p_global min`).

### 2.3 Убывание

`d_vals = [d for d in DGRID if med_abs[d] > 0]`; `_spearman_exact_p(...) if len(d_vals) >= 5 else (0.0, 1.0)` (496–498);
точный двусторонний p перебором `permutations(range(n))` (362–366), `p_min = 2/720` подтверждён юнитом.
**Расхождение:** ТЗ §5 требует «по ВСЕМ 6 `d`», код при `med_abs[d]==0` **молча** переходит на 5 точек
(120 перестановок, `p_min = 0.0167`) или вообще на `(0.0, 1.0)`. См. CODE-MINOR-1.

### 2.4 Вердикт

`n_req = max(4, math.ceil(2 / 3 * n_t))` (558) — `≥ max(4, ceil(2/3·|tested|))` ✔.
`all_pos/all_neg` (561–562), `decay_ok = (rho < 0 and p_decay < ALPHA)` (563),
`floor_min = min(K_FLOOR * med_abs[d] …)` (564) = `0.1·min_d median|inf|(d)` — множество **все 6 d**
(с оговоркой `if med_abs[d] > 0`, см. CODE-MINOR-1). YES/YES_NEG/NO/UNDETERMINED — ветки (566–575)
дословно повторяют §5, включая «NO: все |r_d| < 0.1 **по |tested|**» и «порог по данным прогона».
`UNDETERMINED` публикует причины (576–595).

### 2.5 MC `mde_global` (§5)

- Структура: `main_units` из пула (`units_main`), `docs_list = list(MAIN_DOCS)` (548–549) ⇒ 10 доков/1024 шаблона ✔.
- `Δ = δ + ε`, `ε ~ N(0, sd_d[unit.d])` (422–423); стандартизация `(δ+ε)/m_d[d]` (424–425) ✔ (NEW-MINOR-1 R4).
- Один поток `rng(seed_mc)` (402) ✔; независимость `(doc,d)` ✔.
- **Расхождение (CODE-MAJOR-3):** `sd_pooled = float(np.mean([sd_d[d] for _, d in main_units]))` (403)
  — это **среднее per-d sd по 29 клеткам main** (включая `d∈{1,2}`), а не «pooled `sd(Δ)` по
  `d ∈ {4,8,16,32}` (9 клеток)» (§5, «одно определение»). Замер: при `sd_d` реального профиля
  оценки расходятся в ~1.7×, а `delta = k*0.01*sd_pooled` (419) масштабирует **всю** сетку ⇒
  публикуемый `mde_global` (и `mde_global_sd_pooled`, 551) — не та величина, что заморожена в ТЗ.
  Правильное `sd_pooled` (9 клеток) в `analyze` **вычислено** (533–534), но в сетку не передано —
  используется только как fallback для `d∈{1,2}` (546–547).

---

## 3. Гейты и артефакты (§6, §7)

| гейт | код | вердикт |
|---|---|---|
| G1 identity | 2-й forward того же входа + битовый assert: `if identity_dev != 0.0: raise RuntimeError(...)` (231–234) | реализован; число `identity_dev` **не публикуется** (только `G1_identity: True`, 736) |
| G3 determinism | тот же повторный forward (§6 NEW-MINOR-11) (229–231) | реализован |
| G2 geometry | `assert jp != tok` (258), `assert bucket(...) == b` (259), `assert jp2 not in cm` (277); in-place без изменения длины (261–263, 268–271) | реализован; **нет assert на длину/позиции** (структурно сохраняются) |
| G4 balance | `g4_balance_desc` — медианы `cnt_t`, mean `resid` по рукам (500–511), в `gates` = `"descriptor"` | реализован как дескриптор ✔ |
| G5 resolution | `"G5_resolution": (mde_global is not None and mde_global <= min(...))` (739–741) | реализован; см. CODE-MINOR-4 |
| G6 decay | `g6_ok = med_abs[1] >= 3.0 * med_abs[32]` (601) → `verdict = "INSTRUMENT_DEFECT"` (603–606); ранний abort в пилоте (703–709) | реализован; **число отношения не публикуется**, только bool (742) |
| G7 provenance | штампы `tz_sha256/tz_mtime/git_head/git_dirty` **до** `make_model` (647–657, модель — 667); финальная сверка (745–748) | реализован |
| G8 order | `load_pool` (sha внутри) (659); документы берутся индексами 6…15 ⇒ порядок JSON | реализован; `G8_order: True` захардкожен (743) |

Артефакты:
- `dump_json_atomic(...)` — **вызов сломан** (см. CODE-MAJOR-1): 761, 766, 771 (`s11_v3_influence.py`)
  и 191 (`s11_v3_reanalyze.py`).
- claim-поля: `machine`, `machine_subrevision`, `seed`, `seed_mc`, `limits`, `p_global`, `S_obs`,
  `median_delta_all`, `med_abs_inf`, `per_d` (r_d/wilcoxon/mde_80), `rho_decay`, `p_decay`,
  `n_tested`, `n_pair`, `gates`, `start`, `cnt_drift`, `wall_per_forward` — есть.
  **Нет**: `rule` (ТЗ §7.3 + AGENTS п.10), `t_grid`, `d_grid`, `median|inf|` по рукам high/low
  (§7.3 NEW-MINOR-7 R3), md5 лога (§7.6, §6-G7 «частичный md5 … в claim»), числовых `gates`
  (`identity_dev`, отношение G6), `claim.reanalyze_match` (§7.7). См. CODE-MINOR-2.
- profiles (766–769) содержат все измерения с `inf_main/inf_idrem/inf_n2/inf_n3/inf_bag/kl_*/ce0/
  resid/cnt_t/bucket/w/флаги` — соответствует §7.1.
- trackio (675–683): имя `expS11_v3_influence_{pilot|main}_r3` ✔; config —
  `started_at/revision/script_sha(16)/seed/device/model/pool_sha256/mode/log`;
  **`md5` лога отсутствует** (§7.6); этапы `data` → `doc{doc_id}` → `analysis`
  (ТЗ ждёт `data`/`pilot|main`/`analysis`); `finally`-путь crash — 864–873 ✔.

---

## 4. Реанализ (`s11_v3_reanalyze.py`)

- Disk-only: `json.load(profiles)` + `recompute()` без torch — да (128–146).
- **Round-trip проверен ревьюером** (синтетический профиль, 120 измерений): `p_global`, `S_obs`,
  `median_delta_all`, `rho_decay`, `p_decay`, `verdict`, `g6_decay_ok`, `n_templates`, все
  `med_abs[d]`, `r_d`, `wilcoxon_p_desc` — **совпали битово** (`==`). Логика пересчёта идентична
  `analyze()` (независимая реализация медианы `_median`, 156–161).
- Независимая пересверка `tz_sha256` о диск — есть (135–140); md5 лога — есть (142–145).
- **Запустить его сейчас нельзя**: `dump_json_atomic(f"{repo}/results/S11/s11_v3_reanalyze.json",
  out, allow_nan=False)` (191) → `TypeError` (CODE-MAJOR-1).
- Не сверяет: `g6_decay_ok` отдельным чеком (влияет только через `verdict`), `tested`/`n_tested`,
  `n_templates`; «битовое» сравнение float'ов фактически `abs_tol=1e-9` (152), а не `==`
  (CODE-MINOR-5). `claim.reanalyze_match` в claim не пишется (§7.7).
- Независимость сомнительна в одном месте: `recompute` импортирует из `s11_v3_influence`
  `_exact_wilcoxon`, `_spearman_exact_p`, `global_sign_perm_test`, `coef_mde` (22–25) — то есть
  тестовая статистика не переписана независимо, переписан только пайплайн агрегации.
  Для битового совпадения это плюс, для независимости — минус (CODE-NOTE-1).

---

## 5. Юниты: покрытие и дыры

Покрыто и **реально прогнано** (47 проверок, 0 FAIL):
`bucket/cnt_t/resid` (включая границу окна), `pick_substitute` (детерминизм, класс бакета, `C_t`,
`no_bucket_substitute`, B1-кандидаты), `pick_swap_k` вправо/влево, `pick_n2 ∉ C_t`, `bag_ce`
(вырожденный/ненулевой), `_exact_wilcoxon` (n=3,4,8, все нули, связки), `global_sign_perm_test`
(2/3 дока, 1 док, стандартизация), `_spearman_exact_p` (ρ=−1, `p=2/720`; немонотонный),
`coef_mde` для n=3…7, MC-воспроизводимость, синтетические YES / UNDETERMINED (смешанные знаки) / NO,
пилот-вердикт + `mde_global`.

Негативные тесты гейтов: **G1 (отравленный N0) ✔, G2 (чужой бакет) ✔, G6 (без убывания) ✔,
G8 (плохой sha) ✔.**

**Дыры (по ТЗ §6 «негативный тест для каждого»):**
1. **G5** — нет негатива (mde_global > floor → должна быть `UNDETERMINED`, не STOP). Ветка
   `NO` тестируется только с *подставленным* `mde_global=0.0001`.
2. **G7** — нет негатива (правка ТЗ между штампом и claim → `SYSTEM_ERROR` + артефакт).
3. **G8-порядок** — негатив только по sha; перемешанный порядок документов не тестируется
   (структурно невозможно из-за индексов, но теста нет).
4. **G2-длина/позиции** — нет негатива; периодический per-`t` гейт (`t+1 >= T` → `SystemExit`, 692–694)
   не тестируется вовсе (само-аудит §2: «тривиальная ветка, проверена кодом»).
5. **MC-guard `sd_pooled == 0` → `(0.0, 0.0, [])`** (404–405) — само-аудит §2 утверждает, что он
   «покрыт синтетикой NO», но синтетический NO в юнитах идёт по main-ветке (`is_pilot=False`) и MC
   **не вызывает** — guard не исполнялся ни разу.
6. **Ни один тест не пишет claim** (`dump_json_atomic`) — именно поэтому CODE-MAJOR-1 не был виден;
   само-аудит §4 («дамп — `dump_json_atomic(allow_nan=False)`») — утверждение о несуществующем API.
7. Нет теста `wall_per_forward`/бюджетного учёта (CODE-MAJOR-2), нет теста `reanalyze`
   (round-trip claim↔профили), нет теста передачи `mde_global` пилот→main.

---

## 6. Находки

### CODE-MAJOR (блокируют P3/P4)

**CODE-MAJOR-1 — запись артефактов сломана во всех 4 местах (несуществующий kwarg + перепутанные
позиционные аргументы).** Реальная сигнатура: `def dump_json_atomic(obj, path, indent=1)`
(`tools/artifact_io.py:15`; `allow_nan=False` зашит внутри, строка 21). Код:

```python
# s11_v3_influence.py:761
        dump_json_atomic(claim_path, claim, allow_nan=False)
# s11_v3_influence.py:766
        dump_json_atomic(prof_path, {"measurements": meas_all, "docs": docs,
# s11_v3_influence.py:771
        dump_json_atomic(claim_path, result, allow_nan=False)
# s11_v3_reanalyze.py:191
    dump_json_atomic(f"{repo}/results/S11/s11_v3_reanalyze.json", out, allow_nan=False)
```

Воспроизведено: `TypeError: dump_json_atomic() got an unexpected keyword argument 'allow_nan'`
(и, если убрать kwarg, — `TypeError: expected str, bytes or os.PathLike object, not dict`, т.к.
`obj`/`path` переставлены). Итог: **пилот падает после ~25 мин счёта, main — после ~1 ч, без claim,
без profiles, без маркера `S11_V3_*_DONE`**; `reanalyze` не запускается вообще. ТЗ §7.2 требует
ровно обратный порядок аргументов — это не «стиль», а гарантированный краш.

**CODE-MAJOR-2 — `wall_per_forward` завышен в 3.9× (делитель 20 вместо 78) ⇒ замороженное
стоп-правило §8/§9 срабатывает детерминированно.**

```python
# s11_v3_influence.py:697
        walls.append((time.time() - m0) / max(1, sum(1 for _ in DGRID) * 3 + 2))
```

`sum(1 for _ in DGRID)*3 + 2 = 20`; фактически форвардов на документ = `3 t × (1 ce0 + 1 N0 + 6 d ×
4 руки) = 3 × 26 = 78` (что подтверждает и бюджет ТЗ §9: `312 = 4×3×26` для пилота). Публикуемая
ставка = факт × 3.9 ⇒ при зондовых 3.5–6.6 с/форвард в claim попадёт 13–26 с/форвард, проекция P4
= `780 × 13…26` = 2.8–5.6 ч ≫ 60 мин, т.е. правило §8 («> 60 мин → отключить N3+IDREM, 780→420»)
сработает **всегда**, хотя ТЗ прямо требует обратного («стоп-правило не должно детерминированно
срабатывать до факта пилота»). Дополнительно эта же величина — вход правила §9 «ставка > 4.6 с ⇒ 420».

**CODE-MAJOR-3 — в MC `sd_pooled` считается не по замороженному определению.**

```python
# s11_v3_influence.py:403 (в mc_mde_global)
    sd_pooled = float(np.mean([sd_d[d] for _, d in main_units]))
```

ТЗ §5: «`sd_pooled` — **одно определение**: pooled `sd(Δ)` по `d ∈ {4,8,16,32}` (9 клеток);
используется для сетки и для `d ∈ {1,2}`». Здесь: среднее per-d sd по всем 29 клеткам main
(доли `n_pair(d)`), т.е. (а) не pooled sd дельт, (б) включает `d∈{1,2}`. Замер на репрезентативном
наборе: `1.148` против `0.675` (≈1.7×) ⇒ шаг сетки `k*0.01*sd_pooled` (419) и весь `mde_global`
смещены; `out["pilot"]["mde_global_sd_pooled"]` (551) публикует эту величину **под именем
`sd_pooled`**. Правильная величина посчитана в `analyze` (533–534) и до сетки не доходит.
`mde_global` — вход вердикта (NO-ветка 572–574, G5 739–741, limits[9]).

**CODE-MAJOR-4 — при провале G1/G2/G3/G8/per-`t`/G6-в-пилоте артефакт не пишется, код возврата ≠ 0,
маркера нет.** ТЗ §6: «Любой `INSTRUMENT_DEFECT`/`SYSTEM_ERROR` → **артефакт** (claim с `verdict`,
`reason`, `gates`), завершение **кодом 0** с маркером». В коде:

```python
# s11_v3_influence.py:234  (G1/G3)
            raise RuntimeError(f"G1/G3: identity_dev={identity_dev!r} != 0 ...")
# s11_v3_influence.py:694  (per-t гейт, ТЗ §1 «нарушение → SYSTEM_ERROR»)
                raise SystemExit(f"SYSTEM_ERROR: per-t гейт нарушен (doc{doc_id}, t={t}, T={T})")
# s11_v3_influence.py:708-709  (G6-ранний abort пилота, ТЗ §8 → INSTRUMENT_DEFECT)
            dump_early_stop(tkio, t_start, "G6_early_abort_pilot")
            raise SystemExit(2)
```

`dump_early_stop` завершает только trackio (798–802); claim/`INSTRUMENT_DEFECT` не создаются,
`main()` ре-райзит `SystemExit` (856–858) ⇒ код 2/1, маркер `S11_V3_*_DONE` не печатается.
Единственные ветки, дающие артефакт, — G6 на основном (через `analyze`) и G7 (750–752).
Это ровно те гейты, ради которых писался fail-closed.

### CODE-MINOR

**CODE-MINOR-1 — незащищённое деление на `median|inf|(d)=0` + молчаливая подмена 6→5 точек убывания.**

```python
# s11_v3_influence.py:375
    vals = [u[2] / u[3] for u in units]
# s11_v3_influence.py:496-498
    d_vals = [d for d in DGRID if med_abs[d] > 0]
    rho, p_decay = (_spearman_exact_p(...) if len(d_vals) >= 5 else (0.0, 1.0))
```
Воспроизведено: при `med_abs(d)=0` для `d` с парой → `ZeroDivisionError` (краш без артефакта);
при `med_abs(d)=0` для `d` без пары → убывание считается по 5 точкам (`p_min = 2/120`, не 2/720)
или отключается `(0.0,1.0)`. ТЗ §5: «по ВСЕМ 6 `d`» ⇒ нужен assert `len(d_vals)==6`. Та же
нестрогость в `floor_min` (564): `d` с нулём выпадает из `min_d`.

**CODE-MINOR-2 — claim не самообъясняющий и неполон по §7.3.** `rule` (фактические пороги) в claim
отсутствует — проверено: строка `result["machine"]`/`machine_subrevision` (718–719) есть, `rule`
нет нигде (grep: только `"rule satisfied"` в `verdict_reason`, 595). Также нет `t_grid`/`d_grid`
(есть только в profiles, 767), `median|inf|` по рукам high/low (§7.3 NEW-MINOR-7 R3), чисел в
`gates` (738–744 — только bool/строки), md5 лога (§7.6 и §6-G7 «частичный md5 … в claim»),
`claim.reanalyze_match` (§7.7).

**CODE-MINOR-3 — `main` без `--mde_global` не падает fail-closed.**
```python
# s11_v3_influence.py:712-714
    mde_global = None
    if args.mode == "main" and args.mde_global is not None:
        mde_global = args.mde_global
```
Драйвер не читает пилот-claim сам и не требует аргумент: прогон main пойдёт с `mde_global=None`,
`NO` станет недостижим, `gates.G5_resolution = None` (739–741), а claim всё равно опубликуется
с вердиктом. Должно быть `SystemExit` при `mode == "main" and args.mde_global is None`.

**CODE-MINOR-4 — `gates` без чисел.** ТЗ §7.3: «`gates` (**числа**)». В claim: `"G1_identity": True`
(736), `"G6_decay": bool(g6_ok)` (742), `"G8_order": True` (743), `"G4_balance": "descriptor"`.
`identity_dev` (факт — 0.0, 232) и отношение `med_abs[1]/med_abs[32]` (ТЗ §6 G6: «числом»)
не публикуются, хотя оба посчитаны.

**CODE-MINOR-5 — реанализ не сверяет часть опубликованных величин и не пишет `reanalyze_match`
в claim.** В `checks` (149–176) нет `g6_decay_ok`, `tested`/`n_tested`, `n_templates`;
`claim.reanalyze_match` (§7.7) не устанавливается — флаг живёт только в артефакте реанализа (180).

**CODE-MINOR-6 — мёртвый код/параметры (AGENTS п.9; само-аудит §9 утверждает обратное).**
`md5_file` (90–97) в `s11_v3_influence.py` не вызывается ни разу; `T_main` (663) не используется;
`analyze(..., log=print, ...)` (441) — `log` в теле не вызывается ни разу (передаётся 704/715);
`forward_ce_kl(model, torch, ...)` (198) — параметр `torch` мёртв (внутри `import torch as _torch`,
201); в `main()` переменная `status` (852/855/858/860) вычисляется и не используется; в
`s11_v3_reanalyze.py:20-25` импорты `TGRID`, `POOL_SHA` не используются.

**CODE-MINOR-7 — `noop_swap` публикует выдуманное измерение.** `cell["inf_n3"] = 0.0` (285): обмена
не было, значит `inf_n3` не измерен. В profiles попадёт честный 0.0, неотличимый от измеренного
нуля (ТЗ §2 требует «публикуется» флаг; значение должно быть `None`/NaN или отсутствовать).

**CODE-MINOR-8 — `mde_global = 0.0` при нулевой дисперсии — выдуманное разрешение.**
```python
# s11_v3_influence.py:404-405
    if sd_pooled == 0.0:  # нулевая дисперсия => бесконечное разрешение
        return 0.0, 0.0, []
```
`0.0` затем проходит `mde_global <= floor_min` (573) ⇒ вердикт `NO` без измерения разрешения.
ТЗ такой ветки не содержит; корректно — `None` + причина (и это ломает `± шаг сетки`-публикацию).

**CODE-MINOR-9 — N2 использует rng с солью, а не «тот же рецепт».**
`rng = _rng_for(doc_id, j, salt="|n2")` (161) — ТЗ §2: «`j'` — случайный id словаря (**rng тот же
рецепт**)». Поток меняется (`crc32(f"{doc}|{j}|n2")`), т.е. N2 не воспроизводится по формуле §2
(дескриптор — да, воспроизводим по коду, но не по ТЗ).

**CODE-MINOR-10 — `LIMITS` не дословны.** §11 требует «копируется в claim дословно». Проверено
программно: `limits[1]` `≥` → `>=`, `limits[7]` `≤` → `<=` (семантика та же, буква — нет);
остальные 7 совпали посимвольно.

**CODE-MINOR-11 — trackio-config без `md5` лога и с иными именами этапов.** §7.6 требует config:
`started_at, revision, script_sha, seed, device, model, pool_sha256, md5` — `md5` нет (675–681);
этапы §7.6 `data`, `pilot`/`main`, `analysis` — код пишет `data`, `doc{doc_id}`, `analysis`
(682, 699, 711).

**CODE-MINOR-12 — MC стоит ~7 мин и не влезает в бюджет P3 «≤ 25 мин» при ставке 4.8 с/форвард.**
Замер: `mc_mde_global(..., B=20)` по полной сетке 300 = 0.44 с ⇒ при `B=20000` ≈ **7.3 мин**
(300×20000 итераций питон-цикла, 418–432; векторизация по `B` не сделана). 312 форвардов × 4.8 с
= 25 мин ⇒ пилот рискует выйти за бюджет только из-за MC. Также нет раннего выхода из сетки
(при монотонной мощности можно не считать k выше первого успеха, но `mde` требует «первый ≥0.80»
⇒ можно break после 2 подтверждений).

### CODE-NOTE

- **CODE-NOTE-1.** Реанализ импортирует статистику из проверяемого модуля (`_exact_wilcoxon`,
  `_spearman_exact_p`, `global_sign_perm_test`, `coef_mde`, 22–25) — битовое совпадение обеспечено
  конструктивно, «независимость» относится только к агрегации. Для §7.7 приемлемо, но ценность
  как независимой проверки теста ниже, чем кажется.
- **CODE-NOTE-2.** G1 реализован как повторный forward **того же** входа, без сборки N0-входа
  (`j' = ids[j]`) — семантически эквивалентно (вход битово тот же), но «лишний cast в сборке
  входа» (негативный тест из §6) этой реализации не грозит, т.е. негативный тест проверяет
  детерминизм forward, а не сборку входа.
- **CODE-NOTE-3.** `300`, `0.01`, `0.80`, `2/3` — литералы в телах (`418/419/435/558`), хотя это
  замороженные §5 величины; при r4 их придётся искать грепом.
- **CODE-NOTE-4.** Дублирование формулы `resid` в `s11_pool_structure.py:55-57` и
  `s11_v3_influence.py:115-123` — два независимых источника одного числа (риск дрейфа при r4).
  Плюс `compute_structure` повторно токенизирует 10 документов на старте (663) и `T_per_doc`
  делает это ещё раз (731).
- **CODE-NOTE-5.** `G8_order: True` (743) и `"G1_identity": True` (736) — захардкоженные `True`
  «по построению»; для G8 порядок действительно гарантирован индексами, для G1 — тем, что assert
  выше; но claim не отличает «проверено» от «объявлено».
- **CODE-NOTE-6.** `mde_80` молча становится `None`, если `n_pair(d) ∉ COEF_FROZEN` (479–481) —
  для n=8…10 (недостижимо при `assert per_d_main == NPAIR_MAIN`) тишина вместо assert.
- **CODE-NOTE-7.** Лог-файл: `logs/S11/s11_v3_{mode}_{model}_{dtype}.log` (833) против §7.5
  `s11_v3_{pilot,main}.log` — glob в реанализе (`s11_v3_main_*.log`, 143) согласован, но имя
  в ТЗ другое.

---

## 7. Само-аудит автора: проверка по существу

| пункт | заявлено | факт |
|---|---|---|
| 1 одинаковая статистика | общий `ce0`, один base-forward | **верно** (229, 248) |
| 2 ветки/guard'ы | «guard `sd_pooled == 0` покрыт синтетикой NO» | **неверно**: синтетический NO идёт по `is_pilot=False`, MC не вызывается (юниты 220–240); guard 404 не исполнялся |
| 2 per-`t` гейт | «проверена кодом» | ветка не тестировалась (только чтение) |
| 3 каскад фиксов | три потребителя `sd_pooled` | потребители обновлены, но **сетка MC** использует своё определение (CODE-MAJOR-3) |
| 4 json/NaN | «дамп — `dump_json_atomic(allow_nan=False)`» | **API не существует** (CODE-MAJOR-1) ⇒ пункт не проверялся исполнением; «смоук: `json.dumps` ок» — не тот путь |
| 5 долгие прогоны | `setsid nohup ./run_one.sh`, watchdog | верно как процедура; в коде бюджет/ставка сломаны (CODE-MAJOR-2) |
| 6 калибровки первыми | N0 до рук, G6 в пилоте | **верно** (229–234, 703–709), но при провале нет артефакта (CODE-MAJOR-4) |
| 7 константы | совпадают с ТЗ | **верно** (таблица §1 выше) |
| 8 ревью файлом | R1–R4 на диске | вне зоны этого ревью; в `docs/dynamic/` файлы есть |
| 9 мелочи | «вычищено: dead-код, мёртвые параметры» | **неверно**: `md5_file`, `T_main`, `analyze(log=)`, `forward_ce_kl(torch)`, `status` (CODE-MINOR-6) |
| 10 машина/вердикт | machine_subrevision в claim, disk-only реанализ | **верно** (718–719); `rule`-поля нет (CODE-MINOR-2); реанализ не запускается (CODE-MAJOR-1) |
| смоук | «1 док × 1 t × 2 d: 8 форвардов, 28.5 с … JSON-сериализация ок» | сериализация проверена `json.dumps`, а **не** `dump_json_atomic` — путь записи артефакта остался непроверенным |

---

## 8. Итог

Позитив: замороженные константы воспроизведены точно; ЕДИНАЯ формула бакетов/замены, стандартизованный
`S`, 2^10 документо-уровневые шаблоны, точный permutation-тест убывания, относительный FLOOR,
ветки YES/YES_NEG/NO/UNDETERMINED и G6-override реализованы дословно по §5/§6; юниты и негативные
тесты G1/G2/G6/G8 зелёные; `recompute()` реакнализа даёт битовое совпадение с `analyze()` (проверено
ревьюером на синтетическом профиле); TZ-штампы G7 снимаются до загрузки модели.

Блокирует: **CODE-MAJOR-1** (нет ни одного артефакта: 4 сломанных вызова `dump_json_atomic`),
**CODE-MAJOR-2** (`wall_per_forward` ×3.9 ⇒ детерминированное срабатывание стоп-правила §8/§9),
**CODE-MAJOR-3** (MC-сетка на незамороженном `sd_pooled`), **CODE-MAJOR-4** (провалы гейтов дают
краш без claim/маркера против §6).

Минимальный объём до повторного ревью C2: MAJOR-1…4 + MINOR-1, 2, 3, 4, 6 (нужны для того, чтобы
артефакт P4 проходил проверку по §6/§7 и чтобы claim был самообъясняющим по AGENTS п.10).
MINOR-5, 7…12 и NOTE — можно в том же коммите, но они не блокируют P3.

**Соответствие «код реализует замороженное ТЗ»:** статистика — да (кроме MC-сетки, MAJOR-3);
артефакты/провалы гейтов — нет (§6, §7 — MAJOR-1/4); бюджет/стоп-правила — нет (§8, §9 — MAJOR-2).

VERDICT: REVISE

S11_V3_CODE_REVIEW_DONE
