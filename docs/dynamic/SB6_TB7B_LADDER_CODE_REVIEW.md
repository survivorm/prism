# Внешнее ревью СКРИПТА exp125 TB7b лестницы (машина r2, pre-launch, 08.12)

Ревьюер: внешний subagent (prism-reviewer), pre-launch, только код (прогон не выполнялся).
Объект: `experiments/e16/sb6_tb7b_ladder.py` (r2, диск == коммит a540b28, дерево чистое — проверено) + спека `SB6_TB7B_OFFLINE_LADDER.md` (r2.3) + пилот `exp124_sb6_tb7b_pilot_r1.json`. Метод: read-сверки + выполнение фрагментов на синтетике (все < 90 с), + численная сверка с артефактами exp123/manifest.

## K1 (ранние краши) — OK

- Стор (mmap-загрузка, 1.0 с): `h_F (30748,1024) fp32`, `h_Q (30748,1024) fp32`, `E_F (248320,1024) fp32`, `T_d` — python-list из 512 int, плюс `rows`/`z_F_rows`/`doc_sha` (не используются скриптом). `E = st["E_F"].float()` — no-op (уже fp32).
- `T_d` == `lens` из `/data/e16s_sb2/sb2_store_b4_manifest.json` (совпадение по всем 512); `rows = T_d − 2`, `sum(rows) = 30748 = N_FULL` (assert сработает только при повреждении); `n_docs = 512`.
- Пилот: `pilot["floor_head"]["value"] = 1.6032681521560566e-06` — ключ на месте, значение = заявленное 1.603e-06.
- `hF[sl].float().contiguous()` на mmap-слайсе — проверено (slicing (4,1024) fp32).
- Гейт 5.2 исполняется до узлов: `E[:8]` — 2D-слайс, `fake_quant_noguard`/`fake_quant` — оба проверены фрагментом (см. K4b).
- r1-краш был на build(randd4) т.е. load + 5.2 на живой машине уже проходили (лог `exp125_tb7b_ladder_r1_crash.log` есть).
- Единственная ранняя ЛОГИЧЕСКАЯ (не краш) проблема — определение mean в гейте 5.1; это K4(a), не K1.

## K2 (ветки build_node) — OK

- **(a) rtn4/rtn2:** `fake_quant` (e16s_sb2_extract.py:165-176) — `assert bits >= 2` (строка 167) срабатывает только при bits≤1; для b=4/2 — проходит. Тело совпадает со скриптом `fake_quant_noguard` (qmax, clamp_min(1e-12)/qmax, round/clamp) — read-сверка.
- **(b) gptq4/gptq2:** `def _quantize_gptq(W, X, bits, group, damp_frac, device)` (exp39b_ptq_perturbation.py:355) совпадает с вызовом `_quantize_gptq(E, hF.float(), 4|2, 128, 0.01, "cpu")`. Выполнено на синтетике (V=512, D=1024, n=128): выход [512,1024] fp32; b=2 даёт АСИММЕТРИЧНЫЕ уровни (row 0: −3.245…+3.462, 32 distinct за 8 групп) — не тернарник, как заявлено в докстринге/спеке. Внутренние `W.clone()` + `Wp` (+2×1.0 ГБ транзиентно) учтены в K8.
- **(c) randd:** NODES = [rtn4, rtn2, gptq4, gptq2, randd4, randd2, permd, terth2] — `drift_rtn[4]/[2]` заполняются на узлах 0/1 (строка 285, цикл), randd4/randd2 — узлы 4/5 → доступность гарантирована порядком. `achieved = ((cand−E).norm()/E.norm()).item()` — 0-dim tensor → python float (проверено: `type=achieved: float`; r1-дефект `float(...).item()` устранён). `abs(achieved − drift_rtn[b])` — float−float, не падает. `del delta` после `E_p = cand`: `cand = E + delta*float(a)` — новый тензор, не alias delta → E_p живёт корректно. Конвергенция: на синтетике 1 итерация, |Δ| ≤ 7e-9; `node_stats`-drift == achieved с точностью 4–7e-9 < 1e-6 (та же формула, `.abs()` не меняет norm — квадраты знако-инвариантны, один порядок редукции).
- **(d) permd/terth2:** permd — батчи 8192×1024 int32 (32 МБ) + `E[rows, pidx]` (32 МБ) — пик ~100 МБ; биекция подтверждена: ручная реконструкция (argsort iid-цифр → per-row перестановка; scatter заполняет каждую строку ровно один раз) воспроизводит `build_permd` на 8 строках с `torch.equal`; `max|permd − rtn4| = 5.77e-1 > 0` на синтетике. terth2 — точность: на 64 случайных группах (2048×1024) `worst ‖E−E'‖²_mine / ‖·‖²_brute(2001 точек сетки t) = 1.0000` — точный минимум по вершинам дуг подтверждён; память — см. K8.

## K3 (проход узла) — OK

- Чанки: `hi = min(n_pos, done+CH)`; 30748/192 = 160.14 → 160 полных чанков (30720) + последний 28 поз (30748−30720) ✓.
- `readout_logits(H, W, bias=None)` (e16s_sb1.py:260) — сигнатура совпадает; внутренний CH=64 (e16s_sb1.py:71) → 192 = 3 подчанка + cat — корректно.
- `logpf = softmax(zF.double(), -1).clamp_min(1e-30).log()` ✓. Идентичность: на синтетике `max|KL(F‖F)| = 0.0` ровно (два детерминированных softmax bit-identical, clamp — no-op) ≤ 1e-20 ✓ (пилот: 0.0).
- G-a/G-экв только при `ni==0 and done==0` — первый чанк первого узла (64 поз) ✓. G-экв: `kl_shared` и `field_metrics` — идентичные fp64-определения (read-сверка: `pe.log().masked_fill(~m,0) − pf.clamp_min(1e-30).log()` с обеих сторон); `kl_pos` — list из 64, `np.asarray` → [64] ✓ (пилот: 0.0).
- `lr[nm][sl] = ((z−zF).pow(2).mean(1)).sqrt().cpu().numpy()` — форма [len(sl)] совпадает со слайсом ✓ (стр. 326).
- `ag[nm][sl] = (…==aF).mean()` — скаляр в numpy-слайс = broadcast, проверено выполнением ✓ (стр. 327).
- `jsd(z,z) = 0.0` на синтетике ✓; маска нулей в `_kl` корректна (при a=0 — слагаемое 0, при b=0, a>0 — +inf → пойман гейтом 5.4; softmax fp64 > 0 фактически).

## K4 (гейты) — BUG (п.а) + OK остальные

- **(a) 5.1 — BUG (FATAL).** Стр. 347: `d_51 = abs(float(kl["rtn4"].mean()) − GATE51_TARGET)` — **mean по ВСЕМ 30748 позициям** (per-pos). Целевое 0.04557 — **eq-doc** (среднее по 512 докум, НЕвзвешенное):
  - код exp123 (sb6_damage_split.py): `D = {"head": per_doc(kl_qe), …}` (массив по докум, стр. 157-158), затем `res[key] = {"mean_nat_per_pos": float(D[key].mean()), …}` (стр. 244) — `.mean()` по 512 элементам; имя поля — misnomer;
  - численно по артефакту `exp123_sb6_damage_split_r2.json`: eq_doc(per_doc_means.head) = 0.0455714727 → совпадает с артефактным 0.04557146859202159 до 4.1e-9 (остаток — округление per_doc_means до 6 знаков); per_pos (взвешенное по per_doc_n_pos) = 0.0453689645 → расходится на **2.03e-4**;
  - последствия: правильный прогон даст d_51 ≈ 2.03e-4 ≫ допуск 3×floor_head = 4.809e-06 (≈42×) → гейт 5.1 **систематически фейлит** → LADDER_NOT_VERIFIED, артефакт НЕ пишется, ~3.5 ч CPU = ноль.
  - Фикс (1 строка): сравнивать eq-doc с eq-doc-целевым: `d_51 = abs(float(per_doc(kl["rtn4"]).mean()) − GATE51_TARGET)` (per_doc вычислить до гейта, либо перенести гейт 5.1 после bootstrap-секции, где уже есть `pd_kl`). Альтернатива (пересчитать target в per-pos из артефакта) — уродливая (per_pos из per_doc_means только с точностью ~5e-7) — не рекомендуется.
- **(b) 5.2 — OK (exec).** `fake_quant_noguard(E[:8],1,128)`: qmax=0 → scale=inf → 0·inf → `torch.isnan().any() = True` (проверено); `fake_quant(E[:8],1,128)` → `AssertionError` (проверено) → `g52_nan and g52_guard` = True.
- **(c) 5.3 — OK.** `stats[nm]["drift"]` (node_stats: `(E_p−E).abs().norm()/E.norm()`) и `achieved` в build — одна величина с точностью 4–7e-9 на синтетике (см. K2c) ≤ 1e-6; сравнение в артефакте `abs(stats[nm]["drift"] − drift_rtn[int(nm[-1])])` — та же величина.
- **(d) 5.4 — OK (с MINOR-записью).** Финастность проверяется по ВСЕМ 4 метрикам × 8 узлов (kl/jsd/logit_rms/agree). E_p **не** проверяется на NaN — но билдеры доказуемо NaN-free на конечном E: fake_quant (scale ≥ 1e-12/qmax > 0), GPTQ (clamp(min=1e-12) на scale и d, H положительно-определён + damp, dead-столбцы обнулены), randd (normal×конечное), permd (fake_quant), terth2 (sort/cumsum конечных). E конечен (стор fp32, пилот отработал). MINOR: защита «на всякий случай» отсутствует.
- **(e) permd selfcheck — OK.** permd всегда достигается (фиксированный NODES, раннего return в цикле нет) → d_perm пересчитан до любой гейт-логики; d_perm=0.0 → gate_fail; nan-инициализация (стр. 243) не доживает до артефакта (при недостижимости: nan>0.0=False → чистый фейл; при краше — артефакта нет). `permd_selfcheck` — clone 4096×1024 = 16 МБ, живёт с узла 0 до 6 — допустимо.

## K5 (статистика) — OK

- **(a) per_doc:** `starts = concat([[0], cumsum(rows[:-1])])`, слайс `[starts[d], starts[d]+rows[d]]` — границы проверены на синтетике (coincide с ручными срезами) ✓; rows = T_d−2 совпадает с manifest rowmin=2 и per_doc_n_pos из exp123 (62,62,40,… = lens−2) ✓.
- **(b) bootstrap:** `idx = rng.integers(0, 512, size=(6000,512))` — iid с повторением = cluster-bootstrap по докум ✓; **один** idx для всех узлов (`boot = {nm: pd_kl[nm][idx].mean(1)}`) — paired ✓.
- **(c) ratio_stat:** `r_all = 1 − boot_a/boot_b` — boot_b = bootstrap-среднее пер-док KL(rtn(b)) ≥ 0 (KL ≥ 0 тождественно) и > 0 на деле (KL ~ 0.0456, не все доки нулевые) → деление на 0 невозможно (аргументом) ✓.
- **(d) b_equiv:** `4 + (x−D4)·(2−4)/(D2−D4)` — подстановкой: x=D4 → 4.0, x=D2 → 2.0 (вычислено точно) ✓; `D2 == D4` → db_ref = nan → json_safe → None (чисто) ✓.
- **(e) q3 delta_D_ci:** `(boot["rtn2"] − boot["gptq2"|"terth2"])` на ОБЩИХ индексах — paired ✓. MINOR: выбор пары (gptq2/terth2) определяется по данным (post-hoc), CI считается только по «победителю»; вердикт по битам — UNANSWERABLE (2 точки), δD публикуется как reference — приемлемо, зафиксировать в NOTES.

## K6 (артефакт) — OK

- **(a) json_safe** (sb6_tb6_channel_geometry.py:257-269): NaN/Inf → None, `dump_json_atomic` с allow_nan=False. Кандидаты NaN в out: `db_ref` (только при D2==D4), `d_perm` (nan — только при недостижимости permd; см. K4e), `ratio_q4` (деление на mean KL gptq4 > 0) — все покрываются json_safe ✓.
- **(b)** `write_artifact(obj, path, meta)` (sb6_track.py:92) — сигнатура совпадает; OUT relative → REPO-relative; G7-проверка: диск == коммит a540b28, дерево чистое → script_sha реконструируемый ✓.
- **(c) double-finish:** `Trackio.finish` имеет done-guard (`if self.done: return`), atexit-`_on_exit` тоже guarded. Пути: gate_fail (finish + return 2 → finally finish) — второй вызов погашен guard'ом; crash (finally finish + atexit) — то же; ok — finish один раз ✓.
- **(d)** «TB7B_LADDER_DONE» печатается (стр. 525) только в write-ветке, до `status="ok"`/`return 0` (стр. 526/529); gate_fail-ветка (return 2, стр. 433) и crash — без маркера ✓.

## K7 (соответствие спеке) — OK

- **(a)** NODES = ровно 8 узлов REDUCE по §7 r2.2: rtn4, rtn2, gptq4, gptq2, randd4, randd2, permd, terth2 ✓.
- **(b)** GATE51_TARGET = 0.04557 = exp123 head 0.04557146859 (округление до 5 знаков; CI [0.04476, 0.04642] = артефактное [0.04475690697, 0.04641656056]) — ЧИСЛО передано верно; смещение в ОПРЕДЕЛЕНИИ — это K4(a), не K7.
- **(c)** floor_head читается из пилот-файла (не хардкод): 1.6032681521560566e-06 ✓.
- **(d)** NBOOT=6000, BOOT_SEED=20261209, SEED=20261208 — спека §6 числа не фиксирует («тот же механизм, что в TB4»); механизм exp123: nboot=6000, seed=20261208 — согласовано; BOOT_SEED — отдельный RNG-поток (декларировано в docstring). OK (с записью).
- **(e)** `torch.set_num_threads(8)` (стр. 198) — «как в exp123 (машина, давшая 0.04557)» ✓.
- **(f)** LOGIT_RMS_DEF = «mean_pos ‖z_E'−z_fp‖_2/√V»: реализация `((z−zF).pow(2).mean(1)).sqrt()` (per-pos ‖·‖/√V) + `lr[nm].mean()` (mean по позициям) — совпадает ✓ (r2-фикс №2 на месте).

## K8 (память/производительность) — OK

Пиковый RSS по фазам (V=248320, D=1024, fp32, чанк 192; base python+torch+MKL(8) ≈ 1.0 ГБ):
- **pass-фаза**: E 1.0 + E_p 1.0 + zF 0.19 + z 0.19 + logpf fp64 0.38 + jsd-транзиент (p+q+m+tmp ≈ 1.5) ≈ **5.3–5.7 ГБ**
- **gptq-build**: W.clone 1.0 + Wp 1.0 + W1/Q1/Err1 0.4 + H/Hp/Hinv 0.01 + E 1.0 + base ≈ **4.5 ГБ**
- **terth2-build**: xabs 1.0 + xsig 1.0 (Полные [V,8,128]-тензоры — их нет в оценке из промпта!) + y/t_cand/y2 3×0.51 + per-k транзиент (zeros_like 0.51 + mask 0.13) + E 1.0 + base ≈ **6.6 ГБ** ← максимум
- **randd-build**: delta 1.0 + cand 1.0 + E 1.0 + base ≈ 4.0 ГБ
**Пик ≈ 6.6–7.0 ГБ < 8 ГБ ✓.** Машина: MemTotal 62 ГБ, MemAvailable сейчас 11.9 ГБ (llama-server + pi ≈ 7 ГБ) → гейт run_one.sh (avail ≥ 10 ГБ) проходит на старте; в пике остаётся ~5 ГБ + 44 ГБ reclaimable page cache — OOM-риска нет. Скорость: 2-прогона р1 + пилот подтверждают ~0.016 с/поз/узел (полный прогон 8 узлов ≈ 2.3–3.5 ч по pilot-оценке t_node_full 1063 с).

## K9 (регрессии r2) — OK

- **(a)** `achieved = ((cand−E).norm()/E.norm()).item()` (стр. 265): 0-dim tensor → `.item()` → python float (выполнено: type=float); `abs(achieved − drift_rtn[b])` (стр. 266-269) — не падает. r1-краш (`float(...).item()`) устранён.
- **(b)** logit_rms per-position: `lr[nm][sl]` — по позициям (стр. 326), `out_nodes[…]["logit_rms"] = float(lr[nm].mean())` — среднее по всем 30748 позициям = заявленная формула (r1-искажение «последний 28-человечный чанк перевешивался в 192 раза» устранён) ✓; определение в docstring/артефакте = реализация (K7f).

## ЗАМЕЧАНИЯ (FATAL / MAJOR / MINOR)

- **FATAL — K4(a)**, `sb6_tb7b_ladder.py:347` (гейт 5.1): per-pos mean сравнивается с eq-doc-целевым 0.04557 (определение exp123: `D[key].mean()` по 512 докум, sb6_damage_split.py:244; расхождение определений = 2.03e-4, доказано численно по артефакту). Систематическое смещение ≈ 42× допуска 4.81e-6 → правильный прогон всегда получит gate_fail и НЕ напишет артефакт. **Фикс (1 строка):** `d_51 = abs(float(per_doc(kl["rtn4"]).mean()) - GATE51_TARGET)` — вычислить per-doc до гейта или перенести гейт 5.1 после bootstrap-секции (там уже есть `pd_kl["rtn4"]`).
- **MINOR — K4(d)**: гейт 5.4 не проверяет E_p на NaN/Inf (только метрики). Приемлемо: все 5 билдеров доказуемо NaN-free на конечном E (см. K4d). Опционально: 1 строка `if not torch.isfinite(E_p).all(): gate_fail.append(...)` после node_stats.
- **MINOR — K5(e)**: CI в q3 выбирает пару (gptq2/terth2) post-hoc по данным; CI только по лучшему. Вердикт по битам UNANSWERABLE (2 точки), δD — reference; допустимо, но при публикации пометить выбор пары.
- **MINOR — K8**: оценка памяти в промпте/докстринге terth2 не включает xabs/xsig (2.0 ГБ полных тензоров); фактический пик ≈ 6.6–7.0 ГБ — всё равно < 8 ГБ, запуск не блокируется.

## NOTES

- Не проверено (бюджет/недоступно): живой прогон (запрещено), terth2/gptq на полном сторе (только синтетика; pилот уже подтвердил gptq-fit ≈ 69 с), threads exp123 (в meta артефакта не записаны; спека утверждает 8 — допущено по спеке), влияние 44 ГБ page cache на фактический RSS-пик.
- Цифра 0.04557 в спеке/скрипте — верная транскрипция exp123-ячейки, но поле артефакта `mean_nat_per_pos` — misnomer (это eq-doc); рекомендую автору при фиксе K4(a) добавить в артефакт явное поле `gate51_definition: "eq-doc mean of per-doc means (как exp123 cell)"`, чтобы следующий ревьюер не наступил.
- Пилот 512-префикс per-pos (0.043089) vs полный per-pos (0.045369) — эффект префикса (короткие/длинные доки), НЕ смещение определений; не влияет на вердикт K4(a) (bias 2.03e-4 ≫ floor 1.6e-6).
- Sums: 30748 = 160×192 + 28 ✓; 248320×1024×4B = 1.0 ГБ ✓; 192×248320×4B = 190 МБ ✓; 192×248320×8B = 380 МБ ✓.

## VERDICT: REVISE

1 FATAL (K4(a) — систематическое смещение гейта 5.1: определение mean не совпадает с определением целевого; прогон «доживёт» до конца, но гарантированно gate_fail без артефакта — смысл запуска утрачен). MAJOR нет. Запуск — только после фикса K4(a) (и желательно MINOR-пометок в артефакт).

TB7B_LADDER_CODE_REVIEW_DONE
