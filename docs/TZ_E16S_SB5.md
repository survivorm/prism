# TZ E16s SB5 (r4) — восстановление по ОБЪЕКТИВНОЙ метрике; наблюдаемая = инструмент

**Статус:** r4 (04.12). r1-вердикт внешнего ревью (`docs/dynamic/SB5_TZ_REVIEW_R1.md`,
`VERDICT: REVISE`, исполнитель `obleth/qwen3.8-flash-next:low`, маркер `REVIEW_R1_DONE`, sha — в
§12) — **опубликован и остаётся**. Ревью нашло 3 FATAL + 3 MAJOR (мои принципиальные ошибки),
закрыты ниже (метка [R1-Fxx]/[R1-Mxx]). Ревью-луп r2: R2 за r2-текстом.

## Двойное наблюдение оператора (ядро; без изменений)
- **N1.** Наблюдаемую (транспорт/карту) снимаем, манипулируем ею, приводим СПРАВОЧНОЙ; **отклик —
  только объективные/стандартные метрики** (KLD, PPL, top-1) к fp32-эталону, независимые от
  манипулируемой наблюдаемой. Победить — не в «своём» r2-соревновании.
- **N2.** Нулевые контроли **самого механизма** (случайные/вырожденные/не-туда) обязаны давать ноль.

## §0. Что переиспользуем (с исправленными фактами)
| Ресурс | Факт (проверен кодом) | Источник |
|---|---|---|
| модель/квант | Qwen3.5-0.8B fp32(F); Q=RTN sym b4 g128; **24 блока (0..23)**, hidden 1024, V=248320 | `config.json`, `sb2_extract.quantize_model_` |
| носитель послойно | `sb3a_layers.pt`: `h_F`,`h_Q` `[25,30748,1024]` **fp16** | `sb3a:269,323,345` |
| forward | `output_hidden_states`; `len(hs)==25`; `hs[0]=embed`; `core.layers[b]` ест **вход `hs[b]`**; `norm(hs[24])@lm_head`=логиты | `sb3a:139-190` |
| **карта hidden (абсолютная!)** | `hid_params`: `B=h_Qᵀ·h_F`, `W_in=solve_ridge(G,B,λ)`, **`pred=h_Q·W ≈ h_F`** (W абсолютная, НЕ +I) | `sb2_sweep:303-323` |
| **карта chord (дельта)** | `W+I` (`Δ̂=(G+λI)⁻¹(B−G)`) — ДРУГАЯ параметризация (сам-к-себе Gram B=G) | `sb3a:418,428` |
| held-out | `kfold(k=8)` по ДОКАМ, `hid_params` фитит `G_all−G_test`,`B_all−B_test` | `sb2_sweep:157-175,303-320` |
| `z_F_rows` — **НЕ отклик** [R1-F1] | `rows=unique(topk(z8,20).indices)` = **id токенов словаря** (union top-20, 2609/248320=1.05%), отобран по train-top-k; `z_F_rows=h_F·E_F[rows]ᵀ` | `sb2_extract:46,260-268` |

**[R1-F2] slice↔блок (запинено ПРАВИЛЬНО, через assert конфига).** `hidden_states[ℓ]` = residual на
**входе блока ℓ**; `core.layers[ℓ]` ест `hs[ℓ]` (pre-hook меняет `inputs[0]`), ℓ∈0..23. Тип
каждого ℓ читаем из `config.layer_types[ℓ]`, НЕ хардкодим. full-attention блоки={3,7,11,15,19,23}
⇒ **A-трио (deep/mid/last-в-сети) = hs[3] / hs[11] / hs[23]**; GDN-контроль = hs[4]/hs[12]/hs[20].
`hs[24]` — residual ПОСЛЕ последнего блока, НЕ вход ни одного блока (`core.layers[24]` нет) ⇒
интервенировать «после 23» в односрезной машине нельзя; hs[24] — только head-диагностика.
**G-type (гейт):** preflight-ассерт `layer_types[ℓ]==запрошенный_тип` для каждого ℓ трио (ловит
off-by-one и подмену типа; без него G-oracle проходит при любой согласованной подмене — [R1-F2]).

## §1. Машина SB5-r4 (экземпляр N1+N2)
Инструменты на каждом ℓ∈{3,11,23}: `base` (без интервенции), `chord` = абсолютная `W_hid[ℓ]`
(`hid_params`, λ_loo), `oracle` (подмена `h_F[ℓ]`), `null_rand_dm` [R1-M3] (distance-matched, §4),
`null_wrong` (карта соседнего ℓ трио). `null_rand=I+(W_folds[k]−I)Q` — **из той же per-position
W_folds[k]** (Q ортогональная, `torch.linalg.qr`), не из `W_in`. **Применение** [R1-F3]: на входе блока ℓ `z_in' = z_in ·
W_hid[ℓ]` (**без +I, без транспонирования**), докручиваем блоки ℓ..23 → `norm` → head tied `E_Q` →
`z_R`. Интервенция = `register_forward_pre_hook(core.layers[ℓ])`. **Карта [R2-F1]:** для eval-фолда
k подставляется **`W_folds[k]`** = `solve_ridge(G_all−G_test, B_all−B_test, λ_loo)` (fit БЕЗ доков
фолда k, `sb2_sweep:320`); **запрещён** `W_in` (`:321`, fit по всем докам, включая eval-фолд ⇒
z_R на позициях фита ⇒ chord≈oracle ⇒ CI(D) собран, а не измерен). **G-holdout per-position
[R3-M4]:** eval-позиции из нескольких фолдов ⇒ `W = W_folds[doc_to_fold(doc(pos))]` (`:181-185`),
**парный assert** «позиция→фолд k ⇒ применена W_folds[k], в фите k её доков нет» (fail-closed);
один `W_folds[k]` на весь eval = та же утечка; `W_in` структурно исключён из eval-ветки. `W=I`
обязана дать `base` (G1 forward-vs-forward, §3).

## §2. Объективные метрики (отклик) — [R1-F1] полный словарь, [R1-M1] направление
- **Референс/отклик = ПОЛНОЕ распределение (V=248320)**, НЕ срез словаря: `z_F = h_F·E_Fᵀ` (fp32),
  `z_R` = forward-логоны восстановленной Q. `z_F_rows` (1.05% vocab) — **только ковариата-диагност**.
- **Позиции:** пре-рег. подмножество eval-позиций held-out-доков, `i∈[ROWMIN,T)`; `n_eval_pos`
  фиксируется до данных (смета §8). KLD-пара — ОДНИ и те же позиции у z_F и z_R.
- **KLD (направление [R1-M1]):** фиксируем `KL(P_R‖P_F)=Σ P_R·(log P_R − log P_F)` — **совпадает с
  существующим `Acc.add`** (`sb2_sweep:235-239`) ⇒ история сравнима; реверс `KL(P_F‖P_R)` — вторая
  строка. `log_softmax`, fp64, чанки по V (паттерн `sb2_sweep`), `0·log0≡0`, без ручного eps.
- **PPL:** `exp(−(1/n)Σ log P_R(y_i))`, `y_i`=истинный next-token F-потока; anchor `PPL_F`, `ΔPPL`.
- **agree@1:** `mean_i[argmax z_R == argmax z_F]`.
- **Усреднение:** pooled по позициям (`Σ/n`), per-doc mean — вторично. Отклик — функция ТОЛЬКО
  `(z_R, z_F_full)`; наблюдаемая (r2/Gram/λ) в отклик не входит (§0 `Acc.add` её не принимает).

## §3. Гейты/нули механизма (N2), читаются первыми
| ID | Утверждение | Нарушено ⇒ |
|---|---|---|
| G-type [R2-M1]+[R3-M1] | (a) `LT=config.text_config.layer_types`; `assert len(LT)==24`, НЕТ root-фолбэка; `assert LT[ℓ]==тип_трио` И `type(core.layers[ℓ]).__name__`≈тип. (b) **value-якорь (главный ловец off-by-one):** в base-режиме хуки на всём трио, `‖inputs[0]−h_Q_store[ℓ,те_же_позиции]‖_rms ≤ τ_val` (store fp16 `sb3a:269,323`, fwd fp32 ⇒ τ_val=preflight). Тип-ассерт слеп к сдвигу **внутри** GDN-пробега (4→5 оба linear, класс тот же) — value-якорь ловит slice↔block на **любом** ℓ | **STOP** — интервенируем не тот срез/блок; G-oracle сдвиг НЕ ловит |
| G1 base [R2-M4] | **forward-vs-forward** (fp16-стор НЕ участвует): путь «хук зарегистрирован, но noop» ⇒ `‖z_R−z_base‖/‖z_base‖ ≤ τ_fwd` (τ_fwd=preflight-замер, НЕ 4.88e-4 из хранилища) **И** счётчик срабатываний хука `== n_eval_forwards` | STOP `path_mismatch`/`hook_wire` — ловит и битую проводку хука, и завышенный fp16-допуск |
| G-map [R2-M2]+[R3-M2]+[R3-M3] | **калибр. на применяемой карте:** `dist_I(ℓ)=‖W_folds[k]−I‖_F/√D` по held-out-фолдам, disk-only, ДО прогона (НЕ `dist_from_I(W_in)` in-sample `sb2_sweep:323`, архив 0.209/0.274/0.234 — только sanity); пороги `τ_map_lo/hi` с пре-калибра по факту `W_folds` (§11). **ориентация на held-out:** считать **применяемой** `W_folds[k]` на позициях фолда k: `‖h_Q·W−h_F‖ < ‖h_Q·Wᵀ−h_F‖` (на FIT-позициях vacuously-зелёна: ridge-штраф `λ‖W‖²` транспон-инвариантен, `sb2_sweep:305-312`); зелёный = «не перевёрнута», масштаб — отдельно `dist_I` | STOP `map_orient`/`map_scale` |
| G-oracle | oracle(h_F[ℓ]) ⇒ KLD↓, PPL↓, agree↑ | STOP `oracle_not_reduce` — чиним не то |
| G-ceil | `KLD_oracle ≤ KLD_chord ≤ KLD_base` | флаг `out_of_ceiling` (бан YES, разбор) |
| G2 null [R2-M3] | `null_rand=I+(W−I)Q` (Q ортогонал.) **И** пред-рег по **индуцированному** сдвигу (не операторной норме; анизотропия `deff_F≈7–14` ⇒ норма оператора не согласует): `‖z_null−z_base‖_rms ∈ [1/κ_·, κ_·]·‖z_chord−z_base‖_rms` (κ_=preflight) — иначе null тривиально слаб (гейт всегда зелёный=ноль содержания) либо ложно красен | STOP `null_wins`; `null_power` = флаг «null не тестопригоден» (бан YES, калибр.) |
| G2b null_wrong | карта соседнего ℓ — не лучше base | флаг `null_variant_wins` (бан YES) |
| G-haar | **только** linear-probe (head-only, блоки прокинуты); в forward-режиме = `not_applicable` [R2-M2-cleanup] | вне linear-probe снят (поворот базиса при фикс. LN/attn/GDN не инвариантен ⇒ в forward всегда красным ⇒ постоянный INVALID) |

## §4. Наблюдаемая → СПРАВОЧНАЯ
рядом с объективным откликом: r2 карты (held-out), `rescue`, `‖W−I‖_F`; для геодезии κ/Δ_SVD.
Вердикт — **только** по §2/§3; наблюдаемая объясняет вариацию и идёт в ref-exp как «как устроен
перенос», не как успех.

## §5. Labels (правило ДО данных)
`D=KLD_base−KLD_chord` (>0 лучше), bootstrap CI по позициям (paired, n=1000, seed).
- **SB5_RESTORE_YES(ℓ):** все STOP-гейты §3 зелёные И `CI(D)>0` на ≥2/3 слоёв И **`CI₀.₉₅(D_null)>0`
  на ≥2/3 слоёв**, где `D_null=KLD_null_rand−KLD_chord` paired по тем же eval-позициям [R3-F1: N2
  «победить null» — в правиле вердикта, не только RMS-гейтом §3], И `agree@1`/`ΔPPL` согласованы.
- **SB5_RESTORE_NO(ℓ):** гейты зелёные, `CI(D)∋0` или `<0` (scope: абсолютная hidden-карта на
  held-out не снижает объективную дивергенцию к fp32).
- **SB5_INSTRUMENT_PARTIAL:** KLD-YES без PPL/agree.
- **INVALID:** любой STOP-гейт красный (публикуется с числами контроля).

## §6. Артефакт/trackio
`results/E16s/sb5_restore_r2.json` (`artifact_io.dump_json_atomic`, `allow_nan=False`):
`meta{machine:e16s_sb5, revision:r3, script_sha, tz_sha256, seed, model, dev, r1_review_sha,
r2_review_sha}`, `gates{G-type,G1,G-map,G-oracle,G-ceil,G2,G2b,G-haar:NA_forward}` (числа+вердикт),
`per_layer{ℓ: {KLD_fwd,KLD_rev,PPL,agree}_{base,chord,oracle,null_*}, observables{r2,rescue,dist_I,
kappa,dSvd}, out_of_span}`, `hook_fire_count`, `holdout_assert`, `dist_I_Wfolds`, `null_beats_ci`, `labels`, `verdict`. trackio
`exp113_e16s_sb5_restore_r3` (+`_analyze`), step=wall-s, stage-точки, started_at/finished_at/status.

## §7. Честность / границы вывода
Метрика = близость к fp32-эталону на held-out-доках, срез-за-срезом, в классе «фикс ОДНОГО среза
входа блока; веса блоков остаются квантованными» (oracle = потолок этого класса). НЕ «правильность»,
НЕ абсолютный PPL корпуса. [R1-F1] KLD/PPL по полному словарю ⇒ независимы от train-top-k.
**[R2] tied-head:** `embed_tokens` квантуется (`sb2_extract:159-161`), но ошибка tied-хеда `E_Q`
одинакова во всех плечах `base/chord/oracle/null` ⇒ входит в `D` константой ⇒ не смещает знак `D`,
лишь режет величину эффекта (скоупится здесь). **λ-loo leak [R3]:** `λ_loo` выбран по SSE **всех**
фолдов (`sb2_sweep:309-318`) ⇒ 1-скалярная утечка в `W_folds[k]`; документируем как известное
ограничение (скаляр, не позиция; не закрываем nested-CV в r1). Q-CLOSURE §9.

## §8. Смета (preflight-замер обязателен; потолок BUDGET — до данных)
фит карт (disk-only Gram) ≈ SB3a (296 с/25). Forward-интервенции: slice ℓ ⇒ (23−ℓ)/24 форварда
(ℓ=23→1/24; ℓ=3→20/24). KLD-логиты: `n_eval_pos`×V, V-чанками 8192 (эталон disk-only; отклик —
из forward-хука). CPU-фолбэк в ~10–20× медленнее T4 ⇒ замер на 1 доке → фиксировать `n_eval_pos` и
потолок до данных. Память: не держать z[V] целиком (чанк), avail≥10G гейт run_one.sh.

## §8a. Ревизия r2: платформа, скоуп и бюджет (фиксируется ДО данных)
Контекст: r1-прогон доехал только до 283–458 позиций и дал `SB5_RESTORE_NO`; независимые ревью
(`docs/dynamic/SB5_INSTRUMENT_REVIEW_R1.md`, `docs/dynamic/SB5_STAT_REVIEW_R1.md`) показали, что
r1-числа получены на двух дефектах механизма (интервенция на 1 позиции из T; фолды на локальных
индексах ⇒ фит по первым ~62 строкам). Оба исправлены в r2; r1-артефакты объявляются протухшими.

1. **Скоуп = ПОЛНЫЙ корпус**: 512 доков / 30748 eval-позиций, `n_eval_pos_cap` не ограничивает
   (`1e9`), все 5 плеч × 3 среза. Основание (по замеру, не по ощущениям): кластерный предел
   точности — число доков; на 8 доках MDE80 (кластерный) = 0.40 nat при oracle-эффекте 0.146 nat
   (`SB5_STAT_REVIEW_R1`), т.е. укороченный прогон структурно не может ни подтвердить, ни опровергнуть.
2. **Бюджет**: `BUDGET_ANALYZE` = 5400 с (r1, по замеру 1 документа r1-кода) **отменён** как калибровка,
   полученная на битом механизме. Новый потолок: 6 чмашинного времени на весь корпус; фактический замер
   r2: 19.4–25.0 с/док на 12 ядрах ⇒ ≈ 3.4 ч. Превышение 6 ч = STOP, а не «дотягиваем».
3. **Платформа**: основной прогон — Kaggle CPU-kernel (`accelerator=none`, 2 vCPU, `enable_gpu=false`),
   потому что 12-ядерная локальная машина занята другими стадиями и не живёт 3+ часа одним процессом.
   **Точность не меняется по платформе**: `fp32` модель + `float64`-KL в обоих случаях; `DEV=cuda`
   запрещён без явного `SB5_ALLOW_CUDA=1` (fp64 на T4 деградирован ⇒ смена чисел). Источник чисел —
   датасет, собранный `experiments/e16/sb5_export_kaggle.py`, со **побитовой** сверкой срезов стора
   и токенов с пина (`torch.equal`) и sha256 каждого куска; `script_sha` передаётся явным env
   (`SB5_SCRIPT_SHA`), т.к. в ядре `__file__` = ноутбук.
4. **Прерываемость**: прогон чанками по докам с чекпоинтом каждые `CK_EVERY=5` доков
   (`results/E16s/sb5_ckpt_<rev>_<scope>.json`, атомарная замена). Resume внедряется по `scope_hash`
   (script_sha + sha стора + A_TRIO + K_FOLDS + n_docs + cap + DEV): любое расхождение ⇒ падение,
   а не тихий подмешивание чисел. Обязательный тест перед прогоном: обрыв на середине → resume →
   `kl_pos` обязаны побитово совпасть с прогоном без прерывания.
5. Что НЕ меняется: правило вердикта §5 (`yes_layers ≥ 2`, тот же `decide`), метрики §2, полный
   словарь, distance-matched null, послойная независимость форвардов. Меняются только скоуп,
   бюджет, платформа и исправление механизма — т.е. то, что делало r1-числа недействительными.

## §9. Q-CLOSURE
Q: «Снижает ли абсолютная hidden-карта (по наблюдаемой r2/rescue) объективную дивергенцию (KLD/PPL/
agree, полный словарь) восстановленной Q к fp32 на held-out, и отличима ли она от distance-matched
случайной матрицы?» — наблюдаемая отклика: KLD/PPL/agree (§2); scope отрицания: absolute-chord +
A-трио {3,11,23} + класс односрезной интервенции; positive control = oracle(h_F) числом; null =
null_rand_dm/null_wrong числом. next_step при NO: наблюдаемая (геодезия/curvature) → диапазон слоёв
→ точка интервенции (post-block через `core.norm`).

## §10. Self-check (до прогона, синтетика исполняет гейты)
- известный `W_true`: chord даёт KLD↓; `Wᵀ` даёт хуже (G-map ловит переворот);
- `W=I` ⇒ z_R≈z_Q в fp-допуске (G1); `oracle=h_F` ⇒ z_R→z_F (G-oracle);
- `null_rand_dm` ⇒ KLD не ниже base (G2); `layer_types[ℓ]`-ассерт на верных/сдвинутых ℓ (G-type);
- детерминизм seed ⇒ байт-идемпотентный артефакт.

## §11. Что НЕ меняет вердикт (заранее)
Количественные пороги (0.05, τ, ε_kl, n_eval_pos) — калибруются preflight-замером (право на
количественную ошибку). Принципиальное (направление KL, полный словарь, slice↔блок-assert,
абсолютная W, ориентационный гейт, distance-matched null) — пре-рег, изменять нельзя без новой ревизии.

## §12. Журнал ревизий
- r1 (04.12): проект по N1+N2. Внешнее ревью r1 (`qwen3.8-flash-next:low`) → **REVISE**: 3 FATAL +
  3 MAJOR. sha256 ревью-файла: `893c43897d966ffcc60d5dae5a529efa544fea6f2a47fea818ca84279bfc6f40`.
  - F1 z_F_rows=vocab-slice→перешёл на полный словарь (§2). F2 off-by-one slice↔блок→входы hs[3/11/23]
    + G-type-ассерт (§0). F3 карта абсолютная+инвариантность гейтов→absolute W + G-map (§0/§3).
    M1 направление KL→зафикс. KL(P_R‖P_F)=как Acc.add (§2). M2 G-haar→снята в forward (§3).
    M3 ε=0/bit-exact+масштаб null→fp-допуск+distance-matched null (§3).
  - Инфра (МОЯ ошибка, не модель): `subagent_spawn` пишет в `.pig/jobs/<ts>.out`, НЕ в
    `async-subagent-runs/`, не виден в `subagent_status` → ложно решил «404/недоступно» (404 был из
    чужого лога 05:06) и наплодил дублей (дубль-ngenix убит, только свой). Проверка лонча:
    `pgrep -f qwen3.8-flash-next` + `.pig/jobs/*.out`.
- r2 (04.12): закрыты F1/F2/F3/M1/M2/M3. Внешнее ревью r2 (`qwen3.8-flash-next:low`,
  `docs/dynamic/SB5_TZ_REVIEW_R2.md`, `VERDICT: REVISE`, sha в §12 ниже): подтвердило закрытие
  r1 (F1/F2/M1 CLOSED, M2 CLOSED-cleanup, M3 PARTIAL) и нашло 1 FATAL + 4 MAJOR в **моих**
  фиксах. sha256 R2-ревью: `071cca9da3823e1024c2ea7f59356ac32b9ab4635c2d134372d4b39fc1ffa2af`.
  - R2-F1 карта `W_in` fit по всем докам (`sweep:321`) ⇒ утечка eval ⇒ **`W_folds[k]` + G-holdout**
    (§1). R2-M1 `layer_types` в `text_config` не в корне (проверено: root=False) ⇒ fail-closed
    `text_config.layer_types` len==24 + `layers[ℓ]`-identity (§3). R2-M2 порог G-map 0.05 ≠ факт
    `dist_I 0.209/0.274/0.234` (`log:145,153,165`) ⇒ ориентация-primary + калибр. по архиву (§3).
    R2-M3 distance-match по норме оператора ≠ индуцированный (`deff_F 7–14`) ⇒ пред-рег по
    индуцированному RMS (§3). R2-M4 G1 fp16-обоснование неверно (оба плеча forward) ⇒ forward-vs-
    forward + счётчик хука (§3).
- r3 (04.12): закрыты R2-F1/M1/M2/M3/M4 + cleanup G-haar:NA. Внешнее ревью r3
  (`qwen3.8-flash-next:low`, `SB5_TZ_REVIEW_R3.md`, `VERDICT: REVISE`, sha
  `60f8245dd71e76d7956d4046a843db74b9ecb814d6b3cec90d30b155c24b3e42`): F1/M3/M4 CLOSED,
  M1/M2 PARTIAL + 1 новый FATAL + 4 MAJOR в моих фиксах.
  - **R3-F1 null не в вердикте** (§5 YES не включал KLD_null ⇒ N2 не обеспечен) ⇒ `CI(D_null)>0`
    в YES (§5). R3-M1 G-type слеп к GDN-сдвигу ⇒ value-якорь `‖inputs[0]−h_Q_store[ℓ]‖≤τ_val` (§3).
    R3-M2 калибр. на `W_in` in-sample ≠ применяемый `W_folds` ⇒ dist_I(ℓ) на `W_folds` disk-only
    preflight (§3). R3-M3 ориентация in-sample vacuously-зелёна (ridge-штраф транспон-инвариантен
    `sweep:305-312`) ⇒ считать применяемой `W_folds` на held-out (§3). R3-M4 one-W-per-eval =
    утечка ⇒ per-position `W_folds[doc_to_fold]` + парный assert (§1).
- r4 (04.12): закрыты R3-F1/M1/M2/M3/M4 + λ-leak в §7. Ревью R4 — следующий шаг (цель PASS/READY).
