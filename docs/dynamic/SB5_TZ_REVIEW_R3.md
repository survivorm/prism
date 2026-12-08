VERDICT: REVISE
## R2_CLOSURE
- **F1 CLOSED** (остаток = MAJOR-4): `W_folds[k]=solve_ridge(G_all−Gt,B_all−Bt)` существует (`sb2_sweep:312,320`), `W_in` (`:321`) в §1/§3/§6 только как диагн. `dist_I`; `kfold` даёт `test_docs` (`:166-178`); ветки «chord на позициях фита» в ТЗ нет.
- **M1 PARTIAL**: `text_config.layer_types` len=24, full_attn={3,7,11,15,19,23} (`/data/Qwen/Qwen3.5-0.8B/config.json`) ⇒ A-сдвиг +1 (3→4) ассерт ловит; GDN-сдвиг 4→5/12→13/20→21 — НЕТ (все `linear_attention`, класс модуля тот же): MAJOR-1.
- **M2 PARTIAL**: 0.05 убран, ориентация-primary принята, но калибр. меряет не тот объект (MAJOR-2) и ориентация in-sample зелёна по построению (MAJOR-3).
- **M3 CLOSED**: §3 пред-рег по индуцированному `‖z_null−z_base‖_rms ∈[1/κ,κ]·‖z_chord−z_base‖_rms` + `null_power` — «тривиально слабый null» краснеет.
- **M4 CLOSED**: §3 forward-vs-forward, τ=preflight, `hook_fire_count==n_eval_forwards` (§6).
## FATAL
1. **Null не в правиле вердикта.** §5 `YES = гейты зелёные + CI(D)>0 + знак agree/ΔPPL`, `D=KLD_base−KLD_chord`; `KLD_null` (§6, `null_rand_dm`) в вердикт не входит, «Утверждение» G2 (§3) — только RMS-диапазон. Случайная distance-matched матрица с тем же эффектом ⇒ YES при отрицательном «отличима ли от null» (§9). Чинить: YES ⇒ `CI₀.₉₅(KLD_null−KLD_chord)>0` paired по тем же позициям, ≥2/3 слоёв.
## MAJOR
1. **G-type слеп к сдвигу внутри пробега одного типа**: 4→5 проходит и `LT[ℓ]`-ассерт, и `type(layers[ℓ]).__name__`, и «хук на `layers[ℓ]`» (верно по построению регистрации). Дозакрепить value-якорем в хуке: `‖inputs[0]−h_Q_store[ℓ,rows]‖_rms ≤ τ_val` (`sb3a_layers.py:269,323`) — ловит slice↔block сдвиг на любом ℓ, вкл. GDN.
2. **G-map калибр. по другому объекту**: 0.209/0.274/0.234 = `dist_from_I(W_in)` (`sb2_sweep:323`) = `‖A_pooled−I‖/√d`, in-sample (`sb3a_layers.py:511`; лог `:145,153,165`), применяется же `W_folds[k]` (held-out ⇒ шумнее, dist_I больше) ⇒ у границы 2× реален вечный `map_scale`. Чинить: dist_I по `W_folds[k]` disk-only ДО прогона, калибр. на нём. Величину не мерил.
3. **Ориентация in-sample вечнозелёна** (красна лишь при перевороте): `W` — argmin `‖hW−F‖²+λ‖W‖²`, штраф транспонированию инвариантен ⇒ `‖hW−F‖≤‖hWᵀ−F‖` на fit-позициях по построению (`sb2_sweep:305-312`). Чинить: считать **применяемой** `W_folds[k]` на позициях фолда k; зелёный = «не перевёрнута» ≠ «карта годна», масштаб — только dist_I.
4. **G-holdout per-position**: при eval-позициях из нескольких фолдов `W=W_folds[doc_to_fold(doc(pos))]` (`sb2_sweep:181-185`), assert в паре (позиция→фолд, применённая W); один `W_folds[k]` на всё = та же утечка; `W_in` исключить из eval-ветки структурно.
## READY_TO_RUN
Нет. До кода: FATAL-1 + MAJOR-1 (value-якорь) + MAJOR-2 (dist_I на `W_folds`) + MAJOR-3 (ориентация). В §7 зафиксировать: `λ_loo` выбран по SSE **всех** фолдов (`sb2_sweep:309-318`) ⇒ 1-скалярная утечка в `W_folds[k]`.
## CHECKS_EXECUTED
`sb2_sweep:157-185,303-323`; `sb3a_layers.py:495-513,611`; `sb3a_layers_r1.log:140-166`; `config.json` (root `layer_types`=False, tc len=24); TZ §1/§3/§5/§6/§9.
Не делал: `.pt` не грузил; dist_I(W_folds), RMS-null, форварды не мерил (код машины не написан — ТЗ против конфига/скрипта/лога).
REVIEW_R3_DONE
