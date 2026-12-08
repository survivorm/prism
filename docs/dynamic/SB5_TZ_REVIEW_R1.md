VERDICT: REVISE
## FATAL
1. §2 «eval-позиции = подмножество `rows` (2609)»: `rows` — id ТОКЕНОВ (union top-20, `sb2_extract.py:40,262-267`), `z_F_rows=h_F@E_F[rows].T` `[n_pos,2609]`, в `sweep:412` пишется в `z[:,rows]` ∈ `[n_pos,V]`. KLD/PPL по ним = 1.05% словаря без нормировки ⇒ не дивергенция/не PPL + отбор по train-top-k ⇒ само-референсность против N1 = ложный успех. Чинить: референс — полный `h_F@E_F.T` на позициях eval-доков.
2. §1 slice↔блок сдвинут на 1, для ℓ=24 неопределим: блоков 24, A={3,7,11,15,19,23} (`config.json.layer_types`), `hs[ℓ]`=вход блока ℓ (`sb3a_layers.py:139-190`: len(hs)=25, hs[0]=embed, norm(hs[24])=логиты). По правилу ТЗ (pre-hook `layers[ℓ]`) slices 4/12 кормят GDN-блоки 4/12, `layers[24]` нет ⇒ «трио все A» неверно (мерим GDN), deep-срез уезжает в hs[23]≠hs[24]; G-oracle это не ловит. Чинить: trio=hs[3]/hs[11]/hs[23], post-23 — pre-hook `core.norm`.
3. §1/§3: ориентация карты ничем не закреплена ⇒ ложный YES. `hid_params` отдаёт АБСОЛЮТНУЮ `W` (`sweep:303-323`: `pred=h_Q@W≈h_F`, `dist_from_I=‖W_in−I‖`); §1 даёт `A=W+I` из `Δ̂=(G+λI)⁻¹(B−G)` — отличается на `λ(G+λI)⁻¹` (λ-сетка до 1.0, `:44`), `z_in@A.T` — третья конвенция. G1/G-oracle/G2 инвариантны к A vs Aᵀ vs 2A ⇒ перекошенная карта даст RESTORE_YES. Чинить: гейт G-map (train `‖h_Q@A−h_F‖/‖h_F‖<0.05` + тест A vs Aᵀ) и синтетика с `A_true`.
## MAJOR
1. §2: пре-рег `KL(P_F‖P_R)`, а цитируемый `Acc.add(zc,zf,plf)` считает `KL(P_R‖P_F)` (`sweep:235-239`) — асимметрично, `rescue`/метки мерят другой функционал.
2. §3 G-haar неисполним: поворот базиса на mid-slice при фиксированных LN/attention/GDN и head `E_Q` KLD не сохраняет ⇒ гейт всегда красным ⇒ постоянный INVALID; «вращать на head» тривиально инвариантно (ноль содержания). Снять или оставить на линейном зонде.
3. §3 ε=0 и масштаб null: `h_Q` в сторе fp16 (§0; eps 4.88e-4) ⇒ G1 bit-exact store-vs-forward невыполним ⇒ гарантированный STOP; число: rel‖Δlogits‖/‖logits‖≤1e-3, |KL(base_A,base_B)|≤1e-6 (подтвердить preflight-замером). `null_rand=QR(randn)` ортогональна (‖·‖_F=‖I‖_F√D): масштаб согласован с I, а не с ‖A−I‖_F chord ⇒ G2 может никогда не сработать; репортить ‖A−I‖_F по плечам + null `I+(A−I)Q`.
## CHECKS_EXECUTED
1. `sb2_extract.py:40,209,260-268,293`, `sweep:412,526-530` — rows/z_F_rows.
2. `config.json` (Qwen3.5-0.8B) — 24 слоя, A={3,7,11,15,19,23}, V=248320.
3. `sb3a_layers.py:139-190` — len(hs)==25, hs[0]=embed, norm(hook[23])==hs[24].
4. `sweep:157-175,303-323` — kfold/hid_params/out_of_span.
5. `sweep:222-262,390-455` — Acc.add (KL, pooled), transport→logits.
6. `sweep:44-45` символически `I+(G+λI)⁻¹(B−G)` vs `(G+λI)⁻¹B`.
Не делал (бюджет): грузить стора; ‖W−I‖/‖A−Aᵀ‖ не мерил — чисел не выдумываю.
## VERIFIED_OK
- Split честный: фолды по докам, фит `G_all−G_test`/`B_all−B_test`, eval-позиции не в фите (`sweep:157-175,303-320`).
- Отклик только от `(z_c,z_F)`: `Acc.add` не принимает наблюдаемую (`sweep:235-251`); §4 снижает r2/rescue/κ до ковариаты.
- Координаты стора запинены точными нулями preflight (`sb3a:163-190`).
REVIEW_R1_DONE
