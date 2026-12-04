VERDICT: REVISE
## FILE_SHA
OK: b3382b4aec44f2dba8aa0b1832650c723c693d2659c5b3911b24bd92b93076fa (совпало)
## YES_REACHABLE
Частично. `decide_fires_YES=True` НЕ покрывает цепочку целиком: плечо head-swap идёт НЕ через
механизм интервенции — :491 `zh=S3.fwd_hs(mQ_G,ids)[24]@E_F_G.T` (простой форвард с другим
head'ом), т.е. decide доказывает только boot_ci+decide на двух реальных векторах. Хук-механизм
верифицирован отдельно: I-map Δ=0.00e+00 ровно / 0-map Δ=0.1534 (:502, лог), oracle-плечо ЧЕРЕЗ
хук даёт CI low>0 на всех 3 слоях (артефакт min +0.00133). Утр. 4: величины НЕ смешиваются —
kl(z) per-position (:302 `.sum(1)`), base[l] по слоям — корректно (base слоено-независим),
hd↔base[A_TRIO[0]] выровнены по одним позициям; D не завышен. Но :491 `hs_q[24][0,ROWMIN:o+npos]`
— глобальный оффсет в per-doc тензор: случайно-корректно (clamp; ROWMIN=2 ⇒ у doc0 минус 2
позиции, во ВСЕХ плечах одинаково, n_pos=458) — мина, не смещение.
## FATAL
1. Семантика интервенции не TZ-ская. :271,:277 `slice(l, l+1)`: карта/oracle применяются к ОДНОЙ
строке l последовательности (один токен), а не ко входу слоя ℓ целиком (TZ §1 «на входе блока ℓ
z_in'=z_in·W», G-oracle «oracle(h_F[ℓ])»; docstring :269 «z_in' = z_in @ Mx»). Рантайм: 0-map
Δ=15.3% (обнуление входа ВСЕГО слоя сломало бы выход сильнее на порядок); oracle l=23 D=0.0077
при head-swap 0.074 (артефакт) — целослойный oracle на последнем блоке был бы head-swap-класса.
⇒ YES на слоевом ремонте недостижим (не применяется); любой YES — one-position-феномен вне скоупа TZ §9.
## MAJOR
1. dec_head (:514-515) на 3/4 vacuous: null=base+0.001 — константа, не форвард distance-matched-
карты ⇒ null-ветка gates_ok тривиальна; oracle_kld=min(hd) при chord=hd ⇒ ceil_ok=min≤mean —
тождество (exec 50/50). «Не победить в своём» на реальной модели НЕ тестировалось: null_rand в
sensitivity не форвардится. null-beats→NO — лишь синтетика (selftest_decide).
2. TZ-гейты не в вердикте: G2 null-power (индуцир. RMS + null_power=бан YES, TZ §3; R4-ревью
F1 «CLOSED» по тексту TZ) в коде нет; null_wrong считается (:405), но не в decide (:324) — G2b-
бана нет; TZ §5 «agree@1/ΔPPL согласованы» в decide нет ⇒ YES возможен по KLD-одной.
3. Bootstrap i.i.d.-позиции (:310-314): 8 доков × ~57 позиций, within-doc корреляция вероятна;
per-док статистики в артефакте/логе нет ⇒ «разрешает 0.005 nat» (min_oracle_ci_low=+0.00133)
недоказано на решающем масштабе; заниженный CI → ложный YES.
## MUST_DO_BEFORE_RUN
1. Исправить семантику: карта/oracle на весь вход слоя ℓ (slice(0,T)) — либо ревизия TZ, если
один токен задуман; preflight+sensitivity заново (числа изменятся).
2. End-to-end позитивный контроль ЧЕРЕЗ хук: форвард null_rand_dm + decide(base, chord-hooked,
null-real) — зацепленный arm через ПОЛНЫЙ decide с null-гейтом.
3. Cluster-bootstrap по докам параллельно positional-CI (8 кластеров → 256 ресамплов); YES при
обоих CI>0.
## NOT_CHECKED
- .pt store не грузился (бюджет); раскладка из кода + preflight (value-anchor 6.64e-5).
- sb5_restore_r1.json — другой script_sha (2319a458…): контекст, не доказательство про текущий код.
- Запуск полного прогона (run_one.sh/trackio) — не проверялся.
## CHECKS_EXECUTED
1. sha256sum — OK. 2. e16s_sb5.py:269-277,409-410,505 + /tmp/e16s_sb5_sens.log +
sb5_sensitivity_r1.json — семантика среза. 3. e16s_sb5.py:508-516 + python-exec — тождество/
тривиальность. 4. e16s_sb5.py:310-314,508-510 + артефакт (n_pos=458, n_docs=8) — bootstrap.
5. e16s_sb5.py:318-329,405,437-440 vs TZ_E16S_SB5.md §3/§5 — отсутствующие гейты.
6. e16s_sb5.py:491,506 + python-симуляция (ROWMIN=2) — выравнивание/clamp.
INSTRUMENT_REVIEW_R1_DONE
