VERDICT: REVISE
## FILE_SHA (MISMATCH)
Файл e0947a61…=HEAD d51a80d (04.12 12:50) ≠ b3382b4a (r1) ≠ sb5_sensitivity_r2.json 9b9a509a
(код r2-прогона, не в git); sb5_restore_r1.json=2319a458. r2-артефакт ↔ код, которого нет
на диске; r1/verify (light, hookyes) — протухшие. TZ untracked (mtime 04.12 11:10).
## POWER
restore NO (r1-код, 283 pos/5 доков): D_chord −0.0006/−0.0015/−0.0022, верх CI
+0.0015/+0.0001/+0.0003 ⇒ MDE_80≈0.002–0.004 (i.i.d.).
r2 sensitivity 458 pos/8 доков: oracle l=3 D=0.14642 CI[0.11103,0.19429] ⇒ SE=0.0212 →
MDE_80: 0.053 i.i.d. / 0.10 ICC=0.0526 (DE≈4) / 0.40 кластер (n_eff=8); head-swap 0.0744:
0.014/0.029/0.109.
30748 pos/512 доков, кластер: MDE_80≈0.05/0.014.
r2_loo=0.93 (sens_r2.log) ⇒ правдоподобный D_chord≈0.13–0.31 (oracle-gap 0.146–0.338×0.93).
NO исключает ≤0.003 — в ~40–90 раз меньше; r1 chord — 1-позиционная (дилюция).
min_oracle_ci_low 0.00133→0.11103 (×83): «разрешает 0.005 nat» — артефакт дилюции.
«NO» = не хватило мощности, НЕ «ремонта нет». r2 restore-прогона нет (нет
sb5_restore_r2.json). n_pos=458=460−2 (zh-clamp :535, все плечи одинаково) — без смещения.
## GATES_REAL
yes_layers>=2 (:480) — в ТЗ §5 дословно («≥2/3 слоёв»; CI(D_null) — R3-F1; журнал r1–r4:
04.12; TZ 11:10 < прогона 11:56) — не post-hoc; чтение кода строже (тот же слой).
«agree@1/ΔPPL согласованы»+PARTIAL в decide нет (INSTRUMENT_REVIEW_R1 M2).
ceil_ok (:367) — реальный (теоремы oracle≤chord нет), но в r2 — монетка: r2_loo=0.93 ⇒
W·h_Q≈h_F ⇒ KLD_chord≈KLD_oracle до 2-го порядка; 3/3 true — только r1-код (дилюция:
разность ≤0.006); r2 — не проверен (прогона нет). TZ §3 G-ceil: guardить
KLD_oracle≤KLD_chord≤KLD_base.
dec_head (:558-559): oracle_kld=min(hd) ⇒ ceil_ok тождество min≤mean; null=base+0.001
(INSTRUMENT_REVIEW_R1 M1).
## FATAL
1. Вердикт SB5_RESTORE_NO (единственный на диске) ≠ «ремонта нет»: исключающая полоса
≤0.0037 nat (283 pos, i.i.d., дилюция) против правдоподобного 0.13–0.31 (r2_loo=0.93);
MDE_80=0.40 > D_oracle=0.146 (458/8, кластер) — прибор не поймал бы и свой oracle.
«Ремонта нет» — только full-store: 512 доков ⇒ MDE_80≈0.05.
2. «x0.94» — фейк cluster-проверки: sb5_verify.py:200-205 не ресемплирует ДОКИ (for d in ud:
8 фиксированы) ⇒ между-доковая дисперсия выбрасывается, ratio≤1 структурно, guard :211
(icc>0.02 & ratio>1.5) — мёртвый код; ICC=0.0526 даёт ×1.99 (DE≈4). decide() (:360-368)
публикует i.i.d.-CI как разрешение прибора.
## MAJOR
1. note «его NULL по chord-срезу достоверен» (sb5_sensitivity_r2.json) — безусловное:
oracle-CI i.i.d.; в кластере прибор не поймал бы свой oracle (0.40>0.146).
2. labels (:472-478) без исключающей полосы (верх CI) и n_eff — NO-мощность и NO-
«ремонта нет» неразличимы по артефакту.
## MUST_DO_BEFORE_RUN
1. Restore full-store: 512 доков×13 fwd ≈ 4.6 h (162 с/5 доков, rss 6.9 G) — 3.1×
BUDGET_ANALYZE=5400 s: поднять бюджет до прогона.
2. В decide() — настоящий cluster-bootstrap (ресемпл доков с повторением; YES при обоих
CI>0). Стоимость: код + перегон sensitivity ~216 s.
3. sb5_verify.py:200-205 — ресемплинг доков; ICC по РАЗНОСТЯМ (base−chord), не по base.
## NOT_CHECKED
- .pt store/модели/форварды не грузились (бюджет).
- per-doc KLD r2 — не в артефактах; cluster-SE по ICC(r1-verify).
- git: TZ untracked, код — один коммит; дата правила — журнал/mtime.
## CHECKS_EXECUTED
1. sha256sum+git — MISMATCH. 2. sb5_sensitivity_r1/r2+sens_r2.log → SE/MDE (python3).
3. sb5_restore_r1+analyze.log → D_chord/MDE/стоимость. 4. sb5_verify_light+
sb5_verify.py:183-212 → x0.94/ICC/мёртвый guard. 5. e16s_sb5.py:360-369,472-480,558-559+TZ
§3/§5/§12 → гейты. 6. e16s_sb5.py:535-551; 460−2=458 → base не смешивается (base[l] по l).
STAT_REVIEW_R1_DONE
