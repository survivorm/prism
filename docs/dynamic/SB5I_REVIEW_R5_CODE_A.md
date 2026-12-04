# ВНЕШНЕЕ РЕВЬЮ R5-CODE-A
(линия E16s SB5; промпт prompt_REVIEW_R5_CODE_A.md; файлы сверены, лог — logs/E16s/test_prism_map2_after_fix_r11.log)

## 0. sha256-сверка
- prompt_REVIEW_R5_CODE_A.md — файл есть, не пуст (sha 48209c8c…, сам в таблице сверки не числится)
- tools/prism_map2.py — СОВПАЛО (aaf228c0080d8d25a5f41347d9b43b190013fa53c7453a79fe001d36f4e24322)
- experiments/e16/test_prism_map2.py — СОВПАЛО (513534f74c024c086fe202b9cfc3dcc18497d3150ac17511d3a390a4603c17b0)
- experiments/e16/e16s_sb5.py — СОВПАЛО (644c50f45fabdd3af6e18b437f30dfe5f15cd5e4fd77a656a662288dfbc32323)

## A1 REV="r4" — согласованность: PASS
REV = "r4" (e16s_sb5.py:53). Все места — через переменную, хардкода ревизии в коде нет
(grep "r3"/"r4": только комментарии/докстринги на 694/750/775/1085):
- артефакт: dump_json_atomic(out, OUT_DIR / f"sb5_restore_{REV}.json") (1045) → sb5_restore_r4.json, r3 не затирается
- sensitivity: f"sb5_sensitivity_{REV}.json" (1183)
- TRACKIO_RUN = f"exp113_e16s_sb5_restore_{REV}" (57)
- чекпоинты: ckpt_path → sb5_ckpt_{REV}_{scope}.json (300), дельта …_{SESSION_ID}.json (380), ckpt_status glob (279/325)
- scope_hash включает "rev": REV (306) ⇒ скоупы r3/r4 не пересекаются (условие ТЗ §1.1 выполнено)
## A2 whit num=g·δ̂² + known-answer: PASS
- num = g * delta2  # НЕ (g/n): иначе κ_eff = n·κ (prism_map2.py:171). grep g_mean/gm/g÷n:
  только докстринг (153), в коде деления g/n нет — ТЗ §1.2 закрыт.
- gate_whit_known (test:743–780): ожидаемое w_exp/A_exp — plain Python (list/sum/max,
  без torch, без solve_whit/_solve_in_basis); реальный вызов только для сравнения. Независим.
- Лог r11: max|w−w_exp|=0.00e+00, w_exp=['0.2632','0.0000','0.9463','0.0000'] — вручную:
  dir0 (0.5·0.15)/(0.5·0.15+0.21)=0.2632; dir1 δ̂²=0.01−0.15<0⇒0; dir2 (4·0.925)/(3.7+0.21)=0.9463;
  dir3 g=0⇒0. Арифметика сходится.
- Каскад: фактическая сигнатура solve_whit(ev, Bt, a0t, s2, kappa=1.0) — НЕ (G,B,st,lam) из
  промпта (промпт неточен). Вызовы: prism_map2.py:349 (ветка _solve_in_basis "whit"),
  test:761, test:777 — все по 5-позиц. сигнатуре, не сломаны. Других вызовов в tools/+experiments/ нет.
## A3 SURE: PASS
- Формула: "sure": sse - n * s2_pilot + 2.0 * d * s2_pilot (prism_map2.py:292) — ровно как в ТЗ.
- s2_pilot — ОДИН раз ДО цикла (278), λ-независимый: пилотный ridge при фикс. 1e-6 * md,
  не зависит от p (for p in lam_grid начинается ниже).
- s2_pilot НЕ в знаменателе нигде (grep "/ s2_pilot": пусто) — только множитель; даже при
  s2_pilot=0 (бесшумный SSE=0) деления нет. Знаменатель при его вычислении защищён
  max(n − float(w_p.sum()), 1.0).
- Докстринг criteria_with_folds: буквально "SURE", "σ̂²_p — пилот, λ-независимый: ridge при
  λ_rel=1e-6" — согласован с кодом (1e-6*md) и с пилотом whit (lam_pilot = 1e-6*mean diag G, :343).
## A4 e16s_sb5.py: PASS по перечисленному (но см. FATAL-1 ниже)
- skip n_av<2 (907–915): `continue` стоит ДО sl/z_F/tg/_run_fwd/_metric/dpos/done ⇒
  пропущенный док не вносит dpos/acc/doc_pos, только N_DOCS_SKIPPED++ (цикл прочитан целиком).
- PAIRING_REL: assert rel_here<1e-2 and rel_here<=rel_m1 — на ВСЕХ доках (943–945);
  запись только `if base_off[di] > 0 and not globals().get("PAIRING_REL")` (947) — один раз,
  с первого дока с ненулевым off (при off=0 оба смещения дают o=max(0,·)=0, детектор вакуумен).
- n_docs_skipped в meta: "n_docs_skipped": int(globals().get("N_DOCS_SKIPPED", 0)).
- json.dump: dump_json_atomic (artifact_io) — json.dump(..., allow_nan=False) + tmp+os.replace
  ⇒ NaN/Infinity падают громко, целевой файл не тронут; `out` — чистые python-типы
  (float()/int()/math.exp/min(...,30) в PPL), numpy в артефакт не попадает.
- Mx.T боевой путь: _mk_hook → PM.slice_transform(z, sl, Mx.T); slice_transform ([D,D]) делает
  z @ Mᵀ ⇒ z @ (Mx.T)ᵀ = z @ Mx = h @ A — конвенция подгонки chord_fit/test_chord_orientation.
  Лог r11: fit→apply ‖hook−X@A‖=0.000e+00, X@Aᵀ: 1.233e+00 — гейт различает A/Aᵀ (не-симм. A).
## Новые дефекты
FATAL-1 (e16s_sb5.py:903–905, analyze): assert n_av >= 0.95 * npos убивает прогон на коротких доках.
  При PAIR_OFF=0 tg берётся с ROWMIN+1 (918–919) ⇒ n_av = min(npos, T−ROWMIN−1, …) = npos−1
  структурно (next-token съедает позицию, см. causa:923). Для дока с npos=full_n<20:
  n_av = npos−1 < 0.95·npos ⇒ AssertionError. Skip-ветка (n_av<2) не покрывает (у таких n_av≥12).
  Замер по стору /data/e16s_sb3a/sb3a_layers.pt (ROWMIN=2, 512 доков, 4 с full_n∈[2,19]):
    doc=232 full_n=13 npos=13 n_av=12  0.95·npos=12.35 → assert False
    doc=323 full_n=16 npos=16 n_av=15  0.95·npos=15.20 → False
    doc=325 full_n=19 npos=19 n_av=18  0.95·npos=18.05 → False
    doc=506 full_n=17 npos=17 n_av=16  0.95·npos=16.15 → False
  Полный r4-прогон (Kaggle-TPU, «один TPU-прогон» по SB5I_CLOSURE_CHECKLIST) падает на doc=232.
  ТЗ §4 прямо просило «явный skip … не assert на весь прогон» — assert остался и бьёт ровно там.
  Чинить: сравнивать со структурно-доступным min(npos, T−ROWMIN−1), либо расширить skip на
  «n_av<2 ИЛИ n_av < 0.95·npos» (с логом). Малый прогон (n_eval_docs≤232; r1–r3 были 5/8/4) не заденет.
Пустые категории: мёртвых присваиваний — нет; guard-перезаписей — нет (gs=gs/2, delta2-where, w*seen —
  композиции, не смерть); деления без защиты — все защищены (where(seen,g,1)/clamp_min/max(·,1));
  «причина X» без замера — нет (causa:923 — факт кода: oracle-хук требует hF_rows==длина среза).
## ИТОГ
A1–A4: все PASS — r4-правки на месте и корректны (REV r4, num=g·δ̂², known-answer независим,
SURE-пилот, skip/PAIRING_REL/meta/Mx.T), гейты GATES_OK (r11-лог, 52 PASS-строки, 0 FAIL, 0 SKIP).
Новый дефект: 1×FATAL (assert n_av≥0.95·npos на коротких доках в analyze) — блокер ПОЛНОГО
r4-прогона (падение на doc=232 из 512); малый прогон ≤232 доков от него не зависит.
Перед полным прогоном правка обязательна; для малого смоук-прогона — по желанию.
VERDICT: FAIL
REVIEW_R5_CODE_A_DONE
