# SB11_STEP0_CODE_REVIEW_R1 — внешнее ревью КОДА шаг-0 (статическое + --selftest/--help)

Скрипт `experiments/e16/e16s_sb11_step0_lens.py` (858 строк, committed+clean на HEAD); sha256: `eacfe018f31f0feb351e6aa48c952efb3fc7eeddbae0a7067bc6bc7b532a9b4a`; `--selftest` ALL_PASS RC=0 (Δd_fwd=2.764 / Δchamfer=0.000 — совпадает с самосъёмом пререга §5); `--help` RC=0.

## П1. Гейт пререга ↔ ключ в коде ↔ строка
| пререг §5/§6 | ключ в коде | строка |
|---|---|---|
| G0_quant_known | `G0_quant_known` | 544 |
| G1_determinism / G-determinism(a,b) | `G1_determinism` / `G-determinism_fork_refork` | 588 / 616 |
| G-ident | `G-ident` (+`G-ident_degenerate_cloud`) | 251 (+254) |
| G-forward-a/b/c | `G-forward-a_reversed_branch` / `_b_loop_gt_pass` / `_c_loop_visible_vs_set` | 260/263/265 |
| G-perm-cloud / G-perm-time | `G-perm-cloud_branch_order` / `G-perm-time_point_order` | 269 / 276 |
| G-min / G-fork (форма §2b) | `G-min_on_branch` / `G-fork_recovery` | 738 / 745 |
| G-vs-Q4 / G-monotone-branch | `G-vs-Q4` / `G-monotone-branch` | 762 / 789 |
| G-null / G-align / G-prov / G-collapse / A1 | `G-null_FP_vs_FP` / `G-align_row_offset` / `G-prov_incr_vs_forward` / `G-collapse` / `A1_dose_order` | 706/579/575/711/696 |

В пререге, но не в коде: **нет** (все 14 гейтов формулы §6 + A1 на месте). В коде, но не
заявлены в §5/§6, а попадают в `broken` (L791–794; `known` = все ключи с префиксом G):
`G-S24_head_tie` (L584), `G-min_cloud_le_main` (L704), `G-ident_degenerate_cloud` (L254),
`G-length_T_shorter_tail_unused` (L278), `G-length_T_longer_attaches_last` (L283), `G-dose_order_synthetic` (L288).
`NOT_GATE={G-prov_incr_vs_forward, G-collapse}` (L793) ↔ §6 «в формулу не входят» ✓ (G-prov не-гейт — согласовано).
A1 отдельно (`a1_ok`, L795) ✓. Итог: формула кода СТРОЖЕ §6 на 6 ключей (П3-1).

## П2. Гейт-декорация: что может упасть
Никогда не падают: `G0_quant_known` (фикс-вход [7,−7], dev=0); `G-ident*` (связки → меньший
j ⇒ acc≡0); `G-forward-a/b/c`, `G-perm-*`, `G-length_*`, `G-dose_order_synthetic`
(детерминированы сидом, сейчас pass — застывшие самопроверки реализации); `G-null_FP_vs_FP`
(mean_d_FP≡0 по построению, main∈C_FP); `G-min_cloud_le_main` (d_cloud≤d_main ВСЕГДА —
тождество, удалённое пререгом §5 из r1, всё ещё в вердикте — П2-2); `G-prov`/`G-collapse`
`"pass": True` хардкод (L577/L715), исключены из broken, безвредно.
Могут упасть по делу: `G-align_row_offset` (5×-правило offset 0 против ±1; нет хук-строк ⇒
fail сразу); `G-S24_head_tie` (cos≤1−1e-5; НЕ заявлен в §5/§6 — П2-3); `G1_determinism`/
`G-determinism_fork_refork` (только при не-детерминизме CPU); `G-vs-Q4` (median FP-cloud ≥
median Q4 → fail); `G-min_on_branch`/`G-fork_recovery` (T∈своего облака ⇒ dc≡0; violation
только при argmin-связке двух веток с равными облаками точек либо n_checks=0);
`G-monotone-branch` (prefix-min ⇒ rise невозможен; единств. fail — пустые curves, т.е.
n_branches=0 у всех вопросов, L786); `A1_dose_order` (легитимный fail → S0_LENS_COARSE;
порог max(1,ceil(0.75·n)) = 6 при n=8 ✓ §5).
Случай вне §6: вырожденное облако у ВСЕХ вопросов (§3 называет это «результатом») ⇒
G-min_on_branch/G-fork/G-vs-Q4/G-monotone все fail ⇒ S0_BROKEN_METRIC/ANSWER_NO — разомкнутое решение (П3-2).

## П3. Индексная арифметика
- `plen-1+k` (L393): ВЕРНО — состояние позиции plen−1+k порождает токен plen+k; первый forward generate на всём промпте ⇒ len(hookrows)=m ✓.
- Окно (L594 `hi=min(15, m-2)`): m=2→hi=0 (форк t=0); m=1→hi=−1 ⇒ ПУСТОЙ список кандидатов (нет исключения, нет неверного среза) → n_branches=0, облако={main} (случай §3) ✓; m=0→hi=−2.
- `d_fwd` при m>L: zero-size argmin невозможен (j_prev ≤ L−1 всегда); хвост → v_{L-1}; число из selftest 68.62851103646832 vs manual 68.62851103646834 (|Δ|<1e-12) ✓.
  m=1 работает; `d_cloud` из одной траектории — k=0 ✓; `G-monotone` при n_branches=1 — работает (кривая 2).
- КРАЙ m=0 (мгновенный EOS): `assert m>0` (L232) либо nan из `chamfer_raw` → `clean()` raise → CRASH (П3-3).

## П4. Определения каналов
- Код: S23=qwen_rmsnorm(out layers[22], 1+w[in_ln_23]); S24=qwen_rmsnorm(out layers[23],
  1+w[final_norm]). По замеру diag4 (пререг §2): hs[24] УЖЕ нормирован, и
  to_rms_sphere(out layers[23], γ_final) ≡ hs[24] (cos=1.0, max|Δ|=4.5e-06) ⇒ код =
  исправленное определение r7, двойной нормировки НЕТ ✓. `LAYER_OF_SP={S23:22,S24:23}`
  как индексы МОДУЛЕЙ корректно (hs[i+1]=out(layers[i]), кроме i=23 — замер §2).
- Инкрементальный путь (hook `[:, -1, :]`) и одиночный forward: ОПРЕДЕЛЕНИЕ одно (тот же
  слой, те же γ), но съёмы различимы (cos 0.9988/0.9908, §2) — машина последовательно
  использует одиночный forward для main, веток и плеч (readout); инкрементальный захват —
  только в G-prov/G-align; расхождение опубликовано отдельным числом ✓ (обязан §2).
- БАГ ДОКСТРИНГА: шапка L14 «S24 = qwen_rmsnorm(hidden_states[24], 1+w[final_norm])» —
  СНЯТОЕ r7 определение с двойной нормой; код так НЕ считает. «Побитово» в readout() —
  замеры дают max|Δ|=4.5e-06, не побитово (П3-5).
- γ: оба ключа в tlj_basis.npz (shape (1024,)); ‖γ_S24‖/‖γ_S23‖ = 3.4283 — «×3.43» шапки ✓.

## П5. Утечки памяти/состояния
- `del model` после FP-блока (L632) и после каждого плеча (L669) ✓; хуки снимаются в `finally` ✓.
- `_pts_fp/_branches/_btokens/_pts_Q8/_pts_Q4` попоены до дампа (L803) ✓; публичное rec["branches"] конечно (text ≤120) ✓.
- inf/nan: `float("inf")` в prov_align (default d0/dside) живёт только внутри bool align_pass — в артефакт не идёт; `min_d_main=inf` в G-min_on_branch переведён в None до дампа (L740–742); `clean()` (L452–466) raise на любом не-конечном (allow_nan=False). Путь inf→дамп не найден, кроме nan из пустого chamfer при m=0.
- P3-4: `layers` (L554) держит 2 сабмодуля после `del model` (~2/24 весов); эмпирически ограничено (apismoke peak 7.98G снят этим же кодом).

## П6. Детерминизм и сиды
- SEED=20261218 (L63); gates_metric — собственный default_rng(SEED), глобальный seed не влияет ✓; torch.manual_seed/np.random.seed(SEED) до генераций (greedy, без стохастики — сид формален) ✓.
- `--apismoke`: артефакт → /tmp/sb11_step0_apismoke.json, trackio name +`_apismoke` — реальный трек/артефакт НЕ затирается ✓.

## П7. Числа в коде против пререга §1/§7
- PEAK_EST_GB: код **7.0** (L79) против пререга **8.5** (§7: «PEAK_EST_GB = 8.5 … а не 7.0») — РАСХОЖДЕНИЕ (П2-1).
- MIN_AVAIL_GB=10.0 (L80) ✓; N_Q=8, MAX_NEW=192 (L68–69) ✓; BR_WINDOW=15, N_BRANCH=4, GROUP=128 (L70–72) ✓; модель Qwen3.5-0.8B, bank_v2.json(40), ARMS FP/Q8/Q4 ✓; «186 из 187» — динамический подсчёт ✓ (§1).
- Разомкнутое решение (не P1): поверхность вопроса — пререг §1 «остаётся за решением оператора (18.12)»; код реализует chat-поверхность таблицы §1; лонч до ответа оператора — нет.

## Замечания
**P1 (блокирует прогон):** нет — на ожидаемом пути нет crash'а и ложной науки (selftest ALL_PASS); вход-условие лонча (не баг кода) — решение оператора по поверхности §1.
**P2 (правки до прогона/коммита):**
1. L79 `PEAK_EST_GB = 7.0` → 8.5: пререг §7 явно «не 7.0»; иначе артефакт публикует отклонённое замороженное число (meta.peak_est_gb + trackio config).
2. L704 `G-min_cloud_le_main`: тождество, удалённое пререгом §5 из r1, всё ещё в вердикте (L794); никогда не падает — вред только контрактный; удалить или в NOT_GATE+note.
3. L584 `G-S24_head_tie`: гейт вне §5/§6 входит в `broken` — S0_BROKEN_METRIC возможен вне замороженной формулы; объявить правкой пререга или в NOT_GATE.
4. Mixed-script в самом скрипте: L551 — CJK-иероглифы в комментарии раздела FP; L690 — латинская «e» внутри кириллического слова. G10 покрасит staged-файл; починить до коммита.
**P3:**
1. Шесть лишних гейтов (L254/278/283/288/584/704) в `broken` — строже формулы §6; сейчас детерминированно pass, verdict-neutral, формально вне контракта.
2. Вырожденное облако у всех вопросов ⇒ S0_BROKEN_METRIC при §3 «это результат» — нет пункта в §6; вернуть оператору.
3. m=0 (мгновенный EOS) ⇒ AssertionError/nan ⇒ CRASH.
4. `layers` (L554) не освобождает 2 сабмодуля после `del model`.
5. Доки: шапка L14 (снятое определение S24) и «побитово» в readout() (реально max|Δ|=4.5e-06).
6. `"pass": True` хардкод в G-prov/G-collapse — косметика (исключены из broken).

VERDICT: REVISE
SB11_STEP0_CODE_REVIEW_R1_DONE
