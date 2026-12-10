

All anchors verified. No write-capable tool is available in this session (read/grep/find/ls only), so per the runtime rule the complete artifact is returned below for persistence to `docs/dynamic/TZLAD_REVIEW_R2.md`.

Verification basis (all checked, not assumed):
- **Bridge anchor**: `results/E16s/qp_inj3_transfer_r2.json` → `rel24 = 0.13890801401986022`; TZ gate `0.138908±1e-5` passes with 1.4e-8 margin.
- **V5 arithmetic**: first-order Richardson X̂ = x_f + (x_f−x_c)/(r−1) with r=h_fp16/h_fp32=2¹³ recovers x* exactly on D=C·h — symbolically checked; §7 mock names the corrected divisor (2¹³−1).
- **Data file**: `data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json` exists; glob indeed matches 4 files.
- **fp64 budget**: 0.8e9 × 8 B = 6.4 GB ✓; V2 ρ≥0.8 reachable at n=6 (Σd²≤7, min perm p = 1/720 < 0.05) ✓; eps/significand values ✓.
- **New P1 found**: `fake_quant` (`experiments/e16/e16s_sb2_extract.py:170,175`) uses `scale = max|w_g| / (2^(bits−1)−1)`, i.e. real int step = `c_g/(2^(bits−1)−1)`, not TZ's `2^(1−bits)·c_g` (14% off at bits=4) — and c_g is per-group, so V7's threshold `P(m ≲ h_hand)` has no unique scalar construction.

```
VERDICT: REVISE
sha256 TZ/review: UNCOMPUTED (нет shell в сессии) — родитель обязан снять перед публикацией (п.8).
[R1-P1 V5] ВЫЛЕЧЕНО и непротиворечиво: §4 пара (fine fp32, coarse fp16), r=2^13, делитель (2^13−1),
bf16 вынесен в V5b; формула = стандартная Richardson 1-го порядка (проверено: на D=C·h даёт x* точно).
§7 mock проверяет именно исправленный делитель ⇒ старый 2^7 краснеет. НО: формулировка mock
«попадает в finer-точку» двусмысленна — на D=C·h экстраполяция даёт x*(h→0), НЕ x_fp32; ожидать в
гейте надо x_exact (P2, одно слово).
[R1-P1 glob] ВЫЛЕЧЕНО: §1 точное имя; ls подтверждает: под wiki__Qwen* реально 4 файла, n512 есть.
[R1-P1 h] fp-ось ВЫЛЕЧЕНО: eps 2^-7/-10/-23, significand 8/11/24, отношения 2^3 и 2^13 — верно.
[R1-P2] ВЫЛЕЧЕНО: 6.4G (0.8B×8B ✓)+del fp32 до fp64; dtype-семантика=эмуляция хранения (согласована
с V5); V1 floor SE≤0.10/4-6; V2 ρ≥0.8 достижимо; V3 28 пар+пол≥5; V4 пул+пол≥50; V6a 6→5→4→3;
V6b tie-rule с n_eff<5→UNANSWERABLE. Якорь rel24=0.13890801401986022 из артефакта ⇒ гейт ±1e-5 ✓.
NEW P1 — V7 порог не построим из заявленного: §1 h_int=2^{1-bits}·c_g против fake_quant
(e16s_sb2_extract.py:170,175: шаг = c_g/(2^(bits−1)−1)) — расхождение 14% на bits4; и c_g per-group
(GRP=128, тысячи групп) ⇒ скаляр h_hand для P(m≲h_hand) не определён, а от него зависит Spearman
вердиктного V7. Правка одна строка: h_int := median_g max|w_g| /(2^(bits−1)−1) (или среднее по
группам P(m≤h_g)); для fp-рук h=eps. Та же неточность даёт систематический сдвиг p̂ V1 ~2–4%
(в пределах SE, но лечится той же строкой).
P2 — V7 источник назван «артефакт e16s_e_mesh_r1», при §8 revision r2/trackio e_mesh_r2; по G7 —
..._r2 (одно слово).
P2 — V4 нечем резать: квантиль по m, но трек B (§3) m по позициям генерации не собирает (m только
в треке A, слот-позиции). Строка в §3: сохранять m_fp32 по позициям облака.
P2 — V1 ветка «≥4/6 доков индивидуально в 1±2SE»: у по-докового p̂ нет источника SE (прогон
детерминирован) — зафиксировать bootstrap по позициям либо убрать ветку.
V7 vs V6b: НЕ дублирует (V6b — ранг маржины документа против бита излома; V7 — P_flip против
P(m≲h) по точкам док×бит). Empirical-сторона V7 исполнима из runs[bits*_b*_d*].margin_fp32 +
flip-индикаторов; theoretical-сторона — только после P1-правки.
Ограничение: read-only сессия; не проверялась работа mock'ов в коде (скрипта e16s_e_mesh.py нет).
TZLADR2_REVIEW_DONE
```

Merge verdict: **BLOCK** until the V7 h_hand line is fixed (one line in §1 or §6c); remaining items are one-word/one-line P2 edits.

Ponytail footer: skipped reading THEORY_E_MESH.md r2-side consistency and the cloud-track divergence semantics of f_disc (out of this round's 3 checks); risk: f_disc's position-alignment between two free-running seeds remains underspecified and could surface next round.

---
## ADDENDUM родителя — disposition (все пункты приняты, правки внесены в TZ r3 (TZ_E_MESH_LADDER_R3_END; sha ниже — ПОСЛЕ правок))
sha256 (родитель): 
```
e6d979a1f9f36443f8885b4088110bf85ec96f5ca5316bca43288d9d1fd9d4b9  docs/TZ_E_MESH_LADDER.md
5e1400d16e540ab3318378da9401e04445672a8c8d8a8b8a123f35d4be70d2e8  docs/dynamic/TZLAD_REVIEW.md
```
NEW P1 принят: родитель проверил e16s_sb2_extract.py:170-175 сам — qmax=2^(bits-1)-1, scale=amax/qmax
⇒ шаг=c_g/(2^(bits-1)-1) (bits4: 1/7 vs 1/8 TZ, +14%). Исправлено в §1; V7 переопределён: теор.сторона
по СКАЛЯРУ только для fp-рук (h=eps), для int-рук h_int=median_g(c_g)/(2^(bits-1)-1) с чувствительностью
по среднему_g — зафиксировано ДО данных. P2: mock→x_exact; артефакт V7 → _r2; §3 добавлен сбор m_fp32
по позициям облака (для V4 реза); V1 ветка «≥4/6 по докам» обязана считать SE bootstrap-ом по позициям.
TZLADR2_DISPOSITION_DONE
