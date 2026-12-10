

All evidence gathered (5 tool calls total). The ladder script `e16s_e_mesh.py` does not exist yet, so this review is pre-execution — the right moment to fix the TZ. Key facts established:

- inj3 script: `DOC_IDX=(14,37,44,3,21,51)`, `texts[i][:180]`, exact file `wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json`, fp32 load, `GRP=128`, arms = layer-selectors excluding embedding, `rel24` field = rel-L2 at slot 24, N1 gate proves bit-exact fp32 determinism.
- `data/calib_pins/wiki__Qwen*.json` matches **4 files** → TZ's glob is ambiguous.
- Mantissa counts: fp16 significand 11, bf16 8, fp32 24 → pair ratios 2³ and 2¹³, never 2⁷.

No file-writing tool is available in this environment, so the artifact is returned complete below for the runtime to persist to `docs/dynamic/TZLAD_REVIEW.md`. I could not run `sha256sum` (no shell) and did not fabricate hashes.

```
# TZLAD_REVIEW — ТЕОРИЯ+ТЗ пара (THEORY_E_MESH.md × TZ_E_MESH_LADDER.md)
sha256 theory/tz (досчитаны родителем):
98a69936b485360d12da5a406322ca7f891cd3675d28b376318d106b9f600d3c  docs/THEORY_E_MESH.md
fe528402e97d922dd53e87dd8cf113f8ef656647c68c35dc5f535a1c001dbe7c  docs/TZ_E_MESH_LADDER.md


VERDICT: REVISE

Q1. ИСПОЛНИМОСТЬ.
Один скрипт физически вменяем: inj3 делает 72 рана за 149 s (~2 с/ран), трек A = 126 TF-
форвардов + fp-руки ≈ ≤10 мин даже при 3× инфло; облако (48 сэмплирующих генераций 32
токена на CPU) — самая длинная часть, может превысить заявленные 10 мин; трек C уже
развязан правилом skipped_fp64 — вшитая разбивка. Обязательной разбивки на скрипты не
требуется. Критические недоговорённости: (а) TZ §4 «~12.8G весов» против THEORY §5-Q5
«~6.4G»; 0.8B×8B = 6.4G — цифра 12.8G ничем не обоснована, и TZ не говорит, заменяет ли
fp64-загрузка fp32-резидент или живёт рядом (это определяет гейт avail≥18G §7 и пик §8).
(б) Semantics dtype fp-рук не задан: «FP: fp16, bf16 (полные)» — веса кастуются в fp16
и обратно в fp32 (эмуляция хранения) или форвард реально в fp16? D различаются, пара
для V5 берётся из этого определения. (в) int-h сетка: TZ даёт только «шаг ∝ 2^-bits»;
константа пропорциональности (max|w_g| по группам) живёт в fake_quant(e16s_sb2_extract),
которую TZ не цитирует; GRP=128 в TZ никогда не переписан — зафиксировать константой.

Q2. ЕДИНИЦА h — блокер к правке.
Явного определения h в единицах в ТЗ нет; есть только оси. Для int-лестницы «шаг ∝
2^-bits» достаточно (константа сокращается в парных отношениях), но для fp-оси H-M2/V5
нужны фактические значения h, и число ТЗ тут неверно при любом счёте мантисс:
significand fp16=11 бит, bf16=8, fp32=24 ⇒ h_bf16/h_fp16 = 2^3, а не «7 бит», а пара
fp32/fp16 = 2^13. «7» — видимо, собственная 7-битная мантисса bf16, попавшая в слот
отношения пары. Минимальная правка (одна строка): h_int := 2^{1-bits}·max|w_g| (или
зафиксировать конвенцию QM inj3: qmax = 2^{bits-1}-1), h_fp по ulp-отношениям 2^3/2^13,
делитель V5 = (2^13-1). Это блокер до прогона: V5 — гейт с известным ответом, а
ошибочный коэффициент в 64× может дать ложный FAIL и по правилу §4 «вся H-M2
понижается до метафоры».

Q3. GATES/мост.
Выборка ИДЕНТИЧНА: DOC_IDX=(14,37,44,3,21,51), texts[i][:180], fp32-загрузка,
fake_quant(bits, GRP=128), arms-селекторы model.layers.{0|12|23} без embedding;
rel24 закреплён именем поля (runs.bits4_b0_d0.rel24, слот 24 = выход последнего блока).
Точность ±1e-5 достижима: N1-гейт inj3 показывает бит-в-бит детерминизм fp32 на этой CPU.
ГДЕ РАСХОДИТСЯ: TZ §1 указывает файл глобом data/calib_pins/wiki__Qwen*.json, который
соответствует ЧЕТЫРЁМ файлам (n4 / n8-min32 / n8-min64 / n512); inj3 читает ровно
wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json. Выбор другого файла ломает
мост. Правка (одна строка): зафиксировать точное имя файла в TZ §1; вторично —
переписать GRP=128.

Q4. V1..V6 — тавтология/статистика (n=6).
V1: «p̂∈1±2SE» может быть зелёным при широкой полосе (у б0 в теории 2.2 разброс r ±0.21)
— зелёный = широкое CI, не согласие. Правка: precision floor SE(p̂)≤0.1 или ≥4/6 доков
индивидуально в 1±2SE.
V2: n=6 Spearman дискретен: ρ>0.9 ⇔ Σd²≤3 из 35 — ветка YES практически недостижима,
NO (ρ<0.5) лёгкая ⇒ вердикт структурно смещён к UNANSWERABLE/NO. Правка: YES при ρ≥0.8
(достижимо) или перечислить достижимые значения.
V3: «P(расхождение двух fp32-сидов)» — пара НЕ задана (8 сидов ⇒ C(8,2)=28 пар),
нет минимума событий; 144 позиции / 3 терцили = 48 ячеек, счётчики флипов могут быть
близки к нулю ⇒ F/G нестабилен. Правка: G = среднее по всем 28 парам + ≥5 событий в
терцили, иначе UNANSWERABLE.
V4: f_disc по позиции из 8 сэмплов — малая биномиальная; отношение шумных малых
частот. Правка: частоты по ПОУЛИРОВАННЫМ счётчикам (события/позиции) с полом ≥50
событий в квантиле.
V5: тавтология не та — калибровка неверна (Q2); правка = верный r = 2^13.
V6: «b23: 6.5→3» — опечатка (должно быть 6→5→4→3); V6b «бит, где excess впервые >0.05»
не определён, если ни разу не >0.05 ⇒ нужен tie-rule (исключить док / бит=∞);
«n=6 → только направление» честно помечено.

Q5. РАЗРЫВ теория↔ТЗ.
Теория §6 — «доля горящих позиций ≈ P(margin ≲ h)», положение излома задаётся CDF
margin-порогов — НЕ измеряет ни один V; V6b меряет только ранковую корреляцию
медианного margin с битом излома. Но данные для прямого замера СОБЕРУТ треком A (§2c:
m_fp32 по позициям + argmax-flip[m] по рукам + h по битам) ⇒ закрыть disk-only из
собственного артефата прогона: P_flip(документ, рука) vs эмпирическое P(m≤h) — ноль
новых прогонов. Файл/поле: runs[bits*_b*_d*].margin_fp32 + flip-индикаторы (будущий
артефакт e16s_e_mesh_r1). НЕ UNCOVERED — несъеденное поле. Вторичный разрыв: тест H-M3
из теории («подгонка по b12 ⇒ предсказание кривых b0/b23; остаток = не-margin») в V3
отсутствует (V3 тестирует G→F); если H-M3 закрывать по её пре-рег тесту — добавить
строку arm-prediction в TZ.

TZLAD_REVIEW_DONE
```

## Review
- **Correct (evidence)**: TZ faithfully inherits inj3 sampling/arms/readout (script `DOC_IDX`, `GRP=128`, `fake_quant` import, N1 determinism gate); budget/memory discipline (§7/§8, skipped_fp64 rule) is sound; H-M3 "one character" is genuinely discriminated by the matmul-vs-softmax operator comparison in §6.
- **Findings**:
  - **P1** — TZ §4 V5 Richardson coefficient `r=2^7` is wrong under every mantissa convention (fp16/fp32 = 2¹³, bf16/fp16 = 2³); §4 text (pair bf16/fp16) contradicts its own formula (pair fp32/fp16). A 64×-wrong coefficient in the *known-answer gate* can force a false FAIL that, per §4, demotes all of H-M2. Fix before writing the script.
  - **P1** — TZ §1 data file given as glob `wiki__Qwen*.json` matching 4 files; inj3 reads exactly `wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json`. Bridge `rel24=0.138908±1e-5` breaks under a wrong pick. Pin the filename.
  - **P1** — No explicit unit definition of `h` (Q2): int-axis proportionality constant delegated to an uncited helper; `GRP=128` never restated.
  - **P2** — TZ §4 "12.8G" fp64 weights vs THEORY §5 "6.4G" (0.8B×8B); fp-arm dtype semantics (cast-and-back vs actual fp16 forward) unspecified; V1 wide-band tautology floor; V2 Spearman thresholds unreachable at n=6; V3 undefined seed pairing + no event floor; V4 per-position small-binomial ratios; V6 "6.5→3" typo and missing tie-rule; theory §6 margin-CDF prediction has data collected (§2c) but no V consumes it; H-M3's pre-registered b12→b0/b23 test absent from V3.
- **Verdict**: **REVISE** (matches file). The P1 items are one-line TZ edits, all fixable in TZ r1.5 before `e16s_e_mesh.py` is written — no runs needed yet.
- **Limitation**: sha256 lines marked UNCOMPUTED — this review session has no shell access; supervisor should run `sha256sum docs/THEORY_E_MESH.md docs/TZ_E_MESH_LADDER.md` and paste the values into the file header before treating the review as final. I did not read `results/E16s/qp_inj3_transfer_r2.json` (outside the TZ's permitted file set), so the literal value 0.138908 is taken on faith from the TZ; it should equal `runs.bits4_b0_d0.rel24` in that artifact.

Ponytail footer: skipped reading `e16s_sb2_extract.fake_quant` internals (TZ forbids it; only confirmed existence via the inj3 import) — risk: per-group step constant may deviate from "∝ 2^-bits" if the helper normalizes differently. Did not verify the 0.138908 bridge value against the artifact — risk: if it was mis-copied into the TZ, the gate fails for reasons this review couldn't see.

---
## ADDENDUM родителя — disposition (правки ВНЕСЕНЫ в TZ r2 в этом же круге)
P1 приняты и вылечены в TZ r2 (docs/TZ_E_MESH_LADDER.md, TZ_E_MESH_LADDER_R2_END):
- V5 r=2^7 → 2^13 (пара fp32 fine / fp16 coarse; сверено родителем np/torch: eps f32/f16=2^-13,
  bf16/fp16=2^3); в §7 добавлен Richardson-mock гейт, проверяющий ИСПРАВЛЕННЫЙ делитель до данных.
- Глоб wiki__Qwen*.json (4 файла) → точное имя n512; GRP=128 переписан константой в ТЗ.
- Единицы h заданы (ulp dtype 2^-7/-10/-11... /int 2^{1-bits}·c_g; ось int не сопоставима с fp по абс. h).
P2 приняты: 12.8G→6.4G (del fp32 пред fp64); dtype-семантика fp-рук = эмуляция хранения (каст fp16→fp32
обратно, форвард fp32); V1 GREEN-ловушка (SE(p̂)≤0.10 ИЛИ ≥4/6 доков); V2 YES ρ≥0.8 (достижимо);
V3 пара сидов = 28 пар + пол ≥5 событий; V4 пул-счётчики + пол ≥50; V6a опечатка 6→5→4→3; V6b tie-rule
(док без изгиба → искл., n_eff<5 ⇒ UNANSWERABLE). Q5 разрыв закрыт новым V7 (прямой P_flip vs P(m≲h)).
Мост rel24=0.138908014 — сверен родителем с runs.bits4_b0_d0.rel24 артефакта (не на веру).
TZLAD_REVIEW_DONE (закрыто родителем)
