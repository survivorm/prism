# AT8_3 review r2 — TZ v1.6 + машина at8_3-r2 + disk-only реанализ (INSERTION_ONLY)

Промт: `docs/dynamic/orch/AT8_3_review_prompt_r2.md`. Ревью **disk-only** (python-пересчёты
из стора, модель не запускалась). Проверены: `docs/AT8_3_TZ.md` v1.6,
`experiments/at8/AT8_3.py` (at8_3-r2, на диске == HEAD, `REVISION = "r2"`),
`results/AT8/AT8_3_LOCALIZATION_store.json` (72.2MB, gitignored, sha `0c9e73099d74d927…`),
claim r2 `results/AT8/AT8_3_LOCALIZATION.json` (sha `ff7d40638a6de2bd…`),
claim r1.1 `…_LOCALIZATION.r1.1.json` (sha `8194f052b5d8d8cf…`), claim r1
`…_LOCALIZATION.r1.json` (sha `cb184523c11c8d66…`), манифест
(`0d0e35875473b333…`), смоук (`SMOKE_PASS`), R2-store (sha `78419a69a2edbc76…`),
`docs/AT8_3_results.md` (секция «Реанализ r2»), `docs/AT8_3_review_r1.md` (PASS, F1–F4),
`docs/AT8_3_review_r1_answers.md`, `logs/AT8/AT8_3_run.log` (RUN_RC=0), `PLAN.md` (AT8_3).

## 1. Самостоятельность вердикта r2 — пересчёт ИЗ СТОРА (claim не читался)

Независимая reimplementация формул TZ v1.6 (§7/§8/§9/§12.2) + прямой запуск
committed-машины (`analyze_3`/`verdict_tree`, disk-only, без записи файлов).
Оба пути дают **одни и те же числа**, bit-exact с claim r2.

**S7a (TZ v1.6 §8, позиционный).** δ_min(16, L, d) = p95 A_null по докам с D_doc ≥ d
(numpy linear) — пересчитан из стора; для каждого дока/слоя ∃ d ∈ [0,31] с
A_rand(d) > δ_min(16, L, d); док ≥3/4 слоя; PASS ≥12/16:
- **13/16 PASS** (claim: 13/16 ✓). Per-doc булевы — bit-совпадение с claim (16/16 доков,
  64 булева). Слабаки ровно как в промте/доках: **wiki_2 3/4, code_1 1/4, chat_0 2/4,
  chat_3 2/4** ✓.
- Клеточная диагностика (results-док «d=0..3 — 35/17/17/12 из 64; d=4 — 4/64»):
  пересчёт **35/17/17/12/4** — точное совпадение ✓.

**S7b (zона за хвостом, d ∈ [4,31]).** **9/16 FAIL** (claim: 9/16 ✓); проходящие ровно:
chat_1, code_0, code_2, code_3, math_0, math_3, wiki_0, wiki_1, wiki_3. Per-doc —
bit-совпадение с claim ✓.

**Дерево (TZ v1.6 §9).** S7a PASS + S7b FAIL → **INSERTION_ONLY** (случай 2).
Случай 1 (¬S7a) НЕ срабатывает (S7a passed); случаи 3–6 **недостижимы** — дерево
возвращает на случае 2 (проверено и в коде `verdict_tree`, и пересчётом).
Теги = {} (claim ✓). Приоритет в коде: INSENSITIVE_CELL → INSERTION_ONLY → DOSE_MIXED →
NOT_LOCALIZED → LOCALIZED → NOT_RESOLVED — совпадает с TZ §9 ✓.

**Статусы per (док, доза, слой) и frac.** NO_RESPONSE/PERSISTENT/LOCALIZED (окно m+1=9
позиций ≤ floor, приоритет NO_RESPONSE) пересчитаны: **np = 0/0/0/0, nl = 0.875/0.875/1.0/1.0**
— bit-совпадение с claim ✓ (и с results-док «nl(n) = 0.875/0.875/1.0/1.0, np(n) = 0» ✓).

**Bootstrap (TZ §10, B=2e5, seed 0).** Doc-bootstrap пересчитан: persist/localized
(point, lo, hi, basic×2) и ξ-медиана (point/CI/basic) на всех 4 дозах — **точное
bit-совпадение** с claim (сравнение по элементам) ✓.

**Вторичные метрики.** I(n) медианы **56.5841/59.6909/63.5581/66.7826** (per-doc —
совпадение) ✓; A_max **1.149447 (code_0, L23, d62) / 1.235452 (math_1, L6, d1) /
1.131721 (wiki_3, L6, d1) / 1.170498 (math_1, L11, d1)** ✓; qsat: n_saturated = 0,
**n_capture_ge_half = 0** на всех дозах ✓; δ_global — bit-совпадение ✓.
**Claim r2 и claim r1.1 идентичны по ВСЕМ аналитическим полям** (np, nl, ci, a_max,
qsat, I, delta_global, exchange) — подтверждает «disk-only: те же функции над тем же
стором» ✓.

## 2. Провенанс цепочки r1 → r1.1 → r2

- `sha256(store)` = `0c9e73099d74d927f374498ef985f952a4e6f990748dfab4e1c5686ec5c55823`
  = claim r2 `store_sha256` = манифест `store_sha256` = бэкап
  `/data/prism_backups/at8_3/AT8_3_LOCALIZATION_store.json` ✓ (бэкап проверен).
- `prev_claim(r2)` = `8194f052…` = `sha256(claim r1.1)` ✓; `prev_claim(r1.1)` =
  `cb184523…` = `sha256(claim r1)` ✓; sha обоих файлов на диске сверены ✓.
- Манифест sha `0d0e3587…` = claim r2 `manifest_sha256` ✓. R2-store sha `78419a69…`
  = пин в машине/манифесте ✓.
- Store НЕ перепускался: `__config__` — `script_sha 816f48d4…` (r1-скрипт),
  `revision r1`, `mode full`, seed 0, attn sdpa, `n_fwd_total = 239` (224 + 14
  S_cross_store + 1 S9 — совпадает с логом), `cross_store_ok = true` (14/14, по 15/15
  рядов bit-identical), `s9: bit_identical, max_rel = 0.0`. Claim r2 `mode = reanalysis` ✓.
- **Вердикт v1.5 не пересчитывался задним числом:** пересчёт v1.5-теста
  (глобальный max: max_{d≤31} A_rand > max_{d'} δ_min) из ТЕКУЩЕГО стора даёт
  **8/16, per-doc — bit-совпадение с claim r1.1** → INSENSITIVE_CELL по правилам v1.5
  для этого стора остаётся истинным ✓ (AGENTS п.10: оба вердикта опубликованы,
  правило решения не менялось задним числом).
- Цепочка в git: r1 (cb184523, коммит 36c6f7f, файл `.r1.json`) и r1.1 (8194f052,
  содержимое закоммичено как `AT8_3_LOCALIZATION.json` в 66679a2) — в git.
  **См. F1: claim r2 (ff7d4063) и файл `.r1.1.json` в git НЕ закоммичены.**

## 3. Машина == TZ v1.6 (буквально)

- **S7a/S7b:** локальное сравнение на одной d (`A_rand(d) > dmin["16"][L][d]`),
  D-фильтр пола (δ_min по докам с D_doc ≥ d, `np.percentile` — linear), ≥3/4 слоя
  (`POS_LAYERS_MIN = 3`), ≥12/16 (`POS_DOCS_MIN = 12`), отрезки [0,31]/[4,31]
  (`POS_D_MAX = 31`, `POS_POST_EDGE_MIN = 4`) — все константы и формулы совпадают с
  TZ v1.6 §8 ✓.
- **Дерево:** порядок случаев и условия (np/nl ≥ 0.5, ≥2/4 доз; DOSE_MIXED — оба
  условия) — совпадает с TZ §9 (включая граничную арифметику v1.2) ✓.
- **Синтетика 8/8:** `--test-synth` запущен (без модели) — `SYNTH_8_8_PASS`
  (LOCALIZED / PERSISTENT→NOT_LOCALIZED / NO_RESPONSE→BELOW_RESOLUTION /
  INSENSITIVE_CELL / INSERTION_ONLY / LAYER_INCONSISTENT→NOT_RESOLVED / DOSE_MIXED /
  NOT_RESOLVED+WIDE_CI 8/16-vs-7/16) ✓ — TZ v1.6 §14.5.
- **Смоук-критерий (TZ v1.6 §14.3):** позиционный weak (∃ d ∈ [0,31] A_rand(d) >
  δ_min(16, L, d) на ≥2 слоях смоук-дока) — реализован в коде (`sum(okl.values()) < 2`);
  пересчёт из стора на 2 смоук-доках (δ_min по 2 докам): wiki_0 4/4, math_0 4/4 —
  совпадает со смоук-файлом (`pos_control_weak`, `SMOKE_PASS`, `pos_control_weak_ok`) ✓.
- **Обменный тест (§12.2):** формула verbatim (группы A/B, PERM3×PERM3 = 36, near =
  p90|·| первых 16 позиций 64-позиционного post-окна cut+9n, L23, MC 20000 seed 0,
  p = (1+count)/(MC+1), MC-индексация `T[arange, idx].mean(1)` + shape-assert) ✓.

## 4. Exchange test — пересчёт из двух сторов (confirmatory №1)

Verbatim-формула из AT8_3-стора (round-6 ряды) + R2-стора; name_map = 9 доков по тексту
(store `__config__.exch_name_map`: wiki_0–3, math_1→math_0, code_1→code_0, code_3→code_1,
chat_0, chat_1):

- REP (n16/cos_raw, 36 перемаркировок): **T_obs = 0.01955255555555556** (full-precision
  совпадение), **p_ge = 0.3180841** (пересчёт 0.31808409579521024); null mean/sd/max =
  0.000148/0.040472/0.164764 ✓; per-doc p [0.3243, 0.8378, 0.2432, 0.4324, 0.0541, 0.6486,
  0.6486, 0.4595, 0.3514] ✓; sign-test **6/9**, p = 0.253906 (точный биномиальный) ✓.
- PHR (n2/norm_delta, 9 пар): **T_obs = 2.5693375555555553** (full-precision),
  **p_le = 0.8778061** (0.8778061096945152); null mean/sd/min/max = 1.982437/0.492724/
  0.426591/3.224693 ✓; per-doc p [0.9, 0.4, 0.4, 0.9, 0.2, 0.3, 0.6, 0.6, 0.8] ✓.
- Исход: **NOT_CONFIRMED** (оба p > 0.025) ✓. **Bit-совпадение с r1**: все поля
  exchange в claim r2 == claim r1.1 ✓ (данные не менялись).

## 5. Диагностическая честность

- TZ v1.6 §16: «`INSERTION_ONLY` ≠ `LOCALIZED`: затухание A_spec до floor-уровня —
  отсутствие loop-specific сигнатуры, а не локализация информации» — в файле ✓.
- Results-док НЕ заявляет механизм: «вопрос локализации не решён; метрики — диагностика»,
  «Никаких заявлений о механизме эффекта лупа (A_spec ~ A_null по масштабу —
  различение не показано)» ✓.
- «Loop-specific сигнатуры нет» — только в пределе A_spec ~ A_null: пересчёт (L23, n16,
  медианы по докам): d[4..31] — A_spec 0.3113 vs A_null 0.3144; d[8..31] — 0.2963 vs
  0.2982; d[16..31] — 0.2785 vs 0.2764 (разница ≤ 0.02 на всех отрезках; в
  floor-нормированном смысле оба ~0.61×floor на всём хвосте) — утверждение верно
  на данных стора ✓.

## 6. Числа results-дока, секция «Реанализ r2» — сверка по одному

| число в доке | пересчёт | статус |
|---|---|---|
| S7a 13/16 PASS; слабаки chat_0 2/4, chat_3 2/4, code_1 1/4, wiki_2 3/4 | 13/16; {chat_0: 2, chat_3: 2, code_1: 1, wiki_2: 3} | ✓ |
| S7b 9/16 FAIL | 9/16 | ✓ |
| различение rand/floor: d=0..3 — 35/17/17/12 из 64; d=4 — 4/64 | 35/17/17/12/4 | ✓ |
| «A_spec затухает как A_null: 0.66→0.29 vs 0.80→0.29, L23 n16» | головы = медианы A(d=0): 0.6594 / 0.8044 ✓; хвост «0.29» — см. F2 | ≈ (F2) |
| nl = 0.875/0.875/1.0/1.0, np = 0 | совпадает | ✓ |
| p_ge = 0.3181, p_le = 0.8778, bit-совпадение с r1 | 0.3180841 / 0.8778061; r2 == r1.1 | ✓ |
| смоук r2: SMOKE_PASS (weak 2/2 × 4/4, синтетика 8/8) | файл: SMOKE_PASS, 2/2 × 4/4, synth true; --test-synth 8/8 | ✓ |
| claim-цепочка r1/r1.1/r2 (машины, TZ, вердикты, sha) | сверено (см. §2) | ✓ (git-статус — F1) |
| I(n) 56.58 → 66.78; A_max; n_capture_ge_half = 0 | совпадает | ✓ |

## 7. Гигиена

- **CJK-гейт** (изменённые r2-файлы: TZ v1.6, машина r2, results, claims, смоук, манифест,
  лог, answers r1): `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"` — **чисто** ✓.
- **json.dump:** все артефакты пишутся через `tools/artifact_io.dump_json_atomic`
  (`allow_nan=False`, атомарная замена) ✓; стора-финитность проверена (все A_*/q/Q/capture
  и series конечны, длины == D+1 / T+Ln−2 / T+Ln−1, A_rand только n16 — 16 доков,
  224+14+1 fwd) ✓.
- **Маркеры:** это ревью завершено строками `VERDICT: …` + `REVIEW_R2` (в конце файла).
- Смоук-файл не содержит поля revision — атрибуция «r2» по mtime (27.11 01:36, после
  TZ v1.6) + wall_s 425→241 + синтетика текущей машины 8/8 (F4).

## 8. Находки

### F1 (MAJOR) — git-состояние не совпадает с опубликованной цепочкой

Коммит 66679a2 («claim r2 ff7d4063 (prev → r1.1 8194f052 → r1 cb184523)») **не содержит**:
- `results/AT8/AT8_3_LOCALIZATION.json` в версии r2 (ff7d4063) — в HEAD лежит
  **содержимое r1.1-claim** (INSENSITIVE_CELL, 8194f052); r2-claim — только на диске
  (git status: `M`);
- `results/AT8/AT8_3_LOCALIZATION.r1.1.json` — **untracked** (создан reanalysis'ом
  os.replace 27.11 01:41, после стадирования индекса);
- `results/AT8/AT8_3_LOCALIZATION_smoke.json` в r2-версии (wall_s 241; в HEAD — 425,
  r1-смоук).

Последствия: свежий клон на 66679a2 **не содержит** опубликованный INSERTION_ONLY-claim,
на который ссылается закоммиченный results-док («claim r2: … (at8_3-r2, sha
ff7d40638a6de2bd…; prev → r1.1 8194f052…»), и не содержит файл `.r1.1.json` цепочки
(само содержимое r1.1 в git есть — как HEAD-версия главного claim-файла; цепочка
«файл → sha» в git неполная). Данные не теряются (стор — источник, бэкап в /data
сверен по sha; claim воспроизводим reanalysis'ом committed-машины — проверено этим
ревьюем), но AGENTS п.10 («все опубликованные вердикты остаются в доках») требует
версионированного claim-артефакта.

**Требуемый фикс (единственный для PASS, без перепуска, без модели):** закоммитить три
файла в текущем виде: `results/AT8/AT8_3_LOCALIZATION.json` (ff7d4063),
`results/AT8/AT8_3_LOCALIZATION.r1.1.json` (8194f052),
`results/AT8/AT8_3_LOCALIZATION_smoke.json` (r2, wall_s 241). Store остаётся gitignored
(sha зафиксирована в манифесте/claim + бэкап /data — проверено).

### F2 (MINOR) — агрегация «0.29» в results-доке не воспроизводится

«A_spec затухает как A_null: 0.66→0.29 vs 0.80→0.29, L23 n16» (results-док §Реанализ
r2; TZ v1.6 §18.2 не содержит этих чисел). Головы точны как медианы по докам A(d=0)
(0.6594 / 0.8044), но хвост «0.29» не воспроизводится ни одним естественным
агрегатом: d[4..31] → 0.3113/0.3144; d[8..31] → 0.2963/0.2982 (ближайший); d[16..31] →
0.2785/0.2764; по точкам d=31 → 0.2316/0.2596. Качественное утверждение (A_spec
затухает до уровня A_null) верно при любом агрегате (разница ≤ 0.02). **Рекомендация:**
в results-доке подписать агрегацию (напр., «медиана A(d=0) → медиана A(d∈[8,31])»)
или заменить на воспроизводимые 0.31/0.31.

### F3 (INFO) — правка машины после реанализа

mtime `experiments/at8/AT8_3.py` (27.11 01:47:56) позднее reanalysis (01:41:28) и
смоук-прогона (01:36): финальная правка r2-скрипта была до коммита (01:49), но после
записи claim. Проверено: **committed-машина bit-exactly воспроизводит claim**
(`analyze_3` + `verdict_tree` запущены: verdict, tags, pos_control, np, nl, ci, a_max,
qsat, delta_global, I, exchange — все поля совпадают с claim r2), т.е. правка не
изменила аналитику. Зафиксировано для провенанса-полноты.

### F4 (INFO) — смоук-файл без поля revision

`AT8_3_LOCALIZATION_smoke.json` не несёт machine/revision; «r2» выводится из mtime +
wall_s + синтетики. Поле `revision`/`machine` в смоук-файле уберёт неоднозначность
(для r3-смоку было бы критично).

## ИТОГ

Вердикт **INSERTION_ONLY** полностью подтверждён пересчётом из стора: S7a 13/16 PASS +
S7b 9/16 FAIL (per-doc — bit-совпадение с claim), дерево даёт случай 2 (случай 1 и
случаи 3–6 не срабатывают), вторичные метрики и обменный тест (NOT_CONFIRMED,
T_obs/p bit-exact) — bit-совпадение с r1. Машина at8_3-r2 исполняет TZ v1.6 буквально
(S7a/S7b, δ_min, дерево, синтетика 8/8, смоук-критерий, exchange verbatim). Цепочка
провенанса r1 → r1.1 → r2 верна (sha-сцепление, store — факт r1-скрипта, mode =
reanalysis, store не перепускался, v1.5-вердикт не пересчитывался — пересчёт v1.5-теста
даёт те же 8/16). Диагностическая честность соблюдена. Найдено 1 MAJOR (F1: r2-claim,
`.r1.1.json` и r2-смоук не закоммичены; закоммиченный results-док ссылается на
артефакт, отсутствующий в git — чинится одним коммитом 3 файлов, без перепуска),
1 MINOR (F2), 2 INFO (F3/F4). Блокеров по данным нет.

VERDICT: REVISE

REVIEW_R2
