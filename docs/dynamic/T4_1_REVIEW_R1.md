# T4_1_REVIEW_R1 — ревью кода T4.1-1 ДО прогона

`VERDICT: PASS`

Объект: `experiments/t4/t4_1_cross.py` (443 строки) против TZ `docs/TZ_add_4-8.md`
v1.6 §4.5 (блок «T4.1-1 — определения, зафиксированные в v1.6» + «Ревизия v1.6-1.1»).

## Проверенные sha256 (все совпали)

- скрипт: `6a90e4aa9069a5c426f86002408f4a46f67fd1ac7a5969a1c8d3bdd64e03f70f` = промту ✓
- TZ: `34a545259f07b9b248dbb8a87b0638f87b8cef3f5842c1cd4ce38e100db0b100` = промту ✓
- пин 1 `gen_layers_qwen.npz` (NPZ_SHA): `f142f297ec16209d1520cf6f4ee46fdd2543b0d73f566a69d93c26771349fdd7` ✓ (константа скрипта = TZ = файл)
- пин 2 `results/e63/t25_ekurve.json` (T25_SHA): `b7f865bc74378abcb1637811d7c09bddde246309cc3bcb68fc99f17cca7a5e6a` ✓
- пин 3 `experiments/e61_70/exp64_A5_thread.py` (A5_SCRIPT_SHA): `c9ecd4e6c6e5a44239777c26552f9baab652db3b848f89ca72d02106568f94f4` ✓
- пин 4 `results/e64/A5_thread.json` (A5_ARTIFACT_SHA): `c5a50dd508d4afaa5ac1035c7d53f9d50c15c5f21b530445fefc356676d814ce` ✓

## Замечания

F3 [MINOR] experiments/t4/t4_1_cross.py:4 — TZ §4.5 заголовок «Кросс-член: три клетки (disk-only)» (кириллическое К); в докстринге скрипта «Kросс-член» (латинское K). Прогон промта `grep -nP "[а-я][a-zA-Z]{2,}|[\x{4e00}-\x{9fff}]"` этот хит пропускает (regex ищет кириллицу→латиницу, здесь латиница→кириллицу) → заменить на кириллическое К.

F4 [MINOR] experiments/t4/t4_1_cross.py:121-124 — TZ §4.5 определяет cos(s_t, r_{t+k}) без фиксации поведения при вырожденном 0/0; код ставит max(‖a‖·‖b‖, 1e-12) в знаменателе (cos→0 на нулевых строках). TZ молчит — не додумывать; на non-degenerate строках влияния нет → зафиксировать предположение в карточке при публикации. NIT (вне F-листа): L240 `np.load(NPZ, allow_pickle=True)` для чисто числовых массивов не требуется — снять флаг.

## Выводы по 4 вопросам

**Q1 (определения).** Реализация дословно TZ v1.6 §4.5: u_unit = строки NPZ[f"{doc}_L23_u"] с row-renorm /max(‖·‖,1e-12) (L243-244; raw NPZ float16 → явный каст float64, потерь нет); сплит — AST-сплайн smooth_ma из exp64_A5_thread.py (L33-35 там: edge-pad w//2, (c[w:]−c[−w:])/w — тождественно формуле TZ; тапы W=16: −8..+7, W=4: −2..+1); C(k,W) — полный симметричный кросс (L114-115); C_dot=C/(T−k); C_cos — mean по парам cos каждой пары; k=1..24, k=W∈{4,16} — дескрипторы, в исходы не входят (meta k_primary/k_descriptor); G8′ с R(0)=Σ‖u_t‖² (=T=384 после renorm) в знаменателе (L152-160). Вычислительных расхождений с TZ нет; замечания — F1, F2, F4 (F2 = отсутствующий assert T=384).

**Q2 (гейты).** G1′: 4 pin-sha256 пересчитаны независимо — 4/4 совпадение (см. шапку). Self-test по правилу 11d реализован в трёх частях: (a) постоянный ряд ⇒ r≡0, C≡0; (b) T=50 R^3 default_rng(0), vec vs naive, k=1..10, W∈{4,16}, критерий относительный <1e-13 со знаменателем max(|vec|,|naive|,1e-30) — формула дословно по ревизии v1.6-1.1 (абс. 1e-14 заменён корректно); (c) нулевой ряд ⇒ 0 без NaN/inf. Логической дыры в знаменателях нет: 1e-30 — только в тестовом критериуме, 1e-12 в cos — F4. Semantics STOP верны по TZ: G8′-нарушение ⇒ SystemExit (L352-354), ok-пул ≠ 36 ⇒ SystemExit (L326-328); atexit-хендлеры исполняются и при SystemExit, так что trackio достанет status=crash.

**Q3 (пул и данные).** loopy-функция дословно A5 (сверено с exp64_A5_thread.py L28 побайтово по смыслу: `bool(max(t25["curves_k1_96"]["real"][n][1:])>0.95) or n in ("wiki_0","wiki_4")`). Независимый пересчёт из t25_ekurve.json + meta NPZ: all=64, ok=36 — совпадает с пре-регом. load_docs: ключи `f"{doc}_L23_u"` ✓, каст float64 ✓, порядок доков — дословно A5-ордер (тот же sort-key по [wiki,math,code,chat]+индекс). allow_pickle=True — NIT (см. F4). `k_range=1` — подтверждённое подозрение, F1.

**Q4 (правила проекта).** trackio в полном составе: name expT4_1cross_r1; t=0 config несёт started_at, device, model, log, md5, revision, script_sha, seed, machine, machine_subrevision (+npz_sha256); stage-точки pins/splin/selftest/load/per_doc/summary; финальная точка status ok|crash с finished_at/duration_s; atexit crash-handler. G7 provenance: meta несёт script_sha + script (путь) + git_commit; артефакт пишется dump_json_atomic. Measurement-only соблюдён: исходы (i)-(iv) не интерпретируются, опубликованы профили C_dot/C_cos (per-doc + медианы ok36/full64) и статус G8′; сравнение с фильтр-нулём — T4.1-2. Mixed-script: 0 хитов по regex гейта + 1 пропущенный regex хит (F3).

## Итог

MAJOR: 0. MINOR: 4 (F1, F2, F3, F4) — ни одно не блокирует прогон; F1/F3 — до публикации артефакта, F2 — желательно до прогона (known-answer на T=384), F4 — фиксация предположения. Определения, гейты, пул и provenance соответствуют TZ и правилам проекта.

VERDICT: PASS

T4_1_REVIEW_R1_DONE
F1 [MINOR] experiments/t4/t4_1_cross.py:415 — TZ §4.5 фиксирует `k = 1..24` (и
`k_range` должно описывать диапазон), но meta несёт `definition["k_range"]=1` —
одноэлементное значение, читающееся как «только k=1». Вычисление не затрагивает
(`k_max=24` и `k_primary` на месте, исходы считаются по всем k=1..24) → заменить
на `"k_range": "1..24"` (или удалить поле, оставив `k_max`+`k_primary`).
F2 [MINOR] experiments/t4/t4_1_cross.py:158 + load_docs — TZ §4.5 фиксирует
«T = 384 строк; 64 дока (4×16)» и «R(0) = Σ‖u_t‖² = T (384)», но в коде нет
known-answer проверки `len(u)==384` / `R0≈384`: если бы строки NPZ отличались,
знаменатель G8′ (R0) сдвинулся бы молча, гейт бы всё равно прошёл. Независимый
пересчёт на фактических данных подтвердил (384,1024) float16 → float64 ✓, 64
дока ✓, но в самом скрипте фикса нет → добавить assert (known-answer по пре-регу)
в load_docs или main.
F3 [MINOR] experiments/t4/t4_1_cross.py:4 — «Kросс-член»: латинская `K` +
кириллическое «росс» = смешанные буквы в комментарии. Команда grep из промта
(паттерн «кириллица→латиница») её НЕ ловит (exit=1, порядок здесь
латиница→кириллица), но правило о смешанных букв нарушено → «Кросс-член».
(Единственное место в файле; `[A-Za-z][а-яА-Я]|[а-яА-Я][A-Za-z]` больше ничего
не нашёл.)
F4 [NIT] experiments/t4/t4_1_cross.py:240 — `np.load(NPZ, allow_pickle=True)`:
для чистых float-массивов pickle не нужен (sample `wiki_0_L23_u` — plain
float16 array, не object). Файл sha-пинен и локален, риск низкий, A5-скрипт
тоже грузит с `allow_pickle=True` → допустимо как есть; при желании —
`allow_pickle=False` для жёсткости.

## Выводы по 4 вопросам

**Q1 (определения).** Реализация дословная: u_unit = строки NPZ[f"{doc}_L23_u"],
row-renorm `/max(norm,1e-12)` (load_docs); s_t = smooth_ma, AST-сплайнированная
из A5-скрипта (ns = np + WIN=16; функция побайтово та же, A5:33); r_t = u_t−s_t;
C(k,W) = Σ_t [⟨s_t,r_{t+k}⟩ + ⟨s_{t+k},r_t⟩]; C_dot = C/(T−k); C_cos — среднее
cos каждой пары; k=1..24, k∈{4,16} вынесены в метаданные как дескрипторы
(k_primary исключает W, k_descriptor=[4,16]) — в исходы не входят. G8′ —
формула TZ с R0 = Σ‖u_t‖². Расхождения только F1 (мета-поле) и F2 (нет
known-answer фиксы T=384).

**Q2 (гейты).** G1′: константы скрипта = TZ = фактические файлы (4/4
sha256sum ✓). Self-test (a): постоянный ряд ⇒ s≡x, r≡0 точно (edge-pad для
постоянного ряда = сам ряд), пороги 1e-15/1e-12 разумны. (b): критерий
`|vec−naive|/max(|vec|,|naive|,1e-30) < 1e-13` — формула дословно из TZ
v1.6-1.1; max(...,1e-30) в знаменателе — задан самими TZ, логической дыры нет.
(c): нулевой ряд, floor 1e-12 в знаменателе cos ⇒ без NaN/inf ✓. Semantics STOP
верны по TZ: нарушение G8′ ⇒ SystemExit («нарушение = STOP (баг счёта)»);
ok-пул ≠ 36 ⇒ SystemExit — допустимо, т.к. 36 — пре-рег known-answer
(независимый пересчёт: ok=36 ✓).

**Q3 (пул и данные).** loopy-функция дословно A5 (exp64_A5_thread.py:28, разница
только в пробелах). Независимый пересчёт по results/e63/t25_ekurve.json:
all=64, ok=36, loopy=28 — совпадает с пре-регом. load_docs: ключи f"{n}_L23_u",
каст float64, порядок доков = порядку A5 (домен wiki/math/code/chat → числовой
суффикс). allow_pickle=True — NIT (F4). k_range=1 — минор (F1).

**Q4 (правила проекта).** trackio: run name `expT4_1cross_r1` ✓; config на
step=0 несёт все 10 полей промта (started_at, device, model, log, md5,
revision, script_sha, seed, machine, machine_subrevision) + npz_sha256 ✓;
stage-точки start/pins/splin/selftest/load/per_doc/summary ✓; финальная точка
status=ok + atexit crash-handler ⇒ status=crash ✓. G7: meta несёт script (путь)
+ script_sha + git_commit, дамп через dump_json_atomic ✓. Measurement-only
соблюдён: исходы (i)-(iv) не интерпретируются, фильтр-нуль не считается.
Смешанные буквы: grep-команда промта — exit=1 (по её паттерну чисто), но
найдено «Kросс» на строке 4 (F3) — паттерн промта не покрывает порядок
латиница→кириллица.

Итог: MAJOR отсутствует; F1–F3 минорные (метаданные/known-answer check/опечатка
в комментарии — ни одно не меняет вычисление), F4 нит. Прогон допустим;
поправки можно внести до r1-прогона (bump subrevision) или зафиксировать
в артефакте как пометки.

T4_1_REVIEW_R1_DONE
