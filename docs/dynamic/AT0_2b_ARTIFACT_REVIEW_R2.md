# AT0_2b ARTIFACT REVIEW R2 (независимое, round 2)

Ревьюер: внешний (prism-reviewer), 2026-11-17. Сcope: закрытие пунктов r1
(docs/AT0_2b_review.md + docs/AT0_2b_review_r3_answers.md), влияние post-run
изменений на численные результаты, статистическая корректность.
Метод: только числа из файлов; пересчёт — из артефакта (store/claim/log), без форвардов.

## 0. Входные файлы (sha256 — фиксация актуальности)

| файл | sha256 |
|---|---|
| docs/TZ_AT0_2b.md | **НЕ СУЩЕСТВУЕТ** (реальный ТЗ: `docs/TZ_add_0-3.md §1.5 T0.2b`, см. store.tz) — см. P2-5 |
| docs/AT0_2b_prereg.md | `008be1db2ee829dc6d4202433305b63b53e6d901aaf762375e69cb9794932321` |
| docs/AT0_2b_review.md | `a59fc436390be4afd07e75ca592962a51030515e8152f95d76e89c8620d503c8` |
| docs/AT0_2b_review_r3_answers.md | `bf6d39111f89a8d481809e2bb8d03f68ed9256f33be28d9908cab978b3851cb6` |
| experiments/AT0_2b_ra_split.py | `eb1c87daa8073897189b8cbd9233ac7649e66671b9f511dcce49b27da1d05400` |
| results/AT0/AT0_2b_RA.json | `1c49f78442fdeb202f1f1a8fd9b9b4d04c2af6e89138d4d537b08f3c4cb1ffaf` |
| results/AT0/AT0_2b_manifest.json | `df6a8b82239e2fc0483113c53960d38542461bb0124e11eaffdfb7900450f903` |
| logs/AT0/AT0_2b_run.log | `6aabcff1033df38bf572cd8af6aa3a24723985b092768e41901f00eb681480d0` |
| results/AT0/store/f339894ff5e71108.json (store) | `502d7326428d2f29191940cb8b353006398f427f23edbd1d21530aab7cf95c5d` |

Сверка хешей: store file sha == manifest `store_file_sha256` ✓; claim file sha ==
manifest `claim_file_sha256` ✓ (claim-файл не тронут после r3-прогона).

## 1. Commit / provenance (пр. 4 промпта: «14788e0 затронул AT0_2b-файлы»)

- Коммиты **14788e0 и 7f4d1c8 отсутствуют в репо** (`git log --all` — не найдены;
  манифест вообще не содержит commit-хешей — только file-sha256, конвенция v2 C7).
  Премисса промпта устарела для этого репо.
- Фактическое состояние: **r3-артефакты (store/claim/manifest/log) существуют только
  в worktree, НЕ закоммичены** (`git status`: M AT0_2b_ra_split.py, M AT0_2b_RA.json,
  M AT0_2b_manifest.json). HEAD = `efb7135` содержит r2-версию скрипта
  (script sha `99ab651f…`) и r2-артефакты.
- `manifest.script_sha256 = e808f73d…` ≠ текущий скрипт `eb1c87da…` ≠ HEAD `99ab651f…`.
  Разница (HEAD→worktree) = два слоя: (a) r3-патч F1–F4/M1–M3 — именно он породил
  r3-артефакты (задокументирован в docstring и r3_answers); (b) «reorg 16.11»-ханк —
  `sys.path.insert(0, …/experiments/at0)` + docstring (переезд AT0-серии в
  `experiments/at0/`; верхние `experiments/AT0_1_accounting.py` и т.п. в git-дереве
  отсутствуют, файлы закоммичены в `experiments/at0/` и tracked на HEAD:
  AT0_1_accounting.py `de305869…`, AT0_2_shape.py `e58b7d19…`).
- **Влияние на ЧИСЛЕННЫЕ результаты: НЕТ.** Доказательство — §3: пересчёт ВСЕХ
  агрегатов (все 15 pool×layer, все числовые ключи, включая bootstrap-CI) функциями
  ТЕКУЩЕГО скрипта из store даёт 0 расхождений с claim. Reorg-ханк — только импортный
  плагинг; данные (npz) и прибор (field.py `bcc607c5…`) зафиксированы в store.meta.
- Риск: r3-числа вне git-истории (утеря worktree = утрата r3); ответка r3 сама
  признаёт: «Коммит — по команде (мастер-список в PLAN)» → P1-1.

## 2. P0-р1 (приоритетные пункты)

### P0-1: n_eff / overlap — реальная overlap-матрица в артефакте?
**В claim и store матрицы нет** (grep «overlap»/«n_eff» по claim, store, лог, пре-рег: 0
вхождений). Но ЧИСЛА вычисляются из артефакта (store.meta: degen_docs=43,
corpus_docs=16; пулы = правила скрипта):
- all_96 = 96 = **37 (primary) + 43 (loopy) + 16 (corpus)** — РАЗБИЕНИЕ;
- попарные пересечения: primary∩loopy = **0**, primary∩corpus = **0**,
  loopy∩corpus = **0** (пересчитано из store.meta, 017.11);
- n_eff-корректировки не требуется: пулы дизъюнктны по построению (primary =
  verified∩nondeg∩non-corpus; loopy = degen), bootstrap внутри пула — per-doc
  (законный cluster-bootstrap); кросс-пульные сравнения тестами НЕ заявлены.
- absent-клетки: n_absent = 2 (own_w0/own_w4 × L1, loopy) — учтено в
  n_cells_present per pool×layer (all_96 L1: 94/96; loopy L1: 41/43; ост. 96/96, 43/43, 37/37).
**Статус: закрыто с оговоркой** — данные в store, явная строка overlap в claim отсутствует
→ P2-1 (одна строка в claim.meta: «pools partition 96 = 37+43+16, pairwise ∅»).

### P0-2: bootstrap CI — пересчитанные? Совпадают с артефактом?
**ПЕРЕСЧИТАНО НЕЗАВИСИМО** (пр. 5 промпта): функции `_boot_ci_joint`/`_pool_stats`/
`_carrier_verdict` извлечены из ТЕКУЩЕГО скрипта (ast), запущены по store
`f339894ff5e71108.json` (480 клеток) с пулами по правилам скрипта и сидами
`9001 + pidx·1009 + L`, где pidx по `sorted(pools.items())` = all_96:0, loopy:1,
primary:2 (B_BOOT=199). Результат: **0 расхождений** по ВСЕМ числовым ключам всех
15 pool×layer (boot_ci_fdc r/a/ratio, boot_ci_contrib, compensation_med/ci95,
все медианы/средние/максимумы shares, rho16-кривые, n_present, frac_dc, вердикты).
Спот-проверка: loopy L1 boot_ci_fdc = r [0.012824171082040925, 0.014329673811553426],
a [0.00032476153347569435, 0.0004747235300859019], ratio [29.1908, 42.8537] —
бит-в-бит с claim. **Статус: закрыто.**

## 3. Таблица пунктов r1 (закрытие)

| ID | sev | суть | файл:строка (текущее) | проверка | статус |
|---|---|---|---|---|---|
| C1 | P1 | contrib = share + ½cross, вердикт по CI | ra_split.py `_carrier_verdict` L378-387 | в коде; boot_ci_contrib пересчитан бит-в-бит | закрыто |
| C2 | P1 | DC у Δh (p_fdc_dh, гейт >0.5) | ra_split.py L172-192 | в артефакте: dh_frac_dc = 0 в 15/15 | закрыто |
| C3 | P0 | CI/n_present (P0-2) | ra_split.py L236-263, L266-330 | §2: пересчёт 0 расхождений | закрыто |
| C4 | P1 | scope null (null_note) | store.meta.null_note | в store/claim: «НЕ ACF-matched» | закрыто |
| C5 | P1 | n_cells_total/present (absent) | ra_split.py L276-283 | all_96 L1 94/96, loopy L1 41/43 — в claim | закрыто |
| C6 | P1 | provenance (decode_probe) | claim.gates.note | decode_probe_status = «skipped» — ЧЕСТНО зафиксировано (venv-регрессия, data_sha256 bit-identical v2/v2.1) → P2-4 | закрыто (с P2) |
| C7 | P1 | hash semantics (v2 C7) | manifest.hash_convention | store/claim file-sha сверены ✓ | закрыто |
| M1(v1) | P2 | energy-additivity гейт | claim.gate_max.energy = 5.28e-16 | ≤1e-12 ✓ | закрыто |
| M2(v1) | P2 | vt_plateau — descriptive | claim.summary | в headline: «живёт в персистентности v_tangent» | закрыто |
| F1 | P0 | reachability-декларация | claim.prereg.reachability | present: RADIAL/ANGULAR недостижимы, CANCELLED_GEOMETRY 15/15, scope-коррекция | закрыто |
| F2 | P1 | radial-диссоциация в primary summary | claim.summary.headline | loopy L1 38/41, 8.2×, p_med 0.015 — совпадает со store/логом; лейблы исправлены (r3_answers) | закрыто |
| F3 | P0 | CANCELLED_GEOMETRY ДО dh-гейта + компенсация с CI | ra_split.py L373-374 (до L375-377); claim.summary.compensation | порядок веток в коде = claim.prereg.verdict_rule; CI пересчитан бит-в-бит | закрыто |
| F4 | P1 | identity_resid + ratio_of_means + note | ra_split.py (fail-loud ≤1e-12), claim.gate_max.identity = 2.84e-14 | пересчёт: identity_resid_* и share_*_mean совпадают; sum(shares_mean) = 1 (через per-cell тождество) | закрыто |
| M1(r3) | P2 | skewed null-медиана в note | store.meta.null_note | present | закрыто |
| M2(r3) | P2 | p_anti (descriptive) | ra_split.py L127-128; store: p_fdc_anti, p_fdc_dh_anti | present per cell; floor 1/200 ✓ (но см. P2-3 про «478/478» в ответке) | закрыто (с P2) |
| M3(r3) | P2 | ratio CI только при CI_low(знам.)>0 | ra_split.py L256-261 | пересчёт: rule не сработал на данных (med_a ≈ 0.9–1.1 > 0) — ratio CI на месте, как в v2 | закрыто |

## 4. Независимая пересчитка (пр. 5) и лог

- **claim↔store: 0/15×~40 числовых ключей расхождений** (метод §2; допуск 1e-12 rel).
- **log↔claim: 15/15 строк** pool×layer совпадают побитно (fdc_R/fdc_A/frac_R/frac_A/
  n_pr/dh_frac/cR/cA/vt_plateau/verdict) — разобрано регуляркой по лог-строкам.
- **delta_d3 / delta_l23: НЕ ПЕРЕСЧИТАНЫ, обоснование** — этих имён нет в артефакте,
  логe, store, ТЗ и пре-реге (grep: 0); слой L3 не входит в LAYERS = {1,5,11,17,23},
  «l23» = только слой L23. Ближайшие аналоги (fdc_dh_med по слоям, vt_plateau_med)
  сверены log↔claim↔store (§4). Если промпт имел в виду метрики другого экспа —
  уточнить имя.
- **Маркер AT0_2B_DONE в логе ОТСУТСТВУЕТ** (`grep -i done` = 0). Хвост лога полный
  (store → written → «gates: ALL PASS») ⇒ молчаливой смерти нет, но маркерная
  конвенция нарушена → P1-2.

## 5. Статистическая корректность (пр. 6)

- **Floor-коррекция**: p = (#{null ≥ obs}+1)/(B+1), p_floor = 1/200 = 0.005,
  B=199 — в пре-реге и коде; p_anti зеркально. ✓
- **Multiple testing**: явной коррекции на 15 pool×layer сравнений НЕТ (порог p<0.05
  per-cell, фиксирован в пре-реге). Presentation честно hedged (per-cell p, медианы,
  dominance — descriptive). Независимая проверка ключевого утверждения «loopy L1:
  38/41 значимо»: P(X≥38 | Bin(41, 0.05)) = **3.34e-46** — робастно к multiplicity.
  Утверждение «значимо в 4 из 5 луповых слоёв» опирается на p_med (медиана — не тест)
  → P2-2.
- **Direction gates**: порядок веток в коде (L368-388) тождествен
  claim.prereg.verdict_rule и ответке r3: not_testable → CANCELLED_GEOMETRY →
  NO_DH_DC → RADIAL/ANGULAR_CARRIER → INCONCLUSIVE. CANCELLED_GEOMETRY — ДО
  dh-гейта, без требования DC (F3) ✓. 15/15 вердиктов воспроизведены пересчётом.
- **Identity-гейт**: per-cell |sr+sa+sc−1| ≤ 1e-12 fail-loud; замер max 2.84e-14 ✓.
- **decode_probe_status = «skipped»** (huggingface-hub 2.4.0, shared venv чужой
  сессии): честно зафиксировано в claim.gates.note + provenance_limited;
  data_sha256 bit-identical v2/v2.1, content-sanity выполнена в v2/v2.1 →
  провенанс-ограничение, не числовая проблема (P2-4).

## 6. Найденные пункты

**P0: 0.**

**P1 (правка, 2):**
1. **P1-1 — r3-артефакты не закоммичены.** Где: worktree (git status: M
   AT0_2b_ra_split.py / AT0_2b_RA.json / AT0_2b_manifest.json; HEAD = efb7135, r2).
   Что: все r3-числа (CANCELLED_GEOMETRY 15/15, compensation 2.1–87.6×, p_anti)
   существуют только в worktree; manifest.script_sha256 (e808f73d) не соответствует
   ни HEAD, ни worktree-скрипту. Почему: риск утери + цитирование чисел вне
   git-истории; дополнительно: `experiments/at0/*` (AT0_1/AT0_2) закоммичены
   2026-11-16 (d6ab76b) — ПОСЛЕ r3-прогона (15.11), так что bit-identity
   «скрипт-вещества r3 ↔ git» для полного re-run не доказана (на ЧИСЛА r3 это
   не влияет — §3; влияет только на воспроизводимость из git).
   Чинить: коммит (скрипт + store + claim + manifest + log + at0/-пин) с фиксацией
   script_sha256 в новом манифесте-пояснении либо обновлением; response r3 уже
   ожидает коммит «по команде».
2. **P1-2 — маркер AT0_2B_DONE отсутствует в логе.** Где: logs/AT0/AT0_2b_run.log
   (grep -i done = 0). Что: хвост лога полный (store/written/gates ALL PASS) —
   не молчаливая смерть, но маркерная конвенция (docs/MARKERS.md) нарушена, а
   история серии уже теряла прогон от RC=0 без маркера. Чинить: `logline("AT0_2B_DONE")`
   в конце main после записи артефактов (одна строка; лог пересобирается при
   следующем детерминированном re-run — клетки не пересчитываются).

**P2 (косметика/провенанс, 5):**
1. overlap-матрица не отчитана в claim (данные в store.meta; ∅-пересечения,
   разбиение 37/43/16 — §2): добавить строку в claim.meta.
2. множественные сравнения (15 pool×layer) без явной коррекции: добавить в
   пре-рег/claim либо Holm на пул-уровне, либо per-pool binomial-тест (для
   loopy L1: 3.34e-46 — уже вычислено ревьюером).
3. r3_answers: «p_fdc_dh_anti = 0.005 в 478/478 present-клетках» — неточно:
   478 = только all_96 (94+96·4); всего present-клеток 876 (478 all_96 + 213 loopy
   + 185 primary). Ошибки в артефакте нет — только в ответном документе.
4. decode_probe_status = «skipped» (см. §5): допустимо, зафиксировано.
5. Премисса промпта uстарела: коммиты 7f4d1c8/14788e0 в репо отсутствуют,
   manifest commit-хешей не содержит; `docs/TZ_AT0_2b.md` не существует (ТЗ =
   docs/TZ_add_0-3.md §1.5 T0.2b). Реальный post-run дельта-вопрос (reorg 16.11 +
   r3-патч) разрешён в §1: влияние на числа — ноль (доказано §3).

## 7. Итог

Числа артефакта подтверждены независимым пересчётом бит-в-бит (15 pool×layer ×
все числовые ключи); все P0/P1/P2 r1 закрыты в коде и артефакте; post-run
изменения (reorg 16.11) на числа не влияют. Остаются два процессных P1
(коммит r3, маркер DONE) и пять P2.

Найдено: P0×0, P1×2, P2×5

VERDICT: REVISE

(Формулировки правок — в §6: (1) коммит r3-артефактов + pin at0/; (2) строка
logline("AT0_2B_DONE") в конце main; P2 — по списку. После (1)+(2) — PASS
без повторного пересчёта: пересчёт уже выполнен и сохранён в этом файле.)

REVIEW_DONE
