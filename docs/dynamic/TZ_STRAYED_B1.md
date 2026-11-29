# TZ STRAYED B1 — E-2: argmin-стабильность (только после S1)

**Ревизия v1.2** (2026-11-29): применено TZ-ревью R2 (REVISE): M-1
(остаток MAJOR-1: §3 `weight_path_alive` → `weight_path_dead` + полный
путь — закрывает M-1 и N-1), M-2 (правило агрегации bridge_min: та же,
что базовый argmin — по 4096 позициям), N-2 (опечатка «kэша» → «кэша»).
**Заметка о машине (2026-11-29, после R3 PASS + артефакт-ревью):**
machine_subrevision r1 → **r4** — r1 дал 2 краха (cross-check fp64-vs-fp32
 tol 1e-5; KeyError cand_idx), r2 — вердикт-баги отчёта (n_layers_pass_floor
считал len, а не Trues; f-string с литеральными скобками в summary), r3 —
фиксы отчёта, r4 — вычищен мёртвый код (datetime-импорт, pos_t — по
артефакт-ревью, AGENTS п.9). Пер-слоевые числа бит-идентичны r2/r3
(детерминированный стрим). Правила решения (§2) не менялись. Run name:
`e2_argmin_stability_r4`.
Предыдущая: v1.1 — TZ-ревью (REVISE): MAJOR-1
(S1B verdict = `weight_path_dead`, не alive; обоснование uniform через S1-
primary_arm), MAJOR-2 (критерий min-vs-floor в ЕДИНЫХ единицах bridge),
MINOR-1 (вердикт-правила квантифицированы: flip_rate ≤ 0.2, ≥3 из 5),
MINOR-2 (правило агрегации argmin: argmin среднего gap по позициям +
tie-break), MINOR-3 (окно 4 кандидатов шире окна E-2 — 3, помечено),
MINOR-4 (источник E в provenance), NIT-2 (git diff --numstat в приёмке).
Runbook: `docs/dynamic/STRAYED_RUNBOOK.md`, задача B1 (№20). Карточка E-2
(`docs/strayed_experiments.md`): «лучшая пара слоёв решена внутри нуля/шума;
K=8 ниже порога сходимости». S1/S1B — выполнены (S1:
`results/_audit_checks/s1_self_bridge.json`, primary_arm = **uniform**; S1B:
`s1b_weight_path.json`, verdict = **`weight_path_dead`**).

## 0. Суть и границы
E-2 (cross-model 4B→0.8B, N=3, K=8) утверждает «минимум в каждом окне — у
пропорционального партнёра». Карточка E-2: argmin при K=8 **не установлен** —
сдвиг уровня от K=8 к K=64 (0.056) в 9× больше маржи L24 (0.0062). Рекомендация
E-2: дешёвая проверка стабильности argmin при K∈{8,32,64,256} + bootstrap по
сэмплам, **с фиксированным U128-базисом и равными весами** (не машина E-4, она
меняет базис и веса одновременно).

B1 выполняет эту проверку **по полю S1** (откалиброванная self-bridge-метрика,
0.8B, jcache exp27b — disk-only, без forward).

### Критический выбор интерпретации (явный, для ревью)
E-2 — cross-model (4B-якорь → 0.8B-окно). B1 — «по полю S1» (self-bridge,
одна модель 0.8B). **Кросс-модельная версия требует новых 4B cross-model
Якобианов, которые НЕ кэшированы** (проверено: jcache = single-model 0.8B;
прецедент A2 — новый 4B forward → Kaggle, решение заказчика). Поэтому B1 —
**disk-only reanalysis на self-bridge**: стабильность argmin «лучшей пары
слоёв» (cross-layer в одной модели) при K-свипе + bootstrap по документам.
Кросс-модельная версия E-2 — **отдельная Kaggle-задача** (не в B1; в сводке —
spec, как в A2). Ограничение честно отражено в артефакте/сводке.

## 1. Фактические исполняемые правила
- `machine = "e2_argmin_stability"`, `machine_subrevision = "r1"`.
- Данные: jcache exp27b, слои {6,12,18,22,23},
  `/data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt`;
  4096 позиций = 4 домена × 8 доков × 128 t; `JR[(dom,doc,t)] = (128,1024)`
  (J-строки по U128-токенам), `P128[(dom,doc,t)] = (128,)`; U128 — фиксированный
  128-токенный базис (из кэша). Модель 0.8B (D=1024, V=248320).
- Метрика: `jacobian_gap` из `prism/bridge.py` (тот же, что S1) —
  per-row p-взвешенный (1−cos) gap; `bridge = 1 − gap`. **Равные веса**
  (runbook E-2 rec): `probs` = uniform по выбранным K токенам (НЕ P128-softmax).
  Обоснование: S1B verdict = **`weight_path_dead`** (shuffled_probs
  t = −32.35/−108.64 — веса НЕ несут сигнала, правило ≥3·SE не выполнено в
  каждом базисе) ⇒ по правилу S1 (dead → primary = uniform) uniform —
  primary-арм; S1-пол сам посчитан в uniform-арме
  (`s1_self_bridge.json` meta.primary_arm = "uniform") ⇒ метрика B1
  напрямую сопоставима с полом S1.
- **K-свип**: K ∈ {8, 32, 64, 128} — подмножество U128-токенов размера K,
  **равные веса**. (K=256 недоступен — в кэше только 128 U128-токенов; это
  ограничение, не баг. Порог сходимости E-4 = K≥32 — K=64/128 его покрывают.)
  Выбор K-подмножества — **детерминированный**: первые K строк U128 (порядок
  кэша), один и тот же для всех (dom,doc,t) и слоёв (фикс. базис).
- **Пары слоёв (argmin)**: для каждого (dom, doc, t) и каждого якорного слоя
  `l_a` ∈ {6,12,18,22,23} — кандидатов `l_b` ∈ {6,12,18,22,23}, `l_b ≠ l_a`:
  self-bridge gap `g(l_a → l_b)` по J-строкам того же (dom,doc,t) на двух слоях
  (J-строка слоя l_a как «large», слоя l_b как «small», тот же U128-базис).
  **argmin**(l_a) = `l_b` с минимальным g. Это аналог «лучшей пары слоя» E-2
  в self-bridge (cross-layer в одной модели). **Отличие от E-2 (пометено):**
  окно E-2 = 3 кандидата (окно вокруг пропорционального партнёра); B1 = все
  4 других слоя — окно УШИРЕНО, вывод о «лучшей паре» — по 4 кандидатам.
- **Агрегация argmin (исполняемое правило)**: базовый argmin(K, l_a) =
  `l_b*` = argmin по `l_b` **среднего gap по 4096 позициям**
  `mean_{(dom,doc,t)} g(l_a→l_b)`; tie-break: фиксированный порядок слоёв
  (6<12<18<22<23) — меньший индекс при равенстве (fp64, точное равенство
  маловероятно; при равенстве в per-позиционном argmin — тот же порядок).
  Bootstrap-стабильность считается по этому базовому argmin (ср. MINOR-2
  ревью: правило агрегации было не задано).
- **Bootstrap по документам** (юнит = документ, 32 юнита, B=2000, seed 0,
  перцентили 2.5/97.5): для каждого K и l_a — частота, с которой argmin тот же
  (стабильность): пересэмплировать документы, пересчитать argmin(l_a) на
  пересэмпл-наборе, доля повторений исходного argmin. `stability_K,l_a =
  P(argmin_пересэмпл = argmin_base)`.
- **Контраст K=8 vs K≥32**: `argmin` при K=8 против K=64/128 — совпадает ли
  выбор пары; `flip_rate(K=8 → K=64)` = доля (l_a,doc,t), где argmin переехал.
- **S1-пол (ссылка, ЕДИНЫЕ единицы — bridge)**: self-bridge **floor**
  (same-layer, t1≠t2, uniform-арм) из `s1_self_bridge.json`
  (`floor.L{L}.same_doc.bridge_median` и `.gap_median`). Критерий в единицах
  **bridge** (больше = лучше): `bridge_min(K, l_a) = 1 − min_l_b
  mean_{(dom,doc,t)} g(l_a→l_b)` — **та же агрегация, что базовый argmin**
  (сначала среднее gap по 4096 позициям на каждый l_b, потом min по l_b —
  не min по позициям и не доля позиций);
  `bridge_min ≥ floor.bridge_median` ⟹ пара **не артефакт** (не хуже
  same-layer-пола); `bridge_min < floor.bridge_median` ⟹ «пара» хуже, чем
  тот же слой в другой точке — артефакт (эквивалентно: min_gap >
  floor.gap_median). Сравнивать gap с bridge_median ЗАПРЕЩЕНО (разные
  единицы — MAJOR-2 ревью). Выбор same_doc (не diff_doc): пол S1 в
  сводках — same_doc; diff_doc строже (разные документы), как secondary
  отчётывается в таблице.

## 2. Вердикт
- `argmin_stable` ИТОГО: `stability(K=64, l_a) ≥ 0.8` для **≥3 из 5**
  якорных слоёв И `flip_rate(K=8→K=64) ≤ 0.2` по **≥3 из 5** слоёв И
  `bridge_min ≥ floor.bridge_median` для **≥3 из 5** якорей (ср. MINOR-1
  ревью: пороги явные, правило исполняемое): выбор «лучшей пары слоёв»
  установлен при рабочем K; self-bridge-аналог вывода E-2 устойчив к K.
- `argmin_unstable`: любое из условий НЕ выполнено — argmin «лучшей пары»
  не установлен даже при K≥32; формулировка E-2 снимается до «монотонный
  профиль уровня устойчив, выбор пары — нет».
- Числа публикуются как есть (stability, flip_rate, min-vs-floor), без
  «принципиально».

## 3. Входы / источники
- jcache exp27b (пути в §1) — **только чтение**.
- `results/_audit_checks/s1_self_bridge.json` (S1-пол: `floor`),
  `results/_audit_checks/s1b_weight_path.json` (verdict `weight_path_dead`)
  — только чтение.
- `prism/bridge.py` (`jacobian_gap`), `prism/calibration.py` (если нужно).
- Карточки: E-2, E-4 (`docs/strayed_experiments.md`), S1/S1B сводки.
- Скрипт S1: `experiments/_audit_checks/s1_self_bridge.py` (эталон метрики).

## 4. Критерии приёмки (артефакт `results/e2_argmin_stability.json`)
1. K-свип {8,32,64,128} × 5 якорных слоёв: `argmin(l_a)` + `stability` (bootstrap
   по докам) + `flip_rate(K=8→K=64)`.
2. `min-vs-floor` (ЕДИНЫЕ единицы — bridge): `bridge_min = 1 − min_l_b
   g(l_a→l_b)` против `floor.L{L}.same_doc.bridge_median` (S1) + secondary
   `floor.gap_median` — таблица 5 якорей.
3. Verdict (`argmin_stable` / `argmin_unstable`) + ключевые числа.
4. Provenance: sha256 jcache-файлов (5), S1/S1B-артефактов, **источник E**
   (HF-кэш `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B` — как в S1
   meta.sources), script_sha256, git_commit, seed, K-подмножество-правило,
   started/finished.
5. Self-test на синтетике: `jacobian_gap` uniform-веса vs weighted (S1-эталон)
   на 8 пар — сверка; argmin-детерминизм (повторный вызов = тот же argmin);
   bootstrap-детерминизм (seed 0).
6. JSON строгий (`dump_json_atomic`), сводка `docs/dynamic/STRAYED_B1_RESULT.md`
   с маркером `B1_DONE` + **`git diff --numstat`** по своим файлам в конце
   сводки (runbook п.10).

## 5. Ограничения / что НЕ доказано
- **Self-bridge, НЕ cross-model**: это 0.8B-аналог «лучшей пары», не
  4B→0.8B-соответствие E-2. Кросс-модельная версия — отдельная Kaggle-задача
  (spec в сводке). Не утверждать «E-2 подтверждён/опровергнут» — только
  self-bridge-аналог.
- K=256 недоступен (в кэше 128 U128-токенов) — K-свип {8,32,64,128}; порог
  E-4 (K≥32) покрыт K=64/128.
- U128 — фиксированный базис кэша (не per-position top-K) — это и есть
  требование E-2 (фикс. базис); но это НЕ тот базис, что в исходном E-2
  (per-sample 4B top-K) — расхождение базисов отмечено.
- n=32 доков на bootstrap — CI широкие; «стабильность ≥ 0.8» — порог, не
  строгий тест.

## 6. Запреты
- Не править канон (paper/ref-exp/strayed_experiments/strayed_TZ) — только
  заказчик. Скрипты в `experiments/_audit_checks/`, артефакты в `results/`,
  сводки в `docs/dynamic/`.
- Стор не перепускать: jcache, S1/S1B-артефакты — только чтение.
- Никаких forward-прогонов (disk-only reanalysis). Если обнаружится, что
  cross-layer self-bridge НЕ считается из кэша (нет нужных J-строк) — **STOP**
  (запись в сводке), не «досчитывать на глаз».
- CJK-гейт, маркер `B1_DONE`, `dump_json_atomic`, assert на источники.

B1_TZ_DONE
