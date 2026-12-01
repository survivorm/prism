# PROMPT: S11 v3 — внешнее ревью КОДА (P2), раунд C1

Ты — внешний ревьюер кода. Задача: проверить, что код реализует **замороженное ТЗ**
(`docs/TZ_S11_r3_influence.md`, machine_subrevision r3, sha256 — посмотри `sha256sum` в начале
и в конце ревью — файл не должен измениться в процессе).

## Файлы для ревью (все в git-рабочем дереве)
1. `experiments/s11/s11_v3_influence.py` — основной (замеры, статистика, MC, вердикт, claim,
   trackio, драйвер).
2. `experiments/s11/s11_pool_structure.py` — model-free структура (doc,d)-пар пула.
3. `experiments/_audit_checks/s11_v3_reanalyze.py` — disk-only реанализ вердикта из профилей.
4. `experiments/_audit_checks/s11_v3_units.py` — юниты + негативные тесты G1/G2/G6/G8.
Само-аудит автора — `docs/dynamic/S11_V3_SELF_AUDIT.md` (проверь его пункты по существу:
не принимай на веру).

## Что проверять (приоритет)
1. **Замороженные константы**: SEED=20261202, SEED_MC=20261203, B_MC=20000, K_FLOOR=0.1,
   WIN=32, TGRID=(128,224,320), DGRID=(1,2,4,8,16,32), пул-sha 251ea70a…, MAIN_DOCS 6..15,
   PILOT_DOCS 0..3, COEF_FROZEN {2:9.9579, 3:3.0965, 4:2.0805, 5:1.6625, 6:1.4248, 7:1.2672},
   NPAIR_MAIN {1:5,2:7,4:6,8:5,16:4,32:2}. Сравни с ТЗ (§0/§2/§5) — каждое число.
2. **ЕДИНАЯ формула бакетов/замены** (ТЗ §2): класс-бакеты B1(cnt=1)/B2(cnt∈{2,3})/B3(cnt≥4);
   кандидаты — УНИКАЛЬНЫЕ id контекста (отсортированные); rng = default_rng(SEED +
   crc32(f"{doc}|{j}") % 100003). G2: bucket(cnt_t(j')) == bucket(cnt_t(ids[j])) (классовое).
   N2: j' ∉ C_t; N3: ids[k] ≠ ids[j], иначе noop_swap.
3. **Статистика** (ТЗ §5): Δ_{doc,d} = median(high) − median(low) по t; median|inf|(d) по всем
   ok-измерениям d; S = Σ_{(doc,d)} Δ/median|inf|(d) — СТАНДАРТИЗОВАННЫЙ; 2^10 sign-templates
   на уровне документа (знак всех Δ одного дока переворачивается одновременно); p_global =
   #{|S_t| ≥ |S_obs|}/1024; убывание — Spearman(d, median|inf|(d)) по ВСЕМ 6 d, ρ<0 И точный
   permutation p < 0.05 (720 перестановок); вердикт YES/YES_NEG/NO/UNDETERMINED по правилу
   (§5, включая «по |tested|» и «порог по данным прогона»).
4. **MC mde_global** (ТЗ §5): B=20000, seed_mc, per-d sd из пилота (d∈{1,2} → sd_pooled по
   d∈{4,8,16,32} = 9 клеток), сетка δ_k = k·0.01·sd_pooled, k=1..300; MC считает тот же
   СТАНДАРТИЗОВАННЫЙ S; инцидентность = пульная структура main.
5. **Гейты** (ТЗ §6): G1/G3 — один N0-forward, битовая идентичность (RuntimeError при ≠0);
   G2 — assert'ы по рукам; G4 — дескриптор (не останавливает); G5 — NO-ветка (UNDETERMINED при
   провале, не STOP); G6 — отношение ≥ 3 (INSTRUMENT_DEFECT), ранний abort в пилоте;
   G7 — tz_sha256 до/после модели; G8 — пул-sha + порядок доков.
6. **Артефакты** (ТЗ §7): claim-поля (machine, machine_subrevision, rule, limits[] дословно
   §11, p_global, S_obs, median_delta, med_abs, per_d (r_d, wilcoxon, mde_80), rho/p, |tested|,
   seed, seed_mc, wall_per_forward, cnt_drift, gates, start, verdict_reason); profiles (все
   измерения); dump_json_atomic(allow_nan=False); trackio (run name, config, stages, finally
   crash).
7. **Реанализ**: disk-only, без модели; битовое совпадение со всеми опубликованными статистиками
   (p_global, S, med_delta, rho, p_decay, verdict, n_pair, med_abs, r_d, wilcoxon, mde_80, g6);
   независимая пересверка tz_sha256 + md5 лога.
8. **Юниты**: покрывают ли негативные тесты реальные ветки (G1 отравленный N0, G2 чужой бакет,
   G6 без убывания, G8 плохой sha)? Что НЕ покрыто — назови.

## Формат
Файл `docs/dynamic/S11_V3_CODE_REVIEW_C1.md`:
- «Константы vs ТЗ» (таблица: константа / ТЗ / код / совпадает);
- «Статистика» (по п.3: формула из кода — цитата строки — сверка с ТЗ);
- «Гейты и артефакты»;
- «Реанализ»;
- «Юниты: покрытие и дыры»;
- находки: `CODE-MAJOR / CODE-MINOR / CODE-NOTE` + цитата строки кода;
- `VERDICT: PASS|REVISE|FAIL` и маркер `S11_V3_CODE_REVIEW_DONE` ПОСЛЕДНЕЙ строкой.
PASS = код можно запускать (P3). MAJOR = блокирует запуск.

## Правила
- Код НЕ менять (только свой ревью-файл). ТЗ тоже не менять.
- Модели НЕ грузить (gpt2/smol) — проверяй читаемостью + короткими синтетическими прогонами
  функций (python -c) на малых данных; тяжёлого не запускай (CPU занят).
- Без цитаты строки — не засчитывается. Сомнение → «сомнение» + что проверить.
- sha256 ТЗ: сверь в начале и в конце; если изменился — FAIL + причина.
