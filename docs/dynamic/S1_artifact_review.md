# Внешнее ревью артефакта STRAYED S1 (self-bridge floor)

- Дата: 2026-11-27 20:53 UTC. Роль: независимый ревьюер (не автор ТЗ, не автор машины; без памяти сессии).
- Промт: `docs/dynamic/S1_artifact_review_prompt.md`; канон спеки: `docs/dynamic/TZ_STRAYED_S1.md` v3.
- Метод: прочитаны все 7 файлов; sha256 пересчитаны `sha256sum` (не чужие метки); арифметика и
  детерминизм пересчитаны python3 из JSON; grep CJK; тяжёлые форварды/скрипты НЕ запускались.

## sha256 (пересчитаны)

| файл | sha256 |
|---|---|
| `docs/dynamic/TZ_STRAYED_S1.md` | `c36c801000cf3577cb1a3c6146f5b796b570faff5bb197a1b385e60a8900055b` |
| `results/_audit_checks/s1_self_bridge.json` | `9c1453a648bad29399638b3da76cd8aaef912de3f90963c33d70535041d6ccee` |
| `docs/dynamic/STRAYED_S1_RESULT.md` | `80a0752ceef801d5affbb8d4b9571c8deb80180ccd7e8a197f28aa6428efea47` |
| `experiments/_audit_checks/s1_self_bridge.py` | `1945394ba6d90a993064f9159cec97cd1526883324aaab0a9730c8aeed6e3126` |
| `/tmp/s1_self_bridge.log` | `de8810ed0b50cb2a5034227ab57b3d4068b545c6eaf9d1364c00650ee743ce46` |
| `results/_audit_checks/s1b_weight_path.json` | `908898e304b6bc2d5225010fa5e063afae2a2f8708c4b8ccb8162946ee106517` |
| `results/_audit_checks/s1_self_bridge_r1.json` | `3941120402c8085fcc45bcec251c8bf0e48f3505bc149b073afcb03030a2225c` |

Совпадение: `meta.script_sha256` = `1945394b…` = sha256 файла `s1_self_bridge.py` на диске (пересчитан) — OK.

## Таблица проверок (1–13)

| # | Проверка | Статус | Цифра/цитата |
|---|---|---|---|
| 1 | Схема §5: все поля | OK | `meta` — 17 полей на месте (script_sha256, seed=0, n_boot=2000, sources = 5 jcache + E-путь, model, D=1024, scope, s1b_verdict, primary_arm, identity, crosscheck, started_at, finished_at, status, git_head, machine, machine_subrevision, machine_note); `floor` — 5 слоёв × 2 × {bridge_median, gap_median, ci95_bridge, n_pairs, n_docs}; `by_domain` — 4 домена (chat/code/math/wiki) на слой; `verdict_floor`; `weights` — 5 слоёв × weighted/uniform × same/diff; `null_registry_refs: ["N2"]`; `null_note`. Замечание: §5 ТЗ называет файл `s1_self_bridge_floor.json`, на диске `s1_self_bridge.json` (см. NIT-1) |
| 2 | Согласованность входа | OK | `meta.s1b_verdict` = `weight_path_dead` = фактический `verdict` файла `s1b_weight_path.json`; `primary_arm` = `uniform` — по правилу TZ §2 (dead→uniform). 10 пар «floor = uniform-медиана weights» — все совпадают **точно** (пересчёт, `==` в fp64) |
| 3 | Числовая согласованность | OK | `gap_median = 1 − bridge_median` — ровно для всех 10 ячеек floor (и 40 ячеек by_domain); `n_pairs` = 520192 = 32×128×127 (same) и 3670016 = 32×7×128×128 (diff) — точные, все 5 слоёв; `n_docs` = 32 везде; by_domain: 4 домена, 130048 = 8×16256 (same), 917504 = 8×7×16384 (diff) — точные; max bridge_median = 0.9950384299905203 ≥ 0.5 → `floor_ge_0.5` — верный (пересчёт) |
| 4 | CI | OK | Все 10 CI: lower ≤ bridge_median ≤ upper и ширина > 0 (пересчёт) |
| 5 | Контроли | OK | `identity.passed` = true, `p_max_abs_diff` = 4.860001290296623e-14 < 1e-9; `crosscheck.n_pos` = 8 ≥ 5, `max_abs_diff_vs_jacobian_gap` = 1.779349883657133e-06 < 1e-5; scope = «только внутри домена (пулы пер-доменные; кросс-доменные строки = разные токены)» — совпадает с TZ §5 дословно |
| 6 | Сводка = артефакт | OK | Все 10 строк floor (bridge/gap/CI/n_pairs/n_docs) и 5 строк weights-таблицы совпадают 1:1 с артефактом (rounding до 6 знаков, пересчёт строка-в-строку); `verdict_floor` = floor_ge_0.5, `primary_arm` = uniform, `s1b_verdict` = weight_path_dead, identity 4.860e-14, crosscheck 1.779e-06 — присутствуют. Так как floor_ge_0.5 — в сводке есть явная «Смена интерпретации E-2/E-16b» с числами (L35: «пол = 0.995038 (L23, same_doc) ≥ 0.5 … E-2 (0.67–0.99 в runbook; 0.55–0.99 в карточке) и E-16b (0.603→0.921) читаются относительно пола 0.995, а не нуля»). Так как weight_path_dead — есть флаг «пол = uniform (невзвешенный)» |
| 7 | Нуль | OK | `null_registry_refs: ["N2"]`; сводка: «Нуль: N2 — 1/sqrt(D) = 0.03125 (пол ПОСТРОЧНОГО векторного косинуса). runbook ссылался на N1 (матричный косинус …) … корректный нуль = N2; расхождение с runbook зафиксировано для заказчика». `null_note` в артефакте — тот же текст |
| 8 | Код vs ТЗ | OK | fp64-прожектор: `Ed = E.double(); G = Ed.T @ Ed; P = G @ pinv(G); assert p_max < 1e-9` (`_step0_projector`); метрики в fp64 (`Jall…double()`, `w = Pall….double()`); `bridge = 1 − gap` (`br_w = 1.0 - gap_w`); weighted с нормировкой (`gap_w/wsum`) И uniform (`one_minus.sum(-1)/n_mask`) — оба считаются; пары только внутри домена (цикл per-домен, кросс-доменные отсутствуют); same_doc: маска `m_off = ~eye(128)` → 128×127/док; diff_doc: `concat(br[:, :d1*128], br[:, (d1+1)*128:])` → 8×7×128×128; бутстрап: юнит = документ (32), 2000 ресэмплов, `SEED = 0`, медиана; crosscheck — 8 пар (`N_CROSSCHECK = 8`) vs официальная `jacobian_gap` из `prism.bridge`; STOP-ветки §8 все на месте: нет S1B → `SystemExit("S1_STOP…")`, нет прогрева → `assert warm > 1e-6`, identity → assert, crosscheck → `assert max_abs_diff < 1e-5`, NaN/inf → `assert np.isfinite(…).all()`. Инверсии пар нет: веса из `P128[t1]`, цель `J[t1]@P` — ровно TZ §2 `jacobian_gap(J_L=J[t1], J_S=J[t2], E, E, probs=P128[t1])`; смешения доменов нет; бутстрап по документам, не по парам (см. 9). Мёртвого кода не найдено |
| 9 | Бутстрап-семантика | OK | Код: `pick = rng.choice(32, size=32, replace=True); cnt = np.bincount(pick); mult = cnt[d["ga"]] * cnt[d["gb"]]; sel = np.repeat(prim, mult); res[b] = np.median(sel)` — пара (a,b) входит с кратностью r[a]·r[b], ровно как требуется; `ga`/`gb` — индексы документов пар (same: `gb = ga`; diff: построены per-d1-чанками с пересчётом doc(t2)) |
| 10 | Провенанс | OK | В сводке git-diff секция — только свои файлы («— (свои файлы новые)»); список untracked — ровно 3 своих файла (скрипт, артефакт, сводка); `meta.script_sha256` = sha256 файла на диске (пересчёт, см. шапку); `machine` = s1_self_bridge, `machine_subrevision` = r2, `machine_note` — на месте с описанием r1→r2. Скрипт дополнительно проверяет `git status` после записи сводки (assert 3 untracked) |
| 11 | Детерминизм r1→r2 | OK | Пересчёт: 60 чисел (10 bridge_median + 10 gap_median + 20 CI + 20 weights) + `verdict_floor` — max\|r1−r2\| = **0.0** (все идентичны, сильно лучше 1e-12); verdict `floor_ge_0.5` в обоих; identity/crosscheck идентичны. r2 отличается от r1 только script_sha256 (2fc38eab… → 1945394b…) и наличием machine-полей — что соответствует «правка только провенанс-секции» |
| 12 | CJK-гейт | OK | `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"` по артефакту, сводке и скрипту — пусто (rc=1, нет совпадений) |
| 13 | Маркеры | OK | Последняя строка сводки = `S1_DONE` (проверено `od -c`: `…ONE\n`); лог: строка 37 `S1_DONE`, строка 38 (последняя) `RUN_RC=0` |

PROBLEM: нет.

## Замечания

- MAJOR: нет.
- MINOR: нет.
- NIT-1 (строка 1): §5 ТЗ называет артефакт `s1_self_bridge_floor.json` (TZ, строка 73),
  на диске — `s1_self_bridge.json`. Несовпадение именования; содержимое полное
  (все поля §5 на месте, строка 1). Не блокирует.
- NIT-2 (строка 1): в строке «17 полей на месте» перечислено 18 имён полей; пересчёт
  `meta` в `s1_self_bridge.json` — ровно 18 ключей, все перечисленные имена присутствуют.
  Опечатка в подсчёте, статус OK строки 1 не меняется.

VERDICT: PASS — в таблице 1–13 нет PROBLEM, MAJOR нет; два NIT — поименование файла и
ошибка подсчёта полей — не блокирующие.
S1_ARTIFACT_REVIEW_DONE
