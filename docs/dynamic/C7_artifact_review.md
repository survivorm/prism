# C7 artifact review (STRAYED)

Дата: 2026-11-28 (UTC). Ревьюер: внешний, компактный проход (пункты 1–6; CJK-проверка и
полное перечитывание prism/*.py — пропущены по ТЗ ревью).

## SHA256 проверенных файлов

| файл | sha256 |
| --- | --- |
| results/exp6b_lambda.json (артефакт) | 07daca196eb8b2ba45fd67bf7b0b18bc1be3ea4fb0a4deb1c0362d6b7bc4f219 |
| experiments/_audit_checks/c7_exp6b_lambda.py (скрипт) | 7458ac2797063f97a5997d273637b2f6a484129c0577fc12103d1063b67670ab |
| docs/dynamic/STRAYED_C7_RESULT.md (сводка) | efda86ea1053d5abbe95b37ae34f3d6f4cd87912de319eb2905a339cb8043980 |
| docs/dynamic/TZ_STRAYED_C7.md (TZ v1.4) | b07b0b202bdf9d6c2c92ac2c28bf32556625c24e81c212139c3c4e8ccbaa294c |
| /tmp/exp6b_lambda.log (RUN_PROVENANCE) | d2c5339a0493d7f59fe0f3bddf644e856934d440d1bdf4924dbab650b21ba2a2 |
| results/exp6b_condition_number.json (E-6b) | 64cadcbf9c8aeb677fc3bed7e1cde5c39f2c6a46f9b734bcb6fc884aa57088b2 |
| results/.gramians/g_dde198b28c0b5140.pt | efd37b6ea0b9bbe2ff4f2825c69fe65975c1310a0b7593bbc27d8a30c4ae65b9 |
| data/calib_pins/wiki___data_Qwen_Qwen3.5_4B__n1__min32__max64__plain.json (пин) | 11c86b714912d1cac527958073f3004ce97f8e04763d436c3c28709f2342b970 |

## Пункт 1 — Соответствие TZ §2 (протокол): PASS

Константы скрипта (выдержки):
```python
L_MODEL = "/data/Qwen/Qwen3.5-4B"; S_MODEL = "/data/Qwen/Qwen3.5-0.8B"
DOMAIN = "wiki"; N_SAMPLES = 1; MIN_LEN, MAX_LEN = 32, 64
K = 8
LAMS = [0.0, 1.0, 5.0, 20.0, 100.0]
THRESHOLD = 1e-6  # общий порог маски во всех ветках (audit v6, TZ §2)
TOL_REL = 0.10  # TZ §3: планка robust
```
- fp32/eager/eval, threads=4: `AutoModelForCausalLM.from_pretrained(S_MODEL, torch_dtype=torch.float32, attn_implementation="eager")`, `model_S.eval()`, `torch.set_num_threads(4)` — TZ §2, обе модели.
- Пары: `mapping = uniform_layer_mapping(n_L, n_S); step = len(mapping)//5; sampled = list(mapping.items())[::step]` с STOP-гейтом `len(sampled) != 6`. `uniform_layer_mapping` (prism/calibration.py:62): `j = round(i*(24-1)/(32-1))` → i∈{0,6,12,18,24,30} → (0,0),(6,4),(12,9),(18,13),(24,18),(30,22) — ровно TZ §1.4/§2. В артефакте `params.pairs` то же самое.
- token_set по S: `token_set = build_global_token_set(model_S, samples, K=K)` — TZ §1.5.
- probs_L: `logits_L = model_L(input_ids=ids, attention_mask=attn).logits[:, -1, :]`; `probs_L = torch.softmax(logits_L[0, token_set], dim=-1)` — full logits 4B на последней позиции, TZ §2 (формула с N3-замечанием — соблюдена).
- Одна формула на обе ветки, один порог (выдержка gap_regularized):
```python
if lam == 0.0:
    G_inv = _inverse_gramian(E_S)          # pinv, disk-cache results/.gramians
else:
    G = E_S.float().T @ E_S.float()
    G_inv = torch.linalg.inv(G + lam * torch.eye(...))
...
mask = _valid_mask(J_S, J_target, threshold)
if mask.sum() == 0:
    return 1.0, 0
```
Порог `THRESHOLD=1e-6` — единственный, передаётся в обе ветки; конвенция gap=1.0 при пустой маске — TZ §2. λ-сетка {0,1,5,20,100} — TZ §2. STOP-гейт κ: `if abs(cond_G - 1684.0) / 1684.0 > 0.01: raise` — TZ §6.

## Пункт 2 — Числа артефакта (независимый пересчёт): PASS

(a) Грамиан — точное совпадение с results/exp6b_condition_number.json (не ±1 %, а побитово):
- артефакт: `cond = 1684.006103515625, lambda_min = 12.492396354675293, lambda_max = 21037.009765625, d = 1024`
- E-6b: `"condition_number": 1684.006103515625, "eigenvalue_stats": {"min": 12.492396354675293, "max": 21037.009765625, "rank_above_1e-6": 1024}`
→ тот же E_S; STOP-гейт TZ §6 (1684 ±1 %) пройден.

(b) per_pair: пересчёт Δabs/Δrel = |gap(λ)−gap(0)|, |gap(λ)−gap(0)|/max(gap(0),1e-12) из gap-значений артефакта для всех 6 пар × 4 λ>0 (24 пары чисел) — **0 расхождений** (пересчёт в float64, сравнение точное; проверка: `MISMATCHES: 0`).

(c) verdict: пересчёт max_{pair,λ>0} Δrel = **0.05086009943926453**, argmax = **30->22 при λ=100** — побитово совпадает с `verdict.max_rel` / `argmax_pair` / `argmax_lam` артефакта (`max_rel bit-equal: True`). max_abs = 0.024065285921096802 = gap(100)−gap(0) пары 30->22 (0.4972316026687622 − 0.4731663167476654) — сходится. Правило «≤ 0.10 → bridge_robust_to_lambda» применено верно: 0.05086 ≤ 0.10 → `bridge_robust_to_lambda`.

(d) n_valid = 8 во всех 30 ячейках (6 пар × 5 λ) — проверено циклом, отклонений нет.

(e) Монотонность gap по λ (информативно, не гейт), из gap-значений артефакта:
- строго убывает: 0->0 (1.016468 → 1.015267);
- строго растёт: 6->4 (0.924535 → 0.930419), 18->13 (0.763602 → 0.779071);
- не монотонны (просадка на λ=1..5, затем рост): 12->9 (0.870345→0.870319→0.870328→0.870996→0.875573), 24->18 (0.685965→0.685862→0.685814→0.688099→0.709387), 30->22 (0.473166→0.472899→0.472410→0.474368→0.497232).
(Подсказка ТЗ ревью «6->4 — не строго» не подтверждается: 6->4 строго растёт; см. NIT-2.)

## Пункт 3 — Провенанс (TZ §7): PASS

- RUN_PROVENANCE в /tmp/exp6b_lambda.log (выдержка):
`RUN_PROVENANCE {"run_name": "exp6b_lambda_r1", "started_at": "2026-11-28T20:32:51+00:00", "revision": "r1", "seed": 42, "device": "cpu", "model": "Qwen3.5-4B_to_0.8B", ..., "script_sha": "7458ac2797063f97a5997d273637b2f6a484129c0577fc12103d1063b67670ab", "git_commit": "0e131bc", "finished_at": "2026-11-28T20:38:59+00:00", "status": "ok", "rc": 0, "duration": 365.7, "log_md5": null}` + `RUN_RC=0` — rc=0, ok, 365.7, started 20:32:51 UTC — всё по ТЗ. В логе `C7_DONE` и `[calib] wiki: пин ..., строк=1, pool_fp=58d0612d6a2f3b27, поток не читается` (пин реально использован).
- trackio (.trackio/prism.db, run exp6b_lambda_r1, ok-инстанс): config t=0 — `started_at 2026-11-28T20:32:51, revision r1, seed 42, device cpu, model Qwen3.5-4B_to_0.8B, script_sha 7458ac27…, git_commit 0e131bc`; finish step 365 (=int(365.7)) с полным провенансом: `status ok, rc 0, duration 365.7` — TZ §7 (config t=0 + finish step) соблюдено.
- script_sha256 артефакта `7458ac2797063f97…` = sha256sum скрипта на диске (сверено) = script_sha в RUN_PROVENANCE и в trackio config — три источника согласованы.
- git_commit 0e131bc существует: HEAD = `0e131bc STRAYED C7: пин wiki n1/min32/max64 для 4B (fp 58d0612d6a2f3b27) — закоммичен до запуска прогона`.
- Пин: pool_fp **пересчитан** по тексту пина (sha256 по `pool_fingerprint`: текст + `\x00`-сепаратор, первые 16 hex) = `58d0612d6a2f3b27` = `fp` в пине = `pool_fp` в артефакте = pool_fp в логе — четыре источника согласованы. Пин: 1 текст, 64 токена (≥32 — STOP-гейт TZ §6 не сработал, в логе `строк=1`). sha256 пина 11c86b71… совпадает с `sources.pin.sha256` артефакта.
- gramian_cache: файл `results/.gramians/g_dde198b28c0b5140.pt` существует (4.0M), его sha256 `efd37b6ea0b9bbe2…` = `sources.gramian_cache.file_sha256` артефакта. Ключ `g_dde198b28c0b5140` из E_S не воспроизводился (E_S на диске нет — по ТЗ ревью достаточно существования файла + sha).
- started_at артефакта 20:33:03.07 vs started_at лога 20:32:51: 12 s = оверхед обёртки+запуска Python до `t0` скрипта — согласовано, не расхождение.

## Пункт 4 — Честность машины (AGENTS p.10): PASS

- machine_note фиксирует оба незавершённых запуска: `(1) RC=127 (env-префикс в nice, TZ v1.4: фикс на 'env') — эксперимент не стартовал; (2) trackio run exp6b_lambda_r1 status=crash (20:10–20:17 UTC, duration 375.5, rc=1): кирпич dump_json_atomic(ARTIFACT, artifact) — порядок аргументов (сигнатура (obj, path))`.
- Crash-ран подтверждён в .trackio: run exp6b_lambda_r1 (20:10:47), finish step 375: `status crash, rc 1, duration 375.5, finished 20:17:04` — совпадает с machine_note по времени, длительности и rc. Его `script_sha = d0f4984eaafe05dd…` — СТАРЫЙ (≠ 7458ac27… текущего скрипта) — как и ожидает machine_note (скрипт исправлен после краха). Запуска RC=127 в .trackio нет — согласуется с «эксперимент не стартовал» (в БД ровно два run: crash + ok).
- Детерминизм: смоук-числа 1.016468/1.016442 = gap пары 0->0 в артефакте: gap(0) = 1.0164676904678345 → 1.016468, gap(1) = 1.0164415836334229 → 1.016442 — совпадает (сверка смоук→r1).

## Пункт 5 — Сводка (STRAYED_C7_RESULT.md): PASS

- Таблица 6 пар × 5 λ побитово совпадает с артефактом по gap (6 значащих) и Δrel (4 знака): проверены все 30 ячеек (напр. 30->22 λ=100: 4.972316e-01 (0.0509) = gap 0.4972316026687622 / Δrel 0.0508601; 0->0 λ=0: 1.016468e+00 = 1.0164676904678345).
- κ = 1684.01, λ_min = 12.4924, λ_max = 21037.0098 — артефакту (1684.0061/12.492396/21037.009765625) ✓; «сверка с E-6b: 1684 / 12.5 — совпадает» ✓.
- n_valid (λ=0): 8 на всех 6 парах ✓.
- Правило в заголовке: `max Δrel = 0.0509 (≤ 0.1), на паре 30->22, λ = 100. Правило: TZ §3 (max Δrel ≤ 0.1; Δrel против λ=0/pinv)` ✓.
- C7_DONE — последняя строка (проверено по байтам: файл заканчивается `C7_DONE\n`).
- Вывод не выходит за числа: «устойчив … max относительное изменение 5.09% ≤ 10%» = max_rel 0.05086; «Карточка E-6b: «нужность λ для моста не проверялась вовсе» — теперь проверена … на уровне 5.1%» — в пределах max_rel. Провенанс-блок: script_sha256-префикс 7458ac2797063f97…, git 0e131bc, pool_fp 58d0612d6a2f3b27, pin sha 11c86b714912d1ca…, gramian-cache efd37b6ea0b9bbe2…, token_set [220, 491, 523, 2384, 2400, 15352, 43768, 47308] — всё артефакту.

## Пункт 6 — Целостность: PASS

- `dump_json_atomic` (tools/artifact_io.py:15-27): `json.dump(obj, f, ensure_ascii=False, indent=indent, allow_nan=False)` + tmp/fsync/os.replace — атомарно, NaN/Infinity → ValueError, целевой файл не тронут. Скрипт зовёт `dump_json_atomic(artifact, ARTIFACT)` — верный порядок (obj, path), кирпич crash-рана исправлен.
- Float-касты в скрипте: `float(g)`, `float(d)`, `float(d / max(g0, 1e-12))`, `float(cond_G)`, `int(G_S.shape[0])` — JSON-безопасные типы.
- NaN в артефакте: 0 вхождений `NaN`/`Infinity` (строгий парсер `json.load` прошёл).
- Сводка пишется скриптом из тех же переменных, что артефакт (не из stdout) — «артефакт ≠ stdout» соблюдено.
- CJK-проверка — пропущена по ТЗ ревью.

## Замечания

- **MINOR-1.** Скрипт `experiments/_audit_checks/c7_exp6b_lambda.py` не закоммичен (git status: `??`), артефакт `results/exp6b_lambda.json` — под .gitignore (`results/*.json`), тогда как E-6b-артефакт `results/exp6b_condition_number.json` tracked. Провенанс числа спасён sha256 в meta (сверено с диском и trackio), но версия скрипта краш-рана `d0f4984e…` не восстановима ни с диска, ни из git (в БД только её sha). Рекомендация: закоммитить скрипт и артефакт (force-add) по паттерну E-6b. Числа не затрагивает.
- **MINOR-2.** Утверждение machine_note «детерминизм: числа (2)→r1 идентичны» (краш-ран → r1) не подкреплено артефактом: краш-ран артефакт не записал (crash на шаге artifact). Проверена только цепочка смоук→r1 (1.016468/1.016442). Формулировка «числа (2)→r1 идентичны» сильнее доказанного; по fp32/eager/пину/кэшу обоснование правдоподобно, но в machine_note это дано как факт.
- **NIT-1.** RUN_PROVENANCE `"log": "/tmp/exp6b_lambda_r1.log"` — файла нет (trackio_run.py:62, default `/tmp/<run_name>.log`; реальный лог — `/tmp/exp6b_lambda.log` от run_one.sh); `log_md5: null` — учтено заранее как TZ-ревью N1, поведение обёртки, не менялось.
- **NIT-2.** Подсказка ТЗ ревью «монотонно не на 6->4, 12->9, 24->18» не совпадает с данными: 6->4 строго монотонна (растёт), не монотонны 12->9, 24->18 и 30->22. Пункт информативный, не гейт; в ревью записаны фактические данные.
- **NIT-3.** Два trackio-рана имеют одинаковое имя `exp6b_lambda_r1` (crash и ok); различаются только временнами (20:10 и 20:32). machine_note это разграничивает; для dashboard-читателей потенциально пута́но.

## Незакрытые

- MINOR-1 (закоммитить скрипт/артефакт), MINOR-2 (смягчить формулировку про «числа (2)→r1»).

VERDICT: PASS

C7_ARTIFACT_REVIEW_DONE
