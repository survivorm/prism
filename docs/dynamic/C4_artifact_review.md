# C4 artifact review (STRAYED)

Дата ревью: 2026-11-28. Ревьюер: внешний (prism-reviewer).
Объект: прогон r2 задачи C4 (E-32r.3: quad_frac при рабочем ε + честный нуль d_3,gf).
Проверено: TZ `docs/dynamic/TZ_STRAYED_C4.md` (v1.1), runbook C4 (`docs/dynamic/STRAYED_RUNBOOK.md`
§C4), скрипт `experiments/_audit_checks/c4_quad_frac_recalc.py`, артефакт
`results/exp32r3_quad_frac_recalc.json`, сводка `docs/dynamic/STRAYED_C4_RESULT.md`,
лог `/tmp/exp32r3_quad_frac_r2.log`, источники на диске.

## Проверенные файлы (sha256 на диске)

| файл | sha256 (диск) | совпадает с артефактом |
|---|---|---|
| `results/exp32r3_layer_profile.json` | `14106b5c62b7697c6421fdb704c08a448a054a9760c37f74ecebfc9c7f9439db` | да (meta.sources) |
| `results/exp32r3_checkpoint.pt` | `746b35442162780fbd2bb093b3d9579367ce1d159f5701a80f4c811115ea8ddf` | да (meta.sources) |
| `results/_audit_checks/null_registry.json` | `c37de5f874f9232ee7153f2aac2e2a16f4b9206071caa36e2d85a6c8909d1a00` | да (meta.sources) |
| `experiments/_audit_checks/c4_quad_frac_recalc.py` | `552ad67f51bb216428b4eb4ed13f14077488fc73a5c81efdbe4704b5240446b6` | да (meta.script_sha256) |

jcache (размер/mtime вместо sha256 — файл 2.1 GB, по указанию промта):
`exp27b_jcache_L{6,12,18,22,23}.pt` = 2171728461–2171736723 B, mtime 2026-10-06 16:44:14–16:44:55 +0300
(= 13:44 UTC, совпадает с `meta.sources.*.mtime`); `exp27b_jcache_L19.pt` = 2169300370 B,
mtime 2026-10-02 14:46:46 +0300 (= 11:46 UTC, совпадает) — L19 меньше на 2.4 MB, что согласуется
с machine_note (в L19 нет ключа `P128_RAW`, схема Oct 2). Путь:
`/data/prism_kernels/exp27b/results/` (диск; пути из промта `/data/prism/jacobian/exp27b/`,
`results/_audit_checks/exp32r3_layer_profile.json`, `results/e31_40/exp32r3_checkpoint.pt` — НЕ
существуют, это устаревший список; артефакт пиннит реальные пути из TZ §2 — все 9 exist+hash OK).

## 1. Источники и пин — PASS

Выдержка из артефакта (`meta.sources`, фрагмент):
```
"exp32r3_layer_profile.json": {"path": "/home/survivor/work/prism/results/exp32r3_layer_profile.json",
 "sha256": "14106b5c62b7697c6421fdb704c08a448a054a9760c37f74ecebfc9c7f9439db", ...},
"exp32r3_checkpoint.pt": {"path": ".../results/exp32r3_checkpoint.pt",
 "sha256": "746b35442162780fbd2bb093b3d9579367ce1d159f5701a80f4c811115ea8ddf", ...}
```
`sha256sum` на диске: все 3 tracked-источника + скрипт совпали побайтово (таблица выше).
jcache — size/mtime совпали с meta.sources (см. шапку). git_head: `git rev-parse --short HEAD`
= `e4c0535` = `meta.git_head` (дрейфа нет). Скрипт на диске — тот самый, что исполнялся
(sha совпадает с `script_sha` и в RUN_PROVENANCE, и в trackio config).

## 2. Калибровка (кросс-сверка перепуска vs checkpoint T4) — PASS

Пересчёт по артефакту (все 192 записи, 6 слоёв × 32 дока), `crosscheck_abs_diff`:
max по всему артефакту = `3.643028067545906e-07` (L12, wiki/5) — **< 0.001**. Per-layer max
в массиве == `meta.crosscheck` побайтово:
L6=2.5222540945765703e-07, L12=3.643028067545906e-07, L18=2.0452721871330737e-07,
L19=1.620381683180641e-07, L22=1.8487142638620724e-07, L23=1.9776499248641555e-07.
Сводка §1 (выдержка): «| L12 | 3.643e-07 | 32 | … Все < 0.001 ⇒ перепуск воспроизводит
оригинал (T4→CPU fp32).» — совпадает с артефактом.

STOP-логика в скрипте (не перепрыгнута):
```python
if not math.isfinite(r["crosscheck_abs_diff"]):
    stop_reason = f"NaN в кросс-сверке {l} {dom_si}"
    return _finish(started, sources, layers_payload, None, stop_reason, profile)
if r["crosscheck_abs_diff"] > CROSSCHECK_TOL:
    stop_reason = (f"кросс-сверка {l} {dom_si}: |diff| = ...")
    return _finish(started, sources, layers_payload, None, stop_reason, profile,
                   d3=None, verdict=None)
```
плюс итоговый агрегатный повтор: `if any(v > CROSSCHECK_TOL for v in crosscheck_per_layer.values())`
→ `_finish`. `_finish` пишет артефакт со `status: "stop"`, перезаписывает сводку заголовком
STOP и `sys.exit(3)` (обёртка зафиксировала бы rc≠0 — прогон «не завершился бы ok»).

## 3. Числа quad_frac (§2 сводки) — PASS

Медианы по 32 докам, пересчитаны из `layers` артефакта и сверены с таблицей сводки
(допуск 1e-5; все 24 ячейки — совпадение):

| слой | row5 | row15 | frob5 | frob15 | сверка |
|---|---|---|---|---|---|
| L6 | 0.009150 | 0.021030 | 0.009026 | 0.021386 | сводка 0.00915/0.02103/0.00903/0.02139 ✓ |
| L12 | 0.008443 | 0.020399 | 0.008541 | 0.021137 | ✓ |
| L18 | 0.008774 | 0.025052 | 0.008752 | 0.025132 | ✓ |
| L19 | 0.008831 | 0.025108 | 0.008649 | 0.024510 | ✓ |
| L22 | 0.012005 | 0.035928 | 0.012282 | 0.036783 | ✓ |
| L23 | 0.030611 | 0.096169 | 0.029386 | 0.092368 | ✓ |

`old_quad_frac_median`: сверка со **всем** `checkpoint.per_doc_layer` (192/192) — 0 расхождений
(точное равенство float). Выборка из 5: L6|math/4 `0.008774102783862424` = checkpoint;
L12|wiki/6 `0.009721168072803491` =; L18|code/2 `0.008551542147185249` =; L19|wiki/5
`0.008814861070891526` =; L23|wiki/6 `0.028473187893115606` =. (В `exp32r3_layer_profile.json`
ключ `per_doc_layer` отсутствует — per-doc агрегаты живут в checkpoint.pt, как в TZ §2;
per-layer `layers.6.quad_frac.median = 0.00915034932094163` согласуется с L6 row5 = 0.009150.)

## 4. d_3,gf (§3 сводки) — PASS

obs_median/iqr/boot_ci: идентичны `exp32r3_layer_profile.json → layers.L.d3_by_r.gf.1`
(все 6 слоёв, точное равенство — скрипт читает, не пересчитывает, см. п. 7d).
Арифметика зазоров с N7 (`value=1.570814172929635`, `sd=0.031254665503455556` из
`null_registry.json`, запись `N7_angle_random_1d_subspaces` — сверено с реестром побайтово):

- L6: (1.570814172929635 − 1.4992056673339447)/1.570814172929635 × 100 = **4.558687**
  (артефакт 4.5586872610232065); z = Δ/0.031254665503455556 = **2.291130** (артефакт 2.2911301222460114) ✓
- L22: (1.570814172929635 − 1.4829727367828394)/1.570814172929635 × 100 = **5.592096**
  (артефакт 5.592095975488152); z = **2.810506** (артефакт 2.810506359029303) ✓
(остальные 4 слоя пересчитаны скриптом ревью: все 6 gap_pct и z_single — точное совпадение)

Вердикт-правило TZ §4 v1.1: below_random_systematic ⇔ z > +2 на всех 6.
z = {L6 2.2911, L12 2.7673, L18 2.2165, L19 2.3281, L22 2.8105, L23 2.4497}: min = 2.2165 > 2
→ `below_random_systematic` — правило применено верно (артефакт: `"d3gf_verdict": "below_random_systematic"`).

## 5. MC-контроль — PASS

Независимый пересчёт MC (np.random.default_rng(0), n=10000, D=1024, u,v~N(0,I) → arccos):
mean=1.5705968501, sd=0.0311165740, q01=1.4976935302, q99=1.6413610942 — совпадает с
`meta.mc` артефакта до 10 значащих цифр.
Арифметика сверки с N7: |MC−N7| = |1.5705968500636687 − 1.570814172929635| = **2.173229e-04**;
sd_MC = 0.031116573977994184/√10000 = **3.111657e-04**; 3·sd_MC = **9.334972e-04**.
2.173e-04 < 9.335e-04 ⇒ `within_3sd: true` — верно (артефакт: `"abs_diff": 0.00021732286596631845,
"sd_mc": 0.00031116573977994186, "within_3sd": true`). Сводка §3: «|MC−N7| = 2.173e-04 < 3·sd_MC» ✓.

## 6. Провенанс — PASS

Выдержка из лога (последние строки `/tmp/exp32r3_quad_frac_r2.log`):
```
C4_DONE
* Run finished. Uploading logs to Trackio (please wait...)
RUN_PROVENANCE {"run_name": "exp32r3_quad_frac_r2", "started_at": "2026-11-28T11:01:41+00:00",
 "revision": "r2", "seed": 0, "device": "cpu", "model": "Qwen/Qwen3.5-0.8B",
 "log": "/tmp/exp32r3_quad_frac_r2.log", "cmd": ".venv/bin/python experiments/_audit_checks/c4_quad_frac_recalc.py",
 "script_sha": "552ad67f51bb216428b4eb4ed13f14077488fc73a5c81efdbe4704b5240446b6", "git_commit": "e4c0535",
 "finished_at": "2026-11-28T11:46:04+00:00", "status": "ok", "rc": 0, "duration": 2661.2,
 "log_md5": "76ebebc3c66039fdea6a08666cb6053e"}
RUN_RC=0
```
- rc=0, status ok, duration 2661.2 s (≈44.4 мин — согласуется со stage-маркерами:
  `done_L23 t=2656.4`, `artifact t=2657.1`); `script_sha` = sha256 скрипта на диске (п. 1);
  `git_commit` = текущий HEAD.
- log_md5: `head -n -3 /tmp/exp32r3_quad_frac_r2.log | md5sum` = `76ebebc3c66039fdea6a08666cb6053e`
  — совпадает; md5 снят обёрткой до её трёх собственных хвостовых строк (`* Run finished…`,
  RUN_PROVENANCE, RUN_RC) — конвенция подтверждена воспроизведением.
- Времена: обёртка 11:01:41→11:46:04, скрипт (артефакт) 11:01:45→11:46:02 — согласовано
  (запуск дочернего процесса + flush). Stage-маркеры `[C4] STAGE` в логе по всем 6 слоям
  (start→sources_sha256_done→load_model→L6…L23→mc_null→artifact→summary→C4_DONE) — лог =
  source of truth для этапов, как в TZ §7.
- Trackio: в `.trackio/prism.db` run `exp32r3_quad_frac_r2` существует: config (t=0):
  `{"started_at":"2026-11-28T11:01:41+00:00","revision":"r2","seed":0,"device":"cpu",
  "model":"Qwen/Qwen3.5-0.8B","log":"/tmp/exp32r3_quad_frac_r2.log","script_sha":"552ad67f…",
  "git_commit":"e4c0535","_Command":"python3 experiments/trackio_run.py exp32r3_quad_frac_r2
  --rev r2 …"}`; метрики: первая 11:01:43.746 `{"stage":"start","stage_s":0.0}`,
  последняя 11:46:04.471 (finish-запись) — совпадает с finished_at RUN_PROVENANCE.
  Рядом — run r1 (started 10:20:00, 2 метрики, без finish-стадий) — согласуется с
  machine_note «r1 упал на L19 — KeyError 'P128_RAW'».

## 7. Код (само-ревью скрипта) — PASS

(a) Формулы — дословно оригинал `experiments/e31_40/exp32r3_layer_profile.py`:
- quad (оригинал, строки 317–322): `c1 = a1 + 2.0 * a2 * (EPS_REL[0] * norms)[:, None, None]` /
  `s1 = np.linalg.norm(a1, axis=-1)` / `s2 = np.linalg.norm(c1, axis=-1)` /
  `quad = (s1 - s2) / np.maximum(np.abs(s2), 1e-12)` / `median(quad)` — идентично
  `quad_row(a1, a2, norms, eps)` (eps=EPS_REL[0]) в C4-скрипте.
- `fit_all`: оригинал строки 157–178 (`nrm = e[:, 0] / EPS_REL[0]`, `A0 = [er, er², er³]`,
  `inv0 = inv(A0ᵀA0)`, `coef_rel = inv0 @ (A0·Z)`, a1/a2/a3 f32) — дословно C4-версия
  (C4 опустил только pC/resid — они не нужны C4-метрикам; a1/a2/a3 те же).
- inject: оригинал строки 274–296 (`Jn = JR/max(‖JR‖,1e-12)`, `h_inj = H32 + eps_abs·Jn32` f32,
  `dz32 = L − base` f32) — дословно C4-блок.
- ε-сетка: `np.round(np.logspace(log10(0.05), log10(0.70), 16), 6)`, `EPS_CANON = 0.15` —
  в обоих скриптах; `meta.eps_rel` артефакта: 0.05…0.7, 16 значений ✓.
- `quad_frob` — новая метрика по TZ §3: per t `s1=‖a1_t‖_F, s2=‖a1_t+2·a2_t·(ε·‖h_t‖)‖_F,
  (s1−s2)/max(|s2|,1e-12)` — совпадает с TZ формулой.
- Поведенческий контроль: перепуск reproduces T4-оригинал на 3.6e-7 (п. 2) — формулы
  воспроизводят исходный расчёт, а не только похожи текстом.
(b) STOP при |crosscheck| > 1e-3 — п. 2 (ветки raise/finish на месте, rc=3).
(c) `tools/artifact_io.dump_json_atomic`: `json.dump(obj, f, ensure_ascii=False, indent=1,
    allow_nan=False)` + `tmp = f"{path}.tmp.{pid}"` + `flush`+`fsync` + `os.replace(tmp, path)` —
    NaN/inf → ValueError (падение, а не запись), атомарность гарантирована. Артефакт парсится
    строгим json (проверено при ревью).
(d) d_3,gf obs — ЧИТАЕТСЯ, не пересчитывается: `obs = profile["layers"][str(l)]["d3_by_r"]["gf"]["1"]`
    (из E-32r3 json, TZ §3: «наблюдённое — из E-32r3 json, не пересчитывать»); скрипт считает
    только gap_pct/z из зафиксированного obs. Численно: obs_median == profile на всех 6 слоях.

## 8. Сводка vs артефакт (spot-check 5 чисел) — PASS

1. `2.522e-07` (сводка §1, L6) = `meta.crosscheck["6"] = 2.5222540945765703e-07` ✓
2. `0.09617` (сводка §2, L23 row15) = медиана `layers["23"].quad_row_15` = 0.096169 ✓
3. `1.570814 / 0.031255` (сводка §3, N7) = `null_N7.value = 1.570814172929635`,
   `null_N7.sd = 0.031254665503455556` ✓
4. `1.570597, q01 1.497694, q99 1.641361` (сводка §3, MC) = `meta.mc` ✓
5. `4.41 / +2.22` (сводка §3, L18) = `d3_gf["18"].gap_pct = 4.410277764811701`,
   `z_single = 2.2165416611982978` ✓
Доп. сверки: диапазон «gap = 4.41–5.59 %» = min/max gap_pct (L18/L22) ✓; «z = +2.22–+2.81»
= min/max z ✓; «наблюдённое 1.483–1.501» = min/max obs_median (L22/L18) ✓; «docs 32» — 32
записи на слой ✓; шапка сводки (script sha, git head, seed, threads) = meta ✓; финальная строка
сводки `C4_DONE` ✓.

---

## VERDICT: PASS

Все 8 пунктов — PASS; ни одного сомнительного числа (каждое пересчитано или сверено побайтово).
Замечания:

- MAJOR: нет.
- MINOR-1: TZ §4 (пре-рег) требует в сводке сравнения «5 % row» vs «15 % row» **и** «row» vs
  «frob» per слой (фактор); сводка публикует исходную таблицу (факторы вычисляются одним
  делением) + глобальное «row 15 % ≈ 3 × row 5 %». Фактические факторы 15/5 = 2.30 (L6) …
  3.14 (L23): «≈3×» точно только для L22/L23. Приёмка (зазор назван, «слабеет» явно) соблюдена;
  формулировка местами широковата — уточнить при коммите (добавить факторы в таблицу §2).
- MINOR-2: на момент ревью артефакт НЕ закоммичен: `results/exp32r3_quad_frac_recalc.json`
  покрыт `.gitignore:47 (results/*.json)` и не в индексе (`git add -f` — «по решению заказчика»,
  TZ §5, прецедент C2/C3 — ещё не выполнен); сводка `docs/dynamic/STRAYED_C4_RESULT.md` —
  untracked. Не числовая проблема; докоммитить по TZ §5 после ревью.
- NIT-1: список источников в промте ревью устарел (неexistent-пути: `/data/prism/jacobian/exp27b/`,
  `results/_audit_checks/exp32r3_layer_profile.json`, `results/e31_40/exp32r3_checkpoint.pt`,
  «N7 из audit_checks.json» — N7 в `null_registry.json`; `audit_checks.json` записи N7 не содержит).
  Артефакт пиннит правильные пути из TZ §2 — все проверены.
- NIT-2: `log_md5` в RUN_PROVENANCE не покрывает 3 хвостовые строки обёртки (конвенция
  «md5 до записи provenance»); воспроизведено `head -n -3 | md5sum`.
- NIT-3: в `_finish` ветки финального агрегатного STOP пишутся d3/verdict в STOP-артефакт,
  хотя TZ §8.1 говорит «артефакт без verdict»; ветка не срабатывала (пер-doc STOP — та, что
  в TZ §8.1 — verdict не пишет). Гипотетическое расхождение, не влияло на прогон.

C4_ARTIFACT_REVIEW_DONE
