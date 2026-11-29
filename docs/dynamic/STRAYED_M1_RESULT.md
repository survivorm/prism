# STRAYED M1 — результат (гейт CL3: `tools/strayed_params_check.py`)

Machine: **strayed_params_check r1** — disk-only инструмент. Артефакт:
`results/_audit_checks/params_check.json`. Официальный trackio-run:
`strayed_params_check_r2` (r1 — промежуточный прогон пре-ревью скриптом, не
засчитывается; TZ v1.1 §6).

## Вердикт: `params_check_pass_0mismatches`

- **Скоуп:** 283 .json (results/ + results/_audit_checks/, 2 уровня; кэши
  `*_jcache*`/`*.npz`/`results/archive/` вне glob'ов); 72 с непустым `params`;
  57 с релевантными полями (`n_samples`/`layers`/`token_set`/`K`).
- **Результат:** 107 checks; **mismatches = 0** (RC=0); dead_param_candidates
  = 0. Распределение (из артефакта `checks`):

  | field | pass | mismatch | inconclusive |
  |---|---|---|---|
  | K | 0 | 0 | 42 |
  | n_samples | 1 | 0 | 35 |
  | layers | 1 | 0 | 28 |
  | token_set | 0 | 0 | 0 (артефактов с list-`token_set` в params нет) |
  | **Итого** | **2** | **0** | **105** |

  Inconclusive — ожидаемо: правила «фактического» (TZ §2) по определению
  покрывают только артефакты с top-level-источниками; CL3-политика —
  inconclusive в отчёт, не в RC.
  (Пре-ревью у скрипта было 2 dead_param_candidates — e2_argmin_stability:
  layers и e6_nulls_power:n_samples — оба false-positive от неполного AST
  (dict-ключ str / keyword.arg); после MINOR-2-фикса ast_used=true — оба
  кандидата сняты.)

## Spot-checks (TZ §8.3, вручную)
- **(a) `results/e2_argmin_stability.json` — layers:** declared [6,12,18,22,23];
  observed по строгим L-ключам (рекурсия ≤4) = [6,12,18,22,23] → **pass**.
  (Без MAJOR-1-фикса голые ключи 8/32/64/128 из /per_k_layer дали бы ложный
  mismatch — exec-подтверждено в TZ-ревью.)
- **(b) `results/exp01_coherence_v6.pinned.json` — n_samples:** declared 8;
  top-level нет `n_docs`/`n_positions`/`n_draws` и list'ов `samples`/`docs`/
  `positions` (вручную: все None) → **inconclusive** — совпадает с артефактом.
- **Дополнительно (единственный n_samples pass):** `results/exp6_kl_baseline.json`
  declared 16 — через fallback-list `kl_final_per_sample` (len 16; семантически
  per-sample — совпадение содержательное, не случайное).

## Промежуточные прогоны (прозрачность)
- trackio `strayed_params_check_r1` (21:54 МСК) — скрипт ДО TZ-ревью
  (layers `L?(\d+)` + AST без keyword/Constant): mismatches 0, но
  dead_candidates 2 (false-positive); не засчитывается.
- trackio `strayed_params_check_r2` (22:08 МСК) — финальный скрипт
  (script_sha 386b209d…); официальный артефакт — от него.

## Строки для заказчика
- Mismatch'ов нет — править params в артефактах нечего.
- Inconclusive (105/107) — ожидаемо: правила «фактического» по определению
  покрывают только артефакты с top-level-источниками; CL3-политика —
  inconclusive не блокирует.

## Провенанс
- script_path: tools/strayed_params_check.py
- script_sha256: 386b209d28736a1575eaf44b2261664065cb90843da9c6802f89fe02b5e486d3
- git_commit: ce8316c (на момент прогона)
- trackio: strayed_params_check_r2 (status ok, rc 0, duration 0.9s, model none)
- started/finished: 2026-11-29T22:08:10+0300 / 2026-11-29T22:08:12+0300 (артефакт)
- log_md5: trackio log_md5=null (лог /tmp/strayed_params_check_r2.log)

## Отчёт о диффе (runbook п.10)
Канон (paper/ref-exp/strayed_experiments/strayed_TZ) не тронут. Свои файлы:
`tools/strayed_params_check.py`, `results/_audit_checks/params_check.json`,
эта сводка, TZ + ревью-файлы (docs/dynamic/TZ_STRAYED_M1*).

M1_DONE
