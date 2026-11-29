# STRAYED A2 — STOP (E-4: фикс. базис + контроль весов)

Runbook: `docs/dynamic/STRAYED_RUNBOOK.md`, пакет A, задача A2 (№16).

## STOP: для фикс. базиса нужен новый forward → решение заказчика (Kaggle)

Правило STOP из runbook: «если для фикс. базиса нужен новый forward — STOP
(только Kaggle, решение заказчика)». Проверено, что новый forward НЕИЗБЕЖЕН:

1. **Е-4 — cross-model (4B → 0.8B)**, метрика `jacobian_gap(J_L, J_S, E_L, E_S,
   probs)`: нужен Якобиан **обоих** моделей на фикс. U128-базисе.
2. **Сырых Якобианов E-4 в кэше нет.** `results/exp4_k_sensitivity.json` и
   `results/exp4_u_sensitivity.json` хранят только агрегированные потери
   (`K={4..256}` → per-pair loss); скрипты
   `experiments/e01_10/exp4_k_sensitivity.py` / `exp4_u_sensitivity.py` Якобианы
   не сохраняют (вычисляют `compute_jacobian_for_tokens` → `jacobian_gap`
   на лету, в артефакт только loss).
3. **Существующие jcache — single-model 0.8B.** `/data/stage/jc_a` (L6/12/18),
   `/data/stage/jc_b` (L19/22/23): `exp27b_jcache_*.pt`, D=1024, `JR`/`P128`/
   `H` — Якобианы одной модели (0.8B), cross-слойные пары (S1B: «E_L=E_S — одна
   модель»). Якобианов 4B (D=2560) для E-4-сэмплов нет нигде
   (`find /data -iname "*exp4*"` → только JSON потерь).
4. **Фикс. U128-базис ≠ union вложенных top-K.** Даже если бы Якобианы
   вложенных top-K (4..256) были сохранены, фикс. базис «один на все позиции»
   + невложенные K-подмножества из пула (seed-детерминированные, НЕ top-K)
   требуют Якобианов на новом множестве токенов — нового forward (per-token
   backward через `compute_jacobian_for_tokens`).

## Что готово к Kaggle-запуску (спека для заказчика)

Скрипт (написать при согласовании): `experiments/e01_10/exp4_fixed_basis.py`
(модель — exp4_k_sensitivity.py).

- **Входы:** те же сэмплы/слои, что в E-4 (6 par: 0→0, 6→4, 12→9, 18→13,
  24→18, 30→22; N=1 в проде — зафиксировано в params, не «чинится» задним
  числом).
- **Фикс. U128-базис:** top-128 по softmax финальных логитов 4B (один набор
  на все K — «один на все позиции»); Якобианы J_L/J_S на U128 считаются ОДИН
  раз на пару слоёв, все K-подмножества — row-субсетингом (без новых forward).
- **Контроль (i):** Δ_i(K) = `jacobian_gap` на невложенных K-подмножествах
  U128 (независимые случайные K-подмножества из пула, fixed seed, K ∈
  {4,8,16,32,64,128}), веса = renormalized softmax, как в проде.
- **Контроль (ii):** Δ_ii(K) — те же подмножества, **равные (uniform) веса**.
- **Контроль (iii):** Δ_iii(K) — те же подмножества, веса **перемешаны между
  токенами** (permutation внутри подмножества, fixed seed): если весовой путь
  мёртв — результат не меняется; S1B (`results/_audit_checks/s1b_weight_path.
  json`, weight_path_dead=false: shuffled_probs t=−32/−109, shuffled_tokens
  t=+455/+127) предсказывает, что путь ЖИВ — (iii) обязан изменить числа.
- **Приёмка (runbook):** H2 подтверждён ⟺ эффект (сходимость/плоскость Δ(K)
  при K ≥ 64) сохраняется на (i)+(ii) и (iii) показывает живой весовой путь;
  иначе — H2 снят (сходимость E-4 была артефактом вложенности+ренормировки).
- **Артефакт:** `results/exp4_fixed_basis.json` (machine/subrev, rule, три
  кривые Δ(K) × 6 par, seed, script_sha, sources).

## Провенанс

- `results/exp4_k_sensitivity.json` sha256: 3e1f761c62f5bbe2d9b77e5e1ccf08f26104afe5c2423429a330f99afe9d128d
  (проверено `sha256sum`).
- Скрипты E-4: `experiments/e01_10/exp4_k_sensitivity.py`, `exp4_u_sensitivity.py`
  (только loss в артефакте, без J — проверено по коду).
- jcache: `/data/stage/jc_a` (L6/12/18), `/data/stage/jc_b` (L19/22/23), D=1024
  (single-model 0.8B) — проверено содержимое (`JR`/`P128`/`H`, params_raw).
- S1B: `results/_audit_checks/s1b_weight_path.json` (weight_path живой).

Канон не тронут. Ожидание решения заказчика: Kaggle-kernel (forward 4B+0.8B,
J-на U128) либо снятие A2.

A2_STOP_DONE
