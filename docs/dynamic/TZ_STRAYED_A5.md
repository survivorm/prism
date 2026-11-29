# TZ STRAYED A5 — E-32r.2/3: canonical HC3 + cluster-SE (v2)

## 0. Суть и границы
Runbook: `docs/dynamic/STRAYED_RUNBOOK.md` (пакет A, задача A5).
В E-32r.2/3 «HC3» в проде (exp32r3_layer_profile.ols_hc3 + копия в exp32r2_hessian)
считался как **скаляр на все параметры**: `se_j = sqrt(diag(XᵀX⁻¹)_jj · Σ_i u_i²/(1−h_i)²)`
= `diag(XᵀX⁻¹)·Σw` — НЕ сэндвич (верно только для интерсепта). Машина
`E32-HC3-reanalysis` r1 (`results/exp32r3_hc3_reanalysis.json`) уже пересчитала
честный сэндвич на тех же входах. **v2** добавляет:
1. **Канонический (взвешенный) HC3** в общем виде:
   `Var = (XᵀWX)⁻¹ [ Σ_i w_i² x_i x_iᵀ u_i²/(1−h_ii)² ] (XᵀWX)⁻¹`,
   `h_ii = diag(X(XᵀWX)⁻¹XᵀW)`. В проде fit невзвешенный (W=I) — точечная
   оценка α не меняется (registered rule использует невзвешенный α); при W=I
   формула сводится к стандартному HC3-сэндвичу r1 (скрипт проверяет
   бит-в-бит).
2. **Cluster-робастный SE**: наблюдения кластеризованы по ДОКУМЕНТАМ
   (G=32 документа, 4–69 позиций на документ, итого 1004 на слой);
   независимая единица = документ, не позиция. `S_g = Σ_{i∈g} x_i u_i`,
   `V = (XᵀX)⁻¹ [ (G/(G−1)) Σ_g S_g S_gᵀ ] (XᵀX)⁻¹`, df = G−1. Плюс
   чувствительность с полным фактором G/(G−k), k=2.
3. **perm_p убран** (r1 зафиксировал: degenerate — под перестановкой y
   завышенный SE растёт монотонно).

Диск-only. Store НЕ перепускается: входы (dp_v/nb_v по документам) — из
`results/exp32r3_checkpoint.pt`; порядок доков sorted (как в r1).

## 1. Фактические исполняемые правила (машина self-explanatory)
- `machine = "hc3_sandwich"`, `machine_subrevision = "v2"`.
- Модель: `nb ~ alpha·|dp| + beta` (OLS, невзвешенный fit; α — тот же, что
  прод/r1; registered rule не меняется).
- SE_old (buggy): `diag(XᵀX⁻¹)·Σw` → `alpha_p_old`, `B_old`.
- SE_new (canonical HC3, W=I): стандартный сэндвич → `alpha_p_new`, `B_new`.
- SE_cluster (cluster=документ, G/(G−1), df=G−1): `alpha_p_cluster`,
  `B_cluster`.
- Decision rule: two-sided p < 0.05 => (B) accepted (НЕ меняется).
- **Окончательный вердикт по (B) — по cluster-SE** (независимая единица =
  документ); HC3 — промежуточный (без кластеров), buggy — WITHDRAWN in v2.
- A (gauge-структура) и C (нет отдельной û-модальности) не зависят от SE —
  зафиксированы из `results/exp32r3_layer_profile.json` (не пересчитываются).

## 2. Формулы (для ревью)
- Fit: X = [1, x] (n×2), `XtX_inv = (XᵀX)⁻¹`, `β = XtX_inv·Xᵀy`, `u = y − Xβ`.
- Leverage: `h_ii = diag(X(XᵀX)⁻¹Xᵀ)`.
- Buggy: `se_j = sqrt(XtX_inv[j,j] · Σ_i u_i²/(1−h_ii)²)`.
- Canonical HC3 (W=I): `V = (XᵀX)⁻¹ [ Σ_i x_i x_iᵀ u_i²/(1−h_ii)² ] (XᵀX)⁻¹`.
- Cluster: `S_g = Σ_{i∈g} x_i u_i` (2-вектор), `Meat = Σ_g S_g S_gᵀ` (2×2),
  `V_c = (XᵀX)⁻¹ [ (G/(G−1))·Meat ] (XᵀX)⁻¹`; `se_1 = sqrt(V_c[1,1])`.
- p: `2·t.sf(|β_1/se_1|, df)`; df = n−2 (HC3/buggy), df = G−1 (cluster).

## 3. Входы / источники
- `results/exp32r3_checkpoint.pt` (сырые пары dp_v/nb_v по документам, 32 дока/слой).
- `results/exp32r3_layer_profile.json` (published alpha/alpha_se/alpha_p + A/C).
- `results/exp32r3_hc3_reanalysis.json` (r1: канонический HC3 — repro-ориентир).
- Скрипт: `experiments/e31_40/exp32r_hc3_v2.py`.

## 4. Критерии приёмки (артефакт results/exp32r_hc3_v2.json)
1. **Repro-check vs r1**: `alpha`, `alpha_se_hc3`, `alpha_p_hc3`, `alpha_se_buggy`
   совпадают с r1 на всех 6 слоях (max_rel_err < 1e-6). Ключевая проверка:
   canonical HC3 (W=I) обязан воспроизвести r1 побайто.
2. **Cluster-SE >= HC3-SE** на всех слоях (кластеризация завышает SE).
3. Оба вердикта (old/new) в артефакте; old помечен
   `old_verdict_status = "WITHDRAWN in revision v2 (багованная SE)"`.
4. `A/B/C_old/new` (+ `ABC_cluster`): A и C неизменны, B — по SE.
5. `rule` — в словах и формулах (раздел 1-2).
6. `cluster_se` опубликован (headline) + чувствительность G/(G−k).
7. `perm_p` отсутствует.
8. Provenance: sha256 checkpoint/r1/скрипта, git_commit, started/finished.
9. Self-test (формулы на синтетике) в артефакте: `self_test.ok = true`,
   включая `cluster_ge_hc3`, `hc3_W1_matches_r1_formula`.

## 5. Формат
Артефакт `results/exp32r_hc3_v2.json` (машина hc3_sandwich v2), сводка
`docs/dynamic/STRAYED_A5_RESULT.md` (завершается маркером `A5_DONE`).

## 6. Ограничения / что НЕ доказано
- Cluster-SE — это SE для среднего эффекта α при кластеризации по документам;
  это НЕ тест на внутри-документную динамику.
- G=32 кластера — маловыборочный режим; df=G−1=31, фактор G/(G−1) — стандартная
  поправка; чувствительность G/(G−k) опубликована.
- Веса W=I (невзвешенный fit, как в проде) — точечная оценка α не меняется;
  взвешенный вариант (W≠I) НЕ является headline (меняет α, это другой fit) —
  формула реализована и проверена self-test'ом, но в прод-путь не входит.
- A/C не пересчитаны (не зависят от SE).

TZ_STRAYED_A5_DONE
