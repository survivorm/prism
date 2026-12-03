# ШАГ 2: ячейка `id_lowrank` в `experiments/e16/e16s_sb2c_relation.py`

Каталог: `/home/survivor/work/prism`. Файл — копия машины r3, которую ты уже сделал на шаге 1.
Правь ТОЛЬКО этот файл. Ничего не запускай на сторе, kaggle и `run_one.sh` не трогай.

## Что добавить (ровно это)

1. Константы рядом с `EST_KINDS` (строка ~69):
```python
K_GRID = (1, 2, 4, 8, 16, 32, 64)      # ранги усечения Δ̂ (ТЗ §2.1); k=D в кривую не входит
LR_KINDS = ("id_lowrank",)             # λ наследуется от id_dense, своего LOO-выбора нет
```
`EST_KINDS` НЕ меняй (там ячейки с собственным LOO-выбором λ).

2. `Estimator.__init__(self, kind, D, group=M.GROUP, rank=None)`:
   `assert kind in EST_KINDS + LR_KINDS`; для `id_lowrank` требуется `rank` (1..D), иначе assert.

3. `Estimator.fit(...)` — новая ветка ПЕРВОЙ (до `zero_dense`):
```python
if self.kind == "id_lowrank":
    Dm = M.solve_ridge(G, B - G, lam_rel)                     # fp64
    U, S, Vh = torch.linalg.svd(Dm, full_matrices=False)
    k = int(self.rank)
    Dk = (U[:, :k] * S[:k]) @ Vh[:k]
    A = I + Dk
    return {"W": A.float(), "lam": lam, "rank": k,
            "sv": S[:min(k, 64)].clone(), "tail2": float((S[k:] ** 2).sum()),
            "head2": float((S[:k] ** 2).sum())}
```
(состояние — одна матрица `W`, как у `id_dense`; `apply`/`predict64`/`dense_matrix` уже работают
через `"W"` — новых веток там НЕ добавляй).

4. `Estimator.n_params()`:
```python
if self.kind == "id_lowrank":
    return self.D * self.D if self.rank == self.D else 2 * self.rank * self.D
```
(в r3 функция для неизвестного вида вернула бы `D` — не допускай этого).

5. `Estimator.dist_from_I(st)`: для `id_lowrank` — `sqrt(st["head2"] + st["tail2"]) / sqrt(D)`
   (должно совпасть с `‖A−I‖_F/√D`; проверка — в self-check).

6. Хелпер сразу после `fit_fixed_lam` (SVD считается ОДИН раз на (фолд, λ), не на каждый k):
```python
def fit_lr_sweep(g_all: dict, fold_g: list[dict], lam_rel: float, ranks=K_GRID) -> dict:
    """{k: {"states": [по фолдам], "in": state, "pub": fit_pub(...)}} при ОДНОМ λ (ТЗ §2.1)."""
```
Внутри: для каждого k — `Estimator("id_lowrank", D, group, rank=k)`; состояния фолдов через
`g_diff(g_all, fg)`; `pub = fit_pub(est, g_all, lam_rel, r2_loo_by_rank[k], {}, in_state,
lam_rel_source="inherited_from_id_dense")`. `r2_loo_by_rank[k]` = out-of-fold R² **этого** k
(`sse/sst` по 8 фолдам, `sst = ‖h_F[test]‖²`, тот же критерий, что `loo_curve`); `sst` можно взять
общим на все k (он от k не зависит) — считать один раз.

7. В `--self-check` (функция `self_check`, структура dict) добавь ключ `lowrank` = новая функция
`check_lowrank()`:
   - `D=64`, `group=8`, `torch.manual_seed(M.SEED)`, `h, h_F = randn(256, D)`, `G`, `B` как в `check_cells`;
   - (а) `A(k=0)` через усечение `Δ̂` нулевого ранга == `I` ровно (`torch.equal`);
   - (б) `k=D`: `‖dense_matrix(k=D) − dense_matrix(id_dense при том же λ)‖_F/‖·‖_F ≤ 1e-12`;
     и через fp32 `apply` — `≤ 1e-6`;
   - (в) `n_params`: 128/256/512/1024/2048/4096/8192 для `K_GRID` при D=64 → пересчитай формулу
     `2kD` и убедись, что совпало; при `k=D` — `D²`;
   - (г) `dist_from_I` == `‖A−I‖_F/√D` (1e-9) и **строго** растёт по `K_GRID`;
   - (д) `predict64(h, st) == h @ dense_matrix(st)` (rel < 1e-6);
   - (е) синтетика ранга 3: `Dm = U @ torch.diag(torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64)) @ V.T`,
     где `U, V` — `torch.linalg.qr(randn(D, 3))[0]`; посчитать `s = svd(Dm).S`; проверить
     `share_after(k) = Σ_{i>k}s_i²/Σs_i²`: `share_after(1) = 0.23809524 ± 1e-6`,
     `share_after(2) = 0.04761905 ± 1e-6`, `share_after(3) = 0`, `rank_eff_95 = 2`
     (определение: минимальный k с `share_after(k) ≤ 0.05`); усечение при `k=3` точно до 1e-12;
   - все числа положить в возвращаемый dict (это и есть доказательство, а не «глазами»).

8. В `check_cells()` ассерт `n_params_real_D1024_g128` больше не должен падать: он проверяет 5 старых
   видов — оставь его как есть, но добавь отдельный ключ `n_params_lowrank_real_D1024_g128` =
   `{k: Estimator("id_lowrank", 1024, M.GROUP, rank=k).n_params() for k in K_GRID}` и ассерт
   `{1: 2048, 8: 16384, 64: 131072}` для трёх значений.

## Проверки (обязательны, покажи вывод)

```
python3 experiments/e16/e16s_sb2c_relation.py --help >/dev/null && echo HELP_OK
python3 experiments/e16/e16s_sb2c_relation.py --self-check 2>&1 | tail -30
```
`--self-check` обязан пройти rc=0 и напечатать блок `lowrank` с числами (если он читает стор — значит
ты добавил не туда: `self_check()` стора не требует).

## Отчёт

sha256 файла, `HELP_OK`, хвост вывода `--self-check` с числами `lowrank`, перечень того, что НЕ сделано
(ожидаемо: композит, диагностика, гейты, метки, интеграция в поток), последняя строка `EXEC_DONE`.
Если тождество (б) или (д) не выполняется — `EXEC_STOP` с числом расхождения.
