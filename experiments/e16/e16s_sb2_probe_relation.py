#!/usr/bin/env python
"""E16S SB2-probe: РАЗВЕДОЧНЫЙ (не пре-регистрированный) зонд оценщиков транспорта.

Мотив: в SB2 штраф гребня стоит на ‖A‖² (prior «карта = 0»), поэтому в непокрытых
направлениях оценщик схлопывает h в ноль и rescue уходит в −2.6. Но F и Q — один
чекпойнт, E_Q = fake_quant(E_F) бит-в-бит, а RTN масштабирует блоки входной
размерности: истинная карта = I + Δ со структурой «строка × блок». Значит прайор
должен стоять на ‖A − I‖², а не на ‖A‖², и/или карту надо ограничить диагональю.

Зонд сравнивает 4 оценщика на одних и тех же точках/фолдах/λ-сетке:
  zero_dense  — текущий SB2  (solve(G, B))            rescue(ref)
  id_dense    — I + solve(G, B − G)                   «отношение» A↔B
  id_diag     — 1 + (B−G)_jj/(G_jj+λ), покомпонентно   «диагональ отношения»
  zero_diag   — B_jj/(G_jj+λ)                          контроль: диагональ без якоря
Плюс кандидаты Q и EF (fit-free) как калибровка.

РАСШИРЕНИЕ r3 (ТЗ E16S SB2b §5, M5, A1) — зонд прогоняется на N=16 ДО полной сетки и обязан
содержать все деградационные контроли, чтобы они впервые брались не в боевом прогоне:
  P        — перестановка строк словаря (G-P);
  null     — плотная карта на разорванных парах (zero_dense-прайор);
  null_id  — identity-прайор на разорванных парах, λ унаследован от zero_dense (ТЗ §2, Б-1);
  uni      — равномерные логиты: KL(uni‖F) из накопителя cross_uni, без матричного прохода (§1.4);
  λ-сетка  — расширена до 1e3 с флагом lam_at_boundary (§2, G-lam);
  G-anchor-regen — якорь смоука перегенерирован ТЕКУЩИМ кодом, допуск 1e-4 относительного (§4).
G-null в r3 разведён: ok = ТОЛЬКО поведенческий член rescue(null) < −1 (STOP-член), а KL-сравнение —
флаг `g_null_informative`, в STOP не входящий (A1; в r2 ок и флаг были взаимоисключающими).
Ячейка id_block (8 192) в зонде не нужна — она относится к полной сетке машины (§5).

СТАТУС: exploratory. Вердиктов не публикует (art["verdicts"] = null): только измерения гейтов
и аргумент к решению о запуске полной сетки (STOP-5, §7.5).
Маркер: E16S_SB2_PROBE_DONE (при падении — E16S_SB2_PROBE_CRASH, rc=1).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import e16s_sb2_sweep as M  # noqa: E402  (Acc, kfold, gram, solve_ridge, Trackio, san, ...)

OUT = ROOT / "results/E16s"
OUT_NAME = "sb2_probe_relation.json"
REV = "r3"                     # зонд расширен по ТЗ §5 (M5) + r3/A1: G-null разведён
LOG_REL = "logs/E16s/e16s_sb2_probe_relation.log"
NAMES = ("Q", "EF", "zero_dense", "id_dense", "id_diag", "zero_diag", "P", "null", "null_id")
EST_KINDS = ("zero_dense", "id_dense", "id_diag", "zero_diag")
# λ_rel-сетка ТЗ §2 (r2, M2): 8 значений, 1e1…1e3 — ДЕСКРИПТИВНАЯ ветка (LOO-оптимум по
# смоуку внутренний, данные их не выберут). Это не «та же константа, что M.LAM_GRID_HID»
# (sweep.py:44, 5 значений): SB2 r1 остаётся со своей сеткой, здесь — расширенная своя.
LAM_GRID_REL = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)
GATE_REL_TOL = 1e-4            # ТЗ §4 (m5): относительный допуск G-ref/G-EF-floor/G-anchor-regen
GATE_NULL_RESCUE_MAX = -1.0    # ТЗ §4 G-null: rescue(null) < −1
GATE_P_MAX = -0.5              # ТЗ §4 G-P (совпадает с sweep.py:55)
MODEL_DIR = Path(os.environ.get("PRISM_E16S_MODEL_DIR", "/data/Qwen/Qwen3.5-0.8B"))  # V (§1.4)
# ^ env-override для ядра Kaggle: модель не смонтирована, config.json едет датасетом
N_PASSES = 10                  # Q, EF, 4 оценщика, P, null, null_id, z_F (для сметы §6)
GFLOP_PER_POS = 1024 * 248320 * 2 / 1e9       # 0.50856 GFLOP/позиция (ТЗ §6)
GFLOPS_MEASURED = 96.6                         # 6 потоков, измерено в SB2 (§6)


class AccU(M.Acc):
    """M.Acc + KL(uni‖F): ТЗ §1.4/§4 (M1). kl_uni = mean_p[−⟨ln F⟩_V] − ln V.

    Считается из уже посчитанного `plf` (log-softmax fp64 [n,V]) тем же накопителем, что и
    все остальные кандидаты, на тех же позициях — стоимость 0 матричных проходов (ТЗ §6).
    Деление на V обязательно: иначе «суммы по словарю» вместо средних.
    """

    def __init__(self, keep_pos: bool = False):
        super().__init__(keep_pos)
        self.cross_uni = 0.0                      # Σ_p Σ_v (−plf[p,v])

    @torch.no_grad()
    def add(self, zc: torch.Tensor, zf: torch.Tensor, plf: torch.Tensor) -> None:
        super().add(zc, zf, plf)
        self.cross_uni += float(-plf.sum(1).sum())

    def kl_uni(self, V: int) -> float:
        return self.cross_uni / (max(self.n, 1) * V) - math.log(V)


def lam_at_boundary(lam_rel: float) -> bool:
    """ТЗ §4 G-lam: оптимум на краю расширенной сетки ⇒ выбор вырожден (кривая монотонна)."""
    return lam_rel in (LAM_GRID_REL[0], LAM_GRID_REL[-1])


def pub_fit(est: "Estimator", lam_rel: float, fold_state: list[dict], in_state: dict,
            grid: dict, G_all: torch.Tensor) -> dict:
    """Словарь фита с ключами ТЗ §5: `lam` — абсолютный λ=λ_rel·mean diag G, `lam_rel` — сеточный."""
    return {"lam": M.lam_abs(G_all, lam_rel), "lam_rel": lam_rel,
            "lam_at_boundary": lam_at_boundary(lam_rel),
            "r2_loo": grid.get(f"{lam_rel:g}", float("nan")), "r2_loo_grid": grid,
            "n_params": est.n_params(), "dist_from_I": est.dist_from_I(in_state),
            "folds": fold_state, "in": in_state}


def fit_pub(f: dict) -> dict:
    """Только сериализуемые поля фита в артефакт (folds/in — тензоры, в JSON не идут)."""
    return {k: f[k] for k in ("lam", "lam_rel", "lam_at_boundary", "r2_loo", "r2_loo_grid",
                              "n_params", "dist_from_I")}


def sq(x: torch.Tensor) -> float:
    return float((x.double() ** 2).sum())


class Estimator:
    """Оценщик карты в конвенции H_F ≈ H_Q A. fit(G,B,lam) -> объект, apply(h)->h'."""

    def __init__(self, kind: str, D: int):
        assert kind in ("zero_dense", "id_dense", "id_diag", "zero_diag"), kind
        self.kind, self.D = kind, D

    def _lam(self, G: torch.Tensor, lam_rel: float) -> float:
        return M.lam_abs(G, lam_rel)

    def fit(self, G: torch.Tensor, B: torch.Tensor, lam_rel: float) -> dict:
        lam = self._lam(G, lam_rel)
        if self.kind == "zero_dense":
            return {"W": M.solve_ridge(G, B, lam_rel)}
        if self.kind == "id_dense":
            Dm = M.solve_ridge(G, B - G, lam_rel)
            return {"W": Dm + torch.eye(self.D, dtype=Dm.dtype)}
        dgG, dgB = G.diagonal(), B.diagonal()
        if self.kind == "id_diag":            # A = I + diag(d), d_j = (B−G)_jj/(G_jj+λ)
            return {"d": (dgB - dgG) / (dgG + lam)}
        return {"d": dgB / (dgG + lam)}       # zero_diag: чистый покомпонентный масштаб

    def apply(self, h: torch.Tensor, st: dict) -> torch.Tensor:
        assert (h.dim(), h.shape[1]) == (2, self.D), f"ожидалось [n,{self.D}], дано {tuple(h.shape)}"
        if "W" in st:                       # W в fp64 -> считаем в fp64, отдаём fp32
            return (h.double() @ st["W"]).float()
        s = (1.0 + st["d"]).float() if self.kind == "id_diag" else st["d"].float()
        return h * s

    def n_params(self) -> int:
        """Число параметров ячейки (ТЗ §2): плотная 1 048 576, диагональ 1 024."""
        return self.D * self.D if self.kind in ("zero_dense", "id_dense") else self.D

    def dist_from_I(self, st: dict) -> float:
        Im = torch.eye(self.D, dtype=torch.float64)
        if "W" in st:
            return float((st["W"] - Im).norm() / self.D ** 0.5)
        d = st["d"].double()
        return float((d.norm() if self.kind == "id_diag" else (d - 1.0).norm()) / self.D ** 0.5)


def fit_estimator(est: Estimator, h_Q: torch.Tensor, h_F: torch.Tensor, folds: list[dict]) -> dict:
    """λ по честному LOO-R² (та же статистика, что в SB2 hid_params: sst = ‖h_F[te]‖²)."""
    G_all = M.gram(h_Q)
    B_all = h_Q.double().T @ h_F.double()
    fold_GB = [(M.gram(h_Q[f["test"]]), h_Q[f["test"]].double().T @ h_F[f["test"]].double())
               for f in folds]
    grid, best_state, best_lam = {}, None, None
    for lam_rel in LAM_GRID_REL:
        sse = sst = 0.0
        states = []
        for f, (Gt, Bt) in zip(folds, fold_GB):
            st = est.fit(G_all - Gt, B_all - Bt, lam_rel)
            pred = est.apply(h_Q[f["test"]].double(), st)
            sse += sq(pred - h_F[f["test"]].double())
            sst += sq(h_F[f["test"]].double())
            states.append(st)
            del pred
        grid[f"{lam_rel:g}"] = 1.0 - sse / sst if sst > 0 else float("nan")
        if best_lam is None or grid[f"{lam_rel:g}"] > grid[f"{best_lam:g}"]:
            best_lam, best_state = lam_rel, states
    return pub_fit(est, best_lam, best_state, est.fit(G_all, B_all, best_lam), grid, G_all)


def fit_fixed_lam(est: Estimator, h_Q: torch.Tensor, h_F_t: torch.Tensor,
                  folds: list[dict], lam_rel: float) -> dict:
    """Фит при ЗАДАННОМ λ_rel, без LOO-выбора (ТЗ §2: λ для null/null_id наследуется от
    zero_dense в той же точке N; отдельного выбора λ для них машина не делает).
    r2_loo для разорванных пар не публикуется (nan → None в артефакте)."""
    G_all = M.gram(h_Q)
    B_all = h_Q.double().T @ h_F_t.double()
    fs = []
    for f in folds:
        Gt, Bt = M.gram(h_Q[f["test"]]), h_Q[f["test"]].double().T @ h_F_t[f["test"]].double()
        fs.append(est.fit(G_all - Gt, B_all - Bt, lam_rel))
    grid = {f"{lam_rel:g}": float("nan")}
    return pub_fit(est, lam_rel, fs, est.fit(G_all, B_all, lam_rel), grid, G_all)


def run_point(N_docs: int, store: dict, E_F: torch.Tensor, E_Q: torch.Tensor,
              V_vocab: int) -> dict:
    """Одна точка сетки зонда (расширена по ТЗ §5).

    Все кандидаты считаются на ОДНИХ позициях (MAX_EVAL_POS, тот же stride, тот же класс
    накопителя AccU) — одинаковая статистика на обеих сторонах сравнения (AGENTS п.1).
    Кандидаты: Q, EF (fit-free), 4 оценщика (LOO-карты), P (перестановка строк), null и
    null_id (разорванные пары, λ унаследован от zero_dense), uni (из plf, без матрицы).
    """
    t0 = time.time()
    V, D = E_F.shape
    lens = store["T_d"][:N_docs]
    docs = M.doc_slices(lens)
    n_pos = sum(T - M.ROWMIN for T in lens)
    h_F, h_Q = store["h_F"][:n_pos], store["h_Q"][:n_pos]
    stride = max(1, math.ceil(n_pos / M.MAX_EVAL_POS))
    eval_pos = torch.arange(0, n_pos, stride)
    ev_mask = torch.zeros(n_pos, dtype=torch.bool)
    ev_mask[eval_pos] = True
    M.log(f"N_docs={N_docs} позиций={n_pos} оцениваем={int(ev_mask.sum())} (stride={stride})")

    folds = M.kfold(docs, M.K_BLOCKS)
    fold_of = M.doc_to_fold(folds, len(docs))
    assert len(set(fold_of)) == len(folds)
    assert sum(f["test"].numel() for f in folds) == n_pos, "фолды не покрывают позиции ровно один раз"

    ests, ests_null, fits = {}, {}, {}
    for kind in EST_KINDS:
        est = Estimator(kind, D)
        ests[kind] = est
        fits[kind] = fit_estimator(est, h_Q, h_F, folds)
        r = fits[kind]
        M.log(f"  {kind:11s} lam_rel={r['lam_rel']:g} lam={r['lam']:.6g} r2_loo={r['r2_loo']:.4f} "
              f"dist_I={r['dist_from_I']:.4f} params={r['n_params']} edge={r['lam_at_boundary']}")

    lam0 = fits["zero_dense"]["lam_rel"]          # ТЗ §2: λ null/null_id наследуется от zero_dense
    ests_null["null"] = Estimator("zero_dense", D)
    ests_null["null_id"] = Estimator("id_dense", D)
    h_F_shuf = h_F[torch.randperm(n_pos, generator=torch.Generator().manual_seed(M.SEED))]
    for nm in ("null", "null_id"):
        fits[nm] = fit_fixed_lam(ests_null[nm], h_Q, h_F_shuf, folds, lam0)
    M.log(f"  null/null_id: lam_rel унаследован от zero_dense={lam0:g}, "
          f"lam={fits['null']['lam']:.6g}, params={fits['null']['n_params']}")

    perm = torch.randperm(V, generator=torch.Generator().manual_seed(M.SEED))

    def z_permrows(hq):
        out = torch.empty(hq.shape[0], V)
        for j in range(0, V, 8192):
            out[:, j:j + 8192] = hq @ E_F[perm[j:j + 8192]].T
        return out

    acc = {nm: AccU() for nm in NAMES}
    with torch.no_grad():
        for i_doc, dpos in enumerate(docs):
            pos = dpos[ev_mask[dpos]]
            if pos.numel() == 0:
                continue
            hq, hf = h_Q[pos], h_F[pos]
            zf = hf @ E_F.T
            plf = torch.log_softmax(zf.double(), dim=-1)
            k = fold_of[i_doc]
            acc["Q"].add(hq @ E_Q.T, zf, plf)
            acc["EF"].add(hq @ E_F.T, zf, plf)
            for kind, est in ests.items():
                acc[kind].add(est.apply(hq, fits[kind]["folds"][k]) @ E_F.T, zf, plf)
            for nm in ("null", "null_id"):
                acc[nm].add(ests_null[nm].apply(hq, fits[nm]["folds"][k]) @ E_F.T, zf, plf)
            acc["P"].add(z_permrows(hq), zf, plf)
            del zf, plf

    out = {nm: a.out() for nm, a in acc.items()}
    kl_q = out["Q"]["kl_mean"]
    assert kl_q > 0, "STOP-3: KL(Q) <= 0"
    assert all(math.isfinite(o["kl_mean"]) for o in out.values()), "STOP-3: NaN в KL кандидата"
    # uni — из накопителя Q: тот же набор позиций, тот же plf, матричного прохода нет (§6)
    out["uni"] = {"kl_mean": acc["Q"].kl_uni(V_vocab), "n_pos": int(acc["Q"].n),
                  "entropy_F": out["Q"]["entropy_F"], "ln_V": math.log(V_vocab)}
    rescue = {nm: 1.0 - out[nm]["kl_mean"] / kl_q for nm in out if nm != "Q"}
    assert all(math.isfinite(v) for v in rescue.values()), "STOP-3: NaN в rescue"
    n_eval = int(ev_mask.sum())
    return {"n_docs": N_docs, "n_pos": n_pos, "n_eval": n_eval, "stride": stride,
            "t_s": round(time.time() - t0, 1), "n_passes": N_PASSES,
            "tflop_est": round(n_eval * GFLOP_PER_POS * N_PASSES / 1e3, 2),
            "d_eff": M.deff(h_F), "candidates": out, "kl": {nm: o["kl_mean"] for nm, o in out.items()},
            "rescue": rescue, "fit": {k: fit_pub(v) for k, v in fits.items()}}


def read_vocab() -> int:
    """V из config.json (ТЗ §1.4: V = text_config.vocab_size, ln V = 12.4225)."""
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    return int(cfg["text_config"]["vocab_size"])


def probe_gates(art: dict, smoke: dict, V_vocab: int, N_gate: int) -> dict:
    """Гейты зонда (ТЗ §4, §5): G-anchor-regen, G-EF-floor, G-P, G-null, G-null-id, G-lam.

    Якоря читаются из артефакта смоука (поле `label`, не `labels`), а не из прозы ТЗ
    (AGENTS п.11). Вердиктов зонд не публикует — только измерения гейтов (ТЗ §5).
    """
    key = str(N_gate)
    assert key in art["points"], f"нет точки N={N_gate} — гейты зонда не вычислены"
    p, r, kl = art["points"][key], art["points"][key]["rescue"], art["points"][key]["kl"]
    g = {}
    ref_hid = smoke["label"]["r_max_hid_loo"]
    rel_hid = abs(r["zero_dense"] - ref_hid) / abs(ref_hid)
    g["G_anchor_regen"] = {"N": N_gate, "measured": r["zero_dense"], "ref": ref_hid,
                           "tol_rel": GATE_REL_TOL, "rel": rel_hid, "ok": rel_hid <= GATE_REL_TOL,
                           "note": "G-anchor-regen (M5): якорь смоука перегенерирован ТЕКУЩИМ кодом"}
    ref_ef = smoke["points"]["16"]["rescue"]["EF"]
    rel_ef = abs(r["EF"] - ref_ef) / abs(ref_ef) if N_gate == 16 else None
    g["G_EF_floor"] = {"N": N_gate, "measured": r["EF"], "ref": ref_ef, "tol_rel": GATE_REL_TOL,
                       "rel": rel_ef, "ok": rel_ef is not None and rel_ef <= GATE_REL_TOL}
    g["G_P"] = {"N": N_gate, "rescue": r["P"], "max": GATE_P_MAX, "ok": r["P"] < GATE_P_MAX}
    informative = kl["null"] > kl["uni"]            # «null по KL дальше от F, чем невежество»
    cat = r["null"] < GATE_NULL_RESCUE_MAX           # поведенческий член = единственный STOP-член
    g["G_null"] = {"N": N_gate, "rescue_null": r["null"], "rescue_max": GATE_NULL_RESCUE_MAX,
                   "kl_null": kl["null"], "kl_uni": kl["uni"], "V": V_vocab,
                   "ln_V": math.log(V_vocab), "ratio_null_over_uni": kl["null"] / kl["uni"],
                   "g_null_informative": bool(informative),
                   "ok": bool(cat),                 # STOP-член (ТЗ §4/§7.5, r3/A1)
                   "note": "r3/A1: ok — только поведение (rescue(null) < −1); KL-сравнение — флаг "
                           "g_null_informative = (KL(null) > KL(uni)), в STOP не входит; при false "
                           "нельзя писать «null хуже равномерного»"}
    g["G_null_id"] = {"N": N_gate, "rescue_null_id": r["null_id"], "rescue_EF": r["EF"],
                      "rescue_null": r["null"], "stop2": bool(r["null_id"] > r["EF"]),
                      "descriptive_diff_vs_null": r["null_id"] - r["null"],
                      "descriptive_abs": abs(r["null_id"]),
                      "note": "STOP только при rescue(null_id)>rescue(EF) (M4); «>null» и ±5 —"
                              " дескриптивны: A_id−A_zero = λ(G+λI)⁻¹"}
    edge = {nm: bool(p["fit"][nm]["lam_at_boundary"]) for nm in EST_KINDS}
    g["G_lam"] = {"N": N_gate, "lam_rel": {nm: p["fit"][nm]["lam_rel"] for nm in EST_KINDS},
                  "lam_at_boundary": edge, "ok": not any(edge.values()),
                  "note": "флаг true = оптимум на краю 1e-4/1e3 ⇒ выбор вырожден, deviations[],"
                          " статус не меняется (ТЗ §4 G-lam)"}
    return g


def self_check() -> dict:
    """Само-аудит зонда на синтетике, без стора: формула KL(uni‖F), флаг края λ-сетки, ёмкости
    ячеек, точность фита, алгебра §4 (A_id − A_zero = λ(G+λI)⁻¹). Расхождение = assert."""
    torch.manual_seed(M.SEED)
    D, Vv, n = 64, 96, 512
    o = {}
    zf = torch.randn(n, Vv)
    plf = torch.log_softmax(zf.double(), dim=-1)
    a = AccU()
    a.add(zf, zf, plf)                                        # zc=zf ⇒ KL(C‖F)=0, n заведётся
    kl_bf = float(((1.0 / Vv) * (math.log(1.0 / Vv) - plf)).sum(1).mean())
    o["kl_uni_formula"], o["kl_uni_bruteforce"] = a.kl_uni(Vv), kl_bf
    o["kl_uni_dev"] = abs(a.kl_uni(Vv) - kl_bf)
    o["kl_self_zero"] = float(a.out()["kl_mean"])
    assert o["kl_uni_dev"] < 1e-10 and a.n == n and abs(o["kl_self_zero"]) < 1e-12, o
    assert abs(a.kl_uni(Vv) - (float(-plf.sum(1).sum()) / (n * Vv) - math.log(Vv))) < 1e-12
    o["lam_at_boundary"] = {f"{x:g}": lam_at_boundary(x) for x in LAM_GRID_REL}
    assert lam_at_boundary(LAM_GRID_REL[0]) and lam_at_boundary(LAM_GRID_REL[-1])
    assert not any(lam_at_boundary(x) for x in LAM_GRID_REL[1:-1])

    h_Q = torch.randn(n, D)
    A_true = torch.eye(D) + 0.05 * torch.randn(D, D)
    h_Fd = h_Q.double() @ A_true.double()
    h_F = h_Fd.float()
    bounds = [round(i * n / M.K_BLOCKS) for i in range(M.K_BLOCKS + 1)]
    folds = [{"test": torch.arange(bounds[i], bounds[i + 1]),
              "train": torch.cat([torch.arange(bounds[j], bounds[j + 1])
                                  for j in range(M.K_BLOCKS) if j != i])}
             for i in range(M.K_BLOCKS)]
    G_all, B_all = M.gram(h_Q), h_Q.double().T @ h_Fd
    for kind in EST_KINDS:
        est = Estimator(kind, D)
        fit = fit_estimator(est, h_Q, h_F, folds)
        # точность фита проверяем при λ→0 (гребень со shrinkage смещает фит — это не ошибка кода)
        rel = float((est.apply(h_Q, est.fit(G_all, B_all, 0.0)).double() - h_Fd).norm()
                    / h_Fd.norm())
        o[f"rel_resid_in_sample_lam0_{kind}"] = rel
        o[f"lam_rel_loo_{kind}"] = fit["lam_rel"]
        o[f"n_params_{kind}"] = est.n_params()
        dense = kind in ("zero_dense", "id_dense")
        assert o[f"n_params_{kind}"] == (D * D if dense else D)
        if dense:                       # ёмкость D² при n>D и λ=0 ⇒ восстановима ЛЮБАЯ A_true
            assert rel < 1e-6, (kind, rel)
    assert o["n_params_zero_dense"] == o["n_params_id_dense"] == 4096
    assert o["n_params_id_diag"] == o["n_params_zero_diag"] == 64

    Im = torch.eye(D, dtype=torch.float64)
    d_eff = M.deff(h_Q)
    g_top = float(torch.linalg.eigvalsh(M.gram(h_Q)).sum()) / d_eff
    for lam_rel in (1e-1, 1.0, 1e3):
        G = M.gram(h_Q)
        B = h_Q.double().T @ h_Fd
        lam = M.lam_abs(G, lam_rel)
        A0 = M.solve_ridge(G, B, lam_rel)
        A1 = M.solve_ridge(G, B - G, lam_rel) + Im
        pred = lam * torch.linalg.inv(G + lam * Im)
        dev = float(((A1 - A0) - pred).norm() / pred.norm())
        share = lam / (g_top + lam)                           # вес прайора у ведущего направления
        o[f"alg_lam_rel_{lam_rel:g}"] = {"dev_rel": dev, "prior_share_top_dir": share}
        assert dev < 1e-8, (lam_rel, dev)
    o["d_eff_synth"], o["gamma_top_synth"] = d_eff, g_top
    o["prior_share_top_dir_at_lam_rel_1"] = o["alg_lam_rel_1"]["prior_share_top_dir"]
    return o


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="16",
                    help="точки N_docs; по ТЗ §5 зонд прогоняется на N=16 ДО полной сетки")
    ap.add_argument("--max-n", type=int, default=512, help="обрезка сетки сверху (деградация)")
    ap.add_argument("--store", default=str(M.STORE))
    ap.add_argument("--manifest", default=str(M.MANIFEST_IN))
    ap.add_argument("--out", default=str(OUT / OUT_NAME), help="путь артефакта")
    ap.add_argument("--smoke", default=str(OUT / "sb2_sweep_smoke.json"),
                    help="якорный артефакт SB2 (числа G-ref/G-EF-floor читаются оттуда)")
    ap.add_argument("--threads", type=int, default=M.TORCH_THREADS,
                    help="потоки torch (Kaggle CPU = 4)")
    ap.add_argument("--trackio-name", default=f"exp109_e16s_sb2_probe_relation_{REV}")
    ap.add_argument("--self-check", action="store_true",
                    help="синтетика без стора (1024×64, V=96); артефакт не пишется")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(M.SEED)
    out_p = Path(a.out)
    if a.self_check:
        t0 = time.time()
        o = self_check()
        print(json.dumps(M.san(o), ensure_ascii=False, indent=1))
        print(f"self-check зонда: все assert прошли за {time.time() - t0:.1f} c")
        print("E16S_SB2_PROBE_DONE", flush=True)
        return 0

    t0 = time.time()
    out_p.parent.mkdir(parents=True, exist_ok=True)   # не OUT: --out может лежать вне репо (Kaggle)
    store_p, mani_p = Path(a.store), Path(a.manifest)
    store_sha = M.sha256_file(store_p)
    mani = json.loads(mani_p.read_text(encoding="utf-8"))
    assert mani["store_sha256"] == store_sha, f"G-store (STOP-4): {store_sha} != {mani['store_sha256']}"
    store = torch.load(store_p, map_location="cpu", weights_only=False)
    E_F = store["E_F"].contiguous()
    rows = store["rows"].long()
    n_pos_total = sum(T - M.ROWMIN for T in store["T_d"])
    for k_ in ("h_F", "h_Q", "z_F_rows"):
        assert store[k_].shape[0] == n_pos_total, f"G-store: {k_}"
    assert store["z_F_rows"].shape[1] == rows.numel(), "G-store: z_F_rows x rows"
    assert len(store["T_d"]) == mani["n_docs"], "G-store: число доков"
    V_vocab = read_vocab()
    assert E_F.shape[0] == V_vocab, f"V: стор {E_F.shape[0]} != config {V_vocab}"
    M.log(f"store ok sha={store_sha[:16]}… позиций={n_pos_total} строк={rows.numel()} "
          f"V={V_vocab} rss={M.rss():.2f}G")
    # E_Q = fake_quant(E_F) — та же нормировка, что и в SB2 (G-bits фазы A: max|d|=0).
    # Здесь проверяем идемпотентность RTN на срезе строк (свойство самой процедуры).
    sl = E_F[:4096]
    fq1 = M.fake_quant(sl, M.BITS)
    fq2 = M.fake_quant(fq1, M.BITS)
    e_q_idem = float((fq2 - fq1).abs().max()) / max(float(sl.abs().max()), 1e-30)
    M.log(f"E_Q=fake_quant(E_F): идемпотентность RTN на 4096 строках rel={e_q_idem:.2e}")
    assert e_q_idem < 1e-6, f"RTN не идемпотентен: {e_q_idem}"
    del sl, fq1, fq2

    tr = M.Trackio(a.trackio_name, {
        "device": "cpu", "model": "Qwen/Qwen3.5-0.8B", "log": LOG_REL, "revision": REV,
        "script_sha": M.sha256_file(Path(__file__)), "seed": M.SEED,
        "bits": M.BITS, "group": M.GROUP, "store_sha256": store_sha, "grid": a.grid,
        "max_n": a.max_n, "out": str(out_p), "V_vocab": V_vocab,
        "status": "EXPLORATORY_NOT_PREREGISTERED", "started_at": datetime.now().isoformat(),
    })
    art = {"machine": "e16s_sb2_probe_relation", "machine_subrevision": REV, "revision": REV,
           "marker": "E16S_SB2_PROBE_DONE", "status_kind": "EXPLORATORY_NOT_PREREGISTERED",
           "verdicts": None,
           "comment": "зонд прайора карты (‖A‖² vs ‖A−I‖², диагональ, блочная) + гейты ТЗ §4; "
                      "вердиктов не публикует (ТЗ §5), полная сетка — машина e16s_sb2b_relation",
           "started_at": datetime.now().isoformat(), "script_sha": M.sha256_file(Path(__file__)),
           "threads": M.TORCH_THREADS,
           "store": {"path": str(store_p), "sha256": store_sha}, "store_manifest": mani,
           "rows": int(rows.numel()), "bits": M.BITS, "group": M.GROUP, "V_vocab": V_vocab,
           "lam_grid": list(LAM_GRID_REL), "k_blocks": M.K_BLOCKS,
           "max_eval_pos": M.MAX_EVAL_POS, "estimators": NAMES,
           "thresholds": {"rel_tol": GATE_REL_TOL, "G_P_max": GATE_P_MAX,
                          "G_null_rescue_max": GATE_NULL_RESCUE_MAX,
                          "lam_grid_rel": list(LAM_GRID_REL)},
           "budget": {"n_passes_per_point": N_PASSES, "gflop_per_pos": GFLOP_PER_POS,
                      "gflops_measured": GFLOPS_MEASURED},
           "deviations": [], "points": {}}

    E_Q = M.fake_quant(E_F, M.BITS).contiguous()      # один раз: E_Q = fake_quant(E_F)
    grid = [n for n in (int(x) for x in a.grid.split(",") if x) if n <= a.max_n]
    assert grid, f"сетка пуста после --max-n={a.max_n}: {a.grid}"
    n_pos_sum = sum(min(sum(T - M.ROWMIN for T in store["T_d"][:N]), M.MAX_EVAL_POS) for N in grid)
    tflop = n_pos_sum * GFLOP_PER_POS * N_PASSES / 1e3
    M.log(f"смета: точки={grid} позиций суммарно={n_pos_sum} проходов={N_PASSES} "
          f"≈{tflop:.1f} TFLOP ≈{tflop * 1e3 / GFLOPS_MEASURED / 60:.1f} мин rss={M.rss():.2f}G")
    art["budget"].update({"grid": grid, "n_pos_sum": n_pos_sum, "tflop_est": round(tflop, 2)})

    status = "crash"
    try:
        for N in grid:
            assert N <= len(store["T_d"]), f"N={N} > доков {len(store['T_d'])}"
            tr.stage(f"N{N}")
            rec = run_point(N, store, E_F, E_Q, V_vocab)
            art["points"][str(N)] = rec
            art["status"] = "running"
            M.dump_json_atomic(M.san(art), out_p)
            M.log(f"N={N}: KL_Q={rec['candidates']['Q']['kl_mean']:.6g} "
                  f"EF={rec['rescue']['EF']:+.3f} zero_dense={rec['rescue']['zero_dense']:+.3f} "
                  f"id_dense={rec['rescue']['id_dense']:+.3f} id_diag={rec['rescue']['id_diag']:+.3f} "
                  f"zero_diag={rec['rescue']['zero_diag']:+.3f} P={rec['rescue']['P']:+.3f} "
                  f"null={rec['rescue']['null']:+.3f} null_id={rec['rescue']['null_id']:+.3f} "
                  f"uni={rec['rescue']['uni']:+.3f} t_s={rec['t_s']} rss={M.rss():.2f}G")

        # калибровки/гейты читаются первыми (AGENTS п.6), до любой сводки по rescue
        smoke_p = Path(a.smoke)
        assert smoke_p.exists(), f"нет якорного артефакта {smoke_p}"
        smoke = json.loads(smoke_p.read_text(encoding="utf-8"))
        N_gate = grid[-1]
        art["check_anchor_source"] = {"path": str(smoke_p), "sha256": M.sha256_file(smoke_p),
                                      "script_sha_anchor": smoke["script_sha"],
                                      "script_sha_probe": M.sha256_file(Path(__file__)),
                                      "anchor_field": "label.r_max_hid_loo"}
        g = probe_gates(art, smoke, V_vocab, N_gate)
        art["gates"] = g
        art["check_anchor_source"]["anchor_regenerated"] = bool(g["G_anchor_regen"]["ok"])
        for k in ("G_anchor_regen", "G_EF_floor", "G_P", "G_null", "G_null_id", "G_lam"):
            M.log(f"гейт {k}: {json.dumps(M.san(g[k]), ensure_ascii=False)}")
        stop = []
        if not g["G_anchor_regen"]["ok"]:
            stop.append(f"STOP-1: G-anchor-regen rel={g['G_anchor_regen']['rel']:.3e}")
        if not g["G_EF_floor"]["ok"]:
            stop.append(f"STOP-1: G-EF-floor rel={g['G_EF_floor']['rel']}")
        if g["G_null_id"]["stop2"]:
            stop.append(f"STOP-2: rescue(null_id)={g['G_null_id']['rescue_null_id']:+.4f} >"
                        f" rescue(EF)={g['G_null_id']['rescue_EF']:+.4f}")
        if not g["G_P"]["ok"]:
            stop.append(f"STOP-5: G-P rescue={g['G_P']['rescue']:+.4f} >= {GATE_P_MAX}")
        if not g["G_null"]["ok"]:
            stop.append(f"STOP-5: G-null: rescue(null)={g['G_null']['rescue_null']:+.4f} ≥ "
                        f"{GATE_NULL_RESCUE_MAX} (поведенческий член, r3/A1)")
        if not g["G_null"]["g_null_informative"]:      # не STOP: только запись (ТЗ §4, r3/A1)
            art["deviations"].append(
                {"kind": "g_null_uninformative", "N": N_gate,
                 "kl_null": g["G_null"]["kl_null"], "kl_uni": g["G_null"]["kl_uni"],
                 "msg": "KL(null) ≤ KL(uni): нулевая карта не дальше невежества — «null хуже "
                        "равномерного» не пишется"})
        for nm, edge in g["G_lam"]["lam_at_boundary"].items():
            if edge:
                art["deviations"].append(
                    {"kind": "lam_at_boundary", "N": N_gate, "estimator": nm,
                     "lam_rel": g["G_lam"]["lam_rel"][nm],
                     "msg": "оптимум LOO на краю расширенной сетки — выбор вырожден (ТЗ §4 G-lam)"})
        art["stop_reasons"] = stop
        status = "stopped" if stop else "ok"
        for s in stop:
            M.log(s)
    except Exception as e:                                       # noqa: BLE001 — статус обязан дожить до артефакта
        art["error"] = f"{type(e).__name__}: {e}"
        status = "crash"
        M.log(f"CRASH: {art['error']}")
    finally:
        dur = time.time() - t0
        art["finished_at"] = datetime.now().isoformat()
        art["status"] = status
        art["duration_s"] = round(dur, 1)
        art["peak_rss_gb"] = round(M.rss(), 2)
        M.dump_json_atomic(M.san(art), out_p)
        M.log(f"артефакт: {out_p} sha256={M.sha256_file(out_p)} status={status}")
        M.log("rescue: " + json.dumps({str(N): {k: round(v, 4) for k, v in rec["rescue"].items()}
                                      for N, rec in art["points"].items()}))
        tr.finish({"duration": round(dur, 1), "status": status})
        if status == "crash":
            print("E16S_SB2_PROBE_CRASH", flush=True)
            raise SystemExit(1)
        if art["deviations"]:
            M.log(f"deviations: {len(art['deviations'])} шт (см. артефакт)")
    print("E16S_SB2_PROBE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
