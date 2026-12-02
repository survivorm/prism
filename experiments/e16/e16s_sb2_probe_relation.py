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

СТАТУС: exploratory. Вердиктов не публикует, служит только основанием для ТЗ SB2b.
Маркер: E16S_SB2_PROBE_DONE.
"""
from __future__ import annotations

import argparse
import json
import math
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
LOG_REL = "logs/E16s/e16s_sb2_probe_relation.log"
NAMES = ("Q", "EF", "zero_dense", "id_dense", "id_diag", "zero_diag")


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

    def dist_from_I(self, st: dict) -> float:
        I = torch.eye(self.D, dtype=torch.float64)
        if "W" in st:
            return float((st["W"] - I).norm() / self.D ** 0.5)
        d = st["d"].double()
        return float((d.norm() if self.kind == "id_diag" else (d - 1.0).norm()) / self.D ** 0.5)


def fit_estimator(est: Estimator, h_Q: torch.Tensor, h_F: torch.Tensor, folds: list[dict]) -> dict:
    """λ по честному LOO-R² (та же статистика, что в SB2 hid_params: sst = ‖h_F[te]‖²)."""
    G_all = M.gram(h_Q)
    B_all = h_Q.double().T @ h_F.double()
    fold_GB = [(M.gram(h_Q[f["test"]]), h_Q[f["test"]].double().T @ h_F[f["test"]].double())
               for f in folds]
    grid, best_state, best_lam = {}, None, None
    for lam_rel in M.LAM_GRID_HID:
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
    in_state = est.fit(G_all, B_all, best_lam)
    return {"lam": best_lam, "r2_loo": grid[f"{best_lam:g}"], "r2_loo_grid": grid,
            "folds": best_state, "in": in_state,
            "dist_from_I": est.dist_from_I(in_state)}


def run_point(N_docs: int, store: dict, E_F: torch.Tensor, E_Q: torch.Tensor,
              rows: torch.Tensor) -> dict:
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

    ests, fits = {}, {}
    for kind in ("zero_dense", "id_dense", "id_diag", "zero_diag"):
        est = Estimator(kind, D)
        ests[kind] = est
        fits[kind] = fit_estimator(est, h_Q, h_F, folds)
        r = fits[kind]
        M.log(f"  {kind:11s} lam={r['lam']:g} r2_loo={r['r2_loo']:.4f} dist_I={r['dist_from_I']:.4f}")

    acc = {nm: M.Acc() for nm in NAMES}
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
            del zf, plf

    out = {nm: a.out() for nm, a in acc.items()}
    kl_q = out["Q"]["kl_mean"]
    assert kl_q > 0, "KL(Q) должна быть положительной"
    rescue = {nm: 1.0 - out[nm]["kl_mean"] / kl_q for nm in out if nm != "Q"}
    return {"n_docs": N_docs, "n_pos": n_pos, "n_eval": int(ev_mask.sum()), "stride": stride,
            "d_eff": M.deff(h_F), "candidates": out, "rescue": rescue,
            "fit": {k: {"lam": v["lam"], "r2_loo": v["r2_loo"], "r2_loo_grid": v["r2_loo_grid"],
                        "dist_from_I": v["dist_from_I"]} for k, v in fits.items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="16,512")
    ap.add_argument("--store", default=str(M.STORE))
    ap.add_argument("--manifest", default=str(M.MANIFEST_IN))
    ap.add_argument("--out-name", default=OUT_NAME)
    ap.add_argument("--trackio-name", default="exp109_e16s_sb2_probe_relation_r1")
    a = ap.parse_args()
    torch.set_num_threads(M.TORCH_THREADS)
    torch.manual_seed(M.SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    store_p, mani_p = Path(a.store), Path(a.manifest)
    store_sha = M.sha256_file(store_p)
    mani = json.loads(mani_p.read_text(encoding="utf-8"))
    assert mani["store_sha256"] == store_sha, f"G-store: {store_sha} != {mani['store_sha256']}"
    store = torch.load(store_p, map_location="cpu", weights_only=False)
    E_F = store["E_F"].contiguous()
    rows = store["rows"].long()
    n_pos_total = sum(T - M.ROWMIN for T in store["T_d"])
    for k_ in ("h_F", "h_Q", "z_F_rows"):
        assert store[k_].shape[0] == n_pos_total, f"G-store: {k_}"
    assert store["z_F_rows"].shape[1] == rows.numel(), "G-store: z_F_rows x rows"
    assert len(store["T_d"]) == mani["n_docs"], "G-store: число доков"
    M.log(f"store ok sha={store_sha[:16]}… позиций={n_pos_total} строк={rows.numel()} "
          f"rss={M.rss():.2f}G")
    assert store["E_F"].shape[0] == 248320, f"V: {store['E_F'].shape[0]}"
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
        "device": "cpu", "model": "Qwen/Qwen3.5-0.8B", "log": LOG_REL, "revision": "r1",
        "script_sha": M.sha256_file(Path(__file__)), "seed": M.SEED,
        "bits": M.BITS, "group": M.GROUP, "store_sha256": store_sha, "grid": a.grid,
        "status": "EXPLORATORY_NOT_PREREGISTERED", "started_at": datetime.now().isoformat(),
    })
    art = {"machine": "e16s_sb2_probe_relation", "machine_subrevision": "r1", "revision": "r1",
           "marker": "E16S_SB2_PROBE_DONE", "status_kind": "EXPLORATORY_NOT_PREREGISTERED",
           "e_q_from_e_f_idempotent_rel": e_q_idem,
           "comment": "зонд прайора карты (‖A‖² vs ‖A−I‖², диагональ); вердиктов не публикует",
           "started_at": datetime.now().isoformat(), "script_sha": M.sha256_file(Path(__file__)),
           "threads": M.TORCH_THREADS,
           "store": {"path": str(store_p), "sha256": store_sha}, "store_manifest": mani,
           "rows": int(rows.numel()), "bits": M.BITS, "group": M.GROUP,
           "lam_grid": list(M.LAM_GRID_HID), "k_blocks": M.K_BLOCKS,
           "max_eval_pos": M.MAX_EVAL_POS, "estimators": NAMES, "points": {}}

    E_Q = M.fake_quant(E_F, M.BITS).contiguous()      # один раз: E_Q = fake_quant(E_F)
    grid = [int(x) for x in a.grid.split(",") if x]
    for N in grid:
        assert N <= len(store["T_d"]), f"N={N} > доков {len(store['T_d'])}"
        rec = run_point(N, store, E_F, E_Q, rows)
        art["points"][str(N)] = rec
        M.dump_json_atomic(M.san(art), OUT / a.out_name)
        M.log(f"N={N}: KL_Q={rec['candidates']['Q']['kl_mean']:.6g} "
              f"EF={rec['rescue']['EF']:+.3f} zero_dense={rec['rescue']['zero_dense']:+.3f} "
              f"id_dense={rec['rescue']['id_dense']:+.3f} id_diag={rec['rescue']['id_diag']:+.3f} "
              f"zero_diag={rec['rescue']['zero_diag']:+.3f} rss={M.rss():.2f}G")

    # калибровки — читаются первыми (AGENTS.md п.6): сверка с якорем SB2-смоука на N=16
    chk = {}
    if "16" in art["points"]:
        p16 = art["points"]["16"]
        smoke_p = OUT / "sb2_sweep_smoke.json"
        assert smoke_p.exists(), f"нет якорного артефакта {smoke_p}"
        smoke = json.loads(smoke_p.read_text(encoding="utf-8"))
        art["check_anchor_source"] = {"path": str(smoke_p), "sha256": M.sha256_file(smoke_p)}
        ref = {"EF": smoke["points"]["16"]["rescue"]["EF"],
               "zero_dense": smoke["points"]["16"]["rescue"]["hid_loo"]}
        chk = {k: {"measured": p16["rescue"][k], "ref": v,
                   "rel": abs(p16["rescue"][k] - v) / abs(v)} for k, v in ref.items()}
        art["check_vs_sb2_smoke"] = chk
        for k, v in chk.items():
            M.log(f"check {k}: {v['measured']:+.6f} vs smoke {v['ref']:+.6f} (rel {v['rel']:.2e})")

    dur = time.time() - t0
    art["finished_at"] = datetime.now().isoformat()
    art["status_final"] = "ok"
    art["duration_s"] = round(dur, 1)
    M.dump_json_atomic(M.san(art), OUT / a.out_name)
    M.log(f"артефакт: {OUT / a.out_name} sha256={M.sha256_file(OUT / a.out_name)}")
    M.log("label: " + json.dumps({str(N): {k: round(v, 4) for k, v in rec["rescue"].items()}
                                  for N, rec in art["points"].items()}))
    tr.finish({"duration": round(dur, 1), "status": "ok"})
    print("E16S_SB2_PROBE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
