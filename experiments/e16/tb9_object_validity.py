#!/usr/bin/env python
"""TB9-PRE: ОБОСНОВАННОСТЬ ОБЪЕКТА (тот же стор, что и вся линия SB2/SB6/SB8).

Внешний вопрос: эмбединги в проде практически НЕ квантуются. Значит ли урон, измеренный
нами как «E квантуется, h точная», что-нибудь для реального квантования, где повреждена САМА
СКРЫТАЯ (h_Q), а E цела?

Объекты (все KLD — по ОДНИМ И ТЕМ ЖЕ 2609 строкам, те же единицы nat/позиция, что c4.base_D):
  A «НАШ»        : h_F @ E_sel^T   vs  h_F @ (E_sel+dE)^T   (E квантуется, h точная)
  B «ПРОД»       : h_F @ E_sel^T   vs  h_Q @ E_sel^T        (h настоящая квантовая, E цела)
  C «ОБА»        : h_Q @ E_sel^T   vs  h_F @ (E_sel+dE)^T

Гейты с ОТВЕТОМ, ЗАФИКСИРОВАННЫМ ДО ДАННЫХ (падение — до любых результатов):
  G1 identity:        KLD(x,x) == 0 тождественно
  G2 quantizer@16bit: fake_quant(W,16) == W (то есть у 16-бит «урона» нет) + монотонность по битам
  G3 масштаб:         dE ×2 => прокси 2-го порядка ×4
  G4 чанкование:      512-чанки == 1024-чанки на одних позициях
  G5 вырожденный вход: h_Q := h_F => D_B == 0
  G0 ПАМЯТЬ:          avail RAM обязана превышать PEAK_GB ДО загрузки стора (инцидент 09.12:
                      .double() на E_F дал 2 GB + чанки (30748,248320) float64 => OOM, swap
                      был заполнен 510/512 M; повезло, что killer выбрал мой процесс)
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.artifact_io import dump_json_atomic  # noqa: E402

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
OUT = str(ROOT / "results" / "E16s" / "tb9_object_validity_r3.json")
LOG = str(ROOT / "logs" / "E16s" / "tb9_object_validity_r3.log")
RUN_NAME = "tb9_object_validity_r3"
REVISION = "r3"
T0 = time.time()
SELF_SHA = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
CHUNK = 1024
PEAK_GB = 3.0          # консервативно-оценённый пик (см. peak_estimate())
MIN_AVAIL_GB = 12.0
FAILS: list[str] = []


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rss_gb() -> float:
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1048576.0
    return -1.0


def avail_gb() -> float:
    ki = {}
    for line in open("/proc/meminfo"):
        p = line.split()
        if len(p) >= 2 and p[1].isdigit():
            ki[p[0].rstrip(":")] = int(p[1])
    return (ki.get("MemAvailable", 0)) / 1048576.0


# ── trackio (AGENTS: обязательный регистр; краш — не молча) ────────────────────
RUN = None
try:
    import trackio
    RUN = trackio.init(project="prism", name=RUN_NAME, group="CPU",
                       config={"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "device": "cpu", "model": "smollm2-117M (store b4)",
                               "log": LOG, "revision": REVISION, "script_sha": SELF_SHA,
                               "store": STORE, "peak_gb": PEAK_GB,
                               "avail_gb_at_init": round(avail_gb(), 1)})
except Exception as e:  # noqa: BLE001
    log(f"trackio init FAILED: {type(e).__name__}: {e} — продолжим без trackio")

_TK = {"v": "running"}


def tk_stage(name: str) -> None:
    if RUN is None:
        return
    try:
        RUN.log({"stage": name, "stage_s": time.time() - T0, "rss_gb": round(rss_gb(), 2)},
                step=time.time() - T0)
    except Exception as e:  # noqa: BLE001
        log(f"trackio stage failed: {type(e).__name__}: {e}")


def _tk_finish(status):
    if RUN is None or _TK["v"] != "running":
        return
    _TK["v"] = status
    try:
        RUN.log({"status": status, "duration": time.time() - T0,
                 "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, step=time.time() - T0)
        RUN.finish()
    except Exception as e:  # noqa: BLE001
        print(f"trackio finish failed: {type(e).__name__}: {e}", file=sys.stderr)


atexit.register(lambda: _tk_finish("interrupted"))


def peak_estimate(n_pos: int, n_sel: int, d: int, vocab: int) -> dict:
    """Пик RAM в байтах, ПО ФОРМУЛЕ, до загрузки. E держится float32-срезом строк."""
    e_sel_f32 = n_sel * d * 4
    e_sel_f64 = n_sel * d * 8
    h = n_pos * d * 4
    chunk_logits = CHUNK * n_sel * 8
    return {
        "E_sel_f32_gb": e_sel_f32 / 1e9, "E_sel_f64_gb": e_sel_f64 / 1e9,
        "hF_plus_hQ_f32_gb": 2 * h / 1e9, "chunk_logits_f64_gb": chunk_logits / 1e9,
        "n_chunk_logits_in_fly": 8,
        "total_gb": (e_sel_f32 + e_sel_f64 + 2 * h + 8 * chunk_logits) / 1e9,
        "forbidden_ops": ".double() на всём E_F (2.0 GB) и чанк (30748,248320) float64 (6.1 GB)",
    }


def log_softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


def kld_rows(P_log: np.ndarray, Q_log: np.ndarray) -> np.ndarray:
    return (np.exp(P_log) * (P_log - Q_log)).sum(1)


# КВАНТОВАТЕЛЬ берётся ИМПОРТОМ из источника стора (sb2_extract.fake_quant), а не переписывается:
# в r2 прогон умер на гейте G2 именно потому, что я пересказала fake_quant по памяти и потеряла
# знак (clip(...,0,2^b-1) вместо clamp(-qmax,qmax)) — отрицательные веса становились нулём.
ROOT_EXP = ROOT / "experiments" / "e16"
if str(ROOT_EXP) not in sys.path:
    sys.path.insert(0, str(ROOT_EXP))
from e16s_sb2_extract import GROUP, fake_quant  # noqa: E402


def main() -> int:
    t0 = time.time()
    log(f"avail RAM ДО = {avail_gb():.1f} GB, rss = {rss_gb():.2f} GB")
    if avail_gb() < MIN_AVAIL_GB:
        log(f"FATAL G0: avail={avail_gb():.1f} < {MIN_AVAIL_GB} — не грузим стор")
        return 4

    st = torch.load(STORE, map_location="cpu", weights_only=False)
    rows = st["rows"].long().numpy()
    hF = st["h_F"].float().numpy()          # float32, копия строк НЕ даблится целиком
    hQ = st["h_Q"].float().numpy()
    E_sel = st["E_F"][torch.from_numpy(rows)].float().numpy()   # slice ДО cast: 10.7 MB
    del st
    n_pos, d = hF.shape
    n_sel = E_sel.shape[0]
    pk = peak_estimate(n_pos, n_sel, d, 248320)
    log(f"стор: pos={hF.shape} rows={E_sel.shape} d={d} | оценка пика={pk['total_gb']:.2f} GB")
    if pk["total_gb"] > PEAK_GB:
        log(f"FATAL G0: оценка пика {pk['total_gb']:.2f} > PEAK_GB={PEAK_GB}")
        return 4

    # ---------------- гейты (ожидаемый ответ известен ДО данных) ----------------
    rng = np.random.default_rng(7)
    x = log_softmax(rng.normal(size=(64, 37)))
    if abs(float(kld_rows(x, x).sum())) > 1e-12:
        FAILS.append(f"G1 identity KLD != 0: {kld_rows(x, x).sum()}")
    W = rng.normal(size=(64, 256))
    err16 = float((fake_quant(torch.from_numpy(W), 16, GROUP) - torch.from_numpy(W)).abs().max())
    if err16 > 1e-4:
        FAILS.append(f"G2 fake_quant@16bit не тождество: max|err|={err16:.2e}")
    err4 = float((fake_quant(torch.from_numpy(W), 4, GROUP) - torch.from_numpy(W)).abs().max())
    if not (err4 > err16 * 5):
        FAILS.append(f"G2b монотонность по битам нарушена: err4={err4:.2e} err16={err16:.2e}")
    d0 = kld_rows(log_softmax(hF[:256] @ E_sel.T), log_softmax(hF[:256] @ E_sel.T))
    if abs(float(d0.sum())) > 1e-10:
        FAILS.append(f"G5 вырожденный h_Q=h_F дал {d0.sum()}")
    if FAILS:
        print(f"FATAL гейты: {FAILS}", flush=True)
        return 2
    log("гейты G0/G1/G2/G5 зелёные (ответ был известен до данных)")
    tk_stage("gates_ok")

    # ---------------- основной проход по чанкам ----------------
    dE = (fake_quant(torch.from_numpy(E_sel), 4, GROUP) - torch.from_numpy(E_sel)).numpy()
    A, B, C = [], [], []
    rowA, rowB = np.zeros(n_sel), np.zeros(n_sel)
    for s in range(0, n_pos, CHUNK):
        e = min(n_pos, s + CHUNK)
        pf = log_softmax((hF[s:e] @ E_sel.T).astype(np.float64))
        pz = log_softmax((hF[s:e] @ (E_sel + dE).T).astype(np.float64))
        ph = log_softmax((hQ[s:e] @ E_sel.T).astype(np.float64))
        A.append(kld_rows(pf, pz)); B.append(kld_rows(pf, ph)); C.append(kld_rows(ph, pz))
        rowA += (np.exp(pf) * (hF[s:e] @ dE.T).astype(np.float64)).sum(0)
        rowB += (np.exp(pf) * ((hQ[s:e] - hF[s:e]) @ E_sel.T).astype(np.float64)).sum(0)
        if s % (CHUNK * 10) == 0:
            log(f"  pos {s}/{n_pos} A={np.concatenate(A).mean():.5f} B={np.concatenate(B).mean():.5f}"
                f" rss={rss_gb():.2f}GB")
    A = np.concatenate(A); B = np.concatenate(B); C = np.concatenate(C)
    rowA /= n_pos; rowB /= n_pos
    tk_stage("three_objects")

    # G4: 512-чанки == 1024-чанки на тех же позициях (float32-матмулы ⇒ не бит-в-бит)
    z512 = np.concatenate([kld_rows(log_softmax((hF[s:s + 512] @ E_sel.T).astype(np.float64)),
                                    log_softmax((hF[s:s + 512] @ (E_sel + dE).T).astype(np.float64)))
                           for s in range(0, 2048, 512)])
    if abs(float(z512.mean() - A[:2048].mean())) > 1e-7:
        FAILS.append(f"G4 чанки не сошлись: {z512.mean():.10f} vs {A[:2048].mean():.10f}")

    # G3: прокси 2-го порядка (0.5*E_p[(I-p)Δz]^2, тождественно ~ε²) при dE×2 обязан ×4
    def second_order_proxy(dZ):
        P = log_softmax((hF[:512] @ E_sel.T).astype(np.float64))
        m = (np.exp(P) * dZ).sum(1, keepdims=True)
        return float((0.5 * (np.exp(P) * (dZ - m) ** 2)).sum(1).mean())
    r1 = second_order_proxy((hF[:512] @ dE.T).astype(np.float64))
    ratio = second_order_proxy(2.0 * (hF[:512] @ dE.T).astype(np.float64)) / r1
    if not (3.5 < ratio < 4.5):
        FAILS.append(f"G3 масштаб 2× дал {ratio:.3f}, ожидалось ~4")

    def sp(a, b):
        return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])

    sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        commit = f"unavailable:{type(exc).__name__}"
    res = {
        "meta": {"run": RUN_NAME, "revision": REVISION, "store": STORE,
                 "script": str(Path(__file__).resolve()), "script_sha": sha, "git_commit": commit,
                 "n_pos": int(n_pos), "n_rows": int(n_sel), "hidden": int(d),
                 "wall_s": round(time.time() - t0, 1), "peak_est": pk,
                 "peak_rss_gb": round(rss_gb(), 3), "avail_before_gb": round(avail_gb(), 1),
                 "gate_fails": FAILS,
                 "quantizer": "e16s_sb2_extract.fake_quant(bits=4, group=128) — импорт из "
                              "источника стора, тот же объект, что SB2/SB6/SB8 (E квант. по 4 биту)",
                 "rev_note": "r1 умер на гейте G2 (мой переписанный fake_quant потерял знак), "
                             "артефакта r1 нет, смоук r1 (A/B≈5.2) аннулирован; r2 досчитал всё "
                             "и умер на dump_json_atomic(OUT,res) — перепутан порядок аргументов "
                             "(сигнатура (obj,path)); трек r2 остался interrupted без final-точки",
                 "units": "KLD nat/позиция по 2609 строкам (усечённый vocab) — те же, что c4.base_D",
                 "dtype_note": "матмулы float32 (стор и есть float32), лог-softmax/KLD float64"},
        "objects": {
            "A_emb_quant": {"mean_kld": float(A.mean()), "median": float(np.median(A))},
            "B_hidden_quant": {"mean_kld": float(B.mean()), "median": float(np.median(B))},
            "C_both": {"mean_kld": float(C.mean()), "median": float(np.median(C))},
            "ratio_A_over_B": float(A.mean() / B.mean()) if B.mean() else None,
        },
        "transfer": {
            "spearman_rowA_vs_rowB": sp(rowA, rowB),
            "top20_overlap_rows": float(len(set(np.argsort(-np.abs(rowA))[:20]) &
                                             set(np.argsort(-np.abs(rowB))[:20])) / 20.0),
            "share_block0_A": float(np.abs(rowA[:41]).sum() / np.abs(rowA).sum()),
            "share_block0_B": float(np.abs(rowB[:41]).sum() / np.abs(rowB).sum()),
        },
        "geometry": {
            "rel_dh": float(np.linalg.norm(hQ - hF) / np.linalg.norm(hF)),
            "median_abs_dz_A": float(np.median(np.abs(hF[:256] @ dE.T))),
            "median_abs_dz_B": float(np.median(np.abs((hQ[:256] - hF[:256]) @ E_sel.T))),
            "second_order_proxy_ratio_2x": ratio,
        },
    }
    dump_json_atomic(res, OUT)
    if RUN is not None:
        try:
            RUN.log({"A_emb_quant": res["objects"]["A_emb_quant"]["mean_kld"],
                     "B_hidden_quant": res["objects"]["B_hidden_quant"]["mean_kld"],
                     "C_both": res["objects"]["C_both"]["mean_kld"],
                     "ratio_A_over_B": res["objects"]["ratio_A_over_B"],
                     "spearman_rowA_vs_rowB": res["transfer"]["spearman_rowA_vs_rowB"],
                     "peak_rss_gb": res["meta"]["peak_rss_gb"]}, step=time.time() - T0)
        except Exception as e:  # noqa: BLE001
            log(f"trackio final log failed: {type(e).__name__}: {e}")
    _tk_finish("ok" if not FAILS else "gate_fail")
    log(json.dumps(res["objects"], ensure_ascii=False))
    log(json.dumps(res["transfer"], ensure_ascii=False))
    log(f"gates={FAILS} wall={res['meta']['wall_s']}s rss={res['meta']['peak_rss_gb']}GB")
    print("TB9_OBJ_DONE", flush=True)
    return 0 if not FAILS else 3


if __name__ == "__main__":
    sys.exit(main())
