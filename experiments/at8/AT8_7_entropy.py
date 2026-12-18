#!/usr/bin/env python
"""AT8_7-ent r1: энтропия next-token модели по «prompt + greedy» (дескриптор бифуркации).

Вопрос (PLAN Запрос 15): бифуркация (ветвление распределения над продолжениями) сидит
±10 токенов от места ошибки; ловить ОКНОМ. Чёрный ящик (тексты/сэмплы) уже исключён,
остаётся первый порядок: per-position энтропия собственной распределения модели.

Диск-только: prompt + greedy.out берутся из стора results/AT8/AT8_7_main.json;
регенерации НЕТ. Один форвард на задачу (без generate), fp32, CPU.

Чек-тесты зафиксированы ДО чисел (PLAN Запрос 15):
  1. позиция: распределение (t_peak − t_dec) — в моменте |d|≤3 / раньше / позже;
  2. высота: window_max error vs correct (перестановка, B=2000, seed 0);
  3. локальный контраст: window_max − median(H ген-части): error vs correct;
  4. форма: gap (p1−p2) в пике: error vs correct (меньше на error ⇒ «плоский горб»).
Гейты 11d (до чисел, отдельно от основного пути):
  (1) равномерное распределение → H = ln V (1e-5);
  (2) вырожденный ввод (1 токен) — H конечен, без краха;
  (3) alignment self-check: argmax(logits[t]) == сгенерированный токен t+1 на всей
      ген-части (fail-loud >2%);
  (4) кросс-чек H на задаче 0: numpy-log_softmax vs torch (max|Δ| < 1e-4).

Локально: python AT8_7_entropy.py [--smoke N]. Маркер AT8_7_ENT_DONE.
trackio — только локально (AGENTS).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_HERE = os.path.dirname(__file__)
_SCRIPT_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
sys.path.insert(0, ROOT)
sys.path.insert(0, _HERE)

import importlib  # noqa: E402

M = importlib.import_module("at8_7_feas")
from prism.infra.explog import ExpLog  # noqa: E402
from prism.core.nulls_and_stats import permutation_test  # noqa: E402
from tools.artifact_io import dump_json_atomic as dja  # noqa: E402

MODEL = "/data/Qwen/Qwen3.5-0.8B"
STORE = os.path.join(ROOT, "results", "AT8", "AT8_7_main.json")
MACHINE = "at8_7-ent-r1"
WIN = 15          # окно ±15 токенов (вопрос «±10» лежит внутри)
MOMENT = 3        # «в моменте»: |t_peak − t_dec| ≤ 3
B_PERM = 2000
SEED = 0


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def _h_from_logits(logits: torch.Tensor) -> dict:
    """Per-position H/p1/gap из [L, V] logits (fp32)."""
    p = torch.softmax(logits.float(), dim=-1)
    h = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
    top2 = torch.topk(p, 2, dim=-1).values
    return {"h": h, "p1": top2[:, 0], "gap": top2[:, 0] - top2[:, 1]}


def _numpy_entropy(logits: torch.Tensor) -> np.ndarray:
    """Второй независимый путь: numpy из log_softmax (кросс-чек, гейт 4)."""
    lg = torch.log_softmax(logits.float(), dim=-1).numpy()
    p = np.exp(lg)
    return -np.sum(p * lg, axis=-1)


def load_model_and_tok(model_path: str, device: str):
    """Копия лоадера AT8_7_main (fp32 CPU, eval) — скрипт автономен."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(model_path)
    mo = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32).eval()
    if device != "cpu":
        mo = mo.to(device)
    return tk, mo


def _token_span(tk, full: str):
    """(офсеты токенов, надёжен) — offset_mapping, фолбэк — кумулятивный decode."""
    try:
        o = tk(full, return_offsets_mapping=True)["offset_mapping"]
        if o is not None and len(o) > 0 and o[0][0] == 0:
            return np.asarray(o, dtype=np.int64), "offset_mapping"
    except Exception:
        pass
    # фолбэк: decode по одному токену (сдвиг ±1-2 char допустим: окно ±15 токенов)
    spans, pos = [], 0
    ids = tk(full, return_tensors="pt").input_ids[0]
    for t in range(len(ids)):
        txt = tk.decode([int(ids[t])])
        spans.append([pos, pos + max(1, len(txt))])
        pos += max(1, len(txt))
    return np.asarray(spans, dtype=np.int64), "cum_decode"


def _t_dec(spans: np.ndarray, cpos: int, L: int) -> int:
    """Токен, содержащий char-позицию cpos (в пределах [0, len(full)])."""
    if cpos >= spans[-1][1]:
        return L - 1
    hit = np.where((spans[:, 0] <= cpos) & (cpos < spans[:, 1]))[0]
    return int(hit[0]) if len(hit) else int(np.searchsorted(spans[:, 1], cpos))


def _perm_diff(a: list[float], b: list[float], alt: str) -> tuple[float, float]:
    """observed = mean(a) − mean(b); null — перемешивание меток; p — one-sided."""
    x = np.asarray(a + b, dtype=np.float64)
    n_a = len(a)
    lab = np.concatenate([np.zeros(n_a), np.ones(len(b))])
    obs = float(x[lab == 0].mean() - x[lab == 1].mean())
    rng = np.random.default_rng(SEED)
    nulls = np.empty(B_PERM)
    for k in range(B_PERM):
        lab = rng.permutation(lab)
        nulls[k] = x[lab == 0].mean() - x[lab == 1].mean()
    return obs, permutation_test(obs, nulls, alternative=alt)


def main(model: str = MODEL, smoke: int | None = None) -> int:
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    revision = "r1"
    out = os.path.join(ROOT, "results", "AT8",
                       f"AT8_7_ent_smoke{smoke}.json" if smoke else "AT8_7_ent_r1.json")
    log_dir = os.path.join(ROOT, "logs", "AT8")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir, f"AT8_7_ent_{revision}_{time.strftime('%Y%m%d_%H%M%S')}.log")

    log = ExpLog()
    logline = log
    store_sha = hashlib.sha256(open(STORE, "rb").read()).hexdigest()
    store = json.load(open(STORE))
    records = store["records"]
    n_tasks = smoke if smoke else len(records)
    logline(f"# AT8_7-ent {MACHINE} store_sha16={store_sha[:16]} "
            f"script_sha16={_SCRIPT_SHA[:16]} tasks={n_tasks} win=±{WIN}")

    tr = None
    tr = M.init_trackio({"device": "cpu", "model": model, "log": log_path,
                         "revision": revision, "n_tasks": n_tasks, "win": WIN,
                         "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                         "script_sha": _SCRIPT_SHA, "machine": MACHINE,
                         "store_sha256": store_sha},
                        f"expAT8_7_ent_{revision}" + (f"_smoke{smoke}" if smoke else ""))

    status = "crash"
    log_written = False
    t0 = time.time()
    rows, gates = [], {}
    try:
        tk, mo = load_model_and_tok(model, "cpu")
        V = mo.config.vocab_size
        logline(f"# модель {model} V={V} threads={torch.get_num_threads()}")
        M.tstage(tr, t0, "model")

        # ── гейты 11d: отдельно от основного пути, до чисел ──
        u = torch.zeros(1, V)
        hu = _h_from_logits(u)
        gates["uniform_H_vs_lnV"] = {"H": round(float(hu["h"][0]), 8),
                                     "lnV": round(float(np.log(V)), 8)}
        assert abs(hu["h"][0].item() - np.log(V)) < 1e-5, "гейт 1: H(uniform) != ln V"
        d1 = _h_from_logits(torch.zeros(1, V))
        gates["degenerate_1tok"] = {"h_finite": bool(np.isfinite(d1["h"][0].item()))}
        assert np.isfinite(d1["h"][0].item()), "гейт 2: вырожденный ввод дал нефинитный H"
        logline(f"# гейты 11d: uniform H={gates['uniform_H_vs_lnV']['H']} (lnV=…) "
                f"degenerate ok")

        t_fwd = time.time()
        n_align_bad, n_align_tot = 0, 0
        for i, rec in enumerate(records[:n_tasks]):
            prompt, gout = rec["prompt"], rec["greedy"]["out"]
            full = prompt + gout
            cpos = len(prompt) + rec["greedy"]["pos_char"]
            ids_p = tk(prompt, return_tensors="pt").input_ids[0]
            ids = tk(full, return_tensors="pt").input_ids[0]
            L, Lp = int(ids.shape[0]), int(ids_p.shape[0])
            assert torch.equal(ids[:Lp], ids_p), \
                f"i={i}: префикс prompt пер-токениз. иначе (boundary shift)"
            spans, span_kind = _token_span(tk, full)
            t_dec = _t_dec(spans, cpos, L)
            with torch.no_grad():
                logits = mo(ids.unsqueeze(0)).logits[0]  # [L, V]
            m = _h_from_logits(logits)
            # гейт 3: alignment — жадный model должен воспроизвести сам себя
            nxt = logits.argmax(-1)
            bad = int((nxt[Lp:L - 1] != ids[Lp + 1: L]).sum()) if L - 1 > Lp else 0
            n_align_bad += bad
            n_align_tot += max(0, L - 1 - Lp)
            if i == 0:  # гейт 4: кросс-чек numpy на задаче 0
                h_np = _numpy_entropy(logits)
                cross = float(np.max(np.abs(h_np - m["h"].numpy())))
                gates["numpy_cross_check_max_abs"] = round(cross, 8)
                assert cross < 1e-4, f"гейт 4: torch/numpy H расходятся (max|Δ|={cross})"
            h, p1, gap = m["h"].tolist(), m["p1"].tolist(), m["gap"].tolist()
            w_lo, w_hi = max(Lp, t_dec - WIN), min(L - 1, t_dec + WIN)
            Hw = h[w_lo:w_hi + 1]
            peak_rel = int(np.argmax(Hw))
            gen_h = np.asarray(h[Lp:L])
            row = {
                "i": rec["i"], "ok": rec["greedy"]["ok"], "pos_rule": rec["greedy"]["pos_rule"],
                "L": L, "Lp": Lp, "cpos": cpos, "t_dec": t_dec, "span_kind": span_kind,
                "w_lo": w_lo, "w_hi": w_hi, "t_peak": w_lo + peak_rel,
                "peak_rel": peak_rel, "w_max": round(Hw[peak_rel], 6),
                "w_mean": round(float(np.mean(Hw)), 6),
                "baseline_gen_med": round(float(np.median(gen_h)), 6),
                "contrast": round(float(Hw[peak_rel] - np.median(gen_h)), 6),
                "gap_at_peak": round(gap[w_lo + peak_rel], 6),
                "p1_at_peak": round(p1[w_lo + peak_rel], 6),
                "align_bad": bad,
                "H": [round(x, 6) for x in h], "p1": [round(x, 6) for x in p1],
                "gap": [round(x, 6) for x in gap],
            }
            rows.append(row)
            logline(f"[{i:2d}] ok={row['ok']} rule={row['pos_rule']} L={L} t_dec={t_dec} "
                    f"t_peak={row['t_peak']} (d={row['t_peak'] - t_dec:+d}) "
                    f"w_max={row['w_max']:.3f} base={row['baseline_gen_med']:.3f} "
                    f"ctr={row['contrast']:+.3f} gap_pk={row['gap_at_peak']:.3f}")
        align_rate = n_align_bad / max(1, n_align_tot)
        gates["alignment"] = {"bad": n_align_bad, "tot": n_align_tot,
                              "rate": round(align_rate, 6)}
        if not smoke:
            assert align_rate <= 0.02, \
                f"гейт 3: alignment fail — {n_align_bad}/{n_align_tot} (>2%), " \
                "рассогласование prompt+out / логитов"
        logline(f"# alignment: {n_align_bad}/{n_align_tot} (rate={align_rate:.4f}) "
                f"numpy_cross={gates.get('numpy_cross_check_max_abs')}")
        M.tstage(tr, t_fwd, "forward", n_tasks=len(rows))

        checks = None
        if not smoke:
            err = [r for r in rows if not r["ok"]]
            cor = [r for r in rows if r["ok"]]
            assert len(err) and len(cor), "нет задач хотя бы одной из групп"

            def pos_counts(sub):
                d = [r["t_peak"] - r["t_dec"] for r in sub]
                return {"n": len(sub),
                        "in_moment": sum(1 for x in d if abs(x) <= MOMENT),
                        "before": sum(1 for x in d if x < -MOMENT),
                        "after": sum(1 for x in d if x > MOMENT),
                        "mean_d": round(float(np.mean(d)), 2),
                        "median_d": float(np.median(d))}

            wm_e, wm_c = [r["w_max"] for r in err], [r["w_max"] for r in cor]
            ct_e, ct_c = [r["contrast"] for r in err], [r["contrast"] for r in cor]
            gp_e, gp_c = [r["gap_at_peak"] for r in err], [r["gap_at_peak"] for r in cor]
            dwm, pw = _perm_diff(wm_e, wm_c, "greater")
            dct, pc = _perm_diff(ct_e, ct_c, "greater")
            dgp, pg = _perm_diff(gp_e, gp_c, "less")
            checks = {
                "prereg": "PLAN Запрос 15, чек-тесты 1–4 (зафиксированы до чисел)",
                "n_error": len(err), "n_correct": len(cor),
                "position": {"all": pos_counts(rows), "error": pos_counts(err),
                             "correct": pos_counts(cor)},
                "height_wmax": {"err_median": round(float(np.median(wm_e)), 6),
                                "cor_median": round(float(np.median(wm_c)), 6),
                                "mean_diff_err_minus_cor": round(dwm, 6),
                                "perm_p": round(pw, 6)},
                "contrast": {"err_median": round(float(np.median(ct_e)), 6),
                             "cor_median": round(float(np.median(ct_c)), 6),
                             "mean_diff_err_minus_cor": round(dct, 6),
                             "perm_p": round(pc, 6)},
                "form_gap_at_peak": {"err_median": round(float(np.median(gp_e)), 6),
                                     "cor_median": round(float(np.median(gp_c)), 6),
                                     "mean_diff_err_minus_cor": round(dgp, 6),
                                     "perm_p": round(pg, 6)},
                "gen_H_median": {"err": round(float(np.median(
                    [r["baseline_gen_med"] for r in err])), 6),
                                 "cor": round(float(np.median(
                                     [r["baseline_gen_med"] for r in cor])), 6)},
            }
            logline(f"# Позиция: all={checks['position']['all']} "
                    f"err={checks['position']['error']} cor={checks['position']['correct']}")
            logline(f"# Высота: err_med={checks['height_wmax']['err_median']} "
                    f"cor_med={checks['height_wmax']['cor_median']} "
                    f"Δ={dwm:.4f} p={pw:.4f}")
            logline(f"# Контраст: err_med={checks['contrast']['err_median']} "
                    f"cor_med={checks['contrast']['cor_median']} "
                    f"Δ={dct:.4f} p={pc:.4f}")
            logline(f"# Форма (gap в пике): err_med={checks['form_gap_at_peak']['err_median']} "
                    f"cor_med={checks['form_gap_at_peak']['cor_median']} "
                    f"Δ={dgp:.4f} p={pg:.4f}")

        art = {
            "kind": "at8_7_entropy", "status": "ok", "machine": MACHINE,
            "model": model, "device": "cpu", "revision": revision, "win": WIN,
            "moment": MOMENT, "seed": None, "b_perm": B_PERM,
            "store": os.path.relpath(STORE, ROOT), "store_sha256": store_sha,
            "script": os.path.relpath(os.path.abspath(__file__), ROOT),
            "script_sha": _SCRIPT_SHA, "git_commit": _git_commit(),
            "gates": gates, "n_tasks": len(rows), "rows": rows,
            "checks": checks, "wall_s": round(time.time() - t0, 1),
        }
        logline(f"# ИТОГ: tasks={len(rows)} align_rate={align_rate:.4f} "
                f"wall={art['wall_s']}s")
        logline("AT8_7_ENT_DONE" if not smoke else f"AT8_7_ENT_SMOKE{smoke}_DONE")
        log.write_to(log_path)
        log_written = True
        art["log"] = os.path.relpath(log_path, ROOT)
        art["log_md5"] = hashlib.md5(open(log_path, "rb").read()).hexdigest()  # noqa: S324
        dja(art, out)
        status = "ok"
        M.tstage(tr, t0, "done", n_tasks=len(rows))
    finally:
        if not log_written:
            log.write_to(log_path)
        md5 = (hashlib.md5(open(log_path, "rb").read()).hexdigest()
               if os.path.exists(log_path) else None)  # noqa: S324
        M.finish_trackio(tr, t0, status, log_md5=md5)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--smoke", type=int, default=None)
    sys.exit(main(**vars(ap.parse_args())))
