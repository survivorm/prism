#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""exp124 — TB7b ПИЛОТ (спека r2.2, п.7): узлы rtn4×2 (floor_head гейта 5.1) + gptq4, 512 позиций.

Спека: docs/dynamic/SB6_TB7B_OFFLINE_LADDER.md (r2.2; р2-ревью VERDICT: PASS, N1–N4 — до кода).
Цель пилота (п.7, ДО полного прогона): (a) пайплайн не NaN; (b) floor_head ИЗМЕРЕН — два
независимых прохода узла rtn4 (разные числа потоков: 6 по run_one vs 1); (c) цена узла
измерена; (d) t_pilot записан для STOP-правила.
STOP-правило (зафиксировано ДО данных, п.7): t_node(512) × 30748/512; если экстраполяция
GPTQ > 30 мин — переход на 8 узлов: оба метода при b ∈ {4,2} + nulls (randd4, randd2,
permd) + terth2 (r2.2: «1 метод» делало Q1 неотвечаемым — исправлено до данных). Флаг
scope_flag вычисляется механически. Линейная экстраполяция ОЦЕНИВАЕТ ВВЕРХ GPTQ-подгонку
(fit не масштабируется с n — H [D,D]), это консервативно для STOP.

Гейты пилота (до данных):
  G-a: KL(F‖F) — тождество ≤ 1e-20 (остаток от clamp_min(1e-30) в определении линии,
  exp123-паттерн).
  G-экв: мой kl_shared == определение линии (field_metrics) до 1e-12 на чанке 64 поз
  для КАНДИДАТА (z с E_q4), отличного от референса (exp123-паттерн) — иначе это другая
  метрика, артефакт не пишется.
  G-NaN: ни NaN/inf ни в квантах E', ни в метриках узлов.
  SANITY: |mean KL(rtn4) − 0.04557| ≤ 0.05 nat — 512-префикс ≠ полный скоуп, это проверка
  ПОРЯДКА, НЕ формальный гейт 5.1. Формальный гейт 5.1 (N1): на полном прогоне
  |KL(rtn4) − 0.04557| ≤ 3×floor_head, floor_head из этого пилота.

Машина: disk-only (стор /data/e16s_sb2/sb2_store_b4.pt: h_F, E_F, T_d), модель не грузится,
CPU. Канал NLL НЕ заявляем: в сторе нет id токенов (п.4 спеки). Ревизия r1. N_PILOT=512.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "experiments", "e31_40"))
from e16s_sb1 import field_metrics, readout_logits      # noqa: E402  определения линии
from e16s_sb2_extract import fake_quant                 # noqa: E402  тот же квантайзер (факт 10)
from exp39b_ptq_perturbation import _quantize_gptq      # noqa: E402  тот же код GPTQ, что exp45 (факт 5)
from sb6_track import Trackio, provenance, sha256_file, write_artifact   # noqa: E402
from sb6_tb6_channel_geometry import json_safe          # noqa: E402

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
N_PILOT = 512
N_FULL = 30748
GATE51_TARGET = 0.04557        # факт 3b: exp123 head-only, CI [0.04476, 0.04642]
SANITY_BAND = 0.05
STOP_S = 1800.0                # 30 мин, п.7
CH = 192                       # позиций в чанке (exp123)
RUN = "exp124_tb7b_pilot_r1"
OUT = "results/E16s/exp124_sb6_tb7b_pilot_r1.json"
SEED = 20261208


def kl_shared(z_c: torch.Tensor, logpf: torch.Tensor) -> np.ndarray:
    """KL(C‖F) — слово в слово из exp123 (то же определение, что field_metrics)."""
    pe = torch.softmax(z_c.double(), dim=-1)
    m = pe > 0
    kl = (pe * (pe.log().masked_fill(~m, 0.0) - logpf)).sum(1)
    return kl.detach().cpu().numpy().astype(float)


def jsd(z_c: torch.Tensor, z_f: torch.Tensor) -> np.ndarray:
    """JSD(p_C ‖ p_F), fp64-softmax с обеих сторон; маска на нули как в kl_shared."""
    p = torch.softmax(z_c.double(), dim=-1)
    q = torch.softmax(z_f.double(), dim=-1)
    m = 0.5 * (p + q)

    def _kl(a, b):
        aa = a > 0
        return (a * (a.log().masked_fill(~aa, 0.0)
                     - b.log().masked_fill(~aa, 0.0))).sum(1)
    return ((_kl(p, m) + _kl(q, m)) * 0.5).detach().cpu().numpy().astype(float)


def node_stats(E_p: torch.Tensor, E: torch.Tensor) -> dict:
    """Служебные величины узла (п.4): drift, rel_err (как факт 2), уровни, доля ненулевых."""
    diff = (E_p - E).abs()
    return {"drift": float((diff.norm() / E.norm()).item()),
            "rel_err": float((diff.mean() / E.abs().mean()).item()),
            "n_levels": int(torch.unique(E_p).size),
            "frac_nonzero": float((E_p != 0).float().mean().item())}


def run_node(hF_p: torch.Tensor, E_p: torch.Tensor, logpf: torch.Tensor,
             zF: torch.Tensor, zF_argmax: np.ndarray) -> dict:
    """Один узел: KL/JSD/agree@1 по чанкам на тех же 512 позициях (правило 1: одинаковая
    статистика — один h_F, один fp-референс zF)."""
    kl = np.empty(N_PILOT)
    js = np.empty(N_PILOT)
    agree = np.empty(N_PILOT)
    done = 0
    while done < N_PILOT:
        hi = min(N_PILOT, done + CH)
        sl = slice(done, hi)
        z = readout_logits(hF_p[sl], E_p)
        kl[sl] = kl_shared(z, logpf[sl])
        js[sl] = jsd(z, zF[sl])
        agree[sl] = (z.argmax(1).cpu().numpy() == zF_argmax[sl]).mean()
        del z
        done = hi
    return {"kl": kl, "jsd": js, "agree": agree}


def main() -> int:
    t0 = time.time()
    prov = provenance(os.path.abspath(__file__))
    tk = Trackio(RUN, {"device": "cpu", "model": "disk-only (store)", "revision": "r1",
                       "store": STORE, "n_pilot": N_PILOT, "n_full": N_FULL,
                       "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                       "seed": SEED})
    status = "crash"
    gate_fail: list[str] = []
    try:
        torch.set_num_threads(6)
        tk.stage("load")
        st = torch.load(STORE, map_location="cpu", mmap=True, weights_only=False)
        hF = st["h_F"]
        E = st["E_F"].float()
        n_pos = int((np.asarray(st["T_d"], int) - 2).sum())
        assert n_pos == N_FULL, f"стор {n_pos} != {N_FULL}"
        hF_p = hF[:N_PILOT].float().contiguous()
        print(f"[load] store OK: n_pos={n_pos}, hF_p {tuple(hF_p.shape)}, E {tuple(E.shape)}",
              flush=True)

        tk.stage("rtn4_prep")
        E_q4_A = fake_quant(E, 4, 128)

        # fp-референс на 512 позициях (общий на все узлы — правило 1)
        tk.stage("fp_ref")
        zF = readout_logits(hF_p, E)
        logpf = torch.softmax(zF.double(), dim=-1).clamp_min(1e-30).log()
        zF_argmax = zF.argmax(1).cpu().numpy()

        # G-a: тождество KL(F‖F) (остаток от clamp_min в определении линии)
        d_id = float(np.max(np.abs(kl_shared(zF[:64], logpf[:64]))))
        print(f"[G-a] max KL(F‖F) = {d_id:.3e} (порог 1e-20)", flush=True)
        if d_id > 1e-20:
            gate_fail.append(f"G-a: {d_id:.3e} > 1e-20")

        # G-экв: КАНДИДАТ (z с E_q4) против референса — определение линии (exp123-паттерн)
        z_q0 = readout_logits(hF_p[:64], E_q4_A)
        d_eq = float(np.max(np.abs(kl_shared(z_q0, logpf[:64]) -
                                np.asarray(field_metrics(z_q0, zF[:64], keep_pos=True)["kl_pos"]))))
        print(f"[G-экв] max|KL_mine − KL_line| = {d_eq:.3e} (порог 1e-12)", flush=True)
        if d_eq > 1e-12:
            gate_fail.append(f"G-экв: {d_eq:.3e} > 1e-12 — это другая метрика")
        del z_q0

        # узел rtn4, проход A (6 потоков — окружение run_one)
        tk.stage("rtn4_A")
        tA0 = time.time()
        resA = run_node(hF_p, E_q4_A, logpf, zF, zF_argmax)
        tA = time.time() - tA0
        sA = node_stats(E_q4_A, E)
        print(f"[rtn4_A] t={tA:.1f} с (512 поз) KL mean={resA['kl'].mean():.5f} "
              f"drift={sA['drift']:.4f} levels={sA['n_levels']}", flush=True)

        # узел rtn4, проход B (1 поток) — другой порядок редукций matmul
        tk.stage("rtn4_B")
        tB0 = time.time()
        torch.set_num_threads(1)
        E_q4_B = fake_quant(E, 4, 128)
        d_eqq = float((E_q4_B - E_q4_A).abs().max().item())
        resB = run_node(hF_p, E_q4_B, logpf, zF, zF_argmax)
        tB = time.time() - tB0
        torch.set_num_threads(6)
        print(f"[rtn4_B] t={tB:.1f} с (512 поз) |E_q4_A − E_q4_B| = {d_eqq:.3e}", flush=True)
        floor_head = float(np.max(np.abs(resA["kl"] - resB["kl"])))
        print(f"[floor_head] max|ΔKL(A,B)| = {floor_head:.3e} nat (гейт 5.1: допуск 3× = "
              f"{3 * floor_head:.3e})", flush=True)

        # узел gptq4 (тот же код, что exp45; калибровка — h_F пилота, 512 поз)
        tk.stage("gptq_fit")
        tf0 = time.time()
        E_g4 = _quantize_gptq(E, hF_p, 4, 128, 0.01, "cpu")
        tfit = time.time() - tf0
        print(f"[gptq4] fit t={tfit:.1f} с (512-позиционная калибровка)", flush=True)
        tk.stage("gptq_node")
        tg0 = time.time()
        resG = run_node(hF_p, E_g4, logpf, zF, zF_argmax)
        tg = time.time() - tg0
        sG = node_stats(E_g4, E)
        print(f"[gptq4] node t={tg:.1f} с KL mean={resG['kl'].mean():.5f} "
              f"drift={sG['drift']:.4f} levels={sG['n_levels']}", flush=True)
        del zF, logpf, zF_argmax, E_q4_B

        # G-NaN
        tk.stage("gates")
        nan_bits = []
        for nm, r in (("rtn4_A", resA), ("rtn4_B", resB), ("gptq4", resG)):
            for k in ("kl", "jsd", "agree"):
                if not np.isfinite(r[k]).all():
                    nan_bits.append(f"{nm}.{k}")
        for nm, E_p in (("E_q4_A", E_q4_A), ("E_g4", E_g4)):
            if not torch.isfinite(E_p).all():
                nan_bits.append(nm)
        print(f"[G-NaN] {'FAIL ' + str(nan_bits) if nan_bits else 'OK (нет NaN/inf)'}", flush=True)
        if nan_bits:
            gate_fail.append("G-NaN: " + ",".join(nan_bits))

        # SANITY (порядок, не гейт 5.1)
        d_sanity = abs(float(resA["kl"].mean()) - GATE51_TARGET)
        print(f"[SANITY] |mean KL(rtn4_A) − {GATE51_TARGET}| = {d_sanity:.4f} "
              f"(полоса {SANITY_BAND}; 512-префикс, не формальный гейт 5.1)", flush=True)
        if d_sanity > SANITY_BAND:
            gate_fail.append(f"SANITY: {d_sanity:.4f} > {SANITY_BAND} (порядок) — чинить до прогона")

        # STOP-экстраполяция (правило ДО данных, п.7)
        tk.stage("stop")
        extrap_rtn4 = tA * N_FULL / N_PILOT
        extrap_gptq = (tfit + tg) * N_FULL / N_PILOT
        scope_flag = "REDUCE: 8 узлов (оба метода b∈{4,2} + nulls + terth2)" if extrap_gptq > STOP_S else "FULL: 17 узлов"
        print(f"[STOP] t_rtn4(512)={tA:.1f} с → extrap {extrap_rtn4:.0f} с; "
              f"t_gptq(512, fit+node)={tfit + tg:.1f} с → extrap {extrap_gptq:.0f} с "
              f"(линейно — верхняя оценка fit-части); правило >{STOP_S:.0f} с ⇒ {scope_flag}",
              flush=True)

        if gate_fail:
            print(f"[verdict] PILOT_NOT_VERIFIED gate_fail={gate_fail} — артефакт НЕ пишется",
                  flush=True)
            status = "gate_fail"
            tk.finish(status="gate_fail", extra={"gate_fail": gate_fail})
            return 2

        tk.stage("write")
        out = {
            "meta": {
                "machine": "exp124_tb7b_pilot", "machine_subrevision": "r1",
                "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                "git_dirty_at_launch": prov.get("git_dirty_at_launch"),
                "store": STORE, "store_sha256": sha256_file(STORE),
                "n_pilot": N_PILOT, "n_full": N_FULL, "seed": SEED,
                "threads": {"rtn4_A": 6, "rtn4_B": 1, "gptq4": 6},
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "wall_s": round(time.time() - t0, 1),
            },
            "gates": {
                "g_a_identity": {"max_abs": d_id, "threshold": 1e-20, "pass": d_id <= 1e-20},
                "g_equiv": {"max_abs": d_eq, "threshold": 1e-12, "pass": d_eq <= 1e-12},
                "g_nan": {"nan_bits": nan_bits, "pass": not nan_bits},
                "sanity_order": {"mean_kl_rtn4_A": float(resA["kl"].mean()),
                                 "target_gate51": GATE51_TARGET, "band": SANITY_BAND,
                                 "delta": d_sanity, "pass": d_sanity <= SANITY_BAND,
                                 "note": "512-префикс — проверка порядка; формальный гейт 5.1 (N1) "
                                         "— на полном прогоне: |KL(rtn4) − 0.04557| ≤ 3×floor_head"},
            },
            "nodes": {
                "rtn4_A": {**sA, "kl_mean": float(resA["kl"].mean()),
                           "kl_std": float(resA["kl"].std()),
                           "jsd_mean": float(resA["jsd"].mean()),
                           "agree1": float(resA["agree"].mean()), "t_s": round(tA, 2)},
                "rtn4_B": {"kl_mean": float(resB["kl"].mean()),
                           "jsd_mean": float(resB["jsd"].mean()),
                           "agree1": float(resB["agree"].mean()), "t_s": round(tB, 2)},
                "gptq4": {**sG, "kl_mean": float(resG["kl"].mean()),
                          "kl_std": float(resG["kl"].std()),
                          "jsd_mean": float(resG["jsd"].mean()),
                          "agree1": float(resG["agree"].mean()),
                          "t_fit_s": round(tfit, 2), "t_node_s": round(tg, 2)},
            },
            "floor_head": {
                "value": floor_head,
                "definition": "max|KL(A)−KL(B)| по 512 позициям; A: 6 потоков, B: 1 поток; "
                              f"E_q4 побайто совпадает в обоих проходах (|Δ| = {d_eqq:.3e})",
                "gate51_threshold": 3 * floor_head,
            },
            "stop": {
                "t_rtn4_512_s": round(tA, 2), "t_gptq_512_s": round(tfit + tg, 2),
                "extrap_rtn4_s": round(extrap_rtn4, 1), "extrap_gptq_s": round(extrap_gptq, 1),
                "rule": "extrap > 1800 с ⇒ 8 узлов: оба метода при b∈{4,2} + nulls (randd4, randd2, permd) + terth2 (п.7, ДО данных)",
                "scope_flag": scope_flag,
                "note": "линейная экстраполяция fit-части GPTQ — верхняя оценка (H [D,D] не "
                        "масштабируется с n); консервативно для STOP",
            },
            "nll_channel": "не заявлен: в сторе нет id токенов (п.4 спеки)",
        }
        write_artifact(json_safe(out), OUT, meta=prov)
        print(f"[out] {OUT}  KL(rtn4_A)={resA['kl'].mean():.5f}  "
              f"KL(gptq4)={resG['kl'].mean():.5f}  floor_head={floor_head:.3e}  "
              f"scope={scope_flag}", flush=True)
        print("TB7B_PILOT_DONE", flush=True)
        status = "ok"
        tk.finish(status="ok", extra={"floor_head": floor_head, "scope_flag": scope_flag})
        return 0
    finally:
        if status != "ok":
            tk.finish(status=status, extra={"gate_fail": gate_fail})


if __name__ == "__main__":
    sys.exit(main())
