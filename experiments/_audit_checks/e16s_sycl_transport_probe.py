"""E-16s: стоит ли гнать транспорт учителя (§3.3b) через SYCL gemm — замер на ТОЧНЫХ формах.

Что меряется (ни одного форварда модели, только матмулы):
  A) литеральный первый матмул §3.3b: `J_U[256,2560] @ E_Lᵀ[2560,248320]` — ровно то, что
     CPU-замер даёт 2.97 с (110 GFLOPS) при `LA ≈ 20`;
  B) чанковый второй матмул цепочки (как в G4b): `Σ_V-чанк [256,8192] @ [8192,1024]`,
     K=248320 > лимита gemm (4096), поэтому K обязан чанковаться — мерим форму, которую
     движок реально примет;
  C) точность: отн. ошибка fp32-пути (iGPU и CPU-numpy) против fp64-эталона на срезе
     N=8192, K=2560 — порог §3.3b «отн. ≤ 1e-6» проверяется числом, а не надеждой.

Почему это НЕ меняет ТЗ: fp64-эталон G4b обязан остаться на хосте (в gemm нет fp64,
`_contig32` бросает исключение на любом не-fp32), поэтому SYCL может ускорить только
fp32-половину сверки. Гейт `G15b` (отн. 1e-9) и доза `d*` (fp64) — вне SYCL by design.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sycl_prism" / "py"))
sys.path.insert(0, str(ROOT))

import prism_sycl as ps  # noqa: E402
from tools.artifact_io import dump_json_atomic  # noqa: E402

OUT = ROOT / "results" / "E16s" / "sycl_transport_probe_r5.json"

M, K, N = 256, 2560, 248320          # §3.3b: J_U @ E_Lᵀ
SCALE = 0.02                          # порядок эмбеддингов bf16-таблицы (масштаб не влияет на отн. ошибку)


def _cpu_gemm(a, b):
    return a @ b


def bench(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return {"median_s": float(np.median(ts)), "reps_s": [round(t, 4) for t in ts]}


def main() -> int:
    dev = ps.device_info()
    rng = np.random.default_rng(0)
    A = (rng.standard_normal((M, K)) * SCALE).astype(np.float32)
    B = (rng.standard_normal((K, N)) * SCALE).astype(np.float32)
    gflop = 2 * M * K * N / 1e9

    res = {"device": dev, "shape_a": [M, K, N], "gflop_a": gflop, "scale": SCALE,
           "mem_b_gb": 4 * K * N / 1e9}

    # ---- A: литеральный первый матмул
    t_cpu = bench(lambda: _cpu_gemm(A, B))
    res["a_cpu_numpy"] = {**t_cpu, "gflops": gflop / t_cpu["median_s"]}
    try:
        print("first sycl gemm call (JIT)...", flush=True)
        C_gpu = ps.gemm(A, B)
        t_gpu = bench(lambda: ps.gemm(A, B))
        res["a_sycl_gemm"] = {**t_gpu, "gflops": gflop / t_gpu["median_s"]}
        # нормы: масштаб результата не зависит от пути
        res["a_norm_ratio_gpu_cpu"] = float(np.linalg.norm(C_gpu) / np.linalg.norm(A @ B))
    except Exception as e:                     # noqa: BLE001
        res["a_sycl_gemm"] = {"error": f"{type(e).__name__}: {e}"}

    # ---- C: точность против fp64 на срезе (N=8192)
    Ns = 8192
    Bs = B[:, :Ns]
    ref = np.float64(A) @ np.float64(Bs)
    e_cpu = float(np.linalg.norm(np.float64(A @ Bs) - ref) / np.linalg.norm(ref))
    acc = {"slice_n": Ns, "rel_cpu_fp32": e_cpu}
    if "error" not in res["a_sycl_gemm"]:
        e_gpu = float(np.linalg.norm(np.float64(ps.gemm(A, np.ascontiguousarray(Bs))) - ref)
                      / np.linalg.norm(ref))
        acc["rel_sycl_fp32"] = e_gpu
        acc["gate_1e-6_pass_sycl"] = bool(e_gpu <= 1e-6)
        acc["gate_1e-6_pass_cpu"] = bool(e_cpu <= 1e-6)
    res["accuracy_vs_fp64"] = acc

    # ---- B: чанковый второй матмул (K обязан чанковаться: 248320 > 4096)
    Kc, N2 = 8192, 1024
    chunks = 4                                   # 4×8192 = 32768 столбцов V — форма, а не весь V
    J = (rng.standard_normal((M, Kc)) * SCALE).astype(np.float32)
    Es = (rng.standard_normal((Kc, N2)) * SCALE).astype(np.float32)
    gflop_b = 2 * M * Kc * N2 * chunks / 1e9
    tb_cpu = bench(lambda: [J @ Es for _ in range(chunks)])
    res["b_cpu_numpy"] = {**tb_cpu, "gflops": gflop_b / tb_cpu["median_s"], "chunks": chunks}
    try:
        tb_gpu = bench(lambda: [ps.gemm(J, Es) for _ in range(chunks)])
        res["b_sycl_gemm"] = {**tb_gpu, "gflops": gflop_b / tb_gpu["median_s"]}
    except Exception as e:                     # noqa: BLE001
        res["b_sycl_gemm"] = {"error": f"{type(e).__name__}: {e}"}

    # ---- вывод: где выигрыш, где нельзя
    verdict = {}
    if "median_s" in res.get("a_sycl_gemm", {}) and "median_s" in res["a_cpu_numpy"]:
        sp = res["a_cpu_numpy"]["median_s"] / res["a_sycl_gemm"]["median_s"]
        verdict["a_speedup_sycl_vs_cpu"] = round(float(sp), 3)
        n_pos = 460
        verdict["a_460_positions_min_cpu"] = round(res["a_cpu_numpy"]["median_s"] * n_pos / 60, 1)
        verdict["a_460_positions_min_sycl"] = round(res["a_sycl_gemm"]["median_s"] * n_pos / 60, 1)
    if "median_s" in res.get("b_sycl_gemm", {}) and "median_s" in res["b_cpu_numpy"]:
        verdict["b_speedup_sycl_vs_cpu"] = round(
            float(res["b_cpu_numpy"]["median_s"] / res["b_sycl_gemm"]["median_s"]), 3)
    verdict["fp64_reference_on_sycl"] = "невозможно: gemm только fp32 (_contig32 бросает на не-fp32)"
    verdict["gates_needing_fp64"] = ["G15b (отн. 1e-9)", "d* дозы", "G4b-эталон сверки"]
    res["verdict"] = verdict

    dump_json_atomic(res, OUT)
    print(json.dumps(verdict, ensure_ascii=False, indent=1))
    print("artifact:", OUT.relative_to(ROOT))
    print("SYCL_TRANSPORT_PROBE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
