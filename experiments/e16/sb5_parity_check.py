#!/usr/bin/env python
"""SB5 r5 G-parity (TZ §8c.5): CPU-vs-GPU device-гейт.

Сравнивает per-layer KLD двух parity8-прогонов (одна машина, один torch, один датасет;
различие только SB5_DEV): |KLD_gpu(ℓ,arm) − KLD_cpu(ℓ,arm)| ≤ τ для всех ℓ∈A_TRIO и всех 5 плеч.
τ=5e-3 — пре-регистр (TZ §8c.5): ожидаемое fp32-BLAS-device-расхождение ~1e-5..1e-4 (оценка,
первый прогон покажет факт); τ < D_chord положительного контроля 0.0922 (TZ §8b.5) ⇒ ошибка
машины этого масштаба неотличима от реального эффекта. После данных τ НЕ расширяется.
Нарушение = GPU-машина не доверена = STOP (S5 не запускается, откат на r4-CPU, TZ §8c.8).

Артефакт: sb5_parity_r5.json (делты по плечам/срезам + sha обоих parity-артефактов + вердикт).
Маркеры: SB5_PARITY_OK / SB5_PARITY_FAIL. RC: 0 ok, 2 нарушение гейта, 1 ошибка ввода.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from artifact_io import dump_json_atomic

A_TRIO = ["3", "11", "23"]
ARM = ["base", "chord", "oracle", "null_rand", "null_wrong"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", required=True, help="parity8-артефакт SB5_DEV=cpu (sb5_restore_r5.json)")
    ap.add_argument("--gpu", required=True, help="parity8-артефакт SB5_DEV=cuda (sb5_restore_r5.json)")
    ap.add_argument("--tau", type=float, default=5e-3, help="τ_parity, nat (TZ §8c.5, пре-рег)")
    ap.add_argument("--out", required=True, help="путь артефакта sb5_parity_r5.json")
    a = ap.parse_args()
    # m-13 (ревью r5): механический верх на τ (TZ §8c.5: «τ после данных НЕ расширяется»).
    # Значение, близкое к позитивному контролю D_chord=0.0922, сделало бы гейт вакууным.
    if a.tau > 0.05:
        print(f"SB5_PARITY_FAIL tau={a.tau} > 0.05 — чрезмерно расширенный порог (TZ §8c.5: τ "
              f"после данных не расширяется; D_chord позитивного контроля = 0.0922)")
        return 1

    cpu_p, gpu_p = Path(a.cpu), Path(a.gpu)
    for p in (cpu_p, gpu_p):
        if not p.is_file():
            print(f"SB5_PARITY_FAIL нет артефакта: {p}")
            return 1
    cpu = json.loads(cpu_p.read_text(encoding="utf-8"))
    gpu = json.loads(gpu_p.read_text(encoding="utf-8"))

    for side, d in (("cpu", cpu), ("gpu", gpu)):
        if d.get("verdict") not in ("SB5_RESTORE_YES", "SB5_RESTORE_NO"):
            print(f"SB5_PARITY_FAIL {side}-артефакт без вердикта: {d.get('verdict')!r}")
            return 1
    if cpu["meta"].get("dev") != "cpu":
        print(f"SB5_PARITY_FAIL cpu-артефакт: dev={cpu['meta'].get('dev')!r} != cpu")
        return 1
    if not str(gpu["meta"].get("dev", "")).startswith("cuda"):
        print(f"SB5_PARITY_FAIL gpu-артефакт: dev={gpu['meta'].get('dev')!r} != cuda*")
        return 1
    # один и тот же код машины и данные
    if cpu["meta"].get("script_sha") != gpu["meta"].get("script_sha"):
        print("SB5_PARITY_FAIL script_sha различается (не одна машина)")
        return 1
    # m-11 (ревью r5): идентичность СКОУПОВ прогонов — не только dev+script_sha, но и seed,
    # число доков/позиций (иначе S2/S3 «OK» на сравнении разных выборок).
    for key in ("seed", "n_eval_docs", "n_eval_pos"):
        cv, gv = cpu["meta"].get(key), gpu["meta"].get(key)
        if cv != gv:
            print(f"SB5_PARITY_FAIL scope расходится: {key} cpu={cv!r} gpu={gv!r}")
            return 1

    deltas = {}
    max_abs = 0.0
    # m-12 (ревью r5): структурное расхождение (KeyError/тип) — маркер SB5_PARITY_FAIL,
    # а не голый трейсбек с RC=1 без маркера.
    try:
        for l in A_TRIO:
            dl = {}
            for arm in ARM:
                kc = float(cpu["per_layer"][l][arm]["KLD"])
                kg = float(gpu["per_layer"][l][arm]["KLD"])
                d = kg - kc
                dl[arm] = {"KLD_cpu": kc, "KLD_gpu": kg, "delta_gpu_minus_cpu": d}
                max_abs = max(max_abs, abs(d))
            deltas[l] = dl
    except (KeyError, TypeError, ValueError) as e:
        print(f"SB5_PARITY_FAIL структурное расхождение артефактов (отсутствующий ключ/тип): {e!r}")
        return 1
    ok = bool(max_abs <= a.tau)
    art = {
        "meta": {"machine": "e16s_sb5_parity", "revision": "r5",
                 "machine_subrevision": "cpu_vs_full_gpu_t4",
                 "tz": "TZ_E16S_SB5.md §8c.5", "tau_parity": a.tau,
                 "cpu_art": str(cpu_p), "cpu_art_sha256": sha256_file(cpu_p),
                 "gpu_art": str(gpu_p), "gpu_art_sha256": sha256_file(gpu_p),
                 "script_sha": cpu["meta"].get("script_sha"),
                 "n_docs": cpu["meta"].get("n_eval_docs"), "n_eval_pos": cpu["meta"].get("n_eval_pos"),
                 "written": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "deltas": deltas,
        "max_abs_delta": max_abs,
        "gate": f"all |KLD_gpu - KLD_cpu| <= tau={a.tau} nat (all 5 arms x 3 slices)",
        "SB5_PARITY": "OK" if ok else "FAIL",
        "note": ("device-расхождение в пре-рег. полосе: GPU-машина доверена" if ok
                 else "device-расхождение выше τ: GPU-машина НЕ доверена — STOP, S5 не "
                      "запускается, откат на r4-CPU (TZ §8c.8); τ после данных не расширяется"),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dump_json_atomic(art, out)
    print(f"SB5_PARITY_MAX_ABS_DELTA={max_abs:.6f} tau={a.tau} gate={'PASS' if ok else 'FAIL'} "
          f"artifact={out}")
    print("SB5_PARITY_OK" if ok else "SB5_PARITY_FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
