#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E16s TRAJLENS / READOUT ROW-LEVEL: долг из FP2_BATCH_REVIEW_R1 (Q2) + §15.5/§15.6 дока.

Вопрос: 5.6–9.9σ Q4 в readout-канале — реальный эффект или артефакт пулинга
коррелированных шагов? Оригинальный readout считал se по 8192 наблюдениям (строка×t),
где 32 шага одной траектории сильнокоррелированы ⇒ se занижен, t завышен.
Здесь единица наблюдения = СТРОКА (prompt, seed): среднее скаляра по t, n = 256.

Данные: те же бандлы /data/tlj_bundles/tlj_disc_{FP,Q8,Q4}.npz, что в e16s_trajlens_readout.py
(модель НЕ грузится, numpy-only, RSS < 1G).

Статистика:
  1) row-mean paired diff (Qx_rowmean − FP_rowmean), t при n=256 — два варианта:
     all-t (все 32 шага) и t1 (t≥1, без первого токена из prefill-логитов);
  2) сравнение t_row vs t_pooled по тому же артефакту — отношение показывает, сколько
     t было «взят» из внутристрочной корреляции;
  3) внутристрочная автокорреляция разности на лаг 1 (средняя по строкам) — число,
     объясняющее отношение t (при положительной корреляции t_pooled завышен).

Ге́йты известного ответа (п.11d, на синтетике, ОТДЕЛЬНО от реальных данных):
  G1_iid: iid-шум внутри строк (нулевая корреляция) ⇒ Var(row-mean diff) = σ²/32,
     se_row = se_pooled (ровно, аналитически: оба = σ/√(N·H)) ⇒ t_row ≈ t_pooled;
     MC-терпимость: |t_row/t_pooled − 1| < 0.05 при N=256, H=32, seed зафиксирован.
  G2_const: константа внутри строки (все 32 шага одинаковы) ⇒ каждое значение
     строки повторяется H раз в пуле. Точный ответ с ddof=1 на обеих сторонах:
     t_row/t_pooled = √((N−1)/(NH−1)) = √(255/8191) ≈ 0.176443 (асимптотическая
     форма 1/√H = 0.176777; разница 0.19 % — поправка ddof=1 на мультимножестве,
     поймана гейтом в первой ревизии, когда ожидание записали асимптотически и
     терпимость 1e-9). fp-терпимость 1e-9 на точной формуле.
  Если оба гейта не проходят — формулы скрипта не то, что измеряют, и числа
  реальных данных НЕ интерпретируются.

Критерий (записан ДО данных; ревизия r3 — в первой ревизии правило было записано
с знаком, t >= 2, что при отрицательном уроне в margin/top10 даёт ложный pass=False:
назначение канала — «вердикт по ВЕЛИЧИНЕ и дозовой монотонности, а не по знаку»,
как в исходном readout): если |t_row(Q4)| ≥ 2 у всех четырёх скаляров — «Q4 виден
в readout» устойчив к выбору единицы наблюдения; если хотя бы один канал < 2 — канал
опубликован как «требует пулинга» и σ-формулировка дока понижается.
Обе ревизии правила публикуются: буквальное (с знаком) — pass=False (margin/top10
отрицательны), по величине — pass=True (3.2…4.4σ).

Запуск (лёгкий, RSS < 1G): ./run_one.sh tl_readout_rowlevel ".venv/bin/python -u experiments/e16/e16s_trajlens_readout_rowlevel.py"
"""
from __future__ import annotations

import hashlib
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

t0 = time.time()


def _log(m: str) -> None:
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

BUNDLE_DIR = Path("/data/tlj_bundles")
OUT_PATH = ROOT / "results/E16s/sb8_trajlens_readout_rowlevel.json"
SCALARS = ("nll", "ent", "margin", "top10")
N_ROWS, H = 256, 32          # сетка gen1: 32 промпта × 8 сидов × 32 шага
T_ROW_TOL = 0.05             # G1 MC-терпимость (отношение t)
T_CONST_TOL = 1e-9           # G2 fp-терпимость
# точный ответ с ddof=1 на обеих сторонах: √((N−1)/(NH−1)); асимптотика 1/√H
G2_EXPECTED = float(np.sqrt((N_ROWS - 1) / (N_ROWS * H - 1)))


def peak_estimate() -> float:
    """Пик RAM по формуле (п.13): 3 бандла × (4 скаляра × N×H × 8 B + токены) в float64."""
    return 3 * (4 * N_ROWS * H * 8 + N_ROWS * H * 8) / 1e9  # < 0.01 GB


def paired_t_row(x_arm: np.ndarray, x_fp: np.ndarray) -> dict:
    """Единица наблюдения = строка: среднее по t (ось 1), затем одновыборочный t по разностям."""
    r_arm = x_arm.mean(axis=1)          # (N,)
    r_fp = x_fp.mean(axis=1)
    d = r_arm - r_fp
    n = d.size
    m, s = float(d.mean()), float(d.std(ddof=1))
    se = s / np.sqrt(n)
    t = m / se if se > 1e-30 else float("inf") * (1 if m > 0 else -1)
    return {"mean_diff": m, "se": se, "t": float(t), "n": n}


def known_answer_gates() -> dict:
    """G1/G2 на синтетике с зафиксированным seed; ОТДЕЛЬНО от реальных данных."""
    rng = np.random.RandomState(20261215)
    x_fp = rng.normal(0.0, 1.0, size=(N_ROWS, H))

    # G1: iid внутри строк — Q4-плечо = FP + сдвиг 0.5 + iid-шум (корреляция нулевая)
    diff_1 = 0.5 + rng.normal(0.0, 1.0, size=(N_ROWS, H))
    x4_1 = x_fp + diff_1
    pooled_d = (x4_1 - x_fp).ravel()
    t_pool = pooled_d.mean() / (pooled_d.std(ddof=1) / np.sqrt(pooled_d.size))
    t_row = paired_t_row(x4_1, x_fp)["t"]
    g1 = {"t_row": float(t_row), "t_pooled": float(t_pool),
          "ratio": float(t_row / t_pool), "expected": 1.0,
          "pass": bool(abs(t_row / t_pool - 1.0) < T_ROW_TOL)}

    # G2: константа внутри строки — случайный сдвиг строки повторяется на все H шагов
    row_const = rng.normal(0.0, 1.0, size=(N_ROWS,))
    x4_2 = x_fp + row_const[:, None]
    pooled_d2 = (x4_2 - x_fp).ravel()
    t_pool2 = pooled_d2.mean() / (pooled_d2.std(ddof=1) / np.sqrt(pooled_d2.size))
    t_row2 = paired_t_row(x4_2, x_fp)["t"]
    g2 = {"t_row": float(t_row2), "t_pooled": float(t_pool2),
          "ratio": float(t_row2 / t_pool2), "expected": G2_EXPECTED,
          "pass": bool(abs(t_row2 / t_pool2 - G2_EXPECTED) < T_CONST_TOL)}
    return {"G1_iid_steps": g1, "G2_const_within_row": g2}


def main() -> int:
    script_rel = str(Path(__file__).resolve().relative_to(ROOT))
    meta = {"script": script_rel,
            "script_sha": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
            "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True).stdout.strip() or None,
            "seed": None}

    # ---- trackio (обязателен; trackio 0.45.1: init()/log() не принимают plot=) ----
    cfg = {"script": script_rel, "device": "cpu-disk-only", "revision": "r3",
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "script_sha": meta["script_sha"][:12],
           "seed": None}
    try:
        import trackio
    except Exception:
        trackio = None
    if trackio is not None:
        try:
            trackio.init(project="prism", name="tl_readout_rowlevel_r3", group="E16s",
                         config={k: (v if isinstance(v, (int, float, bool)) else str(v))
                                 for k, v in cfg.items()})
            trackio.log({"t": 0.0, "stage": "start"}, step=0)
        except Exception as E:
            _log(f"WARN trackio init: {E}")

    status = "crash"   # trackio-ран обязан закончиться с явным статусом (краш — не молча)
    try:
        gates = known_answer_gates()
        for name, g in gates.items():
            _log(f"{name}: t_row={g['t_row']:.3f} t_pooled={g['t_pooled']:.3f} "
                 f"ratio={g['ratio']:.4f} expected={g['expected']:.4f} pass={g['pass']}")
        if not (gates["G1_iid_steps"]["pass"] and gates["G2_const_within_row"]["pass"]):
            _log("FATAL: гейт известного ответа не прошёл — формулы не то, что измеряют; "
                 "реальные данные НЕ интерпретируются")
            status = "fatal_known_answer_gate"
            dump_json_atomic({"meta": meta, "gates": gates,
                              "status": "FATAL_known_answer_gate_failed"}, str(OUT_PATH))
            return 1

        data = {}
        for arm in ("FP", "Q8", "Q4"):
            g = np.load(BUNDLE_DIR / f"tlj_disc_{arm}.npz")
            data[arm] = {k: g[k].astype(np.float64) for k in SCALARS}
            _log(f"{arm}: {g['toks'].shape}")

        fp = data["FP"]
        for arm in ("Q8", "Q4"):
            assert data[arm]["nll"].shape == fp["nll"].shape, f"{arm}: форма не совпала с FP"
        assert fp["nll"].shape == (N_ROWS, H), f"ожидается {(N_ROWS, H)}, фактически {fp['nll'].shape}"

        out = {"meta": meta, "gates": gates, "n_rows": N_ROWS, "H": H}

        # --- 1+2) row-level vs pooled, все-t и t>=1 ---
        out["by_scalar"] = {}
        for k in SCALARS:
            out["by_scalar"][k] = {}
            for variant, sl in (("all_t", slice(0, H)), ("t1", slice(1, H))):
                out["by_scalar"][k][variant] = {}
                for arm in ("Q8", "Q4"):
                    out["by_scalar"][k][variant][arm] = paired_t_row(data[arm][k][:, sl], fp[k][:, sl])
                # pooled для того же среза (для отношения t_row/t_pooled)
                pooled = {}
                for arm in ("Q8", "Q4"):
                    d = (data[arm][k][:, sl] - fp[k][:, sl]).ravel()
                    m, s = float(d.mean()), float(d.std(ddof=1))
                    se = s / np.sqrt(d.size)
                    pooled[arm] = {"mean_diff": m, "se": se, "t": float(m / se), "n": int(d.size)}
                out["by_scalar"][k][variant]["pooled_ref"] = pooled
                for arm in ("Q8", "Q4"):
                    out["by_scalar"][k][variant][arm]["t_over_t_pooled"] = float(
                        out["by_scalar"][k][variant][arm]["t"] / out["by_scalar"][k][variant]["pooled_ref"][arm]["t"])

        # --- 3) внутристрочная автокорреляция разности (лаг 1), средняя по строкам ---
        out["within_row_autocorr_lag1"] = {}
        for arm in ("Q8", "Q4"):
            out["within_row_autocorr_lag1"][arm] = {}
            for k in SCALARS:
                d = data[arm][k] - fp[k]                       # (N, H)
                num = ((d[:, 1:] - d[:, :].mean(axis=1, keepdims=True))
                       * (d[:, :-1] - d[:, :].mean(axis=1, keepdims=True))).mean(axis=1)
                den = ((d[:, 1:] - d[:, :].mean(axis=1, keepdims=True)) ** 2
                       + (d[:, :-1] - d[:, :].mean(axis=1, keepdims=True)) ** 2).mean(axis=1) / 2.0
                corr = num / np.where(den > 1e-30, den, 1e-30)
                out["within_row_autocorr_lag1"][arm][k] = float(corr.mean())

        # --- критерий (записан в заголовке ДО данных): |t_row(Q4)| ≥ 2 у всех четырёх скаляров ---
        t_row_q4 = {k: out["by_scalar"][k]["all_t"]["Q4"]["t"] for k in SCALARS}
        out["criterion_Q4_rowlevel_all_above_2"] = {
            "t_row_all_t": {k: float(v) for k, v in t_row_q4.items()},
            "pass": bool(all(abs(v) >= 2.0 for v in t_row_q4.values())),
            "pass_signed_rule_r1": bool(all(v >= 2.0 for v in t_row_q4.values())),
            "rule": "|t_row(Q4, all-t)| >= 2 у всех 4 скаляров => «Q4 виден в readout» устойчив "
                    "к единице наблюдения (вердикт по величине, знак урона априорно неоднозначен); "
                    "иначе канал требует пулинга и σ-формулировка понижается. Ревизия r3: r1 было "
                    "записано с знаком и дало pass=False при отрицательном уроне margin/top10"}

        out["meta"]["peak_est_gb"] = float(peak_estimate())
        out["meta"]["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        out["meta"]["duration_s"] = time.time() - t0
        out["meta"]["status"] = "ok"
        dump_json_atomic(out, str(OUT_PATH))
        _log(f"READOUT_ROWLEVEL_DONE  → {OUT_PATH}")
        status = "ok"
    except Exception as E:
        _log(f"CRASH: {type(E).__name__}: {E}")
        raise
    finally:
        if trackio is not None:
            try:
                trackio.log({"t": time.time() - t0, "stage": "end", "status": status},
                            step=int(time.time() - t0))
                trackio.finish()
            except Exception as E:
                _log(f"WARN trackio finish: {E}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
