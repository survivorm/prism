"""S11, пред-лончевый пробник мощности: s_d контрольных контрастов (gpt2, 4 дока, k=4).

Зачем: пре-регистрация требует заранее знать, какой Δ вообще различим при n=8
(|t|=Δ̄√8/s_d ≥ 2.4 ⟺ Δ̄ ≥ 0.849·s_d). Пробник считает ТОЛЬКО контрольные контрасты,
где нет гипотезы: win vs rand (выбор без содержания) и win vs win1swap (одна замена
внутри окна). Контрасты гипотезы (topk_* против win) пробник НЕ считает — это было бы
подглядыванием в данные (правило 1 пре-рега).

Первый прогон этого пробника (2026-11-21) дал s_d=0.0 — потому что плечо «rand_in_win»
(ровно k случайных из тех же k ближайших) ТОЖДЕСТВЕННО окну: пул из k элементов
перестановкой не меняется. Плечо заменено на win1swap + shufrows.

Артефакт: results/local_probe/s11_sd_probe.json
"""
import json
import os
import sys

os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_s11_sd")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

NDOC = int(os.environ.get("SD_NDOC", "4"))
K = 4


def load_cell():
    src = open(os.path.join(HERE, "phi_lib.py")).read() + "\n# --- стадия ---\n" + \
        open(os.path.join(HERE, "phi_s11_importance.py")).read()
    head = src.split("\nstage = Stage(STAGE, MARKER")[0]
    ns = {"__name__": "s11cell"}
    exec(compile(head, "s11cell", "exec"), ns)
    return ns


def main():
    ns = load_cell()
    np = ns["np"]
    dev = "cuda" if ns["torch"].cuda.is_available() else "cpu"
    model, tok = ns["load_model"]("gpt2", dev=dev)
    ns["force_eager"](model)
    nl = len(ns["blocks_of"](model))
    mid = max(1, min(nl - 1, int(round(0.5 * nl))))
    mdt = ns["model_dtype"](model)
    import zlib
    rows = []
    for dname in list(ns["TEXTS"])[:NDOC]:
        ids = ns["tokens_of"](tok, ns["TEXTS"][dname], ns["MAXLEN"])
        T = len(ids)
        seed = ns["SEED"] + zlib.crc32(dname.encode()) % 100003 + 7919 * K
        plans = {
            "win": ns["select_window"](T, K),
            "rand": ns["select_rand"](T, K, np.random.default_rng(seed)),
            "win1swap": ns["select_win1swap"](T, K, np.random.default_rng(ns["SEED"] + 4241
                                                                          + zlib.crc32(dname.encode()) % 100003)),
        }
        vals = {}
        for arm, allow in plans.items():
            m = ns["mask_from_allow"](allow, mdt)
            H, _ = ns["hidden_ctl"](model, ids, None, m, dev)
            vals[arm] = ns["phi_of_hidden"](H[mid])["phi"]
            del m, H
        rec = {"doc": dname, "T": int(T), **vals,
               "d_rand": None if vals["win"] is None else vals["win"] - vals["rand"],
               "d_swap": None if vals["win"] is None else vals["win"] - vals["win1swap"],
               "dist_swap": ns["median_dist"](plans["win1swap"]),
               "dist_win": ns["median_dist"](plans["win"])}
        rows.append(rec)
        print(f"  {dname}: T={T} win={vals['win']} rand={vals['rand']} swap={vals['win1swap']} "
              f"d_rand={rec['d_rand']} d_swap={rec['d_swap']} dist {rec['dist_win']}->{rec['dist_swap']}",
              flush=True)
    res = {}
    for key in ("d_rand", "d_swap"):
        ds = [r[key] for r in rows if r[key] is not None]
        sd = float(np.std(ds, ddof=1)) if len(ds) > 1 else None
        res[key] = {"n": len(ds), "median": float(np.median(ds)) if ds else None, "sd": sd,
                    "min_detectable_delta_8docs": 0.849 * sd if sd else None}
    sd_proxy = max(v["sd"] for v in res.values() if v["sd"] is not None) if any(
        v["sd"] is not None for v in res.values()) else None
    out = {"probe": "s11_sd", "device": dev, "model": "gpt2", "ndoc": len(rows), "k": K,
           "contrasts": res, "sd_proxy": sd_proxy,
           "min_detectable_delta_8docs": 0.849 * sd_proxy if sd_proxy else None,
           "docs": rows,
           "note": "контрасты гипотезы (topk_*) пробник не считает; s_d здесь = разброс парной "
                   "разности контрольных плеч, т.е. оценка шума дизайна"}
    print(f"\ns_d proxy={sd_proxy} -> мин. различимая Δ (n=8, |t|>=2.4)="
          f"{out['min_detectable_delta_8docs']}")
    dst = "results/local_probe/s11_sd_probe.json"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=1)
    print(f"ARTIFACT {dst}")
    print("S11_SD_PROBE_DONE")


if __name__ == "__main__":
    main()
