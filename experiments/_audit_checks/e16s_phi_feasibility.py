#!/usr/bin/env python
"""E-16s: разрешимость φ-оси (уровень 1 союза S11×мост) ДО прогона эксперимента.

Что меряет: φ (AR(1)-параметр ACF приращений, `phi_lib.phi_of_hidden`) по 8 документам
поля E-16s на двух слоях (mid и последний), плюс φ «мешка эмбеддингов» того же поля как
бессодержательный суррогат. Никакой правки ΔW здесь нет — это проверка ПРИБОРА (P0-класс),
а не данные эксперимента: используются только базовая модель и пин-файл поля.

Зачем: гейты G19/G20 добавки r3 требуют (а) φ определён на всех 8 документах и (б) φ базы
не сидит на потолке сетки (=не совпадает с мешком). Плюс печатается парная SD по документам,
из которой получается mde для Δφ при n=8 — иначе порог на φ-оси был бы взят с потолка.

Запуск: PRISM_KAGGLE_ROOT=/tmp/e16s_phi PRISM_CALIB_REQUIRE_PIN=1 PRISM_DEV=cpu \
        .venv/bin/python experiments/_audit_checks/e16s_phi_feasibility.py
Выход: /tmp/e16s_phi_feasibility.json (атомарно), маркер E16S_PHI_FEASIBILITY_DONE.
"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/e16s_phi")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import phi_lib  # noqa: E402  (импорт создаёт OUT-каталог — поэтому env выше)

OUT = "/tmp/e16s_phi_feasibility.json"
MODEL = "/data/Qwen/Qwen3.5-0.8B"
WIN = 64
KMAX = 10
SKIP = 0


def bag_hidden(model, ids, span=4):
    """Суррогат без внимания: строка t = среднее эмбеддингов окна t-span+1..t.
    Нормировка строк — как в phi_lib (unit-векторы), поэтому далее тот же phi_of_hidden."""
    import torch
    W = model.get_input_embeddings().weight
    with torch.no_grad():
        E = W[torch.as_tensor(np.asarray(ids, dtype=np.int64), device=W.device)].float().cpu().numpy()
    T, D = E.shape
    H = np.zeros((T, D), dtype=np.float64)
    for t in range(T):
        lo = max(0, t - span + 1)
        H[t] = E[lo:t + 1].mean(axis=0)
    return H


def main():
    import torch

    torch.manual_seed(42)
    model, tok = phi_lib.load_model(MODEL, dtype=torch.float32, dev="cpu")
    n_layers = int(model.config.num_hidden_layers)
    mid = int(round(0.5 * n_layers))

    # Поле читается ПИНОМ ПО ПУТИ, не через load_calibration_data: слаг пина зависит от
    # строки model_name ("/data/Qwen/Qwen3.5-0.8B" -> "wiki___data_Qwen_..."), и такого
    # файла на диске нет => REQUIRE_PIN=1 падал бы, а без него поток читался бы с Hub.
    pin_path = ("data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n8__min32__max64__plain.json")
    with open(pin_path, encoding="utf-8") as f:
        pin = json.load(f)
    from prism.model.calibration import pool_fingerprint
    fp = pool_fingerprint(list(pin["texts"]))
    assert fp == "b786760ba3d93547", f"pool_fp пина {fp} != объявленного b786760ba3d93547"
    docs = []
    for t in pin["texts"]:
        ids = np.asarray(tok(t, truncation=True, max_length=WIN).input_ids, dtype=np.int64)
        assert ids.shape[0] >= 32, f"документ короче min_length после усечения: {ids.shape[0]}"
        docs.append(ids)
    lens = [int(x.shape[0]) for x in docs]
    print(f"[field] pin={pin_path} pool_fp={fp} T_d={lens} positions(sum T-2)={sum(li - 2 for li in lens)}",
          flush=True)
    assert lens == [64, 64, 42, 64, 64, 64, 50, 64], f"T_d={lens} не совпало с объявленным в ТЗ"
    rows = []
    for i, ids in enumerate(docs):
        H, _ = phi_lib.hidden_ctl(model, ids, dev="cpu")
        assert H.shape[0] == n_layers + 1, (
            f"_stack_hidden вернул {H.shape[0]} слоёв вместо {n_layers + 1}: индекс mid/last "
            "съехал бы молча (phi_lib дропает состояния с другой последней размерностью)")
        assert H.shape[1] == ids.shape[0], f"T не совпал: H {H.shape}, ids {ids.shape}"
        Hb = bag_hidden(model, ids)
        rec = {"doc": i, "T": int(ids.shape[0]),
               "phi_mid": phi_lib.phi_of_hidden(H[mid], kmax=KMAX, skip=SKIP)["phi"],
               "phi_last": phi_lib.phi_of_hidden(H[-1], kmax=KMAX, skip=SKIP)["phi"],
               "phi_bag": phi_lib.phi_of_hidden(Hb, kmax=KMAX, skip=SKIP)["phi"]}
        rows.append(rec)
        print(f"[doc {i}] T={rec['T']} phi_mid={rec['phi_mid']} "
              f"phi_last={rec['phi_last']} phi_bag={rec['phi_bag']}", flush=True)
    def summarise(key):
        vals = [r[key] for r in rows if r[key] is not None]
        if not vals:
            return {"n": 0, "median": None, "sd": None, "mde_paired_t": None}
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        # парный mde для будущей разности Δφ = φ(s=1) − φ(s=0): t(0.95,ν)+t(0.80,ν) при ν=n−1
        mde = None
        if sd is not None:
            from math import sqrt
            n = len(vals)
            # t-квантили без scipy: для n<=8 хватает табличных значений, но берём точные
            try:
                from scipy import stats
                tq = float(stats.t.ppf(0.95, n - 1) + stats.t.ppf(0.80, n - 1))
            except Exception:
                tq = 1.198 if n == 6 else 0.987  # ν=7/5 — объявленная аппроксимация
            mde = float(tq * sd / sqrt(n))
        return {"n": len(vals), "median": float(np.median(vals)),
                "sd": sd, "mde_paired_t": mde,
                "undefined_docs": [r["doc"] for r in rows if r[key] is None]}

    out = {
        "what": "E-16s phi-axis feasibility (instrument check, NOT experiment data)",
        "model": MODEL, "win": WIN, "kmax": KMAX, "skip": SKIP, "n_layers": n_layers,
        "mid": mid, "n_docs": len(rows), "per_doc": rows,
        "summary": {k: summarise(k) for k in ("phi_mid", "phi_last", "phi_bag")},
        "grid_ceiling": 0.9475, "pin": "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n8__min32__max64__plain.json",
        "pool_fp": "b786760ba3d93547", "T_d": lens, "positions": int(sum(li - 2 for li in lens)),
    }
    try:
        from tools.artifact_io import dump_json_atomic
        dump_json_atomic(out, OUT)
    except Exception:
        with open(OUT + ".tmp", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, allow_nan=False, indent=1)
        os.replace(OUT + ".tmp", OUT)
    print("SUMMARY", json.dumps(out["summary"], ensure_ascii=False), flush=True)
    print("E16S_PHI_FEASIBILITY_DONE", flush=True)


if __name__ == "__main__":
    main()
