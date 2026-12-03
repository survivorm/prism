"""Локальный пробник к S10 (CPU, gpt2): где живёт гладкость — PC1, конус-направление или остаток?

S10 показала: phi_decone(m) ≈ phi_base, phi_de32 → пол. Но |cos(m,v1)| = 0.70..0.94 != 1, значит
"убрать направление среднего" НЕ равно "убрать PC1": после вычитания m в данных остаётся v1_⊥ —
доминирующее направление флуктуаций с теми же временными динамиками. Поэтому S10 не различает
"конус не несёт вязкость" и "тест не убирает то, что несёт".

Пробник различает (один forward на док, gpt2, CPU):
  phi_base, phi_de1 (снят PC1), phi_decone (снят m), phi_pc1_only (только PC1: mean + a_t*v1),
  phi_rest (всё, кроме PC1), + гладкость скалярной серии a_t = H_t·v1 (ACF уровней и приращений).
ВНИМАНИЕ: a_std_over_mean убран — mean центрированной проекции ~0, метрика была мусором (деление на ~0).
Ключевая НАДЁЖНАЯ метрика здесь — a_acf1: ACF УРОВНЕЙ скалярной амплитуды PC1. Она считается по
проекции (без вычитания доминирующей компоненты) и потому не страдает от катастрофического сокращения.
Плюс per-doc разброс, чтобы видеть шум.

Запуск (правило 7.2, через trackio): ./run_one.sh phi_s10b_probe "python3 experiments/trackio_run.py phi_s10b_probe --rev r1 --seed 1 \
    --device cpu --model gpt2 -- .venv/bin/python -u experiments/_audit_checks/phi_s10b_probe.py"
"""
import os
import sys
import json
import numpy as np
os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_local")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phi_lib import (load_model, tokens_of, phi_of_hidden, capture_streams, blocks_of, TEXTS, MAXLEN)

from datetime import datetime, timezone
_STARTED = datetime.now(timezone.utc).isoformat()
MODEL = os.environ.get("PROBE_MODEL", "gpt2")
NDOC = int(os.environ.get("PROBE_NDOC", "5"))


def acf_levels(x, kmax=10):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    den = (x * x).sum()
    if den <= 0:
        return None
    return np.array([(x[: len(x) - k] * x[k:]).sum() / den for k in range(1, kmax + 1)])


def main():
    model, tok = load_model(MODEL, dev="cpu")
    L = len(blocks_of(model))
    mid = max(1, min(L - 1, int(round(0.5 * L))))
    print(f"# {MODEL}: L={L} mid={mid}", flush=True)
    rows = []
    for i, (dname, text) in enumerate(list(TEXTS.items())[:NDOC]):
        ids = tokens_of(tok, text, MAXLEN)
        _, H = capture_streams(model, ids, "cpu")
        Hx = np.asarray(H[mid], dtype=np.float64)          # [T,D]
        Xc = Hx - Hx.mean(axis=0, keepdims=True)
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        v1, m = Vt[0], Hx.mean(axis=0)
        mn = np.linalg.norm(m)
        m_hat = m / max(mn, 1e-12)
        a = Xc @ v1                                        # временной профиль PC1
        proj1 = np.outer(a, v1)
        r = {
            "doc": dname, "T": int(len(ids)),
            "phi_base": phi_of_hidden(Hx)["phi"],
            "phi_de1": phi_of_hidden(Xc - proj1 + m)["phi"],
            "phi_decone": phi_of_hidden(Hx - np.outer(Hx @ m_hat, m_hat))["phi"],
            "phi_pc1_only": phi_of_hidden(proj1 + m)["phi"],
            # N10: раньше здесь стояло то же выражение, что у phi_de1. Теперь это РАЗНЫЕ величины:
            # de1 = mean + (Xc - PC1) — как во всех абляциях; rest = (Xc - PC1) без возврата среднего.
            "phi_rest": phi_of_hidden(Xc - proj1)["phi"],
            "var_pc1": float(S[0] ** 2 / (S ** 2).sum()),
            "cos_m_v1": float(abs(np.dot(m_hat, v1))),
            # гладкость скалярной серии PC1 в уровнях: ACF1, ACF2 (не φ, а факт серии)
            "a_acf1": float(acf_levels(a)[0]), "a_acf2": float(acf_levels(a)[1]),
            # доля дисперсии PC1, приходящаяся на «общий офсет» (||mean|| против средней нормы)
            "mean_share": float(mn / max(np.mean(np.linalg.norm(Hx, axis=1)), 1e-12)),
        }
        rows.append(r)
        print(f"  {dname[:16]:16s} base={r['phi_base']:.3f} de1={r['phi_de1']:.3f} "
              f"decone={r['phi_decone']:.3f} pc1only={r['phi_pc1_only']:.3f} "
              f"var1={r['var_pc1']:.3f} |cos|={r['cos_m_v1']:.3f} a_acf1={r['a_acf1']:+.3f}", flush=True)

    keys = [k for k in rows[0] if k not in ("doc", "T")]
    print("\nмедианы по докам:")
    for k in keys:
        v = [r[k] for r in rows if r[k] is not None]
        print(f"  {k:16s} med={np.median(v):+.3f}  min={min(v):+.3f} max={max(v):+.3f}")
    os.makedirs(os.path.join(os.environ.get("PRISM_KAGGLE_ROOT", "/tmp"), "results", "theory_phi"), exist_ok=True)
    p = os.path.join(os.environ.get("PRISM_KAGGLE_ROOT", "/tmp"), "results", "theory_phi", "s10b_probe.json")
    import hashlib
    from datetime import datetime, timezone
    art = {"model": MODEL, "mid": mid, "rows": rows, "ndoc": NDOC, "device": "cpu",
           "seed_arg": None, "started_at": _STARTED, "finished_at": datetime.now(timezone.utc).isoformat(),
           "script": os.path.basename(__file__), "status": "ok",
           "script_sha256_16": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16],
           "env": {k: os.environ.get(k) for k in ("PROBE_NDOC", "PROBE_MODEL", "PRISM_KAGGLE_ROOT")}}
    json.dump(art, open(p, "w"), indent=1)
    print(f"\nартефакт: {p}")


if __name__ == "__main__":
    main()
