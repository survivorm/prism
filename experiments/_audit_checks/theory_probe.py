#!/usr/bin/env python
"""Разведочные проверки теорий о токен-оси (docs/dynamic/THEORIES_LLM2.md).

Не эксперимент: ничего не публикует, читает существующие артефакты.
Источники:
  * results/AT0/store/23281c64cc418ff1.json — ρ_Δ(лаг) по (док, слой, space, agg);
  * /data/prism_kernels/exp62/gen_layers_qwen.npz — u (unit-нормированные состояния) + tok;
  * results/e64/tpu_v8/P1_own.npz — то же для 16 своих текстов;
  * .hf_cache/.../Qwen3.5-0.8B — только матрица эмбеддингов (для фонового косинуса).

Печатает:
  A. профиль косинуса уровней (лаг 1..40) и «пол» (случайные пары) → есть ли анизотропный пол;
  B. повторы в ТОКЕНАХ vs спайк в ρ_Δ (индукция/копирование: совпадает ли период);
  C. косинус эмбеддингов соседних токенов vs косинус скрытых состояний (сколько даёт текст, не контекст);
  D. паритет (период 2) в сыром пересчёте исключительно из npz — артефакт прибора или данных.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAYERS = (1, 5, 11, 17, 23)
STORE = os.path.join(ROOT, "results/AT0/store/23281c64cc418ff1.json")
GEN = "/data/prism_kernels/exp62/gen_layers_qwen.npz"
OWN = os.path.join(ROOT, "results/e64/tpu_v8/P1_own.npz")
EMB = "/tmp/Wn.npy"


def unit_rows(a):
    a = np.asarray(a, dtype=np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def cos_profile(U, lmax):
    """U (T,D) unit rows → (lmax,) средний по t косинус на лагах 1..lmax."""
    T = len(U)
    out = np.full(lmax, np.nan)
    for li in range(1, min(lmax, T - 1) + 1):
        out[li - 1] = float((U[:T - li] * U[li:]).sum(axis=1).mean())
    return out


def main():
    d = json.load(open(STORE, encoding="utf-8"))
    per = d["per_doc"]
    rho = {}
    for nm, v in per.items():
        for L, x in v.get("layers", {}).items():
            rec = x.get("du_unit", {}).get("mean")
            if isinstance(rec, dict) and isinstance(rec.get("rho"), list):
                a = np.asarray(rec["rho"], float)
                if len(a) == 96 and np.isfinite(a).all():
                    rho[(nm, int(L))] = a
    print(f"[стор] записей ρ_Δ с K=96: {len(rho)}")

    # ---------- A. профиль косинуса уровней + пол ----------
    docs = {}
    z = np.load(GEN, allow_pickle=True)
    names = sorted({k.rsplit("_tok", 1)[0] for k in z.files if k.endswith("_tok")})
    for nm in names:
        docs[nm] = {"tok": np.asarray(z[f"{nm}_tok"]),
                    "U": {L: unit_rows(z[f"{nm}_L{L}_u"]) for L in LAYERS if f"{nm}_L{L}_u" in z.files}}
    zo = np.load(OWN, allow_pickle=True)
    for i in range(16):
        nm = f"own_w{i}"
        if f"{nm}_tok" not in zo.files:
            continue
        docs[nm] = {"tok": np.asarray(zo[f"{nm}_tok"]),
                    "U": {L: unit_rows(zo[f"{nm}_L{L}"]) for L in LAYERS if f"{nm}_L{L}" in zo.files}}
    print(f"[npz] доков с токенами и u: {len(docs)}")

    print("\n=== A. косинус уровней по лагам (среднее по докам) и «пол» ===")
    print("слой  cos1   cos2   cos4   cos8  cos16  cos32 | пол(случайные пары внутри дока)")
    floor_all = {}
    prof_all = {}
    for L in LAYERS:
        P, F = [], []
        for nm, dd in docs.items():
            U = dd["U"].get(L)
            if U is None or len(U) < 60:
                continue
            c = cos_profile(U, 32)
            P.append(c)
            rng = np.random.default_rng(1000 * L + len(P))   # детерминированно (hash() зависел бы от PYTHONHASHSEED)
            i = rng.integers(0, len(U), 2000)
            j = rng.integers(0, len(U), 2000)
            F.append(float((U[i] * U[j]).sum(axis=1).mean()))
        P = np.array(P)
        prof_all[L] = np.nanmean(P, axis=0)
        floor_all[L] = float(np.mean(F))
        m = prof_all[L]
        print(f"  {L:2d}  {m[0]:+.3f} {m[1]:+.3f} {m[3]:+.3f} {m[7]:+.3f} {m[15]:+.3f} {m[31]:+.3f} | "
              f"{floor_all[L]:+.3f}  (n={len(P)})")

    # ---------- B. повторы в токенах vs спайк ρ_Δ ----------
    print("\n=== B. период повтора в токенах vs спайк в ρ_Δ ===")
    rows = []
    for nm, dd in docs.items():
        tok = dd["tok"]
        if len(tok) < 100:
            continue
        T = len(tok)
        rep = np.array([float((tok[:T - li] == tok[li:]).mean()) for li in range(1, 97)])
        a_rep = int(np.argmax(rep)) + 1
        spikes = [int(np.argmax(np.abs(rho[(nm, L)]))) + 1 for L in LAYERS if (nm, L) in rho]
        if not spikes or nm not in per:
            continue
        L0 = next(L for L in LAYERS if (nm, L) in rho)
        rows.append((nm, a_rep, float(rep[a_rep - 1]), spikes[0], float(np.abs(rho[(nm, L0)]).max()),
                     bool(per[nm].get("loopy_ladder"))))
    rows.sort(key=lambda r: -r[2])
    print(f"{'док':12s} {'лаг_повтора':>11s} {'доля':>6s} {'спайк_L1':>8s} {'max|ρ|':>7s} loopy")
    for r in rows[:10]:
        print(f"{r[0]:12s} {r[1]:11d} {r[2]:6.2f} {r[3]:8d} {r[4]:7.3f} {r[5]}")
    agree = [r for r in rows if r[1] == r[3]]
    print(f"совпадение периода повтора и спайка (L1): {len(agree)} из {len(rows)}")
    big = [r for r in rows if r[2] > 0.3]
    print(f"доков с долей повтора >0.3: {len(big)}; из них loopy: {sum(r[5] for r in big)}")

    # ---------- C. эмбеддинги соседних токенов ----------
    print("\n=== C. косинус эмбеддингов соседних токенов vs скрытых состояний ===")
    if os.path.exists(EMB):
        W = np.load(EMB)
        rng = np.random.default_rng(1)
        i = rng.integers(0, len(W), 4000)
        j = rng.integers(0, len(W), 4000)
        print(f"  фон: случайные пары словаря cos = {(W[i]*W[j]).sum(1).mean():+.3f}")
        e1, h1 = [], []
        for nm, dd in docs.items():
            tok = dd["tok"]
            if len(tok) < 100:
                continue
            idx = np.clip(tok, 0, len(W) - 1)
            e1.append(float((W[idx[:-1]] * W[idx[1:]]).sum(axis=1).mean()))
            U = dd["U"].get(11)
            if U is not None:
                h1.append(float((U[:-1] * U[1:]).sum(axis=1).mean()))
        e1 = np.array(e1)
        print(f"  эмбеддинги соседних токенов: среднее {e1.mean():+.3f}  медиана {np.median(e1):+.3f} "
              f"IQR [{np.percentile(e1,25):+.3f},{np.percentile(e1,75):+.3f}] n={len(e1)}")
        print(f"  скрытые L11 соседние:      среднее {np.mean(h1):+.3f} медиана {np.median(h1):+.3f} n={len(h1)}")

    # ---------- D. паритет в сыром пересчёте ----------
    print("\n=== D. паритет (период 2) в сыром пересчёте: Δu из npz, линейный ACF ===")
    for L in LAYERS:
        Ms = []
        for nm, dd in docs.items():
            U = dd["U"].get(L)
            if U is None or len(U) < 100:
                continue
            D = np.diff(U, axis=0)                       # Δu
            c0 = float((D * D).sum())
            c = np.array([float((D[:len(D) - li] * D[li:]).sum()) for li in range(1, 97)])
            Ms.append(c / c0)
        M = np.array(Ms)
        m = M.mean(0)
        even = m[5::2].mean()                            # лаги 6,8,... (индексы 5,7,..)
        odd = m[6::2].mean()
        print(f"  L{L:2d}: ρ1={m[0]:+.3f} лаг2={m[1]:+.3f} | средн по чётным лагам {even:+.4f} "
              f"по нечётным {odd:+.4f} → размах паритета {even-odd:+.4f} (n={len(M)})")


if __name__ == "__main__":
    main()
