#!/usr/bin/env python
"""Проверки 2-й серии (docs/dynamic/THEORIES_LLM2.md), только существующие артефакты + npz.

  E. φ(док) из стора vs статистика ТЕКСТА (доля повторов на лагах 2..96, доля «сосед-сосед
     тот же токен», средний косинус эмбеддингов соседей) — «φ это свойство текста?»;
  F. паритет (период 2) по докам vs доля повтора ровно на лаге 2;
  G. амплитуда спайка на «своём» периоде по слоям — растёт ли с глубиной (индукция);
  H. участие-ratio спектра (эффективная размерность) vs φ(слой);
  I. снятие top-k PC (анизотропия): меняется ли φ — конус константен (разность его снимает)
     или флуктуирует (тогда часть φ — конус, а не динамика).
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAYERS = (1, 5, 11, 17, 23)
STORE = os.path.join(ROOT, "results/AT0/store/23281c64cc418ff1.json")
GEN = "/data/prism_kernels/exp62/gen_layers_qwen.npz"
OWN = os.path.join(ROOT, "results/e64/tpu_v8/P1_own.npz")
W = "/tmp/Wn.npy"


def unit(a):
    a = np.asarray(a, dtype=np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def acf_prof(X, lmax=16, dc=True):
    U = unit(X)
    D = np.diff(U, axis=0)
    if dc:
        D = D - D.mean(axis=0, keepdims=True)
    c0 = float((D * D).sum())
    return np.array([float((D[:len(D) - li] * D[li:]).sum()) / c0 for li in range(1, lmax + 1)])


def fit_phi(rho, nl=8):
    def rd(p, li):
        return (2 * p ** li - p ** (li - 1) - p ** (li + 1)) / (2 * (1 - p))
    g = np.arange(0.005, 0.9, 0.0025)
    return float(g[int(np.argmin([((np.array([rd(p, li) for li in range(1, nl + 1)]) - rho[:nl])**2).sum()
                                  for p in g]))])


def load_docs():
    docs = {}
    z = np.load(GEN, allow_pickle=True)
    for nm in sorted({k.rsplit("_tok", 1)[0] for k in z.files if k.endswith("_tok")}):
        docs[nm] = {"tok": np.asarray(z[f"{nm}_tok"]),
                    "U": {L: np.asarray(z[f"{nm}_L{L}_u"], dtype=np.float64)
                          for L in LAYERS if f"{nm}_L{L}_u" in z.files}}
    zo = np.load(OWN, allow_pickle=True)
    for i in range(16):
        nm = f"own_w{i}"
        if f"{nm}_tok" not in zo.files:
            continue
        docs[nm] = {"tok": np.asarray(zo[f"{nm}_tok"]),
                    "U": {L: np.asarray(zo[f"{nm}_L{L}"], dtype=np.float64)
                          for L in LAYERS if f"{nm}_L{L}" in zo.files}}
    return docs


def main():
    d = json.load(open(STORE, encoding="utf-8"))
    per = d["per_doc"]
    rho = {}
    for nm, v in per.items():
        for L, x in v.get("layers", {}).items():
            r = x.get("du_unit", {}).get("mean")
            if isinstance(r, dict) and isinstance(r.get("rho"), list):
                a = np.asarray(r["rho"], float)
                if len(a) == 96 and np.isfinite(a).all():
                    rho[(nm, int(L))] = a
    docs = load_docs()
    keep = int(os.environ.get("P2_DOCS", 24))
    docs = dict(list(docs.items())[:keep])
    Emb = np.load(W) if os.path.exists(W) else None

    # ---------- E. φ(док) vs статистика текста ----------
    print("=== E. φ(док, среднее по слоям) vs статистика ТОКЕНОВ ===")
    rows = []
    for nm, dd in docs.items():
        tok = dd["tok"]
        T = len(tok)
        if T < 120:
            continue
        ph = [fit_phi(rho[(nm, L)]) for L in LAYERS if (nm, L) in rho]
        if len(ph) < 3:
            continue
        def rep(li):
            return float((tok[:T - li] == tok[li:]).mean())
        rep1 = rep(1)
        repmax = max(rep(li) for li in range(2, 97))
        ec = float((Emb[np.clip(tok[:-1], 0, len(Emb) - 1)] * Emb[np.clip(tok[1:], 0, len(Emb) - 1)]).sum(1).mean()) \
            if Emb is not None else np.nan
        rows.append((nm, float(np.mean(ph)), rep1, repmax, ec))
    R = np.array([[r[1], r[2], r[3], r[4]] for r in rows])
    n = len(R)
    print(f"n={n} доков; φ: медиана {np.median(R[:,0]):.3f}")
    for j, nmv in ((1, "доля повтора на лаге 1"), (2, "макс доля повтора лаг 2..96"), (3, "cos эмбеддингов соседей")):
        x = R[:, j]
        ok = np.isfinite(x)
        c = np.corrcoef(R[ok, 0], x[ok])[0, 1]
        print(f"  corr(φ, {nmv}) = {c:+.3f}  (n={ok.sum()})")
    # крайние группы
    hi = R[R[:, 2] > 0.5]
    lo = R[R[:, 2] < 0.1]
    print(f"  доки с повтором >50%: n={len(hi)} φ={np.median(hi[:,0]):.3f}; "
          f"<10%: n={len(lo)} φ={np.median(lo[:,0]):.3f}" if len(hi) and len(lo) else "  мало групп")

    # ---------- F. паритет по докам ----------
    print("\n=== F. паритет (период 2) в ρ_Δ по докам vs повтор текста на лаге 2 ===")
    par, rep2 = [], []
    for nm, dd in docs.items():
        tok = dd["tok"]
        T = len(tok)
        if T < 200 or (nm, 11) not in rho:
            continue
        p = rho[(nm, 11)]
        par.append(float(p[5::2].mean() - p[6::2].mean()))
        rep2.append(float((tok[:-2] == tok[2:]).mean()))
    par = np.array(par)
    rep2 = np.array(rep2)
    print(f"n={len(par)}; corr(паритет, повтор на лаге 2) = {np.corrcoef(par, rep2)[0, 1]:+.3f}")
    m = rep2 > 0.3
    if m.sum() and (~m).sum():
        print(f"  повтор>30%: n={m.sum()} паритет {par[m].mean():+.4f} | иначе n={(~m).sum()} {par[~m].mean():+.4f}")

    # ---------- G. амплитуда спайка по слоям ----------
    print("\n=== G. амплитуда |ρ| на «своём» периоде по слоям (индукция растёт с глубиной?) ===")
    sp = {L: [] for L in LAYERS}
    for nm, dd in docs.items():
        tok = dd["tok"]
        T = len(tok)
        if T < 200:
            continue
        rep = np.array([float((tok[:T - li] == tok[li:]).mean()) for li in range(1, 97)])
        l0 = int(np.argmax(rep)) + 1
        if rep[l0 - 1] < 0.5:
            continue
        for L in LAYERS:
            if (nm, L) in rho:
                sp[L].append(float(abs(rho[(nm, L)][l0 - 1])))
    for L in LAYERS:
        a = np.array(sp[L])
        print(f"  L{L:2d}: n={len(a)} медиана |ρ| на периоде {np.median(a):.3f}" if len(a) else f"  L{L}: нет")

    # ---------- H. участие-ratio vs φ ----------
    print("\n=== H. участие-ratio спектра (эффективная размерность) vs φ(слой) ===")
    for L in LAYERS:
        prs, phis = [], []
        for nm, dd in docs.items():
            U = dd["U"].get(L)
            if U is None or len(U) < 120:
                continue
            C = np.cov(U.T)
            ev = np.linalg.eigvalsh(C)[::-1]
            prs.append(float(ev.sum()**2 / (ev**2).sum()))
            if (nm, L) in rho:
                phis.append(fit_phi(rho[(nm, L)]))
        prs, phis = np.array(prs), np.array(phis)
        if len(prs) > 5:
            print(f"  L{L:2d}: participation ratio медиана {np.median(prs):.1f}; "
                  f"corr(PR, φ)={np.corrcoef(prs[:len(phis)], phis)[0, 1]:+.3f} (n={len(phis)})")

    # ---------- I. снятие top-k PC ----------
    print("\n=== I. анизотропия: φ после снятия top-k главных компонент ===")
    print("слой    raw   k=1    k=3   k=8   k=32   (медиана φ по докам)")
    for L in LAYERS:
        out = {k: [] for k in (0, 1, 3, 8, 32)}
        for nm, dd in docs.items():
            U = dd["U"].get(L)
            if U is None or len(U) < 200:
                continue
            X = U - U.mean(axis=0, keepdims=True)
            _, _, Vt = np.linalg.svd(X, full_matrices=False)
            for k in out:
                Y = X - (X @ Vt[:k].T) @ Vt[:k] if k else X
                out[k].append(fit_phi(acf_prof(Y)))
        print(f"  {L:2d}  " + "  ".join(f"{np.median(out[k]):.3f}" for k in (0, 1, 3, 8, 32))
              + f"   (n={len(out[0])})")


if __name__ == "__main__":
    main()
