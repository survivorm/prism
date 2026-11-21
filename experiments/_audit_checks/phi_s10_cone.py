"""S10: какие направления несут вязкость — конус (среднее направление) или остаток?  Стадия ~20 мин.

T29 (low-rank: снятие топ-32 PC роняет φ до пола) + T4/T5 (анизотропный конус) вместе указывают:
главные PC = конус (доминирующее среднее направление). Проверим решительно:

  1) H = mid-слой состояния на документах [T, D]
  2) среднее направление m = mean(H) (unit)
  3) top-PC v1 (первый правый сингулярный вектор центрированного H)
  4) alignment = cos(m, v1); cone = mean_t cos(H_t, m) (открытие конуса)
  5) var_top_pc = доля дисперсии в v1
  6) phi_base = phi(H)
  7) phi_decone = phi(H - (H·m)m)  -- выкинули ТОЛЬКО среднее направление (конус)
  8) phi_decone32 = phi после снятия топ-32 PC (контроль, как в S3)

Если phi_decone >> падает к полу -> вязкость НЕСТСЯ конусом (T4/T5/T29 объединены в механизм).
Если phi_decone ~ phi_base -> вязкость в остаточных направлениях, не в конусе.

Артефакт: results/theory_phi/s10.json, маркер S10_DONE.
"""
STAGE = "s10"
MARKER = "S10_DONE"
MODELS = [
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
    ("gpt2-124M", "gpt2"),
    ("pythia-410m", "EleutherAI/pythia-410m"),
    ("opt-125m", "facebook/opt-125m"),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
]


def cone_analysis(H):
    """H: [T, D]. Возвращает dict с конус-метриками и phi с/без конуса."""
    import numpy as np
    H = np.asarray(H, dtype=np.float64)
    phi_base = phi_of_hidden(H)["phi"]
    m = H.mean(axis=0)
    mn = np.linalg.norm(m)
    if mn < 1e-12:
        return {"phi_base": phi_base, "phi_decone": None, "alignment": None,
                "cone": None, "var_top_pc": None, "mean_norm_share": None}
    m = m / mn
    # top-PC (правый сингулярный вектор центрированного H)
    Xc = H - H.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    v1 = Vt[0]
    alignment = float(np.dot(m, v1))
    cone = float(np.mean(np.einsum("td,d->t", H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12), m)))
    var_top_pc = float(S[0] ** 2 / (S ** 2).sum())
    mean_norm_share = float(mn / np.maximum(np.mean(np.linalg.norm(H, axis=1)), 1e-12))
    # выкинуть только среднее направление (конус)
    H_decone = H - np.einsum("td,d->td", H, m)
    phi_decone = phi_of_hidden(H_decone)["phi"]
    # контроль: снять топ-32 PC (как S3)
    k = 32
    V32 = Vt[:k]
    H_de32 = (Xc - (Xc @ V32.T) @ V32) + H.mean(axis=0, keepdims=True)
    phi_de32 = phi_of_hidden(H_de32)["phi"]
    return {"phi_base": phi_base, "phi_decone": phi_decone, "phi_de32": phi_de32,
            "alignment": alignment, "cone": cone, "var_top_pc": var_top_pc,
            "mean_norm_share": mean_norm_share}


def measure(name, path, dev):
    model, tok = load_model(path)
    n_layers = len(blocks_of(model))
    mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
    out = {"n_layers": n_layers, "mid_layer": mid, "docs": {}}
    acc = {}
    for dname, text in TEXTS.items():
        ids = tokens_of(tok, text, MAXLEN)
        try:
            _, H = capture_streams(model, ids, dev)
            r = cone_analysis(H[mid])
            out["docs"][dname] = r
            for kk, vv in r.items():
                acc.setdefault(kk, []).append(vv)
        except Exception as e:
            out["docs"][dname] = {"err": f"{type(e).__name__}: {e}"}
    out["med"] = {k: med(v) for k, v in acc.items()}
    free(model)
    return out


def stage_has_data(out):
    for m in (out.get("models") or {}).values():
        if any_num(m.get("med")):
            return True
    return False


def main(stage):
    for name, path in apply_model_override(MODELS):
        if stage.left() < 300:
            stage.skip(f"перед {name}")
            return
        try:
            print(f"\n### {name} осталось {stage.left()/60:.0f} мин", flush=True)
            r = measure(name, path, stage.dev)
            stage.out["models"][name] = r
            md = r.get("med", {})
            def _f(x):
                return f"{x:.3f}" if isinstance(x, (int, float)) else "None"
            print(f"  phi_base={_f(md.get('phi_base'))} phi_decone={_f(md.get('phi_decone'))} "
                  f"phi_de32={_f(md.get('phi_de32'))} align(m,v1)={_f(md.get('alignment'))} "
                  f"cone={_f(md.get('cone'))} var_top_pc={_f(md.get('var_top_pc'))} "
                  f"mean_share={_f(md.get('mean_norm_share'))}", flush=True)
        except Exception as e:
            stage.err(name, e)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S10", default_budget=2400)
run_stage(stage, main)
