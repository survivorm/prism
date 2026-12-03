"""S5: документная статистика с n=96 вместо n=8.  Стадия ~120 мин.

Все выводы «на уровне документа» в §7-§8 упирались в n=8 (критическое |r| = 0.71). Здесь тот же
набор величин считается на 96 документах реального корпуса (wikitext-2 -> Gutenberg -> встроенные 8,
источник пишется в артефакт), и по ним считаются:
  * phi(L) на 5 глубинах + средний слой;
  * CE и энтропия logit-lens на среднем слое (T14/T19 в честной форме);
  * доля повторов на лагах 1..8, паритет, длина документа (T10/T12/T13);
  * cos соседних эмбеддингов и анизотропия (T6/T23).
Критическое |r| при n=96 равно 0.20, поэтому знак и величина становятся различимы.

Артефакт: results/theory_phi/s5.json, маркер S5_DONE.
"""
STAGE = "s5"
MARKER = "S5_DONE"
MODELS = [
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B"),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
    ("LFM3-1.7B", "LiquidAI/LFM3-1.7B"),
    ("pythia-410m", "EleutherAI/pythia-410m"),
    ("pythia-1.4b", "EleutherAI/pythia-1.4b"),
    ("gpt2-124M", "gpt2"),
    ("opt-125m", "facebook/opt-125m"),
    ("gpt-neo-125M", "EleutherAI/gpt-neo-125M"),
]
MARKERS_PER_MODEL = [("ultraearly", 0.10), ("early", 0.30), ("mid", 0.50), ("late", 0.70), ("last", 0.90)]
N_DOCS = int(os.environ.get("PHI_N_DOCS", "96"))


def doc_features(ids):
    """Дешёвые признаки документа, которые в §6-§7 считались глазами/по 8 докам."""
    a = np.asarray(ids)
    rep = {}
    for lag in range(1, 9):
        if len(a) > lag:
            rep[f"lag{lag}"] = float((a[lag:] == a[:-lag]).mean())
    # паритет: доля повторов на чётных лагах минус на нечётных (T12)
    even = np.mean([rep[f"lag{li}"] for li in (2, 4, 6, 8) if f"lag{li}" in rep]) if rep else 0.0
    odd = np.mean([rep[f"lag{li}"] for li in (1, 3, 5, 7) if f"lag{li}" in rep]) if rep else 0.0
    return {"n_tokens": int(len(a)), "repeats": rep, "parity": float(even - odd),
            "uniq_frac": float(len(np.unique(a)) / max(1, len(a)))}


def measure(name, path, docs, dev):
    model, tok = load_model(path)
    n_layers = len(blocks_of(model))
    L = sorted({max(1, min(n_layers - 1, int(round(f * n_layers)))) for _, f in MARKERS_PER_MODEL})
    mid = L[len(L) // 2]
    norm_name, norm = find_final_norm(model)
    Wu = unembed_weight(model)
    rows = {}
    for dname, text in docs:
        try:
            ids = tokens_of(tok, text, MAXLEN)
            if len(ids) < 40:
                continue
            H, _ = hidden_ctl(model, ids, None, None, dev)
            r = doc_features(ids)
            r["phi"] = {str(li): phi_of_hidden(H[li])["phi"] for li in L}
            r["phi_mid"] = r["phi"][str(mid)]
            if r["phi_mid"] is not None:
                r["rho1"] = phi_of_hidden(H[mid])["rho1"]
            try:
                ce, ent = lens_layer(H[mid], norm, Wu, ids, dev)
                r["ce_mid"] = float(np.nanmean(ce))
                r["ent_mid"] = float(np.nanmean(ent))
            except Exception as e:
                r["lens_err"] = f"{type(e).__name__}"
            try:
                r["emb_cos_adj"] = emb_cos_adjacent(model, ids)
            except Exception:
                r["emb_cos_adj"] = None
            rows[dname] = r
        except Exception as e:
            rows[dname] = {"error": f"{type(e).__name__}: {e}"}
        if len(rows) % 16 == 0:
            print(f"    {len(rows)}/{len(docs)} доков", flush=True)
    # док-уровневые корреляции: n = число доков (критическое |r| при 96 = 0.20)
    def col(k):
        return [r.get(k) for r in rows.values()]
    ph = col("phi_mid")
    def cc(k):
        xs = [(p, x) for p, x in zip(ph, col(k)) if p is not None and x is not None]
        if len(xs) < 8:
            return None
        return {"r": corr_small([p for p, _ in xs], [x for _, x in xs])[0], "n": len(xs)}
    corrs = {
        "phi~ce": cc("ce_mid"), "phi~ent": cc("ent_mid"), "phi~len": cc("n_tokens"),
        "phi~parity": cc("parity"), "phi~uniq": cc("uniq_frac"),
        "phi~emb_cos": cc("emb_cos_adj"),
    }
    for lag in range(1, 9):
        corrs[f"phi~rep{lag}"] = None  # заполняется ниже по словарю повторов
    rep_rows = [(p, r.get("repeats", {})) for p, r in zip(ph, rows.values()) if p is not None]
    for lag in range(1, 9):
        xs = [(p, rr[f"lag{lag}"]) for p, rr in rep_rows if f"lag{lag}" in rr]
        if len(xs) >= 8:
            corrs[f"phi~rep{lag}"] = {"r": corr_small([a for a, _ in xs], [b for _, b in xs])[0], "n": len(xs)}
    out = {"n_layers": n_layers, "measured_layers": L, "mid_layer": mid, "n_docs": len(rows),
           "emb_spectrum": emb_spectrum(model), "emb_floor": emb_floor(model),
           "phi_mid_all": med(ph), "corrs": corrs, "docs": rows,
           "crit_r": float(1.96 / np.sqrt(max(1, len(rows) - 2)))}
    free(model)
    return out


def stage_has_data(out):
    """Успех S5: хотя бы одна модель дала phi_mid_all (корпусная статистика)."""
    return any((m.get("phi_mid_all") is not None) for m in (out.get("models") or {}).values())

def main(stage):
    docs, src = corpus_docs(N_DOCS)
    stage.out["corpus"] = {"source": src, "n_docs": len(docs), "requested": N_DOCS}
    print(f"корпус: {src}, {len(docs)} доков", flush=True)
    for name, path in apply_model_override(MODELS):
        if stage.left() < 480:
            stage.skip(f"перед {name}")
            return
        try:
            print(f"\n### {name} осталось {stage.left()/60:.0f} мин", flush=True)
            r = measure(name, path, docs, stage.dev)
            stage.out["models"][name] = r
            print(f"  phi_mid={r['phi_mid_all']:.3f} (n={r['n_docs']}) crit|r|={r['crit_r']:.2f} "
                  f"phi~ce={r['corrs']['phi~ce']} phi~emb={r['corrs']['phi~emb_cos']}", flush=True)
        except Exception as e:
            stage.err(name, e)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S5", default_budget=7200)
run_stage(stage, main)
