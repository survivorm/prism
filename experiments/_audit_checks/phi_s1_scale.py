"""S1: масштаб, семейство, dtype.  Стадия ~90 мин.

Вопрос: phi — константа архитектурного класса (T24) или функция размера/данных?
Внутри одного семейства (pythia: одинаковые данные, порядок, токенизатор) 70m -> 6.9b;
кросс-семейно 20+ моделей; плюс pythia-deduped (те же размеры, дедуплицированные данные) —
это отделяет «размер» от «данных».  Плюс dtype (bf16 vs fp32 на малых): не численная ли это пыль.

Артефакт: results/theory_phi/s1.json, маркер S1_DONE.
"""
STAGE = "s1"
MARKER = "S1_DONE"

MODELS = [
    # (имя, путь, семейство, взято_ли_dtype_тестом)
    ("pythia-70m", "EleutherAI/pythia-70m", "pythia", True),
    ("pythia-160m", "EleutherAI/pythia-160m", "pythia", True),
    ("pythia-410m", "EleutherAI/pythia-410m", "pythia", True),
    ("pythia-1b", "EleutherAI/pythia-1b", "pythia", False),
    ("pythia-1.4b", "EleutherAI/pythia-1.4b", "pythia", False),
    ("pythia-2.8b", "EleutherAI/pythia-2.8b", "pythia", False),
    ("pythia-6.9b", "EleutherAI/pythia-6.9b", "pythia", False),
    ("pythia-dedup-160m", "EleutherAI/pythia-160m-deduped", "pythia-dedup", False),
    ("pythia-dedup-410m", "EleutherAI/pythia-410m-deduped", "pythia-dedup", False),
    ("pythia-dedup-1b", "EleutherAI/pythia-1b-deduped", "pythia-dedup", False),
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B", "qwen", True),
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B", "qwen", False),
    ("qwen2.5-3b", "Qwen/Qwen2.5-3B", "qwen", False),
    ("smollm2-135m", "HuggingFaceTB/SmolLM2-135M", "smollm", True),
    ("smollm2-360m", "HuggingFaceTB/SmolLM2-360M", "smollm", False),
    ("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B", "smollm", False),
    ("opt-125m", "facebook/opt-125m", "opt", True),
    ("opt-350m", "facebook/opt-350m", "opt", False),
    ("opt-1.3b", "facebook/opt-1.3b", "opt", False),
    ("opt-2.7b", "facebook/opt-2.7b", "opt", False),
    ("gpt2", "gpt2", "gpt2", False),
    ("gpt2-medium", "gpt2-medium", "gpt2", False),
    ("gpt2-large", "gpt2-large", "gpt2", False),
    ("gpt2-xl", "gpt2-xl", "gpt2", False),
    ("lfm3-1.7b", "LiquidAI/LFM3-1.7B", "lfm", False),
    ("gpt-neo-125m", "EleutherAI/gpt-neo-125M", "neox", False),
    ("pythia-410m-instr", "EleutherAI/pythia-410m", "pythia", False),  # тот же вес: контроль «имя не важно»
]
MARKERS_PER_MODEL = [("ultraearly", 0.10), ("early", 0.30), ("mid", 0.50), ("late", 0.70), ("last", 0.90)]


def measured(n_layers):
    return sorted({max(1, min(n_layers - 1, int(round(f * n_layers)))) for _, f in MARKERS_PER_MODEL})


def measure(name, path, fam, dtype_name, dev):
    dt = None
    if dtype_name == "fp32":
        dt = torch.float32
    model, tok = load_model(path, dtype=dt)
    n_layers = len(blocks_of(model))
    L = measured(n_layers)
    mid = L[len(L) // 2]
    norm_name, norm = find_final_norm(model)
    Wu = unembed_weight(model)
    docs = {}
    for dname, text in TEXTS.items():
        ids = tokens_of(tok, text, MAXLEN)
        H, o = hidden_with_pos(model, ids, None, dev)
        rec = {"n_tokens": int(len(ids)), "layers": {}}
        for li in L:
            rec["layers"][str(li)] = phi_of_hidden(H[li])
        # shuffle-phi — вне try: не зависит от lens (детерминированный seed: crc32, не hash())
        import zlib
        rng = np.random.default_rng(SEED + zlib.crc32(dname.encode()) % 1000)
        sh = np.concatenate([[ids[0]], rng.permutation(np.array(ids[1:-1])), [ids[-1]]])
        Hs, _ = hidden_with_pos(model, sh, None, dev)
        rec["shuf_mid_phi"] = phi_of_hidden(Hs[mid])["phi"]
        # per-token: ‖Δu‖ против CE токена t+1 + контроль-рассинхрон (приращения из shuffle).
        # Гвард: у opt-350m+ lm_head живёт в сжатом пространстве (512 vs 1024) —
        # mid-слойный lens невозможен, метрика честно пропускается.
        try:
            if Wu is None or Wu.shape[1] != H[mid].shape[-1]:
                raise RuntimeError(f"lens space mismatch: lm_head {None if Wu is None else tuple(Wu.shape)} vs residual {H[mid].shape[-1]}")
            ce, _ent = lens_layer(H[mid], norm, Wu, ids, dev)
            ce = np.asarray(ce, dtype=float)
            dn = delta_norms(H[mid])
            n = min(len(dn), len(ce) - 1)
            rec["tok"] = {"matched": corr_small(dn[:n], ce[1:n + 1])[0], "n_tok": int(n)}
            rec["tok"]["mismatch"] = corr_small(delta_norms(Hs[mid])[:n], ce[1:n + 1])[0]
        except Exception as e:
            rec["tok_error"] = f"{type(e).__name__}: {e}"
        docs[dname] = rec
    rng = np.random.default_rng(SEED + 7)
    rnd = rng.integers(0, model.get_input_embeddings().weight.shape[0], size=MAXLEN)
    Hr, _ = hidden_with_pos(model, rnd, None, dev)
    res = {
        "family": fam, "dtype": dtype_name, "n_layers": n_layers, "measured_layers": L, "mid_layer": mid,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "emb_spectrum": emb_spectrum(model), "emb_floor": emb_floor(model),
        "phi_mid": med([d["layers"][str(mid)]["phi"] for d in docs.values()]),
        "shuf_mid": med([d.get("shuf_mid_phi") for d in docs.values()]),
        "rand_mid": phi_of_hidden(Hr[mid])["phi"],
        "tok_matched": med([d.get("tok", {}).get("matched") for d in docs.values()]),
        "tok_mismatch": med([d.get("tok", {}).get("mismatch") for d in docs.values()]),
        "profile": {str(li): med([d["layers"][str(li)]["phi"] for d in docs.values()]) for li in L},
        "docs": docs,
    }
    free(model)
    return res


def stage_has_data(out):
    """Успех S1: хотя бы одна модель дала phi_mid (остальное — провенанс/эмбеддинги)."""
    return any((m.get("phi_mid") is not None) for m in (out.get("models") or {}).values())

def main(stage):
    models = apply_model_override(MODELS)
    for name, path, fam, dtype_test in models:
        for dtype_name in (["bf16", "fp32"] if dtype_test else ["bf16"]):
            key = f"{name}@{dtype_name}"
            if stage.left() < 240:
                stage.skip(f"перед {key}")
                return
            try:
                print(f"\n### {key} ({path}) осталось {stage.left()/60:.0f} мин", flush=True)
                r = measure(name, path, fam, dtype_name, stage.dev)
                stage.out["models"][key] = r
                def _f(x, spec=":.3f"):
                    return format(x, spec) if isinstance(x, (int, float)) else "None"
                print(f"  params={r['n_params']/1e6:.1f}M L={r['n_layers']} phi_mid={_f(r['phi_mid'])} "
                      f"shuf={_f(r['shuf_mid'])} rand={_f(r['rand_mid'])} "
                      f"tok={_f(r['tok_matched'], '+.2f')}/{_f(r['tok_mismatch'], '+.2f')}", flush=True)
            except Exception as e:
                stage.err(key, e)


def report(stage):
    print("\n=== S1: phi по масштабу (bf16, медиана доков, средний слой)", flush=True)
    rows = [(r["n_params"] / 1e6, r["phi_mid"], k) for k, r in stage.out["models"].items()
            if r.get("dtype") == "bf16" and r.get("phi_mid")]
    for p, ph, k in sorted(rows):
        print(f"  {k:20s} {p:8.1f}M  phi={ph:.3f}", flush=True)
    if len(rows) >= 4:
        import numpy as np
        lp = np.log10([r[0] for r in rows])
        ph = [r[1] for r in rows]
        print(f"  corr(log params, phi) = {np.corrcoef(lp, ph)[0,1]:+.2f}  (n={len(rows)})", flush=True)
    pairs = {}
    for k, r in stage.out["models"].items():
        base, _, dt = k.partition("@")
        pairs.setdefault(base, {})[dt] = r.get("phi_mid")
    for b, d in pairs.items():
        if len(d) == 2 and None not in d.values():
            print(f"  dtype {b:20s} bf16 {d['bf16']:.4f} fp32 {d['fp32']:.4f} "
                  f"Δ={d['fp32']-d['bf16']:+.4f}", flush=True)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S1", default_budget=6600)
run_stage(stage, main)
