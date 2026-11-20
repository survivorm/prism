"""S2: откуда берётся гладкость — окно внимания или позиция.  Стадия ~80 мин.

Две независимые управляемые ручки на ОДНИХ весах:
  1) span — скользящее окно внимания (∞, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1).
     Если гладкость создаётся дальним смешиванием, phi обязана рухнуть при span -> 1..8.
     Если она от локальных биграмм — устойчива до span 8-16.
  2) позиция — position_ids ∈ {arange, нули, реверс, случайная перестановка, +1000}.
     Нули выключают RoPE/абсолютные позиции; если выживший после shuffle phi держится
     на позиции, а не на содержании, именно ВАРИАНТ «нули» его убьёт.
Матрица: 2 (текст / перемешанный) × 11 span + 2 × 5 поз = 32 прогона на доку; 5 моделей × 8 доков.

Артефакт: results/theory_phi/s2.json, маркер S2_DONE.
"""
STAGE = "s2"
MARKER = "S2_DONE"
MODELS = [
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
    ("gpt2-124M", "gpt2"),
    ("pythia-410m", "EleutherAI/pythia-410m"),
    ("opt-125m", "facebook/opt-125m"),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
]
SPANS = [None, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]
POS_MODES = ["arange", "zeros", "reverse", "random", "offset1000"]


def variants(ids, seed):
    rng = np.random.default_rng(seed)
    sh = np.concatenate([[ids[0]], rng.permutation(np.array(ids[1:-1])), [ids[-1]]])
    return {"text": np.asarray(ids), "shuf": sh}


def pos_of(mode, T, seed):
    if mode == "arange":
        return torch.arange(T)
    if mode == "zeros":
        return torch.zeros(T, dtype=torch.long)
    if mode == "reverse":
        return torch.arange(T - 1, -1, -1)
    if mode == "offset1000":
        return torch.arange(T) + 1000
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.permutation(T))


def measure(name, path, dev):
    model, tok = load_model(path)
    n_layers = len(blocks_of(model))
    mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
    out = {"n_layers": n_layers, "mid_layer": mid,
           "span": {str(s): {} for s in SPANS}, "pos": {m: {} for m in POS_MODES}, "docs": {}}
    mdt = model_dtype(model)
    for dname, text in TEXTS.items():
        ids = tokens_of(tok, text, MAXLEN)
        T = len(ids)
        rec = {"n_tokens": int(T), "span": {}, "pos": {}}
        for vname, vids in variants(ids, SEED + abs(hash(dname)) % 997).items():
            for span in SPANS:
                try:
                    H, _ = hidden_ctl(model, vids, None, window_mask(T, span, mdt), dev)
                    rec["span"].setdefault(vname, {})[str(span)] = phi_of_hidden(H[mid])["phi"]
                except Exception as e:
                    rec["span"].setdefault(vname, {})[str(span)] = None
                    rec.setdefault("err", {})[f"span{span}_{vname}"] = f"{type(e).__name__}"
            if vname != "text":
                continue  # позиционные ручки гоняем на исходном тексте (и на shuffle — отдельным блоком)
            for mode in POS_MODES:
                try:
                    p = pos_of(mode, T, SEED + 3)
                    H, _ = hidden_ctl(model, vids, p, None, dev)
                    rec["pos"][mode] = phi_of_hidden(H[mid])["phi"]
                except Exception as e:
                    rec["pos"][mode] = None
                    rec.setdefault("err", {})[f"pos{mode}"] = f"{type(e).__name__}"
        # позиции на перемешанном тексте: отдельный срез (главный тест «выжившего» phi)
        sh = variants(ids, SEED + abs(hash(dname)) % 997)["shuf"]
        for mode in POS_MODES:
            try:
                H, _ = hidden_ctl(model, sh, pos_of(mode, T, SEED + 5), None, dev)
                rec.setdefault("pos_on_shuf", {})[mode] = phi_of_hidden(H[mid])["phi"]
            except Exception:
                rec.setdefault("pos_on_shuf", {})[mode] = None
        out["docs"][dname] = rec
        print(f"    {dname}: span∞ text={rec['span']['text'].get('None')} "
              f"span8={rec['span']['text'].get('8')} pos_zeros={rec['pos'].get('zeros')}", flush=True)
    for s in SPANS:
        for vname in ("text", "shuf"):
            out["span"][str(s)][vname] = med([d["span"][vname].get(str(s)) for d in out["docs"].values()])
    for mode in POS_MODES:
        out["pos"][mode] = med([d["pos"].get(mode) for d in out["docs"].values()])
        out["pos"].setdefault("_on_shuf", {})[mode] = med(
            [d.get("pos_on_shuf", {}).get(mode) for d in out["docs"].values()])
    free(model)
    return out


def stage_has_data(out):
    """Успех S2: хотя бы одна ячейка сетки span/pos содержит число."""
    for m in (out.get("models") or {}).values():
        if any_num(m.get("span")) or any_num(m.get("pos")):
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
            print("  span:", " ".join(f"{k}:{(v['text'] or float('nan')):.3f}" for k, v in r["span"].items()),
                  flush=True)
            print("  pos :", " ".join(f"{k}:{(v or float('nan')):.3f}" for k, v in r["pos"].items()
                                       if k != "_on_shuf"), flush=True)
        except Exception as e:
            stage.err(name, e)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S2", default_budget=5400)
run_stage(stage, main)
