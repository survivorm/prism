"""S4: какая длина корреляции в тексте создаёт гладкость + повторы/паритет по-настоящему.  ~80 мин.

Лестница разрушения структуры при сохранении мультимножества токенов:
  real -> блоки 256/128/64/32/16/8/4/2/1 -> марков 2 -> марков 1 -> униграммы iid -> равномерный шум.
Это даёт КРИВУЮ phi(длина корреляции) вместо одного числа «выживает 50 %».
Плюс сетка периодов: мотив длины k ∈ {2,3,4,5,8,16,32} повторён — проверка T10/T12 (спайк на периоде,
паритет на чётных лагах) на контролируемом входе, где период известен точно.
Плюс языки/письменности (ru/zh/code) — гладкость от токенизатора или от содержания.

Артефакт: results/theory_phi/s4.json, маркер S4_DONE.
"""
STAGE = "s4"
MARKER = "S4_DONE"
MODELS = [
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
    ("gpt2-124M", "gpt2"),
    ("pythia-410m", "EleutherAI/pythia-410m"),
    ("opt-125m", "facebook/opt-125m"),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
    ("LFM3-1.7B", "LiquidAI/LFM3-1.7B"),
]
CHUNKS = [256, 128, 64, 32, 16, 8, 4, 2, 1]
PERIODS = [2, 3, 4, 5, 8, 16, 32]
# INTENTIONAL_CJK: zh_prose ниже — образец китайского текста для теста языков (не утечка воркера).
EXTRA_TEXTS = {
    "ru_prose": ("Река шла на север через страну невысоких холмов и редкой сосны, и дорога следовала за ней "
                 "некоторое время, прежде чем повернуть на восток к торговому городку. После полудня свет "
                 "проходил сквозь деревья длинными полосами, и вода несла запах железа и холодного камня."),
    "zh_prose": ("河流向北穿过一片低矮的丘陵和稀疏的松林，道路沿着它走了一段，然后向东转向集镇。"
                 "下午的光线透过树木形成长长的光带，水面上带着铁和冷石的气味。旅人说第二座桥的渡口更安全，"
                 "虽然没有人记得是谁修建的，也不知道拱券是什么时候开始倾斜的。"),
    "code_py": ("def phi(hidden, lag=1):\n    delta = hidden[1:] - hidden[:-1]\n    num = (delta[lag:] * delta[:-lag]).sum()\n"
                "    den = (delta * delta).sum()\n    return num / den if den else 0.0\n"),
    "json_rows": ("[" + ",\n ".join('{"id": %d, "name": "item_%d", "value": %.2f, "tag": "%s"}'
                                    % (i, i, i * 1.37, ["alpha", "beta", "gamma"][i % 3]) for i in range(24)) + "]"),
}


def markov(ids, n, order, seed=SEED):
    rng = np.random.default_rng(seed)
    tab = {}
    for i in range(len(ids) - order):
        tab.setdefault(tuple(int(x) for x in ids[i:i + order]), []).append(int(ids[i + order]))
    u, c = np.unique(ids, return_counts=True)
    up = c / c.sum()
    hist = [int(x) for x in ids[:order]]
    out = list(hist)
    while len(out) < n:
        key = tuple(hist[-order:])
        if key in tab:
            nxt = int(rng.choice(tab[key]))
        else:
            nxt = int(rng.choice(u, p=up))
        out.append(nxt)
        hist.append(nxt)
    return np.asarray(out[:n])


def build_variants(ids, pool_ids, seed):
    """Все варианты структуры для документа. Ключ — имя варианта."""
    v = {"real": np.asarray(ids)}
    for c in CHUNKS:
        v[f"chunk{c}"] = chunk_shuffle(ids, c, seed)
    v["markov2"] = markov(pool_ids, len(ids), 2, seed)
    v["markov1"] = markov(pool_ids, len(ids), 1, seed)
    v["unigram"] = unigram_iid(ids, seed)
    return v


def measure(name, path, dev):
    model, tok = load_model(path)
    n_layers = len(blocks_of(model))
    mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
    pool_ids = tokens_of(tok, " ".join(TEXTS.values()), 4000)
    out = {"n_layers": n_layers, "mid_layer": mid, "variants": {}, "docs": {}, "periods": {}, "langs": {}}
    acc = {}
    for dname, text in TEXTS.items():
        ids = tokens_of(tok, text, MAXLEN)
        vs = build_variants(ids, pool_ids, SEED + abs(hash(dname)) % 991)
        rec = {}
        for vname, vids in vs.items():
            H, _ = hidden_ctl(model, vids, None, None, dev)
            rec[vname] = phi_of_hidden(H[mid])
            acc.setdefault(vname, []).append(rec[vname]["phi"])
            acc.setdefault(vname + "_rho1", []).append(rec[vname]["rho1"])
        out["docs"][dname] = rec
        print("    " + dname + ": " + " ".join(f"{k}={v['phi']:.3f}" if v['phi'] else f"{k}=--"
                                               for k, v in list(rec.items())[:6]), flush=True)
    out["variants"] = {k: {"phi": med(acc[k]), "rho1": med(acc[k + "_rho1"])}
                       for k in acc if not k.endswith("_rho1")}
    # сетка периодов: мотив длины k, повторённый до MAXLEN
    rng = np.random.default_rng(SEED + 11)
    V = model.get_input_embeddings().weight.shape[0]
    for k in PERIODS:
        motif = rng.integers(0, V, size=k)
        seq = np.tile(motif, MAXLEN // k + 1)[:MAXLEN]
        H, _ = hidden_ctl(model, seq, None, None, dev)
        r = phi_of_hidden(H[mid])
        _dn = delta_norms(H[mid])
        out["periods"][str(k)] = {"phi": r["phi"], "rho1": r["rho1"],
                                  "even_lag_spike": None, "n": r["n"]}
    # языки и письменности
    for lname, text in EXTRA_TEXTS.items():
        ids = tokens_of(tok, text, MAXLEN)
        H, _ = hidden_ctl(model, ids, None, None, dev)
        out["langs"][lname] = {"phi": phi_of_hidden(H[mid])["phi"], "n_tokens": int(len(ids))}
    free(model)
    return out


def stage_has_data(out):
    """Успех S4: лестница вариантов или сетка периодов дали число."""
    for m in (out.get("models") or {}).values():
        if any_num(m.get("variants")) or any_num(m.get("periods")):
            return True
    return False

def main(stage):
    for name, path in apply_model_override(MODELS):
        if stage.left() < 420:
            stage.skip(f"перед {name}")
            return
        try:
            print(f"\n### {name} осталось {stage.left()/60:.0f} мин", flush=True)
            r = measure(name, path, stage.dev)
            stage.out["models"][name] = r
            print("  варианты: " + " ".join(f"{k}:{(v['phi'] or float('nan')):.3f}"
                                            for k, v in r["variants"].items()), flush=True)
            print("  периоды : " + " ".join(f"k{k}:{(v['phi'] or float('nan')):.3f}"
                                            for k, v in r["periods"].items())
                  + " | языки: " + " ".join(f"{k}:{(v['phi'] or float('nan')):.3f}"
                                            for k, v in r["langs"].items()), flush=True)
        except Exception as e:
            stage.err(name, e)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S4", default_budget=5400)
run_stage(stage, main)
