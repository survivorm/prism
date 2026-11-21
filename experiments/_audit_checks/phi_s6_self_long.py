"""S6: модель читает собственный текст + длина окна.  Стадия ~70 мин.

1) СОБСТВЕННЫЙ ТЕКСТ. Вязкость мерялась на чужом (человеческом) тексте. Здесь модель генерирует
   320 токенов (greedy и T=0.9) из 4 затравок и читает себя. Если phi — свойство распределения,
   на котором модель обучалась, свой текст может отличаться; если это свойство правила обновления —
   не отличается. Плюс те же замеры на перемешанной своей генерации (атрибуция та же, что §7.5).
2) ДЛИНА ОКНА. 320 -> 1024 -> 2048 на одном и том же документе: добавляет ли дальняя структура
   вязкость (при 320 её уже нет: §7.4 показал независимость от усечения).

Артефакт: results/theory_phi/s6.json, маркер S6_DONE.
"""
STAGE = "s6"
MARKER = "S6_DONE"
MODELS = [
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
    ("gpt2-124M", "gpt2"),
    ("pythia-410m", "EleutherAI/pythia-410m"),
    ("opt-125m", "facebook/opt-125m"),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
]
SEEDS = ["prose_river", "code_loop", "tech_para", "verse"]
GEN_LEN = 320
LENGTHS = [320, 1024, 2048]
LONG_MODELS = {"Qwen3-0.6B", "gpt2-124M", "opt-125m"}


def generate(model, tok, prompt_ids, n, dev, temperature=0.0):
    ids = _as_ids(prompt_ids).unsqueeze(0).to(dev)
    kw = {"max_new_tokens": n, "do_sample": temperature > 0, "pad_token_id": tok.eos_token_id}
    if temperature > 0:
        kw.update({"temperature": temperature, "top_p": 0.95})
    with torch.no_grad():
        out = model.generate(ids, **kw)
    return out[0, prompt_ids.shape[0]:].cpu().numpy()


def measure(name, path, dev):
    model, tok = load_model(path)
    n_layers = len(blocks_of(model))
    mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
    out = {"n_layers": n_layers, "mid_layer": mid, "gen": {}, "length": {}, "corpus_ref": {}}

    def phi_of(ids):
        H, _ = hidden_ctl(model, np.asarray(ids), None, None, dev)
        r = phi_of_hidden(H[mid])
        rng = np.random.default_rng(SEED + 1)
        sh = np.concatenate([[ids[0]], rng.permutation(np.array(ids[1:-1])), [ids[-1]]])
        Hs, _ = hidden_ctl(model, sh, None, None, dev)
        r["phi_shuf"] = phi_of_hidden(Hs[mid])["phi"]
        return r

    for sname in SEEDS:
        ids = tokens_of(tok, TEXTS[sname], 128)
        if len(ids) < 16:
            continue
        out["corpus_ref"][sname] = phi_of(ids)
        for temp, tag in ((0.0, "greedy"), (0.9, "T0.9")):
            try:
                g = generate(model, tok, ids, GEN_LEN, dev, temp)
                out["gen"].setdefault(sname, {})[tag] = {"phi": phi_of(g), "n": int(len(g)),
                                                         "uniq_frac": float(len(np.unique(g)) / max(1, len(g)))}
                print(f"    {sname}/{tag}: phi={out['gen'][sname][tag]['phi']['phi']} "
                      f"uniq={out['gen'][sname][tag]['uniq_frac']:.2f}", flush=True)
            except Exception as e:
                out["gen"].setdefault(sname, {})[tag] = {"error": f"{type(e).__name__}: {e}"}
    if name in LONG_MODELS:
        # Длинное окно на РЕАЛЬНОМ длинном документе (v1 склеил 4 встроенных текста = 757 токенов
        # gpt2 -> "1024/2048" были короче 1024, под-тест невалиден). Теперь: один конкатенированный
        # корпус, окна = срезы одного потока (тот же документ, разная длина).
        try:
            npos = int(getattr(model.config, "n_positions",
                               getattr(model.config, "max_position_embeddings", 10 ** 9)))
            cdocs, csrc = corpus_docs(40)
            long_text = " ".join(t for _, t in cdocs)
            # окно не длиннее n_positions (gpt2: 1024 — иначе gather OOB в позиционных эмбеддингах, как S2 offset1000)
            long_ids = tokens_of(tok, long_text, min(2048, npos))
            out["length_doc"] = {"source": csrc, "n_chars": int(len(long_text)), "n_tokens": int(len(long_ids)),
                                 "n_positions": npos}
            for n in LENGTHS:
                eff = min(n, len(long_ids))
                if eff < 320:
                    out["length"][str(n)] = {"skipped": f"документ короче {n} (n_positions={npos})"}
                    continue
                sub = long_ids[:eff]
                try:
                    res = phi_of(sub)
                    out["length"][str(n)] = {"phi": res["phi"], "rho1": res["rho1"], "n_tokens": int(len(sub))}
                except Exception as e:
                    out["length"][str(n)] = {"error": f"{type(e).__name__}: {e}"}
        except Exception as e:
            out["length_error"] = f"{type(e).__name__}: {e}"
    out["gen_phi"] = med([v["phi"]["phi"] for d in out["gen"].values() for v in d.values()
                          if v.get("phi", {}).get("phi") is not None])
    out["gen_shuf"] = med([v["phi"].get("phi_shuf") for d in out["gen"].values() for v in d.values()
                           if v.get("phi", {}).get("phi_shuf") is not None])
    out["corpus_phi"] = med([v["phi"] for v in out["corpus_ref"].values() if v.get("phi") is not None])
    free(model)
    return out


def stage_has_data(out):
    """Успех S6: хотя бы один генеративный φ (свой текст модели) или φ на длине."""
    for m in (out.get("models") or {}).values():
        if m.get("gen_phi") is not None or any_num(m.get("gen")) or any_num(m.get("length")):
            return True
    return False

def main(stage):
    for name, path in apply_model_override(MODELS):
        if stage.left() < 360:
            stage.skip(f"перед {name}")
            return
        try:
            print(f"\n### {name} осталось {stage.left()/60:.0f} мин", flush=True)
            r = measure(name, path, stage.dev)
            stage.out["models"][name] = r
            print(f"  свой текст phi={r['gen_phi']} (shuffle {r['gen_shuf']}) vs чужой {r['corpus_phi']} "
                  f"| длина: " + " ".join(f"{k}:{(v.get('phi') or float('nan')):.3f}"
                                         for k, v in r["length"].items()), flush=True)
        except Exception as e:
            stage.err(name, e)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S6", default_budget=4200)
run_stage(stage, main)
