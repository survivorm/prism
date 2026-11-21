"""S7: колено кривой span — минимальное эффективное окно внимания.  Стадия ~20 мин.

S2 показала: phi роняется при span=1 (без внимания), а при span 2-8 уже близка к максимуму.
Но span=2 модельно-зависим (SmolLM2 0.035 vs opt 0.392), т.е. переход 1->8 не мгновенный.
С7 гоняет ТОЛЬКО span (текст, mid-слой) на мелкой сетке 1..24 и находит колено:
  - при каком span phi впервые >= 0.9 * max(phi)
  - форма перехода (скольких токенов окна хватает, чтобы внимание начало давать гладкость)
Модели — три с разным поведением span=2 в S2 (гипотеза: колено зависит от архитектуры/позиций):
  gpt2 (обученные позиции), SmolLM2-1.7B (RoPE, резкий 2->4 скачок), opt-125m (высокий, GPT-овский).

Артефакт: results/theory_phi/s7.json, маркер S7_DONE.
"""
STAGE = "s7"
MARKER = "S7_DONE"
MODELS = [
    ("gpt2-124M", "gpt2"),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
    ("opt-125m", "facebook/opt-125m"),
]
SPANS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24]


def measure(name, path, dev):
    model, tok = load_model(path)
    n_layers = len(blocks_of(model))
    mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
    npos = int(getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", 10 ** 9)))
    out = {"n_layers": n_layers, "mid_layer": mid, "n_positions": npos, "span": {}}
    mdt = model_dtype(model)
    poisoned = None
    import zlib
    per_doc = {}
    for dname, text in TEXTS.items():
        if poisoned is not None:
            per_doc[dname] = {"skipped": f"context_poisoned_at={poisoned}"}
            continue
        ids = tokens_of(tok, text, MAXLEN)
        T = len(ids)
        rec = {"n_tokens": int(T), "span": {}}
        for span in SPANS:
            try:
                H, _ = hidden_ctl(model, ids, None, window_mask(T, span, mdt), dev)
                rec["span"][str(span)] = phi_of_hidden(H[mid])["phi"]
            except Exception as e:
                rec["span"][str(span)] = None
                rec.setdefault("err", {})[f"span{span}"] = f"{type(e).__name__}"
                if is_cuda_err(e):
                    poisoned = f"{dname}/span{span}"
                    break
        if poisoned is not None:
            out["context_poisoned_at"] = poisoned
            per_doc[dname] = rec
            continue
        per_doc[dname] = rec
        print(f"    {dname}: span1={rec['span'].get('1')} span2={rec['span'].get('2')} "
              f"span4={rec['span'].get('4')} span8={rec['span'].get('8')}", flush=True)
    if poisoned is not None:
        print(f"  !!! контекст отравлен в {poisoned}: данные после этой ячейки не валидны", flush=True)
    for span in SPANS:
        out["span"][str(span)] = med([d.get("span", {}).get(str(span)) for d in per_doc.values()])
    out["docs"] = per_doc
    free(model)
    return out


def stage_has_data(out):
    """Успех S7: хотя бы одна ячейка span-сетки содержит число."""
    for m in (out.get("models") or {}).values():
        if any_num(m.get("span")):
            return True
    return False


def main(stage):
    for name, path in apply_model_override(MODELS):
        if stage.left() < 240:
            stage.skip(f"перед {name}")
            return
        try:
            print(f"\n### {name} осталось {stage.left()/60:.0f} мин", flush=True)
            r = measure(name, path, stage.dev)
            stage.out["models"][name] = r
            print("  span:", " ".join(f"{k}:{(v or float('nan')):.3f}" for k, v in r["span"].items()),
                  flush=True)
        except Exception as e:
            stage.err(name, e)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S7", default_budget=2400)
run_stage(stage, main)
