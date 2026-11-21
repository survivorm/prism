"""S9: немонотонность PC-абляции — тип позиционного кодирования или размер?  Стадия ~30 мин.

S3 показала: у gpt2 и opt снятие топ-3 PC mid-слоя РАСТИТ phi (k0 0.116 -> k3 0.155; opt 0.159->0.204),
а у 4 RoPE-моделей (Qwen3, pythia, SmolLM2, LFM3) phi монотонно падает. Но gpt2/opt — две
САМЫЕ МАЛЕНЬКИЕ модели в наборе -> корреляция может быть по РАЗМЕРУ, а не по типу позиций.

Гипотеза T33: немонотонность — след УЧЁНЫХ абсолютных позиций. Их position-embedding —
аддитивное направление в residual stream, несущее между-токенную дисперсию; снятие топ-3 PC
(которые его ловят) убирает эту дисперсию -> остаётся гладче. У RoPE позиция кодируется
поворотом Q/K (не аддитивным residual-направлением) -> PC-абляция монотонна.

Тест (решающий, размер-контроль): PC-абляция на УЧЁНЫХ-позициях моделях РАЗНЫХ размеров
(gpt2-medium 350M, gpt2-large 774M, gpt2-xl 1.5B, gpt-neo-125M, opt-350m) + RoPE-контроль
того же размера (pythia-1.4b, SmolLM2-1.7B).
  - если gpt2-medium/large/xl ВСЕ немонотонны (пик при k=3) -> T33 (тип позиций), не размер
  - если у больших gpt2 уже монотонно -> эффект размера, не позиций

Артефакт: results/theory_phi/s9.json, маркер S9_DONE.
"""
STAGE = "s9"
MARKER = "S9_DONE"
MODELS = [
    ("gpt-neo-125M", "EleutherAI/gpt-neo-125M"),
    ("gpt2-medium", "gpt2-medium"),
    ("opt-350m", "facebook/opt-350m"),
    ("gpt2-large", "gpt2-large"),
    ("pythia-1.4b", "EleutherAI/pythia-1.4b"),
    ("gpt2-xl", "gpt2-xl"),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
]
KS = [0, 1, 3, 8, 32]


def pc_ablate(H, k):
    """Снять первые k главных компонент состояний (по всем токенам) и вернуть phi."""
    X = H - H.mean(axis=0, keepdims=True)
    if k <= 0:
        return phi_of_hidden(H)["phi"]
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    V = Vt[:k]                      # [k, D]
    Xa = X - (X @ V.T) @ V
    return phi_of_hidden(Xa + H.mean(axis=0, keepdims=True))["phi"]


def measure(name, path, dev):
    model, tok = load_model(path)
    n_layers = len(blocks_of(model))
    mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
    out = {"n_layers": n_layers, "mid_layer": mid, "pc": {}, "docs": {}}
    pc = {}
    for dname, text in TEXTS.items():
        ids = tokens_of(tok, text, MAXLEN)
        try:
            _, H = capture_streams(model, ids, dev)
            for k in KS:
                pc.setdefault(str(k), []).append(pc_ablate(H[mid], k))
        except Exception as e:
            out["docs"][dname] = {"err": f"{type(e).__name__}: {e}"}
            continue
        out["docs"][dname] = {"ok": True}
    out["pc"] = {k: med(v) for k, v in pc.items()}
    free(model)
    return out


def stage_has_data(out):
    """Успех S9: хотя бы одна PC-ячейка содержит число."""
    for m in (out.get("models") or {}).values():
        if any_num(m.get("pc")):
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
            ks = sorted(r["pc"].keys(), key=lambda x: int(x))
            vals = [r["pc"][k] for k in ks]
            row = " ".join(f"k{k}={v:.3f}" for k, v in zip(ks, vals) if v is not None)
            growth = [f"k{ks[i]}->{ks[i+1]}" for i in range(len(vals) - 1)
                      if vals[i] is not None and vals[i+1] is not None and vals[i+1] > vals[i] + 0.01]
            print(f"  L={r['n_layers']} mid={r['mid_layer']} | {row} | {'НЕМОНОТОН: '+', '.join(growth) if growth else 'монотон'}",
                  flush=True)
        except Exception as e:
            stage.err(name, e)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S9", default_budget=2400)
run_stage(stage, main)
