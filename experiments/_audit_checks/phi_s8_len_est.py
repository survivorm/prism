"""S8: длина окна — реальный эффект или артефакт оценщика?  Стадия ~15 мин.

S6 v2 показала: на одном длинном документе φ(320)=0.145 < φ(1024)=0.165 < φ(2048)=0.23 (gpt2),
т.е. φ «растёт с длиной окна» (T32). Но оценщик (unit_delta_acf) нормализует КАЖДЫЙ токен в
единичный вектор и считает локальный ACF (лаги 1..10) + глобальное центрирование D - mean(D).
Следовательно длинная последовательность не добавляет дальних лагов — она только лучше оценивает
среднее и ACF. Гипотеза: «рост с длиной» = ВАРИАЦИОННЫЙ СМЕЩЕНИЕ оценщика (короткие серии дают
ниже φ, длинные — сходятся к истинному).

Тест (решающий, 1 forward на модель):
  1) модель читает один 2048-документ (полное внимание) -> H_mid (2048, D)
  2) φ на НЕПЕРЕКРЫВАЮЩИХСЯ 320-окнах [0:320], [320:640], ..., [1600:1920] (6 окон)
  3) φ на всём 2048
Если φ(окна) ~ flat (все ~0.145-0.15), а φ(2048) выше (0.23) -> рост с длиной это артефакт
оценщика (T32 переформулируется как «φ смещён вниз на коротких окнах»), не реальное сглаживание.
Если φ(окна) растёт к правым позициям -> накопление контекста реально сглаживает.

Артефакт: results/theory_phi/s8.json, маркер S8_DONE.
"""
STAGE = "s8"
MARKER = "S8_DONE"
MODELS = [
    ("gpt2-124M", "gpt2"),
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
    ("opt-125m", "facebook/opt-125m"),
]
WIN = 320
TOTAL = 2048


def measure(name, path, dev):
    model, tok = load_model(path)
    n_layers = len(blocks_of(model))
    mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
    npos = int(getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", 10 ** 9)))
    total = min(TOTAL, npos)
    cdocs, csrc = corpus_docs(40)
    long_text = " ".join(t for _, t in cdocs)
    ids = tokens_of(tok, long_text, total)
    T = len(ids)
    out = {"n_layers": n_layers, "mid_layer": mid, "n_positions": npos, "n_tokens": int(T),
           "source": csrc, "win": WIN, "prefixes": {}, "windows": {}, "full": {}}
    try:
        H, _ = hidden_ctl(model, ids, None, None, dev)
        Hm = H[mid]  # [T, D]
        # вся последовательность
        r_full = phi_of_hidden(Hm)
        out["full"] = {"phi": r_full["phi"], "rho1": r_full["rho1"], "n": int(T)}
        # (1) PREFIX-размеры (тот же тест, что S6, но в одном forward): 128/256/512/1024/2048
        #     если φ монотонно растёт с размером -> размерный bias оценщика (артефакт T32)
        for n in [128, 256, 512, 1024, 2048]:
            if n <= T:
                r = phi_of_hidden(Hm[:n])
                out["prefixes"][str(n)] = {"phi": r["phi"], "rho1": r["rho1"], "n": int(n)}
        # (2) НЕПЕРЕКРЫВАЮЩИЕСЯ 320-окна (тест позиции/накопления): flat -> нет накопления
        i = 0
        w = 0
        while i + WIN <= T:
            seg = Hm[i:i + WIN]
            r = phi_of_hidden(seg)
            out["windows"][f"{i}:{i + WIN}"] = {"phi": r["phi"], "rho1": r["rho1"], "n": int(WIN)}
            i += WIN
            w += 1
        # хвост (если T не кратно WIN) — отдельно, чтобы не терять
        if i < T and (T - i) >= WIN // 2:
            r = phi_of_hidden(Hm[i:T])
            out["windows"][f"{i}:{T}(tail)"] = {"phi": r["phi"], "rho1": r["rho1"], "n": int(T - i)}
        out["n_windows"] = w
        free(model)
        return out
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        free(model)
        return out


def stage_has_data(out):
    """Успех S8: хотя бы одно окно или full дало число."""
    for m in (out.get("models") or {}).values():
        if any_num(m.get("windows")) or any_num(m.get("full")) or any_num(m.get("prefixes")):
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
            pref = " ".join(f"{k}={v['phi']:.3f}" for k, v in sorted(r.get("prefixes", {}).items(), key=lambda x: int(x[0]))
                            if v.get("phi") is not None)
            wins = " ".join(f"{k}={v['phi']:.3f}" for k, v in r.get("windows", {}).items()
                            if v.get("phi") is not None)
            print(f"  full={r.get('full', {}).get('phi'):.3f}\n  prefixes: {pref}\n  windows : {wins}", flush=True)
        except Exception as e:
            stage.err(name, e)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S8", default_budget=1800)
run_stage(stage, main)
