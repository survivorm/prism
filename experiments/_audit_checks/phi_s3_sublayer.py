"""S3: какой субслой пишет гладкое и насколько это про локальность внимания.  Стадия ~100 мин.

Три независимых среза на одних весах:
  1) phi(residual_l) vs phi(attn_out_l) vs phi(mlp_out_l) по всем слоям — кто вносит гладкость;
     плюс доли норм ‖attn‖/‖resid‖, ‖mlp‖/‖resid‖ (вклад без допущений о важности).
  2) профиль внимания: средний вес на смещениях 1,2,4,8,16,32 (без себя), по слоям и по головам.
     Связь «чем локальнее внимание в слое, тем выше phi слоя» — проверяется корреляцией по слоям.
  3) снятие главных компонент: k ∈ {0,1,3,8,32} на среднем слое и на слое максимума phi.
     Если phi живёт в немногих направлениях — она падает ступенькой.

Артефакт: results/theory_phi/s3.json, маркер S3_DONE.
"""
STAGE = "s3"
MARKER = "S3_DONE"
MODELS = [
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
    ("gpt2-124M", "gpt2"),
    ("pythia-410m", "EleutherAI/pythia-410m"),
    ("opt-125m", "facebook/opt-125m"),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
    ("LFM3-1.7B", "LiquidAI/LFM3-1.7B"),
]
OFFSETS = [1, 2, 4, 8, 16, 32]
KS = [0, 1, 3, 8, 32]


def attn_offset_profile(model, ids, dev):
    """Средний вес внимания на смещениях назад по слоям: {layer: {offset: w}} (по всем головам)."""
    # sdpa не возвращает карты внимания вообще (пусто, без ошибки) — нужен eager
    for setter in ("set_attn_implementation", "set_attn_implementation_internal"):
        if hasattr(model, setter):
            try:
                getattr(model, setter)("eager")
            except Exception:
                pass
    with torch.no_grad():
        o = model(input_ids=_as_ids(ids).unsqueeze(0).to(dev), output_attentions=True)
    prof = {}
    for li, A in enumerate(o.attentions or []):
        if A is None:
            continue
        a = A[0].float().mean(dim=0)  # [T,T] усреднение по головам
        T = a.shape[0]
        row = a.sum(dim=1).clamp(min=1e-9)
        rec = {}
        for off in OFFSETS:
            if T <= off:
                continue
            # средний вес на паре (i, i-off), нормированный на сумму строки
            rec[str(off)] = float((a.diagonal(offset=-off) / row[off:]).mean())
        rec["self"] = float((a.diagonal() / row).mean())
        prof[str(li)] = rec
    return prof


def pc_ablate(H, k, seed=0):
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
    blocks = blocks_of(model)
    n_layers = len(blocks)
    out = {"n_layers": n_layers, "layers": {}, "docs": {}}
    acc = {li: {"resid": [], "attn": [], "mlp": []} for li in range(n_layers + 1)}
    shares = {li: {"attn": [], "mlp": []} for li in range(1, n_layers + 1)}
    attn_prof = {}
    pc = {}
    for dname, text in TEXTS.items():
        ids = tokens_of(tok, text, MAXLEN)
        store, H = capture_streams(model, ids, dev)
        for li in range(n_layers + 1):
            acc[li]["resid"].append(phi_of_hidden(H[li])["phi"])
        for li in range(n_layers):
            a, m = store["attn"][li], store["mlp"][li]
            if a is not None:
                acc[li + 1]["attn"].append(phi_of_hidden(a)["phi"])
            if m is not None:
                acc[li + 1]["mlp"].append(phi_of_hidden(m)["phi"])
            rn = np.linalg.norm(H[li + 1], axis=1).mean() + 1e-9
            if a is not None:
                shares[li + 1]["attn"].append(float(np.linalg.norm(a, axis=1).mean() / rn))
            if m is not None:
                shares[li + 1]["mlp"].append(float(np.linalg.norm(m, axis=1).mean() / rn))
        try:
            ap = attn_offset_profile(model, ids, dev)
            if not ap:
                raise RuntimeError("output_attentions вернул пусто (sdpa/eager?), "
                                   f"attn_impl={getattr(model.config, '_attn_implementation', '?')}")
            for li, rec in ap.items():
                attn_prof.setdefault(li, {}).setdefault("offsets", {})
                for off, v in rec.items():
                    attn_prof[li]["offsets"].setdefault(off, []).append(v)
        except Exception as e:
            # НЕ pass: молча съеденная метрика читается как «связи нет» (правило 8 само-аудита)
            out.setdefault("attn_profile_error", f"{type(e).__name__}: {e}")
        # PC-абляция: средний слой и слой максимума phi (по первому доку, потом уточняется)
        try:
            cur = {li: med(acc[li]["resid"]) for li in range(n_layers + 1)}
            lmax = max(cur, key=lambda li: cur[li] if cur[li] else -1)
            for tag, L in (("mid", n_layers // 2), ("lmax", lmax)):
                for k in KS:
                    pc.setdefault(tag, {}).setdefault(str(k), []).append(pc_ablate(H[L], k))
        except Exception as e:
            out["docs"].setdefault(dname, {})["pc_err"] = f"{type(e).__name__}: {e}"
        out["docs"][dname] = {"n_tokens": int(len(ids))}
        print(f"    {dname}: resid_mid={med(acc[n_layers//2]['resid'])}", flush=True)
    for li in range(n_layers + 1):
        out["layers"][str(li)] = {
            "phi_resid": med(acc[li]["resid"]), "phi_attn": med(acc[li]["attn"]),
            "phi_mlp": med(acc[li]["mlp"]),
            "share_attn": med(shares.get(li, {}).get("attn")), "share_mlp": med(shares.get(li, {}).get("mlp")),
            "attn_local": {off: med(attn_prof.get(str(li), {}).get("offsets", {}).get(off)) for off in
                           [str(o) for o in OFFSETS] + ["self"]},
        }
    out["pc"] = {tag: {k: med(v) for k, v in d.items()} for tag, d in pc.items()}
    # связь «локальность внимания ↔ phi слоя» по слоям
    ls, ph = [], []
    for li in range(1, n_layers + 1):
        loc = out["layers"][str(li)]["attn_local"].get("1")
        p = out["layers"][str(li)]["phi_resid"]
        if loc is not None and p is not None:
            ls.append(loc)
            ph.append(p)
    # phi(attn_out) систематически ~0.9: выход внимания — это скользящее среднее V по префиксу,
    # то есть гладкая по построению величина. Сравнивать её с phi(residual) по модулю нельзя —
    # она приводится рядом как описательная (и вместе с share_attn, долей нормы).
    out["corr_locality_phi"] = corr_small(ls, ph)
    free(model)
    return out


def stage_has_data(out):
    """Успех S3: хотя бы один слой с phi_resid (субслойная разбивка — суть стадии)."""
    for m in (out.get("models") or {}).values():
        if any_num(m.get("layers")):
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
            print(f"  corr(локальность, phi)={r['corr_locality_phi']} pc={r['pc']}", flush=True)
            for li in (2, r["n_layers"] // 2, r["n_layers"] - 1):
                L = r["layers"][str(li)]
                print(f"    L{li}: resid={L['phi_resid']} attn={L['phi_attn']} mlp={L['phi_mlp']} "
                      f"share={L['share_attn']}/{L['share_mlp']}", flush=True)
        except Exception as e:
            stage.err(name, e)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S3", default_budget=6000)
run_stage(stage, main)
