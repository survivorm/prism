"""Кросс-модельный тест вязкости residual stream (phi) + shuffle-null. Запуск на Kaggle T4.

Вопросы, на которые отвечает прогон (docs/dynamic/THEORIES_LLM2.md, §3):
  T6 «текст/эмбеддинги»  → перемешать внутренность токенов: phi должна УПАСТЬ.
  T7 «контекст»          → перемешать: phi должна ОСТАТЬСЯ ≈ той же (модель так же смешивает).
  T8 «позиция»           → документ из одного повторённого токена: высокая phi = позиция, низкая = контекст.
  T9 «инвертированная U» → профиль phi по глубине: повторяется у всех моделей или только у instruct.

Тексты ВСТРОЕНЫ в скрипт (никакого Hub streaming: пул обязан быть закреплён, см. docs/kaggle.md п.20).
"""
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import torch

ROOT = os.environ.get("PRISM_KAGGLE_ROOT", "/kaggle/working")
OUT = os.path.join(ROOT, "results", "theory_phi")
os.makedirs(OUT, exist_ok=True)

MAXLEN = int(os.environ.get("PHI_LEN", "320"))
SEED = 20261120

TEXTS = {
    # проза
    "prose_river": (
        "The river ran north through a country of low hills and thin pine, and the road followed it "
        "for a while before turning east toward the market town. In the afternoon the light came "
        "through the trees in long bands, and the water carried the smell of iron and cold stone. "
        "Travellers said the crossing at the second bridge was safer, though nobody remembered who "
        "had built it or when the arch had first begun to lean. By evening the wind had dropped and "
        "the surface of the river became a dull mirror in which the hills appeared twice."
    ),
    # код (шаблонный, повторяющийся)
    "code_loop": (
        "def moving_average(values, window):\n"
        "    out = []\n"
        "    acc = 0.0\n"
        "    for i, v in enumerate(values):\n"
        "        acc += v\n"
        "        if i >= window:\n"
        "            acc -= values[i - window]\n"
        "        if i >= window - 1:\n"
        "            out.append(acc / window)\n"
        "    return out\n"
        "\n"
        "def moving_variance(values, window):\n"
        "    out = []\n"
        "    acc = 0.0\n"
        "    acc2 = 0.0\n"
        "    for i, v in enumerate(values):\n"
        "        acc += v\n"
        "        acc2 += v * v\n"
        "        if i >= window:\n"
        "            acc -= values[i - window]\n"
        "            acc2 -= values[i - window] ** 2\n"
        "        if i >= window - 1:\n"
        "            m = acc / window\n"
        "            out.append(acc2 / window - m * m)\n"
        "    return out\n"
    ),
    # нумерованный список (периодическая вёрстка)
    "list_steps": "\n".join(
        f"{i}. Record the measurement, note the ambient temperature, and initialise the counter to zero."
        for i in range(1, 13)
    ),
    # диалог
    "chat_pair": (
        "User: How do I reset the device without losing the configuration?\n"
        "Assistant: Hold the button for eight seconds. The configuration is stored in flash and is not "
        "touched by a reset. Only the counters are cleared.\n"
        "User: And if the light stays red after that?\n"
        "Assistant: Then the firmware did not finish booting. Connect the cable, wait for the device to "
        "appear, and reflash it. Do not unplug it while the light is blinking.\n"
        "User: Will I lose the configuration then?\n"
        "Assistant: No. The configuration is stored in flash and is not touched by a reflash either.\n"
    ),
    # таблица/CSV
    "csv_table": "name,region,lat,lon,altitude,population\n" + "\n".join(
        f"station_{i:02d},north,{50 + i * 0.13:.2f},{11 + i * 0.21:.2f},{300 + i * 7},{1200 + i * 31}"
        for i in range(1, 16)
    ),
    # стихи (сильная периодичность по строкам)
    "verse": (
        "The bell that rings at morning tide\n"
        "has never once been rung inside;\n"
        "the rope is short, the tower tall,\n"
        "and no one answers when we call.\n"
        "The bell that hangs above the square\n"
        "is grey with dust and cold with air;\n"
        "the rope is short, the tower grey,\n"
        "and no one comes to ring it. So we wait."
    ),
    # технический текст
    "tech_para": (
        "A transformer block applies attention over the token axis and then a position-wise "
        "feed-forward transform. Because the residual connection adds the block output to its input, "
        "the stream of activations along the sequence is a sum of per-token updates, and the update at "
        "each position depends on the states of the preceding positions. The degree to which "
        "consecutive states resemble one another is therefore a property of the update rule as well as "
        "of the input tokens themselves."
    ),
    # буквальный повтор одного абзаца (контроль копирования)
    "repeated_block": (
        "The calibration procedure is repeated for every layer of the network. "
        "Every layer is measured at the same token positions. "
        "The measurement is repeated for every document in the pool. " * 6
    ),
}

# документ из одного токена: разделяет позиционную (T8) и контекстную (T7) компоненты.
# ОДИНОЧНЫЙ токен вырождает приращения (u не меняется с позицией) -> в v1 phi=None у 4/5 моделей;
# поэтому основной контроль — ДИАДА (два разных токена по кругу): позиция сдвигается, тип чередуется,
# текст при этом неинформативен.
SINGLE_TOKEN_DOC = " the" * 300
DYAD_DOC = " the cat" * 150


def find_final_norm(model):
    """Финальный LayerNorm/RMSNorm: берём последний, в чьём имени НЕТ номера слоя.
    Qwen -> model.norm, pythia -> gpt_neox.final_layer_norm, gpt2 -> ln_f. Возвращает (имя, модуль)."""
    import torch.nn as nn
    names = ("LayerNorm", "RMSNorm", "T5LayerNorm")
    cands = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith(names)]
    clean = [(n, m) for n, m in cands if not any(ch.isdigit() for ch in n.rsplit(".", 1)[-1])]
    if clean:
        return clean[-1]
    return cands[-1] if cands else (None, None)


def unembed_weight(model):
    out = model.get_output_embeddings()
    if out is None or not hasattr(out, "weight"):
        return None
    return out.weight


def lens_layer(h_np, norm, Wu, ids_row, dev, chunk=64):
    """Logit-lens одного слоя: CE предсказания следующего токена и энтропия, по позициям.
    Считается чанками по позициям: полные логиты T×V (152k у Qwen3) в fp32 не держим."""
    T = h_np.shape[0]
    dt = norm.weight.dtype if norm is not None else torch.float32
    ce = np.empty(T - 1, dtype=np.float64)
    ent = np.empty(T - 1, dtype=np.float64)
    tgt_all = np.asarray(ids_row)
    with torch.no_grad():
        for i in range(0, T - 1, chunk):
            n = min(chunk, T - 1 - i)
            x = torch.as_tensor(h_np[i:i + n], device=dev).to(dt)
            if norm is not None:
                x = norm(x)
            lp = torch.log_softmax(torch.nn.functional.linear(x, Wu.to(dt)).float(), dim=-1)
            tgt = torch.as_tensor(tgt_all[i + 1:i + 1 + n], device=dev, dtype=torch.long)
            ce[i:i + n] = (-lp.gather(1, tgt[:, None]).squeeze(1)).cpu().numpy()
            ent[i:i + n] = (-(lp.exp() * lp).sum(-1)).cpu().numpy()
    return ce, ent


def _rank(x):
    r = np.empty(len(x), dtype=np.float64)
    r[np.argsort(x)] = np.arange(len(x))
    return r


def corr2(a, b):
    """Пирсон + Спирмен без scipy (тяжёлые хвосты у ‖Δu‖ и CE)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    k = np.isfinite(a) & np.isfinite(b)
    if k.sum() < 12:
        return None, None
    a, b = a[k], b[k]
    p = float(np.corrcoef(a, b)[0, 1])
    s = float(np.corrcoef(_rank(a), _rank(b))[0, 1])
    return (p if np.isfinite(p) else None), (s if np.isfinite(s) else None)


def corr_small(a, b):
    """Пирсон для маленького n (слоёв=5, доков=8): гейт n>=12 здесь НЕЛЬЗЯ — он вернул бы None,
    а None читается как «связи нет». Возвращает (r, n)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    k = np.isfinite(a) & np.isfinite(b)
    n = int(k.sum())
    if n < 3:
        return None, n
    r = float(np.corrcoef(a[k], b[k])[0, 1])
    return (r if np.isfinite(r) else None), n


def delta_norms(H):
    """‖Δu_t‖ между нормированными состояниями t и t+1 (t=0..T-2), выровнено с CE токена t+1."""
    H = np.asarray(H, dtype=np.float64)
    U = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    D = np.diff(U, axis=0)
    return np.linalg.norm(D, axis=1)


def unit_delta_acf(H, kmax=10, skip=0):
    """ACF приращений единичных состояний: ACF_k = sum_d sum_t x_td x_{t+k,d} / sum_d sum_t x_td^2."""
    H = np.asarray(H, dtype=np.float64)[skip:]
    n = H.shape[0]
    if n < kmax + 8:
        return None
    U = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    D = np.diff(U, axis=0)
    D = D - D.mean(axis=0, keepdims=True)
    num = (D * D).sum()
    if not np.isfinite(num) or num <= 0:
        return None
    out = np.empty(kmax)
    for k in range(1, kmax + 1):
        out[k - 1] = (D[: n - 1 - k] * D[k : n - 1]).sum() / num
    return out


def fit_phi(acf, nlag=8):
    """МНК-подгонка AR(1) в уровнях по профилю приращений: rho(l) = (2p^l - p^(l-1) - p^(l+1))/(2(1-p))."""
    if acf is None:
        return None
    y = np.asarray(acf[:nlag], dtype=np.float64)
    lags = np.arange(1, nlag + 1)
    best, bphi = None, None
    for phi in np.arange(0.005, 0.95, 0.0025):
        model = (2 * phi**lags - phi ** (lags - 1) - phi ** (lags + 1)) / (2 * (1 - phi))
        r = float(((model - y) ** 2).sum())
        if best is None or r < best:
            best, bphi = r, float(phi)
    return bphi


def layer_ids(n_layers):
    ids = [int(round(f * n_layers)) for f in (0.10, 0.30, 0.50, 0.70, 0.90)]
    ids = [min(max(i, 1), n_layers) for i in ids]
    return sorted(set(ids))


def hidden_of(model, ids):
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    return [h[0].float().cpu().numpy() for h in out.hidden_states]


def emb_spectrum(model, q=16, max_rows=200000):
    """Анизотропия эмбеддингов числом: доля дисперсии в топ-1 и топ-q компонентах.
    Это отдельная величина от среднего косинуса случайной пары (тот зависит и от знака, и от
    распределения норм), поэтому считаем обе."""
    W = model.get_input_embeddings().weight
    with torch.no_grad():
        X = W.detach().float().cpu()
        if X.shape[0] > max_rows:
            X = X[:max_rows]
        X = X - X.mean(dim=0, keepdim=True)
        total = float((X * X).sum())
        sv = torch.svd_lowrank(X, q=q)[1]
        var = (sv * sv)
    return {"top1_share": float(var[0] / total), "topq_share": float(var.sum() / total),
            "q": int(q), "rows": int(X.shape[0]), "dim": int(X.shape[1])}


def emb_cos_adjacent(model, ids):
    W = model.get_input_embeddings().weight
    with torch.no_grad():
        E = W[ids[0]].float().detach().cpu().numpy()
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    return float((E[:-1] * E[1:]).sum(axis=1).mean())


def emb_floor(model, n_pairs=4000, seed=SEED):
    """Средний косинус СЛУЧАЙНОЙ пары эмбеддингов словаря — пол анизотропии для этой модели."""
    W = model.get_input_embeddings().weight
    V = int(W.shape[0])
    rng = np.random.RandomState(seed)
    a = rng.randint(0, V, n_pairs)
    b = rng.randint(0, V, n_pairs)
    with torch.no_grad():
        Ea = W[torch.as_tensor(a, device=W.device)].float().detach().cpu().numpy()
        Eb = W[torch.as_tensor(b, device=W.device)].float().detach().cpu().numpy()
    Ea = Ea / np.maximum(np.linalg.norm(Ea, axis=1, keepdims=True), 1e-12)
    Eb = Eb / np.maximum(np.linalg.norm(Eb, axis=1, keepdims=True), 1e-12)
    return float((Ea * Eb).sum(axis=1).mean())


def _one_doc(res, model, tok, dev, dname, ids, L, lens_ctx=None):
    """Один документ: orig / shuffle / усечение до 128. Отдельные try — падение метрики не съедает ACF."""
    if ids.shape[1] < 24:
        print(f"  SKIP {dname}: только {ids.shape[1]} токенов", flush=True)
        return
    rng = np.random.RandomState(SEED)
    interior = np.array(ids[0, 1:-1].cpu().numpy())
    perm = rng.permutation(interior)
    ids_sh = torch.cat([ids[:, :1], torch.as_tensor(perm, device=dev)[None, :], ids[:, -1:]], dim=1)
    ids_128 = ids[:, :128]
    rec = {"n_tokens": int(ids.shape[1]), "n_tokens_trunc": int(ids_128.shape[1]), "layers": {}}
    orig_hs = None
    shuf_hs = None
    for tag, ii in (("orig", ids), ("shuf", ids_sh), ("trunc", ids_128)):
        try:
            hs = hidden_of(model, ii)
            if tag == "orig":
                orig_hs = hs
            elif tag == "shuf":
                shuf_hs = hs
            for li in L:
                a = unit_delta_acf(hs[li])
                rec["layers"].setdefault(str(li), {})[tag] = {
                    "acf": [float(x) for x in a] if a is not None else None,
                    "phi": fit_phi(a),
                    "rho1": float(a[0]) if a is not None else None,
                }
        except Exception:
            rec["error_acf_" + tag] = traceback.format_exc(limit=3)
            print(f"  FAIL acf[{tag}] {dname}:\n{rec['error_acf_' + tag]}", flush=True)
    try:
        rec["emb_cos_adj"] = emb_cos_adjacent(model, ids)
    except Exception:
        rec["error_emb"] = traceback.format_exc(limit=3)
        print(f"  FAIL emb {dname}: {rec['error_emb'].strip().splitlines()[-1]}", flush=True)

    # --- раунд 3: logit-lens (T18/T19), per-token (T21), 1/t-стационарность (T20) -------------
    if orig_hs is not None and lens_ctx is not None:
        norm, Wu, norm_name = lens_ctx
        row = ids[0].cpu().numpy()
        rec["lens"], rec["tok"], rec["pos"] = {}, {}, {}
        for li in L:
            try:
                ce, ent = lens_layer(orig_hs[li], norm, Wu, row, dev)
                dn = delta_norms(orig_hs[li])
                k = min(len(ce), len(dn))
                p, s = corr2(dn[:k], ce[:k])
                # негативный контроль: приращения ИЗ ПЕРЕМЕШАННОГО текста против CE ИСХОДНОГО
                # (мультимножество приращений и CE сохрано, выравнивание по позиции — рвано).
                # Если связь настоящая, он должен развалиться до ~0.
                pm = sm = None
                if shuf_hs is not None:
                    dns = delta_norms(shuf_hs[li])
                    kk = min(len(ce), len(dns))
                    pm, sm = corr2(dns[:kk], ce[:kk])
                    ce_s, _ = lens_layer(shuf_hs[li], norm, Wu, ids_sh[0].cpu().numpy(), dev)
                    k3 = min(len(ce_s), len(dns))
                    pm_same, _ = corr2(dns[:k3], ce_s[:k3])
                else:
                    pm_same = None
                rec["lens"][str(li)] = {"ce_mean": float(ce.mean()), "ce_med": float(np.median(ce)),
                                        "ent_mean": float(ent.mean())}
                q = np.array_split(dn, 4)
                rec["tok"][str(li)] = {"pearson": p, "spearman": s, "n": int(k),
                                       "pearson_mismatch": pm, "pearson_shuf_matched": pm_same,
                                       "dn_mean": float(dn.mean())}
                rec["pos"][str(li)] = {"dn_q": [float(np.mean(x)) for x in q if len(x)],
                                       "phi_skip0": fit_phi(unit_delta_acf(orig_hs[li])),
                                       "phi_skip32": fit_phi(unit_delta_acf(orig_hs[li], skip=32))}
            except Exception:
                rec.setdefault("error_lens", {})[str(li)] = traceback.format_exc(limit=3)
                print(f"  FAIL lens {dname} L{li}: {traceback.format_exc(limit=1).strip().splitlines()[-1]}",
                      flush=True)

    res["docs"][dname] = rec
    o = rec["layers"].get(str(L[-1]), {}).get("orig", {})
    s = rec["layers"].get(str(L[-1]), {}).get("shuf", {})
    t = rec["layers"].get(str(L[-1]), {}).get("trunc", {})
    fmt = lambda v: "None" if v is None else f"{v:.3f}"
    print(f"  {dname:15s} T={rec['n_tokens']:4d} L{L[-1]}: phi {fmt(o.get('phi'))} / {fmt(s.get('phi'))} "
          f"/ {fmt(t.get('phi'))}  rho1 {fmt(o.get('rho1'))} / {fmt(s.get('rho1'))}", flush=True)


def run_model(name, path, tok_name=None, trust_remote_code=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    kw = dict(trust_remote_code=trust_remote_code)
    tok = AutoTokenizer.from_pretrained(tok_name or path, **kw)
    common = dict(low_cpu_mem_usage=True, **kw)
    try:                       # transformers >= 5: dtype=, 4.x: torch_dtype=
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dt, **common)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dt, **common)
    model = model.to(dev).eval()
    n_layers = int(model.config.num_hidden_layers)
    L = layer_ids(n_layers)
    print(f"\n### {name}  layers={n_layers} measured={L} dev={dev} dtype={dt}", flush=True)

    docs = dict(TEXTS)
    docs["single_token"] = SINGLE_TOKEN_DOC
    docs["dyad"] = DYAD_DOC
    # случайные токены: если гладкость создаётся префиксным усреднением ЛЮБОГО входа (не текста),
    # то phi(random) ≈ phi(shuffle) и не зависит от модели; если это про язык — упадёт ниже обоих.
    rng_t = np.random.RandomState(SEED + 7)
    vocab = int(getattr(model.config, "vocab_size", len(tok)))
    rand_ids = torch.as_tensor(rng_t.randint(0, vocab, MAXLEN), device=dev)[None, :]
    res = {"model": name, "path": path, "n_layers": n_layers, "measured_layers": L,
           "device": dev, "docs": {}, "layer_profile": {},}
    try:
        res["emb_floor_random_pair"] = emb_floor(model)
    except Exception:
        res["emb_floor_random_pair"] = None
    try:
        res["emb_spectrum"] = emb_spectrum(model)
    except Exception:
        res["emb_spectrum"] = None
        print(f"  FAIL emb_spectrum: {traceback.format_exc(limit=2).strip().splitlines()[-1]}", flush=True)
    norm_name, norm = find_final_norm(model)
    Wu = unembed_weight(model)
    res["norm_name"] = norm_name
    lens_ctx = (norm, Wu, norm_name) if (norm is not None and Wu is not None) else None
    if lens_ctx is None:
        print(f"  ВНИМАНИЕ: logit-lens выключен (norm={norm_name}, unembed={'есть' if Wu is not None else 'нет'})",
              flush=True)
    for dname, text in docs.items():
        _one_doc(res, model, tok, dev, dname,
                 tok(text, return_tensors="pt", truncation=True, max_length=MAXLEN)["input_ids"].to(dev), L,
                 lens_ctx)
    _one_doc(res, model, tok, dev, "random_tokens", rand_ids, L, lens_ctx)

    # профиль по глубине + сводка orig/shuf/усечение
    def med(tag):
        return [d["layers"][str(li)][tag]["phi"] for d in res["docs"].values()
                if d["layers"].get(str(li), {}).get(tag, {}).get("phi") is not None]

    for li in L:
        os_, ss = med("orig"), med("shuf")
        tt = med("trunc")
        res["layer_profile"][str(li)] = {
            "phi_orig_median": float(np.median(os_)) if os_ else None,
            "phi_shuf_median": float(np.median(ss)) if ss else None,
            "phi_trunc_median": float(np.median(tt)) if tt else None,
            "n": len(os_),
        }
    print("  профиль: " + ", ".join(
        f"L{k}: {v['phi_orig_median']:.3f}->{v['phi_shuf_median']:.3f}"
        for k, v in res["layer_profile"].items() if v["phi_orig_median"] is not None), flush=True)

    # T18 на уровне ДОКУМЕНТА: φ_док против средней CE документа (n=8, поэтому corr_small)
    real_docs = [k for k in res["docs"] if k not in ("single_token", "dyad", "random_tokens")]
    try:
        mid = str(L[len(L) // 2])
        ph = [res["docs"][d]["layers"][mid]["orig"]["phi"] for d in real_docs
              if res["docs"][d].get("layers", {}).get(mid, {}).get("orig", {}).get("phi") is not None
              and res["docs"][d].get("lens", {}).get(mid)]
        ce = [res["docs"][d]["lens"][mid]["ce_mean"] for d in real_docs
              if res["docs"][d].get("layers", {}).get(mid, {}).get("orig", {}).get("phi") is not None
              and res["docs"][d].get("lens", {}).get(mid)]
        r, n = corr_small(ph, ce)
        res["doc_phi_vs_ce"] = {"r": r, "n": n, "layer": mid}
        print(f"  φ_док vs CE_док (L{mid}, n={n}): r = {r:+.2f}"
              if r is not None else f"  φ_док vs CE_док: n={n}, r=--", flush=True)
    except Exception:
        res["doc_phi_vs_ce"] = None

    # --- раунд 3: сводки lens/tok/pos ---------------------------------------------------------
    real = [k for k in res["docs"] if k not in ("single_token", "dyad", "random_tokens")]
    prof = {}
    for li in L:
        ce = [res["docs"][d]["lens"][str(li)]["ce_mean"] for d in real
              if res["docs"][d].get("lens", {}).get(str(li))]
        et = [res["docs"][d]["lens"][str(li)]["ent_mean"] for d in real
              if res["docs"][d].get("lens", {}).get(str(li))]
        prof[str(li)] = {"ce_median": float(np.median(ce)) if ce else None,
                         "ent_median": float(np.median(et)) if et else None}
    res["lens_profile"] = prof
    ok = [str(li) for li in L if prof.get(str(li), {}).get("ce_median") is not None]
    if ok:
        print("  lens:     " + ", ".join(
            f"L{k}: CE {prof[k]['ce_median']:.2f} H {prof[k]['ent_median']:.2f}" for k in ok), flush=True)
        ph = [res["layer_profile"][k]["phi_orig_median"] for k in ok]
        cev = [prof[k]["ce_median"] for k in ok]
        etv = [prof[k]["ent_median"] for k in ok]
        res["lens_vs_phi"] = {"corr_ce": corr_small(cev, ph), "corr_ent": corr_small(etv, ph),
                              "phi": ph, "ce": cev, "ent": etv}
        print(f"  через слои (n={res['lens_vs_phi']['corr_ce'][1]}): "
              f"corr(phi, CE)={res['lens_vs_phi']['corr_ce'][0]}, "
              f"corr(phi, H)={res['lens_vs_phi']['corr_ent'][0]}", flush=True)

    # T21: связь ‖Δu‖ с трудностью токена — по всем позициям всех доков (n ~ 2500)
    tsum = {}
    for li in L:
        dn, ce = [], []
        for d in real:
            r = res["docs"][d]
            t = r.get("tok", {}).get(str(li))
            lz = r.get("lens", {}).get(str(li))
            if t and lz:
                dn.append(t["dn_mean"])
                ce.append(lz["ce_mean"])
        if len(dn) > 3:
            p, ndoc = corr_small(dn, ce)
            tmed = [res["docs"][d]["tok"][str(li)]["pearson"] for d in real
                    if res["docs"][d].get("tok", {}).get(str(li), {}).get("pearson") is not None]
            smed = [res["docs"][d]["tok"][str(li)]["spearman"] for d in real
                    if res["docs"][d].get("tok", {}).get(str(li), {}).get("spearman") is not None]
            tsum[str(li)] = {"doc_corr_pearson": p, "n_docs": ndoc,
                             "tok_pearson_median": float(np.median(tmed)) if tmed else None,
                             "tok_spearman_median": float(np.median(smed)) if smed else None}
            mm = [res["docs"][d]["tok"][str(li)]["pearson_mismatch"] for d in real
                  if res["docs"][d].get("tok", {}).get(str(li), {}).get("pearson_mismatch") is not None]
            sm2 = [res["docs"][d]["tok"][str(li)]["pearson_shuf_matched"] for d in real
                   if res["docs"][d].get("tok", {}).get(str(li), {}).get("pearson_shuf_matched") is not None]
            tsum[str(li)].update({"tok_mismatch_median": float(np.median(mm)) if mm else None,
                                  "tok_shuf_matched_median": float(np.median(sm2)) if sm2 else None})
    res["tok_summary"] = tsum
    if tsum:
        print("  ‖Δu‖ vs CE токена: " + ", ".join(
            f"L{k}: совпало {v['tok_pearson_median']:+.2f} / контроль-рассинхрон "
            f"{v['tok_mismatch_median']:+.2f} / shuf-vs-shuf {v['tok_shuf_matched_median']:+.2f}"
            if v["tok_pearson_median"] is not None and v["tok_mismatch_median"] is not None
            else f"L{k}: --" for k, v in tsum.items()), flush=True)

    # T20: гетероскедастичность 1/t и phi на стационарном хвосте
    psum = {}
    for li in L:
        pairs = [(res["docs"][d]["pos"][str(li)]["phi_skip0"], res["docs"][d]["pos"][str(li)]["phi_skip32"])
                 for d in real if res["docs"][d].get("pos", {}).get(str(li))]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        q = [res["docs"][d]["pos"][str(li)]["dn_q"] for d in real
             if res["docs"][d].get("pos", {}).get(str(li))]
        q = [x for x in q if len(x) == 4]
        psum[str(li)] = {"phi_skip0": float(np.median([a for a, _ in pairs])) if pairs else None,
                         "phi_skip32": float(np.median([b for _, b in pairs])) if pairs else None,
                         "dn_q1_over_q4": float(np.median([x[0] / max(x[3], 1e-12) for x in q])) if q else None,
                         "n": len(pairs)}
    res["pos_summary"] = psum
    if psum:
        print("  1/t-тест: " + ", ".join(
            f"L{k}: phi {v['phi_skip0']:.3f}->{v['phi_skip32']:.3f} ‖Δu‖q1/q4 {v['dn_q1_over_q4']:.2f}"
            for k, v in psum.items() if v["phi_skip0"] is not None and v["dn_q1_over_q4"] is not None),
            flush=True)

    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return res


MODELS = [
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B", None, False),
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B", None, False),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B-Instruct", None, False),
    ("LFM3-1.7B", "LiquidAI/LFM3-1.7B", None, True),
    ("pythia-410m", "EleutherAI/pythia-410m", None, False),
    # раунд 4: независимые семейства и РАЗНЫЕ архитектуры норм — проверка T23 на разбросе
    # анизотропии (гипотеза: знак corr(phi, cos эмбеддингов) переключается полом, а не моделью).
    ("gpt2-124M", "gpt2", None, False),
    ("opt-125m", "facebook/opt-125m", None, False),
    ("pythia-160m", "EleutherAI/pythia-160m", None, False),
    ("gpt-neo-125M", "EleutherAI/gpt-neo-125M", None, False),
]


def main():
    t0 = time.time()
    print(f"старт {time.strftime('%Y-%m-%dT%H:%M:%S')} torch={torch.__version__} "
          f"cuda={torch.cuda.is_available()} " +
          (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"), flush=True)
    allres = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "maxlen": MAXLEN,
              "seed": SEED, "models": {}, "skipped": {}}
    for name, path, tn, trc in MODELS:
        try:
            allres["models"][name] = run_model(name, path, tn, trc)
        except Exception:
            allres["skipped"][name] = traceback.format_exc(limit=4)
            print(f"\n### SKIP {name}: {allres['skipped'][name].strip().splitlines()[-1]}", flush=True)
    allres["duration_s"] = round(time.time() - t0, 1)

    # --- сшивка по всем моделям: n = 5 слоёв × M моделей, это уже разрешает настоящий тест корреляции
    pool = {"phi": [], "ce": [], "ent": [], "phi_key": []}
    for nm, m in allres["models"].items():
        lv = m.get("lens_vs_phi")
        if not lv:
            continue
        for ph, ce, ent in zip(lv["phi"], lv["ce"], lv["ent"]):
            pool["phi"].append(ph); pool["ce"].append(ce); pool["ent"].append(ent)
            pool["phi_key"].append(nm)
    r_ce, n_ce = corr_small(pool["ce"], pool["phi"])
    r_ent, _ = corr_small(pool["ent"], pool["phi"])
    allres["pooled_lens"] = {"r_phi_ce": r_ce, "r_phi_ent": r_ent, "n": n_ce}
    print(f"\n=== сшивка по всем моделям (n={n_ce} точек слой×модель): "
          f"corr(phi, CE)={r_ce}, corr(phi, H)={r_ent}", flush=True)
    for nm, m in allres["models"].items():
        d = m.get("doc_phi_vs_ce") or {}
        t = m.get("tok_summary") or {}
        mids = list(t.values())
        print(f"  {nm:14s} φ_док~CE_док r={d.get('r')} (n={d.get('n')}) | per-token медиана "
              + (f"{np.median([x['tok_pearson_median'] for x in mids if x.get('tok_pearson_median') is not None]):+.2f}"
                 if any(x.get("tok_pearson_median") is not None for x in mids) else "--")
              + " | контроль-рассинхрон "
              + (f"{np.median([x['tok_mismatch_median'] for x in mids if x.get('tok_mismatch_median') is not None]):+.2f}"
                 if any(x.get("tok_mismatch_median") is not None for x in mids) else "--"), flush=True)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o

    p = os.path.join(OUT, "phi_cross_model.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(clean(allres), f, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"\nзаписано {p} ({os.path.getsize(p)} байт), {allres['duration_s']} с", flush=True)
    print("PHI_KAGGLE_DONE", flush=True)


if __name__ == "__main__":
    main()
