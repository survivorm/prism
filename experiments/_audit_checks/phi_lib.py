"""phi_lib.py — общий слой для стадийных Kaggle-прогонов phi.

ВАЖНО: оценки (delta_norms/unit_delta_acf/fit_phi/hidden_of) скопированы ДОСЛОВНО из
experiments/_audit_checks/kaggle_phi.py (v4), поэтому числа стадий сравнимы с
results/kaggle_out/phi-cross-model-v4/... без пересчёта. Менять здесь формулы нельзя —
только добавлять новое рядом.
"""
"""Общая часть стадий: тексты, оценки, загрузка моделей (см. ниже).

Вопросы, на которые отвечает прогон (docs/dynamic/THEORIES_LLM2.md, §3):
  T6 «текст/эмбеддинги»  → перемешать внутренность токенов: phi должна УПАСТЬ.
  T7 «контекст»          → перемешать: phi должна ОСТАТЬСЯ ≈ той же (модель так же смешивает).
  T8 «позиция»           → документ из одного повторённого токена: высокая phi = позиция, низкая = контекст.
  T9 «инвертированная U» → профиль phi по глубине: повторяется у всех моделей или только у instruct.

Тексты ВСТРОЕНЫ в скрипт (никакого Hub streaming: пул обязан быть закреплён, см. docs/kaggle.md п.20).
"""
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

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




# ---------------------------------------------------------------- загрузка моделей

def load_model(path, trust_remote_code=None, dtype=None, dev=None):
    """Модель ВСЕГДА возвращается на dev (по умолчанию cuda, если есть):
    без .to(dev) веса остаются на CPU, а forward с cuda-индексами падает
    (ловушка, съевшая S1: смоук на CPU её не видит). trust_remote_code
    авто-включается для кастомных репозиториев (LFM3)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if trust_remote_code is None:
        trust_remote_code = ("liquidai" in path.lower()) or ("lfm3" in path.lower())
    if dev is None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    dicty = {"trust_remote_code": trust_remote_code}
    dicty["dtype"] = dtype or (torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **dicty).eval()
    except TypeError:
        dicty["torch_dtype"] = dicty.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(path, **dicty).eval()
    model = model.to(dev).eval()
    return model, tok


def tokens_of(tok, text, win):
    """ВСЕГДА np.ndarray[int64]: дальше по стадиям идут и срезы, и np-операции, и torch."""
    ids = tok(text, return_tensors="pt", truncation=True, max_length=win).input_ids[0]
    return np.asarray(ids, dtype=np.int64)


def phi_of_hidden(H, kmax=10, skip=0):
    """phi по массиву состояний [T,D]: единственная точка входа для всех стадий."""
    if H is None or H.shape[0] < kmax + 12:
        return {"phi": None, "rho1": None, "n": 0 if H is None else int(H.shape[0])}
    _dn = delta_norms(H)
    acf = unit_delta_acf(H, kmax=kmax, skip=skip)
    ph = fit_phi(acf) if acf is not None else None
    return {"phi": ph, "rho1": float(acf[1]) if acf is not None and len(acf) > 1 else None,
            "n": int(H.shape[0])}


def pooled_phi(Hs, kmax=10, skip=0):
    """Средний phi по списку массивов (доки) — так мерили в v1-v4 (медиана доков)."""
    import numpy as np
    vals = [phi_of_hidden(H, kmax=kmax, skip=skip) for H in Hs]
    ph = [v["phi"] for v in vals if v["phi"] is not None]
    return (float(np.median(ph)) if ph else None), vals


def med(vals):
    """Медиана без падений: None/пусто -> None (иначе одна пропущенная метрика убивает модель)."""
    import numpy as np
    if vals is None:
        return None
    xs = [v for v in vals if v is not None]
    return float(np.median(xs)) if xs else None


# ---------------------------------------------------------------- общие кирпичи стадий

def apply_model_override(models):
    """PRISM_STAGE_MODELS="имя=путь,имя=путь" — подмена списка моделей (для смоука на tiny)."""
    spec = os.environ.get("PRISM_STAGE_MODELS", "").strip()
    if not spec:
        return models
    width = len(models[0]) if models else 2
    out = []
    for part in spec.split(","):
        nm, path = part.split("=", 1)
        nm, path = nm.strip(), path.strip()
        if width <= 2:
            out.append((nm, path))
        elif width == 4:            # (имя, путь, семейство, dtype-тест)
            out.append((nm, path, "override", False))
        else:
            out.append((nm, path, "override", False, None)[:width])
    return out


def _as_ids(ids):
    if torch.is_tensor(ids):
        return ids.long()
    return torch.as_tensor(np.asarray(ids, dtype=np.int64))


def model_dtype(model):
    return next(model.parameters()).dtype


def blocks_of(model):
    """Список блоков трансформера без привязки к архитектуре (llama/gpt2/neox/opt)."""
    cands = []
    for _, m in model.named_modules():
        if m.__class__.__name__ in ("ModuleList",):
            ch = list(m.children())
            if len(ch) >= 4 and all(hasattr(c, "forward") for c in ch):
                cands.append(ch)
    return max(cands, key=len) if cands else []


def _attn_mlp(block):
    attn = (getattr(block, "self_attn", None) or getattr(block, "attention", None)
            or getattr(block, "attn", None))
    mlp = getattr(block, "mlp", None) or getattr(block, "fc2", None)
    return attn, mlp


def sync(dev):
    """Синхронизация GPU: device-side assert'ы асинхронны — без sync ошибка
    проявляется на СЛЕДУЮЩЕМ вызове и отравляет контекст (съело 3 модели S2 v2)."""
    if dev and str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def is_cuda_err(e):
    msg = f"{type(e).__name__}: {e}"
    return "cuda" in msg.lower() or "cudnn" in msg.lower() or "accelerator" in msg.lower()


def _stack_hidden(hs):
    """hidden_states -> np.float32 [L+1, T, D]. Ранго-инвариантно: обычные модели
    дают [1,T,D] на слой, а OPT-декодер (transformers 5.x) разворачивает batch —
    послойные состояния [T,D]; mix рангов -> np.asarray падает 'inhomogeneous' (съел opt-350m в S1)."""
    rows = []
    for h in hs:
        a = h.detach().float().cpu().numpy()
        if a.ndim == 3:
            a = a[0]
        rows.append(a)
    # Неравномерный D: у OPT-350m+ есть project_out — последний вход hidden_states это
    # выходная проекция (другое пространство), а не residual stream. Оставляем только
    # входы с D первого (всё остальное — артефакт, не поток состояний).
    D0 = rows[0].shape[-1]
    kept = [a for a in rows if a.shape[-1] == D0]
    if len(kept) < len(rows):
        print(f"  _stack_hidden: выброшено {len(rows)-len(kept)} вх. с D != {D0} (project_out)", flush=True)
        rows = kept
    return np.stack(rows, axis=0).astype(np.float32)


def hidden_with_pos(model, ids, position_ids=None, dev="cuda"):
    """Скрытые состояния всех слоёв [L+1, T, D] с управляемой позицией."""
    ids = _as_ids(ids)
    inp = ids.unsqueeze(0).to(dev)
    kw = {}
    if position_ids is not None:
        kw["position_ids"] = position_ids.unsqueeze(0).to(dev)
    with torch.no_grad():
        o = model(input_ids=inp, output_hidden_states=True, **kw)
    sync(dev)
    return _stack_hidden(o.hidden_states), o


def capture_streams(model, ids, dev="cuda"):
    """Перехват выходов внимания и MLP по всем слоям: dict{'attn':[L][T,D], 'mlp':[...]}.

    Возвращает также post-block residual (из hidden_states) и доли норм.
    """
    blocks = blocks_of(model)
    store = {"attn": [None] * len(blocks), "mlp": [None] * len(blocks)}
    hs = []

    def mk(kind, i):
        def hook(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, tuple):
                t = t[0]
            arr = t.detach().float().cpu().numpy()
            if arr.ndim == 3:      # batch-ось есть -> снимаем; [T,D] (OPT) оставляем
                arr = arr[0]
            hs.append((kind, i, arr))
        return hook

    handles = []
    for i, b in enumerate(blocks):
        a, m = _attn_mlp(b)
        if a is not None:
            handles.append(a.register_forward_hook(mk("attn", i)))
        if m is not None:
            handles.append(m.register_forward_hook(mk("mlp", i)))
    try:
        H, _ = hidden_with_pos(model, ids, None, dev)
    finally:
        for h in handles:
            h.remove()
    for kind, i, arr in hs:
        store[kind][i] = arr
    return store, H


def chunk_shuffle(ids, size, seed=SEED):
    """Перестановка блоков по `size` токенов: сохраняет локальную структуру, убивает дальнюю."""
    rng = np.random.default_rng(seed)
    nblk = max(1, len(ids) // size)
    order = rng.permutation(nblk)
    out = np.concatenate([ids[i * size:(i + 1) * size] for i in order])
    tail = ids[nblk * size:]
    return np.concatenate([out, tail])


def unigram_iid(ids, seed=SEED):
    """Токены iid из частотного словаря документа (мультимножество в среднем то же)."""
    rng = np.random.default_rng(seed)
    u, c = np.unique(ids, return_counts=True)
    p = c / c.sum()
    return rng.choice(u, size=len(ids), p=p)


def bigram_markov(ids, n, seed=SEED, backoff=0.15):
    """Цепь Маркова 1-го порядка по биграммам корпуса; с вероятностью backoff — из униграмм."""
    rng = np.random.default_rng(seed)
    table = {}
    for a, b in zip(ids[:-1], ids[1:]):
        table.setdefault(int(a), []).append(int(b))
    u, c = np.unique(ids, return_counts=True)
    up = c / c.sum()
    _keys = list(table)
    cur = int(rng.choice(u, p=up))
    out = [cur]
    for _ in range(n - 1):
        if cur in table and rng.random() > backoff:
            nxt = int(rng.choice(table[cur]))
        else:
            nxt = int(rng.choice(u, p=up))
        out.append(nxt)
        cur = nxt
    return np.asarray(out)


def flush(vals):
    """сериализация без numpy-типов (json.dump падает на np.float32/NaN)."""
    if isinstance(vals, dict):
        return {str(k): flush(v) for k, v in vals.items()}
    if isinstance(vals, (list, tuple)):
        return [flush(v) for v in vals]
    if isinstance(vals, (np.floating, np.integer)):
        vals = vals.item()
    if isinstance(vals, float) and not math.isfinite(vals):
        return None
    return vals


def save(stage, payload):
    path = os.path.join(OUT, f"{stage}.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(flush(payload), f, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, path)
    print(f"ARTIFACT {path}", flush=True)
    return path


def free(model):
    del model
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------- корпус и каркас стадии

CORPUS_FALLBACK = ["prose_river", "code_loop", "list_steps", "chat_pair", "csv_table", "verse",
                   "tech_para", "repeated_block"]


def corpus_docs(n_docs=96, min_chars=400):
    """Пул документов для док-уровневых статистик. Каскад источников (все — с записью в config):
    1) HF datasets wikitext-2-raw (в Kaggle обычно доступен, тот же хаб, что и модели);
    2) Project Gutenberg по HTTPS (три зеркала);
    3) встроенные 8 текстов (тогда n=8 и критические |r| снова 0.71 — это фиксируется в артефакте).
    Возвращает (list[(name, text)], source_str).
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        docs = []
        for i, row in enumerate(ds):
            t = (row.get("text") or "").strip()
            if len(t) >= min_chars and not t.startswith("="):
                docs.append((f"wt_{i:04d}", t))
            if len(docs) >= n_docs:
                break
        if len(docs) >= min(24, n_docs):
            return docs, "hf:wikitext-2-raw/test"
    except Exception as e:
        print(f"  corpus: hf datasets недоступен ({type(e).__name__}), следующий источник", flush=True)
    import urllib.request
    for url in ["https://www.gutenberg.org/files/1342/1342-0.txt",
                "https://mirror.csclub.uwaterloo.ca/gutenberg/1/3/4/1342/1342-0.txt",
                "https://gutenberg.pglaf.org/1/3/4/1342/1342-0.txt"]:
        try:
            raw = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", "ignore")
            paras = [p.strip().replace("\n", " ") for p in raw.split("\n\n")]
            paras = [p for p in paras if len(p) >= min_chars]
            if len(paras) >= 24:
                return [(f"gb_{i:04d}", p) for i, p in enumerate(paras[:n_docs])], f"gutenberg:{url.split('/')[2]}"
        except Exception:
            continue
    return [(k, TEXTS[k]) for k in CORPUS_FALLBACK], "embedded:8"


def budget_left(t0, budget_s):
    return budget_s - (time.time() - t0)


class Stage:
    """Каркас стадии: конфиг, бюджет времени, частичные результаты, гарантированный артефакт.

    Правила, ради которых он есть:
      * артефакт пишется ВСЕГДА (даже если упало на середине) — с ошибками внутри;
      * бюджет времени проверяется ПЕРЕД каждой моделью: за 12 ч Kaggle убивает kernel без
        файлов, а `truncated: true` в артефакте говорит, что список моделей неполный;
      * sha256 файла стадии попадает в артефакт (провенанс без ручного копирования).
    """

    def __init__(self, stage, marker, budget_env=None, default_budget=3600):
        self.stage, self.marker = stage, marker
        self.t0 = time.time()
        self.budget = int(os.environ.get(budget_env or f"PHI_BUDGET_{stage.upper()}", default_budget))
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.sha = os.environ.get("PHI_STAGE_SHA", "")
        self.out = {"stage": stage, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "device": self.dev, "budget_s": self.budget, "stage_sha256_16": self.sha,
                    "torch": torch.__version__, "models": {}, "errors": {}, "truncated": False}

    def left(self):
        return self.budget - (time.time() - self.t0)

    def skip(self, why):
        print(f"  BUDGET: {why} (осталось {self.left():.0f} с из {self.budget}) — дальше не идём", flush=True)
        self.out["truncated"] = True

    def err(self, where, exc):
        msg = f"{type(exc).__name__}: {exc}"
        self.out["errors"][where] = msg
        print(f"  ERROR {where}: {msg}", flush=True)
        print("  traceback (в лог, не в артефакт):", flush=True)
        traceback.print_exc()

    def finish(self, ok=True):
        self.out["ok"] = bool(ok)
        self.out["duration_s"] = round(time.time() - self.t0, 1)
        self.out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        path = save(self.stage, self.out)
        import hashlib
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
        print(f"\nSTAGE {self.stage} duration={self.out['duration_s']}s "
              f"artifacts_sha16={h} errors={len(self.out['errors'])} truncated={self.out['truncated']}",
              flush=True)
        print(self.marker if ok else self.marker.replace("_DONE", "_FAIL"), flush=True)
        return path


def any_num(v):
    """Есть ли в структуре хоть одно число (рекурсивно)."""
    if isinstance(v, dict):
        return any(any_num(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return any(any_num(x) for x in v)
    return isinstance(v, (int, float)) and v == v


def run_stage(stage, fn):
    """Обёртка: fn(=main) -> report (если есть) -> гейт stage_has_data -> finish.
    Любое исключение -> артефакт всё равно есть, маркер FAIL.
    Гейт: ни одна модель не дала числа — это баг, а не результат: маркер FAIL
    (дыра, съевшая s2/s4 v1: артефакт-пустышка принимался за успех)."""
    try:
        fn(stage)
        rdf = globals().get("report")
        if callable(rdf):
            rdf(stage)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        stage.out.setdefault("errors", {})["fatal"] = traceback.format_exc(limit=5)
        stage.finish(ok=False)
        sys.exit(1)
    hdf = globals().get("stage_has_data")
    if hdf is not None:
        ok = bool(hdf(stage.out))
        stage.out["data_ok"] = ok
        if not ok:
            print("NO_DATA: ни одна модель не дала чисел — баг стадии, не результат", flush=True)
            stage.finish(ok=False)
            sys.exit(1)
    stage.finish()


def hidden_ctl(model, ids, pos=None, mask=None, dev="cuda"):
    """Скрытые состояния с управляемыми позициями и маской (для стадий S2/S6)."""
    ids = _as_ids(ids)
    inp = ids.unsqueeze(0).to(dev)
    kw = {}
    if mask is not None and mask.dim() == 4 and pos is None:
        # OPT (и подобные) вычисляют position_ids = cumsum(attention_mask):
        # 4D-маска [1,1,T,T] даёт мусорные индексы -> gather OOB (async-assert на GPU,
        # IndexError на CPU). Явные arange-позиции отключают вывод из маски.
        pos = torch.arange(ids.shape[-1])
    if pos is not None:
        kw["position_ids"] = pos.unsqueeze(0).to(dev)
    if mask is not None:
        kw["attention_mask"] = mask.to(dev)
    with torch.no_grad():
        o = model(input_ids=inp, output_hidden_states=True, **kw)
    sync(dev)
    return _stack_hidden(o.hidden_states), o


def window_mask(T, span, dtype=torch.float32):
    """Причинная маска со скользящим окном: токен i видит j, если 0 <= i-j < span.
    span=None — полное причинное внимание (baseline)."""
    if span is None:
        return None
    i = torch.arange(T).view(T, 1)
    j = torch.arange(T).view(1, T)
    allow = (j <= i) & ((i - j) < span)
    m = torch.zeros(1, 1, T, T, dtype=dtype)
    m.masked_fill_(~allow, torch.finfo(dtype).min)
    return m
