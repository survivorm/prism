"""STRAYED KAGGLE B2: E-3 cross-model (4B -> 0.8B) — цена inverse Gramian (G^-1) в боевом режиме.

TZ: docs/dynamic/TZ_KAGGLE_B2.md (v1.1). Машина: Kaggle TPU (v5), transformers 5.15.1, torch XLA.

Научный вопрос: какова численная цена отбрасывания G^-1 = pinv(E_S^T E_S) в кросс-модельном
режиме (E_L != E_S), где мост реально ставится? (В identity G^-1 — тавтология: gap~0 для любого J.)

Метрика (TZ §1, uniform-веса по B1; формулы = prism/bridge.py):
  corrected: J_target = (J_L @ E_L^T) @ E_S @ pinv(E_S^T E_S)  = J_L @ A_CL
  raw:       J_target = (J_L @ E_L^T) @ E_S                    = J_L @ A_CR
  random:    J_Lr = J_L @ R^T (R = 2560x2560, QR + per-column sign-lock diag(R)>=0, seed 0,
             ОДНА на все пары/слои); corrected-цепочка с J_Lr:  = J_L @ A_RL,  A_RL = R^T @ A_CL
  identity-sanity: self-corrected 0.8B (J_S vs J_S):  = J_S @ A_ID, A_ID = E_S^T E_S @ G_inv
  gap = 1 - mean_k cos(row_k(J_S), row_k(J_target)) по valid-строкам (norm>0, mask)
  Delta = gap_r - gap_c  (цена G^-1)

E — ПОЛНЫЕ эмбеддинги (v1.1): E_L [248320, 2560] fp16, E_S [248320, 1024] fp16.
«128» = только токен-сет (строки J) + uniform-веса. A-матрицы считаем чанками по 4096 строк
E (fp32-аккумуляция) — без fp32-копий E (память: TZ §4).

J-механика — ПЕРЕНОС из kaggle_kernel/kernel-exp19-tpu/exp19_destruction.py
(prefix-pass + full-pass hidden_states + decoder-pass от слоя l + 128 backward-строк).
F7 (QR sign-lock) — дословно из experiments/e01_10/exp3_ablation.py.

Позиции (jcache-конвенция, exp27b_dense.py: ids_k = input_ids[:, :S-t], t=0 = последняя):
  prefix_len = 128 - p; p in {0,1,2,3}.

Кросс-чек: J_S ядра (0.8B, L23, p=0, 8 док) vs jcache_L23_subset: max rel. diff < 1e-3.

Артефакт: /kaggle/working/results/e3_xmodel_gap.json. Лог: STARTED_AT=/STAGE:/FINISHED_AT=/
STATUS: ok|crash + финальный баннер [OK]/[FAIL] (Kaggle COMPLETE != успех).
"""
from __future__ import annotations

import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps'] +
                      ['transformers==5.15.1', 'safetensors==0.8.0'])
import transformers as _tf
_v = _tf.__version__
print(f'  [pip] transformers={_v}', flush=True)
if _v != '5.15.1':
    print(f'[FAIL] transformers pinned to 5.15.1 but got {_v}; aborting before model load', flush=True)
    sys.exit(0)

import os
os.environ["PJRT_DEVICE"] = "TPU"
os.environ.setdefault("HF_HOME", "/kaggle/working/.hf_cache")
import time, json, hashlib, traceback, glob
import contextlib
import torch
torch.set_num_threads(1)
import torch_xla.core.xla_model as xm
xdev = xm.xla_device()
device = xdev   # XLA device-object (эталон exp19): все модели/тензоры на нём; str(device)="xla:0"
WORKING = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.expanduser("~/.kaggle_test")
RES = os.path.join(WORKING, "results")
os.makedirs(RES, exist_ok=True)
print(f"[TPU] device={xdev} torch={torch.__version__} transformers={_tf.__version__}", flush=True)

STARTED = time.time()
STARTED_ISO = time.strftime('%Y-%m-%dT%H:%M:%S%z')
print(f"STARTED_AT={STARTED_ISO}", flush=True)

def log_stage(name, t0):
    print(f"STAGE: {name}  ({time.time()-t0:.1f}s, total {time.time()-STARTED:.0f}s)", flush=True)

def fail(msg):
    print(f"STATUS: crash", flush=True)
    print(f"[FAIL] {msg}", flush=True)
    try:
        print(traceback.format_exc(), flush=True)
    except Exception:
        pass
    sys.exit(0)

# ---------------------------------------------------------------------------
# Параметры (TZ §4)
# ---------------------------------------------------------------------------
LARGE = "Qwen/Qwen3.5-4B"     # 32 слоя, D_L=2560, V=248320
SMALL = "Qwen/Qwen3.5-0.8B"   # 24 слоя, D_S=1024
ANCHORS = [0, 6, 8, 12, 16, 18, 24, 30]          # 4B
WINDOWS = [0, 2, 4, 6, 9, 12, 13, 17, 18, 22]    # 0.8B
P1_VALLEY = [(0, 2), (8, 6), (16, 12), (24, 17), (30, 22)]      # E-2 valley (small_2/6/12/17/22)
P2_PROP   = [(0, 0), (6, 4), (12, 9), (18, 13), (24, 18), (30, 22)]  # E-4 proportional
PAIRS = list(dict.fromkeys(P1_VALLEY + P2_PROP))  # 10 уникальных (30->22 в обоих), порядок сохранён
DOCS_PER_DOMAIN = 2
POSM = [0, 1, 2, 3]
DOMAINS = ['wiki', 'math', 'code', 'chat']
S = 128
EXPECTED_POOL_FP = {'wiki': '0cc16ec344e2', 'math': 'e71cc282c85d',
                    'code': '209e83b1898b', 'chat': '2afac288344a'}
B_BOOT = 2000
SEED = 0
CHUNK = 4096
DT = torch.float16   # модели + E в fp16 (прецедент exp19); J и A-матрицы — fp32

INPUT = "/kaggle/input"
DS_OWNER, DS_SLUG = "voroninmichael", "prism-b2-pool"
# Kaggle монтирует датасеты в /kaggle/input/datasets/<owner>/<slug> (новая конвенция);
# legacy /kaggle/input/<slug> — fallback (проверено diag-ядром 2026-12-01).
_DS = next((c for c in (os.path.join(INPUT, "datasets", DS_OWNER, DS_SLUG),
                        os.path.join(INPUT, DS_SLUG)) if os.path.isdir(c)),
           os.path.join(INPUT, "datasets", DS_OWNER, DS_SLUG))
POOL = os.path.join(_DS, "exp27b_pool_ids_L23.pt")
U128 = os.path.join(_DS, "u128_ids.json")
JCACHE = os.path.join(_DS, "jcache_L23_subset.pt")

# ---------------------------------------------------------------------------
# Данные + STOP-гейты (до моделей)
# ---------------------------------------------------------------------------
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

t0 = time.time()
print(f"STAGE: load_data", flush=True)
pool = torch.load(POOL, map_location='cpu', weights_only=False)
pool_fp = pool['meta']['pool_fp']
if pool_fp != EXPECTED_POOL_FP:
    fail(f"pool_fp mismatch: got {pool_fp}, expected {EXPECTED_POOL_FP} (STOP до моделей)")
with open(U128) as f:
    u128_meta = json.load(f)
U128_IDS = list(u128_meta['u128_ids'])
assert len(U128_IDS) == 128, f"U128 != 128: {len(U128_IDS)}"
assert max(U128_IDS) < 248320, f"U128 id out of vocab: {max(U128_IDS)}"
jc = torch.load(JCACHE, map_location='cpu', weights_only=False)
JC_JR = jc['JR']
DOCPOS = [(dom, doc, p) for dom in DOMAINS for doc in range(DOCS_PER_DOMAIN) for p in POSM]
assert len(DOCPOS) == 32
log_stage("load_data", t0)

# ---------------------------------------------------------------------------
# J-механика (ПЕРЕНОС из exp19_destruction.py)
# ---------------------------------------------------------------------------
from transformers import AutoModelForCausalLM

def _run_prefix_pass(model, input_ids, attention_mask):
    with torch.no_grad():
        outputs = model(input_ids=input_ids[:, :-1], attention_mask=attention_mask[:, :-1],
                        use_cache=True, output_hidden_states=False)
    return outputs.past_key_values

def _deep_clone_cache(cache):
    """Deep clone cache (дословно exp19, robust к dict-статам transformers 5.15).

    Оба layer-типа молча глотают неизвестные kwargs конструктора — передавать
    keys=/conv_states= значит сбросить стейт. Поэтому атрибуты назначаем напрямую.
    Tensors (и dict'ы тензоров) — clone+detach; скаляры/flag-dict'ы — deepcopy.
    """
    import copy as _copy
    from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer

    def _cl(t):
        return t.clone().detach() if t is not None else None

    new_cache = DynamicCache()
    for idx in range(len(cache.layers)):
        layer = cache.layers[idx]
        if isinstance(layer, DynamicLayer):
            nl = DynamicLayer()
            nl.keys = _cl(layer.keys)
            nl.values = _cl(layer.values)
            nl.is_initialized = layer.is_initialized
            nl.dtype = layer.dtype
            nl.device = layer.device
            for k, v in vars(layer).items():
                if k not in vars(nl):
                    setattr(nl, k, _copy.deepcopy(v))
            new_cache.layers.append(nl)
        else:
            # GDN (LinearAttentionLayer): динамический клон ВСЕХ state-полей
            # (hardcode имён 5.15.1 ломается на других версиях/бэкендах).
            nl = LinearAttentionLayer()
            for k, v in vars(layer).items():
                if isinstance(v, torch.Tensor):
                    setattr(nl, k, _cl(v))
                elif isinstance(v, dict) and v and all(
                    isinstance(x, torch.Tensor) for x in v.values()
                ):
                    setattr(nl, k, {kk: _cl(xv) for kk, xv in v.items()})
                else:
                    setattr(nl, k, _copy.deepcopy(v))
            new_cache.layers.append(nl)
    return new_cache

@contextlib.contextmanager
def _clone_gdn_states_on_entry():
    """Clone GDN kernel state inputs at entry: read object != written object.
    (дословно exp19: без этого in-place copy_ в update_recurrent_state ломает
    autograd: "modified by an inplace operation: ... output 0 of CopyBackwards").
    """
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    except Exception:
        yield  # non-Qwen3.5 build: nothing to patch
        return

    orig_rec = mq.torch_recurrent_gated_delta_rule
    orig_conv = mq.causal_conv1d_update

    def rec(q, k, v, g, beta, initial_state, output_final_state,
            use_qk_l2norm_in_kernel=False, **kw):
        if initial_state is not None:
            initial_state = initial_state.clone()
        return orig_rec(q, k, v, g, beta, initial_state, output_final_state,
                        use_qk_l2norm_in_kernel, **kw)

    def conv(h, cs, w, b, a):
        if cs is not None:
            cs = cs.clone()
        return orig_conv(h, cs, w, b, a)

    mq.torch_recurrent_gated_delta_rule = rec
    mq.causal_conv1d_update = conv
    try:
        yield
    finally:
        mq.torch_recurrent_gated_delta_rule = orig_rec
        mq.causal_conv1d_update = orig_conv

def _build_causal_masks(text_model, text_pos, cache, x):
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    dummy_embeds = x.new_zeros(1, 1, text_model.config.hidden_size)
    mk = {"config": text_model.config, "inputs_embeds": dummy_embeds,
          "attention_mask": None, "past_key_values": cache, "position_ids": text_pos}
    return {"full_attention": create_causal_mask(**mk),
            "linear_attention": create_recurrent_attention_mask(**mk)}

def _run_decoder_pass(model, prefix_cache, h, S, layer_idx):
    cache_clone = _deep_clone_cache(prefix_cache)
    text_model = _lm_module(model)
    pos = torch.full((4, 1, 1), S - 1, dtype=torch.long, device=h.device)
    text_position_ids = pos[0]
    rope_position_ids = pos[1:]
    position_embeddings = text_model.rotary_emb(h, rope_position_ids)
    x = h
    n_layers = _n_layers(model)
    start = layer_idx + 1
    ltypes = _layer_types(model)
    causal = _build_causal_masks(text_model, text_position_ids, cache_clone, x)
    with _clone_gdn_states_on_entry():
        for i in range(start, n_layers):
            x = text_model.layers[i](x, position_embeddings=position_embeddings,
                                     attention_mask=causal[ltypes[i]],
                                     position_ids=text_position_ids,
                                     past_key_values=cache_clone)
    x = text_model.norm(x)
    return model.lm_head(x[:, -1, :])

def _compute_jacobian_rows(logits, h, token_set):
    logits_subset = logits[0, token_set]
    D = h.shape[-1]
    J = torch.zeros(len(token_set), D, device=h.device, dtype=h.dtype)
    for i in range(len(token_set)):
        grad = torch.autograd.grad(outputs=logits_subset[i], inputs=h,
                                   retain_graph=(i < len(token_set) - 1))[0]
        J[i] = grad[0, 0, :]
    return J

def _lm_module(model):
    mm = model.model
    return mm if hasattr(mm, "layers") else mm.language_model

def _n_layers(model):
    cfg = model.config
    return int(cfg.num_hidden_layers if hasattr(cfg, 'num_hidden_layers')
               else cfg.text_config.num_hidden_layers)

def _layer_types(model):
    cfg = model.config
    return list(cfg.layer_types if hasattr(cfg, 'layer_types') else cfg.text_config.layer_types)

def extract_embeddings(model):
    """ПОЛНЫЕ эмбеддинги через text model (flat + 4B-wrapper). v1.1."""
    return _lm_module(model).embed_tokens.weight.detach().to(torch.float16)

def compute_j_for_layers(model, input_ids, attention_mask, layers, token_set):
    """(doc,pos): 1 prefix-pass + 1 full-pass (hidden all layers) + per-layer decoder."""
    S_ = input_ids.shape[1]
    prefix_cache = _run_prefix_pass(model, input_ids, attention_mask)
    with torch.no_grad():
        full = model(input_ids=input_ids, attention_mask=attention_mask,
                     output_hidden_states=True, use_cache=False)
    out = {}
    model_dtype = next(model.parameters()).dtype
    for l in layers:
        h = full.hidden_states[l + 1][:, -1:, :].to(model_dtype).detach().requires_grad_(True)
        with torch.enable_grad():
            logits = _run_decoder_pass(model, prefix_cache, h, S_, l)
            J = _compute_jacobian_rows(logits, h, token_set)
        out[l] = J.float()
    return out

# ---------------------------------------------------------------------------
# F7: QR sign-lock (дословно exp3_ablation.py)
# ---------------------------------------------------------------------------
def random_orthogonal_matrix(rows, cols, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    # QR на CPU (torch_xla linalg.qr может быть не поддержан / падать в CPU), затем move на device
    M = torch.randn(rows, cols, generator=g, dtype=torch.float32)
    Q, R = torch.linalg.qr(M)
    Q = Q * torch.where(torch.diagonal(R) >= 0, 1.0, -1.0).to(Q.dtype)
    err = float((Q @ Q.T - torch.eye(rows)).abs().max())
    assert err < 1e-3, f"QR sign-lock сломан: max|QQ^T-I| = {err:.3e}"
    return Q.to(device=device, dtype=torch.float32)

def gap_metric(J_S, J_target, threshold=0.0):
    """uniform gap = 1 - mean_k cos по valid-строкам (norm > threshold, mask).
    Пустой mask -> 1.0 + False."""
    n1 = J_S.float().norm(dim=1)
    n2 = J_target.float().norm(dim=1)
    mask = (n1 > threshold) & (n2 > threshold)
    if int(mask.sum()) == 0:
        return 1.0, False
    cos = torch.nn.functional.cosine_similarity(J_S.float()[mask], J_target.float()[mask], dim=1)
    return float((1.0 - cos).mean()), True

# ---------------------------------------------------------------------------
# Provenance E: sha256 HF-safetensors файла(ов) с embed_tokens
# ---------------------------------------------------------------------------
def embedding_safetensors_sha(model_name):
    """Путь + sha256 safetensors-файл(а) с embed_tokens из HF-кэша ядра."""
    root = os.path.join(os.environ.get("HF_HOME", "~"), "hub")
    key = model_name.replace("/", "--")
    cand = sorted(glob.glob(os.path.join(root, key, "snapshots", "*")))
    if not cand:
        return None
    snap = cand[-1]
    idx = os.path.join(snap, "model.safetensors.index.json")
    target_files = set()
    if os.path.exists(idx):
        with open(idx) as f:
            weight_map = json.load(f)["weight_map"]
        for name, fn in weight_map.items():
            if "embed_tokens" in name:
                target_files.add(fn)
    if not target_files:
        target_files = {os.path.basename(p) for p in glob.glob(os.path.join(snap, "*.safetensors"))}
    out = []
    for fn in sorted(target_files):
        p = os.path.join(snap, fn)
        if os.path.exists(p):
            out.append({"file": fn, "sha256": sha256_file(p)})
    return {"snapshot": os.path.basename(snap), "files": out}

# ---------------------------------------------------------------------------
# А-матрицы (чанками, fp32-аккумуляция)
# ---------------------------------------------------------------------------
def matmul_chunks(A, B, chunk=CHUNK):
    """A [m, V] @ B [V, n] -> [m, n] fp32, чанками по V (без fp32-копий A/B).
    Чанкуется V-размер (dim 1 у A, dim 0 у B) — сумма по V."""
    m, V_ = A.shape
    n = B.shape[1]
    out = torch.zeros(m, n, device=A.device, dtype=torch.float32)
    for i in range(0, V_, chunk):
        out += A[:, i:i + chunk].float() @ B[i:i + chunk, :].float()
    return out

def main():
    t0 = time.time()
    print(f"STAGE: load_models", flush=True)
    kw = {"torch_dtype": DT, "attn_implementation": "eager"}
    m4 = AutoModelForCausalLM.from_pretrained(LARGE, **kw).to(device).eval()
    mS = AutoModelForCausalLM.from_pretrained(SMALL, **kw).to(device).eval()
    n_L = _n_layers(m4); n_S = _n_layers(mS)
    D_L = int(_lm_module(m4).config.hidden_size)
    D_S = int(_lm_module(mS).config.hidden_size)
    print(f"  4B: {n_L} layers, D_L={D_L}; 0.8B: {n_S} layers, D_S={D_S}", flush=True)
    assert n_L == 32 and n_S == 24 and D_L == 2560 and D_S == 1024, \
        f"unexpected config: n_L={n_L} n_S={n_S} D_L={D_L} D_S={D_S}"
    for l in ANCHORS: assert l < n_L, f"anchor {l} >= n_L {n_L}"
    for l in WINDOWS: assert l < n_S, f"window {l} >= n_S {n_S}"
    log_stage("load_models", t0)

    t0 = time.time()
    print(f"STAGE: embeddings_gramian", flush=True)
    E_L = extract_embeddings(m4)   # [248320, 2560] fp16 (XLA)
    E_S = extract_embeddings(mS)   # [248320, 1024] fp16 (XLA)
    assert E_L.shape == (248320, 2560), f"E_L shape {E_L.shape}"
    assert E_S.shape == (248320, 1024), f"E_S shape {E_S.shape}"
    # Грамиан + пинв + bridge — на CPU (XLA fp32/pinv неточен: G@G_inv-I = 5.7e-2 на TPU vs 1e-4 на CPU, v4-инцидент).
    # E->CPU->fp32, точная линалка, bridge-матрицы вернуть на XLA для downstream-матмулов.
    E_L_c = E_L.to("cpu").float()
    E_S_c = E_S.to("cpu").float()
    # G_inv = pinv(E_S^T E_S) [1024, 1024] (полный ранг: V > D)
    G = matmul_chunks(E_S_c.T.contiguous(), E_S_c)   # [1024, 248320]@[248320, 1024] CPU fp32
    G_inv = torch.linalg.pinv(G)                       # CPU, точный
    # sanity: G @ G_inv ~ I (CPU)
    gi_err = float((G @ G_inv - torch.eye(1024)).abs().max())
    print(f"  G@G_inv - I max = {gi_err:.2e}", flush=True)
    assert gi_err < 1e-3, f"G@G_inv != I: {gi_err:.2e}"
    # A_CR = E_L^T @ E_S [2560, 1024]; A_CL = A_CR @ G_inv; A_ID = G @ G_inv (CPU)
    A_CR = matmul_chunks(E_L_c.T.contiguous(), E_S_c)
    A_CL = A_CR @ G_inv
    A_ID = (G @ G_inv).float()
    # bridge-матрицы -> XLA для downstream (J_Lx @ A_CL и др.)
    A_CR = A_CR.to(device); A_CL = A_CL.to(device); A_ID = A_ID.to(device)
    # R (F7, ОДНА на все) + A_RL = R^T @ A_CL (оба XLA)
    R = random_orthogonal_matrix(D_L, D_L, device, seed=0)
    A_RL = R.T @ A_CL
    del E_L, E_S, E_L_c, E_S_c, G, G_inv, A_CR
    log_stage("embeddings_gramian", t0)

    t0 = time.time()
    print(f"STAGE: jacobians", flush=True)
    token_ids = torch.tensor(U128_IDS, dtype=torch.long, device=device)
    J4 = {}   # (dom,doc,p) -> {layer: [128,2560] fp32}
    JS = {}   # (dom,doc,p) -> {layer: [128,1024] fp32}
    for (dom, doc, p) in DOCPOS:
        ids = pool['ids'][dom][doc]
        assert len(ids) == S, f"{(dom, doc)}: len != {S}"
        prefix_len = S - p
        input_ids = torch.tensor(list(ids[:prefix_len]), dtype=torch.long, device=device).unsqueeze(0)
        attn = torch.ones_like(input_ids)
        J4[(dom, doc, p)] = compute_j_for_layers(m4, input_ids, attn, ANCHORS, token_ids)
        JS[(dom, doc, p)] = compute_j_for_layers(mS, input_ids, attn, WINDOWS, token_ids)
        log_stage(f"J ({dom},{doc},{p})", t0)
    log_stage("jacobians", t0)

    # --- cross-check J_S (L23, p=0, 8 док) vs jcache ---
    t0 = time.time()
    print(f"STAGE: cross_check", flush=True)
    max_rel = 0.0; n_cmp = 0
    for (dom, doc, p) in DOCPOS:
        if p != 0:
            continue
        k = (dom, doc, 0)
        if k not in JC_JR:
            continue
        J_kernel = JS[k][23].float()
        J_ref = JC_JR[k].float().to(device)   # jcache на CPU -> device для сравнения с J_kernel (XLA)
        rel = float((J_kernel - J_ref).abs().max() / (J_ref.abs().max() + 1e-8))
        max_rel = max(max_rel, rel); n_cmp += 1
    cc = {"n_compared": n_cmp, "max_rel_diff": max_rel, "pass": bool(max_rel < 1e-3 and n_cmp >= 8)}
    print(f"  cross-check: n={n_cmp}, max_rel_diff={max_rel:.2e}, pass={cc['pass']}", flush=True)
    log_stage("cross_check", t0)

    # --- метрики по парам (uniform) ---
    t0 = time.time()
    print(f"STAGE: metrics", flush=True)
    per_pair = {}
    for (lL, lS) in PAIRS:
        gc_l, gr_l, grr_l = [], [], []
        n_valid = 0
        for (dom, doc, p) in DOCPOS:
            J_Lx = J4[(dom, doc, p)][lL]
            J_Sx = JS[(dom, doc, p)][lS]
            gc, vc = gap_metric(J_Sx, J_Lx @ A_CL)
            gr, vr = gap_metric(J_Sx, J_Lx @ A_CR)
            grr, vrr = gap_metric(J_Sx, J_Lx @ A_RL)
            gc_l.append(gc); gr_l.append(gr); grr_l.append(grr)
            n_valid += int(vc and vr and vrr)
        # bootstrap CI95 Delta (unit=doc, B=2000, seed 0)
        doc_deltas = []
        for dom in DOMAINS:
            for doc in range(DOCS_PER_DOMAIN):
                dcs, drs = [], []
                for p in POSM:
                    J_Lx = J4[(dom, doc, p)][lL]
                    J_Sx = JS[(dom, doc, p)][lS]
                    gc, _ = gap_metric(J_Sx, J_Lx @ A_CL)
                    gr, _ = gap_metric(J_Sx, J_Lx @ A_CR)
                    dcs.append(gc); drs.append(gr)
                doc_deltas.append((sum(drs) / len(drs)) - (sum(dcs) / len(dcs)))
        rng = torch.Generator().manual_seed(SEED)
        boots = []
        for _ in range(B_BOOT):
            idx = torch.randint(0, len(doc_deltas), (len(doc_deltas),), generator=rng)
            boots.append(float(sum(doc_deltas[int(i)] for i in idx) / len(doc_deltas)))
        ci = [float(min(boots)), float(max(boots))]
        ci95 = [float(torch.tensor(boots).quantile(0.025)),
                float(torch.tensor(boots).quantile(0.975))]
        mean_c = sum(gc_l) / len(gc_l)
        mean_r = sum(gr_l) / len(gr_l)
        per_pair[f"{lL}->{lS}"] = {
            "gap_c": mean_c, "gap_r": mean_r,
            "gap_rand": sum(grr_l) / len(grr_l),
            "delta": mean_r - mean_c,
            "delta_ci95": ci95,
            "n_valid": n_valid,
        }
        log_stage(f"pair {lL}->{lS}", t0)
    log_stage("metrics", t0)

    # --- identity sanity (self-corrected 0.8B per window-слой) ---
    t0 = time.time()
    print(f"STAGE: identity_sanity", flush=True)
    gap_id = {}
    for lS in WINDOWS:
        vals = []
        for (dom, doc, p) in DOCPOS:
            J_Sx = JS[(dom, doc, p)][lS]
            g, _ = gap_metric(J_Sx, J_Sx @ A_ID)
            vals.append(g)
        gap_id[str(lS)] = sum(vals) / len(vals)
    log_stage("identity_sanity", t0)

    # --- per-domain (контроль) ---
    per_domain = {}
    for dom in DOMAINS:
        per_domain[dom] = {}
        for (lL, lS) in PAIRS:
            dcs, drs = [], []
            for doc in range(DOCS_PER_DOMAIN):
                for p in POSM:
                    J_Lx = J4[(dom, doc, p)][lL]
                    J_Sx = JS[(dom, doc, p)][lS]
                    gc, _ = gap_metric(J_Sx, J_Lx @ A_CL)
                    gr, _ = gap_metric(J_Sx, J_Lx @ A_CR)
                    dcs.append(gc); drs.append(gr)
            per_domain[dom][f"{lL}->{lS}"] = {
                "gap_c": sum(dcs) / len(dcs), "gap_r": sum(drs) / len(drs)}
    log_stage("per_domain", t0)

    # --- verdict (пре-рег TZ §1) ---
    print(f"STAGE: verdict", flush=True)
    max_gap_id = max(gap_id.values())
    sanity_pass = (max_gap_id < 0.01) and cc["pass"]
    n_sig = 0
    sig_pairs = []
    for (lL, lS) in P1_VALLEY:
        d = per_pair[f"{lL}->{lS}"]["delta"]
        lo, hi = per_pair[f"{lL}->{lS}"]["delta_ci95"]
        if d > 0 and lo > 0:
            n_sig += 1
            sig_pairs.append(f"{lL}->{lS}")
    if not sanity_pass:
        verdict = "VOID_sanity_fail"
        vrule = (f"sanity_pass = (max_l gap_id < 0.01) AND (cross-check max rel diff < 1e-3, n>=8). "
                 f"gap_id_max = {max_gap_id:.5f}, cross_check max_rel = {cc['max_rel_diff']:.2e}, "
                 f"n = {cc['n_compared']} — FAILED -> прогон VOID (машина сломана).")
    elif n_sig >= 3:
        verdict = "price_significant"
        vrule = (f"price_significant: на >=3 из 5 P1-valley-пар mean(Delta) CI95 не накрывает 0 и >0. "
                 f"Сработало на {n_sig}/5: {sig_pairs}.")
    else:
        verdict = "price_not_significant"
        vrule = (f"G^-1 в cross-model не несёт значимой цены: на {n_sig}/5 P1-пар "
                 f"mean(Delta) CI95 вне нуля в +стороне.")

    E_prov = {
        "4B_embedding_safetensors": embedding_safetensors_sha(LARGE),
        "0.8B_embedding_safetensors": embedding_safetensors_sha(SMALL),
    }

    artifact = {
        "machine": "e3_xmodel_gap",
        "machine_subrevision": "r6",
        "experiment": "B2 (E-3 cross-model: цена G^-1 в боевом режиме)",
        "verdict": verdict,
        "verdict_rule": vrule,
        "sanity": {"gap_id_per_window_layer": gap_id, "max_gap_id": max_gap_id,
                    "cross_check": cc, "sanity_pass": sanity_pass,
                    "G@G_inv_minus_I_max": gi_err},
        "pairs": per_pair,
        "per_domain": per_domain,
        "P1_valley": [f"{a}->{b}" for (a, b) in P1_VALLEY],
        "P2_proportional": [f"{a}->{b}" for (a, b) in P2_PROP],
        "params": {
            "large": LARGE, "small": SMALL, "n_L": n_L, "n_S": n_S,
            "D_L": D_L, "D_S": D_S, "V": 248320,
            "anchors": ANCHORS, "windows": WINDOWS,
            "N_docs": 8, "P_positions": POSM, "S": S,
            "u128_n": len(U128_IDS),
            "u128_source_sha256": u128_meta.get("source_sha256"),
            "pool_fp": pool_fp, "B_boot": B_BOOT, "seed": SEED,
            "dtype": str(DT), "threshold": 0.0,
            "weights": "uniform (B1)", "device": str(xdev),
            "E_full": True,
            "E_prov": E_prov,
        },
        "provenance": {
            "started_at": STARTED_ISO,
            "finished_at": time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            "duration_s": round(time.time() - STARTED, 1),
            "status": "ok",
            "pool_sha256": sha256_file(POOL),
            "u128_file_sha256": sha256_file(U128),
            "jcache_sha256": sha256_file(JCACHE),
            "transformers_version": _tf.__version__,
            "log_md5": None,
            "log_md5_note": "kernel stdout не доступен себе; null (TZ §5 допущение)",
        },
    }
    art_path = os.path.join(RES, "e3_xmodel_gap.json")
    with open(art_path, "w") as f:
        json.dump(artifact, f, indent=2, allow_nan=False)
    print(f"ARTIFACT: {art_path}", flush=True)
    print(f"FINISHED_AT={time.strftime('%Y-%m-%dT%H:%M:%S%z')}", flush=True)
    print(f"STATUS: ok", flush=True)
    print(f"[OK] B2 E-3 cross-model done. verdict={verdict}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        fail(f"unhandled: {e}")
