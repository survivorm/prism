"""STRAYED KAGGLE B3: E-8 SVD-свип (нужен ли полный ранг EᵀE) — 5 слоёв × N=8.

TZ: docs/dynamic/TZ_KAGGLE_B3.md (v1.1, PASS) + addendum r2.1 (docs/dynamic/TZ_KAGGLE_B3_r2_addendum.md).
Машина: Kaggle TPU (v5), transformers 5.15.1. machine_subrevision: r2.

r2 split-run (per-session TPU-лимит, B2 v6 CANCEL ~2ч10м): ОДИН исходник, две последовательные
TPU-фазы — s1 (DOCPOS[0:16] = wiki+math: 80 J + probs + чекпоинт) -> b3_J_s1.pt -> новый
датасет prism-b3-s1out -> s2 (DOCPOS[16:32] = code+chat + E_prov-гейт + sha-гейт + чекпоинт +
тайминг-гейт) -> метрики на CPU -> артефакт.
Плейсхолдеры PHASE / EXPECTED_S1_SHA / SOURCE_SHA256 подставляет gen_r2.py (в git, на Kaggle не идёт).

Научный вопрос: сохраняется ли необходимость полного ранга (n_components = D = 1024 в
truncated inverse EᵀE) в multi-layer/multi-doc режиме (5 слоёв, N=8), в отличие от
N=1, K=8, layer 0 (оригинал E-8)?

Метрика (дословно experiments/e01_10/exp8_svd_ablation.py, identity-режим J_L=J_S, E_L=E_S):
  G_k = V_k diag(1/(λ_k + 1e-12)) V_kᵀ   (top-k по eigh(EᵀE), ascending → последние k)
  J_target_k = (J @ Eᵀ) @ E @ G_k
  gap_k = weighted(1 − cos)  (probs-веса = softmax финальных логитов по 128 token_set,
          threshold=1e-6 — дословно оригиналу E-8; НЕ uniform)
n_components-сетка: {16, 32, 64, 128, 256, 512, 1024}.

E = полные эмбеддинги 0.8B [248320, 1024]; G = EᵀE [1024, 1024] полный ранг (V > D).
identity-свойство: (J Eᵀ) E (EᵀE)⁻¹ = J → gap(1024) ≈ 0 (sanity, TZ §1 п.3).

J-механика — ПЕРЕНОС из kaggle_kernel/kernel-exp19-tpu/exp19_destruction.py.
Позиции: jcache-конвенция p=0 = последняя позиция 128-окна.

Артефакт: /kaggle/working/results/e8_rank_sweep.json (s2; метрики на CPU).
s1: /kaggle/working/results/b3_J_s1.pt (J + probs + E_prov + meta). s2: b3_J_s2.pt (provenance).
Лог: STARTED_AT=/STAGE:/FINISHED_AT=/ STATUS: ok|crash|stopped_timing|stopped_sha_mismatch|
stopped_e_prov_mismatch + финальный баннер [OK]/[FAIL]/[STOP] (Kaggle COMPLETE != успех).
"""
from __future__ import annotations
import os
IS_KAGGLE = os.path.isdir("/kaggle/working")
import time, json, hashlib, traceback, glob
import contextlib
import torch
torch.set_num_threads(1)
import subprocess, sys
if IS_KAGGLE:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps'] +
                          ['transformers==5.15.1', 'safetensors==0.8.0'])
    import transformers as _tf
    _v = _tf.__version__
    print(f'  [pip] transformers={_v}', flush=True)
    if _v != '5.15.1':
        print(f'[FAIL] transformers pinned to 5.15.1 but got {_v}; aborting before model load', flush=True)
        sys.exit(0)
    os.environ["PJRT_DEVICE"] = "TPU"
    os.environ.setdefault("HF_HOME", "/kaggle/working/.hf_cache")
    import torch_xla.core.xla_model as xm
    xdev = xm.xla_device()
    print(f"[TPU] device={xdev} torch={torch.__version__} transformers={_tf.__version__}", flush=True)
else:
    # Local-режим (смоки: импорт метрик-фазы на CPU) — без pip/XLA.
    import transformers as _tf
    xdev = torch.device("cpu")
    print(f"[LOCAL-CPU] device={xdev} torch={torch.__version__} transformers={_tf.__version__}", flush=True)
device = xdev   # XLA device-object (эталон exp19): все модели/тензоры на нём; str(device)="xla:0"
WORKING = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.expanduser("~/.kaggle_test")
RES = os.path.join(WORKING, "results")
os.makedirs(RES, exist_ok=True)

STARTED = time.time()
STARTED_ISO = time.strftime('%Y-%m-%dT%H:%M:%S%z')
print(f"STARTED_AT={STARTED_ISO}", flush=True)

def log_stage(name, t0):
    dt = time.time() - t0
    print(f"STAGE: {name}  ({dt:.1f}s, total {time.time()-STARTED:.0f}s)", flush=True)

def fail(msg):
    print(f"STATUS: crash", flush=True)
    print(f"[FAIL] {msg}", flush=True)
    try:
        print(traceback.format_exc(), flush=True)
    except Exception:
        pass
    sys.exit(0)

# ---------------- Параметры (TZ §4) ----------------
SMALL = "Qwen/Qwen3.5-0.8B"   # 24 слоя, D=1024, V=248320
LAYERS = [0, 6, 12, 18, 22]   # 5 слоёв (0 = оригинал E-8)
NCOMP = [16, 32, 64, 128, 256, 512, 1024]
DOCS_PER_DOMAIN = 2           # N=8
POSM = [0, 1, 2, 3]           # P=4
DOMAINS = ['wiki', 'math', 'code', 'chat']
S = 128
EXPECTED_POOL_FP = {'wiki': '0cc16ec344e2', 'math': 'e71cc282c85d',
                    'code': '209e83b1898b', 'chat': '2afac288344a'}
B_BOOT = 2000
SEED = 0
THRESH = 1e-6                 # порог mask — дословно exp8
DT = torch.float16

# r2 split-run (addendum r2.1 §2): генератор gen_r2.py подставляет литералы.
PHASE = "s2"                     # gen_r2.py: "s1" | "s2"
EXPECTED_S1_SHA = "0000000000000000000000000000000000000000000000000000000000000000"  # s2: sha256 b3_J_s1.pt (оператор при генерации); s1: не используется
SOURCE_SHA256 = "622cd789feaae7a1bf8f45dfa4d517c5b62b56b37cff5b17c04515f4c5d640c0"      # gen_r2.py: sha256 исходника exp8_svd.py (инжекция)
METRIC_THREADS = 4          # s2-метрики на CPU (addendum §2): torch.set_num_threads(4)
TIMING_GATE_S = 6600.0      # 1h50m: predicted_phase = per_docpos*16 > gate -> чистый STOP (addendum §2)
S1_OUT = os.path.join(RES, "b3_J_s1.pt")
S2_OUT = os.path.join(RES, "b3_J_s2.pt")
S1_PARTIAL = os.path.join(RES, "b3_J_s1_partial.pt")
S2_PARTIAL = os.path.join(RES, "b3_J_s2_partial.pt")

INPUT = "/kaggle/input"
DS_OWNER, DS_SLUG = "voroninmichael", "prism-b2-pool"
# Kaggle монтирует датасеты в /kaggle/input/datasets/<owner>/<slug> (новая конвенция);
# legacy /kaggle/input/<slug> — fallback (проверено diag-ядром 2026-12-01).
_DS = next((c for c in (os.path.join(INPUT, "datasets", DS_OWNER, DS_SLUG),
                        os.path.join(INPUT, DS_SLUG)) if os.path.isdir(c)),
           os.path.join(INPUT, "datasets", DS_OWNER, DS_SLUG))
POOL = os.path.join(_DS, "exp27b_pool_ids_L23.pt")
U128 = os.path.join(_DS, "u128_ids.json")
# s2: b3_J_s1.pt из НОВОГО датасета prism-b3-s1out (addendum r2.1 §2, оператор)
DS_OWNER_3, DS_SLUG_3 = "voroninmichael", "prism-b3-s1out"
_DS3 = next((c for c in (os.path.join(INPUT, "datasets", DS_OWNER_3, DS_SLUG_3),
                         os.path.join(INPUT, DS_SLUG_3)) if os.path.isdir(c)),
            os.path.join(INPUT, "datasets", DS_OWNER_3, DS_SLUG_3))
S1_DS = os.path.join(_DS3, "b3_J_s1.pt")

# ---------------- Данные + STOP-гейты (до моделей) ----------------
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def load_data():
    """Pool/u128 + STOP-гейты (до моделей — порядок как в r1)."""
    t0 = time.time()
    print(f"STAGE: load_data", flush=True)
    pool = torch.load(POOL, map_location='cpu', weights_only=False)
    pool_fp = pool['meta']['pool_fp']
    if pool_fp != EXPECTED_POOL_FP:
        fail(f"pool_fp mismatch: got {pool_fp}, expected {EXPECTED_POOL_FP} (STOP до моделей)")
    with open(U128) as f:
        u128_meta = json.load(f)
    U128_IDS = list(u128_meta['u128_ids'])
    assert len(U128_IDS) == 128 and max(U128_IDS) < 248320
    DOCPOS = [(dom, doc, p) for dom in DOMAINS for doc in range(DOCS_PER_DOMAIN) for p in POSM]
    assert len(DOCPOS) == 32
    log_stage("load_data", t0)
    return {"pool": pool, "pool_fp": pool_fp, "u128_meta": u128_meta,
            "U128_IDS": U128_IDS, "DOCPOS": DOCPOS}

# ---------------- J-механика (ПЕРЕНОС из exp19) ----------------
from transformers import AutoModelForCausalLM

def _run_prefix_pass(model, input_ids, attention_mask):
    with torch.no_grad():
        outputs = model(input_ids=input_ids[:, :-1], attention_mask=attention_mask[:, :-1],
                        use_cache=True, output_hidden_states=False)
    return outputs.past_key_values

def _deep_clone_cache(cache):
    """Deep clone cache (дословно exp19, robust к dict-статам transformers 5.15).
    Атрибуты назначаем напрямую (kwargs конструктора молча глотаются).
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
    """Clone GDN kernel state inputs at entry: read object != written object
    (дословно exp19: без этого in-place copy_ ломает autograd)."""
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    except Exception:
        yield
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
    text_position_ids = pos[0]; rope_position_ids = pos[1:]
    position_embeddings = text_model.rotary_emb(h, rope_position_ids)
    x = h
    n_layers = _n_layers(model); start = layer_idx + 1
    ltypes = _layer_types(model)
    causal = _build_causal_masks(text_model, text_position_ids, cache_clone, x)
    with _clone_gdn_states_on_entry():
        for i in range(start, n_layers):
            x = text_model.layers[i](x, position_embeddings=position_embeddings,
                                     attention_mask=causal[ltypes[i]],
                                     position_ids=text_position_ids, past_key_values=cache_clone)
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
    return int(cfg.num_hidden_layers if hasattr(cfg, 'num_hidden_layers') else cfg.text_config.num_hidden_layers)

def _layer_types(model):
    cfg = model.config
    return list(cfg.layer_types if hasattr(cfg, 'layer_types') else cfg.text_config.layer_types)

def extract_embeddings(model):
    return _lm_module(model).embed_tokens.weight.detach().to(torch.float32)

def gap_truncated(J, G, G_k, probs, threshold=THRESH):
    """TZ §1: J_target_k = (J @ Eᵀ) @ E @ G_k; (J @ Eᵀ) @ E ≡ J @ (Eᵀ E) = J @ G
    (та же формула, другая ассоциация — r2: метрики на CPU, E в метриках не нужен;
    fp32 ULP-разница ~1e-7, addendum §2). дословно exp8_svd_ablation.jacobian_bridge_...
    (identity: J_L=J_S=J, E_L=E_S=E); gap = weighted(1−cos) по probs, mask norm>threshold."""
    J_target = J.float() @ G @ G_k       # [128, 1024] (J @ Eᵀ) @ E @ G_k = J @ G @ G_k
    n1 = J.float().norm(dim=1); n2 = J_target.float().norm(dim=1)
    mask = (n1 > threshold) & (n2 > threshold)
    if int(mask.sum()) == 0:
        return 1.0, False
    cos = torch.nn.functional.cosine_similarity(J.float()[mask], J_target.float()[mask], dim=1)
    w = probs[mask]; w = w / (w.sum() + 1e-8)
    return float((w * (1.0 - cos)).sum()), True

def embedding_safetensors_sha(model_name):
    """Provenance: путь + sha256 safetensors-файл(а) с embed_tokens из HF-кэша ядра (как в B2 r7)."""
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
# r2 split-run (addendum r2.1): helpers
# ---------------------------------------------------------------------------
def script_sha256_self():
    """Self-hash: sha256 /kaggle/src/script.py, посчитан ЯДРОМ в рантайме (не инъекция)."""
    p = "/kaggle/src/script.py"
    if os.path.isfile(p):
        return sha256_file(p)
    return "unavailable_local"

def _atomic_save(store, path):
    """tmp + rename (атомарно): защита от килла в середине записи (addendum §2)."""
    tmp = path + ".tmp"
    torch.save(store, tmp)
    os.replace(tmp, path)

def load_model():
    t0 = time.time()
    print(f"STAGE: load_model", flush=True)
    kw = {"torch_dtype": DT, "attn_implementation": "eager"}
    mS = AutoModelForCausalLM.from_pretrained(SMALL, **kw).to(device).eval()
    n_S = _n_layers(mS)
    D = int(_lm_module(mS).config.hidden_size)
    print(f"  0.8B: {n_S} layers, D={D}", flush=True)
    assert n_S == 24 and D == 1024, f"unexpected config: n_S={n_S} D={D}"
    for l in LAYERS: assert l < n_S
    log_stage("load_model", t0)
    return mS, n_S, D

def gramian_eigh_stage(mS):
    """E (fp32) + грамиан/eigh/Gk — CPU (r1-фикс: XLA fp32 неточен).
    r2: Gk остаётся на CPU (s1: в J-цикле не нужен; s2: метрики на CPU).
    Возвращает (G, Gk, E_prov): G — для factored-метрик (J @ G @ G_k)."""
    t0 = time.time()
    print(f"STAGE: gramian_eigh", flush=True)
    E = extract_embeddings(mS)          # [248320, 1024] fp32 (XLA)
    E_c = E.to("cpu").contiguous()
    G = E_c.T @ E_c                     # [1024, 1024] CPU fp32, полный ранг
    eigvals, eigvecs = torch.linalg.eigh(G)   # ascending
    Gk = {}
    for k in NCOMP:
        idx = torch.arange(len(eigvals) - k, len(eigvals))
        vk = eigvecs[:, idx]
        dinv = 1.0 / (eigvals[idx] + 1e-12)
        Gk[k] = (vk * dinv) @ vk.T      # [1024, 1024] CPU fp32
    del E, E_c, eigvals, eigvecs
    log_stage("gramian_eigh", t0)
    E_prov = embedding_safetensors_sha(SMALL)
    # NOTE-2 fix: гейт не должен деградировать до None==None при пустом HF-кэше
    if E_prov is None or not E_prov.get("files"):
        fail(f"E_prov пуст (HF-кэш недоступен?): {E_prov!r} — STOP до J")
    return G, Gk, E_prov

def j_stage_s(mS, data, pairs, checkpoint_path=None, timing_gate_s=None, extra_store=None):
    """J [128,1024] (5 слоёв) + probs (softmax финальных логитов по 128 token,
    общие для слоёв — TZ §4) для заданных (doc,pos) — CPU fp32 (для сохранения).
    checkpoint_path: атомарная перезапись после КАЖДОГО (docpos) — накопленный
    store {J, probs} + extra_store (статичные части финального файла, addendum §2).
    timing_gate_s: после первых 4 (docpos): elapsed от jacobians-старта;
    predicted = per_docpos*16 > gate -> чекпоинт (уже записан) + чистый STOP.
    """
    t0 = time.time()
    print(f"STAGE: jacobians ({len(pairs)} docpos)", flush=True)
    token_ids = torch.tensor(data["U128_IDS"], dtype=torch.long, device=device)
    J = {}     # (dom,doc,p) -> {l: [128,1024] fp32 CPU}
    probs = {} # (dom,doc,p) -> [128] fp32 CPU
    for i, (dom, doc, p) in enumerate(pairs):
        ids = data['pool']['ids'][dom][doc]
        assert len(ids) == S, f"{(dom, doc)}: len != {S}"
        prefix_len = S - p
        input_ids = torch.tensor(ids[:prefix_len], dtype=torch.long, device=device).unsqueeze(0)
        attn = torch.ones_like(input_ids)
        prefix_cache = _run_prefix_pass(mS, input_ids, attn)
        with torch.no_grad():
            full = mS(input_ids=input_ids, attention_mask=attn,
                      output_hidden_states=True, use_cache=False)
        # финальные логиты -> probs по 128 token (общие для всех слоёв, TZ §4)
        with torch.no_grad():
            logits = full.logits[0]                      # [V]
            pr = torch.softmax(logits[token_ids], dim=-1).float().cpu()
        J[(dom, doc, p)] = {}
        for l in LAYERS:
            h = full.hidden_states[l + 1][:, -1:, :].to(DT).detach().requires_grad_(True)
            with torch.enable_grad():
                lg = _run_decoder_pass(mS, prefix_cache, h, prefix_len, l)
                J[(dom, doc, p)][l] = _compute_jacobian_rows(lg, h, token_ids).float().cpu()
            del h, lg
        probs[(dom, doc, p)] = pr
        log_stage(f"docpos ({dom},{doc},{p}) [{i+1}/{len(pairs)}]", t0)
        if checkpoint_path is not None:
            store = {"J": J, "probs": probs}
            if extra_store is not None:
                store.update(extra_store)
            _atomic_save(store, checkpoint_path)
        if timing_gate_s is not None and i == 3:
            per_docpos = (time.time() - t0) / 4.0
            predicted = per_docpos * 16.0
            if predicted > timing_gate_s:
                print(f"[STOP] timing gate: per_docpos={per_docpos:.1f}s, "
                      f"predicted_phase={predicted:.0f}s > {timing_gate_s:.0f}s (1h50m)", flush=True)
                print(f"  checkpoint saved: {checkpoint_path} (4 docpos)", flush=True)
                print(f"FINISHED_AT={time.strftime('%Y-%m-%dT%H:%M:%S%z')}", flush=True)
                print("STATUS: stopped_timing", flush=True)
                print("[STOP] чистый стоп до оставшихся docpos (per-session TPU-лимит)", flush=True)
                sys.exit(0)
    log_stage("jacobians", t0)
    return J, probs

def run_metrics(J, probs, G, Gk, E_prov, data, s1_meta, s2_meta, s2_pt_sha, n_S, D, V, s1_u128_meta):
    """Метрики на CPU (r2, addendum §2): fp32, torch.set_num_threads(4).
    gap_k (weighted 1−cos, probs-веса, mask 1e-6) по ВСЕМ 32 (doc,pos) из store
    (J s1 + J s2) -> bootstrap (B=2000, seed 0, unit=док) -> sanity gap(1024)<0.1
    -> verdict (TZ §1, value-independent). Возвращает dict артефакта (пишет s2-ядро)."""
    torch.set_num_threads(METRIC_THREADS)
    t0 = time.time()
    print(f"STAGE: gaps", flush=True)
    DOCPOS = data["DOCPOS"]
    per_layer_nc = {l: {k: [] for k in NCOMP} for l in LAYERS}
    for (dom, doc, p) in DOCPOS:
        pr = probs[(dom, doc, p)]
        for l in LAYERS:
            Jx = J[(dom, doc, p)][l]
            for k in NCOMP:
                g, ok = gap_truncated(Jx, G, Gk[k], pr, THRESH)
                per_layer_nc[l][k].append(g)
        log_stage(f"gaps ({dom},{doc},{p})", t0)
    log_stage("gaps", t0)

    t0 = time.time()
    print(f"STAGE: bootstrap", flush=True)
    rng = torch.Generator().manual_seed(SEED)
    n_docs = 8
    doc_keys = [(dom, doc) for dom in DOMAINS for doc in range(DOCS_PER_DOMAIN)]
    docpos_index = {dp: i for i, dp in enumerate(DOCPOS)}
    sweep = {}
    for l in LAYERS:
        sweep[str(l)] = {}
        for k in NCOMP:
            mean = float(torch.tensor(per_layer_nc[l][k]).mean())
            # doc-level means: по 4 позиции на док -> 8 значений (bootstrap unit=doc)
            dm = []
            for (dom, doc) in doc_keys:
                vals = [per_layer_nc[l][k][docpos_index[(dom, doc, p)]] for p in POSM]
                dm.append(sum(vals) / len(vals))
            dm_t = torch.tensor(dm)
            boots = []
            for _ in range(B_BOOT):
                idx = torch.randint(0, n_docs, (n_docs,), generator=rng)
                boots.append(float(dm_t[idx].mean()))
            ci = torch.tensor(boots).quantile(torch.tensor([0.025, 0.975])).tolist()
            sweep[str(l)][str(k)] = {"mean": mean, "ci95": ci}
    log_stage("bootstrap", t0)

    # ---- sanity: gap(1024) per layer ~ 0 (identity-свойство) ----
    sanity = {str(l): sweep[str(l)]['1024']['mean'] for l in LAYERS}
    sanity_ok = all(v < 0.1 for v in sanity.values())

    # ---- verdict (пре-рег TZ §1) ----
    def ci_overlap(a, b):
        return not (a[1] < b[0] or b[1] < a[0])
    full_rank_needed = {}
    for l in LAYERS:
        g1024 = sweep[str(l)]['1024']
        ok = True
        for k in [16, 32, 64, 128, 256, 512]:
            gk = sweep[str(l)][str(k)]
            if not (g1024['mean'] < gk['mean'] - 0.05):
                ok = False
            if ci_overlap(g1024['ci95'], gk['ci95']):
                ok = False
        full_rank_needed[str(l)] = ok
    n_needed = sum(full_rank_needed.values())
    if not sanity_ok:
        verdict = "VOID_sanity_fail"
        vrule = f"sanity: gap(1024) обязан быть < 0.1 (identity-свойство). Получено: {sanity} — VOID + диагностика."
    elif n_needed >= 3:
        verdict = "full_rank_needed"
        vrule = f"нужен полный ранг: full_rank_needed на {n_needed}/5 слоях (>=3). {full_rank_needed}"
    elif n_needed <= 1:
        verdict = "full_rank_not_needed"
        vrule = f"нужен НЕ полный ранг: full_rank_needed на {n_needed}/5 слоях (<=1). {full_rank_needed}"
    else:
        verdict = "layer_dependent"
        vrule = f"зависит от слоя: full_rank_needed на {n_needed}/5 слоях. {full_rank_needed}"

    artifact = {
        "machine": "e8_rank_sweep",
        "machine_subrevision": "r2",
        "experiment": "B3 (E-8: полный ранг, слой-свип 5 слоёв × N=8)",
        "verdict": verdict,
        "verdict_rule": vrule,
        "sweep": sweep,
        "full_rank_needed_per_layer": full_rank_needed,
        "sanity": {"gap1024_per_layer": sanity, "ok": sanity_ok,
                    "note": "identity-свойство: (J Eᵀ) E (EᵀE)⁻¹ = J → gap(1024) ≈ 0"},
        "params": {"model": SMALL, "n_layers": n_S, "D": D, "V": V,
                    "layers": LAYERS, "n_components": NCOMP,
                    "N_docs": 8, "P_positions": POSM, "S": S,
                    "weights": "probs (softmax финальных логитов, exp8)",
                    "threshold": THRESH, "pool_fp": data["pool_fp"],
                    "u128_sha256": s1_u128_meta.get("source_sha256"),  # из s1.pt (совпадает с mounted)
                    "B_boot": B_BOOT, "seed": SEED, "dtype": str(DT),
                    "device": str(xdev), "metrics_device": "cpu",
                    "transformers_version": s2_meta["transformers_version"],
                    "E_prov": E_prov},
        "provenance": {
            "started_at": s1_meta["started_at"],     # старт s1 (addendum §2)
            "finished_at": s2_meta["finished_at"],   # финиш s2
            "duration_s": round(s1_meta["duration_s"] + s2_meta["duration_s"], 1),
            "duration_note": "sum(s1, s2) — queue-время НЕ входит (отдельно, note)",
            "status": "ok",
            "pool_sha256": sha256_file(POOL),        # s2 считает сам из своего mounted prism-b2-pool
            "u128_file_sha256": sha256_file(U128),
            "log_md5": None, "log_md5_note": "kernel stdout не доступен себе; null (TZ §5)",
            "split_run": {
                "s1": {
                    "started_at": s1_meta["started_at"],
                    "finished_at": s1_meta["finished_at"],
                    "duration_s": s1_meta["duration_s"],
                    "script_sha256_self": s1_meta["script_sha256_self"],
                    "source_sha256": s1_meta["source_sha256"],
                    "sha256": EXPECTED_S1_SHA,   # sha b3_J_s1.pt (оператор: SHA_S1)
                },
                "s2": {
                    "started_at": s2_meta["started_at"],
                    "finished_at": s2_meta["finished_at"],
                    "duration_s": s2_meta["duration_s"],
                    "script_sha256_self": s2_meta["script_sha256_self"],
                    "source_sha256": s2_meta["source_sha256"],
                    "sha256": s2_pt_sha,         # self-calc
                },
            },
        },
    }
    return artifact

def main():
    self_hash = script_sha256_self()
    data = load_data()   # pool_fp STOP-гейт — до моделей (порядок r1 сохранён)
    if PHASE == "s1":
        mS, n_S, D = load_model()
        G, Gk, E_prov = gramian_eigh_stage(mS)
        t_j = time.time()
        extra = {"E_prov": E_prov, "pool_fp": data["pool_fp"], "u128_meta": data["u128_meta"]}
        J, probs = j_stage_s(mS, data, data["DOCPOS"][:16],
                             checkpoint_path=S1_PARTIAL, timing_gate_s=TIMING_GATE_S,
                             extra_store=extra)
        finished = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        s1_meta = {
            "phase": "s1",
            "started_at": STARTED_ISO,
            "finished_at": finished,
            "duration_s": round(time.time() - STARTED, 1),
            "script_sha256_self": self_hash,
            "source_sha256": SOURCE_SHA256,
            "transformers_version": _tf.__version__,
        }
        store = {
            "J": J, "probs": probs,
            "E_prov": E_prov,
            "pool_fp": data["pool_fp"],
            "u128_meta": data["u128_meta"],
            "timing": {"j_t0_offset_s": round(t_j - STARTED, 1),
                        "j_elapsed_s": round(time.time() - t_j, 1),
                        "n_done": 16},
            "phase_meta": s1_meta,
        }
        _atomic_save(store, S1_OUT)
        print(f"SAVED: {S1_OUT} ({os.path.getsize(S1_OUT) / 1e6:.1f} MB)", flush=True)
        print(f"FINISHED_AT={finished}", flush=True)
        print("STATUS: ok", flush=True)
        print(f"[OK] B3 r2 s1 done: 16 docpos x 5 слоёв -> {S1_OUT}", flush=True)
    elif PHASE == "s2":
        # s1-store из датасета prism-b3-s1out — sha256-гейт ДО J-расчёта (addendum §2/§4)
        t0 = time.time()
        print(f"STAGE: load_s1", flush=True)
        if not os.path.isfile(S1_DS):
            fail(f"b3_J_s1.pt not found in dataset mount: {S1_DS} (STOP до J-расчёта)")
        got = sha256_file(S1_DS)
        if got != EXPECTED_S1_SHA:
            print(f"FINISHED_AT={time.strftime('%Y-%m-%dT%H:%M:%S%z')}", flush=True)
            print("STATUS: stopped_sha_mismatch", flush=True)
            print(f"[STOP] b3_J_s1.pt sha256 mismatch: got {got}, expected {EXPECTED_S1_SHA} "
                  f"— STOP до J-расчёта", flush=True)
            sys.exit(0)
        s1_store = torch.load(S1_DS, map_location='cpu', weights_only=False)
        log_stage("load_s1", t0)
        mS, n_S, D = load_model()
        G, Gk, E_prov = gramian_eigh_stage(mS)
        # E_prov-гейт (addendum §2): должен совпадать с E_prov из s1.pt — иначе STOP до J-расчёта
        if E_prov != s1_store["E_prov"]:
            print(f"FINISHED_AT={time.strftime('%Y-%m-%dT%H:%M:%S%z')}", flush=True)
            print("STATUS: stopped_e_prov_mismatch", flush=True)
            print("[STOP] E_prov mismatch (s2 vs s1.pt) — STOP до J-расчёта", flush=True)
            sys.exit(0)
        Jb, probs_b = j_stage_s(mS, data, data["DOCPOS"][16:],
                                checkpoint_path=S2_PARTIAL, timing_gate_s=TIMING_GATE_S,
                                extra_store={"E_prov": E_prov, "pool_fp": data["pool_fp"],
                                             "u128_meta": data["u128_meta"]})
        s2_meta = {
            "phase": "s2",
            "started_at": STARTED_ISO,
            "finished_at": time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            "duration_s": round(time.time() - STARTED, 1),
            "script_sha256_self": self_hash,
            "source_sha256": SOURCE_SHA256,
            "transformers_version": _tf.__version__,
        }
        _atomic_save({"J": Jb, "probs": probs_b, "phase_meta": s2_meta}, S2_OUT)
        s2_pt_sha = sha256_file(S2_OUT)
        print(f"SAVED: {S2_OUT} ({os.path.getsize(S2_OUT) / 1e6:.1f} MB) sha256={s2_pt_sha[:16]}...", flush=True)
        # метрики на CPU: все J (s1 + s2), E/G/Gk — пересчитаны в s2 (addendum §2)
        J = {**s1_store["J"], **Jb}
        probs = {**s1_store["probs"], **probs_b}
        # NOTE-3 fix: config может быть композитным (text_config) — fallback на lm-модуль
        V = int(getattr(mS.config, "vocab_size", None) or _lm_module(mS).config.vocab_size)
        artifact = run_metrics(J, probs, G, Gk, E_prov, data,
                               s1_store["phase_meta"], s2_meta, s2_pt_sha,
                               n_S, D, V, s1_store["u128_meta"])
        art_path = os.path.join(RES, "e8_rank_sweep.json")
        with open(art_path, "w") as f:
            json.dump(artifact, f, indent=2, allow_nan=False)
        print(f"ARTIFACT: {art_path}", flush=True)
        print(f"FINISHED_AT={s2_meta['finished_at']}", flush=True)
        print("STATUS: ok", flush=True)
        print(f"[OK] B3 r2 s2 done. verdict={artifact['verdict']}", flush=True)
    else:
        fail(f"unknown PHASE: {PHASE!r} (gen_r2.py: s1|s2)")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        fail(f"unhandled: {e}")
