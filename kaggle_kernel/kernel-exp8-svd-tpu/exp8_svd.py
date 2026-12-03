"""STRAYED KAGGLE B3: E-8 SVD-свип (нужен ли полный ранг EᵀE) — 5 слоёв × N=8.

TZ: docs/dynamic/TZ_KAGGLE_B3.md (v1.0). Машина: Kaggle TPU (v5), transformers 5.15.1.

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

Артефакт: /kaggle/working/results/e8_rank_sweep.json. Лог: STARTED_AT=/STAGE:/FINISHED_AT=/
STATUS: + [OK]/[FAIL].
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
import time, json, hashlib, traceback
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

INPUT = "/kaggle/input"
DS_OWNER, DS_SLUG = "voroninmichael", "prism-b2-pool"
# Kaggle монтирует датасеты в /kaggle/input/datasets/<owner>/<slug> (новая конвенция);
# legacy /kaggle/input/<slug> — fallback (проверено diag-ядром 2026-12-01).
_DS = next((c for c in (os.path.join(INPUT, "datasets", DS_OWNER, DS_SLUG),
                        os.path.join(INPUT, DS_SLUG)) if os.path.isdir(c)),
           os.path.join(INPUT, "datasets", DS_OWNER, DS_SLUG))
POOL = os.path.join(_DS, "exp27b_pool_ids_L23.pt")
U128 = os.path.join(_DS, "u128_ids.json")

# ---------------- Данные + STOP-гейты (до моделей) ----------------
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
assert len(U128_IDS) == 128 and max(U128_IDS) < 248320
DOCPOS = [(dom, doc, p) for dom in DOMAINS for doc in range(DOCS_PER_DOMAIN) for p in POSM]
assert len(DOCPOS) == 32
log_stage("load_data", t0)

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

def gap_truncated(J, E, G_k, probs, threshold=THRESH):
    """dословно exp8_svd_ablation.jacobian_bridge_truncated_svd (identity: J_L=J_S=J, E_L=E_S=E).
    J_target = (J @ Eᵀ) @ E @ G_k; gap = weighted(1−cos) по probs, mask norm>threshold."""
    J_proj = J.float() @ E.float().T          # [128, 248320]
    J_target = J_proj @ E.float() @ G_k       # [128, 1024]
    n1 = J.float().norm(dim=1); n2 = J_target.float().norm(dim=1)
    mask = (n1 > threshold) & (n2 > threshold)
    if int(mask.sum()) == 0:
        return 1.0, False
    cos = torch.nn.functional.cosine_similarity(J.float()[mask], J_target.float()[mask], dim=1)
    w = probs[mask]; w = w / (w.sum() + 1e-8)
    return float((w * (1.0 - cos)).sum()), True

def main():
    t0 = time.time()
    print(f"STAGE: load_model", flush=True)
    kw = {"torch_dtype": DT, "attn_implementation": "eager"}
    mS = AutoModelForCausalLM.from_pretrained(SMALL, **kw).to(device).eval()
    n_S = _n_layers(mS)
    print(f"  0.8B: {n_S} layers, D={_lm_module(mS).config.hidden_size}", flush=True)
    assert n_S == 24
    for l in LAYERS: assert l < n_S
    log_stage("load_model", t0)

    t0 = time.time()
    print(f"STAGE: gramian_eigh", flush=True)
    E = extract_embeddings(mS)          # [248320, 1024] fp32 (на device, для downstream J@E.T)
    # Грамиан на CPU (XLA fp32 неточен, прецедент B2 v4: G@G_inv-I 5.7e-2 vs 1e-4) — точный G для eigh
    G = E.to("cpu").T @ E.to("cpu")     # [1024, 1024] CPU fp32, полный ранг
    # eigh на CPU, Gk вернуть на device
    eigvals, eigvecs = torch.linalg.eigh(G)   # ascending
    Gk = {}
    for k in NCOMP:
        idx = torch.arange(len(eigvals) - k, len(eigvals))
        vk = eigvecs[:, idx]
        dinv = 1.0 / (eigvals[idx] + 1e-12)
        Gk[k] = ((vk * dinv) @ vk.T).to(device)       # [1024, 1024] на device
    del eigvals, eigvecs
    log_stage("gramian_eigh", t0)

    t0 = time.time()
    print(f"STAGE: jacobians+metrics", flush=True)
    token_ids = torch.tensor(U128_IDS, dtype=torch.long, device=device)
    # per (layer, nc): список gap по 32 (doc,pos); doc-level: mean по 4 позиции (8 док)
    per_layer_nc = {l: {k: [] for k in NCOMP} for l in LAYERS}
    timing = {"n_done": 0, "t0": time.time()}
    for (dom, doc, p) in DOCPOS:
        ids = pool['ids'][dom][doc]
        assert len(ids) == S
        prefix_len = S - p
        input_ids = torch.tensor(ids[:prefix_len], dtype=torch.long, device=device).unsqueeze(0)
        attn = torch.ones_like(input_ids)
        prefix_cache = _run_prefix_pass(mS, input_ids, attn)
        with torch.no_grad():
            full = mS(input_ids=input_ids, attention_mask=attn, output_hidden_states=True, use_cache=False)
        # финальные логиты -> probs по 128 token (общие для всех слоёв, TZ §4)
        with torch.no_grad():
            logits = full.logits[0]                      # [V]
            probs = torch.softmax(logits[token_ids], dim=-1).float()  # [128]
        for l in LAYERS:
            h = full.hidden_states[l + 1][:, -1:, :].to(DT).detach().requires_grad_(True)
            with torch.enable_grad():
                lg = _run_decoder_pass(mS, prefix_cache, h, prefix_len, l)
                J = _compute_jacobian_rows(lg, h, token_ids).float().to(device)
            for k in NCOMP:
                g, ok = gap_truncated(J, E, Gk[k], probs, THRESH)
                per_layer_nc[l][k].append(g)
            del h, lg, J
        timing["n_done"] += 1
        if timing["n_done"] == 4:
            # TZ-ревью B3 M2: timing-прогноз после первых 4 (док,pos); > 8 ч -> STOP
            elapsed = time.time() - timing["t0"]
            per_docpos = elapsed / 4.0
            total_pred = per_docpos * len(DOCPOS)
            print(f"  TIMING: {per_docpos:.1f} s/docpos (5 J/docpos), "
                  f"predicted total = {total_pred/3600:.2f} h", flush=True)
            if total_pred > 8 * 3600:
                fail(f"timing > 8ч (predicted {total_pred/3600:.1f} h, {per_docpos:.0f} s/docpos) "
                     f"— STOP + CANCEL, ревизия с P=2 (TZ §4)")
        log_stage(f"docpos ({dom},{doc},{p})", time.time())
    log_stage("jacobians+metrics", t0)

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

    # ---- sanity: gap(1024) per layer ~ 0 ----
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
        "machine_subrevision": "r1",
        "experiment": "B3 (E-8: полный ранг, слой-свип 5 слоёв × N=8)",
        "verdict": verdict,
        "verdict_rule": vrule,
        "sweep": sweep,
        "full_rank_needed_per_layer": full_rank_needed,
        "sanity": {"gap1024_per_layer": sanity, "ok": sanity_ok,
                    "note": "identity-свойство: (J Eᵀ) E (EᵀE)⁻¹ = J → gap(1024) ≈ 0"},
        "params": {"model": SMALL, "n_layers": n_S, "D": int(_lm_module(mS).config.hidden_size),
                    "V": int(E.shape[0]), "layers": LAYERS, "n_components": NCOMP,
                    "N_docs": 8, "P_positions": POSM, "S": S, "weights": "probs (softmax финальных логитов, exp8)",
                    "threshold": THRESH, "pool_fp": pool_fp, "u128_sha256": u128_meta.get("source_sha256"),
                    "B_boot": B_BOOT, "seed": SEED, "dtype": str(DT), "device": str(xdev)},
        "provenance": {"started_at": STARTED_ISO,
                        "finished_at": time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                        "duration_s": round(time.time() - STARTED, 1), "status": "ok",
                        "pool_sha256": sha256_file(POOL), "u128_file_sha256": sha256_file(U128),
                        "log_md5": None, "log_md5_note": "kernel stdout не доступен себе; null (TZ §5)"},
    }
    art_path = os.path.join(RES, "e8_rank_sweep.json")
    with open(art_path, "w") as f:
        json.dump(artifact, f, indent=2, allow_nan=False)
    print(f"ARTIFACT: {art_path}", flush=True)
    print(f"FINISHED_AT={time.strftime('%Y-%m-%dT%H:%M:%S%z')}", flush=True)
    print(f"STATUS: ok", flush=True)
    print(f"[OK] B3 E-8 sweep done. verdict={verdict}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        fail(f"unhandled: {e}")
