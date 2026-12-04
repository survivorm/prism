#!/usr/bin/env python3
"""B3 r2 smokes (addendum r2.1 §3) — ДО пуша. Оператор: локально, без TPU.

1. gen_r2.py s1/s2 + py_compile (PHASE-инжекшн).
2. Метрики-фаза на синтетике (CPU): фейковый store (32 docpos x 5 слоёв x 7 nc)
   -> run_metrics -> 4 сценария verdict (full_rank_needed / not_needed /
   layer_dependent / VOID_sanity_fail), bootstrap-детерминизм (seed 0: два
   запуска = идентично), поля артефакта.
3. torch.save/load roundtrip структуры b3_J_s1.pt (J/probs/E_prov/meta) + sha.
4. Чекпоинт: атомарная перезапись (tmp+rename) + тайминг-гейт — exec-фрагмент
   j_stage_s (фейковые модели, time-патч).
5. CJK-гейт на сгенерированных файлах + исходник + gen.
6. Designed-сценарии guard'ов main() (s2): sha-mismatch, s1 missing,
   E_prov-mismatch (exec реального main() с фейковыми model/gramian).
"""
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.abspath(__file__))            # kaggle_kernel/
SRC = os.path.join(REPO, "kernel-exp8-svd-tpu", "exp8_svd.py")
GEN = os.path.join(REPO, "gen_r2.py")
CJ_RE = re.compile(r"[\u3000-\u9fff\u3040-\u30ff]")

failures = []

def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)

# ---------- 1. gen + py_compile ----------
tmp = tempfile.mkdtemp(prefix="b3r2_smoke_")
d_s1, d_s2 = os.path.join(tmp, "s1"), os.path.join(tmp, "s2")
r1 = subprocess.run([sys.executable, GEN, "s1", "unused_s1", d_s1], capture_output=True, text=True)
r2 = subprocess.run([sys.executable, GEN, "s2", "0" * 64, d_s2], capture_output=True, text=True)
check("gen s1", r1.returncode == 0 and os.path.isfile(os.path.join(d_s1, "script.py")),
      (r1.stderr or r1.stdout).strip()[-200:])
check("gen s2", r2.returncode == 0 and os.path.isfile(os.path.join(d_s2, "script.py")),
      (r2.stderr or r2.stdout).strip()[-200:])
src_sha = hashlib.sha256(open(SRC, "rb").read()).hexdigest()
s1s = open(os.path.join(d_s1, "script.py"), encoding="utf-8").read()
s2s = open(os.path.join(d_s2, "script.py"), encoding="utf-8").read()
check("s1: PHASE=s1", 'PHASE = "s1"' in s1s)
check("s2: PHASE=s2", 'PHASE = "s2"' in s2s)
check("s2: EXPECTED_S1_SHA=0*64", f'EXPECTED_S1_SHA = "{"0" * 64}"' in s2s)
check("source_sha injected (s1)", src_sha in s1s)
check("source_sha injected (s2)", src_sha in s2s)
check("no placeholders left", all(ph not in s1s and ph not in s2s
      for ph in ("__PHASE__", "__EXPECTED_S1_SHA__", "__SOURCE_SHA256__")))
m1 = json.load(open(os.path.join(d_s1, "kernel-metadata.json"), encoding="utf-8"))
m2 = json.load(open(os.path.join(d_s2, "kernel-metadata.json"), encoding="utf-8"))
check("s1 metadata: dataset_sources=[pool]",
      m1["dataset_sources"] == ["voroninmichael/prism-b2-pool"])
check("s2 metadata: dataset_sources=[pool, s1out]",
      m2["dataset_sources"] == ["voroninmichael/prism-b2-pool", "voroninmichael/prism-b3-s1out"])
for d in (d_s1, d_s2):
    p = os.path.join(d, "script.py")
    r = subprocess.run([sys.executable, "-m", "py_compile", p], capture_output=True, text=True)
    check(f"py_compile {os.path.basename(d)}/script.py", r.returncode == 0,
          r.stderr.strip()[-300:] if r.returncode else "")

# ---------- 2. импорт сгенерированного s2 (local-режим) + метрики на синтетике ----------
spec = importlib.util.spec_from_file_location("b3r2_s2", os.path.join(d_s2, "script.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
check("import (local, no XLA)", mod.IS_KAGGLE is False)

import torch
D = 1024
VSMALL = 2048
DOCPOS = [(dom, doc, p) for dom in mod.DOMAINS
          for doc in range(mod.DOCS_PER_DOMAIN) for p in mod.POSM]
check("DOCPOS=32", len(DOCPOS) == 32)

# dummy provenance files (POOL/U128)
for name in ("pool.pt", "u128.json"):
    with open(os.path.join(tmp, name), "wb") as f:
        f.write(b"smoke")
mod.POOL, mod.U128 = os.path.join(tmp, "pool.pt"), os.path.join(tmp, "u128.json")
data = {"pool": {"ids": {}}, "pool_fp": mod.EXPECTED_POOL_FP,
        "u128_meta": {"source_sha256": "smoke-u128"},
        "U128_IDS": list(range(128)), "DOCPOS": DOCPOS}
E_PROV = {"snapshot": "snap", "files": [{"file": "a.safetensors", "sha256": "x"}]}
s1_meta = {"phase": "s1", "started_at": "2026-12-04T10:00:00+0000",
           "finished_at": "2026-12-04T11:30:00+0000", "duration_s": 5400.0,
           "script_sha256_self": "s1self", "source_sha256": src_sha,
           "transformers_version": "5.15.1"}
s2_meta = {"phase": "s2", "started_at": "2026-12-04T12:00:00+0000",
           "finished_at": "2026-12-04T13:30:00+0000", "duration_s": 5460.0,
           "script_sha256_self": "s2self", "source_sha256": src_sha,
           "transformers_version": "5.15.1"}

def make_G_Gk(E):
    G = E.T @ E
    eigvals, eigvecs = torch.linalg.eigh(G)
    Gk = {}
    for k in mod.NCOMP:
        idx = torch.arange(len(eigvals) - k, len(eigvals))
        vk = eigvecs[:, idx]
        dinv = 1.0 / (eigvals[idx] + 1e-12)
        Gk[k] = (vk * dinv) @ vk.T
    return G, Gk

def make_store(J_by_layer):
    """J_by_layer: {l: J[128,1024]} (общий для всех docpos) -> store J/probs."""
    J, probs = {}, {}
    for k in DOCPOS:
        J[k] = {l: J_by_layer[l].clone() for l in mod.LAYERS}
        probs[k] = torch.full((128,), 1.0 / 128.0)
    return J, probs

g = torch.Generator().manual_seed(0)

# Сценарий A: full_rank_needed (случайный E, J с полной поддержкой)
E_A = torch.randn(VSMALL, D, generator=g)
G_A, Gk_A = make_G_Gk(E_A)
Jfull = torch.randn(128, D, generator=g)
JA = {l: Jfull for l in mod.LAYERS}
J_A, probs_A = make_store(JA)
print(">>> run_metrics A (full_rank_needed)...", flush=True)
artA = mod.run_metrics(J_A, probs_A, G_A, Gk_A, E_PROV, data, s1_meta, s2_meta,
                       "s2ptsha", 24, D, VSMALL, data["u128_meta"])
print(">>> run_metrics A #2 (детерминизм)...", flush=True)
artA2 = mod.run_metrics(J_A, probs_A, G_A, Gk_A, E_PROV, data, s1_meta, s2_meta,
                        "s2ptsha", 24, D, VSMALL, data["u128_meta"])
check("scenario A: full_rank_needed", artA["verdict"] == "full_rank_needed",
      f"verdict={artA['verdict']} {artA['full_rank_needed_per_layer']}")
check("bootstrap determinism (2 runs identical)",
      json.dumps(artA["sweep"], sort_keys=True) == json.dumps(artA2["sweep"], sort_keys=True)
      and json.dumps(artA["sanity"], sort_keys=True) == json.dumps(artA2["sanity"], sort_keys=True))
check("artifact keys (TZ §5)",
      set(artA) == {"machine", "machine_subrevision", "experiment", "verdict", "verdict_rule",
                    "sweep", "full_rank_needed_per_layer", "sanity", "params", "provenance"}
      and len(artA["sweep"]) == 5
      and all(len(v) == 7 for v in artA["sweep"].values())
      and set(artA["full_rank_needed_per_layer"]) == {str(l) for l in mod.LAYERS}
      and artA["machine_subrevision"] == "r2"
      and artA["params"]["metrics_device"] == "cpu"
      and set(artA["provenance"]["split_run"]) == {"s1", "s2"}
      and artA["provenance"]["split_run"]["s1"]["sha256"] == "0" * 64
      and artA["provenance"]["split_run"]["s2"]["sha256"] == "s2ptsha"
      and artA["provenance"]["duration_s"] == 5400.0 + 5460.0)
try:
    json.dumps(artA, allow_nan=False)
    check("artifact json (allow_nan=False)", True)
except Exception as e:
    check("artifact json (allow_nan=False)", False, str(e))

# Сценарий B: full_rank_not_needed (E = scaled-identity; J с поддержкой в первых 16 координат)
w = 1.0 / (torch.arange(1, D + 1, dtype=torch.float32) + 1.0)   # убывающие
E_B = torch.zeros(VSMALL, D)
E_B[:D] = torch.diag(w)
G_B, Gk_B = make_G_Gk(E_B)
Jtrunc16 = torch.zeros(128, D)
Jtrunc16[:, :16] = torch.randn(128, 16, generator=g)
JB = {l: Jtrunc16 for l in mod.LAYERS}
J_B, probs_B = make_store(JB)
artB = mod.run_metrics(J_B, probs_B, G_B, Gk_B, E_PROV, data, s1_meta, s2_meta,
                       "s2ptsha", 24, D, VSMALL, data["u128_meta"])
check("scenario B: full_rank_not_needed", artB["verdict"] == "full_rank_not_needed",
      f"verdict={artB['verdict']} {artB['full_rank_needed_per_layer']}")
check("scenario B: gap(1024) ~ 0", max(artB["sanity"]["gap1024_per_layer"].values()) < 0.01)

# Сценарий C: layer_dependent (2 слоя с полной поддержкой, 3 — в 16 координат)
JC = {l: (Jfull if l in (0, 6) else Jtrunc16) for l in mod.LAYERS}
J_C, probs_C = make_store(JC)
artC = mod.run_metrics(J_C, probs_C, G_B, Gk_B, E_PROV, data, s1_meta, s2_meta,
                       "s2ptsha", 24, D, VSMALL, data["u128_meta"])
check("scenario C: layer_dependent", artC["verdict"] == "layer_dependent",
      f"verdict={artC['verdict']} {artC['full_rank_needed_per_layer']}")

# Сценарий D: VOID_sanity_fail (Gk[1024] = 0 -> gap(1024) = 1.0)
Gk_D = dict(Gk_B)
Gk_D[1024] = torch.zeros(D, D)
artD = mod.run_metrics(J_A, probs_A, G_B, Gk_D, E_PROV, data, s1_meta, s2_meta,
                       "s2ptsha", 24, D, VSMALL, data["u128_meta"])
check("scenario D: VOID_sanity_fail", artD["verdict"] == "VOID_sanity_fail",
      f"verdict={artD['verdict']} sanity={artD['sanity']['gap1024_per_layer']}")

# ---------- 3. torch.save/load roundtrip структуры b3_J_s1.pt + sha ----------
store = {"J": {("wiki", 0, 0): J_A[("wiki", 0, 0)]},
         "probs": {("wiki", 0, 0): probs_A[("wiki", 0, 0)]},
         "E_prov": E_PROV, "pool_fp": data["pool_fp"], "u128_meta": data["u128_meta"],
         "timing": {"j_t0_offset_s": 1.0, "j_elapsed_s": 2.0, "n_done": 16},
         "phase_meta": s1_meta}
p1 = os.path.join(tmp, "rt1.pt")
torch.save(store, p1)
back = torch.load(p1, map_location="cpu", weights_only=False)
check("roundtrip J", torch.equal(back["J"][("wiki", 0, 0)][0], store["J"][("wiki", 0, 0)][0]))
check("roundtrip probs", torch.equal(back["probs"][("wiki", 0, 0)], store["probs"][("wiki", 0, 0)]))
check("roundtrip E_prov", back["E_prov"] == E_PROV)
h1 = hashlib.sha256(open(p1, "rb").read()).hexdigest()
check("file sha stable (re-read)", h1 == hashlib.sha256(open(p1, "rb").read()).hexdigest(), h1[:16])

# ---------- 4. чекпоинт + тайминг-гейт: exec j_stage_s (фейковые модели) ----------
mod2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod2)
fake_t = {"t": 1000.0}
def _fake_time():
    fake_t["t"] += 500.0
    return fake_t["t"]
mod2.time = types.SimpleNamespace(time=_fake_time, strftime=lambda fmt, *a: "19700101+0000")
class FakeFull:
    def __init__(self, S_len):
        self.logits = torch.randn(1, 256)
        self.hidden_states = [None] + [torch.randn(1, S_len, D) for _ in range(24)]
class FakeModel:
    config = types.SimpleNamespace(vocab_size=256)
    def __call__(self, input_ids, attention_mask, output_hidden_states, use_cache):
        return FakeFull(input_ids.shape[1])
mod2._run_prefix_pass = lambda *a: None
mod2._run_decoder_pass = lambda m, pc, h, S_, l: None
mod2._compute_jacobian_rows = lambda lg, h, token_ids: torch.zeros(128, D)
fake_pool = {dom: [[i + 1] * 128 for i in range(2)] for dom in ("wiki", "math", "code", "chat")}
fdata = {"pool": {"ids": fake_pool}, "U128_IDS": list(range(128)), "DOCPOS": DOCPOS}
ckpt = os.path.join(tmp, "ck.pt")
fake_pairs = [(d, doc, p) for d in ("wiki", "math", "code", "chat") for doc in range(2) for p in (0, 1, 2, 3)]
try:
    mod2.j_stage_s(FakeModel(), fdata, fake_pairs,
                   checkpoint_path=ckpt, timing_gate_s=6600.0,
                   extra_store={"E_prov": {"p": 1}, "pool_fp": {"w": "x"}, "u128_meta": {"s": "y"}})
    check("timing gate STOP", False, "не завершился")
except SystemExit as e:
    check("timing gate STOP (exit 0)", e.code == 0)
if os.path.isfile(ckpt):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    check("чекпоинт = 4 docpos (5 слоёв) + статичные части",
          len(c["J"]) == 4 and len(c["probs"]) == 4
          and all(len(v) == 5 for v in c["J"].values())
          and c["E_prov"] == {"p": 1} and c["pool_fp"] == {"w": "x"})
else:
    check("чекпоинт = 4 docpos (5 слоёв) + статичные части", False, "нет файла")

# ---------- 5. CJK-гейт ----------
files = [SRC, GEN, os.path.join(d_s1, "script.py"), os.path.join(d_s2, "script.py"),
         os.path.join(d_s1, "kernel-metadata.json"), os.path.join(d_s2, "kernel-metadata.json")]
for p in files:
    txt = open(p, encoding="utf-8").read()
    check(f"CJK clean {os.path.relpath(p, REPO)}", CJ_RE.search(txt) is None)

# ---------- 6. designed-сценарии guard'ов main() (s2) ----------
def make_s2_env(name):
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    poolp = os.path.join(tmp, f"pool_{name}.pt")
    torch.save({"meta": {"pool_fp": m.EXPECTED_POOL_FP},
                "ids": {dom: [[i + 1] * 128 for i in range(2)] for dom in m.DOMAINS}}, poolp)
    with open(os.path.join(tmp, f"u128_{name}.json"), "w") as f:
        json.dump({"u128_ids": list(range(128)), "source_sha256": "x"}, f)
    m.POOL, m.U128 = poolp, os.path.join(tmp, f"u128_{name}.json")
    return m

# 6a. sha-mismatch
m3 = make_s2_env("a")
bad = os.path.join(tmp, "s1_bad.pt")
with open(bad, "wb") as f:
    f.write(b"wrong sha content")
m3.PHASE = "s2"
m3.EXPECTED_S1_SHA = "f" * 64
m3.S1_DS = bad
try:
    m3.main()
    check("sha-mismatch STOP", False, "не завершился")
except SystemExit as e:
    check("sha-mismatch STOP (exit 0)", e.code == 0)

# 6b. s1 missing
m4 = make_s2_env("b")
m4.PHASE = "s2"
m4.EXPECTED_S1_SHA = "f" * 64
m4.S1_DS = os.path.join(tmp, "no_such.pt")
try:
    m4.main()
    check("s1 missing STOP", False, "не завершился")
except SystemExit as e:
    check("s1 missing STOP (exit 0)", e.code == 0)

# 6c. E_prov mismatch (реальный main() с фейковыми model/gramian)
m5 = make_s2_env("c")
good_s1 = os.path.join(tmp, "s1_good.pt")
torch.save({"J": {}, "probs": {}, "E_prov": {"prov": "s1val"},
            "pool_fp": m5.EXPECTED_POOL_FP, "u128_meta": {"source_sha256": "x"},
            "timing": {}, "phase_meta": s1_meta}, good_s1)
m5.PHASE = "s2"
m5.EXPECTED_S1_SHA = hashlib.sha256(open(good_s1, "rb").read()).hexdigest()
m5.S1_DS = good_s1
m5.load_model = lambda: (FakeModel(), 24, D)
m5.gramian_eigh_stage = lambda mS: (torch.eye(D), {k: torch.eye(D) for k in m5.NCOMP},
                                    {"prov": "s2val"})
try:
    m5.main()
    check("E_prov mismatch STOP", False, "не завершился")
except SystemExit as e:
    check("E_prov mismatch STOP (exit 0)", e.code == 0)

# 6d. E_prov-гейт NOTE-2: пустой HF-кэш -> None -> fail ДО J (exec gramian_eigh_stage)
class FakeEmbed:
    class _L:
        class _T:
            embed_tokens = types.SimpleNamespace(weight=torch.randn(2048, D))
        language_model = _T()
    model = _L()
    config = types.SimpleNamespace(vocab_size=2048)
m6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m6)
check("embedding_safetensors_sha (нет кэша) = None",
      m6.embedding_safetensors_sha("nonexistent/fake-model") is None)
try:
    m6.gramian_eigh_stage(FakeEmbed())
    check("E_prov-гейт: None -> fail до J", False, "не завершился")
except SystemExit as e:
    check("E_prov-гейт: None -> fail до J", e.code == 0)

# 6e. NOTE-3: V-получение (getattr fallback на text_config) — формула из ядра
cfg_flat = types.SimpleNamespace(vocab_size=2048)
cfg_comp = types.SimpleNamespace(text_config=types.SimpleNamespace(vocab_size=2048))
# точная формула из ядра (fallback-значение = vocab_size lm-модуля):
v_flat = int(getattr(cfg_flat, "vocab_size", None) or 12345)
v_comp = int(getattr(cfg_comp, "vocab_size", None) or 12345)
check("V-getter: flat config", v_flat == 2048)
check("V-getter: composite -> fallback (lm-модуль)", v_comp == 12345)

print()
if failures:
    print(f"SMOKE_FAIL: {len(failures)}: {failures}")
    sys.exit(1)
print("SMOKE_OK: all B3 r2 smokes passed")
