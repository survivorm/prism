#!/usr/bin/env python3
"""B2 r7 smokes (addendum r7.1 §3) — ДО пуша. Оператор: локально, без TPU.

1. gen_r7.py j1/j2 + py_compile (PHASE-инжекшн).
2. Метрики-фаза на синтетике (CPU): фейковые J4/JS/J23/bridges -> run_metrics ->
   verdict-логика (value-independent), поля артефакта, bootstrap-детерминизм
   (seed 0: два запуска = идентично).
3. torch.save/load .pt-структур (J4/JS/J23/bridges) roundtrip + sha (стабильная).
4. CJK-гейт на сгенерированных файлах + исходник + gen.
5. Смоки основного TZ §6 (действуют и на r7-исходник): F7 QR sign-lock,
   пустой mask -> 1.0 + флаг, нумерика чанков A_CR/A_RL, pool_fp STOP-гейт (исходник).
"""
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.abspath(__file__))            # kaggle_kernel/
SRC = os.path.join(REPO, "kernel-exp3-xmodel-tpu", "exp3_xmodel.py")
GEN = os.path.join(REPO, "gen_r7.py")
CJ_RE = re.compile(r"[\u3000-\u9fff\u3040-\u30ff]")

failures = []

def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)

# ---------- 1. gen + py_compile ----------
tmp = tempfile.mkdtemp(prefix="b2r7_smoke_")
d_j1, d_j2 = os.path.join(tmp, "j1"), os.path.join(tmp, "j2")
r1 = subprocess.run([sys.executable, GEN, "j1", "unused_j1", d_j1], capture_output=True, text=True)
r2 = subprocess.run([sys.executable, GEN, "j2", "0" * 64, d_j2], capture_output=True, text=True)
check("gen j1", r1.returncode == 0 and os.path.isfile(os.path.join(d_j1, "script.py")),
      (r1.stderr or r1.stdout).strip()[-200:])
check("gen j2", r2.returncode == 0 and os.path.isfile(os.path.join(d_j2, "script.py")),
      (r2.stderr or r2.stdout).strip()[-200:])
src_sha = hashlib.sha256(open(SRC, "rb").read()).hexdigest()
j1s = open(os.path.join(d_j1, "script.py"), encoding="utf-8").read()
j2s = open(os.path.join(d_j2, "script.py"), encoding="utf-8").read()
check("j1: PHASE=j1", 'PHASE = "j1"' in j1s)
check("j2: PHASE=j2", 'PHASE = "j2"' in j2s)
check("j2: EXPECTED_S1_SHA=0*64", f'EXPECTED_S1_SHA = "{"0" * 64}"' in j2s)
check("source_sha injected (j1)", src_sha in j1s)
check("source_sha injected (j2)", src_sha in j2s)
check("no placeholders left", all(ph not in j1s and ph not in j2s
      for ph in ("__PHASE__", "__EXPECTED_S1_SHA__", "__SOURCE_SHA256__")))
for d in (d_j1, d_j2):
    p = os.path.join(d, "script.py")
    r = subprocess.run([sys.executable, "-m", "py_compile", p], capture_output=True, text=True)
    check(f"py_compile {os.path.basename(d)}/script.py", r.returncode == 0,
          r.stderr.strip()[-300:] if r.returncode else "")
    json.load(open(os.path.join(d, "kernel-metadata.json"), encoding="utf-8"))

# ---------- 2. импорт сгенерированного j2 (local-режим) + метрики на синтетике ----------
spec = importlib.util.spec_from_file_location("b2r7_j2", os.path.join(d_j2, "script.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
check("import (local, no XLA)", mod.IS_KAGGLE is False)

import torch
g = torch.Generator().manual_seed(0)
A_CL = torch.randn(2560, 1024, generator=g) / 32
A_CR = A_CL + torch.randn(2560, 1024, generator=g) / 32
Mq = torch.randn(2560, 2560, generator=g)
A_RL = torch.linalg.qr(Mq)[0].T @ A_CL
A_ID = torch.eye(1024) + torch.randn(1024, 1024, generator=g) / 64
bridges = {"A_CL": A_CL, "A_CR": A_CR, "A_RL": A_RL, "A_ID": A_ID,
           "gi_err": 1e-6,
           "E_prov": {"4B_embedding_safetensors": None, "0.8B_embedding_safetensors": None}}
J4, JS, J23, JC_JR = {}, {}, {}, {}
DOCPOS = [(dom, doc, p) for dom in mod.DOMAINS
          for doc in range(mod.DOCS_PER_DOMAIN) for p in mod.POSM]
check("DOCPOS=32", len(DOCPOS) == 32)
for k in DOCPOS:
    J4[k] = {l: torch.randn(128, 2560, generator=g) for l in mod.ANCHORS}
    JS[k] = {l: torch.randn(128, 1024, generator=g) for l in mod.WINDOWS}
for k in [d for d in DOCPOS if d[2] == 0]:
    J23[k] = torch.randn(128, 1024, generator=g)
    JC_JR[k] = J23[k].clone()     # идентично -> cross-check: n=8, max_rel~0, pass

for name in ("pool.pt", "u128.json", "jc.pt"):
    with open(os.path.join(tmp, name), "wb") as f:
        f.write(b"smoke")
mod.POOL, mod.U128, mod.JCACHE = (os.path.join(tmp, n) for n in ("pool.pt", "u128.json", "jc.pt"))
data = {"pool": {"ids": {}}, "pool_fp": mod.EXPECTED_POOL_FP,
        "u128_meta": {"source_sha256": "smoke-u128"}, "U128_IDS": list(range(128)),
        "JC_JR": JC_JR, "DOCPOS": DOCPOS}
j1_meta = {"phase": "j1", "started_at": "2026-12-04T10:00:00+0000",
           "finished_at": "2026-12-04T11:30:00+0000", "duration_s": 5400.0,
           "script_sha256_self": "j1self", "source_sha256": src_sha,
           "transformers_version": "5.15.1"}
j2_meta = {"phase": "j2", "started_at": "2026-12-04T12:00:00+0000",
           "finished_at": "2026-12-04T13:30:00+0000", "duration_s": 5460.0,
           "script_sha256_self": "j2self", "source_sha256": src_sha,
           "transformers_version": "5.15.1"}
print(">>> run_metrics #1 (синтетика, ~1-3 мин)...", flush=True)
art1 = mod.run_metrics(J4, JS, J23, bridges, JC_JR, data, j1_meta, j2_meta, "j2ptsha", 32, 24, 2560, 1024)
print(">>> run_metrics #2 (детерминизм)...", flush=True)
art2 = mod.run_metrics(J4, JS, J23, bridges, JC_JR, data, j1_meta, j2_meta, "j2ptsha", 32, 24, 2560, 1024)
check("verdict = VOID_sanity_fail (синтетика: gap_id > 0.01 детерминированно)",
      art1["verdict"] == "VOID_sanity_fail", art1["verdict"])
check("cross-check n=8 pass", art1["sanity"]["cross_check"]["n_compared"] == 8
      and art1["sanity"]["cross_check"]["pass"],
      f"n={art1['sanity']['cross_check']['n_compared']} max_rel={art1['sanity']['cross_check']['max_rel_diff']:.2e}")
check("pairs=10", len(art1["pairs"]) == 10)
check("per_domain 4x10", len(art1["per_domain"]) == 4
      and all(len(v) == 10 for v in art1["per_domain"].values()))
check("P1_valley=5", len(art1["P1_valley"]) == 5)
check("machine r7", art1["machine"] == "e3_xmodel_gap" and art1["machine_subrevision"] == "r7")
check("metrics_device cpu", art1["params"]["metrics_device"] == "cpu")
check("duration = sum(j1,j2)", art1["provenance"]["duration_s"] == 5400.0 + 5460.0)
check("split_run fields", set(art1["provenance"]["split_run"]) == {"j1", "j2"}
      and art1["provenance"]["split_run"]["j1"]["sha256"] == "0" * 64
      and art1["provenance"]["split_run"]["j2"]["sha256"] == "j2ptsha"
      and art1["provenance"]["started_at"] == j1_meta["started_at"]
      and art1["provenance"]["finished_at"] == j2_meta["finished_at"])
try:
    json.dumps(art1, allow_nan=False)
    check("artifact json (allow_nan=False)", True)
except Exception as e:
    check("artifact json (allow_nan=False)", False, str(e))
check("bootstrap determinism (2 runs identical)",
      json.dumps(art1["pairs"], sort_keys=True) == json.dumps(art2["pairs"], sort_keys=True)
      and json.dumps(art1["sanity"], sort_keys=True) == json.dumps(art2["sanity"], sort_keys=True))

# 2b. verdict-сценарий price_significant (constructed: A_CL точный мост, A_CR = A_CL@Q_rot)
J_L0 = torch.randn(128, 2560, generator=g)
J_S0 = torch.randn(128, 1024, generator=g)
A_CL_b = torch.linalg.pinv(J_L0) @ J_S0                    # J_L0 @ A_CL_b == J_S0 (gap_c ~ 0)
Qrot = torch.linalg.qr(torch.randn(1024, 1024, generator=g))[0]  # случайное вращение (1024d: cos ~ 0)
A_CR_b = A_CL_b @ Qrot                                      # gap_r ~ 1
bridges_b = {"A_CL": A_CL_b, "A_CR": A_CR_b, "A_RL": A_CL_b @ Qrot, "A_ID": torch.eye(1024),
             "gi_err": 0.0, "E_prov": {"4B_embedding_safetensors": None,
                                       "0.8B_embedding_safetensors": None}}
J4b, JSb = {}, {}
for k in DOCPOS:
    J4b[k] = {l: J_L0.clone() for l in mod.ANCHORS}
    JSb[k] = {l: J_S0.clone() for l in mod.WINDOWS}
art3 = mod.run_metrics(J4b, JSb, J23, bridges_b, JC_JR, data, j1_meta, j2_meta, "j2ptsha", 32, 24, 2560, 1024)
check("verdict scenario: price_significant", art3["verdict"] == "price_significant",
      f"verdict={art3['verdict']} n_sig={art3['verdict_rule'][-60:]}")
check("scenario: sanity pass (gap_id~0, cc n=8)", art3["sanity"]["sanity_pass"] is True)
check("scenario: gap_c ~ 0 < gap_r", art3["pairs"]["0->2"]["gap_c"] < 0.05
      and art3["pairs"]["0->2"]["gap_r"] > 0.9,
      f"gap_c={art3['pairs']['0->2']['gap_c']:.3f} gap_r={art3['pairs']['0->2']['gap_r']:.3f}")

# ---------- 3. torch.save/load .pt-структур roundtrip + sha ----------
store = {"J4": {("wiki", 0, 0): J4[("wiki", 0, 0)]}, "JS": {("wiki", 0, 0): JS[("wiki", 0, 0)]},
         "J23": {("wiki", 0, 0): J23[("wiki", 0, 0)]},
         "A_CL": A_CL, "A_CR": A_CR, "A_RL": A_RL, "A_ID": A_ID,
         "gi_err": 1e-6, "pool_fp": data["pool_fp"], "u128_meta": data["u128_meta"]}
p1, p2 = os.path.join(tmp, "rt1.pt"), os.path.join(tmp, "rt2.pt")
torch.save(store, p1)
torch.save(store, p2)
back = torch.load(p1, map_location="cpu", weights_only=False)
check("roundtrip J4", torch.equal(back["J4"][("wiki", 0, 0)][0], store["J4"][("wiki", 0, 0)][0]))
check("roundtrip J23", torch.equal(back["J23"][("wiki", 0, 0)], store["J23"][("wiki", 0, 0)]))
check("roundtrip A_CR", torch.equal(back["A_CR"], A_CR))
# NOTE: torch.save НЕ byte-детерминирован (два save одного store -> разные байты, проверено);
# файл пишется ОДИН раз атомарно, SHA_J1 оператор считает из файла (addendum §2.4) — ре-сэйва нет.
h1 = hashlib.sha256(open(p1, "rb").read()).hexdigest()
check("file sha stable (re-read)", h1 == hashlib.sha256(open(p1, "rb").read()).hexdigest(), h1[:16])

# ---------- 4. CJK-гейт ----------
files = [SRC, GEN, os.path.join(d_j1, "script.py"), os.path.join(d_j2, "script.py"),
         os.path.join(d_j1, "kernel-metadata.json"), os.path.join(d_j2, "kernel-metadata.json")]
for p in files:
    txt = open(p, encoding="utf-8").read()
    check(f"CJK clean {os.path.relpath(p, REPO)}", CJ_RE.search(txt) is None)

# ---------- 5. TZ §6 smokes (действуют и на r7-исходник) ----------
Q = mod.random_orthogonal_matrix(2560, 2560, torch.device("cpu"), seed=0)
err = float((Q @ Q.T - torch.eye(2560)).abs().max())
check("F7 QR ortho", err < 1e-3, f"max|QQ^T-I|={err:.2e}")
# determinism + sign-lock — в ОДНОМ thread-окружении (LAPACK: разное число нитей -> бит-разницы;
# в ядре R считается один раз, TZ §6 требует ortho + sign-lock).
# sign-lock = конвенция flip: Q_fn == flip(QR(M)) (flip меняет знаки колонок Q, diag эффективного R -> |diag| >= 0)
gq = torch.Generator().manual_seed(0)
M = torch.randn(2560, 2560, generator=gq)
Q2, R2 = torch.linalg.qr(M)
Q2 = Q2 * torch.where(torch.diagonal(R2) >= 0, 1.0, -1.0).to(Q2.dtype)
check("F7 determinism + sign-lock (same thread env)", torch.equal(Q, Q2))
v, f = mod.gap_metric(torch.zeros(4, 8), torch.ones(4, 8))
check("empty mask -> 1.0 + False", v == 1.0 and f is False)
a = torch.randn(2000, 5000, dtype=torch.float16)
b = torch.randn(5000, 300, dtype=torch.float16)
c1 = mod.matmul_chunks(a, b)          # V=5000 > CHUNK=4096 -> 2 чанка
c2 = a.float() @ b.float()
dd = float((c1 - c2).abs().max())
check("matmul_chunks ~ direct (2 чанка)", dd < 1e-3, f"max_diff={dd:.2e}")
check("pool_fp gate in source (порядок r6)", "pool_fp != EXPECTED_POOL_FP" in open(SRC, encoding="utf-8").read())

# 5b. pool_fp STOP-гейт — EXEC (ревью MINOR-1): tampered pool_fp -> exit 0 ДО load_models
mod5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod5)
bad_pool = os.path.join(tmp, "pool_bad_fp.pt")
torch.save({"meta": {"pool_fp": {"wiki": "WRONG0000000", "math": "e71cc282c85d",
                               "code": "209e83b1898b", "chat": "2afac288344a"}},
            "ids": {dom: [[i + 1] * 128 for i in range(2)] for dom in mod5.DOMAINS}}, bad_pool)
with open(os.path.join(tmp, "u128_p.json"), "w") as f:
    json.dump({"u128_ids": list(range(128)), "source_sha256": "x"}, f)
torch.save({"JR": {k: torch.zeros(128, 1024) for k in
           [(dom, doc, 0) for dom in mod5.DOMAINS for doc in range(2)]}},
          os.path.join(tmp, "jcp.pt"))
mod5.POOL, mod5.U128, mod5.JCACHE = bad_pool, os.path.join(tmp, "u128_p.json"), os.path.join(tmp, "jcp.pt")
try:
    mod5.load_data()
    check("pool_fp gate exec (STOP до моделей)", False, "не завершился")
except SystemExit as e:
    check("pool_fp gate exec (STOP до моделей)", e.code == 0)

# ---------- 6. Designed-сценарии guard'ов (exec точных фрагментов, не копий) ----------
# 6a. j2 тайминг-гейт: фейковые модели + time-патч -> чистый STOP после 4 пар + чекпоинт
mod2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod2)
import types
fake_t = {"t": 1000.0}
def _fake_time():
    fake_t["t"] += 500.0   # каждый вызов = +500с -> после 4 пар elapsed >> 1650с
    return fake_t["t"]
ft = types.SimpleNamespace(time=_fake_time, strftime=lambda fmt, *a: "19700101+0000")
mod2.time = ft
def _fake_j(model, input_ids, attention_mask, layers, token_set):
    return {l: torch.zeros(128, 1024) for l in layers}
mod2.compute_j_for_layers = _fake_j
fake_pool = {dom: [[i + 1] * 128 for i in range(2)] for dom in ("wiki", "math", "code", "chat")}
fdata = {"pool": {"ids": fake_pool}, "U128_IDS": list(range(128))}
ckpt = os.path.join(tmp, "ck.pt")
fake_pairs = [(d, doc, p) for d in ("wiki", "math") for doc in range(2) for p in (0, 1, 2, 3)]
try:
    mod2.j_stage(None, None, fdata, fake_pairs,
                 checkpoint_path=ckpt, timing_gate_s=6600.0)
    check("timing gate STOP", False, "не завершился")
except SystemExit as e:
    check("timing gate STOP (exit 0)", e.code == 0)
if os.path.isfile(ckpt):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    check("timing gate: чекпоинт = 4 пары", len(c["J4"]) == 4 and len(c["JS"]) == 4)
else:
    check("timing gate: чекпоинт = 4 пары", False, "нет файла")

# 6b. j2 sha-mismatch: реальный main() (PHASE=j2, J1_DS с другим sha) -> stopped_sha_mismatch
mod3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod3)
import torch as _t
poolp = os.path.join(tmp, "pool2.pt")
_t.save({"meta": {"pool_fp": mod3.EXPECTED_POOL_FP},
         "ids": {dom: [[i + 1] * 128 for i in range(2)] for dom in mod3.DOMAINS}}, poolp)
with open(os.path.join(tmp, "u128b.json"), "w") as f:
    json.dump({"u128_ids": list(range(128)), "source_sha256": "x"}, f)
_t.save({"JR": {k: torch.zeros(128, 1024) for k in
           [(dom, doc, 0) for dom in mod3.DOMAINS for doc in range(2)]}},
        os.path.join(tmp, "jcb.pt"))
bad_j1 = os.path.join(tmp, "b2_J_j1_bad.pt")
with open(bad_j1, "wb") as f:
    f.write(b"wrong sha content")
mod3.PHASE = "j2"
mod3.EXPECTED_S1_SHA = "f" * 64
mod3.J1_DS = bad_j1
mod3.POOL, mod3.U128, mod3.JCACHE = poolp, os.path.join(tmp, "u128b.json"), os.path.join(tmp, "jcb.pt")
try:
    mod3.main()
    check("sha-mismatch STOP", False, "не завершился")
except SystemExit as e:
    check("sha-mismatch STOP (exit 0)", e.code == 0)

# 6c. j1_DS отсутствует: fail() -> exit 0
mod4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod4)
mod4.PHASE = "j2"
mod4.EXPECTED_S1_SHA = "f" * 64
mod4.J1_DS = os.path.join(tmp, "no_such_file.pt")
mod4.POOL, mod4.U128, mod4.JCACHE = poolp, os.path.join(tmp, "u128b.json"), os.path.join(tmp, "jcb.pt")
try:
    mod4.main()
    check("j1 missing STOP", False, "не завершился")
except SystemExit as e:
    check("j1 missing STOP (exit 0)", e.code == 0)

print()
if failures:
    print(f"SMOKE_FAIL: {len(failures)}: {failures}")
    sys.exit(1)
print("SMOKE_OK: all B2 r7 smokes passed")
