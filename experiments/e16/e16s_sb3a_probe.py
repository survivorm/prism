#!/usr/bin/env python3
"""E16s SB3a — probe исполняемости прибора до ТЗ-прогона (03.12).

Что доказывается (публикуется в results/E16s/sb3a_probe.json):
  P1 fla-блокировка: без `sys.modules["fla"] = None` форвард Qwen3.5 на этой машине падает
     `RuntimeError: 0 active drivers` (fla-triton путь через
     `modeling_qwen3_5.torch_chunk_gated_delta_rule` = hub_kernels.py:764-801);
     `USE_HUB_KERNELS=NO` и `TRITON_INTERPRET=1` НЕ помогают — проверяются отдельными режимами.
  P2 `output_hidden_states=True` даёт 25 тензоров (24 слоя + финальная норма).
  P3 `hs[0]` == эмбеддинги (вход слоя 0) — maxdiff 0.
  P4 `hs[24]` == `core.norm(выход слоя 23)` — maxdiff 0 (G-h24 в ТЗ опирается на это).
  P5 `hs[24]` == `last_hidden_state` базовой модели — публикуется как проверка, не гейт
     (у CausalLMOutput атрибута нет).

Запуск: setsid nohup ./run_one.sh e16s_sb3a_probe ./experiments/e16/e16s_sb3a_probe.py &
Маркер: E16S_SB3A_PROBE_DONE (в логе и в json).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path("/data/Qwen/Qwen3.5-0.8B")
OUT = ROOT / "results/E16s/sb3a_probe.json"
LOG_REL = "logs/E16s/e16s_sb3a_probe_r2.log"
THREADS = 6

RESULTS: dict = {}


def log(msg: str) -> None:
    print(msg, flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tf_version() -> str:
    """Версия — метаданные, не гейт: недоступность transformers не валит probe."""
    try:
        import transformers
        return transformers.__version__
    except Exception as e:
        return f"unknown({type(e).__name__})"


CHILD_CODE = r'''
import json, sys, warnings
warnings.filterwarnings("ignore")
BLOCK = __BLOCK__
if BLOCK:
    sys.modules["fla"] = None
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(__THREADS__)
P = "__MODEL__"
tok = AutoTokenizer.from_pretrained(P)
m = AutoModelForCausalLM.from_pretrained(P, dtype=torch.float32).eval()
core = m.model
ids = tok("Модель хранит контекст, а не только последний токен.", return_tensors="pt")["input_ids"]
with torch.no_grad():
    o = m(input_ids=ids, output_hidden_states=True)
hs = getattr(o, "hidden_states", None)
cap = []
hks = [l.register_forward_hook(
    lambda mo, i, out: cap.append((out[0] if isinstance(out, tuple) else out).detach()))
    for l in core.layers]
with torch.no_grad():
    o2 = m(input_ids=ids)
for h in hks:
    h.remove()
res = {"n_hidden_states": None if hs is None else len(hs),
       "n_layers": len(core.layers), "n_hooks": len(cap),
       "hs24_vs_norm_last": None, "hs0_vs_embeddings": None,
       "hs24_vs_last_hidden_state": None}
if hs is not None:
    with torch.no_grad():
        ref = core.norm(cap[-1])
    res["hs24_vs_norm_last"] = float((ref - hs[24]).abs().max())
    res["hs0_vs_embeddings"] = float((hs[0] - core.embed_tokens(ids)).abs().max())
lh = getattr(o2, "last_hidden_state", None)
if lh is not None and hs is not None:
    res["hs24_vs_last_hidden_state"] = float((hs[24] - lh).abs().max())
print("PROBE_RESULT " + json.dumps(res))
'''


def run_mode(name: str, env_extra: dict[str, str], block_fla: bool) -> dict:
    """Один режим в ДОЧЕРНЕМ процессе: падение fla не должно убивать весь probe."""
    code = (CHILD_CODE.replace("__BLOCK__", "True" if block_fla else "False")
            .replace("__THREADS__", str(THREADS)).replace("__MODEL__", str(MODEL)))
    t0 = time.time()
    env = {**os.environ, **env_extra}
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env=env, timeout=3600)
        rc, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        rc, out = -1, "TIMEOUT 3600s"
    line = next((ln for ln in out.splitlines() if ln.startswith("PROBE_RESULT ")), None)
    payload = json.loads(line[len("PROBE_RESULT "):]) if line else None
    err = [ln.strip() for ln in out.splitlines()
           if "RuntimeError" in ln or ln.startswith("Traceback")][:2]
    return {"mode": name, "rc": rc, "t_s": round(time.time() - t0, 1),
            "result": payload, "error_tail": err, "fla_blocked": block_fla, "env": env_extra}


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    started = datetime.now().isoformat()
    t0 = time.time()
    log(f"probe start {started}; model={MODEL}; threads={THREADS}")
    cases = [
        ("fla_blocked", {}, True),
        ("fla_blocked__USE_HUB_KERNELS_NO", {"USE_HUB_KERNELS": "NO"}, True),
        ("fla_unblocked", {}, False),
        ("fla_unblocked__USE_HUB_KERNELS_NO", {"USE_HUB_KERNELS": "NO"}, False),
        ("fla_unblocked__TRITON_INTERPRET", {"TRITON_INTERPRET": "1"}, False),
    ]
    RESULTS["modes"] = [run_mode(*c) for c in cases]
    for r in RESULTS["modes"]:
        log(f"mode {r['mode']}: rc={r['rc']} t={r['t_s']}s result={r['result']} err={r['error_tail']}")

    ok_mode = next((r for r in RESULTS["modes"] if r["mode"] == "fla_blocked"), None)
    res = (ok_mode or {}).get("result") or {}
    unblocked = [r for r in RESULTS["modes"] if not r["fla_blocked"]]
    gates = {
        "P1_fla_block_required": bool(ok_mode) and ok_mode["rc"] == 0 and bool(unblocked)
        and all(r["rc"] != 0 for r in unblocked),
        "P2_n_hidden_states_25": res.get("n_hidden_states") == 25,
        "P3_hs0_is_embeddings": res.get("hs0_vs_embeddings") == 0.0,
        "P4_hs24_is_norm_last": res.get("hs24_vs_norm_last") == 0.0,
    }
    checks = {"P5_hs24_is_last_hidden_state": res.get("hs24_vs_last_hidden_state", "n/a")}
    status = "ok" if all(gates.values()) else "invalid"
    RESULTS.update({
        "meta": {
            "machine": "e16s_sb3a_probe", "revision": "r1", "marker": "E16S_SB3A_PROBE_DONE",
            "started_at": started, "finished_at": datetime.now().isoformat(),
            "status": status, "t_s": round(time.time() - t0, 1),
            "script_sha": sha256_file(Path(__file__)),
            "script_sha_start": globals().get("SCRIPT_SHA_START", "n/a"),
            "threads": THREADS, "log": LOG_REL,
            "model_path": str(MODEL),
            "model_sha256": sha256_file(MODEL / "model.safetensors-00001-of-00001.safetensors"),
            "transformers": tf_version(),
            "notes": {
                "P1": "без fla-блокировки форвард падает (RuntimeError: 0 active drivers); "
                      "USE_HUB_KERNELS=NO и TRITON_INTERPRET=1 не помогают — все режимы "
                      "`fla_unblocked*` обязаны иметь rc!=0 (иначе P1 не пройден)",
                "P2-P4": "output_hidden_states=True даёт 25 тензоров; hs[0]==эмбеддинги, "
                         "hs[24]==norm(выход слоя 23) — опора G-h24 в ТЗ SB3a",
            },
        },
        "gates": gates, "checks": checks,
        "claim": {"status": "PROBE_ONLY", "next_step": "SB3a (docs/TZ_E16S_SB3A.md)",
                  "budget": "1 прогон probe ~ 2-4 мин, без GPU"},
    })
    if status != "ok":
        log(f"deviations: {[k for k, v in gates.items() if not v]}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, OUT)
    log(f"wrote {OUT} sha256={sha256_file(OUT)} status={status}")
    log("E16S_SB3A_PROBE_DONE")
    return 0 if status == "ok" else 2


if __name__ == "__main__":
    SCRIPT_SHA_START = sha256_file(Path(__file__))
    sys.exit(main())
