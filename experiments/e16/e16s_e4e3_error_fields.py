#!/usr/bin/env python3
"""E4E3-ERROR-FIELDS (E16s SB8, LADDER-добавка): поля ошибок 4-bit vs 3-bit квантования.

Измерение задокументировано в §9 results-doc как объяснение до-обрывного провала
PPL на α=0.25 (LADDER-Q3Q4): cos(e4, e3) и нормы смешанных полей. Бывало
throwaway-heredoc'ом без артефакта — теперь прибор с провенансом (правило 11b).

e4 = wQ4 - wF (вектор ошибок 4-bit group-wise RTN, все квантуемые тензоры, group=128)
e3 = wQ3 - wF
Метрики: ‖e4‖, ‖e3‖, cos(e4,e3), ‖(1-α)e4 + αe3‖/‖e4‖ для α ∈ {0,.15,.25,.5,.75,1}.
Нормально-оптимальный α = ‖e4‖²/(‖e4‖²+‖e3‖²) (минимум ‖(1-α)e4+αe3‖² при
orthogonal-приближении).

Артефакт: results/E16s/e4e3_error_fields_r1.json. Маркер E4E3_DONE.
"""
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, "/home/survivor/work/prism")

MODEL_PATH = "/data/Qwen/Qwen3.5-0.8B"
GROUP = 128
OUT = Path("/home/survivor/work/prism/results/E16s/e4e3_error_fields_r1.json")
_t0 = time.time()


def _log(s):
    print(f"[{time.time() - _t0:6.1f}s] {s}", flush=True)


def fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    """Побайтовая копия e16s_sb2_extract.py (LADDER/universal/gen1 используют ту же)."""
    assert w.dim() == 2
    assert bits >= 2
    out_f, in_f = w.shape
    qmax = float(2 ** (bits - 1) - 1)
    x = w.detach().to(torch.float32)
    if in_f % group == 0:
        g = in_f // group
        xr = x.reshape(out_f, g, group)
        scale = xr.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / qmax
        return ((xr / scale).round().clamp_(-qmax, qmax) * scale).reshape(out_f, in_f)
    scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return (x / scale).round().clamp_(-qmax, qmax) * scale


def quant_targets(model):
    out, seen = [], set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.weight.numel() > 1:
            if mod.weight.data_ptr() in seen:
                continue
            seen.add(mod.weight.data_ptr())
            out.append((name + ".weight", mod.weight))
    emb = model.model.embed_tokens.weight
    if emb.data_ptr() not in seen:
        out.append(("model.embed_tokens.weight", emb))
    return out


def main() -> int:
    torch.set_num_threads(6)
    from transformers import AutoModelForCausalLM
    _log(f"loading {MODEL_PATH} (fp32)...")
    m = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()

    targets = quant_targets(m)
    # Online-накопление (rule 13: векторы e4/e3 double = 12G не храним;
    # ‖(1−α)e4+αe3‖² = (1−α)²n4² + α²n3² + 2α(1−α)(e4·e3) — closed form):
    n4_sq = 0.0
    n3_sq = 0.0
    dot43 = 0.0
    n_params = 0
    for name, p in targets:
        w = p.data.float()
        q4 = fake_quant(w, 4).double()
        q3 = fake_quant(w, 3).double()
        e4_t = (q4 - w.double()).flatten()
        e3_t = (q3 - w.double()).flatten()
        n4_sq += float((e4_t * e4_t).sum())
        n3_sq += float((e3_t * e3_t).sum())
        dot43 += float((e4_t * e3_t).sum())
        n_params += w.numel()
        del e4_t, e3_t, q4, q3, w
    n4, n3 = math.sqrt(n4_sq), math.sqrt(n3_sq)
    cos43 = dot43 / (n4 * n3)
    _log(f"‖e4‖={n4:.4f} ‖e3‖={n3:.4f} cos(e4,e3)={cos43:.6f}")

    mix = {}
    for alpha in [0.0, 0.15, 0.25, 0.5, 0.75, 1.0]:
        norm_sq = (1 - alpha) ** 2 * n4_sq + alpha ** 2 * n3_sq + 2 * alpha * (1 - alpha) * dot43
        mix[f"alpha_{alpha}"] = {
            "norm": round(math.sqrt(max(0.0, norm_sq)), 4),
            "over_e4": round(math.sqrt(max(0.0, norm_sq)) / n4, 4),
        }
    alpha_opt = n4_sq / (n4_sq + n3_sq)
    norm_opt_sq = (1 - alpha_opt) ** 2 * n4_sq + alpha_opt ** 2 * n3_sq + 2 * alpha_opt * (1 - alpha_opt) * dot43
    _log(f"alpha_norm_opt={alpha_opt:.4f} ‖mix_opt‖/‖e4‖={math.sqrt(max(0.0, norm_opt_sq)) / n4:.4f}")
    del m

    res = {
        "run": "e4e3_error_fields_r1",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "question": "объяснение до-обрывного провала PPL на α=0.25 в LADDER-Q3Q4 "
                    "(частичная компенсация полей ошибок двух квантований)",
        "model": MODEL_PATH, "group": GROUP,
        "n_tensors_quantized": len(targets),
        "n_params_quantized": int(n_params),
        "e4_norm": round(n4, 4), "e3_norm": round(n3, 4),
        "cos_e4_e3": round(cos43, 6),
        "mix_norms_over_e4": mix,
        "alpha_norm_optimal": round(float(alpha_opt), 4),
        "mix_norm_at_opt_over_e4": round(math.sqrt(max(0.0, norm_opt_sq)) / n4, 4),
        "accumulation": "online per-tensor (нормы + скалярное, fp64; векторы не хранились — rule 13)",
        "note": ("e4/e3 = вектор ошибок fake_quant(bits) - wF по ВСЕМ квантуемым тензорам "
                 "(trunk + embed, group=128, симметричный RTN, как в sb2_extract); "
                 "cos ≈ 0 => поля почти ортогональны => ‖(1-α)e4+αe3‖² ≈ (1-α)²‖e4‖² + "
                 "α²‖e3‖² => минимум на α* = ‖e4‖²/(‖e4‖²+‖e3‖²) < 0.25, т.е. сетка LADDER "
                 "не сэмплировала оптимум"),
        "script": __file__,
        "script_sha": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
        "git_commit": __import__("subprocess").run(
            ["git", "-C", "/home/survivor/work/prism", "rev-parse", "HEAD"],
            capture_output=True, text=True).stdout.strip(),
        "status": "ok",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    from tools.artifact_io import dump_json_atomic
    dump_json_atomic(res, str(OUT), indent=1)
    _log(f"артефакт {OUT}")
    _log("E4E3_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
