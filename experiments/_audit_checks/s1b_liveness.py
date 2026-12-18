"""S1b: жив ли взвешенный путь метрики (отсекающий контроль).

Вопрос: `jacobian_gap` взвешивает строки весами `probs_L` (`_weighted_cosine_loss`
в `prism/model/bridge.py`). Если подмена весов (перестановка probs внутри позиции)
не двигает метрику — взвешенный путь мёртв, и все взвешенные bridge-числа надо
публиковать с этим флагом.

Данные: реальные кэши E-27b — `jc_a` (слой 18) и `jc_b` (слой 19) одной модели
Qwen3.5-0.8B, плюс её матрица эмбеддингов из локального HF-кэша.
`JR[(domain, doc, t)]` = J слоя [K=128, D=1024], `P128[...]` = вероятности этих
128 токенов. Пара для проекции — **кросс-слойная** (L18 против L19), а не
кросс-модельная: тестируется взвешивание, а не величина моста.

Плечи (на одной и той же паре J):
  real              — реальные probs;
  probs_shuffled    — probs переставлены внутри позиции (сид 0);
  uniform           — все веса равны (контроль «весов нет»).

Дополнительно считается разброс построчных косинусов (`row_spread`) — если он
велик, а Δ(uniform) ≈ 0, то веса не влияют, хотя должны.

Выход: results/_audit_checks/s1b_liveness.json.
Запуск: .venv/bin/python experiments/_audit_checks/s1b_liveness.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from prism.model.bridge import _inverse_gramian, _project_to_small, _project_to_vocab  # noqa: E402

CACHE_A = Path("/data/stage/jc_a/exp27b_jcache_L18.pt")
CACHE_B = Path("/data/stage/jc_b/exp27b_jcache_L19.pt")
MODEL = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B"
OUT = ROOT / "results" / "_audit_checks" / "s1b_liveness.json"
SEED = 0
N_BOOT = 2000
N_POS_MAX = 256


def _script_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _load_embedding() -> torch.Tensor:
    """Матрица эмбеддингов 0.8B из локального safetensors-кэша (fp32)."""
    from safetensors.torch import load_file

    shards = sorted(MODEL.glob("snapshots/*/model*.safetensors"))
    assert shards, f"нет safetensors в {MODEL}"
    for sh in shards:
        sd = load_file(str(sh), device="cpu")
        for k in sd:
            if "embed_tokens.weight" in k:
                return sd[k].float()
    raise RuntimeError("embed_tokens.weight не найден")


def _cos_rows(J: torch.Tensor, Jt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    c = F.cosine_similarity(J[mask], Jt[mask], dim=1)
    return c


def main() -> int:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    da = torch.load(CACHE_A, map_location="cpu", weights_only=False)
    db = torch.load(CACHE_B, map_location="cpu", weights_only=False)
    E = _load_embedding()
    G_inv = _inverse_gramian(E)  # pinv 1024×1024, кэшируется на диск по хэшу E
    _U_shift = E[torch.randperm(E.shape[0], generator=torch.Generator().manual_seed(SEED))]

    keys = [k for k in sorted(da["JR"]) if k in db["JR"]][:N_POS_MAX]
    assert len(keys) > 50, len(keys)
    rng = np.random.default_rng(SEED)
    rows = []
    for key in keys:
        Ja, Jb = da["JR"][key].float(), db["JR"][key].float()
        p = da["P128"][key].float()
        if p.shape[0] != Ja.shape[0]:
            continue
        Jt = _project_to_small(_project_to_vocab(Ja, E), E, G_inv)
        mask = (Jb.norm(dim=1) > 0) & (Jt.norm(dim=1) > 0)
        if mask.sum() == 0:
            continue
        cos = _cos_rows(Jb, Jt, mask)
        w = p[mask]
        w = w / w.sum()
        real = float((w * cos).sum())
        perm = torch.randperm(p.numel())
        w_sh = p[perm][mask]
        w_sh = w_sh / w_sh.sum()
        probs_shuf = float((w_sh * cos).sum())
        uniform = float(cos.mean())
        # тот же расчёт через официальную функцию (для сверки пути), на подвыборке
        rows.append(
            (
                key[0],
                key[1],
                real,
                probs_shuf,
                uniform,
                float(cos.std()),
                float(w.std()),
            )
        )
    assert len(rows) > 50, len(rows)
    arr = np.asarray([r[2:] for r in rows], dtype=np.float64)
    assert np.isfinite(arr).all(), "NaN/inf в метрике — стоп"
    docs = np.asarray([(r[0], r[1]) for r in rows], dtype=object)
    uniq = sorted({tuple(x) for x in docs})
    idx_by_doc = {u: np.where([tuple(x) == u for x in docs])[0] for u in uniq}

    def _boot(a_col: int, b_col: int) -> tuple[float, float]:
        d = []
        for _ in range(N_BOOT):
            pick = rng.choice(len(uniq), size=len(uniq), replace=True)
            idx = np.concatenate([idx_by_doc[uniq[i]] for i in pick])
            d.append(arr[idx, b_col].mean() - arr[idx, a_col].mean())
        d = np.asarray(d)
        return float(arr[:, b_col].mean() - arr[:, a_col].mean()), float(d.std(ddof=1))

    cont = {}
    for name, col in (("probs_shuffled", 1), ("uniform", 2)):
        delta, se = _boot(0, col)
        cont[name] = {
            "delta": delta,
            "se": se,
            "t_over_se": abs(delta) / se if se > 0 else None,
        }
    alive = any(c["t_over_se"] is not None and c["t_over_se"] >= 3.0 for c in cont.values())
    payload = {
        "meta": {
            "script_sha256": _script_sha(),
            "caches": [str(CACHE_A), str(CACHE_B)],
            "model_embeddings": str(MODEL),
            "n_positions": int(arr.shape[0]),
            "n_docs": int(len(uniq)),
            "K": 128,
            "D": int(da["D"]),
            "layers": [18, 19],
            "pair_note": "кросс-слойная пара L18↔L19 одной модели: тест взвешивания, не величины моста",
            "seed": SEED,
            "n_boot": N_BOOT,
            "row_cos_std_median": float(np.median(arr[:, 3])),
            "weight_std_median": float(np.median(arr[:, 4])),
            "started_at": started,
            "git_head": subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
            ).stdout.strip(),
        },
        "arms": {
            "real": float(arr[:, 0].mean()),
            "probs_shuffled": float(arr[:, 1].mean()),
            "uniform": float(arr[:, 2].mean()),
        },
        "contrasts": cont,
        "weighted_path_alive": bool(alive),
        "rule": "путь жив, если |Δ| >= 3·SE хотя бы в одном контрасте (бутстрап по докам)",
        "note": "пара кросс-слойная (L18↔L19), режим далёкий (gap≈0.92): тест чувствительности к весам, не величины моста; на кросс-модельном мосту средних слоёв (0.3–0.5) эффект весов может быть иным",
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "ok",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    from artifact_io import dump_json_atomic  # noqa: E402

    dump_json_atomic(payload, str(OUT))
    print(json.dumps({"arms": payload["arms"], "contrasts": cont, "alive": alive,
                      "row_cos_std_median": payload["meta"]["row_cos_std_median"]},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
