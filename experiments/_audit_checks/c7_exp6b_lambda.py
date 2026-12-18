"""STRAYED C7 — E-6b: Tikhonov λ-sweep на кросс-модельном мосту (4B → 0.8B).

TZ: docs/dynamic/TZ_STRAYED_C7.md (v1.1). Machine: exp6b_lambda r1 — новый
CPU-прогон (не recalc).

Протокол (TZ §2, пре-рег):
  L = /data/Qwen/Qwen3.5-4B (32 слоя, D=2560), S = /data/Qwen/Qwen3.5-0.8B
  (24 слоя, D=1024), оба fp32 eager, torch.set_num_threads(4).
  wiki n=1 min32/max64, пин wiki___data_Qwen_Qwen3.5_4B__n1__min32__max64__plain.json
  (REQUIRE_PIN=1 в команде запуска). Пары (l_L, l_S) из uniform_layer_mapping(32,24)
  со шагом 32//5=6: (0,0),(6,4),(12,9),(18,13),(24,18),(30,22).
  token_set = build_global_token_set(S, n=1, K=8) — форма E-6b.
  gap(λ) = Σ_k w_k(1−cos_k) на valid-строках; valid = _valid_mask(J_S,
  J_target(λ), threshold=1e-6) — ОДИН порог во всех ветках (audit v6, TZ §2).
  J_target(λ) = J_L @ E_L^T @ E_S @ G_inv(λ); G_inv(0) = pinv (disk-cache
  results/.gramians), G_inv(λ>0) = (E_S^T E_S + λI)^{−1} (прямой linalg.inv).
  λ-сетка {0, 1, 5, 20, 100}.
Вердикт (TZ §3): bridge_robust_to_lambda ⟺ max_{pair, λ>0} Δrel ≤ 0.10,
Δrel = |gap(λ) − gap(0)| / max(gap(0), 1e-12).

Stage-маркеры: [C7] STAGE <имя> t=<wall_s>. Trackio run — обёртка
experiments/trackio_run.py (запуск только через ./run_one.sh, TZ §5).
Финальный маркер: C7_DONE.

--smoke: 1 пара, λ ∈ {0,1}, только stdout (проверка форм/NaN; НЕ прогон,
trackio не пишется, артефакт не пишется — TZ §5.4).
"""

import argparse
import hashlib
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools"))

import torch  # noqa: E402

from transformers import AutoModelForCausalLM  # noqa: E402

from prism.model.calibration import (  # noqa: E402
    LAST_POOL_FPS,
    build_global_token_set,
    extract_embeddings,
    load_calibration_data,
    uniform_layer_mapping,
)
from prism.model.bridge import (  # noqa: E402
    _gramian_key,
    _inverse_gramian,
    _project_to_vocab,
    _valid_mask,
    _weighted_cosine_loss,
)
from prism.model.jacobian import compute_jacobian_for_tokens  # noqa: E402
from artifact_io import dump_json_atomic  # noqa: E402

L_MODEL = "/data/Qwen/Qwen3.5-4B"
S_MODEL = "/data/Qwen/Qwen3.5-0.8B"
DOMAIN = "wiki"
N_SAMPLES = 1
MIN_LEN, MAX_LEN = 32, 64
K = 8
LAMS = [0.0, 1.0, 5.0, 20.0, 100.0]
THRESHOLD = 1e-6  # общий порог маски во всех ветках (audit v6, TZ §2)
TOL_REL = 0.10  # TZ §3: планка robust
SEED = 42  # формальный: RNG-вызовов в скрипте нет (детерминизм: fp32, eager, пин)
PIN_NAME = "wiki___data_Qwen_Qwen3.5_4B__n1__min32__max64__plain.json"
ARTIFACT = os.path.join(ROOT, "results", "exp6b_lambda.json")
SUMMARY = os.path.join(ROOT, "docs", "dynamic", "STRAYED_C7_RESULT.md")
SCRIPT_PATH = os.path.join(ROOT, "experiments", "_audit_checks", "c7_exp6b_lambda.py")


def stage(name, t0):
    print(f"[C7] STAGE {name} t={time.time() - t0:.1f}", flush=True)


def _sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gap_regularized(J_L, J_S, E_L, E_S, probs, lam, threshold=THRESHOLD):
    """gap(λ) = Σ_k w_k(1−cos_k) на valid-строках; одна формула на обе ветки.

    λ=0 — pinv из disk-cache (тот же _inverse_gramian, что prism.bridge.
    jacobian_gap); λ>0 — (E_S^T E_S + λI)^{−1}. Маска (и порог) — идентичны.
    Возвращает (gap, n_valid).
    """
    if lam == 0.0:
        G_inv = _inverse_gramian(E_S)
    else:
        G = E_S.float().T @ E_S.float()
        G_inv = torch.linalg.inv(G + lam * torch.eye(G.shape[0], dtype=G.dtype))
    J_L_proj = _project_to_vocab(J_L, E_L)
    J_target = J_L_proj @ E_S.float() @ G_inv
    mask = _valid_mask(J_S, J_target, threshold)
    if mask.sum() == 0:
        return 1.0, 0
    return _weighted_cosine_loss(J_S, J_target, probs, mask), int(mask.sum())


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def main(smoke=False):
    t0 = time.time()
    stage("start", t0)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    # --- калибровка (пин обязателен: REQUIRE_PIN=1 в команде запуска) ---
    stage("load_samples", t0)
    samples = load_calibration_data(
        L_MODEL, max_length=MAX_LEN, min_length=MIN_LEN,
        n_samples=N_SAMPLES, domain=DOMAIN,
    )
    if len(samples) != N_SAMPLES:
        raise RuntimeError(f"пин дал {len(samples)} строк вместо {N_SAMPLES} — STOP (TZ §6)")
    ids = samples[0]["input_ids"].to("cpu")
    attn = samples[0]["attention_mask"].to("cpu")
    if not bool(attn.all()):
        raise RuntimeError("attention_mask не all-1 — compute_jacobian_for_tokens "
                           "поддерживает только безпадинговые последовательности — STOP")
    pool_fp = LAST_POOL_FPS.get(DOMAIN)

    # --- число слоёв из конфигов (до загрузки весов; STOP-гейт TZ §1.3) ---
    from transformers import AutoConfig
    def _n_layers(path):
        c = AutoConfig.from_pretrained(path)
        return c.text_config.num_hidden_layers if hasattr(c, "text_config") else c.num_hidden_layers
    n_L = _n_layers(L_MODEL)
    n_S = _n_layers(S_MODEL)
    if (n_L, n_S) != (32, 24):
        raise RuntimeError(f"неожиданное число слоёв: L={n_L}, S={n_S} — STOP (TZ §1.3)")
    mapping = uniform_layer_mapping(n_L, n_S)
    step = len(mapping) // 5  # 32//5 = 6 — TZ §1.4
    sampled = list(mapping.items())[::step]
    if len(sampled) != 6:
        raise RuntimeError(f"ожидается 6 пар, получено {len(sampled)} — STOP (TZ §1.4)")

    import gc

    # --- фаза S (0.8B): токен-сетка, E_S, Грамииан, все J_S; unload (TZ v1.2: память) ---
    stage("load_model_S", t0)
    model_S = AutoModelForCausalLM.from_pretrained(
        S_MODEL, torch_dtype=torch.float32, attn_implementation="eager")
    model_S.eval()
    stage("token_set", t0)
    token_set = build_global_token_set(model_S, samples, K=K)
    if len(token_set) != K:
        raise RuntimeError(f"token_set: {len(token_set)} != K={K} — STOP")
    E_S = extract_embeddings(model_S).detach()
    # --- Грамииан E_S^T E_S (свойство модели, один раз; сверка с E-6b: 1684/12.5) ---
    stage("gramian", t0)
    G_S = E_S.float().T @ E_S.float()
    evals = torch.linalg.eigvalsh(G_S)
    cond_G = torch.linalg.cond(G_S).item()
    lam_min, lam_max = float(evals.min().item()), float(evals.max().item())
    if abs(cond_G - 1684.0) / 1684.0 > 0.01:
        raise RuntimeError(
            f"κ(G_S) = {cond_G:.2f} расходится с E-6b (1684) > 1 % — STOP (TZ §6)")
    J_S_list = []
    for pi, (l_L, l_S) in enumerate(sampled):
        stage(f"J_S{pi}_S{l_S}", t0)
        J_S_list.append(compute_jacobian_for_tokens(model_S, l_S, ids, attn, token_set))
    del model_S
    gc.collect()

    # --- фаза L (4B): E_L, probs_L, все J_L; unload (TZ v1.2: память) ---
    stage("load_model_L", t0)
    model_L = AutoModelForCausalLM.from_pretrained(
        L_MODEL, torch_dtype=torch.float32, attn_implementation="eager")
    model_L.eval()
    E_L = extract_embeddings(model_L).detach()
    stage("probs_L", t0)
    with torch.no_grad():
        logits_L = model_L(input_ids=ids, attention_mask=attn).logits[:, -1, :]
    probs_L = torch.softmax(logits_L[0, token_set], dim=-1)
    J_L_list = []
    for pi, (l_L, l_S) in enumerate(sampled):
        stage(f"J_L{pi}_L{l_L}", t0)
        J_L_list.append(compute_jacobian_for_tokens(model_L, l_L, ids, attn, token_set))
    del model_L
    gc.collect()

    if smoke:
        # TZ §5.4: 1 пара, λ ∈ {0,1}, только stdout; НЕ прогон
        l_L, l_S = sampled[0]
        print(f"[C7] SMOKE pair=({l_L},{l_S})", flush=True)
        J_L, J_S = J_L_list[0], J_S_list[0]
        assert J_L.shape == (K, 2560), f"форма J_L: {tuple(J_L.shape)}"
        assert J_S.shape == (K, 1024), f"форма J_S: {tuple(J_S.shape)}"
        out = {}
        for lam in (0.0, 1.0):
            g, nv = gap_regularized(J_L, J_S, E_L, E_S, probs_L, lam)
            out[f"lam_{lam:g}"] = {"gap": g, "n_valid": nv}
            print(f"[C7] SMOKE lam={lam:g}: gap={g:.6e} n_valid={nv}", flush=True)
        if any(not (v["gap"] == v["gap"]) for v in out.values()):
            print("[C7] SMOKE FAIL: NaN", flush=True)
            raise SystemExit(1)
        print("[C7] SMOKE OK", flush=True)
        return

    # --- основной прогон: 6 пар × 5 λ (модели выгружены; J/E — в памяти) ---
    per_pair = {}
    for pi, (l_L, l_S) in enumerate(sampled):
        stage(f"gap{pi}_L{l_L}_S{l_S}", t0)
        J_L, J_S = J_L_list[pi], J_S_list[pi]
        row = {}
        for lam in LAMS:
            g, nv = gap_regularized(J_L, J_S, E_L, E_S, probs_L, lam)
            row[f"lam_{lam:g}"] = {"gap": float(g), "n_valid": nv}
        g0 = row["lam_0"]["gap"]
        for lam in LAMS:
            if lam == 0.0:
                row[f"lam_{lam:g}"]["delta_abs"] = 0.0
                row[f"lam_{lam:g}"]["delta_rel"] = 0.0
            else:
                d = abs(row[f"lam_{lam:g}"]["gap"] - g0)
                row[f"lam_{lam:g}"]["delta_abs"] = float(d)
                row[f"lam_{lam:g}"]["delta_rel"] = float(d / max(g0, 1e-12))
        per_pair[f"{l_L}->{l_S}"] = row
        del J_L, J_S

    stage("verdict", t0)
    max_rel, max_abs = 0.0, 0.0
    argmax_pair, argmax_lam = None, None
    for pkey, row in per_pair.items():
        for lam in LAMS:
            if lam == 0.0:
                continue
            if row[f"lam_{lam:g}"]["delta_rel"] > max_rel:
                max_rel = row[f"lam_{lam:g}"]["delta_rel"]
                max_abs = row[f"lam_{lam:g}"]["delta_abs"]
                argmax_pair, argmax_lam = pkey, lam
    verdict = "bridge_robust_to_lambda" if max_rel <= TOL_REL else "bridge_sensitive_to_lambda"

    # --- артефакт (dump_json_atomic: allow_nan=False) ---
    stage("artifact", t0)
    pin_path = os.path.join(ROOT, "data", "calib_pins", PIN_NAME)
    gkey = _gramian_key(E_S)
    gfile = os.path.join(ROOT, "results", ".gramians", f"{gkey}.pt")
    meta = {
        "machine": "exp6b_lambda",
        "machine_subrevision": "r2",
        "machine_note": ("r2 = ревью-фикс текстовый (C7-артефакт-ревью MINOR-2: "
                         "формулировка machine_note «числа (2)→r1 идентичны» "
                         "сильнее доказанного); протокол/правила/числа не "
                         "менялись — перепуск детерминирован (seed 42, пин "
                         "58d0612d6a2f3b27, тот же .gramians-кэш), числа r1→r2 "
                         "побайто идентичны (проверено). РАНЕЕ: r1 = "
                         "trackio-совместимый прогон по TZ §2 (лог "
                         "/tmp/exp6b_lambda.log); два незавершённых запуска "
                         "до r1: (1) RC=127 (env-префикс в nice, TZ v1.4: "
                         "фикс на `env`) — эксперимент не стартовал; "
                         "(2) trackio run exp6b_lambda_r1 status=crash "
                         "(20:10–20:17 UTC, duration 375.5, rc=1): кирпич "
                         "dump_json_atomic(ARTIFACT, artifact) — порядок "
                         "аргументов (сигнатура (obj, path)); артефакт не "
                         "записан (crash на шаге artifact, числа прогона (2) "
                         "не сохранены); цепочка смоук→r1 совпадает "
                         "(gap 0->0: 1.016468/1.016442)"),
        "seed": SEED,
        "seed_note": "формальный: RNG-вызовов в скрипте нет",
        "device": "cpu",
        "n_threads": 4,
        "started_at": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        "script_sha256": _sha256_of(SCRIPT_PATH),
        "git_commit": _git_commit(),
        "params": {
            "model_L": L_MODEL, "model_S": S_MODEL,
            "domain": DOMAIN, "n_samples": N_SAMPLES,
            "min_length": MIN_LEN, "max_length": MAX_LEN,
            "K": K, "lams": LAMS, "threshold": THRESHOLD,
            "tol_rel": TOL_REL,
            "pairs": [[li, s] for li, s in sampled],
            "pair_rule": "uniform_layer_mapping(32,24)[::32//5] — TZ §1.4",
        },
        "sources": {
            "model_L": {
                "path": L_MODEL,
                "size_bytes": sum(os.path.getsize(os.path.join(r, f))
                                  for r, _, fs in os.walk(L_MODEL)
                                  for f in fs if f.endswith(".safetensors")),
                "config_sha256": _sha256_of(os.path.join(L_MODEL, "config.json")),
                "num_hidden_layers": n_L, "hidden_size": 2560,
            },
            "model_S": {
                "path": S_MODEL,
                "size_bytes": sum(os.path.getsize(os.path.join(r, f))
                                  for r, _, fs in os.walk(S_MODEL)
                                  for f in fs if f.endswith(".safetensors")),
                "config_sha256": _sha256_of(os.path.join(S_MODEL, "config.json")),
                "num_hidden_layers": n_S, "hidden_size": 1024,
            },
            "pin": {
                "name": PIN_NAME,
                "pool_fp": pool_fp,
                "sha256": _sha256_of(pin_path) if os.path.exists(pin_path) else None,
            },
            "gramian_cache": {
                "key": gkey,
                "file_sha256": _sha256_of(gfile) if os.path.exists(gfile) else None,
                "note": "pinv (E_S^T E_S)^{-1} из disk-cache results/.gramians (λ=0)",
            },
        },
        "token_set": list(token_set),
    }
    artifact = {
        "meta": meta,
        "gramian": {
            "cond": float(cond_G), "lambda_min": lam_min,
            "lambda_max": lam_max, "d": int(G_S.shape[0]),
        },
        "per_pair": per_pair,
        "verdict": {
            "rule": f"max Δrel ≤ {TOL_REL} — TZ §3; "
                    f"Δrel = |gap(λ)−gap(0)|/max(gap(0), 1e-12)",
            "max_rel": float(max_rel),
            "max_abs": float(max_abs),
            "argmax_pair": argmax_pair,
            "argmax_lam": argmax_lam,
            "verdict": verdict,
        },
    }
    dump_json_atomic(artifact, ARTIFACT)  # сигнатура (obj, path) — artifact_io.py
    print(f"[C7] artifact: {ARTIFACT}", flush=True)

    # --- сводка (из тех же чисел, что артефакт) ---
    lines = []
    lines.append("# STRAYED C7 — E-6b: λ-сетка Tikhonov на кросс-модельном мосту (4B → 0.8B)\n")
    lines.append(f"**Вердикт: `{verdict}`** — max Δrel = {max_rel:.4f} "
                 f"({'≤' if verdict == 'bridge_robust_to_lambda' else '>'} {TOL_REL}), "
                 f"на паре {argmax_pair}, λ = {argmax_lam:g}. "
                 f"Правило: TZ §3 (max Δrel ≤ {TOL_REL}; Δrel против λ=0/pinv).\n")
    lines.append("## Числа (из артефакта results/exp6b_lambda.json)\n")
    lines.append(f"Грамиан E_S^T E_S (0.8B): κ = {cond_G:.2f}, "
                 f"λ_min = {lam_min:.4f}, λ_max = {lam_max:.4f} "
                 f"(сверка с E-6b: 1684 / 12.5 — {'совпадает' if abs(cond_G-1684)/1684 < 0.01 else 'РАСХОДИТСЯ'}).\n")
    lines.append("gap(λ) per pair (Δrel — против λ=0):\n")
    lines.append("| pair | λ=0 | λ=1 | λ=5 | λ=20 | λ=100 | max Δrel |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for pkey, row in per_pair.items():
        cells = []
        for lam in LAMS:
            c = row[f"lam_{lam:g}"]
            cells.append(f"{c['gap']:.6e} ({c['delta_rel']:.4f})" if lam else f"{c['gap']:.6e}")
        mrow = max(row[f"lam_{lam:g}"]["delta_rel"] for lam in LAMS if lam)
        lines.append(f"| {pkey} | " + " | ".join(cells) + f" | {mrow:.4f} |")
    lines.append("")
    lines.append("n_valid (λ=0): " +
                 ", ".join(f"{p}: {row['lam_0']['n_valid']}" for p, row in per_pair.items()) + "\n")
    lines.append("## Провенанс\n")
    lines.append(f"- machine: exp6b_lambda **r1** (trackio run `exp6b_lambda_r1`); "
                 f"script_sha256 `{meta['script_sha256'][:16]}…`, git `{meta['git_commit']}`, "
                 f"seed {SEED} (формальный — нет RNG), device cpu, threads 4")
    lines.append(f"- started_at {meta['started_at']} (UTC); лог /tmp/exp6b_lambda.log "
                 f"(RUN_PROVENANCE из trackio-обёртки)")
    lines.append(f"- источники: L = {L_MODEL} (32×2560), S = {S_MODEL} (24×1024); "
                 f"пин `{PIN_NAME}` (pool_fp `{pool_fp}`, sha {str(meta['sources']['pin']['sha256'])[:16]}…); "
                 f"gramian-cache `{gkey}` (sha {str(meta['sources']['gramian_cache']['file_sha256'])[:16]}…)")
    lines.append("- пары (l_L→l_S): " + ", ".join(f"{li}→{s}" for li, s in sampled) +
                 " — uniform_layer_mapping(32,24)[::6] (TZ §1.4)")
    lines.append(f"- token_set (K=8, build_global_token_set по 0.8B, n=1 — TZ §1.5): {token_set}")
    lines.append("- machine_note: " + meta["machine_note"])
    lines.append("")
    lines.append("## Вывод (по числам выше)\n")
    if verdict == "bridge_robust_to_lambda":
        lines.append(f"Мост 4B → 0.8B **устойчив** к Tikhonov-регуляризации до λ = 100: "
                     f"max относительное изменение {max_rel:.2%} ≤ {TOL_REL:.0%} на всех 6 парах "
                     f"(λ = 1, 5, 20, 100 против λ = 0). Карточка E-6b: «нужность λ для моста не "
                     f"проверялась вовсе» — теперь проверена: λ-сетка 6 пар × {{1,5,20,100}} "
                     f"не меняет значения моста на уровне {max_rel:.1%}.")
    else:
        lines.append(f"Мост 4B → 0.8B **чувствителен** к Tikhonov-регуляризации: max "
                     f"Δrel = {max_rel:.4f} > {TOL_REL} на паре {argmax_pair} при λ = "
                     f"{argmax_lam:g} (Δabs = {max_abs:.4f}). Вывод карточки E-6b "
                     f"«регуляризация не нужна» к мосту не переносится — λ = 100 меняет "
                     f"значение моста на {max_rel:.1%}.")
    lines.append("")
    lines.append("C7_DONE")
    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[C7] summary: {SUMMARY}", flush=True)
    stage("finish", t0)
    print("C7_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="1 пара, λ ∈ {0,1}, только stdout (не прогон — TZ §5.4)")
    a = ap.parse_args()
    main(smoke=a.smoke)
