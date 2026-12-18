#!/usr/bin/env python3
"""E-69c HOLDOUT-ветка (волна 0, TZ_add_4-8 §10.0 / Q1-пререг, 17.12, r1).

Дает provenance «absent»-числам E-69c (TZ_add_4-8.md:141-142):
  - «чужие math/code/chat nll 7.6/8.9/7.3 против нормы 1.4/3.3/2.2»
  - «ритм на чужих после терапии −0.145/−0.125/−0.128 против fp32 −0.132/−0.140/−0.143;
     svd8 были −0.26…−0.29»

Спека (фикс до прогона): docs/E69c_holdout_prereg.md. Отклонение от спеки = r2.

Состояния (Qwen3.5-0.8B fp32, каждое с fresh-загрузки base — state0 restore тривиален):
  healthy         = base
  lesion_only     = SVD8 на MLP (down/up/gate_proj, топ-8 сингулярных значений)
  lesion_therapy  = SVD8 + LoRA R=16 из results/e69c/lora_r16.pt, alpha=32 (scale=2.0;
                    альфа выбрана пробой 17.12: воспроизводит якорь E-69c wiki-nll 0.38 → 0.376)
Holdout: math/code/chat × 4 дока (пины n8__min64__max64), disjoint с 8 wiki-доками обучения.
На каждую запись: nll + dip L23 (curves_series, механизм e64_gpu.py с sha-пином).
G12-полнота: assert числа записей ДО записи; атомарный dump; resume нет.
trackio обязателен (AGENTS): run e69c_holdout_r2, group CPU.
"""
import ast
import atexit
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# fla-стаб (сериный паттерн AT0_4/AT0_8): hybrid linear_attention падает на triton в CPU
sys.modules["fla"] = False
sys.modules["fla.ops"] = False
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "10")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(10)
from transformers import AutoModelForCausalLM  # noqa: E402
from prism.model.calibration import load_calibration_data  # noqa: E402
from prism.infra.artifact_io import dump_json_atomic  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = "/data/Qwen/Qwen3.5-0.8B"
MODEL_NAME = "Qwen/Qwen3.5-0.8B"  # имя для load_calibration_data (пины)
CKPT_REL = "results/e69c/lora_r16.pt"
ALPHA = 32.0   # спека п.3: alpha/r = 2.0 (проба 17.12: wiki-nll 0.376 = якорь E-69c 0.38)
R = 16
N_WIKI = 8     # тренировочные (якоря), тот же пул что exp69_therapy.py
N_HO = 4       # holdout на домен (спека п.5: n_holdout ≥ 4)
HO_DOMAINS = ["math", "code", "chat"]
E64_REL = "experiments/kaggle_e64gpu/e64_gpu.py"
E64_PIN_SHA256 = "8c517e18f801fa877dfde9265ed5ce18df1e7d3af705194fc01ff6b150cf7633"
CKPT_PIN_SHA256 = "287b4e56e50637459cb76bf69467c7ceed2c3b49362888bd6467da4175019189"
L_H = 23       # dip-слой (конвенция exp69_therapy.py LAYERS=[1,11,23], dip c[0])

OUT_DIR = os.path.join(REPO, "results", "e69c")
ART = os.path.join(OUT_DIR, "E69C_HOLDOUT.json")
LOG = os.path.join(OUT_DIR, "E69c_holdout_run.log")

# ── лог (tee) ────────────────────────────────────────────────────────────────
_LOG_BUF: list[str] = []


def logline(s: str = "") -> None:
    print(s, flush=True)
    _LOG_BUF.append(str(s))


def _flush_log() -> None:
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(LOG, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG_BUF) + "\n")
    except Exception as e:  # noqa: BLE001 — atexit не должен маскировать основной выход
        print(f"log flush failed: {type(e).__name__}: {e}", file=sys.stderr)


atexit.register(_flush_log)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SCRIPT_PATH = os.path.abspath(__file__)
SELF_SHA = _sha256(SCRIPT_PATH)

# ── trackio (AGENTS: обязательно для локальных CPU-прогонов) ─────────────────
T0 = time.time()
RUN = None
_TK_STATUS = {"v": "not_started"}


def _tk_init() -> None:
    global RUN
    try:
        import trackio

        RUN = trackio.init(
            project="prism",
            name="e69c_holdout_r2",
            group="CPU",
            config={
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "device": "cpu",
                "model": MODEL_DIR,
                "log": LOG,
                "revision": "r2",
                "script_sha": SELF_SHA,
                "ckpt_sha": CKPT_PIN_SHA256,
                "seed": None,  # детерминированный eval, случайности нет
            },
        )
        RUN.log({"started": 1.0}, step=0.0)
        _TK_STATUS["v"] = "running"
    except Exception as e:  # noqa: BLE001 — trackio не должен убивать прогон
        logline(f"trackio init FAILED: {type(e).__name__}: {e} — прогон продолжится без trackio")


def stage(name: str) -> None:
    if RUN is None:
        return
    RUN.log({"stage": name, "stage_s": time.time() - T0}, step=time.time() - T0)


def _tk_atexit() -> None:
    if RUN is None or _TK_STATUS["v"] != "running":
        return
    _TK_STATUS["v"] = "crash"
    try:
        RUN.log({"status": "crash", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                step=time.time() - T0)
        RUN.finish()
    except Exception as e:  # noqa: BLE001
        print(f"trackio crash-finish failed: {type(e).__name__}: {e}", file=sys.stderr)


atexit.register(_tk_atexit)

# ── механизм dip (e64_gpu.py, ast+exec, sha-пин) ─────────────────────────────
E64_PATH = os.path.join(REPO, E64_REL)
assert _sha256(E64_PATH) == E64_PIN_SHA256, (
    f"e64_gpu.py изменился (ожидал {E64_PIN_SHA256[:12]}…): "
    f"перепин + ревизия r2, не править числа молча")
_src = open(E64_PATH, encoding="utf-8").read()
_tree = ast.parse(_src)
_fns = {n.name: ast.get_source_segment(_src, n) for n in _tree.body
        if isinstance(n, ast.FunctionDef)}
_ns: dict = {"np": np}
for _w in ("vpath_units", "dcurve", "curves_series"):
    assert _w in _fns, f"нет {_w} в e64_gpu.py"
    exec(_fns[_w], _ns)  # noqa: S102 — зафиксированный канон (G1′)
curves_series = _ns["curves_series"]


# ── доки ─────────────────────────────────────────────────────────────────────
def _texts_to_docs(texts: list[str], max_length: int, min_length: int) -> list[list[int]]:
    """Plain-путь prism/calibration.py дословно: tokenizer(text, max_length, truncation=True)
    (add_special_tokens — дефолт токенизатора), фильтр len >= min_length."""
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(MODEL_NAME)
    docs = []
    for text in texts:
        toks = tk(text, max_length=max_length, truncation=True, return_tensors="pt")
        if toks["input_ids"].shape[1] >= min_length:
            docs.append(toks["input_ids"][0].tolist())
    return docs


def _pin(name: str) -> tuple[list[str], str]:
    p = Path(os.path.join(REPO, "data", "calib_pins", name))
    meta = json.loads(p.read_text(encoding="utf-8"))
    return list(meta["texts"]), meta["fp"]


# wiki-пин написан со slug'ом локального пути (wiki___data_Qwen_...) — _pin_path с
# model_name="Qwen/Qwen3.5-0.8B" его НЕ находит (load_calibration_data ушёл бы в Hub-стрим;
# правило calibration.py: «прогон на потоке с Hub недопустим») ⇒ читаем пин напрямую.
WIKI_PIN = "wiki___data_Qwen_Qwen3.5_0.8B__n16__min64__max256__plain.json"
_wiki_texts, WIKI_FP = _pin(WIKI_PIN)
assert WIKI_FP == "144c722df3046f2d", (
    f"wiki-пул изменился (fp={WIKI_FP}, ожид. 144c722df3046f2d — пул exp69_therapy.py "
    "и пробы 17.12): другой пул = ревизия r2")
WIKI_DOCS = _texts_to_docs(_wiki_texts, max_length=256, min_length=64)[:N_WIKI]
assert len(WIKI_DOCS) == N_WIKI, f"wiki-доков после фильтра {len(WIKI_DOCS)} != {N_WIKI}"
logline(f"[docs] wiki: пин {WIKI_PIN} fp={WIKI_FP}, доков={len(WIKI_DOCS)}")

HO_DOCS: list[tuple[str, list[int]]] = []
PIN_FPS: dict[str, str] = {"wiki": WIKI_FP}
for _d in HO_DOMAINS:
    _p = load_calibration_data(MODEL_NAME, max_length=64, min_length=64,
                               n_samples=8, domain=_d)  # находит пин {d}__Qwen_...__n8__min64__max64
    for i, doc in enumerate(_p[:N_HO]):
        HO_DOCS.append((f"{_d}_{i}", doc["input_ids"][0].tolist()))
    _slug = re.sub(r"[^0-9A-Za-z.]+", "_", MODEL_NAME)
    _meta = json.loads(Path(REPO, "data", "calib_pins",
                            f"{_d}__{_slug}__n8__min64__max64__plain.json")
                       .resolve().read_text(encoding="utf-8"))
    PIN_FPS[_d] = _meta["fp"]
logline(f"[docs] holdout: {len(HO_DOCS)} доков ({N_HO}/домен, math/code/chat), pin fps={PIN_FPS}")

# disjoint: доменное разделение + assert префиксов (паттерн AT0_8 §4)
_train16 = [tuple(w[:16]) for w in WIKI_DOCS]
for _name, _ids in HO_DOCS:
    assert tuple(_ids[:16]) not in _train16, f"holdout {_name} пересекается с wiki-пулом по first-16-token"
assert len({tuple(w) for w in WIKI_DOCS}) == len(WIKI_DOCS), "wiki-доки дублируются"
assert len({tuple(ids) for _, ids in HO_DOCS}) == len(HO_DOCS), "holdout-доки дублируются"

# ── модель ───────────────────────────────────────────────────────────────────
def _base():
    m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    return m


def _svd8(m) -> None:
    """Поражение MLP: топ-8 сингулярных значений, остальное обнулено (как в exp69_therapy.py)."""
    with torch.no_grad():
        for lyr in m.model.layers:
            for nm in ("down_proj", "up_proj", "gate_proj"):
                W = getattr(lyr.mlp, nm).weight
                U, S, Vh = torch.linalg.svd(W.data.float(), full_matrices=False)
                S2 = S.clone()
                S2[8:] = 0
                W.data = (U @ torch.diag(S2) @ Vh).to(W.dtype)


def _apply_lora(m, lora: dict) -> int:
    """W += (B@A)*(ALPHA/R) на всех 66 линиях (A_log не линия — ключи A/B)."""
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora.items():
        if k.split(".")[-1] in ("A", "B"):
            pairs.setdefault(".".join(k.split(".")[:-1]), {})["A" if k.endswith(".A") else "B"] = v
    n = 0
    for base, ab in pairs.items():
        mod = m
        for p in base.split("."):
            mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
        mod.weight.data = mod.weight.data + (ab["B"] @ ab["A"]).to(mod.weight.dtype) * (ALPHA / R)
        n += 1
    return n


def _build(state: str, lora: dict):
    m = _base()
    if state in ("lesion_only", "lesion_therapy"):
        _svd8(m)
    if state == "lesion_therapy":
        n = _apply_lora(m, lora)
        assert n == 66, f"ожидается 66 линий LoRA, применено {n}"
    return m


def evalm(m, docs: list[tuple[str, list[int]]]) -> list[dict]:
    """per-doc: nll (CE на позициях 1..T) + dip L23 (curves_series на hidden L23)."""
    caps: dict[int, torch.Tensor] = {}
    h23 = m.model.layers[L_H].register_forward_hook(
        lambda mod, i, o: caps.__setitem__(L_H, o.detach()))
    rows = []
    for name, ids in docs:
        t = torch.tensor([ids])
        with torch.no_grad():
            o = m(input_ids=t, use_cache=False)
            nll = float(torch.nn.functional.cross_entropy(
                o.logits[0, :-1].float(), t[0, 1:]))
            h = caps[L_H][0, : len(ids)].to(torch.float32).numpy()
            dip = float(curves_series(h)["dip"])
        rows.append({"doc": name, "domain": "wiki" if name.startswith("wiki") else name.split("_")[0],
                     "tokens": len(ids), "nll": nll, "dip": dip})
    h23.remove()
    return rows


# ── главный проход ───────────────────────────────────────────────────────────
def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    _tk_init()
    # Фикс 17.12 (р1-дефект): started_at фиксировать в СТАРТЕ main(), а не в конце
    # (в r1 meta.started_at == finished_at — момент сборки артефакта; фактический старт
    # r1 = trackio t=0 config / stdout-лог). Следующий прогон = ревизия r2.
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    ckpt_path = os.path.join(REPO, CKPT_REL)
    assert _sha256(ckpt_path) == CKPT_PIN_SHA256, "lora_r16.pt изменился: ревизия r2"
    lora = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    logline(f"[ckpt] {CKPT_REL} keys={len(lora)} sha={_sha256(ckpt_path)[:16]}…")

    # layer_types из config (волна 0 TZ: зафиксировать в артефактах)
    cfg = json.loads(open(os.path.join(MODEL_DIR, "config.json")).read())
    layer_types = list(cfg["text_config"]["layer_types"])

    # якоря-контроли читаются первыми (checklist п.6): healthy wiki-nll ДО поражения
    states = ["healthy", "lesion_only", "lesion_therapy"]
    wiki_named = [(f"wiki_{i}", ids) for i, ids in enumerate(WIKI_DOCS)]
    results: dict[str, dict] = {}

    for state in states:
        stage(state)
        t_s = time.time()
        m = _build(state, lora)
        wiki_rows = evalm(m, wiki_named)
        ho_rows = evalm(m, HO_DOCS)
        del m  # fresh load per state: state0 restore тривиален (спека п.2)
        # G12-полнота: assert числа записей ДО записи (TZ §Q1)
        assert len(wiki_rows) == N_WIKI, f"G12: wiki-записей {len(wiki_rows)} != {N_WIKI}"
        assert len(ho_rows) == N_HO * len(HO_DOMAINS), (
            f"G12: holdout-записей {len(ho_rows)} != {N_HO * len(HO_DOMAINS)}")

        def _agg(rows):
            out = {}
            for dom in (["wiki"] if rows[0]["domain"] == "wiki" else HO_DOMAINS):
                rs = [r for r in rows if r["domain"] == dom]
                out[dom] = {
                    "nll_mean": float(np.mean([r["nll"] for r in rs])),
                    "dip_median": float(np.median([r["dip"] for r in rs])),
                    "n": len(rs),
                    "records": rs,
                }
            return out

        results[state] = {"wiki_train": _agg(wiki_rows), "holdout": _agg(ho_rows)}
        logline(f"[{state}] {time.time() - t_s:.0f}s | wiki-nll "
                f"{results[state]['wiki_train']['wiki']['nll_mean']:.3f} "
                f"(dip {results[state]['wiki_train']['wiki']['dip_median']:+.4f}) | "
                + " ".join(f"{d}: nll {results[state]['holdout'][d]['nll_mean']:.3f} "
                           f"dip {results[state]['holdout'][d]['dip_median']:+.4f}"
                           for d in HO_DOMAINS))

    # якоря-контроли (спека п.9)
    th = results["lesion_therapy"]["wiki_train"]["wiki"]["nll_mean"]
    anchor_drift = not (0.1 <= th <= 1.0)
    if anchor_drift:
        logline(f"WARNING: lesion_therapy wiki-nll {th:.3f} вне полосы [0.1, 1.0] — "
                "восстановление E-69c-модели под вопросом (якорь 0.38)")

    git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip()
    artifact = {
        "meta": {
            "script": os.path.relpath(SCRIPT_PATH, REPO),
            "script_sha": SELF_SHA,  # имя ключа по конвенции tools/gate_provenance.py (SHA_KEYS)
            "git_commit": git_commit,
            "revision": "r2",
            "spec": "docs/E69c_holdout_prereg.md",
            "model": MODEL_DIR,
            "layer_types": layer_types,
            "lora_ckpt": CKPT_REL,
            "lora_ckpt_sha256": CKPT_PIN_SHA256,
            "lora_lines": 66,
            "lora_R": R,
            "lora_alpha": ALPHA,
            "lora_scale_alpha_over_r": ALPHA / R,
            "e64_file": E64_REL,
            "e64_file_sha256": E64_PIN_SHA256,
            "pin_fps": PIN_FPS,
            "n_wiki_train": N_WIKI,
            "n_holdout_per_domain": N_HO,
            "holdout_domains": HO_DOMAINS,
            "dip_layer": L_H,
            "state0_restore": "fresh load per state; общей мутации нет (спека п.2)",
            "g12_completeness": f"{N_WIKI} wiki + {N_HO * len(HO_DOMAINS)} holdout записей на состояние, asserted до записи",
            "anchor_drift": anchor_drift,
            "r1_artifact_note": "results/e69c/E69C_HOLDOUT.json r1 (file sha256 0b8bc11c84489cef4fdcce7ae53b81f6ef756d3cc287704736951ac74029a06a): meta.started_at==finished_at (дефект r1) и meta.script_sha256 (не G7-ключ) ⇒ заменён этим r2-прогоном; числа детерминированные и ожидаются идентичными",
            "anchors_probe_1712": {
                "healthy_wiki_nll": 3.159,
                "svd8_wiki_nll": 10.219,
                "lesion_therapy_wiki_nll_alpha32": 0.376,
                "e69c_prose_anchor_wiki_nll": 0.38,
            },
            "started_at": started_at,
            "finished_at": None,  # заполняется до dump
            "status": "ok",
        },
        "states": results,
        "anchors_prose_absent": {
            "source": "docs/TZ_add_4-8.md:141-142 (provenance: absent — кода holdout-ветки не было)",
            "therapy_holdout_nll_math_code_chat": [7.6, 8.9, 7.3],
            "norm_fp32_holdout_nll_math_code_chat": [1.4, 3.3, 2.2],
            "therapy_holdout_dip_math_code_chat": [-0.145, -0.125, -0.128],
            "fp32_holdout_dip_math_code_chat": [-0.132, -0.140, -0.143],
            "svd8_holdout_dip_range": [-0.29, -0.26],
        },
    }
    artifact["meta"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    dump_json_atomic(artifact, ART, indent=1)
    stage("dump")
    logline(f"[artifact] {ART}")
    logline("E69C_HOLDOUT_DONE")


if __name__ == "__main__":
    main()
    _TK_STATUS["v"] = "done"
    if RUN is not None:
        # F1 (ревью R1): флеш ДО md5 — иначе md5 прошлого прогона/None (буфер ещё не в файле)
        _flush_log()
        log_md5 = hashlib.md5(open(LOG, "rb").read()).hexdigest() if os.path.exists(LOG) else None
        RUN.log({"status": "ok", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "log_md5": log_md5}, step=time.time() - T0)
        RUN.finish()
    _flush_log()
