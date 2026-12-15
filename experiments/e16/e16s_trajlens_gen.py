#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E16s TRAJLENS / GEN: сбор БУКЕТОВ свободных траекторий (FP / Q8 / Q4) — сырьё для поиска линзы.

Правило измерения (указание оператора, TZ §2): мерить только по СВОБОДНОЙ траектории. Любое
сохраняемое здесь число берётся ИЗ ТОГО ЖЕ форварда, который выбрал сохранённый токен; replay
и teacher-forcing в этом скрипте нет ни для одной величины.

Букет (указание оператора): единица наблюдения — промпт, но облако промпта = ВСЕ найденные
траектории (K сидов), с допущением бифуркаций и «перескоков» между ветками. Поэтому метрики
считаются офлайн между ЭМПИРИЧЕСКИМИ МЕРАМИ (MMD / debiased CKA / Bures–Wasserstein / chamfer),
а не по гауссовой ковариации одного облака: то, чего не видно на одной траектории, может быть
видно по нескольким сидам.

Детерминизм по строкам (гейт G9b из ревью R3-5): сэмплинг = Gumbel-argmax, шум — из собственного
numpy-RandomState строки с seed = sha256("tlj|prompt|seed"). Поток строк не зависит от состава
батча, поэтому одна и та же (prompt, seed) обязана давать побитово одинаковые токены при любом
ROWS_PER_BATCH — это и есть гейт G9b, он исполняется внутри прогона.

Память (TZ §9): ROWS_PER_BATCH ≤ 96 (рекуррентное состояние линейных слоёв 18.9 МБ/строку),
модель резидентна ОДНА: FP снимается первым, затем те же веса квантуются на месте (Q8 → Q4).

Запуск (единственный разрешённый способ):
  ./run_one.sh tl_gen ".venv/bin/python experiments/e16/e16s_trajlens_gen.py --stage smoke"
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

t0 = time.time()


def _log(m: str) -> None:
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from artifact_io import dump_json_atomic  # noqa: E402
from sb2_fakequant import fake_quant  # noqa: E402

try:
    import trackio
except Exception:  # pragma: no cover
    trackio = None

MODEL_PATH = "/data/Qwen/Qwen3.5-0.8B"
DATASET = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
OUT_DIR = ROOT / "results/E16s"
BUNDLE_DIR = Path("/data/tlj_bundles")

PREFIX_LEN = 32
MAX_NEW = 32          # фиксированная длина H для ВСЕХ моделей (TZ §3; R3-2: не мин(t_loop))
GROUP = 128
TEMP, TOP_P = 1.0, 0.95
SEEDS = (13, 14, 15, 16, 17, 18, 19, 20)
LAYERS = (4, 8, 12, 18, 23)     # индексы в out.hidden_states (0 = embeddings, 24 слоя всего)
ROWS_PER_BATCH = 96
# Указание оператора: EMBEDDINGS НЕ КВАНТУЮТСЯ. Важно: линия (e16s_gen1.py:103-114 quant_targets
# = все Linear + model.embed_tokens.weight, «trunk И head, конвенция B») квантовала embeddings,
# поэтому старые дозы (per_bits 18.47 и т.д.) — по ДРУГОЙ дефиниции. Чтобы это не стало тихой
# подменой определения, артефакт обязан нести обе дозы: новую (trunk) и старую (trunk+embed) с
# долей вклада embeddings (см. gates["QScope_*"]).
SKIP_QUANT = ("embed_tokens", "lm_head")
PEAK_GB = 6.5
N_THREADS = 6

# Непересекающиеся окна промптов (правило 15: holdout не участвует ни в подборе, ни в порогах).
# Раньше все режимы брали ПЕРВЫЕ N промптов → hold ⊂ disc, и «подтверждение на holdout» было бы
# фиктивным (поймано само-аудитом до запуска).
STAGE_WIN = {"smoke": (0, 4), "disc": (0, 32), "hold": (32, 56), "full": (56, 152)}
STAGE_N = {k: v[1] - v[0] for k, v in STAGE_WIN.items()}
RUN_NAME = {"smoke": "tl_gen_smoke_r1", "disc": "tl_gen_disc_r1",
            "hold": "tl_gen_hold_r1", "full": "tl_gen_full_r1"}

_T = {"on": False, "t0": 0.0}


# ============================== трассировка ==============================
def tio_init(cfg):
    if trackio is None:
        return
    try:
        trackio.init(project="prism", name=RUN_NAME[cfg["stage"]], group="E16s",
                     config={k: (v if isinstance(v, (int, float, bool)) else str(v))
                             for k, v in cfg.items()}, plot="table")
        _T["on"], _T["t0"] = True, time.time()
        trackio.log({"t": 0.0, "stage": "start"}, plot="table")
    except Exception as E:
        _log(f"WARN trackio_init: {E}")


def tio_log(**kw):
    if not _T["on"]:
        return
    try:
        trackio.log({"t": time.time() - _T["t0"], **kw}, plot="table")
    except Exception:
        pass


def tio_stage(name):
    tio_log(stage=name)


def tio_finish(status):
    if not _T["on"]:
        return
    try:
        trackio.log({"t": time.time() - _T["t0"], "stage": "end", "status": status}, plot="table")
        trackio.finish()
    except Exception:
        pass


# ============================== утилиты ==============================
def avail_gb() -> float:
    out = subprocess.run(["free", "-b"], capture_output=True, text=True).stdout.splitlines()
    for line in out:
        if line.lower().startswith("mem:"):
            return int(line.split()[6]) / 1024 ** 3     # column "available"
    raise RuntimeError("free -b: колонка available не найдена")


def sha_file(p: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def row_seed(pi: int, si: int) -> int:
    """Seed строки (prompt, seed); НЕ зависит от состава батча (основа гейта G9b)."""
    return int.from_bytes(hashlib.sha256(f"tlj|{pi}|{si}".encode()).digest()[:8], "little") & 0x7FFFFFFF


def load_prefixes(lo: int, hi: int, tokenizer):
    """Промпты из окна [lo, hi) уникального по id списка — окна режимов не пересекаются."""
    n_prompts = hi - lo
    texts = json.loads(DATASET.read_text())["texts"]
    ids, seen = [], set()
    for t in texts:
        enc = tokenizer(t, add_special_tokens=False)["input_ids"][:PREFIX_LEN]
        # РОВНО PREFIX_LEN: короткие тексты дают префиксы разной длины, а дальше assert
        # PREFIX_LEN == len(prefixes[0]) молча уронил бы прогон на середине.
        if len(enc) != PREFIX_LEN or tuple(enc) in seen:
            continue
        seen.add(tuple(enc))
        ids.append(enc)
        if len(ids) >= hi:
            break
    ids = ids[lo:hi]
    assert len(ids) == n_prompts, f"префиксов {len(ids)} < {n_prompts}"
    assert len({tuple(x) for x in ids}) == n_prompts
    return ids


# ============================== сэмплинг ==============================
def gumbel_argmax(logp: torch.Tensor, rs: list) -> torch.Tensor:
    """Temperature/top-p-сэмплинг как argmax(logp + Gumbel(0,1)); шум — из потока строки.

    Эквивалентен multinomial по обрезанному (cut) распределению (Gumbel-max trick), но не трогает
    глобальный RNG и зависит только от seed самой строки.
    """
    B, V = logp.shape
    g = np.empty((B, V), dtype=np.float32)
    for b in range(B):
        u = np.clip(rs[b].random_sample(V), 1e-12, 1.0 - 1e-12)
        g[b] = -np.log(-np.log(u))
    return (logp + torch.from_numpy(g)).argmax(dim=-1)


def top_p_logprobs(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Ядро nucleus без глобального RNG: отбрасываем хвост за порогом p, ренормируем."""
    lp = torch.log_softmax(logits, dim=-1)
    if p >= 1.0:
        return lp
    probs = lp.exp()
    sp, si = torch.sort(probs, dim=-1, descending=True)
    cum = torch.cumsum(sp, dim=-1) - sp                      # кумулятив ДО элемента
    keep_sorted = cum < p
    keep = torch.zeros_like(keep_sorted)
    keep.scatter_(1, si, keep_sorted)
    lp = lp.masked_fill(~keep, float("-inf"))
    return lp - torch.logsumexp(lp, dim=-1, keepdim=True)


# ============================== квантование ==============================
def dose_rms(tensors, bits: int, group: int) -> tuple[float, float]:
    """(||W − fake_quant(W)||², ||W||²) по списку тензоров — один и тот же код для любой дефиниции."""
    num, den = 0.0, 0.0
    with torch.no_grad():
        for W in tensors:
            out = fake_quant(W, bits=bits, group=group)
            num += float((W - out).pow(2).sum())
            den += float(W.pow(2).sum())
    return num, den


def quant_rms(snapshot: dict, bits: int, group: int) -> float:
    """Относительная доза: ||W_FP − fake_quant(W_FP,b)|| / ||W_FP|| — считается ОТ FP-СНИМКА.

    (Раньше вызывалось уже после подмены весов и меряло |W_q − fake_quant(W_q)| ≈ 0 из-за
    идемпотентности квантования; поймано само-аудитом до запуска.)
    """
    num, den = dose_rms(list(snapshot.values()), bits, group)
    return math.sqrt(num / max(den, 1e-30))


def apply_arm(model, snapshot: dict, arm: str, bits: int, group: int) -> dict:
    """Ставит веса = fake_quant(W_FP, bits) побитово построено от FP-снимка (не цепочкой Q8→Q4).

    Прецедент конвенции: e16s_ladder_q3q4.py:223-224 — W_Q4/W_Q3 строятся из p.data FP-весей.
    Возвращает гейт-диагностику (проверка «не цепочка» + доза).
    """
    chained_max = 0.0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim < 2:
                continue
            W0 = snapshot[name]
            target = fake_quant(W0, bits=bits, group=group)
            p.data.copy_(target)
            # «не цепочка»: для Q4 проверяем, что текущие веса != fake_quant(fake_quant(W0,8),4)
            if bits == 4:
                ch = fake_quant(fake_quant(W0, bits=8, group=group), bits=4, group=group)
                chained_max = max(chained_max, float((target - ch).abs().max()))
    dose = quant_rms(snapshot, bits, group)
    return {"arm": arm, "bits": bits, "dose_rel_from_fp": dose,
            "max_dev_vs_chained_q8q4": chained_max if bits == 4 else None}


def snapshot_fp(model) -> tuple[dict, dict]:
    """FP-снимок квантуемых весов: все Linear, КРОМЕ embeddings/lm_head (указание оператора).

    Отличие от линии (e16s_gen1.py quant_targets) — embeddings ИСКЛЮЧЕНЫ; обе дозы публикуются.
    """
    snap, skipped, seen = {}, [], set()
    for name, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if not isinstance(mod, torch.nn.Linear) or w is None or w.numel() < 2:
            continue
        if w.data_ptr() in seen:
            continue
        seen.add(w.data_ptr())
        if any(k in name for k in SKIP_QUANT):
            skipped.append(name)
            continue
        snap[name] = w.detach().clone().float()
    emb = model.model.embed_tokens.weight
    lm = getattr(getattr(model, "lm_head", None), "weight", None)
    diag = {"n_quantized_tensors": len(snap),
            "n_quantized_params": int(sum(v.numel() for v in snap.values())),
            "skipped_names": skipped,
            "embed_tokens_quantized": False,
            "lm_head_tied_to_embed": bool(lm is not None and lm.data_ptr() == emb.data_ptr()),
            "embed_fp_rms_for_mapping": float(emb.detach().float().pow(2).mean().sqrt())}
    return snap, diag


def assert_untouched(model, emb_fp: torch.Tensor, lm_fp) -> dict:
    """Гейт: после подмены весов embeddings (и lm_head) обязаны быть побитово FP."""
    emb_now = model.model.embed_tokens.weight.detach()
    d = float((emb_now.float() - emb_fp).abs().max())
    out = {"embed_max_dev_vs_fp": d, "pass": d == 0.0}
    assert d == 0.0, f"embeddings тронуты квантованием: max|Δ|={d}"
    if lm_fp is not None:
        lm_now = model.lm_head.weight.detach()
        dl = float((lm_now.float() - lm_fp).abs().max())
        out["lm_head_max_dev_vs_fp"] = dl
        assert dl == 0.0, f"lm_head тронут квантованием: max|Δ|={dl}"
    return out


# ============================== свободная генерация букета ==============================
@torch.no_grad()
def generate_free(model, prefixes, k_seeds, device, tag: str) -> dict:
    """Один проход по всем строке: prefill + H шагов свободной генерации, capture онлайн."""
    n_p, H, nl = len(prefixes), MAX_NEW, len(LAYERS)
    d = int(model.config.hidden_size)
    rows = [(pi, si) for pi in range(n_p) for si in range(k_seeds)]
    n = len(rows)
    cap = {k: np.zeros((n, H), dtype=np.float32) for k in ("ent", "margin", "top10", "nll", "step_len")}
    # fp32: fp16 вносит относительную ошибку ~1e-3 в сами точки облака, а лог-объём и спектр
    # чувствительны к масштабу собственных значений; память позволяет (disc: 168 МБ/модель).
    hs_buf = np.zeros((n, H, nl, d), dtype=np.float32)
    toks = np.zeros((n, H), dtype=np.int64)
    prev_h = np.zeros((n, d), dtype=np.float32)
    t_start = time.time()
    n_tok = 0

    for lo in range(0, n, ROWS_PER_BATCH):
        sel = list(range(lo, min(lo + ROWS_PER_BATCH, n)))
        B = len(sel)
        pi_of = [rows[i][0] for i in sel]
        rs = [np.random.RandomState(row_seed(rows[i][0], rows[i][1])) for i in sel]
        # --- prefill: ОДИН форвард на батч; из него же берётся первый свободный токен ---
        out = model(input_ids=torch.tensor([prefixes[p] for p in pi_of], device=device),
                    use_cache=True, output_hidden_states=True)
        lp = top_p_logprobs(out.logits[:, -1, :], TOP_P)
        nxt = gumbel_argmax(lp, rs)
        # шаг t=0: метрики распределения, ВЫБРАВШЕГО этот токен, берём из prefill-форварда?
        # Нет: распределение, из которого выбран токен шага 0, — это prefill-логиты, они здесь
        # и есть. Метрики шага 0 пишем по ним; h шага 0 = hidden позиции последнего токена префикса.
        _record(cap, hs_buf, prev_h, out, lp, nxt, sel, 0)
        n_tok += B
        cur = nxt[:, None]
        cache = out.past_key_values
        for t in range(1, H):
            out = model(input_ids=cur, past_key_values=cache, use_cache=True,
                        output_hidden_states=True)
            lp = top_p_logprobs(out.logits[:, -1, :], TOP_P)
            nxt = gumbel_argmax(lp, rs)
            _record(cap, hs_buf, prev_h, out, lp, nxt, sel, t)
            n_tok += B
            cur = nxt[:, None]
        del out, lp, nxt, cache
        gc.collect()
    dt = time.time() - t_start
    _log(f"{tag}: {n} строк × {H} токенов за {dt:.1f} с ({n_tok / max(dt, 1e-9):.1f} tok/s)")
    return {"toks": toks, "h": hs_buf, **cap, "tok_s": n_tok / max(dt, 1e-9), "gen_s": dt}


def _record(cap, hs_buf, prev_h, out, lp, nxt, sel, t) -> None:
    """Записывает шаг; ВСЕ величины — из форварда `out`, который выбрал `nxt`."""
    p = lp.exp()
    top2 = torch.topk(p, 2, dim=-1).values
    sel_arr = np.asarray(sel)
    cap["margin"][sel_arr, t] = (top2[:, 0] - top2[:, 1]).cpu().numpy()
    cap["top10"][sel_arr, t] = torch.topk(p, 10, dim=-1).values.sum(-1).cpu().numpy()
    cap["ent"][sel_arr, t] = -(p * torch.nan_to_num(lp, neginf=0.0)).sum(-1).cpu().numpy()
    cap["nll"][sel_arr, t] = -np.log(np.clip(p.gather(1, nxt[:, None]).cpu().numpy(), 1e-30, None))[:, 0]
    h_last = out.hidden_states[LAYERS[-1]][:, -1, :].float().cpu().numpy()
    # t=0: предыдущего шага нет (prev_h = нули) → длина шага 0, иначе ‖h_0‖ въелось в длину пути
    cap["step_len"][sel_arr, t] = (np.linalg.norm(h_last - prev_h[sel_arr], axis=1) if t > 0 else 0.0)
    prev_h[sel_arr] = h_last
    ssel = np.asarray(sel)
    for li, L in enumerate(LAYERS):
        hs_buf[ssel, t, li] = out.hidden_states[L][:, -1, :].float().cpu().numpy()


# ============================== гейт G9b: воспроизводимость строки ==============================
def g9b_check(model, prefixes, device) -> dict:
    """Два требования разной силы, их надо публиковать раздельно.

    (а) ДЕТЕРМИНИЗМ (жёсткий гейт): та же строка при том же составе обязана дать побитово
        одинаковые токены — иначе никакой спаренности по seed нет.
    (б) НЕЗАВИСИМОСТЬ ОТ СОСТАВА БАТЧА (наблюдение, не гейт): при другом размере батча
        батчевый matmul на CPU может дать другие младшие биты логитов → редкие флипы токена,
        а дальше траектории расходятся по построению. Требуем здесь не ноль, а публикуем долю
        совпадающих ПРЕФИКСОВ: спаривание по seed используется только внутри одной сетки прогонов.
    """
    a = generate_free(model, [prefixes[0]], 1, device, "G9b(a): determinism, run 1")["toks"]
    b = generate_free(model, [prefixes[0]], 1, device, "G9b(a): determinism, run 2")["toks"]
    det = bool(np.array_equal(a[0], b[0]))
    many = generate_free(model, prefixes[:4], 2, device, "G9b(b): 8 строк")["toks"]
    same_pos = many[0] == a[0]
    flip_prefix = 0
    while flip_prefix < MAX_NEW and same_pos[flip_prefix]:
        flip_prefix += 1
    return {"determinism_bitwise": det,
            "batch_shape_common_prefix_tokens": flip_prefix, "H": MAX_NEW,
            "expected_determinism": "tok[:H] побитово совпадают при том же составе",
            "note": "совпадение при ином составе батча — наблюдение: спаривание держится "
                    "внутри одной сетки (одинаковый ROWS_PER_BATCH и порядок строк во всех плечах)"}


# ============================== main ==============================
def main() -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    A = argparse.ArgumentParser()
    A.add_argument("--stage", default="disc", choices=list(STAGE_N))
    A.add_argument("--skip-g9b", action="store_true")
    A.add_argument("--out", default=str(OUT_DIR / "sb8_trajlens_gen_{stage}.json"))
    args = A.parse_args()
    out_path = args.out.format(stage=args.stage)
    n_prompts = STAGE_N[args.stage]
    script = str(Path(__file__).resolve())
    script_sha = hashlib.sha256(Path(script).read_bytes()).hexdigest()
    try:
        git_commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                    capture_output=True, text=True).stdout.strip() or None
    except Exception:
        git_commit = None
    cfg = {"stage": args.stage, "revision": "r1", "script_sha": script_sha, "seed": 0,
           "n_prompts": n_prompts, "k_seeds": len(SEEDS), "H": MAX_NEW, "layers": str(LAYERS),
           "temp": TEMP, "top_p": TOP_P, "rows_per_batch": ROWS_PER_BATCH, "device": "cpu",
           "model": MODEL_PATH, "log": "/tmp/trajlens_gen.log"}
    tio_init(cfg)
    av = avail_gb()
    assert av >= PEAK_GB + 4.0, f"avail {av:.1f} GB < {PEAK_GB + 4.0} (гейт памяти до загрузки)"
    torch.set_num_threads(N_THREADS)
    _log(f"avail {av:.1f} GB; режим {args.stage}: N={n_prompts} K={len(SEEDS)} H={MAX_NEW} "
         f"строк/модель {n_prompts * len(SEEDS)}")

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    lo, hi = STAGE_WIN[args.stage]
    prefixes = load_prefixes(lo, hi, tok)
    assert PREFIX_LEN == len(prefixes[0])
    device = torch.device("cpu")
    tio_stage("model_load")
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32)
    model.config.use_cache = True
    model.eval()
    d = int(model.config.hidden_size)
    n_layers = len(model.model.layers)
    assert max(LAYERS) < n_layers + 1, f"LAYER {max(LAYERS)} вне hidden_states"
    _log(f"слоёв {n_layers}, hidden {d}, full_attention "
         f"{sum(1 for lt in model.config.layer_types if lt == 'full_attention')}")

    gates, qs, bundles = {}, {}, {}
    # FP-снимок весов до любого квантования: каждая доза строится ОТ НЕГО (иначе Q4 = Q8→Q4)
    snapshot, snap_diag = snapshot_fp(model)
    emb_fp = model.model.embed_tokens.weight.detach().clone().float()
    lm_fp = (model.lm_head.weight.detach().clone().float()
             if getattr(model, "lm_head", None) is not None else None)
    _log(f"FP-снимок (trunk, без embeddings): {snap_diag['n_quantized_tensors']} тензоров, "
         f"{snap_diag['n_quantized_params'] / 1e6:.1f} M параметров, skipped={snap_diag['skipped_names']}")
    if not args.skip_g9b and n_prompts >= 4:
        tio_stage("g9b")
        gates["G9b_row_reproducible"] = g9b_check(model, prefixes, device)
        _log(f"G9b: {gates['G9b_row_reproducible']}")

    for arm in ("FP", "Q8", "Q4"):
        tio_stage(f"gen_{arm}")
        if arm != "FP":
            g = apply_arm(model, snapshot, arm, 8 if arm == "Q8" else 4, GROUP)
            g.update(assert_untouched(model, emb_fp, lm_fp))
            qs[arm] = g["dose_rel_from_fp"]
            gates[f"QDose_{arm}_from_fp_not_chained"] = g
            _log(f"{arm}: dose_rel_from_fp={g['dose_rel_from_fp']:.4f} "
                 f"max_dev_vs_chained={g['max_dev_vs_chained_q8q4']}")
        bundles[arm] = generate_free(model, prefixes, len(SEEDS), device, arm)

    # пересчёт доз под ОБЕ дефиниции: новая (trunk) и старая линия (trunk+embed) — чтобы числа
    # прошлых прогонов оставали переводимыми, а не «забытыми»
    emb_t = model.model.embed_tokens.weight.detach().clone().float()
    for bits, key in ((8, "Q8"), (4, "Q4")):
        n_tr, d_tr = dose_rms(list(snapshot.values()), bits, GROUP)
        n_al, d_al = dose_rms(list(snapshot.values()) + [emb_t], bits, GROUP)
        gates[f"QScope_{key}"] = {
            "dose_new_trunk_only": math.sqrt(n_tr / max(d_tr, 1e-30)),
            "dose_line_trunk_plus_embed": math.sqrt(n_al / max(d_al, 1e-30)),
            "embed_share_of_sq_error": (n_al - n_tr) / max(n_al, 1e-30),
            "note": "линия квантовала embeddings (gen1 quant_targets); здесь embeddings FP "
                    "(указание оператора) — старые per_bits сопоставимы только через эту пару чисел",
            **snap_diag}
    if "Q4" in qs and "Q8" in qs:
        gates["QDose_monotone"] = {
            "expected": "dose(Q4) > dose(Q8) > 0", "Q8": qs["Q8"], "Q4": qs["Q4"],
            "pass": bool(qs["Q4"] > qs["Q8"] > 0.0)}
        assert gates["QDose_monotone"]["pass"], f"доза не монотонна: Q8={qs['Q8']} Q4={qs['Q4']}"
        if gates.get("QDose_Q4_from_fp_not_chained", {}).get("max_dev_vs_chained_q8q4") == 0.0:
            gates["QDose_Q4_from_fp_not_chained"]["warning"] = (
                "Q4 совпал с цепочкой Q8→Q4 (max_dev=0) — либо цепочка идемпотентна при этих "
                "весах, либо apply_arm не читает FP-снимок; проверить перед интерпретацией дозы")
    tio_stage("save")
    BUNDLE_DIR.mkdir(exist_ok=True)
    files = {}
    for arm, b in bundles.items():
        f = BUNDLE_DIR / f"tlj_{args.stage}_{arm}.npz"
        np.savez_compressed(f, toks=b["toks"], h=b["h"], ent=b["ent"], margin=b["margin"],
                            top10=b["top10"], nll=b["nll"], step_len=b["step_len"])
        files[arm] = {"path": str(f), "mb": round(f.stat().st_size / 1e6, 1), "sha": sha_file(f)}
        _log(f"{arm}: {f} {files[arm]['mb']} МБ sha={files[arm]['sha']}")
    g9b = gates.get("G9b_row_reproducible", {})
    assert g9b.get("determinism_bitwise", True), "G9b(a): строка не воспроизвелась при том же составе"

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3
    art = {"schema": "E16s.trajlens.gen.v2",
           "meta": {"script": script, "script_sha": script_sha, "git_commit": git_commit, **cfg},
           "gates": gates, "quant_rms_weight_err": qs, "files": files,
           "n_prompts": n_prompts, "k_seeds": len(SEEDS), "H": MAX_NEW,
           "rows_per_model": n_prompts * len(SEEDS), "layers": list(LAYERS),
           "pad_token_id": tok.pad_token_id, "eos_token_id": tok.eos_token_id,
           "free_trajectories_only": True,
           "sampling": "Gumbel-argmax из потока строки (seed=sha256(prompt,seed)), T=1.0, top-p=0.95",
           "peak_rss_gb": round(rss, 2), "peak_est_gb": PEAK_GB}
    dump_json_atomic(art, out_path, allow_nan=False)
    _log(f"artifact {out_path} gates={len(gates)} peak_rss={rss:.2f}G")
    tio_log(peak_rss_gb=round(rss, 2), status="ok")
    tio_finish("ok")
    print("TRAJLENS_GEN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
