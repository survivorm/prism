#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E16s SB11 / STEP0-R1 — метрика d_fwd на НОВОМ носителе (жадные ответы на вопросы банка AT8_7).

Вопрос машины (пре-рег docs/dynamic/TZ_SB11_STEP0_R1.md §0): работает ли d_fwd (TZ §8a) как
прибор на новом носителе — отличает ли она плечи по дозе квантования и проходят ли гейты
облака и известного ответа. Кандидаты починки НЕ оцениваются; гейт §8b не выполняется
(нет объекта «починка»); Q4_LENS_VALID этой машиной не решается (N=8 < 24) — вердикт
ПРОМЕЖУТОЧНЫЙ (пре-рег §6).

Два пространства readout (решение оператора 18.12 «C+B: считаем обе, домеряем порог»;
определения — с правкой r7, замер diag4 18.12, а не с прежней формулы):
  S23 = qwen_rmsnorm(выход layers[22], 1+w[in_ln_23]) = то же, что hs[23] ДО нормировки
        блока-потребителя; в нём снят опубликованный calib_fp2;
  S24 = qwen_rmsnorm(выход layers[23], 1+w[final_norm]) = hidden_states[24] КАК ЕСТЬ —
        уже нормированный выход, который видит lm_head (hs[24] @ lm_headᵗ == out.logits,
        max|Δ| = 4.5e-06, cos = 1.00000000; гейт best_idx=24, sb8_trajlens_layerprobe.json).
        Прежняя запись «qwen_rmsnorm(hidden_states[24], 1+w[final_norm])» — двойная норма,
        в коде так НЕ считается (ревью кода R1, P3-5).
  Оба γ из ОДНОГО файла /data/tlj_bundles/tlj_basis.npz — второго источника истины нет.
Отношение масштабов пространства (посчитано 18.12 из γ): ×3.43, корреляция γ = −0.49,
поэтому оба числа публикуются раздельно и смешивать их нельзя.

Плечи: FP (fp32 без кванта) → Q8 (bits=8) → Q4 (bits=4), group=128; квант in-place из весов FP
(не по цепочке). TZ §6: embeddings остаются FP ⇒ квантуется 186 из 187 двумерных тензоров
(исключённый тензор — связанный embedding/head, tie_word_embeddings=true). Справочно публикуется
rel-доза, которую дала бы конвенция линии B (с embeddings), чтобы сравнить с опубликованными
старыми числами Q4 rel 0.124124 / Q8 rel 0.006847.

Запуск (только так, после внешнего ревью кода; G7 — коммит до лонча):
    setsid nohup ./run_one.sh sb11_step0_r1 \\
      ".venv/bin/python -u experiments/e16/e16s_sb11_step0_lens.py" &
Дешёвый прогон без модели (только метрика и её известные ответы):
    .venv/bin/python -u experiments/e16/e16s_sb11_step0_lens.py --selftest
Маркер успешного завершения: SB11_STEP0_DONE
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import operator
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/survivor/work/prism")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/e16"))
sys.path.insert(0, str(ROOT / "experiments/at8"))

from prism.infra import artifact_io                                  # noqa: E402  G9: импорт ядра
from e16s_trajlens_optics import qwen_rmsnorm                   # noqa: E402  (main под guard'ом)

MODEL_PATH = "/data/Qwen/Qwen3.5-0.8B"
BANK = str(ROOT / "experiments/at8/bank_v2.json")
OUT = ROOT / "results/E16s/sb11_step0_lens_r1.json"
TRACK_NAME = "exp11_sb11_step0_r1"
REVISION = "r1"
SEED = 20261218
TZ_PREREG = "docs/dynamic/TZ_SB11_STEP0_R1.md"
TZ_LINE = "docs/TZ_E16S_SB11_TRJREPAIR.md"
BAZIS = "/data/tlj_bundles/tlj_basis.npz"

N_Q = 8                  # пре-рег §1: первые 8 вопросов файла, правило зафиксировано до прогона
MAX_NEW = 192            # TZ §1/§6 (AT8_7 main)
BR_WINDOW = 15           # TZ §2 (О-1a): окно точек ветвления t ∈ [0, min(15, m-2)]
N_BRANCH = 4             # TZ §2 (О-1a): top-4 наименьшего margin, без порога
GROUP = 128
ARMS = (("FP", None), ("Q8", 8), ("Q4", 4))
HS_IDX = {"S23": 23, "S24": 24}
# Выход какого слоя = состояние ДО нормировки потребителя канала (замер diag4, 18.12:
# hs[24] уже нормирован, поэтому канал S24 берётся с layers[23], а не из hidden_states).
LAYER_OF_SP = {"S23": 22, "S24": 23}          # индекс в out.hidden_states
GKEY = {"S23": "in_ln_23", "S24": "final_norm"}   # ключ γ в tlj_basis.npz
PEAK_EST_GB = 8.5
MIN_AVAIL_GB = 10.0
TEXT_KEEP = 400           # сколько символов ответа хранить в артефакте (арбитр §8e читает логи)

_t0 = time.time()


def _log(s: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|{round(time.time() - _t0, 1)}s] {s}", flush=True)


def rss_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return -1.0


def avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


# ---------------- trackio (правило 7.2 / G15) ----------------
TIO = None


def trackio_init(name: str, config: dict):
    global TIO
    try:
        import trackio
        os.environ.setdefault("TRACKIO_DIR", str(ROOT / ".trackio"))
        TIO = trackio.init(project="prism", name=name, group="E16s", config=config)
        _log(f"trackio: run {name}")
    except Exception as E:                                       # noqa: BLE001
        _log(f"trackio: недоступен ({E})")
        TIO = None


def tio_stage(name: str):
    if TIO is not None:
        try:
            TIO.log({**{name: 1}, "stage": name}, step=round(time.time() - _t0, 1))
        except Exception:                                         # noqa: BLE001
            pass


def tio_finish(status: str):
    if TIO is not None:
        try:
            TIO.log({"status": 1 if status == "ok" else 0, "stage": "finish",
                     "wall_s": round(time.time() - _t0, 1)},
                    step=round(time.time() - _t0, 1))
            TIO.finish()
        except Exception:                                         # noqa: BLE001
            pass


# ---------------- fake_quant: побайтовая копия линии (gen1/r2 L156) ----------------
def fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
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


def quant_targets(model, with_embed: bool):
    """TZ §6: embeddings остаются FP (связанный embedding/head исключается).
    Конвенция линии B (gen1/r2) его включает — публикуется отдельно как rel_with_embed."""
    seen, out = set(), []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.weight.numel() > 1:
            if mod.weight.data_ptr() in seen:
                continue
            seen.add(mod.weight.data_ptr())
            if not with_embed and ("embed_tokens" in name or "lm_head" in name):
                continue
            out.append((name + ".weight", mod.weight))
    return out


def quantize_model_(model, bits: int, with_embed: bool = False) -> dict:
    """In-place fake-квант из весов FP. rel = ||Q-W||_F / ||W||_F по квантованным тензорам."""
    num = den = 0.0
    num_all = den_all = 0.0
    n = 0
    for _name, p in quant_targets(model, with_embed=True):
        w = p.data
        wp = fake_quant(w, bits, GROUP)
        num_all += float(((wp - w) ** 2).sum())
        den_all += float((w ** 2).sum())
        if with_embed or not ("embed_tokens" in _name or "lm_head" in _name):
            w2 = fake_quant(w, bits, GROUP)
            # ПОРЯДОК ВАЖЕН: `w` — это ссылка на p.data, а copy_ портит её на месте.
            # Первая версия считала (w2 - w) ПОСЛЕ copy_, получала ноль и печатала rel=0.000000.
            num += float(((w2 - w) ** 2).sum())
            den += float((w ** 2).sum())
            p.data.copy_(w2)
            n += 1
    rel = float(np.sqrt(num / max(den, 1e-30)))
    assert rel > 0 or n == 0, f"rel=0 при {n} квантованных тензорах — ошибка учёта отклонения"
    return {"n_quantized": n,
            "rel": rel,
            "rel_with_embed": float(np.sqrt(num_all / max(den_all, 1e-30)))}


def g0_known_answer() -> dict:
    """Известный ответ fake-кванта (gen1 G4): значения точно на сетке => нулевое отклонение.
    Вход — дословно кейс r2 (`w = [7, -7]`, group=2): ноль в состав не входит, иначе
    `zeros == 0` падает на законном нуле (ошибка ожидания, найдена API-смоком 18.12)."""
    w = torch.tensor([[7.0, -7.0]])
    q = fake_quant(w, 4, group=2)
    dev = float((q - w).abs().max())
    return {"expected_dev": 0.0, "max_dev": dev, "zeros": int((q == 0).sum()),
            "pass": bool(dev == 0.0)}


# ---------------- метрика d_fwd (TZ §8a) ----------------
def d_fwd(T, b):
    """TZ §8a дословно: j_{-1}:=0; j_i = argmin_{j >= j_{i-1}} ||u_i - v_j|| (связки — меньший j);
    d = (1/m) Σ ||u_i - v_{j_i}||. Направление T -> b единственное, назад индекс не отматывается."""
    T = np.asarray(T, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m, L = len(T), len(b)
    assert m > 0 and L > 0, f"пустая траектория m={m} L={L}"
    j_prev, acc = 0, 0.0
    for i in range(m):
        cand = np.linalg.norm(b[j_prev:] - T[i], axis=1)
        jr = int(np.argmin(cand))
        acc += float(cand[jr])
        j_prev += jr
    return acc / m


def chamfer_raw(A, B) -> float:
    """Справочная set-метрика в СЫРЫХ единицах (без нормировки на шаг FP, как m_chamfer_cal):
    среднее двусторонних расстояний до ближайшего. Порядок точек игнорирует — это и есть
    то, ради чего введена d_fwd."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    D = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    return float(0.5 * (D.min(axis=1).mean() + D.min(axis=0).mean()))


def d_cloud(T, cloud):
    """d(T, C) = min_b d_fwd(T, b) + индекс выбранной ветки."""
    ds = [d_fwd(T, b) for b in cloud]
    k = int(np.argmin(ds))
    return float(ds[k]), k, [float(x) for x in ds]


def gates_metric() -> dict:
    """Известные ответы d_fwd на синтетике (пре-рег §5). Ответы зафиксированы ДО данных."""
    rng = np.random.default_rng(SEED)
    d = 8
    g = {}
    A = rng.standard_normal((12, d))
    g["G-ident"] = {"max_abs": float(d_fwd(A, A)), "expected": 0.0,
                    "pass": bool(d_fwd(A, A) == 0.0)}
    Aeq = np.tile(A[0], (7, 1))
    g["G-ident_degenerate_cloud"] = {"max_abs": float(d_fwd(Aeq, Aeq)), "expected": 0.0,
                                     "pass": bool(d_fwd(Aeq, Aeq) == 0.0)}
    base = rng.standard_normal((10, d)) * 3.0
    loop = np.concatenate([base[:5], base[1:4], base[4:]])      # «туда-обратно» по тем же точкам
    d_pass, d_loop = d_fwd(base, base), d_fwd(loop, base)
    c_pass, c_loop = chamfer_raw(base, base), chamfer_raw(loop, base)
    g["G-forward-a_reversed_branch"] = {"d_fwd_fwd": d_pass, "d_fwd_rev": d_fwd(base, base[::-1]),
                                        "expected": "различаются",
                                        "pass": bool(d_fwd(base, base[::-1]) != d_pass)}
    g["G-forward-b_loop_gt_pass"] = {"d_pass": d_pass, "d_loop": d_loop,
                                     "pass": bool(d_loop > d_pass)}
    g["G-forward-c_loop_visible_vs_set"] = {
        "d_increase": d_loop - d_pass, "chamfer_increase": c_loop - c_pass,
        "expected": "d_growth > chamfer_growth (set-метрика петлю не видит)",
        "pass": bool((d_loop - d_pass) > (c_loop - c_pass))}
    g["G-perm-cloud_branch_order"] = {"max_abs_diff": 0.0, "expected": 0.0}
    b2 = base + rng.standard_normal(base.shape) * 0.5
    vals = [min(d_fwd(loop, x) for x in [base, b2])] + \
           [min(d_fwd(loop, x) for x in [b2, base])]
    g["G-perm-cloud_branch_order"]["max_abs_diff"] = float(max(vals) - min(vals))
    g["G-perm-cloud_branch_order"]["pass"] = bool(max(vals) == min(vals))
    perm = rng.permutation(base)
    g["G-perm-time_point_order"] = {"d_sorted": d_pass, "d_perm": d_fwd(base, perm),
                                    "pass": bool(d_fwd(base, perm) != d_pass)}
    g["G-length_T_shorter_tail_unused"] = {"d": float(d_fwd(base[:4], base)), "expected": 0.0,
                                           "pass": bool(d_fwd(base[:4], base) == 0.0)}
    long_T = np.concatenate([base, base + 50.0])
    d_long = d_fwd(long_T, base)
    manual = float(sum(np.linalg.norm((base + 50.0)[k] - base[-1]) for k in range(10)) / 20.0)
    g["G-length_T_longer_attaches_last"] = {"d": d_long, "manual": manual,
                                            "expected": "хвост приделан к v_{L-1}",
                                            "pass": bool(abs(d_long - manual) < 1e-12)}
    T8 = base + rng.standard_normal(base.shape) * 0.3
    T4 = base + rng.standard_normal(base.shape) * 2.0
    g["G-dose_order_synthetic"] = {"d_Q8": d_fwd(T8, base), "d_Q4": d_fwd(T4, base),
                                   "pass": bool(d_fwd(T8, base) < d_fwd(T4, base))}
    g["_all_pass"] = bool(all(v["pass"] for v in g.values() if isinstance(v, dict) and "pass" in v))
    return g


# ---------------- носитель: поверхность вопроса, генерация, readout ----------------
def prompt_of(tk, q: str):
    """TZ §1 (r6, ревью R1 P1-1): поверхность ФИКСИРОВАНА здесь, не наследуется из
    AT8_7_xmodel.py / AT8_7_main.py (там для Qwen лежит raw-поверхность)."""
    text = tk.apply_chat_template([{"role": "user", "content": q + "\nAnswer:"}],
                                  add_generation_prompt=True, enable_thinking=False,
                                  tokenize=False)
    return tk(text, add_special_tokens=False).input_ids, text


_ANS_BIN = {}


def gold_value(expr: str):
    """gold_expr ('24-7+12') -> int. Только арифметика, без eval."""
    OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.USub: operator.neg, ast.Mod: operator.mod,
           ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow}

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"gold_expr вне арифметики: {expr!r}")
    return int(round(ev(ast.parse(expr, mode="eval").body)))


def gen_greedy(model, tk, prompt_ids, max_new=MAX_NEW, hook_layers=None):
    """Жадный ответ со стопом AnswerStop (at8_7_feas). hook_layers: {индекс hs: модуль} —
    rows[i] = состояние, породившее i-й токен ответа (последняя строка каждого шага)."""
    from at8_7_feas import AnswerStop
    from transformers import StoppingCriteriaList
    hook_layers = hook_layers or {}
    plen = len(prompt_ids)
    hooks, buf = [], {k: [] for k in hook_layers}
    for idx, mod in hook_layers.items():
        def _mk(key):
            def _hook(_m, _i, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                buf[key].append(t[:, -1, :].detach().to(torch.float64).cpu().numpy()[0])
            return _hook
        hooks.append(mod.register_forward_hook(_mk(idx)))
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    try:
        with torch.no_grad():
            out = model.generate(input_ids=ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tk.eos_token_id,
                                 stopping_criteria=StoppingCriteriaList([AnswerStop(tk, plen)]))
    finally:
        for h in hooks:
            h.remove()
    gen = out[0, plen:].tolist()
    text = tk.decode(gen, skip_special_tokens=True)
    return gen, text, bool(len(gen) >= max_new), {k: np.asarray(v) for k, v in buf.items()}


def head_weight(model):
    m = getattr(model, "lm_head", None)
    if m is None:
        m = getattr(model, "score", None)
    assert m is not None, "у модели нет ни lm_head, ни score"
    return m.weight.detach().to(torch.float64).cpu().numpy()


def layer_rows(model, full_ids):
    """Одиночный forward с хуками на слоях каналов. Хук даёт ВЫХОД слоя = состояние ДО
    нормировки потребителя — ровно то же, что инкрементальный захват при генерации.
    (Замер diag4: для S24 это НЕ `hidden_states[24]`, а его прообраз; `hs[24]` уже нормирован.)"""
    rows, handles = {}, []

    def _mk(key):
        def _hook(_m, _i, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            rows[key] = t[0].detach().to(torch.float64).cpu().numpy().copy()
        return _hook

    for sp, li in LAYER_OF_SP.items():
        handles.append(model.model.layers[li].register_forward_hook(_mk(sp)))
    try:
        with torch.no_grad():
            out = model(input_ids=torch.tensor([full_ids], dtype=torch.long))
    finally:
        for h in handles:
            h.remove()
    return rows, out


def readout(model, full_ids, plen, gam):
    """Точки readout-канала на позициях токенов ответа.
    Точка, породившая токен ответа k, стоит на абсолютной позиции plen-1+k.
    Канал = `qwen_rmsnorm(выход слоя, γ потребителя)`: S23 — вход блока 23 после `in_ln_23`
    (полоса `calib_fp2`), S24 — то же с `final_norm`, что побитово равно `hidden_states[24]`."""
    m = len(full_ids) - plen
    rows, _out = layer_rows(model, full_ids)
    pts = {}
    for sp in LAYER_OF_SP:
        sel = rows[sp][plen - 1: plen - 1 + m]
        assert len(sel) == m, f"{sp}: sel {len(sel)} != m {m}"
        pts[sp] = qwen_rmsnorm(sel, gam[sp])
    return pts, m


def prov_align(model, full_ids, plen, gam, hookrows):
    """G-prov (расхождение ДВУХ способов съёма) и G-align (выравнивание строк по offset).
    Оба числа публикуются; ожидание r1 `rel < 1e-4` снято замером (пре-рег §5)."""
    m = len(full_ids) - plen
    rows, out = layer_rows(model, full_ids)
    res = {}
    for sp in LAYER_OF_SP:
        inc = hookrows.get(HS_IDX[sp])
        if inc is None or len(inc) < m:
            res[sp] = {"align_pass": False,
                       "note": f"нет хук-строк: {0 if inc is None else len(inc)} из {m}"}
            continue
        a = qwen_rmsnorm(np.asarray(inc[:m], dtype=np.float64), gam[sp])
        by_off = {}
        for off in (-1, 0, 1):
            lo, hi = plen - 1 + off, plen - 1 + off + m
            if lo < 0 or hi > len(rows[sp]):
                continue
            b = qwen_rmsnorm(rows[sp][lo:hi], gam[sp])
            cos = float(np.mean(np.sum(a * b, axis=1) / np.maximum(
                1e-12, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))))
            by_off[off] = {"mean_abs_diff": float(np.mean(np.abs(a - b))),
                           "max_abs_diff": float(np.max(np.abs(a - b))), "cos_mean": cos}
        d0 = by_off.get(0, {}).get("mean_abs_diff", float("inf"))
        dside = min(by_off.get(-1, {}).get("mean_abs_diff", float("inf")),
                    by_off.get(1, {}).get("mean_abs_diff", float("inf")))
        res[sp] = {"by_offset": by_off, "align_pass": bool(d0 * 5 < dside),
                   "note": "offset 0 = верная строка; ±1 = сдвиг (должны быть заметно больше)"}
    pts24 = qwen_rmsnorm(rows["S24"][plen - 1: plen - 1 + m], gam["S24"])
    # lm_head.weight = (vocab, hidden) = (248320, 1024), поэтому умножение — НАТРАНСПОНУ;
    # первая версия умножала без .T и падала на matmul (поймано runtime-смоком, статика
    # не видит: модель в ревью не загружалась)
    lg = pts24[-1] @ head_weight(model).T
    ref = out.logits[0, -1].to(torch.float64).cpu().numpy()
    cos = float(lg @ ref / max(1e-12, np.linalg.norm(lg) * np.linalg.norm(ref)))
    res["S24_head_tie"] = {"cos": cos, "max_abs_diff": float(np.max(np.abs(lg - ref))),
                           "argmax_equal": bool(int(np.argmax(lg)) == int(np.argmax(ref))),
                           "pass": bool(cos > 1.0 - 1e-5)}
    return res


def step_margins(model, full_ids, plen, m):
    """margin = P(top1) - P(top2) от СЫРОГО log_softmax на состояниях, породивших токены
    ответа (то же определение, что e16s_trajlens_gen.py:391)."""
    with torch.no_grad():
        out = model(input_ids=torch.tensor([full_ids], dtype=torch.long))
    lg = torch.log_softmax(out.logits[0].to(torch.float64), dim=-1)
    top = torch.topk(lg, k=2, dim=-1)
    rows = []
    for k in range(m):
        p = plen - 1 + k
        rows.append({"t": k, "margin": float(top.values[p, 0] - top.values[p, 1]),
                     "top1": int(top.indices[p, 0]), "top2": int(top.indices[p, 1])})
    return rows


def load_gammas_step0():
    """γ обоих пространств из ОДНОГО файла-источника (tlj_basis.npz), конвенция 1+w."""
    gz = np.load(BAZIS)
    need = [GKEY[s] for s in HS_IDX]
    miss = [k for k in need if k not in gz.files]
    assert not miss, f"в {BAZIS} нет ключей {miss}"
    gam = {s: 1.0 + np.asarray(gz[GKEY[s]], dtype=np.float64) for s in HS_IDX}
    for s, g in gam.items():
        assert g.min() > 0, f"γ_eff({s}) обязан быть >0, min={g.min():+.4f}"
    return gam


def rnd(x, n=6):
    return None if x is None else (round(float(x), n) if isinstance(x, (int, float, np.floating)) else x)


def clean(obj, path=""):
    """JSON- READY: numpy -> python, все числа обязаны быть конечными (dump_json_atomic
    пишет allow_nan=False, и NaN, обнаруженный на 20-й минуте прогона, стоил бы всего прогона)."""
    if isinstance(obj, dict):
        return {k: clean(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not np.isfinite(v):
            raise ValueError(f"не-конечное число в артефакте по пути {path}: {v}")
        return v
    if isinstance(obj, (str, type(None))):
        return obj
    if isinstance(obj, np.ndarray):
        raise ValueError(f"ndarray в артефакте по пути {path} (shape {obj.shape})")
    return str(obj)


# ---------------- основной прогон ----------------
def run(args):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true",
                    help="только метрика и её известные ответы, без модели")
    ap.add_argument("--apismoke", action="store_true",
                    help="1 вопрос, артефакт в /tmp: проверка API (чат-шаблон, стоп, хуки, "
                         "hidden_states, квант) до долгого прогона; НЕ научный результат")
    a = ap.parse_args(args)

    if a.selftest:
        g = gates_metric()
        for k, v in g.items():
            _log(f"{k}: {json.dumps(v, ensure_ascii=False, default=str)[:150]}")
        print("SB11_STEP0_SELFTEST", "ALL_PASS" if g["_all_pass"] else "FAIL", flush=True)
        return 0 if g["_all_pass"] else 4

    script = str(Path(__file__).resolve())
    sha = hashlib.sha256(open(script, "rb").read()).hexdigest()
    commit = os.popen(f"cd {ROOT} && git rev-parse --short HEAD").read().strip() or None
    A = avail_gb()
    _log(f"avail={A:.1f}G need>={MIN_AVAIL_GB}G rss={rss_gb():.2f}G commit={commit}")
    if A < MIN_AVAIL_GB:
        _log(f"MEM_GATE FAIL avail={A:.1f}G")
        return 3

    bank = json.load(open(BANK, encoding="utf-8"))
    assert len(bank) == 40, f"банк {len(bank)} != 40"
    n_q = 1 if a.apismoke else N_Q
    qs = bank[:n_q]
    out_path = Path("/tmp/sb11_step0_apismoke.json") if a.apismoke else OUT
    if a.apismoke:
        _log("APISMODE: 1 вопрос, артефакт в /tmp — это проверка API, не результат")
    gam = load_gammas_step0()
    _log(f"γ: " + ", ".join(f"{s} norm={np.linalg.norm(g):.3f} p50={np.median(g):.3f}"
                           for s, g in gam.items()))

    trackio_init(TRACK_NAME + ("_apismoke" if a.apismoke else ""), {"device": "cpu", "revision": REVISION, "seed": SEED,
                             "script_sha": sha, "git_commit": commit,
                             "started_at": datetime.now(timezone.utc).isoformat(),
                             "n_q": n_q, "max_new": MAX_NEW, "group": GROUP,
                             "model": MODEL_PATH, "peak_est_gb": PEAK_EST_GB})

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from at8_7_feas import AnswerStop, parse_answer      # noqa: F401 (AnswerStop — через gen_greedy)

    tk = AutoTokenizer.from_pretrained(MODEL_PATH)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    gates = gates_metric()
    tio_stage("gates_metric")
    g0 = g0_known_answer()
    gates["G0_quant_known"] = g0

    per_q = []
    dose = {}
    peak = 0.0
    n_m_zero = 0
    prompt_text_q0 = None

    # ---- фаза FP: ответы, облака C_FP, траектории обоих пространств ----
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
    peak = max(peak, rss_gb())
    layers = {HS_IDX[sp]: model.model.layers[li] for sp, li in LAYER_OF_SP.items()}
    for i, (q, gexpr) in enumerate(qs):
        ids, ptext = prompt_of(tk, q)
        if i == 0:
            prompt_text_q0 = ptext
        rec = {"idx": i, "question": q, "gold_expr": gexpr, "n_prompt": len(ids)}
        assert len(ids) >= 2, f"пустой промпт q{i}: {len(ids)} токенов"
        gen, text, cap, hookrows = gen_greedy(model, tk, ids, MAX_NEW, hook_layers=layers)
        rec["fp_text"] = text[:TEXT_KEEP]
        rec["fp_n_tokens"] = len(gen)
        rec["fp_hit_cap"] = cap
        rec["fp_gold"] = gold_value(gexpr)
        ans, via = parse_answer(text, True)
        rec["fp_answer"] = ans
        rec["fp_gold_match"] = bool(ans is not None and ans == rec["fp_gold"])
        rec["fp_via_prefix"] = (via or "")[:24]
        full = ids + gen
        pts_fp, m = readout(model, full, len(ids), gam)
        # G-prov / G-align / G-S24-привязка к голове (вопрос 0 — дешевле, конвенция одна)
        if i == 0:
            pa = prov_align(model, full, len(ids), gam, hookrows)
            gates["G-prov_incr_vs_forward"] = {
                "spaces": {sp: pa[sp] for sp in LAYER_OF_SP},
                "pass": None,
                "note": "СПРАВОЧНОЕ число (не гейт вердикта): чем расходятся два способа съёма"}
            gates["G-align_row_offset"] = {
                "spaces": {sp: {"by_offset": pa[sp].get("by_offset"),
                                "align_pass": pa[sp]["align_pass"]} for sp in LAYER_OF_SP},
                "expected": "mean|Δ|(offset=0)·5 < min(mean|Δ|(−1), mean|Δ|(+1))",
                "pass": bool(all(pa[sp]["align_pass"] for sp in LAYER_OF_SP))}
            gates["G-S24_head_tie"] = pa["S24_head_tie"]
        # G1 determinism: повторная генерация того же вопроса (только вопрос 0 — дешевле)
        if i == 0:
            gen2, _t2, _c2, _h2 = gen_greedy(model, tk, ids, MAX_NEW)
            gates["G1_determinism"] = {"n_token_diff": int(sum(1 for x, y in zip(gen, gen2)
                                                               if x != y)),
                                       "expected": 0,
                                       "pass": bool(gen == gen2)}
        # облако: топ-4 минимального margin в окне [0, min(15, m-2)]
        if m == 0:
            # ревью кода R1 (P3-3): мгновенный EOS даёт m=0, метрика при пустой траектории
            # не определена (d_fwd ассертит) — вопрос исключается из анализа и ПУБЛИКУЕТСЯ
            # падением гейта G-carrier_nonempty_answer, а не traceback'ом
            n_m_zero += 1
            _log(f"FP q{i}: пустой ответ (m=0) — исключён из анализа (G-carrier)")
            continue
        rows = step_margins(model, full, len(ids), m)
        hi = min(BR_WINDOW, m - 2)
        cand = sorted([r for r in rows if 0 <= r["t"] <= hi], key=lambda r: r["margin"])[:N_BRANCH]
        rec["fp_margins"] = [{"t": r["t"], "margin": rnd(r["margin"], 5)} for r in
                             sorted(rows, key=lambda r: r["margin"])[:6]]
        branches = [pts_fp]
        for c in cand:
            bfull = ids + gen[:c["t"]] + [c["top2"]]
            bgen, btext, bcap, _bh = gen_greedy(model, tk, bfull, MAX_NEW)
            bpts, bm = readout(model, bfull + bgen, len(ids), gam)
            branches.append(bpts)
            rec.setdefault("branches", []).append(
                {"t": c["t"], "margin": rnd(c["margin"], 5), "n_tokens": bm,
                 "hit_cap": bcap, "text": btext[:120],
                 # G-collapse-диагностика: ветка сразу вернулась на main-суффикс?
                 "collapse": bool(list(bgen) == list(gen[c["t"] + 1:]))})
            rec.setdefault("_btokens", []).append(bgen)
        rec["n_branches"] = len(branches) - 1
        # G-determinism (b) TZ §2b: повторное форк-наращивание из того же узла — побитово
        if i == 0 and cand:
            c0 = cand[0]
            again, _bt, _bc, _bh = gen_greedy(model, tk, ids + gen[:c0["t"]] + [c0["top2"]],
                                              MAX_NEW)
            gates["G-determinism_fork_refork"] = {
                "n_token_diff": int(sum(1 for x, y in zip(rec["_btokens"][0], again)
                                        if x != y)),
                "len_equal": bool(len(again) == len(rec["_btokens"][0])),
                "expected": 0, "pass": bool(again == rec["_btokens"][0])}
        rec["cloud_sizes"] = {sp: [len(b[sp]) for b in branches] for sp in HS_IDX}
        # d_loo: расстояние главной FP-ветки до облака БЕЗ неё (определяено при n_branches>=1)
        for sp in HS_IDX:
            rec[f"d_loo_{sp}"] = (min(d_fwd(pts_fp[sp], b[sp]) for b in branches[1:])
                                  if len(branches) > 1 else None)
        rec["_pts_fp"] = pts_fp
        rec["_branches"] = branches
        per_q.append(rec)
        peak = max(peak, rss_gb())
        _log(f"FP q{i}: n={len(gen)} cap={cap} branches={rec['n_branches']} "
             f"d_loo_S24={rec['d_loo_S24']} rss={peak:.2f}G")
    del model
    layers = {}                                   # ревью кода R1 (P3-4): не держать 2 сабмодуля
    gates["G-carrier_nonempty_answer"] = {
        "n_m_zero": n_m_zero, "n_used": len(per_q), "expected": 0,
        "note": "пустой ответ (m=0) делает d_fwd неопределённой; вопрос исключается из "
                "анализа и роняет этот гейт (пре-рег §5, правка по ревью кода R1)",
        "pass": bool(n_m_zero == 0)}
    if not per_q:
        art = {"schema": "E16s.sb11.step0.v1",
               "meta": {"script": script, "script_sha": sha, "git_commit": commit,
                        "seed": SEED, "revision": REVISION, "marker": "SB11_STEP0_DONE",
                        "wall_s": round(time.time() - _t0, 1), "peak_rss_gb": round(peak, 3)},
               "gates": gates, "per_question": [],
               "decision": {"verdict": "S0_BROKEN_METRIC", "answer": "ANSWER_NO",
                            "broken_gates": ["G-carrier_nonempty_answer"],
                            "next_step": "пустые ответы у всех вопросов — поверхность "
                                         "носителя не годится, вопрос оператору",
                            "budget": "0 (прогон не повторять без смены поверхности)"}}
        artifact_io.dump_json_atomic(clean(art), out_path)
        tio_finish("fail")
        print("SB11_STEP0_DONE", flush=True)
        return 0
    tio_stage("arm_FP")

    # ---- плечи Q8 / Q4: ответ + расстояние до C_FP в обоих пространствах ----
    for arm, bits in ARMS:
        if arm == "FP":
            continue
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
        dose[arm] = quantize_model_(model, bits, with_embed=False)
        dose[arm]["bits"] = bits
        dose[arm]["group"] = GROUP
        _log(f"{arm}: n_quantized={dose[arm]['n_quantized']} rel={dose[arm]['rel']:.6f} "
             f"rel_with_embed={dose[arm]['rel_with_embed']:.6f}")
        peak = max(peak, rss_gb())
        for rec in per_q:
            ids = prompt_of(tk, qs[rec["idx"]][0])[0]
            gen, text, cap, _h = gen_greedy(model, tk, ids, MAX_NEW)
            full = ids + gen
            pts, m = readout(model, full, len(ids), gam)
            ans, via = parse_answer(text, True)
            rec[f"{arm}_n_tokens"] = m
            rec[f"{arm}_hit_cap"] = cap
            rec[f"{arm}_text"] = text[:TEXT_KEEP]
            rec[f"{arm}_answer"] = ans
            rec[f"{arm}_gold_match"] = bool(ans is not None and ans == rec["fp_gold"])
            if m == 0:
                # пустой ответ плеча — метрика не определена: дистанции публикуются как
                # null и не попадают в средние (A1 их фильтрует), сам факт — в n_skipped;
                # траектория НЕ сохраняется, чтобы G-monotone не вызвал d_fwd на пустой
                rec[f"{arm}_m_zero"] = True
                for sp in HS_IDX:
                    rec[f"d_{arm}_{sp}"] = None
                    rec[f"d_{arm}_{sp}_main"] = None
                    rec[f"d_{arm}_{sp}_loo"] = None
                    rec[f"cham_{arm}_{sp}"] = None
                _log(f"{arm} q{rec['idx']}: m=0, дистанции = null")
                continue
            rec["_pts_" + arm] = pts
            for sp in HS_IDX:
                dmin, ksel, dlist = d_cloud(pts[sp], [b[sp] for b in rec["_branches"]])
                rec[f"d_{arm}_{sp}"] = rnd(dmin)
                rec[f"d_{arm}_{sp}_branch"] = ksel
                rec[f"d_{arm}_{sp}_main"] = rnd(d_fwd(pts[sp], rec["_pts_fp"][sp]))
                rec[f"d_{arm}_{sp}_loo"] = (min(d_fwd(pts[sp], b[sp]) for b in rec["_branches"][1:])
                                            if len(rec["_branches"]) > 1 else None)
                rec[f"cham_{arm}_{sp}"] = rnd(chamfer_raw(
                    pts[sp], np.vstack([b[sp] for b in rec["_branches"]])))
            _log(f"{arm} q{rec['idx']}: n={m} d_S23={rec.get(f'd_{arm}_S23')} "
                 f"d_S24={rec.get(f'd_{arm}_S24')}")
        del model
        tio_stage(f"arm_{arm}")

    # ---- A1: доз-порядок (информативная часть: d_Q8 < d_Q4; FP-левый край ≡ 0, см. оговорку) ----
    a1 = {}
    for sp in HS_IDX:
        # None = плечо дало пустой ответ (m=0); такие вопросы исключены из средних,
        # их число публикуется в n_skipped
        pairs = [(r[f"d_Q8_{sp}"], r[f"d_Q4_{sp}"]) for r in per_q
                 if r[f"d_Q8_{sp}"] is not None and r[f"d_Q4_{sp}"] is not None]
        d8 = [x for x, _y in pairs]
        d4 = [y for _x, y in pairs]
        fp0 = [d_cloud(r["_pts_fp"][sp], [b[sp] for b in r["_branches"]])[0] for r in per_q]
        a1[sp] = {
            "mean_d_FP": float(np.mean(fp0)), "mean_d_Q8": float(np.mean(d8)),
            "mean_d_Q4": float(np.mean(d4)),
            "n_Q8_lt_Q4": int(sum(1 for x, y in zip(d8, d4) if x < y)), "n": len(d8),
            "n_skipped_m_zero": int(len(per_q) - len(d8)),
            "mean_d_loo_FP": float(np.mean([r[f"d_loo_{sp}"] for r in per_q
                                           if r[f"d_loo_{sp}"] is not None]))
            if any(r[f"d_loo_{sp}"] is not None for r in per_q) else None,
            "pass_order": bool(np.mean(d8) < np.mean(d4)
                               and sum(1 for x, y in zip(d8, d4) if x < y)
                               >= max(1, int(np.ceil(0.75 * len(d8))))),
            "rule": ("порядок по СРЕДНИМ mean(d_Q8) < mean(d_Q4) И доля вопросов с тем же "
                     "знаком ≥ 3/4 (n здесь = {n}); правило заморожено до данных, правка — "
                     "только явной правкой пре-рега").format(n=len(d8)),
            "note": ("d_FP≡0 тождественно (главная ветка ∈ своего облака, следствие G-ident): "
                     "информативна только пара Q8<Q4 и величина расстояний; d_loo — FP против "
                     "облака без главной ветки (справочно)"),
        }
        a1[sp]["pass_order"] = bool(a1[sp]["pass_order"])
    gates["A1_dose_order"] = a1

    # ---- G-null / G-collapse ----
    # (ревью кода R1, P2-2: прежний G-min_cloud_le_main — тождество d_cloud <= d_main
    #  (main входит в облако), удалённое пре-регом §5 из r1, но оставившимся в вердикте.
    #  Фальсифицируемая форма — G-min_on_branch ниже.)
    gates["G-null_FP_vs_FP"] = {"max_d_FP": float(max(a1[sp]["mean_d_FP"] for sp in HS_IDX)),
                                "expected": 0.0,
                                "pass": bool(all(a1[sp]["mean_d_FP"] == 0.0 for sp in HS_IDX))}
    nb = [r["n_branches"] for r in per_q]
    coll = [b["collapse"] for r in per_q for b in r.get("branches", [])]
    gates["G-collapse"] = {"n_branches_per_question": nb, "n_questions_no_branch": int(sum(1 for x in nb if x == 0)),
                           "collapse_all": bool(all(x == 0 for x in nb)),
                           "share_branch_returned_to_main_suffix": (rnd(sum(1 for c in coll if c)
                                                    / len(coll)) if coll else None),
                           "pass": None,
                           "note": "ДИАГНОСТИКА, не гейт (пре-рег §5): доля веток, вернувшихся на "
                                   "main-суффикс; >0.9 ⇒ указание оператора 'ближайшая ветка' "
                                   "выполняется тривиально; вырожденное облако = РЕЗУЛЬТАТ (TZ §2)"}

    # ---- гейты облака TZ §2b (фальсифицируемые формы, ревью R1 P1-1) ----
    gm = {"n_checks": 0, "n_recovery": 0, "max_d_cloud": 0.0,
          "min_d_main": float("inf"), "violations": []}
    for r in per_q:
        brs = r["_branches"]
        for sp in HS_IDX:
            for bi in range(1, len(brs)):
                T = brs[bi][sp]
                dc, ksel = d_cloud(T, [b[sp] for b in brs])[:2]
                dm = d_fwd(T, r["_pts_fp"][sp])
                gm["n_checks"] += 1
                gm["n_recovery"] += int(ksel == bi)
                gm["max_d_cloud"] = max(gm["max_d_cloud"], float(dc))
                gm["min_d_main"] = min(gm["min_d_main"], float(dm))
                if dc > 1e-9 or ksel != bi or not (dm > 10.0 * max(dc, 1e-12)):
                    gm["violations"].append({"idx": r["idx"], "sp": sp, "branch": bi,
                                             "d_cloud": rnd(dc), "d_main": rnd(dm),
                                             "argmin_branch": ksel})
    gates["G-min_on_branch"] = {
        "formulation": "TZ §2b: траектория, лежащая на НЕ-main ветке облака, обязана давать "
                       "d_cloud ~ 0 при d_main >> 0 (тавтология r1 'd_cloud <= d_main' удалена)",
        **{k: (None if isinstance(v, float) and not np.isfinite(v) else rnd(v) if isinstance(v, float) else v)
           for k, v in gm.items() if k != "violations"},
        "n_violations": len(gm["violations"]), "violations": gm["violations"][:8],
        "pass": bool(gm["n_checks"] > 0 and not gm["violations"])}
    gates["G-fork_recovery"] = {
        "formulation": "TZ §2b: легитимный разворот (траектория = ветка облака) не наказывается: "
                       "argmin обязан указывать на эту ветку",
        "recovery": (gm["n_recovery"] / gm["n_checks"]) if gm["n_checks"] else None,
        "expected": 1.0, "pass": bool(gm["n_checks"] > 0
                                      and gm["n_recovery"] == gm["n_checks"])}
    g4 = {}
    for sp in HS_IDX:
        bd = [d_fwd(b[sp], r["_pts_fp"][sp]) for r in per_q for b in r["_branches"][1:]]
        v4 = [r[f"d_Q4_{sp}_main"] for r in per_q if r.get(f"d_Q4_{sp}_main") is not None]
        g4[sp] = {"median_branch_to_main": rnd(float(np.median(bd))) if bd else None,
                  "median_Q4_to_main": rnd(float(np.median(v4))) if v4 else None,
                  "n_branch": len(bd), "n_q4": len(v4)}
        g4[sp]["pass"] = bool(bd and v4 and np.median(bd) < np.median(v4))
    g4["formulation"] = ("TZ §2b G-vs-Q4: облако FP ближе к главной ветке, чем Q4 к FP "
                         "(медианы по всем веткам / по вопросам, отдельно по пространствам)")
    g4["pass"] = bool(all(g4[sp]["pass"] for sp in HS_IDX))
    gates["G-vs-Q4"] = g4
    gmono = {"formulation": ("TZ §2b: d(Q4, cloud_k) при росте k не возрастает. Мин-статистика "
                             "монотонна по построению, поэтому часть про монотонность — "
                             "проверка консистентности реализации (ловит ошибки слияния "
                             "облака), а СОДЕРЖАНИЕ — пол и величина падения; объявлено явно")}
    mono_bad, curves = 0, []
    for r in per_q:
        if len(r["_branches"]) < 2:
            continue
        for sp in HS_IDX:
            q4 = r.get("_pts_Q4")       # словарь {sp: массив}; первая версия искала ключ
            if q4 is None:              # "_pts_Q4_<sp>", не находила и молча роняла гейт
                continue                # (поймано runtime-смоком, не статикой)
            cur = [d_fwd(q4[sp], r["_branches"][k][sp]) for k in range(len(r["_branches"]))]
            curve_k = [min(cur[:k + 1]) for k in range(len(cur))]   # min по первым k веткам
            rise = max([curve_k[k + 1] - curve_k[k] for k in range(len(curve_k) - 1)] or [0.0])
            mono_bad += int(rise > 1e-12)
            curves.append({"idx": r["idx"], "sp": sp,
                           "d_k1": rnd(curve_k[0]), "d_floor": rnd(curve_k[-1]),
                           "drop_rel": rnd((curve_k[0] - curve_k[-1]) / max(curve_k[0], 1e-12))})
    gmono["n_violations"] = mono_bad
    gmono["curves"] = curves[:16]
    gmono["floor_median"] = (rnd(float(np.median([c["d_floor"] for c in curves])))
                             if curves else None)
    gmono["drop_rel_median"] = (rnd(float(np.median([c["drop_rel"] for c in curves])))
                               if curves else None)
    gmono["pass"] = bool(mono_bad == 0 and bool(curves))
    gates["G-monotone-branch"] = gmono

    known = [k for k in gates if k.startswith("G") and k != "A1_dose_order"]
    # ВЕРДИКТ — только по замороженному списку §6 (ревью кода R1, P3-1: прежний отбор
    # «все ключи на G» делал формулу строше §6 на 6 синтетических самопроверок и на
    # гейты, в §5/§6 не заявленные).
    FROZEN_VERDICT = ["G0_quant_known", "G1_determinism", "G-determinism_fork_refork",
                      "G-ident", "G-forward-a_reversed_branch", "G-forward-b_loop_gt_pass",
                      "G-forward-c_loop_visible_vs_set", "G-perm-cloud_branch_order",
                      "G-perm-time_point_order", "G-min_on_branch", "G-fork_recovery",
                      "G-vs-Q4", "G-monotone-branch", "G-null_FP_vs_FP",
                      "G-align_row_offset", "G-carrier_nonempty_answer"]
    NOT_GATE = {"G-prov_incr_vs_forward", "G-collapse", "G-S24_head_tie"}
    miss = [k for k in FROZEN_VERDICT if k not in gates]
    assert not miss, f"гейт из формулы §6 не вычислен: {miss}"
    broken = [k for k in FROZEN_VERDICT if not gates[k].get("pass", True)]
    outside = sorted(set(known) - set(FROZEN_VERDICT) - NOT_GATE)
    a1_ok = all(a1[sp]["pass_order"] for sp in HS_IDX)
    # вырожденное облако у ВСЕХ вопросов — пре-рег §3 называет это РЕЗУЛЬТАТОМ, а не
    # поломкой прибора (ревью кода R1, P3-2): тогда S0_LENS_COARSE, не S0_BROKEN_METRIC
    cloud_degenerate = bool(all(r["n_branches"] == 0 for r in per_q))
    if broken and cloud_degenerate and set(broken) <= {"G-min_on_branch", "G-fork_recovery",
                                                       "G-vs-Q4", "G-monotone-branch"}:
        broken, cloud_only = [], True
    else:
        cloud_only = False
    verdict = ("S0_LENS_OK" if not broken and a1_ok and not cloud_only else
               ("S0_BROKEN_METRIC" if broken else "S0_LENS_COARSE"))
    answer = {"S0_LENS_OK": "ANSWER_YES", "S0_BROKEN_METRIC": "ANSWER_NO",
              "S0_LENS_COARSE": "UNANSWERABLE"}[verdict]

    for r in per_q:
        for k in ("_pts_fp", "_branches", "_btokens", "_pts_Q8", "_pts_Q4"):
            r.pop(k, None)

    art = {
        "schema": "E16s.sb11.step0.v1",
        "meta": {
            "script": script, "script_sha": sha, "git_commit": commit,
            "seed": SEED, "revision": REVISION, "wall_s": round(time.time() - _t0, 1),
            "peak_est_gb": PEAK_EST_GB, "peak_rss_gb": round(peak, 3),
            "avail_gb_at_start": round(avail_gb(), 3), "model": MODEL_PATH,
            "bank": BANK, "bank_n": len(bank), "n_q": n_q, "max_new": MAX_NEW,
            "apismoke": bool(a.apismoke),
            "smoke_of": TZ_LINE, "prereg": TZ_PREREG,
            "smoke_selection": f"первые {n_q} записей bank_v2.json в порядке файла (правило до прогона)",
            "prompt_text_q0": prompt_text_q0,
            "arms": [{"arm": a, "bits": b, "group": GROUP} for a, b in ARMS],
            "dose_rel": dose,
            "spaces": {sp: {"hs_index": HS_IDX[sp], "gamma_key": GKEY[sp],
                            "gamma_norm": round(float(np.linalg.norm(gam[sp])), 4),
                            "gamma_p50": round(float(np.median(gam[sp])), 4)}
                       for sp in HS_IDX},
            "gamma_scale_ratio_S24_over_S23": round(float(np.linalg.norm(gam["S24"]) /
                                                          np.linalg.norm(gam["S23"])), 4),
            "basis_file": BAZIS,
            "marker": "SB11_STEP0_DONE",
            "torch": torch.__version__,
        },
        "gates": gates,
        "per_question": per_q,
        "decision": {
            "question_S0": "работает ли d_fwd как прибор на новом носителе (доз-порядок + гейты)",
            "verdict": verdict, "answer": answer, "intermediate": True,
            "broken_gates": broken,
            "verdict_gates_frozen": FROZEN_VERDICT,
            "gates_outside_verdict": outside,
            "cloud_degenerate": cloud_degenerate,
            "not_decided_here": ["Q4_LENS_VALID (нужен A2, N>=24)",
                                 "гейт починки §8b (нет объекта починки)"],
            # замороженные значения пре-рега §6 (правка по ревью R1, P2-2): ветка COARSE
            # обязана нести конкретные next_step и budget, а не общий текст
            "next_step": (("машина CALIBNULL (порог в единицах метрики, оба пространства), "
                           "затем шаг-1 с кандидатами") if verdict == "S0_LENS_OK" else
                          ("облако вырождено у всех вопросов: перестроить C_FP с n_branches=8 "
                           "и повторить шаг-0 на тех же 8 вопросах; ИЛИ (если упал G-vs-Q4) "
                           "перенести вердикт в S23 с порогом calib_fp2, оставив S24 "
                           "справочным — выбор определяется тем, упал ли G-vs-Q4"
                           if cloud_only else
                           ("починить гейт(ы) из broken_gates по указанной ими причине и "
                            "повторить шаг-0 без изменения гейтов и констант"))),
            "budget": ("0" if verdict == "S0_LENS_OK" else
                       "1 повтор шага-0: <=64 генерации, <=60 мин, PEAK 8 ГБ; "
                       "не более одной такой итерации, затем — к оператору"),
        },
    }
    artifact_io.dump_json_atomic(clean(art), out_path)
    _log(f"артефакт {out_path} verdict={verdict} answer={answer} broken={broken}")
    tio_finish("ok" if not broken else "gates_fail")
    print(f"SB11_STEP0_DONE {verdict} {answer}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run(sys.argv[1:]))
    except SystemExit:
        raise
    except Exception:                                               # noqa: BLE001
        traceback.print_exc()
        print("SB11_STEP0_CRASH", flush=True)
        sys.exit(1)
