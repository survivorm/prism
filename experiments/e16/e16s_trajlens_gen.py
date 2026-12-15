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
import shutil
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
PEAK_GB_MIN = 8.5   # нижняя граница формулы; фактическое значение — из peak_estimate_gb
N_THREADS = 6

# Непересекающиеся окна промптов (правило 15: holdout не участвует ни в подборе, ни в порогах).
# Раньше все режимы брали ПЕРВЫЕ N промптов → hold ⊂ disc, и «подтверждение на holdout» было бы
# фиктивным (поймано само-аудитом до запуска).
STAGE_WIN = {"smoke": (0, 4), "disc": (0, 32), "hold": (32, 56), "full": (56, 152)}
STAGE_N = {k: v[1] - v[0] for k, v in STAGE_WIN.items()}
RUN_NAME = {"smoke": "tl_gen_smoke_r1", "disc": "tl_gen_disc_r1",
            "hold": "tl_gen_hold_r1", "full": "tl_gen_full_r1"}

# fake_quant — каноническая копия e16s_gen1.py:88-100 (конвенция линии: каждый скрипт e16 держит
# свою копию; общего модуля в tools/ нет и не создаём — замечание R1-1, ImportError на старте).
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
def peak_estimate_gb(n_rows: int) -> tuple[float, dict]:
    """Пик RAM ПО ФОРМУЛЕ (AGENTS.md п.13): считать ДО загрузки, а не узнавать о нём от OOM-убийцы.

    Компоненты (замеры ревьюера R1-4 подтверждают порядок):
      weights fp32 ≈ 3.49 ГБ; FP-снимок trunk ≈ 1.46 ГБ;
      состояние линейных слоёв 18·16·128·128·4 B = 18.87 МБ/строку + KV ≈ 1.57 МБ/строку
      (только для ROWS_PER_BATCH строк одновременно);
      сэмплер при V=248320: ~6 fp32-копий (95 МБ) + int64-индексы (191 МБ) на батч;
      hs_buf fp32 = n_rows·H·|LAYERS|·d·4 B на плечо (3 плеча живодновременно).
    """
    weights = 3.49
    snap = 1.46
    per_row_mb = 18.87 + 1.57
    state = per_row_mb * min(ROWS_PER_BATCH, n_rows) / 1024.0
    sampler = (6 * 95 + 191) / 1024.0
    hs = n_rows * MAX_NEW * len(LAYERS) * 1024 * 4 / 1024 ** 3 * 3
    tot = weights + snap + state + sampler + hs + 0.6
    return tot, {"weights": weights, "fp_snapshot": snap, "cache_state": round(state, 2),
                 "sampler": round(sampler, 2), "hs_buf_x3": round(hs, 2), "slack": 0.6}


def free_disk_gb(path: Path) -> float:
    p = path if path.exists() else path.parent
    return shutil.disk_usage(p).free / 1024 ** 3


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


def row_seed(prompt_ids, si: int) -> int:
    """Seed строки = h(ТОКЕНЫ промпта, seed_idx): НЕ зависит от состава батча (основа G9b)
    и НЕ зависит от окна/стейджа — один и тот же текст даёт один и тот же поток (R1-5)."""
    payload = "tlj|" + ",".join(str(int(x)) for x in prompt_ids) + f"|{si}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") & 0x7FFFFFFF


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


def top_p_logprobs(logits: torch.Tensor, p: float):
    """(log-вероятности ядра nucleus, размер ядра на строку).

    Это СЭМПЛЕР. Метрики P1–P4 отсюда НЕ считаются: на вырождении ядро схлопывается в 1 токен и
    ent/nll/margin/top10 запираются в (0, 0, 1, 1), теряя разрешение ровно в зоне дегенерации
    (замер ревьюера R1-3: ent 0.0000 бит против 0.0824 сырых). Сырой lp считается отдельно.
    """
    lp = torch.log_softmax(logits, dim=-1)
    if p >= 1.0:
        return lp, torch.full((logits.shape[0],), logits.shape[1], dtype=torch.int32)
    probs = lp.exp()
    sp, si = torch.sort(probs, dim=-1, descending=True)
    cum = torch.cumsum(sp, dim=-1) - sp                      # кумулятив ДО элемента
    keep_sorted = cum < p
    keep = torch.zeros_like(keep_sorted)
    keep.scatter_(1, si, keep_sorted)
    n_keep = keep.sum(-1).to(torch.int32)
    lp = lp.masked_fill(~keep, float("-inf"))
    return lp - torch.logsumexp(lp, dim=-1, keepdim=True), n_keep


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
            if p.ndim < 2 or name not in snapshot:
                # embeddings/lm_head отсутствуют в снимке по указанию оператора; при
                # tie_word_embeddings=True они приходят в named_parameters (R1-2: KeyError)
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
        pname = name + ".weight"     # конвенция линии (gen1:quant_targets): ключ = ИМЯ ПАРАМЕТРА.
        # Без суффикса ключи — имена модулей, пересечение с named_parameters() = 0, и apply_arm
        # молчаливо пропускал ВСЕ 186 тензоров (замер: «изменилось 0/186» → FP ≡ Q8 ≡ Q4).
        if any(k in pname for k in SKIP_QUANT):
            skipped.append(pname)
            continue
        snap[pname] = w.detach().clone().float()
    emb = model.model.embed_tokens.weight
    lm = getattr(getattr(model, "lm_head", None), "weight", None)
    diag = {"n_quantized_tensors": len(snap),
            "n_quantized_params": int(sum(v.numel() for v in snap.values())),
            "skipped_names": skipped,
            "embed_tokens_quantized": False,
            "lm_head_tied_to_embed": bool(lm is not None and lm.data_ptr() == emb.data_ptr()),
            "embed_fp_rms_for_mapping": float(emb.detach().float().pow(2).mean().sqrt())}
    return snap, diag


def arm_effect(model, snapshot: dict) -> dict:
    """Факт, а не намерение: сколько тензоров реально отличается от FP-снимка и насколько."""
    n_changed, mx, rel_num, rel_den = 0, 0.0, 0.0, 0.0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name not in snapshot:
                continue
            d = (p.detach().float() - snapshot[name])
            if bool((d != 0).any()):
                n_changed += 1
            mx = max(mx, float(d.abs().max()))
            rel_num += float((d ** 2).sum())
            rel_den += float((snapshot[name] ** 2).sum())
    return {"n_tensors_changed": n_changed, "n_tensors_snapshot": len(snapshot),
            "max_abs_dev_vs_fp": mx, "rel_dev_vs_fp": math.sqrt(rel_num / max(rel_den, 1e-30))}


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
    cap = {k: np.zeros((n, H), dtype=np.float32)
           for k in ("ent", "margin", "top10", "nll", "step_len", "n_keep")}
    # fp32: fp16 вносит относительную ошибку ~1e-3 в сами точки облака, а лог-объём и спектр
    # чувствительны к масштабу собственных значений; память позволяет (disc: 168 МБ/модель).
    hs_buf = np.zeros((n, H, nl, d), dtype=np.float32)
    toks = np.zeros((n, H), dtype=np.int64)
    prev_h = np.zeros((n, d), dtype=np.float32)
    acc = np.zeros(n, dtype=np.int64)      # независимая сумма выбранных id (для гейта записи)
    t_start = time.time()
    n_tok = 0

    for lo in range(0, n, ROWS_PER_BATCH):
        sel = list(range(lo, min(lo + ROWS_PER_BATCH, n)))
        B = len(sel)
        pi_of = [rows[i][0] for i in sel]
        rs = [np.random.RandomState(row_seed(prefixes[rows[i][0]], rows[i][1])) for i in sel]
        # --- prefill: ОДИН форвард на батч; из него же берётся первый свободный токен ---
        out = model(input_ids=torch.tensor([prefixes[p] for p in pi_of], device=device),
                    use_cache=True, output_hidden_states=True)
        lp_raw = torch.log_softmax(out.logits[:, -1, :] / TEMP, dim=-1)
        lp_nuc, n_keep = top_p_logprobs(out.logits[:, -1, :] / TEMP, TOP_P)
        nxt = gumbel_argmax(lp_nuc, rs)
        # t=0: распределение, из которого выбран первый свободный токен, — это prefill-логиты
        # (экзогенный префикс, сгенерированных токенов в контексте ещё нет). Это НЕ teacher forcing
        # на тексте FP (запрет TZ §2), но и не «свободный шаг»: помечается в артефакте отдельно.
        _record(cap, hs_buf, prev_h, out, lp_raw, nxt, sel, 0, n_keep, toks)
        acc[np.asarray(sel)] += nxt.detach().cpu().numpy().astype(np.int64)
        n_tok += B
        cur = nxt[:, None]
        cache = out.past_key_values
        for t in range(1, H):
            out = model(input_ids=cur, past_key_values=cache, use_cache=True,
                        output_hidden_states=True)
            lp_raw = torch.log_softmax(out.logits[:, -1, :] / TEMP, dim=-1)
            lp_nuc, n_keep = top_p_logprobs(out.logits[:, -1, :] / TEMP, TOP_P)
            nxt = gumbel_argmax(lp_nuc, rs)
            _record(cap, hs_buf, prev_h, out, lp_raw, nxt, sel, t, n_keep, toks)
            acc[np.asarray(sel)] += nxt.detach().cpu().numpy().astype(np.int64)
            n_tok += B
            # Кэш ОБЯЗАН переизвлекаться из каждого форварда. Первый вариант брал
            # past_key_values только из prefill → на шаге t модель снова видела префикс длины 32
            # и выдавала один и тот же токен (проверено на smoke: все 32 строки = «!!!!»).
            cache = out.past_key_values
            cur = nxt[:, None]
        del out, lp_raw, lp_nuc, nxt, cache
        gc.collect()
    # ГЕЙТ ЦЕЛОСТНОСТИ ЗАПИСИ: сумма сохранённых id обязана равняться сумме того, что вернул
    # сэмплер. Ловит ровно тот класс отказов, который стоил трёх прогонов: «то, что я сохранил,
    # — не то, что я вычислил» (модель была исправна, массивы — нули).
    assert np.array_equal(toks.sum(axis=1), acc), (
        f"{tag}: запись токенов не совпадает с выдачей сэмплера "
        f"(sum toks={toks.sum(axis=1)[:3]} vs acc={acc[:3]})")
    dt = time.time() - t_start
    _log(f"{tag}: {n} строк × {H} токенов за {dt:.1f} с ({n_tok / max(dt, 1e-9):.1f} tok/s)")
    return {"toks": toks, "h": hs_buf, **cap, "tok_s": n_tok / max(dt, 1e-9), "gen_s": dt}


def _record(cap, hs_buf, prev_h, out, lp, nxt, sel, t, n_keep, toks=None) -> None:
    """Записывает шаг; все скаляры — из форварда `out`, который выбрал `nxt`.

    ent/margin/top10/nll — от СЫРОГО lp модели (P1/P2 по определению TZ §3), n_keep — размер
    ядра сэмплера (диагностика: там, где n_keep=1, ядро не несёт информации). step_len —
    единственная величина, сравнивающая два соседних форварда (‖h_t − h_{t−1}‖), это законно,
    но буквально «из одного форварда» для неё неверно (отмечено в R1-7).
    """
    sel_arr = np.asarray(sel)
    if toks is not None:
        toks[sel_arr, t] = nxt.detach().cpu().numpy().astype(toks.dtype)
    p = lp.exp()
    top2 = torch.topk(p, 2, dim=-1).values
    cap["margin"][sel_arr, t] = (top2[:, 0] - top2[:, 1]).cpu().numpy()
    cap["top10"][sel_arr, t] = torch.topk(p, 10, dim=-1).values.sum(-1).cpu().numpy()
    cap["ent"][sel_arr, t] = -(p * torch.nan_to_num(lp, neginf=0.0)).sum(-1).cpu().numpy()
    cap["nll"][sel_arr, t] = -np.log(np.clip(p.gather(1, nxt[:, None]).cpu().numpy(), 1e-30, None))[:, 0]
    cap["n_keep"][sel_arr, t] = n_keep.cpu().numpy().astype(np.float32)
    assert int(n_keep.min()) >= 1, "пустое nucleus-ядро: сэмплер выбран из пустоты"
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
           "model": MODEL_PATH,
           "seed_scheme": "row_seed = sha256(токены промпта, seed_idx) — см. SEEDS; "
                          "глобальный torch-seed не используется (сэмплинг детерминирован на строку)",
           "temp_note": "TEMP применяется к логитам до log_softmax (и для ядра, и для метрик)"}
    tio_init(cfg)
    n_rows = n_prompts * len(SEEDS)
    peak, parts = peak_estimate_gb(n_rows)
    PEAK_GB = max(peak, PEAK_GB_MIN)
    av = avail_gb()
    assert av >= PEAK_GB + 4.0, f"avail {av:.1f} GB < {PEAK_GB + 4.0} (гейт памяти ДО загрузки)"
    need_disk = {"smoke": 1.0, "disc": 3.0, "hold": 3.0, "full": 12.0}[args.stage]
    fd = free_disk_gb(BUNDLE_DIR)
    assert fd >= need_disk, f"на {BUNDLE_DIR} свободно {fd:.1f} GB < {need_disk} GB (гейт диска)"
    _log(f"пик по формуле {PEAK_GB:.2f} GB {parts}; avail {av:.1f} GB; диск {fd:.1f} GB")
    torch.set_num_threads(N_THREADS)
    _log(f"avail {av:.1f} GB; режим {args.stage}: N={n_prompts} K={len(SEEDS)} H={MAX_NEW} "
         f"строк/модель {n_prompts * len(SEEDS)}")

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    lo, hi = STAGE_WIN[args.stage]
    prefixes = load_prefixes(lo, hi, tok)
    # проверяем ВЫХОД функции, а не её внутренний фильтр (R1-8: assert на условие, которое
    # фильтр уже гарантирует, вакуумный)
    assert all(len(x) == PREFIX_LEN for x in prefixes), "разная длина префиксов на выходе load_prefixes"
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
            g.update(arm_effect(model, snapshot))
            assert g["n_tensors_changed"] == len(snapshot), (
                f"{arm}: изменилось только {g['n_tensors_changed']}/{len(snapshot)} тензоров — "
                "плечо применено не полностью (молчаливый no-op = все три плеча идентичны)")
            # «не цепочка» публикуется числом отличающихся элементов, а не только максимумом:
            # на smoke max_dev дал 0.0, что само по себе неразумно и требует замера доли
            bits_now = 8 if arm == "Q8" else 4
            n_diff = 0
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name not in snapshot:
                        continue
                    ch = (fake_quant(fake_quant(snapshot[name], bits=8, group=GROUP), bits=4,
                                     group=GROUP) if bits_now == 4
                          else snapshot[name])
                    if bits_now == 4:
                        n_diff += int((p.detach().float() != ch).sum())
            if bits_now == 4:
                g["n_elements_diff_vs_chained"] = n_diff
                g["n_elements_total"] = int(sum(v.numel() for v in snapshot.values()))
            qs[arm] = g["dose_rel_from_fp"]
            gates[f"QDose_{arm}_from_fp_not_chained"] = g
            _log(f"{arm}: dose_rel_from_fp={g['dose_rel_from_fp']:.4f} "
                 f"max_dev_vs_chained={g['max_dev_vs_chained_q8q4']}")
        bundles[arm] = generate_free(model, prefixes, len(SEEDS), device, arm)
        if arm == "FP":
            # ранняя проверка живости: ловить схлопывание до того, как оплачены все три плеча
            u = [len(set(int(x) for x in bundles["FP"]["toks"][i]))
                 for i in range(bundles["FP"]["toks"].shape[0])]
            assert float(np.median(u)) >= 5, (
                f"FP-генерация схлопнулась: уникальных токенов на строку медиана {np.median(u)} "
                f"(min {min(u)}). См. G15.")
            _log(f"FP жив: уникальных токенов/строка медиана {np.median(u)} (min {min(u)})")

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
        # R1-8: предупреждение про max_dev=0 было недостижимым (замер ревьюера: цепочка отличается
        # на целый шаг 4-битной сетки для 1.5–2.2 % весов). Оставляем факт, а не ветку-призрак.
        _log("Q4 vs цепочка Q8→Q4: max_dev="
             f"{gates['QDose_Q4_from_fp_not_chained']['max_dev_vs_chained_q8q4']}")
    tio_stage("save")
    BUNDLE_DIR.mkdir(exist_ok=True)
    files = {}
    for arm, b in bundles.items():
        f = BUNDLE_DIR / f"tlj_{args.stage}_{arm}.npz"
        np.savez_compressed(f, toks=b["toks"], h=b["h"], ent=b["ent"], margin=b["margin"],
                            top10=b["top10"], nll=b["nll"], step_len=b["step_len"],
                            n_keep=b["n_keep"])
        # ГЕЙТ «сохранено == вычислено» для полей: cap считается, но не сохранялся (n_keep) —
        # тот же класс отказа, что с нулевыми toks; ловится списком ключей, а не внимательностью.
        got = set(np.load(f).files)
        want = {"toks", "h", "ent", "margin", "top10", "nll", "step_len", "n_keep"}
        assert want <= got, f"{arm}: в npz нет полей {sorted(want - got)}"
        assert int(b["n_keep"].min()) >= 1 and float(b["n_keep"].max()) > 1, \
            f"{arm}: n_keep вырожден — capture распределения сломан"
        files[arm] = {"path": str(f), "mb": round(f.stat().st_size / 1e6, 1), "sha": sha_file(f)}
        _log(f"{arm}: {f} {files[arm]['mb']} МБ sha={files[arm]['sha']}")
    # G15: генерация обязана быть живой. Дымовой прогон выдал 32 строки по 32 одинаковых токена
    # (уникальных токенов на строку = 1 у ВСЕХ плеч) — это ловится за О(1) строк, а не по тому,
    # что «странные метрики».
    uniq = {a: [len(set(int(x) for x in b["toks"][i])) for i in range(b["toks"].shape[0])]
            for a, b in bundles.items()}
    med = {a: float(np.median(v)) for a, v in uniq.items()}
    gates["G15_generation_sane"] = {
        "median_unique_tokens_per_row": med,
        "min_unique": {a: int(np.min(v)) for a, v in uniq.items()},
        "expected": "медиана уникальных токенов на строку ≥ 5 у всех плеч; FP и Q4 не совпадают",
        "identical_FP_Q4": bool(np.array_equal(bundles["FP"]["toks"], bundles["Q4"]["toks"]))}
    assert min(med.values()) >= 5, f"G15: генерация схлопнулась, уникальных токенов {med}"
    assert not gates["G15_generation_sane"]["identical_FP_Q4"], "G15: FP и Q4 выдали один и тот же текст"

    g9b = gates.get("G9b_row_reproducible", {})
    # default обязан быть False: при --skip-g9b assert проходил «вакуумно» (R1-8)
    assert g9b.get("determinism_bitwise", False) or args.skip_g9b, \
        "G9b(a): детерминизм строки не подтверждён (или гейт не запускался без явного --skip-g9b)"

    # ru_maxrss на Linux — в КИЛОБАЙТАХ: /1024**3 занижает пик в 1024 раза (замечание R1-5 по метрикам, тот же паттерн был и здесь; артефакт smoke показывал 0.01 GB при реальном ~10 GB)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    art = {"schema": "E16s.trajlens.gen.v2",
           "meta": {"script": script, "script_sha": script_sha, "git_commit": git_commit, **cfg},
           "gates": gates, "quant_rms_weight_err": qs, "files": files,
           "n_prompts": n_prompts, "k_seeds": len(SEEDS), "H": MAX_NEW,
           "rows_per_model": n_prompts * len(SEEDS), "layers": list(LAYERS),
           "pad_token_id": tok.pad_token_id, "eos_token_id": tok.eos_token_id,
           "free_trajectories_only": True,
           "sampling": "Gumbel-argmax из потока строки (seed=sha256(prompt,seed)), T=1.0, top-p=0.95",
           "peak_rss_gb": round(rss, 2), "peak_est_gb": round(PEAK_GB, 2),
           "peak_parts": parts, "disk_free_gb": round(fd, 1),
           "t0_semantics": ("шаг t=0 выбран форвардом по экзогенному префиксу (ни одного "
                            "сгенерированного токена в контексте): это НЕ teacher forcing на тексте FP, "
                            "но скаляры и h шага 0 НЕ зависят от сида → эффективная выборка на t=0 "
                            "равна N, а не N·K; офлайн-метрики обязаны дедуплицировать t=0 до N и не "
                            "пулить его с t>0 (R1-7)"),
           "scalars_distribution": "ent/margin/top10/nll — от СЫРОГО log_softmax модели; "
                                   "n_keep — размер ядра top-p (сэмплер), метрики от него не берутся"}
    dump_json_atomic(art, out_path)
    assert rss <= PEAK_GB + 0.5, f"фактический пик {rss:.2f} GB превысил оценку {PEAK_GB:.2f} GB"
    _log(f"artifact {out_path} gates={len(gates)} peak_rss={rss:.2f}G (оценка {PEAK_GB:.2f}G)")
    tio_log(peak_rss_gb=round(rss, 2), status="ok")
    tio_finish("ok")
    print("TRAJLENS_GEN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
