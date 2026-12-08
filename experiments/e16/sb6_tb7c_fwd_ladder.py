#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""exp126 — TB7c ЛЕСТНИЦА «метод × биты» в ПРАКТИЧЕСКОЙ конфигурации
(attention+MLP квантуются; embed/norm/readout — НЕТ), форвард-машина, полный корпус.

Спека: docs/dynamic/SB6_TB7C_FWD_LADDER.md (r3).
Узлы (сп. §3): fp + rtn{8,4,3,2} + gptq{8,4,3,2}; REDUCE: fp + rtn{4,2} + gptq{4,2}
  — скоуп из пилот-артефакта (STOP-правило сп. §7, ДО данных).
Машина (сп. r3): CPU 8 потоков, fp32; активации для GPTQ — по-слойные файлы fp16
  (186 слоёв) из fp-форварда в /data/e16s_tb7c/acts_{pilot,full}; GPTQ-вычисления fp32.
  Квантуемые targets: 186 по-слойных Linears, ОБЩИЙ readout-тензор (lm_head ≡
  embed_tokens, tied) исключён по data_ptr (сп. §3, r2-M1); все in-размеры
  делятся на 128 (group-ветка fake_quant/GPTQ везде).
Наблюдаемые (сп. §4, ОДНА функция на все узлы, один корпус):
  line: KL(p_Q‖p_F) nat/поз, per-pos + eq-doc (e16s_sb1.field_metrics/readout_logits,
        fp64-softmax, 2609 readout-строк стора);
  ppl: NLL по stored-токенам (полные логоиты по всему словарю, чанки 64, fp32);
  agree@1 (fp-узел vs узел, ПОЛНЫЙ словарь);
  служебные: drift/rel_err по группам (attn/mlp), n_levels, frac_nonzero.
Гейты (сп. §5, все до чисел ответа):
  G-align: T_d и doc_sha == стору (выравнивание позиций);
  G-a: KL(F‖F) ≡ 0 (внутри fp-узла, на том же z — паттерн exp123);
  G-b: fp-машина vs стор: корреляция z (элементная) ≥ 0.999 И mean KL ≤ 1e-4 nat
       (r3: «1e-20» недостижимо — fp32-matmul другого прогона);
  G-экв: мой быстрый KL == field_metrics ≤ 1e-12 на квантованном узле (full: rtn4,
       pilot: rtn8), 64-позиционный срез, отличный от референса;
  G-tied: на каждом квант-узле — data_ptr(lm_head) == data_ptr(embed) до/после
       И побайто-идентичность общего тензора исходному fp;
  G-NaN: NaN/Inf в квантованных targets и метриках → gate_fail.
Статистика (сп. §6): cluster-bootstrap по документам (512, NBOOT=6000, seed 20261210);
  rho_method/отношения — ВНУТРИ пересамплирования (ОБЩИЕ индексы).
Ответы (сп. §2, правила ДО данных): Q1 ρ_method(b) CI vs 0.3; Q2 D(2)/D(8), D(2)/D(4)
  с CI; Q3 паттерн «drift vs KL» (знак + порядок на ≥2 битах); Q4 ranking vs TB7b
  (4 общих узла, порог ≥3).
Пилот (--pilot): 64 доков, узлы fp + rtn8 + gptq4, замеры t_fwd_64 / t_fit_64 /
  RSS-пик; STOP: (t_fwd_64+t_fit_64)×8 > 3600 с ИЛИ t_fwd_64×8 > 3600 с → REDUCE.
Маркеры: TB7C_PILOT_DONE / TB7C_LADDER_DONE (только при успехе).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "experiments", "e31_40"))
from e16s_sb1 import field_metrics, readout_logits            # noqa: E402  определения линии
from e16s_sb2_extract import fake_quant, quant_targets        # noqa: E402  тот же квантайзер
from exp39b_ptq_perturbation import _quantize_gptq            # noqa: E402  тот же GPTQ, что exp45
from sb6_track import Trackio, provenance, sha256_file, write_artifact   # noqa: E402
from sb6_tb6_channel_geometry import json_safe                # noqa: E402

from pathlib import Path
MODEL = Path("/data/Qwen/Qwen3.5-0.8B")
PIN = Path(REPO) / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
STORE = "/data/e16s_sb2/sb2_store_b4.pt"
ACT_BASE = "/data/e16s_tb7c"
N_FULL = 30748
N_BOOT = 6000
BOOT_SEED = 20261210
SEED = 20261208
CAP = 64
ROWMIN = 2
CH_READOUT = 192          # чанки readout-метрик (линия)
CH_FULL = 64              # чанки полных логоитов (NLL/agree)
GPTQ_DAMP = 0.01          # тот же damp_frac, что exp45
GROUP = 128
STOP_NODE_S = 3600.0      # 60 мин/узел (сп. §7)
PILOT_DOCS = 64
NODES_FULL = ["fp", "rtn8", "rtn4", "rtn3", "rtn2", "gptq8", "gptq4", "gptq3", "gptq2"]
NODES_REDUCE = ["fp", "rtn4", "rtn2", "gptq4", "gptq2"]
PILOT_NODES = ["fp", "rtn8", "gptq4"]
TB7B_ARTIFACT = os.path.join(REPO, "results/E16s/exp125_sb6_tb7b_ladder_r3.json")
RUN = "exp126_tb7c_fwd_ladder_r1"
PILOT_RUN = "exp126_tb7c_pilot_r1"
OUT = os.path.join(REPO, "results/E16s/exp126_tb7c_fwd_ladder_r1.json")
PILOT_OUT = os.path.join(REPO, "results/E16s/exp126_tb7c_pilot_r1.json")
NLL_DEF = "NLL = -log p(token_{t+1}) по ПОЛНЫМ логоитам (весь словарь 248 320, чанки 64, " \
          "fp32-softmax); позиции — stored (T_d-2 на док) (сп. §4, r3)"
AGREE_DEF = "agree@1 — argmax по ПОЛНОМУ словарю (fp-узел vs узел); НЕ по 2609 строкам " \
            "readout (сп. §4, r3)"


def kl_shared(z_c: torch.Tensor, logpf: torch.Tensor) -> np.ndarray:
    """KL(C‖F) по позициям, fp64 (слово в слово exp123/exp124/TB7b)."""
    pe = torch.softmax(z_c.double(), dim=-1)
    m = pe > 0
    kl = (pe * (pe.log().masked_fill(~m, 0.0) - logpf)).sum(1)
    return kl.detach().cpu().numpy().astype(float)


# ---------------------------------------------------------------- доки/модель
def load_docs(n_docs: int):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    texts = json.loads(PIN.read_text(encoding="utf-8"))["texts"]
    docs = [tok(t, return_tensors="pt", truncation=True, max_length=CAP).input_ids
            for t in texts[:n_docs]]
    lens = [int(d.shape[1]) for d in docs]
    return docs, lens


def load_model() -> torch.nn.Module:
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()


def path_targets(model) -> list[tuple[str, torch.nn.Parameter]]:
    """186 по-слойных Linears; ОБЩИЙ readout-тензор (tied lm_head ≡ embed_tokens)
    исключён по data_ptr (сп. §3, r2-M1: фильтр kind сам по себе недостаточен)."""
    emb = model.model.embed_tokens.weight
    out = [(n, p) for n, p in quant_targets(model)
           if p.data_ptr() != emb.data_ptr()]
    assert len(out) == 186, f"ожидается 186 targets (sp. f7), получено {len(out)}"
    return out


def group_kind(name: str) -> str:
    return "attn" if ("attn" in name) else "mlp"


# ---------------------------------------------------------------- форвард
def forward_hidden(model, docs) -> torch.Tensor:
    """H [n_pos, 1024] — last_hidden_state[ROWMIN:] на док (как sb2_extract.fwd_hidden)."""
    H = []
    with torch.no_grad():
        for ids in docs:
            o = model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False)
            H.append(o.last_hidden_state[0, ROWMIN:].float())
            del o
    return torch.cat(H, 0)


# ------------------------------------------------- захват активаций (GPTQ, сп. r3)
_ACT_FH: dict = {}


def attach_act_hooks(model, targets: list, act_dir: str) -> list:
    """Hooks на 186 по-слойных Linear: вход каждого слоя (fp16) → по-слойный raw-файл.
    Возвращает list handles (remove). Файлы: act_{idx:03d}.bin, layout [T-ROWMIN, in]."""
    os.makedirs(act_dir, exist_ok=True)
    tptr = {p.data_ptr(): i for i, (_, p) in enumerate(targets)}
    _ACT_FH.clear()
    _ACT_FH.update({i: open(os.path.join(act_dir, f"act_{i:03d}.bin"), "wb")
                    for i in range(len(targets))})
    handles = []

    def make_hook(idx: int):
        def hook(module, inp, out):
            x = inp[0][0, ROWMIN:].half().contiguous()
            _ACT_FH[idx].write(x.numpy().tobytes())
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.weight.data_ptr() in tptr:
            handles.append(mod.register_forward_hook(make_hook(tptr[mod.weight.data_ptr()])))
    assert len(handles) == 186, f"hooks: {len(handles)} != 186"
    return handles


def detach_act_hooks(handles: list, act_dir: str) -> None:
    for h in handles:
        h.remove()
    for f in _ACT_FH.values():
        f.close()
    _ACT_FH.clear()
    handles.clear()


def load_act(idx: int, n_pos: int, in_dim: int, act_dir: str) -> torch.Tensor:
    """[n_pos, in_dim] fp32 из raw fp16-файла."""
    with open(os.path.join(act_dir, f"act_{idx:03d}.bin"), "rb") as f:
        buf = f.read()
    x = np.frombuffer(buf, dtype=np.float16)
    assert x.size == n_pos * in_dim, \
        f"act_{idx:03d}: {x.size} != {n_pos}×{in_dim}"
    return torch.from_numpy(x.reshape(n_pos, in_dim).copy()).float()


# ---------------------------------------------------------------- квантование
def quantize_rtn(model, bits: int) -> None:
    with torch.no_grad():
        for _, p in path_targets(model):
            p.data.copy_(fake_quant(p.data, bits, GROUP))


def quantize_gptq(model, bits: int, targets: list, n_pos: int,
                  act_dir: str) -> float:
    """GPTQ на 186 по-слойных Linear (X — активации слоя из fp-форварда, sp. r3).
    Возвращает t_fit (с)."""
    t0 = time.time()
    for idx, (_, p) in enumerate(targets):
        X = load_act(idx, n_pos, p.shape[1], act_dir)
        Wq = _quantize_gptq(p.data, X, bits, GROUP, GPTQ_DAMP, "cpu")
        assert Wq.shape == p.shape and torch.isfinite(Wq).all()
        with torch.no_grad():
            p.data.copy_(Wq)
        del X, Wq
        gc.collect()
    return time.time() - t0


@torch.no_grad()
def group_stats(fp_refs: dict, model) -> dict:
    """Служебные (сп. §4): drift/rel_err/n_levels/frac_nonzero по группам attn/mlp.
    r2-дым: torch.cat по тензорам разной формы падал; n_levels — объединение
    по-тензорных unique (у fake-quant levels ограничены, полный unique 250M — дорого)."""
    out = {}
    for kind in ("attn", "mlp"):
        num = den = 0.0
        absdiff_sum = absref_sum = 0.0
        numel = 0
        nz = tot = 0
        levels: set = set()
        for n, p in path_targets(model):
            if group_kind(n) != kind:
                continue
            w0 = fp_refs[n]
            v = p.data
            d = (v - w0).abs()
            num += float(d.pow(2).sum())
            den += float(w0.pow(2).sum())
            absdiff_sum += float(d.sum())
            absref_sum += float(w0.abs().sum())
            numel += v.numel()
            nz += int((v != 0).sum())
            tot += v.numel()
            levels.update(torch.unique(v).tolist())
        out[kind] = {
            "drift": float((num / den) ** 0.5),
            "rel_err": float((absdiff_sum / numel) / (absref_sum / numel)),
            "n_levels": len(levels),
            "frac_nonzero": float(nz / tot),
        }
    return out


# ---------------------------------------------------------------- метрики узла
def node_metrics(H: torch.Tensor, zF_rows: torch.Tensor, E_rows: torch.Tensor,
                 E_full: torch.Tensor, starts: np.ndarray, rows: np.ndarray,
                 doc_ids: list, keep_z: bool = False,
                 keep_z_head: bool = False) -> dict:
    """line (per-pos KL, все T-2 ряда) + NLL (первые T-3 ряда на док: у последнего
    ряда нет целевого токена) + agree@1 (полный словарь, все T-2 ряда).
    keep_z: сохранить z (только fp-узел — референс для гейтов); keep_z_head: сохранить
    z[:64] кандидата для G-экв (быстрый KL vs field_metrics)."""
    z = readout_logits(H, E_rows)
    fm = field_metrics(z, zF_rows, keep_pos=True)
    kl_pos = np.asarray(fm["kl_pos"], dtype=float)
    n_pos = H.shape[0]
    nll = np.full(n_pos, np.nan)
    arg1 = np.empty(n_pos, dtype=np.int64)
    for d in range(len(rows)):
        s, t = int(starts[d]), int(starts[d] + rows[d])
        # Один проход по полным логоитам: NLL (ряды s..t-2) + argmax (все ряды).
        # Целевой токен ряда k (0-based stored) = id[ROWMIN+1+k] (позиция ROWMIN+k
        # предсказывает токен ROWMIN+1+k; последний ряд дока — без цели → NaN).
        preds = doc_ids[d][0][ROWMIN + 1:].long()
        t_nll = t - 1
        for i in range(s, t, CH_FULL):
            j = min(t, i + CH_FULL)
            zl = H[i:j] @ E_full.T                      # [c, 248320] fp32
            arg1[i:j] = zl.argmax(1).numpy()
            j_nll = min(j, t_nll)
            if i < t_nll:
                pl = torch.softmax(zl[:j_nll - i], dim=-1)
                nll[i:j_nll] = (-pl[torch.arange(j_nll - i),
                                     preds[i - s:j_nll - s]].log()).numpy()
                del pl
            del zl
    out = {"kl_pos": kl_pos, "nll": nll, "arg1": arg1,
           "kl_mean": float(fm["kl_mean"]), "top1_restricted": float(fm["top1_agree"])}
    if keep_z:
        out["z"] = z
    elif keep_z_head:
        out["z_head"] = z[:64].clone()
    else:
        del z
    return out


# ---------------------------------------------------------------- проход узла

# ---------------------------------------------------------------- проход узла
def run_node(nm: str, model, docs, zF_rows, E_rows, E_full, fp_refs,
             act_dir: str, n_pos: int, starts: np.ndarray, rows: np.ndarray,
             equiv_check: bool) -> dict:
    """build → forward → метрики (+ G-экв-срез на кандидате, + z на fp-узле)."""
    t0 = time.time()
    t_build = t_fit = 0.0
    if nm.startswith("rtn"):
        t_build = time.time()
        quantize_rtn(model, int(nm[3:]))
        t_build = time.time() - t_build
    elif nm.startswith("gptq"):
        t_build = time.time()
        t_fit = quantize_gptq(model, int(nm[4:]), path_targets(model), n_pos, act_dir)
        t_build = time.time() - t_build
    t_fwd = time.time()
    H = forward_hidden(model, docs)
    assert H.shape == (n_pos, 1024), f"{nm}: H {tuple(H.shape)} != {(n_pos, 1024)}"
    t_fwd = time.time() - t_fwd
    t_m = time.time()
    m = node_metrics(H, zF_rows, E_rows, E_full, starts, rows, docs,
                     keep_z=(nm == "fp"), keep_z_head=equiv_check)
    if equiv_check:
        sl = m.pop("z_head")
        logpf = torch.softmax(zF_rows[:64].double(), dim=-1).clamp_min(1e-30).log()
        fast = kl_shared(sl, logpf)
        ref = np.asarray(field_metrics(sl, zF_rows[:64], keep_pos=True)["kl_pos"], float)
        m["d_eq"] = float(np.max(np.abs(fast - ref)))
        del sl, logpf, fast, ref
    t_m = time.time() - t_m
    # служебные — только для квантованных узлов (fp: torch.unique по 497M значений ≈ 4 GB)
    gs = group_stats(fp_refs, model) if nm != "fp" else None
    nan_target = (nm != "fp") and bool(any(
        not torch.isfinite(p).all().item() for _, p in path_targets(model)))
    del H
    gc.collect()
    return {"m": m, "groups": gs, "t_build": t_build, "t_fit": t_fit,
            "t_fwd": t_fwd, "t_metrics": t_m, "nan_target": nan_target,
            "total": time.time() - t0}


# ---------------------------------------------------------------- статистика
def per_doc(x: np.ndarray, starts: np.ndarray, rows: np.ndarray, n_docs: int) -> np.ndarray:
    out = np.empty(n_docs)
    for d in range(n_docs):
        s, t = int(starts[d]), int(starts[d] + rows[d])
        out[d] = np.nanmean(x[s:t])
    return out


def bootstrap_ci(vals: np.ndarray, nboot: int, rng) -> list:
    idx = rng.integers(0, vals.size, size=(nboot, vals.size))
    means = vals[idx].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _cleanup_act(act_dir: str, ok: bool) -> None:
    """Удаление файлов активаций: только при успехе (при крахе — оставить для дебага)."""
    if not ok or not os.path.isdir(act_dir):
        return
    import shutil
    shutil.rmtree(act_dir)
    print(f"[cleanup] {act_dir} удалён", flush=True)


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true",
                    help="64 дока, fp+rtn8+gptq4, STOP-флаг (сп. §7)")
    a = ap.parse_args()
    torch.set_num_threads(8)

    n_docs = PILOT_DOCS if a.pilot else 512
    act_dir = os.path.join(ACT_BASE, "acts_pilot") if a.pilot else os.path.join(ACT_BASE, "acts_full")
    run_name = PILOT_RUN if a.pilot else RUN
    out_path = PILOT_OUT if a.pilot else OUT
    nodes = PILOT_NODES if a.pilot else None
    scope = "pilot"
    if not a.pilot:
        if not os.path.exists(PILOT_OUT):
            print("[fatal] пилот-артефакт не найден — сначала --pilot (сп. §7)", flush=True)
            return 3
        pilot = json.load(open(PILOT_OUT, encoding="utf-8"))
        scope = pilot["pilot"]["scope_flag"]
        if scope == "NOT_VERIFIED":
            print("[fatal] пилот NOT_VERIFIED (гейты не пройдены) — полный прогон "
                  "НЕ запускается (сп. §7)", flush=True)
            return 3
        nodes = NODES_FULL if scope == "FULL" else NODES_REDUCE
        print(f"[scope] {scope} (из пилота: {pilot['pilot']['rule']})", flush=True)

    prov = provenance(os.path.abspath(__file__))
    tk = Trackio(run_name, {"device": "cpu", "model": str(MODEL), "revision": "r1",
                            "scope": scope, "store": STORE, "n_docs": n_docs,
                            "nboot": N_BOOT, "threads": 8,
                            "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                            "seed": SEED})
    status = "crash"
    gate_fail: list = []
    t0 = time.time()
    rss_peak = 0.0

    def tick():
        nonlocal rss_peak
        try:
            import psutil
            rss_peak = max(rss_peak, psutil.Process().memory_info().rss / 1e9)
        except Exception:
            pass

    try:
        # ---- доки и выравнивание со стором ----
        tk.stage("docs")
        docs, lens = load_docs(n_docs)
        st = torch.load(STORE, map_location="cpu", mmap=True, weights_only=False)
        T_d = np.asarray(st["T_d"], int)
        zF_rows_full = st["z_F_rows"].float()
        E_F = st["E_F"].float()
        E_rows = E_F[st["rows"].long()]
        rows = (T_d[:n_docs] - ROWMIN).astype(int)
        n_pos = int(rows.sum())
        starts = np.concatenate([[0], np.cumsum(rows[:-1])])
        zF_rows = zF_rows_full[:n_pos]   # позиции выровнены: первые n_docs доков стора
        del zF_rows_full
        if not a.pilot:
            assert n_pos == N_FULL, f"стор {n_pos} != {N_FULL}"
        print(f"[docs] доков {n_docs} позиций {n_pos} (стор {int(T_d.sum())})", flush=True)
        if list(lens) != list(T_d[:n_docs]):
            gate_fail.append("G-align: T_d != стору (выравнивание позиций нарушено)")
        import hashlib
        texts = json.loads(PIN.read_text(encoding="utf-8"))["texts"][:n_docs]
        sha = [hashlib.sha256(t.encode()).hexdigest()[:16] for t in texts]
        if sha != list(st["doc_sha"])[:n_docs]:
            gate_fail.append("G-align: doc_sha != стору")
        print(f"[G-align] {'OK' if not gate_fail else 'FAIL: ' + str(gate_fail)}", flush=True)
        tick()

        # ---- fp-модель (референс); fp-веса — live из m_fp (не клонируем) ----
        tk.stage("model")
        m_fp = load_model()
        fp_targets = path_targets(m_fp)
        fp_refs = {n: p for n, p in fp_targets}
        assert m_fp.model.embed_tokens.weight.data_ptr() == m_fp.lm_head.weight.data_ptr()
        tick()

        # ---- узлы ----
        tk.stage("nodes")
        res: dict = {}
        t_fwd_64 = t_fit_64 = float("nan")
        for nm in nodes:
            model = m_fp if nm == "fp" else load_model()
            assert model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr(), \
                f"{nm}: tied нарушен ДО кванта"
            emb_before = model.model.embed_tokens.weight.detach().clone()
            handles = attach_act_hooks(model, fp_targets, act_dir) if nm == "fp" else None
            r = run_node(nm, model, docs, zF_rows, E_rows, E_F, fp_refs,
                         act_dir, n_pos, starts, rows,
                         equiv_check=(nm == ("rtn8" if a.pilot else "rtn4")))
            if handles is not None:
                detach_act_hooks(handles, act_dir)
            if nm != "fp":
                ok_ptr = (model.model.embed_tokens.weight.data_ptr() ==
                          model.lm_head.weight.data_ptr())
                d_emb = float((model.model.embed_tokens.weight - emb_before).abs().max())
                if not (ok_ptr and d_emb == 0.0):
                    gate_fail.append(f"G-tied[{nm}]: ptr_ok={ok_ptr} max|Δembed|={d_emb:.2e}")
            del model, emb_before
            gc.collect()
            res[nm] = r
            if nm == "fp":
                t_fwd_64 = r["t_fwd"]
            if nm == "gptq4":
                t_fit_64 = r["t_fit"]
            print(f"[{nm}] build {r['t_build']:.0f}с fit {r['t_fit']:.0f}с "
                  f"fwd {r['t_fwd']:.0f}с metrics {r['t_metrics']:.0f}с "
                  f"KL={r['m']['kl_pos'].mean():.5f} (всего {time.time() - t0:.0f}с)",
                  flush=True)
            tk.point({"stage": f"node_{nm}", "stage_s": round(tk.t(), 1),
                      "node_s": round(r["total"], 1)})
            tick()

        # ---- гейты (все до чисел ответа; sp. §5) ----
        tk.stage("gates")
        # G-a: идентичность fp-узла — на ТОМ ЖЕ z (sp. §5; паттерн exp123).
        # дым-пилот r1: здесь считался KL(fp-машина, стор) при пороге 1e-20 —
        # межмашинная величина (~1e-11), гарантированный fail; кросс-машина — G-b.
        z_fp = res["fp"]["m"]["z"]
        logpf_id = torch.softmax(z_fp[:64].double(), dim=-1).clamp_min(1e-30).log()
        d_id = float(np.max(np.abs(kl_shared(z_fp[:64], logpf_id))))
        print(f"[G-a] max KL(F‖F) = {d_id:.3e} (порог 1e-20)", flush=True)
        if d_id > 1e-20:
            gate_fail.append(f"G-a: {d_id:.3e} > 1e-20")
        del logpf_id
        # G-b: fp-машина vs з_F_rows стора (r3: 1e-20 недостижимо кросс-прогонно)
        corr = float(np.corrcoef(z_fp.flatten().numpy(), zF_rows.flatten().numpy())[0, 1])
        mean_kl_fb = float(kl_shared(z_fp, torch.softmax(zF_rows.double(), dim=-1)
                                     .clamp_min(1e-30).log()).mean())
        gb_ok = bool(corr >= 0.999 and mean_kl_fb <= 1e-4)
        print(f"[G-b] corr = {corr:.6f} (≥0.999), mean KL(fp-машина, стор) = "
              f"{mean_kl_fb:.3e} (≤1e-4) → {'OK' if gb_ok else 'FAIL'}", flush=True)
        if not gb_ok:
            gate_fail.append(f"G-b: corr={corr:.6f}, mean_kl={mean_kl_fb:.3e}")
        # G-экв: мой быстрый KL == field_metrics (кандидат: rtn8-пilot / rtn4-full)
        cand = "rtn8" if a.pilot else "rtn4"
        d_eq = res[cand]["m"].get("d_eq", float("nan"))
        print(f"[G-экв] max|Δ|({cand}) = {d_eq:.3e} (порог 1e-12)", flush=True)
        if not (d_eq <= 1e-12):
            gate_fail.append(f"G-экв: {d_eq:.3e} > 1e-12 — другая метрика")
        # G-NaN: квантованные targets + метрики.
        # В nll NaN — ДИЗАЙН в последнем ряду каждого дока (нет целевого токена,
        # sp. §4): требуем конечно ВНЕ последних рядов и NaN ровно в них.
        nll_nan_design = np.zeros(n_pos, dtype=bool)
        for d in range(n_docs):
            if rows[d] >= 1:
                nll_nan_design[starts[d] + rows[d] - 1] = True
        nan_bits = [nm for nm in res if res[nm]["nan_target"]]
        for nm in res:
            if not np.isfinite(res[nm]["m"]["kl_pos"]).all():
                nan_bits.append(f"{nm}.kl_pos")
            nllv = res[nm]["m"]["nll"]
            if ((~np.isfinite(nllv)) != nll_nan_design).any():
                nan_bits.append(f"{nm}.nll")
        if nan_bits:
            gate_fail.append("G-NaN: " + ",".join(nan_bits))
        print(f"[G-NaN] {'OK' if not nan_bits else 'FAIL: ' + str(nan_bits)}", flush=True)
        # G-tied: уже в gate_fail (per-node)
        if gate_fail and any(g.startswith("G-tied") for g in gate_fail):
            print(f"[G-tied] FAIL: " + str([g for g in gate_fail if g.startswith("G-tied")]),
                  flush=True)
        else:
            print("[G-tied] OK (data_ptr + побайто-идентичность на каждом узле)", flush=True)
        del res["fp"]["m"]["z"]   # 320 MB — больше не нужен (гейты посчитаны)
        del z_fp
        tick()

        # ---- статистика (сп. §6) ----
        tk.stage("stats")
        pd_kl = {nm: per_doc(res[nm]["m"]["kl_pos"], starts, rows, n_docs) for nm in res}
        pd_nll = {nm: per_doc(res[nm]["m"]["nll"], starts, rows, n_docs) for nm in res}
        agree = {nm: float((res[nm]["m"]["arg1"] == res["fp"]["m"]["arg1"]).mean())
                 for nm in res if nm != "fp"}
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n_docs, size=(N_BOOT, n_docs))
        boot = {nm: pd_kl[nm][idx].mean(1) for nm in res}   # ОБЩИЕ индексы
        nll_rng = np.random.default_rng(BOOT_SEED + 1)
        idx_n = nll_rng.integers(0, n_docs, size=(N_BOOT, n_docs))
        boot_nll = {nm: pd_nll[nm][idx_n].mean(1) for nm in res}
        tick()

        out = {
            "meta": {
                "machine": "exp126_tb7c_fwd_ladder", "machine_subrevision": "r1",
                "mode": "pilot" if a.pilot else "full",
                "scope": scope,
                "threads": 8,
                "n_docs": n_docs, "n_pos": n_pos,
                "nll_positions_per_doc": "T-3 (последний ряд дока — без целевого токена)",
                "nll_definition": NLL_DEF, "agree_definition": AGREE_DEF,
                "activations": f"{act_dir} (186 по-слойных fp16-файлов; удалены после "
                               "успешного прогона, оставлены при крахе)",
                "gptq_fit_note": "fit ∝ n: Гессиан [in,in] на n позициях; t_fit_64 — пилот",
                "spec": "docs/dynamic/SB6_TB7C_FWD_LADDER.md (r3)",
                "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                "git_dirty_at_launch": prov.get("git_dirty_at_launch"),
                "store": STORE, "store_sha256": sha256_file(STORE),
                "pin": str(PIN),
                "seed": SEED, "nboot": N_BOOT, "boot_seed": BOOT_SEED,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "wall_s": round(time.time() - t0, 1),
                "rss_peak_gb": round(rss_peak, 2),
            },
            "gates": {
                "g_align": {"pass": not any(g.startswith("G-align") for g in gate_fail)},
                "g_a_identity": {"max_abs": d_id, "threshold": 1e-20, "pass": d_id <= 1e-20},
                "g_b_store": {"corr": corr, "mean_kl": mean_kl_fb,
                              "thresholds": {"corr": 0.999, "mean_kl": 1e-4},
                              "note": "r3: 1e-20 недостижимо (fp32-matmul другого прогона); "
                                      "fактический порядок записан здесь",
                              "pass": gb_ok},
                "g_equiv": {"node": cand, "max_abs": d_eq, "threshold": 1e-12,
                            "pass": bool(d_eq <= 1e-12)},
                "g_tied": {"per_node": {nm: (not any(g.startswith(f"G-tied[{nm}]")
                                                     for g in gate_fail))
                                        for nm in res if nm != "fp"},
                           "pass": not any(g.startswith("G-tied") for g in gate_fail)},
                "g_nan": {"nan_bits": nan_bits, "pass": not nan_bits},
            },
            "nodes": {},
        }
        for nm in res:
            out["nodes"][nm] = {
                **(res[nm]["groups"] or {}),
                "kl_pos_mean": float(res[nm]["m"]["kl_pos"].mean()),
                "kl_eq_doc": float(pd_kl[nm].mean()),
                "kl_eq_doc_ci": bootstrap_ci(pd_kl[nm], N_BOOT,
                                             np.random.default_rng(BOOT_SEED + 2)),
                "nll_mean": float(np.nanmean(res[nm]["m"]["nll"])),
                "nll_ci": bootstrap_ci(pd_nll[nm], N_BOOT,
                                       np.random.default_rng(BOOT_SEED + 3)),
                "agree1": agree.get(nm),
                "top1_restricted": res[nm]["m"]["top1_restricted"],
                "t_build": res[nm]["t_build"], "t_fit": res[nm]["t_fit"],
                "t_fwd": res[nm]["t_fwd"], "t_metrics": res[nm]["t_metrics"],
            }
        print(f"[stats] nodes={list(res)} wall={time.time() - t0:.0f}с", flush=True)

        # ---- пилот: STOP-флаг (сп. §7, ДО данных) ----
        if a.pilot:
            rtn_est = t_fwd_64 * (512.0 / PILOT_DOCS)
            gptq_est = (t_fwd_64 + t_fit_64) * (512.0 / PILOT_DOCS)
            if gate_fail:
                flag = "NOT_VERIFIED"
            else:
                flag = "REDUCE" if (rtn_est > STOP_NODE_S or gptq_est > STOP_NODE_S) \
                    else "FULL"
            out["pilot"] = {
                "t_fwd_64_s": t_fwd_64, "t_fit_64_s": t_fit_64,
                "rtn_node_est_s": rtn_est, "gptq_node_est_s": gptq_est,
                "stop_threshold_s": STOP_NODE_S, "scope_flag": flag,
                "rule": "(t_fwd_64+t_fit_64)×(512/64) > 3600 ИЛИ t_fwd_64×(512/64) > 3600 "
                        "→ REDUCE (fp+rtn{4,2}+gptq{4,2}); гейты не пройдены → NOT_VERIFIED",
            }
            out["q_answers"] = "не применимо (пилот — замер стоимости и гейтов)"
            write_artifact(json_safe(out), out_path, meta=prov)
            print(f"[out] {out_path} flag={flag} rtn_est={rtn_est:.0f}с "
                  f"gptq_est={gptq_est:.0f}с wall={time.time() - t0:.0f}с", flush=True)
            if flag == "NOT_VERIFIED":
                print("TB7C_PILOT_NOT_VERIFIED", flush=True)
                status = "gate_fail"
                tk.finish(status="gate_fail", extra={"gate_fail": gate_fail})
                return 2
            print("TB7C_PILOT_DONE", flush=True)
            status = "ok"
            _cleanup_act(act_dir, ok=True)
            tk.finish(status="ok", extra={"scope_flag": flag,
                                          "rtn_est_s": rtn_est, "gptq_est_s": gptq_est})
            return 0

        # ---- полный прогон: ответы Q1–Q4 (сп. §2, правила ДО данных) ----
        tk.stage("answers")
        D = {nm: float(pd_kl[nm].mean()) for nm in res}

        def ratio_ci(a_nm, b_nm):
            r = 1.0 - boot[a_nm] / boot[b_nm]   # ОБЩИЕ индексы (paired)
            return {"point": 1.0 - D[a_nm] / D[b_nm],
                    "ci": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}

        rho = {f"b{b}": ratio_ci(f"gptq{b}", f"rtn{b}")
               for b in ("8", "4", "3", "2")
               if f"rtn{b}" in res and f"gptq{b}" in res}
        q1_bits = {}
        for b, r in rho.items():
            lo, hi = r["ci"]
            q1_bits[b] = "YES" if lo > 0.3 else ("NO" if hi < 0.3 else "UNANSWERABLE")
        verdicts = list(q1_bits.values())
        q1 = {
            "rho_method": rho,
            "per_bit": q1_bits,
            "overall": ("ANSWER_YES" if all(v == "YES" for v in verdicts)
                        else "ANSWER_NO" if all(v == "NO" for v in verdicts)
                        else "UNANSWERABLE (указаны узлы: " + str(q1_bits) + ")"),
            "rule": "ANSWER_YES если CI_low(ρ_method(b)) > 0.3 на ВСЕХ доступных b; "
                    "ANSWER_NO если CI_high < 0.3 на всех; иначе UNANSWERABLE (сп. §2 Q1)",
        }
        q2 = {}
        for ref in ("rtn8", "rtn4"):
            if ref in res and "rtn2" in res:
                r = boot["rtn2"] / boot[ref]
                q2[f"D2_over_{ref}"] = {
                    "point": D["rtn2"] / D[ref],
                    "ci": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
                }
            else:
                q2[f"D2_over_{ref}"] = {"verdict": "UNANSWERABLE",
                                        "reason": f"нет узла {ref} (REDUCE-скоуп)"}
        q2_out = {
            "ratios": q2,
            "scope": "контрфакт vs практика (сп. §2 Q2): «сколько можно восстановить "
                     "методом/битами в конфигурации, где readout не квантован»; "
                     "формулировка «сколько сохранить в q2» ЗАПРЕЩЕНА (Приложение А)",
        }
        q3_bits = {}
        for b in ("8", "4", "3", "2"):
            if f"rtn{b}" in res and f"gptq{b}" in res:
                rt, gp = res[f"rtn{b}"], res[f"gptq{b}"]
                sign_ok = bool(gp["groups"]["attn"]["drift"] > rt["groups"]["attn"]["drift"]
                               and gp["groups"]["mlp"]["drift"] > rt["groups"]["mlp"]["drift"]
                               and D[f"gptq{b}"] < D[f"rtn{b}"])
                q3_bits[f"b{b}"] = {
                    "drift_attn": {"rtn": rt["groups"]["attn"]["drift"],
                                   "gptq": gp["groups"]["attn"]["drift"]},
                    "drift_mlp": {"rtn": rt["groups"]["mlp"]["drift"],
                                  "gptq": gp["groups"]["mlp"]["drift"]},
                    "D_rtn": D[f"rtn{b}"], "D_gptq": D[f"gptq{b}"],
                    "kl_ratio_rtn_over_gptq": D[f"rtn{b}"] / D[f"gptq{b}"],
                    "sign_pattern": sign_ok,
                }
        n_sign = sum(1 for x in q3_bits.values() if x["sign_pattern"])
        q3 = {
            "bits": q3_bits,
            "n_sign_consistent": n_sign,
            "verdict": ("ANSWER" if n_sign >= 2
                        else "UNANSWERABLE (согласованных битов: " + str(n_sign) + ")"),
            "rule": "ANSWER, если знак-паттерн (drift_gptq > drift_rtn И D_gptq < D_rtn) "
                    "согласован на ≥2 битах; иначе UNANSWERABLE (сп. §2 Q3); "
                    "порядок κ = kl_ratio публикуется на каждом бите",
        }
        q4 = {"verdict": "UNANSWERABLE", "reason": "артефакт TB7b не найден"}
        if os.path.exists(TB7B_ARTIFACT):
            tb7b = json.load(open(TB7B_ARTIFACT, encoding="utf-8"))
            tb7b_nodes = tb7b.get("nodes", {})
            common = [nm for nm in ("rtn4", "rtn2", "gptq4", "gptq2")
                      if nm in res and nm in tb7b_nodes]
            rank_c = sorted(common, key=lambda n: res[n]["m"]["kl_pos"].mean())
            rank_b = sorted(common, key=lambda n: tb7b_nodes[n]["kl_pos_mean"])
            q4 = {
                "common_nodes": common,
                "rank_tb7c": rank_c, "rank_tb7b": rank_b,
                "match": bool(rank_c == rank_b),
                "verdict": ("ANSWER_YES" if len(common) >= 3 and rank_c == rank_b
                            else ("ANSWER_NO (расхождение — публикация находки: голова и "
                                  "путь — разные объекты квантизации)"
                                  if len(common) >= 3 else "UNANSWERABLE (<3 общих узлов)")),
                "rule": "ANSWER_YES, если ranking по D(метод,b) совпадает на ≥3 общих "
                        "узлах; иначе — публикация расхождения (сп. §2 Q4)",
            }
        out["q_answers"] = {"q1": q1, "q2": q2_out, "q3": q3, "q4": q4}
        out["nll_channel_note"] = ("NLL — B-канал (оценщик, сп. §8): подтверждение/опровержение "
                                   "line-канала по порядку и знаку; вердикты Q1–Q4 — по line")
        print(f"[q] Q1={q1['overall']}; Q2={ {k: (round(v['point'], 4) if 'point' in v else v['verdict']) for k, v in q2.items()} }; "
              f"Q3={q3['verdict']}; Q4={q4['verdict'][:40]}", flush=True)

        if gate_fail:
            print(f"[verdict] LADDER_NOT_VERIFIED gate_fail={gate_fail} — артефакт НЕ пишется",
                  flush=True)
            status = "gate_fail"
            tk.finish(status="gate_fail", extra={"gate_fail": gate_fail})
            return 2

        write_artifact(json_safe(out), out_path, meta=prov)
        print(f"[out] {out_path}  D(rtn4)={D.get('rtn4', float('nan')):.5f} "
              f"D(rtn2)={D.get('rtn2', float('nan')):.5f} "
              f"rho(b4)={rho.get('b4', {}).get('point', float('nan')):.4f} "
              f"wall={time.time() - t0:.0f}с", flush=True)
        print("TB7C_LADDER_DONE", flush=True)
        status = "ok"
        _cleanup_act(act_dir, ok=True)
        tk.finish(status="ok", extra={"D_rtn4": D.get("rtn4"), "D_rtn2": D.get("rtn2"),
                                      "wall_s": round(time.time() - t0, 1)})
        return 0
    finally:
        if status != "ok":
            _cleanup_act(act_dir, ok=False)
            tk.finish(status=status, extra={"gate_fail": gate_fail})


if __name__ == "__main__":
    sys.exit(main())
