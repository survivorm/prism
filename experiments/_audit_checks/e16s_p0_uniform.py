#!/usr/bin/env python3
"""E-16s P0, шаг 5: нуль N5 «равные веса внимания» (G18) — на СМЕШАННОЙ модели.

Гейт G18 (ТЗ r16 §6) требует: патч равных весов обязан изменить состояние ТАМ и В ТОМ МАСШТАБЕ, где
читается мост: `RMS|H[L](uniform) − H[L](fact)| / RMS|H[L](fact)| ≥ 1e-3` по строкам поля,
`max|Δp| > 0`, `‖Δbridge_field(N5) − bridge_field(fact)‖` печатается, веса внутри видимой маски равны
(`max−min ≤ 1e-7`), и то же при `s=1`, в `BOTH` и в `R`.

ПРИБОРНЫЙ ФАКТ, который ТЗ r16 не учитывает (измерено 2026-11-30): у 0.8B **18 из 24 слоёв — GDN**
(`linear_attention`: gated delta rule), у них НЕТ attention-логитов и нет softmax-весов вообще;
`full_attention` только 6 слоёв (`layer_types` = full на индексах 3, 7, 11, 15, 19, 23). Поэтому
«пропатчены все 24 слоя» неисполнимо по построению: патч покрывает **6/24 = 25 %** слоёв, и нуль N5
означает «равные веса в 6 full-attention слоях при неизменных 18 GDN». Это меняет чтение V6 (§7.7):
несработавший прирост моста при N5 говорит лишь о том, что он не сидит в этих 6 слоях.
Скрипт печатает покрытие и список пропатченных слоёв, а не выдумывает недостающие.

Вход: кэш целей учителя (пишет `e16s_p0_teacher.py`) — для `Δbridge_field`.
Артефакт: results/E16s/p0_uniform_probe_r1.json (E16S_P0_UNIFORM_OUT=… уводит в /tmp).

Запуск: .venv/bin/python experiments/_audit_checks/e16s_p0_uniform.py
"""
from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/_audit_checks"))

from tools.artifact_io import dump_json_atomic  # noqa: E402
import e16s_p0_student as P0S  # noqa: E402
from e16s_p0_bridge import BridgeArms, rss_now_gb  # noqa: E402
from prism.jacobian import softmax_jacobian  # noqa: E402  (одна формула на репозиторий)

OUT = Path(os.environ.get("E16S_P0_UNIFORM_OUT", str(ROOT / "results/E16s/p0_uniform_probe_r1.json")))
CACHE = Path(os.environ.get("E16S_P0_TARGETS_CACHE", "/tmp/e16s_p0_teacher_targets.pt"))
MODEL_S = Path("/data/Qwen/Qwen3.5-0.8B")
FINAL_PT = ROOT / "results/exp16_lm_head_final.pt"

V, K = 248320, 256
EXP = {"n_layers_S": 24, "rowmin": 2, "doc": 0,
       "tol_rms_rel": 1e-3, "tol_weight_spread": 1e-7,
       "anchors": "ТЗ r16 §6 G18"}

STATE = {"mode": "fact", "patched": [], "weight_spread_max": 0.0, "attn_dp_max": 0.0}


def _uniform_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    """p = softmax(qkᵗ·s + mask) штатно; в режиме uniform — p = 1/|visible| по той же маске.

    Заодно меряется `max|p_uniform − p_fact|` (attention-уровень) и разброс p_uniform внутри маски
    (гейт: max−min ≤ 1e-7) — иначе «равные веса» остались бы утверждением, а не измерением.
    """
    # GQA: у 0.8B q-голов больше, чем kv — повторяем kv ровно как `eager_attention_forward` (иначе
    # matmul падает: 8 голов против 2). `repeat_kv` берём у модели, чтобы не расходиться с ней.
    from transformers.models.qwen3_5.modeling_qwen3_5 import repeat_kv
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query, key.transpose(2, 3))
    if scaling is not None:
        scores = scores * scaling
    if attention_mask is not None:
        scores = scores + attention_mask.to(scores.dtype)
    p_fact = torch.softmax(scores.float(), dim=-1).to(query.dtype)
    if STATE["mode"] != "uniform":
        p = p_fact
    else:
        allowed = (scores > -1e30).to(torch.float64)                 # [B,H,T,T]
        pu = (allowed / allowed.sum(-1, keepdim=True).clamp_min(1.0)).to(query.dtype)
        vis = allowed.bool()                                          # разброс меряется ТОЛЬКО по маске
        hi = pu.masked_fill(~vis, float("-inf")).max(-1).values
        lo = pu.masked_fill(~vis, float("inf")).min(-1).values
        STATE["weight_spread_max"] = max(STATE["weight_spread_max"], float((hi - lo).abs().max()))
        STATE["attn_dp_max"] = max(STATE["attn_dp_max"], float((pu - p_fact).abs().max()))
        layer = int(getattr(module, "layer_idx", -1))
        if layer not in STATE["patched"]:
            STATE["patched"].append(layer)
        p = pu
    out = torch.matmul(p, value)
    return out.transpose(1, 2).contiguous(), None


def main() -> int:
    t0 = time.time()
    bad: list[str] = []
    res: dict = {"probe": "e16s_p0_uniform", "revision": "r1", "tz": "docs/dynamic/TZ_E16s.md @ r16",
                 "not_an_experiment_run": True, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "python": sys.version.split()[0], "torch": torch.__version__,
                 "threads": torch.get_num_threads(),
                 "loadavg_at_start": Path("/proc/loadavg").read_text().split()[:3]}

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register("prism_uniform", _uniform_attention)

    tok = AutoTokenizer.from_pretrained(str(MODEL_S))
    docs = P0S.load_field(tok)
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    token_set = [int(x) for x in cache["token_set"]]
    ts_idx = torch.as_tensor(token_set)
    di = EXP["doc"]
    drec = cache["docs"][di]
    ids, T = drec["ids"], int(drec["T"])
    mask = torch.ones(1, T, dtype=torch.long)
    if not torch.equal(ids, docs[di]):
        bad.append(f"ids документа {di} в кэше целей != токенизация пина")

    mS = AutoModelForCausalLM.from_pretrained(str(MODEL_S), dtype=torch.float32).eval()
    layer_types = list(mS.config.layer_types)
    full_layers = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    gdn_layers = [i for i, lt in enumerate(layer_types) if lt == "linear_attention"]
    res["model_layers"] = {"n_layers": len(layer_types), "full_attention": full_layers,
                           "linear_attention_n": len(gdn_layers), "linear_attention": gdn_layers}
    if len(full_layers) + len(gdn_layers) != len(layer_types):
        bad.append("layer_types содержит неизвестный тип слоя")

    # ЛОВУШКА (поймана и измерена 2026-11-30): при СВОЁМ имени `_attn_implementation`
    # (`prism_uniform`) `create_causal_mask` внутри `Qwen3_5Model.forward` возвращает **None** —
    # и модель считает БЕЗ причинной маски (видит будущее). Проверено: HF-`eager`, зарегистрированный
    # под своим именем, расходится с sdpa на max 10.59 (отн. 0.311); он же с ЯВНОЙ маской — на 2.53e-05
    # (отн. 8.1e-07). Поэтому маска строится здесь и передаётся словарём (модель это поддерживает:
    # `if not isinstance(causal_mask_mapping := attention_mask, dict)`).
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    mask_kwargs = {"config": mS.config, "inputs_embeds": mS.get_input_embeddings()(ids),
                   "attention_mask": mask, "past_key_values": None, "position_ids": None}
    prev_impl = str(mS.config._attn_implementation)
    mS.config._attn_implementation = "eager"          # формат маски — 4D additive, как у eager
    mask_map = {"full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs)}
    mS.config._attn_implementation = prev_impl
    res["mask"] = {"full_attention_shape": None if mask_map["full_attention"] is None
                   else list(mask_map["full_attention"].shape),
                   "full_attention_dtype": None if mask_map["full_attention"] is None
                   else str(mask_map["full_attention"].dtype),
                   "linear_attention": "None (GDN маску получает как None и так же штатно)"}
    if mask_map["full_attention"] is None:
        bad.append("маска full_attention не построена — форвард был бы без причинности")

    dW = torch.load(FINAL_PT, map_location="cpu", weights_only=False)["delta_W"]
    arms = BridgeArms(mS, dW)
    norm = mS.model.norm
    g_S = (1.0 + norm.weight.detach().float()).contiguous()
    eps_S = float(getattr(norm, "eps", 1e-6))

    default_impl = str(mS.config._attn_implementation)

    g6: dict = {}

    def run(mode: str, arm: str, s: float) -> dict:
        """mode: fact_default | fact_prism | uniform. fact_prism и uniform идут ОДНИМ кодом (различие — p)."""
        STATE.update({"mode": mode, "patched": [], "weight_spread_max": 0.0, "attn_dp_max": 0.0})
        mS.config._attn_implementation = default_impl if mode == "fact_default" else "prism_uniform"
        am = mask if mode == "fact_default" else mask_map   # свап реализации без маски теряет причинность
        if not arms.untied:
            arms.untie()
        arms.set(arm, s)
        # маска: для prism-режимов — та 4D-маска, что передаётся модели; для fact_default модель строит
        # маску сама — её эквивалентность проверяется same_code_control (dh ~1e-5), и та же маска
        # публикуется как маска P0-плеч (всем плечам одна и та же, по построению)
        g6[f"{mode}/{arm}/s={s}"] = {"ids_sha": P0S.sha256_bytes(ids),
                                     "mask_sha": P0S.sha256_bytes(mask_map["full_attention"]),
                                     "mask_kind": "4d-additive (explicit)" if mode != "fact_default"
                                     else "internal (эквивалентность по same_code_control)"}
        out = arms.fwd(ids, am)
        h = out["hidden"][EXP["n_layers_S"]]      # после финальной нормы: ниже ВСЕХ слоёв (см. шаг 2)
        vals, dmax = [], 0.0
        W_K_now = arms.lm.weight.detach()[ts_idx].float()
        for tt in range(EXP["rowmin"], T):
            J_S_p = softmax_jacobian(P0S.fused_j_s(h[0, tt], W_K_now, g_S, eps_S)["J_S"], drec["p_L"][tt])
            vals.append(float(torch.nn.functional.cosine_similarity(J_S_p, drec["J_tgt_p"][tt], dim=1).mean()))
            del J_S_p
        del W_K_now
        p_model = torch.softmax(out["logits"][0, EXP["rowmin"]:T].float(), dim=-1)
        return {"hidden": h[0, EXP["rowmin"]:T].clone(), "p_model": p_model,
                "bridge_field": math.fsum(vals) / len(vals), "bridge_rows": vals,
                "patched": list(STATE["patched"]), "weight_spread_max": STATE["weight_spread_max"],
                "attn_dp_max": STATE["attn_dp_max"]}

    meas: dict = {}
    for arm in ("BOTH", "R"):
        for s in (0.0, 1.0):
            fact = run("fact_prism", arm, s)
            fd = run("fact_default", arm, s)
            uni = run("uniform", arm, s)
            rms_f = float(fact["hidden"].pow(2).mean().sqrt())
            rms_d = float((uni["hidden"] - fact["hidden"]).pow(2).mean().sqrt())
            dpm = float((uni["p_model"] - fact["p_model"]).abs().max())
            key = f"{arm}_s{s}"
            meas[key] = {
                "rms_rel": rms_d / rms_f if rms_f else float("inf"), "rms_fact": rms_f, "rms_delta": rms_d,
                "max_abs_dp_model": dpm,
                "bridge_field_fact": fact["bridge_field"], "bridge_field_uniform": uni["bridge_field"],
                "delta_bridge_field": uni["bridge_field"] - fact["bridge_field"],
                "patched_layers": uni["patched"], "patched_count": len(uni["patched"]),
                "weight_spread_max": uni["weight_spread_max"], "attn_dp_max": uni["attn_dp_max"],
                "rows": len(fact["bridge_rows"]),
                "same_code_control": {
                    "max_abs_dh_default_vs_prism": float((fd["hidden"] - fact["hidden"]).abs().max()),
                    "d_bridge_field_default_vs_prism": fd["bridge_field"] - fact["bridge_field"]}}
            r = meas[key]
            if sorted(r["patched_layers"]) != full_layers:
                bad.append(f"G18/{key}: пропатчены {sorted(r['patched_layers'])} != full_attention {full_layers}")
            if r["weight_spread_max"] > EXP["tol_weight_spread"]:
                bad.append(f"G18/{key}: разброс весов в маске {r['weight_spread_max']:.3e} > 1e-7")
            if abs(r["same_code_control"]["max_abs_dh_default_vs_prism"]) > 1e-3:
                bad.append(f"G18/{key}: свап реализации сдвигает h на "
                           f"{r['same_code_control']['max_abs_dh_default_vs_prism']:.3e} (> 1e-3) — "
                           f"харнесс-эффект не меньше нуля")
            if r["attn_dp_max"] <= 0:
                bad.append(f"G18/{key}: attention-уровень не изменился (max|Δp_attn| = 0)")
            if r["rms_rel"] < EXP["tol_rms_rel"]:
                bad.append(f"G18/{key}: RMS|ΔH|/RMS|H| = {r['rms_rel']:.3e} < 1e-3")
            if r["max_abs_dp_model"] <= 0:
                bad.append(f"G18/{key}: max|Δp_model| = 0 по строкам поля")
            del fact, fd, uni
            print(f"[uniform] {key}: rms_rel={r['rms_rel']:.3e} dp_model={r['max_abs_dp_model']:.3e} "
                  f"Δbridge_field={r['delta_bridge_field']:+.6f} patched={r['patched_count']}", flush=True)

    res["default_attn_implementation"] = default_impl
    res["G18_uniform_patch"] = {
        "coverage": {"patched_layers": full_layers, "patched": len(full_layers),
                     "total_layers": len(layer_types), "gdn_layers": len(gdn_layers),
                     "fraction": len(full_layers) / len(layer_types)},
        "measurements": meas,
        "rows_note": f"строк поля: {meas['BOTH_s0.0']['rows']} (P0 = документ {di}); в P1 будет 460",
        "tz_conflict": "ТЗ r16 §6 G18 требует «все 24 слоя пропатчены» — на этой модели неисполнимо: 18 слоёв "
                       "GDN не имеют attention-логитов. Патч покрывает 6/24; это ограничение нуля N5, "
                       "а не провал гейта, и оно должно быть внесено в ТЗ (r17) и в §7.7 (V6).",
    }
    res["G6_mask"] = {"per_run": g6,
                      "same_ids": len({v["ids_sha"] for v in g6.values()}) == 1,
                      "same_mask": len({v["mask_sha"] for v in g6.values()}) == 1,
                      "note": "N5 патчит только веса внимания: ids и маска обязаны остаться теми же"}
    if not (res["G6_mask"]["same_ids"] and res["G6_mask"]["same_mask"]):
        bad.append("G6_mask: ids/маска различаются между плечами N5")
    res["rss_peak_gb"] = round(rss_now_gb(), 2)
    res["ru_maxrss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)
    if res["rss_peak_gb"] > 8.0:
        bad.append(f"G17/B(uniform): пик {res['rss_peak_gb']} ГБ > 8")
    arms.set("BOTH", 0.0)
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["gate"] = {"status": "PASS" if not bad else "FAIL", "bad": bad}
    dump_json_atomic(res, OUT)
    print(f"P0_UNIFORM: {res['gate']['status']} {bad}")
    print(f"  покрытие: {len(full_layers)}/{len(layer_types)} слоёв (GDN {len(gdn_layers)} не патчатся)")
    print(f"rss_peak={res['rss_peak_gb']} ГБ, elapsed={res['elapsed_s']} s, artifact={OUT}")
    print("E16S_P0_UNIFORM_DONE")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
