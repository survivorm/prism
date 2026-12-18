#!/usr/bin/env python3
"""E-16s P0, шаг 3 (мост, отрезок B): G9 / G1_pin / G17(B) на ОТДЕЛЬНОМ процессе.

Почему отдельный процесс: в r1 шага 2 студент считался в том же интерпретаторе, где жил 4B-учитель, и
«пик B = 12.5 ГБ» мерил не студента, а не возвращённую арену аллокатора (RSS после освобождения учителя
= 4.85 ГБ). ТЗ §3.4 и так требует фазы отдельными прогонами; здесь это становится ещё и условием
корректности G17.

Гейты (ТЗ r16 §6):
  G9_teacher      — `bridge_point4(s=0)` = 0.5999650210142136 ± 1e-3 (опубликованная база, E-16)
  G1_pin(bridge)  — `bridge_point4(s=1)` = 0.9139889180660248 ± 1e-3 (конец опубликованной кривой)
  G17_memory(B)   — измеренный пик RSS отрезка «студент + реплей» < 8 ГБ
  G2b (tripwire)  — при ΔW=0 форвард битово равен базе ДО un-tie (lean-книг учёта не сломала семантику)

LEAN-КНИГА УЧЁТА (в отличие от `P0S.Arms`, у которого две fp32-копии таблицы: base_W + base_E):
базовая таблица хранится ОДНОЙ копией в bf16 (0.51 ГБ вместо 1.02) — чекпойнт bf16, поэтому
`base_bf16.float()` побитово равен исходным fp32-значениям (assert в конструкторе, не допущение);
восстановление идёт чанками по 32768 строк, чтобы не материализовать fp32-копию целиком.

Вход: кэш целей учителя `/tmp/e16s_p0_teacher_targets.pt` (пишет `e16s_p0_teacher.py`, E16S_P0_TARGETS_CACHE).
Артефакт: results/E16s/p0_bridge_probe_r1.json (E16S_P0_BRIDGE_OUT=… уводит в /tmp).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/_audit_checks"))

from tools.artifact_io import dump_json_atomic  # noqa: E402
from prism.model.jacobian import softmax_jacobian  # noqa: E402  (одна формула на репозиторий)
import e16s_p0_student as P0S  # noqa: E402  (fused_j_norm / load_field / sha256_bytes)

OUT = Path(os.environ.get("E16S_P0_BRIDGE_OUT", str(ROOT / "results/E16s/p0_bridge_probe_r1.json")))
CACHE = Path(os.environ.get("E16S_P0_TARGETS_CACHE", "/tmp/e16s_p0_teacher_targets.pt"))

MODEL_S = Path("/data/Qwen/Qwen3.5-0.8B")
FINAL_PT = ROOT / "results/exp16_lm_head_final.pt"
SNAPS_PT = ROOT / "results/exp16_deltas/exp16_dW_snapshots.pt"

V, D_S, K = 248320, 1024, 256
EXP = {"n_layers_S": 24, "rowmin": 2,
       "anchor_base": 0.5999650210142136, "anchor_final": 0.9139889180660248,
       "tol_anchor": 1e-3, "g17_b_gb": 8.0, "chunk_rows": 32768}


def rss_now_gb() -> float:
    with open("/proc/self/statm", "r", encoding="ascii") as f:
        pages = int(f.read().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3


class BridgeArms:
    """BOTH / R / E на одном объекте модели; база — ОДНА копия в bf16 (см. шапку)."""

    def __init__(self, model, delta_w: torch.Tensor):
        self.model = model
        self.lm = model.lm_head
        self.emb = model.get_input_embeddings()
        self.dW = delta_w
        self.base = self.lm.weight.detach().to(torch.bfloat16).clone().contiguous()
        # точность базы проверяется ЧАНКАМИ: `self.base.float()` целиком дал бы fp32-копию (1.02 ГБ)
        # и поднял пик отрезка B до 7.82 ГБ при гейте 8.0 (замер r1) — плата за самопроверку, не за работу.
        for lo in range(0, V, EXP["chunk_rows"]):
            hi = min(lo + EXP["chunk_rows"], V)
            assert torch.equal(self.base[lo:hi].float(), self.lm.weight.detach()[lo:hi]), \
                "bf16-база не восстанавливает fp32-значения: чекпойнт не bf16, lean-схема недопустима"
        self.untied = False
        self.arm, self.s = None, 0.0

    def untie(self) -> dict:
        ptr_before = self.lm.weight.data_ptr()
        self.lm.weight = torch.nn.Parameter(self.lm.weight.detach().clone())
        self.untied = True
        return {"lm_ptr_before": ptr_before, "lm_ptr_after": self.lm.weight.data_ptr(),
                "embed_ptr": self.emb.weight.data_ptr(),
                "value_preserved": self._base_exact()}

    def _base_exact(self) -> bool:
        """bf16-база == текущая таблица эмбеддинга (она не правится в untie) — чанками, без fp32-копии."""
        for lo in range(0, V, EXP["chunk_rows"]):
            hi = min(lo + EXP["chunk_rows"], V)
            if not torch.equal(self.base[lo:hi].float(), self.emb.weight.detach()[lo:hi]):
                return False
        return True

    def set(self, arm: str, s: float) -> None:
        assert self.untied, "set() до untie(): BOTH/E смешали бы каналы через tie"
        assert arm in ("BOTH", "R", "E")
        c_lm = s if arm in ("BOTH", "R") else 0.0
        c_emb = s if arm in ("BOTH", "E") else 0.0
        with torch.no_grad():
            for lo in range(0, V, EXP["chunk_rows"]):     # чанками: fp32-копии целиком не материализуются
                hi = min(lo + EXP["chunk_rows"], V)
                seg = self.base[lo:hi].float()
                self.lm.weight[lo:hi].copy_(seg)
                self.emb.weight[lo:hi].copy_(seg)
                d = self.dW[lo:hi].float()                # ΔW хранится fp16 (как в .pt) — upcast точен
                if c_lm:
                    self.lm.weight[lo:hi].add_(d, alpha=c_lm)
                if c_emb:
                    self.emb.weight[lo:hi].add_(d, alpha=c_emb)
        self.arm, self.s = arm, s

    def fwd(self, ids: torch.Tensor, mask: torch.Tensor) -> dict:
        with torch.no_grad():
            o = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        return {"logits": o.logits, "hidden": o.hidden_states}


def main() -> int:
    t_all = time.time()
    bad: list[str] = []
    peaks: list[float] = []
    res: dict = {"probe": "e16s_p0_bridge", "revision": "r1", "tz": "docs/dynamic/TZ_E16s.md @ r16",
                 "not_an_experiment_run": True, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "python": sys.version.split()[0], "torch": torch.__version__,
                 "threads": torch.get_num_threads(),
                 "loadavg_at_start": Path("/proc/loadavg").read_text().split()[:3]}

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_S))
    docs = P0S.load_field(tok)
    cache_sha = P0S.sha256_file(CACHE)
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    teacher_art = ROOT / "results/E16s/p0_teacher_probe_r1.json"
    res["targets_cache"] = {"path": str(CACHE), "sha256": cache_sha, "meta": cache["meta"],
                            "docs": sorted(int(k) for k in cache["docs"])}
    if teacher_art.exists():
        want = json.loads(teacher_art.read_text(encoding="utf-8")).get("targets_cache", {}).get("sha256")
        res["targets_cache"]["sha256_matches_teacher_artifact"] = (want == cache_sha)
        res["targets_cache"]["sha256_in_teacher_artifact"] = want
        if want != cache_sha:
            bad.append(f"кэш целей sha256={cache_sha} != артефакта учителя {want}: числа G9/G1 не привязаны")
    else:
        res["targets_cache"]["sha256_matches_teacher_artifact"] = None
        bad.append("артефакт учителя не найден — провенанс кэша целей не проверить (fail-closed)")
    if cache["meta"]["l_L"] != 31 or cache["meta"]["l_S"] != EXP["n_layers_S"] - 1:
        bad.append(f"кэш целей не от пары 31_{EXP['n_layers_S']}: {cache['meta']}")
    token_set = [int(x) for x in cache["token_set"]]
    if token_set != [int(x) for x in torch.load(SNAPS_PT, map_location="cpu",
                                                weights_only=False)["token_set"]]:
        bad.append("token_set в кэше целей != пин exp16_dW_snapshots.pt")
    ts_idx = torch.as_tensor(token_set)
    for di, drec in cache["docs"].items():
        if not torch.equal(drec["ids"], docs[int(di)]):
            bad.append(f"ids документа {di} в кэше целей != токенизация пина")

    dW = torch.load(FINAL_PT, map_location="cpu", weights_only=False)["delta_W"]
    assert list(dW.shape) == [V, D_S]
    # ΔW в .pt — float16. Держим его в исходном dtype (0.47 ГБ против 1.02 после .float()) и поднимаем
    # чанками при применении: upcast fp16→fp32 точен, доза d* считается по fp64-норме (§0.1) отдельно.
    res["objects"] = {"delta_W_shape": list(dW.shape), "delta_W_dtype": str(dW.dtype),
                      "delta_W_gb": round(dW.numel() * dW.element_size() / 1024 ** 3, 3),
                      "token_set_n": len(token_set)}

    # ---------------------------------------------------------------- студент
    t = time.time()
    mS = AutoModelForCausalLM.from_pretrained(str(MODEL_S), dtype=torch.float32).eval()
    norm = mS.model.norm
    g_S = (1.0 + norm.weight.detach().float()).contiguous()
    eps_S = float(getattr(norm, "eps", 1e-6))
    arms = BridgeArms(mS, dW)
    res["student_object"] = {"n_layers": int(mS.config.num_hidden_layers),
                             "load_s": round(time.time() - t, 1), "rss_gb": round(rss_now_gb(), 2),
                             "norm_class": type(norm).__name__, "eps": eps_S}
    peaks.append(rss_now_gb())

    # база ДО un-tie: к ней применяется G2b-tripwire
    ids0 = docs[0]
    out_base = arms.fwd(ids0, torch.ones(1, int(ids0.shape[1]), dtype=torch.long))
    res["untie"] = arms.untie()
    arms.set("BOTH", 0.0)
    out_tie = arms.fwd(ids0, torch.ones(1, int(ids0.shape[1]), dtype=torch.long))
    g2b = {"bitwise_logits": bool(torch.equal(out_base["logits"], out_tie["logits"])),
           "bitwise_hidden": all(torch.equal(a, b) for a, b in zip(out_base["hidden"], out_tie["hidden"]))}
    g2b["ok"] = g2b["bitwise_logits"] and g2b["bitwise_hidden"]
    if not (g2b["ok"] and res["untie"]["value_preserved"]):
        bad.append(f"G2b-tripwire: {g2b} / untie={res['untie']}")
    res["G2b_tripwire"] = g2b
    del out_base, out_tie

    # ---------------------------------------------------------------- мост
    mask_prov = {}
    nd = len(cache["docs"])
    per_doc: dict[str, list] = {"s=0.0": [], "s=1.0": []}
    field_rows: list[dict] = []
    for di in range(nd):
        drec = cache["docs"].pop(di)          # цели документа освобождаются сразу после использования
        ids, T = drec["ids"], int(drec["T"])
        mask = torch.ones(1, T, dtype=torch.long)
        # per-arm sha (r2 MINOR-2): два плеча s=0/s=1 обязаны иметь ОДИНИ ids/mask —
        # измеряемо как равенство sha по плечам внутри документа (не тривиальная
        # «различны по документам»)
        arms_prov: dict[str, dict] = {}
        for s in (0.0, 1.0):
            arms_prov[f"s={s}"] = {"ids_sha": P0S.sha256_bytes(ids), "mask_sha": P0S.sha256_bytes(mask)}
            arms.set("BOTH", s)
            out = arms.fwd(ids, mask)
            h = out["hidden"][EXP["n_layers_S"]]       # после финальной нормы (см. шапку шага 2)
            # §3.3: [D,D] не материализуется — fused сразу даёт W[K]·J_norm = [K,D]
            J_S_ed = P0S.fused_j_s(h[0, T - 1], arms.lm.weight.detach()[ts_idx].float(), g_S, eps_S)["J_S"]
            J_S_p = softmax_jacobian(J_S_ed, drec["p_L"][T - 1])
            cos = torch.nn.functional.cosine_similarity(J_S_p, drec["J_tgt_p"][T - 1], dim=1)
            per_doc[f"s={s}"].append({"doc": di, "T": T, "bridge": float(cos.mean()),
                                      "cos_min": float(cos.min()), "cos_max": float(cos.max())})
            del J_S_ed, J_S_p, cos
            if s == 0.0:                                    # то же поле, тот же форвард
                vals = []
                W_K_now = arms.lm.weight.detach()[ts_idx].float()
                for tt in range(EXP["rowmin"], T):
                    Jp = softmax_jacobian(P0S.fused_j_s(h[0, tt], W_K_now, g_S, eps_S)["J_S"],
                                          drec["p_L"][tt])
                    vals.append(float(torch.nn.functional.cosine_similarity(
                        Jp, drec["J_tgt_p"][tt], dim=1).mean()))
                    del Jp
                del W_K_now
                field_rows.append({"doc": di, "T": T, "n": len(vals),
                                   "bridge_field": math.fsum(vals) / len(vals), "last": vals[-1],
                                   "exlast": math.fsum(vals[:-1]) / (len(vals) - 1),
                                   "min": min(vals), "max": max(vals)})
            del out, h
        mask_prov[int(di)] = arms_prov
        del drec
        peaks.append(rss_now_gb())
    bridge = {f"bridge_point4_s{s}": math.fsum(r["bridge"] for r in per_doc[f"s={s}"]) / len(per_doc[f"s={s}"])
              for s in (0.0, 1.0)}
    res["bridge_point4"] = {"per_doc": per_doc, **bridge,
                            "note": "bridge = mean_K cos(J_S_ed_p, J_tgt_p); point4 = невзвешенное среднее "
                                    "по документам, последняя позиция — как в опубликованном battery()"}

    d_base = bridge["bridge_point4_s0.0"] - EXP["anchor_base"]
    d_fin = bridge["bridge_point4_s1.0"] - EXP["anchor_final"]
    res["G9_teacher"] = {"bridge_point4": bridge["bridge_point4_s0.0"], "anchor": EXP["anchor_base"],
                         "delta": d_base, "tol": EXP["tol_anchor"],
                         "budget_used": abs(d_base) / EXP["tol_anchor"]}
    res["G1_pin_bridge"] = {"bridge_point4_s1": bridge["bridge_point4_s1.0"], "anchor": EXP["anchor_final"],
                            "delta": d_fin, "tol": EXP["tol_anchor"],
                            "budget_used": abs(d_fin) / EXP["tol_anchor"]}
    if abs(d_base) > EXP["tol_anchor"]:
        bad.append(f"G9: {bridge['bridge_point4_s0.0']:.9f} vs {EXP['anchor_base']:.9f} Δ={d_base:+.3e}")
    if abs(d_fin) > EXP["tol_anchor"]:
        bad.append(f"G1: {bridge['bridge_point4_s1.0']:.9f} vs {EXP['anchor_final']:.9f} Δ={d_fin:+.3e}")

    # поле s=0 посчитано внутри документного цикла выше (тот же форвард, что мост s=0)
    res["bridge_field_s0_informational"] = {
        "per_doc": field_rows,
        "mean_over_docs": math.fsum(r["bridge_field"] for r in field_rows) / len(field_rows),
        "exlast_mean": math.fsum(r["exlast"] for r in field_rows) / len(field_rows),
        "mean_over_docs_point": bridge["bridge_point4_s0.0"]}
    peaks.append(rss_now_gb())

    res["G6_mask"] = {"per_doc": mask_prov,
                      "n_arms_doses": 2,
                      "same_ids_across_arms": all(
                          len({a["ids_sha"] for a in v.values()}) == 1 for v in mask_prov.values()),
                      "same_mask_across_arms": all(
                          len({a["mask_sha"] for a in v.values()}) == 1 for v in mask_prov.values()),
                      "note": "G9/G1 идут в двух плечах (s=0,1): ids и маска обязаны быть одни и те же; "
                              "полная форма G6 (все плечи × дозы × N5) — в P1"}
    if not res["G6_mask"]["same_ids_across_arms"] or not res["G6_mask"]["same_mask_across_arms"]:
        bad.append("G6_mask: ids/mask различаются по плечам s=0/s=1")
    res["G17_memory_B"] = {"peak_gb": round(max(peaks), 2), "gate_gb": EXP["g17_b_gb"],
                           "samples": [round(p, 2) for p in peaks],
                           "is_true_peak": False,
                           "measure": "/proc/self/statm после крупных этапов (ru_maxrss — high-water mark "
                                      "процесса, здесь он тоже печатается)",
                           "ru_maxrss_gb": round(P0S.rss_gb(), 2)}
    if max(peaks) > EXP["g17_b_gb"]:
        bad.append(f"G17/B: пик {max(peaks):.2f} ГБ > {EXP['g17_b_gb']}")

    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    res["elapsed_s"] = round(time.time() - t_all, 1)
    res["gate"] = {"status": "PASS" if not bad else "FAIL", "bad": bad}
    dump_json_atomic(res, OUT)
    print(f"P0_BRIDGE: {res['gate']['status']} {bad}")
    print(f"  G9 base={res['G9_teacher']['bridge_point4']:.12f} anchor={EXP['anchor_base']:.12f} "
          f"Δ={d_base:+.3e} (бюджет {res['G9_teacher']['budget_used']:.0%})")
    print(f"  G1 final={res['G1_pin_bridge']['bridge_point4_s1']:.12f} anchor={EXP['anchor_final']:.12f} "
          f"Δ={d_fin:+.3e} (бюджет {res['G1_pin_bridge']['budget_used']:.0%})")
    print(f"  G17/B peak={res['G17_memory_B']['peak_gb']} ГБ (гейт {EXP['g17_b_gb']})")
    print(f"  bridge_field(s=0)={res['bridge_field_s0_informational']['mean_over_docs']:.6f} "
          f"exlast={res['bridge_field_s0_informational']['exlast_mean']:.6f} "
          f"point={bridge['bridge_point4_s0.0']:.6f}")
    print(f"  G2b tripwire bitwise={g2b['ok']}, untie value_preserved={res['untie']['value_preserved']}")
    print(f"elapsed={res['elapsed_s']} s, artifact={OUT}")
    print("E16S_P0_BRIDGE_DONE")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
