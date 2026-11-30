#!/usr/bin/env python3
"""E-16s P0, шаг 4: база retention на 24 запросах (G1b_ret_set, G14) + информационный retention(BOTH,s=1).

Два отрезка — ДВА процесса (ТЗ §3.4; в одном процессе пик нельзя измерить, а учитель и студент вместе
не влезают в G17):
  teacher — 24 короткие форварда 4B (bf16), пишет `p_L^q` (полный вокабуляр, последняя позиция промпта)
            в `/tmp/e16s_p0_ret24_teacher.pt`;
  student — 24 форварда 0.8B (fp32) при s=0 и s=1, считает retention по определению §4 п.7.

Определение (ТЗ §4 п.7, со всеми уточнениями): для запроса q берётся `p_L^q` учителя на ПОСЛЕДНЕЙ позиции
промпта и минимальное множество `T_q` с `Σ_{v∈T_q} p_L^q(v) ≥ 0.9`; токены сортируются по убыванию `p_L`,
при равенстве — по ВОЗРАСТАНИЮ `token_id` (stable sort по массиву, индексированному id), берётся
минимальный ПРЕФИКС; `retention(q) := Σ_{v∈T_q} p_model^q(v)`.

Гейты:
  G1b_ret_set — пин читается по явному пути, sha256 `505b7415…` и `fp=06522118bae694d5` сверены, 24 запроса,
                длины совпали с объявленными (4-11 токенов)
  G14         — `base_ret ∈ [0.6, 0.95]`
Информационно (не гейт в P0, по ТЗ §3.4): `retention(BOTH,s=1)` против полосы G13 `[0.25, 0.90]`.

Запуск: .venv/bin/python experiments/_audit_checks/e16s_p0_retention.py teacher|student
Артефакты: results/E16s/p0_retention_teacher_r1.json, results/E16s/p0_retention_student_r1.json
(E16S_P0_RET_OUT=… уводит в /tmp; E16S_P0_RET_CACHE — путь кэша учителя).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.artifact_io import dump_json_atomic  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else ""
if MODE not in ("teacher", "student"):
    print("нужен аргумент teacher|student")
    sys.exit(2)

OUT = Path(os.environ.get("E16S_P0_RET_OUT",
                          str(ROOT / f"results/E16s/p0_retention_{MODE}_r1.json")))
CACHE = Path(os.environ.get("E16S_P0_RET_CACHE", "/tmp/e16s_p0_ret24_teacher.pt"))

MODEL_L = Path("/data/Qwen/Qwen3.5-4B")
MODEL_S = Path("/data/Qwen/Qwen3.5-0.8B")
PIN = ROOT / "data/calib_pins/e16s_retention_q24.json"
FINAL_PT = ROOT / "results/exp16_lm_head_final.pt"

V = 248320
EXP = {"pin_sha": "505b741598b0ae42f772f1a47a3c2e2cc534d84cd82d34ab690da6c1919168fd",
       "pin_fp": "06522118bae694d5", "n": 24, "frac": 0.9,
       "base_ret_lo": 0.60, "base_ret_hi": 0.95,          # G14
       "g13_lo": 0.25, "g13_hi": 0.90,                    # G13 (полоса, в P0 информационно)
       "chunk_rows": 32768}


def _sha256_file(fp: Path) -> str:
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rss_now_gb() -> float:
    with open("/proc/self/statm", "r", encoding="ascii") as f:
        pages = int(f.read().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3


def load_pin() -> dict:
    """G1b_ret_set: явный путь + sha256 + fp + длины."""
    sha = hashlib.sha256(PIN.read_bytes()).hexdigest()
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    assert sha == EXP["pin_sha"], f"пин retention: sha256={sha} != {EXP['pin_sha']}"
    assert pin["fp"] == EXP["pin_fp"], f"пин retention: fp={pin['fp']} != {EXP['pin_fp']}"
    assert pin["n"] == EXP["n"] == len(pin["texts"]) == len(pin["token_lengths"])
    assert pin["measured_at"] == "last prompt token"
    return {"pin": pin, "sha": sha}


def retention_values(p_L_full: torch.Tensor, p_model_full: torch.Tensor, frac: float) -> dict:
    """T_q — минимальный префикс по убыванию p_L (ничьи — по возрастанию token_id) с массой ≥ frac."""
    assert p_L_full.numel() == V and p_model_full.numel() == V
    p = p_L_full.double()
    order = torch.argsort(p, descending=True, stable=True)      # stable: ничьи остаются в порядке id
    cum = torch.cumsum(p[order], 0)
    hit = (cum >= frac).nonzero()
    if hit.numel() == 0:
        raise AssertionError(f"масса p_L не достигла {frac}: сумма={float(cum[-1]):.9f}")
    k = int(hit[0]) + 1
    T_q = order[:k]
    mass = float(p_model_full.double()[T_q].sum())
    return {"k": k, "retention": mass, "teacher_mass": float(cum[k - 1]),
            "T_q_head": [int(x) for x in T_q[:5]], "T_q_is_prefix": bool(
                torch.equal(T_q, order[:k]))}


def main() -> int:
    t0 = time.time()
    bad: list[str] = []
    res: dict = {"probe": f"e16s_p0_retention_{MODE}", "revision": "r1", "mode": MODE,
                 "tz": "docs/dynamic/TZ_E16s.md @ r16", "not_an_experiment_run": True,
                 "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": sys.version.split()[0],
                 "torch": torch.__version__, "threads": torch.get_num_threads(),
                 "loadavg_at_start": Path("/proc/loadavg").read_text().split()[:3]}

    got = load_pin()
    pin = got["pin"]
    res["G1b_ret_set"] = {"pin_sha256": got["sha"], "fp": pin["fp"], "n": pin["n"],
                          "declared_lengths": pin["token_lengths"], "measured_at": pin["measured_at"]}
    print(f"[{MODE}] G1b_ret_set: пин ок, n=24, длины {min(pin['token_lengths'])}-{max(pin['token_lengths'])}",
          flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if MODE == "teacher":
        tok = AutoTokenizer.from_pretrained(str(MODEL_L))
        ids_list = [tok(t, return_tensors="pt").input_ids for t in pin["texts"]]
        lens = [int(x.shape[1]) for x in ids_list]
        res["token_lengths_measured"] = lens
        if lens != pin["token_lengths"]:
            bad.append(f"длины токенизации {lens} != объявленных {pin['token_lengths']}")
        mL = AutoModelForCausalLM.from_pretrained(str(MODEL_L), dtype=torch.bfloat16).eval()
        res["teacher_object"] = {"n_layers": int(mL.config.num_hidden_layers),
                                 "rss_after_load_gb": round(rss_now_gb(), 2)}
        p_L: list[torch.Tensor] = []
        per_q = []
        for qi, ids in enumerate(ids_list):
            t = time.time()
            with torch.no_grad():
                logits = mL(input_ids=ids, attention_mask=torch.ones(1, int(ids.shape[1]), dtype=torch.long),
                            use_cache=False).logits[0, -1]
            p = torch.softmax(logits.float(), dim=-1)
            assert p.numel() == V and float(p.sum()) > 0.999 and float(p.sum()) < 1.001
            p_L.append(p)
            per_q.append({"q": qi, "T": int(ids.shape[1]), "forward_s": round(time.time() - t, 1),
                          "p_max": float(p.max()), "n_tokens_99": int(
                              (torch.cumsum(torch.sort(p, descending=True).values.double(), 0) < 0.99).sum()) + 1})
            print(f"[teacher] q{qi} T={int(ids.shape[1])} {round(time.time() - t, 1)}s", flush=True)
        torch.save({"meta": {"pin_sha": got["sha"], "fp": pin["fp"], "measured_at": pin["measured_at"],
                             "source": "e16s_p0_retention.py teacher r1"},
                    "texts": pin["texts"], "token_lengths": lens,
                    "p_L_full": torch.stack(p_L)}, CACHE)
        res["per_query"] = per_q
        # r2 MINOR-1: провенанс кэша (тот же класс, что r1 MAJOR-1) — sha256 файла
        res["cache"] = {"path": str(CACHE), "size_mb": round(CACHE.stat().st_size / 1024 ** 2, 1),
                        "sha256": _sha256_file(CACHE)}
        res["rss_peak_gb"] = round(rss_now_gb(), 2)
        res["ru_maxrss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)
        if res["rss_peak_gb"] > 14.0:
            bad.append(f"G17/A(ret): пик {res['rss_peak_gb']} ГБ > 14")
    else:
        cache = torch.load(CACHE, map_location="cpu", weights_only=False)
        if cache["meta"]["pin_sha"] != got["sha"] or cache["meta"]["fp"] != EXP["pin_fp"]:
            bad.append("кэш учителя не от того же пина retention")
        # r2 MINOR-1: сверка sha256 кэша с артефактом учителя (fail-closed)
        _tc_path = ROOT / "results/E16s/p0_retention_teacher_r1.json"
        _tca = json.loads(_tc_path.read_text(encoding="utf-8")) if _tc_path.exists() else None
        _cache_sha = _sha256_file(CACHE)
        res["cache"] = {"path": str(CACHE), "size_mb": round(CACHE.stat().st_size / 1024 ** 2, 1),
                        "sha256": _cache_sha,
                        "sha256_matches_teacher": bool(
                            _tca and _tca.get("cache", {}).get("sha256") == _cache_sha)}
        if not res["cache"]["sha256_matches_teacher"]:
            bad.append("кэш p_L: sha256 не совпадает с артефактом учителя (или артефакт отсутствует)")
        p_L_all = cache["p_L_full"]
        if list(p_L_all.shape) != [EXP["n"], V]:
            bad.append(f"p_L в кэше {list(p_L_all.shape)} != [24,{V}]")
        tok = AutoTokenizer.from_pretrained(str(MODEL_S))
        ids_list = [tok(t, return_tensors="pt").input_ids for t in pin["texts"]]
        lens = [int(x.shape[1]) for x in ids_list]
        res["token_lengths_measured"] = lens
        if lens != pin["token_lengths"]:
            bad.append(f"длины токенизации {lens} != объявленных {pin['token_lengths']}")

        mS = AutoModelForCausalLM.from_pretrained(str(MODEL_S), dtype=torch.float32).eval()
        lm = mS.lm_head
        emb = mS.get_input_embeddings()
        tied = lm.weight.data_ptr() == emb.weight.data_ptr()
        res["student_object"] = {"n_layers": int(mS.config.num_hidden_layers), "tied": tied,
                                 "rss_after_load_gb": round(rss_now_gb(), 2)}
        if not tied:
            bad.append("у 0.8B не tie lm_head/embed — конфигурация BOTH не воспроизводится")
        base = lm.weight.detach().to(torch.bfloat16).clone().contiguous()   # 0.51 ГБ, upcast точен
        dW = torch.load(FINAL_PT, map_location="cpu", weights_only=False)["delta_W"]   # fp16, 0.47 ГБ

        def set_dose(s: float) -> None:
            """BOTH при сохранённом tie = правка одной таблицы (она же embed_tokens)."""
            with torch.no_grad():
                for lo in range(0, V, EXP["chunk_rows"]):
                    hi = min(lo + EXP["chunk_rows"], V)
                    lm.weight[lo:hi].copy_(base[lo:hi].float())
                    if s:
                        lm.weight[lo:hi].add_(dW[lo:hi].float(), alpha=s)

        out: dict[str, list] = {}
        for s in (0.0, 1.0):
            rows = []
            set_dose(s)                      # один раз на дозу, не на запрос (иначе 48 копий таблицы)
            for qi, ids in enumerate(ids_list):
                with torch.no_grad():
                    logits = mS(input_ids=ids,
                                attention_mask=torch.ones(1, int(ids.shape[1]), dtype=torch.long),
                                use_cache=False).logits[0, -1]
                p_m = torch.softmax(logits.float(), dim=-1)
                r = retention_values(p_L_all[qi], p_m, EXP["frac"])
                rows.append({"q": qi, "T": int(ids.shape[1]), **r})
                del logits, p_m
            out[f"s={s}"] = rows
        set_dose(0.0)

        base_vals = [r["retention"] for r in out["s=0.0"]]
        s1_vals = [r["retention"] for r in out["s=1.0"]]
        base_ret = math.fsum(base_vals) / len(base_vals)
        ret_s1 = math.fsum(s1_vals) / len(s1_vals)
        paired = [b - a for a, b in zip(base_vals, s1_vals)]
        res["retention"] = {
            "per_query": out, "base_ret": base_ret, "base_median": statistics.median(base_vals),
            "base_sd": statistics.stdev(base_vals),
            "retention_s1": ret_s1, "delta_ret": base_ret - ret_s1,
            "paired_sd_delta": statistics.stdev(paired),
            "k_range": [min(r["k"] for r in out["s=0.0"]), max(r["k"] for r in out["s=0.0"])],
            "k_range_s1": [min(r["k"] for r in out["s=1.0"]), max(r["k"] for r in out["s=1.0"])]}
        res["G14_base_ret"] = {"base_ret": base_ret, "band": [EXP["base_ret_lo"], EXP["base_ret_hi"]]}
        if not (EXP["base_ret_lo"] <= base_ret <= EXP["base_ret_hi"]):
            bad.append(f"G14: base_ret={base_ret:.6f} вне [{EXP['base_ret_lo']}, {EXP['base_ret_hi']}]")
        res["G13_band_informational"] = {"delta_ret": base_ret - ret_s1,
                                        "band": [EXP["g13_lo"], EXP["g13_hi"]],
                                        "in_band": EXP["g13_lo"] <= (base_ret - ret_s1) <= EXP["g13_hi"],
                                        "note": "в P0 — информационно (§3.4); полоса G13 судит N4-монотонность "
                                                "по сетке доз в P1"}
        res["rss_peak_gb"] = round(rss_now_gb(), 2)
        res["ru_maxrss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)
        if res["rss_peak_gb"] > 8.0:
            bad.append(f"G17/B(ret): пик {res['rss_peak_gb']} ГБ > 8")

    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["gate"] = {"status": "PASS" if not bad else "FAIL", "bad": bad}
    dump_json_atomic(res, OUT)
    print(f"P0_RETENTION[{MODE}]: {res['gate']['status']} {bad}")
    if MODE == "student":
        print(f"  base_ret={res['retention']['base_ret']:.6f} (медиана {res['retention']['base_median']:.6f}, "
              f"sd {res['retention']['base_sd']:.4f}, k {res['retention']['k_range']})")
        print(f"  retention(s=1)={res['retention']['retention_s1']:.6f} Δ={res['retention']['delta_ret']:.6f} "
              f"(полоса G13 {EXP['g13_lo']}-{EXP['g13_hi']}: "
              f"{res['G13_band_informational']['in_band']})")
    else:
        print(f"  кэш p_L: {res['cache']}")
    print(f"rss_peak={res['rss_peak_gb']} ГБ, elapsed={res['elapsed_s']} s, artifact={OUT}")
    print(f"E16S_P0_RETENTION_{MODE.upper()}_DONE")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
