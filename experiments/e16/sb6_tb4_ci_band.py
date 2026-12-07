#!/usr/bin/env python3
"""TB4 (TZ_E16S_SB6 §8): полоса разрешения cluster-CI как функция n_docs.

Ничего не оценивает заново: берёт НАКОПЛЕННОЕ r6-чекпойнтом (kl_pos, doc_pos) и гоняет по
подмножествам первых k доков ТОТ ЖЕ `boot_ci_cluster`, которым машина выдаёт вердикты. Полоса
обязана мерить именно механизм вердикта, а не его пересказ.

Почему это вообще нужно (замер 07.12): MDE80=0.40 nat не воспроизводится ни по одному логу, а
cluster-CI при k≤4 вырожден — число различных статистик бутстрапа C(2k−1,k) = 10 при k=3, т.е.
2.5%-квантиль непредставим. Значит «значимо/не значимо» на 3–4 докуках — не вывод.

Правило решения зафиксировано в TZ §8 ДО данных: in-network-вердикт возможен только при
MDE80(k) < 0.5·ожидаемого эффекта и k ≥ 8.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sb6_track import Trackio, provenance, write_artifact  # noqa: E402

REV = "r1"
RUN_NAME = "exp117_sb6_tb4_ci_band_" + REV
K_GRID = (3, 4, 8, 12, 16, 24, 32, 48, 64)
Z95, Z80 = 1.96, 0.84
MIN_K_RULE = 8            # TZ §8: ниже этого CI не представляет квантиль
TARGETS = {"D_chord": 0.039, "oracle": 0.20}


def se_from_ci(lo: float, hi: float) -> float:
    return max(hi - lo, 0.0) / (2 * Z95)


def mde80(se: float) -> float:
    """Минимальный обнаруживаемый эффект при 80% мощности для двустороннего теста."""
    return (Z95 + Z80) * se


def min_k_for_effect(curve: list[dict], effect: float, factor: float = 0.5) -> int | None:
    """Наименьшее k из кривой, где MDE80 < factor·effect и k ≥ MIN_K_RULE; None — не достигнута.

    Отдельная чистая функция затем, чтобы правило решения было проверяемо тестом, а не «на глаз
    по таблице»: смена фактора или порога k должна быть видна как правка кода, а не как интерпретация.
    """
    ok = [c["k"] for c in curve
          if c["k"] >= MIN_K_RULE and c["mde80"] is not None and c["mde80"] < factor * effect]
    return min(ok) if ok else None


def band_for_pair(sb, base_kl, other_kl, doc_pos, ks, nboot):
    """Полоса по первым k докукам. doc_pos — длины документов; режем РОВНО по границам доков
    (иначе кластер «недокумента» тихо изменит оценку в сторону занижения дисперсии)."""
    rows = []
    off = 0
    ends = []
    for d in doc_pos:
        off += int(d)
        ends.append(off)
    for k in ks:
        if k > len(ends):
            break
        lo, hi, est, k_used = sb.boot_ci_cluster(base_kl[:ends[k - 1]],
                                                 other_kl[:ends[k - 1]],
                                                 doc_pos[:k], nboot=nboot)
        se = se_from_ci(lo, hi)
        rows.append({"k": k, "k_used": k_used, "n_pos": ends[k - 1],
                     "est": round(est, 6), "ci": [round(lo, 6), round(hi, 6)],
                     "zero_inside": bool(lo <= 0 <= hi),
                     "width": round(hi - lo, 6), "se": round(se, 6),
                     "mde80": round(mde80(se), 6),
                     "boot_support": comb(2 * k - 1, k),
                     "quantile_representable": bool(comb(2 * k - 1, k) >= 40)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, required=True, help="скоуп прогона r6, чей чекпойнт читать")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--n-pos-cap", type=int, default=10 ** 9)
    args = ap.parse_args()

    os.environ.setdefault("SB5_DEV", "cpu")
    import e16s_sb5 as SB                      # после выставления DEV: импорт дорогой, но чистый

    prov = provenance(os.path.abspath(__file__))
    prov["data_machine"] = {"machine": "e16s_sb5", "revision": SB.REV,
                            "script": "experiments/e16/e16s_sb5.py",
                            "script_sha": SB.script_sha()}
    s_hash, sc = SB.scope_hash(args.n_docs, args.n_pos_cap)
    ck = SB.ckpt_load(s_hash)
    assert ck, f"чекпойнта r6 для n_docs={args.n_docs} нет (scope {s_hash}) — сначала прогон"
    acc = ck["acc"]
    done = list(ck.get("done") or [])
    tk = Trackio(RUN_NAME, {"device": "cpu", "model": str(SB.MODEL), "revision": REV,
                            "n_docs_source": args.n_docs, "nboot": args.nboot,
                            "data_script_sha": SB.script_sha(), **prov})
    try:
        tk.stage("load_ckpt")
        ks = [k for k in K_GRID if k <= len(done)]
        assert len(done) >= 8, f"доков всего {len(done)} — при k<8 CI не представляет квантиль (TZ §8)"
        out = {"inputs": {"scope_hash": s_hash, "n_docs_done": len(done), "ks": ks,
                          "arms": sorted(acc), "layers": sorted((acc.get("base") or {}).keys(), key=int),
                          "boot_ci_cluster_sha": SB.script_sha(),
                          "rule": {"min_k": MIN_K_RULE, "factor": 0.5, "targets": TARGETS}}}
        curves = {}
        for l in out["inputs"]["layers"]:
            base = acc["base"][l]
            for arm in ("chord", "oracle", "null_rand", "null_wrong"):
                if arm not in acc or l not in acc[arm]:
                    continue
                tk.stage(f"band_{l}_{arm}")
                rows = band_for_pair(SB, base["kl_pos"], acc[arm][l]["kl_pos"], base["doc_pos"],
                                     ks, args.nboot)
                curves[f"{l}|{arm}"] = rows
        out["curves"] = curves
        tk.stage("decide")
        decisions = {}
        for name, rows in curves.items():
            arm = name.split("|")[1]
            eff = TARGETS.get(arm, TARGETS["D_chord"])
            kmin = min_k_for_effect(rows, eff)
            first_zero_out = next((r["k"] for r in rows if not r["zero_inside"]), None)
            decisions[name] = {"expected_effect_nat": eff,
                               "min_k_for_verdict": kmin,
                               "possible_at_measured_scope": bool(kmin is not None and kmin <= max(ks)),
                               "first_k_with_ci_excluding_zero": first_zero_out,
                               "note": ("вердикт невозможен на измеренном диапазоне"
                                        if kmin is None or kmin > max(ks) else
                                        f"вердикт возможен с k={kmin}")}
        out["decisions"] = decisions
        # контроль кривой: oracle (0.20–0.47 nat) обязан ловиться там, где ловился в реальности,
        # иначе полоса построена не на том канале и TB4 провален (TZ §8).
        oracle_hits = {n: d["first_k_with_ci_excluding_zero"] for n, d in decisions.items()
                       if n.endswith("oracle")}
        out["control"] = {"oracle_first_zero_out": oracle_hits,
                          "ok": any(v is not None for v in oracle_hits.values())}
        tk.stage("artifact")
        art = write_artifact({"result": out}, "results/E16s/%s.json" % RUN_NAME, meta=prov)
        print("TB4_BAND " + json.dumps({"decisions": decisions, "control": out["control"]},
                                       sort_keys=True)[:4000])
        print("TB4_ARTIFACT %s" % art)
        tk.finish({"ok": bool(out["control"]["ok"]), "artifact": art})
        print("TB4_DONE ok=%s k_max=%d" % (out["control"]["ok"], max(ks)))
        return 0
    except Exception:
        tk.finish(status="crash")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
