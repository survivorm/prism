#!/usr/bin/env python3
"""TB5 (спека docs/dynamic/SB6_TB5_SPEC.md): атрибуция ущерба по глубине + что мерить НЕЛЬЗЯ.

Единица наблюдения — докука; оценщик — ratio-of-totals по позициям (не среднее по докукам),
кластерный bootstrap по докукам. Всё то же, что в машине `boot_ci_cluster`, и это проверяется
числом: собственная реализация обязана сойтись с машинной оценкой (control SELF).

Строгая аддитивность («лечение 3 слоёв = сумма лечению поодиночке?») этими данными НЕ отвечает
- в r6 chord бьёт по всем трём срезам одновременно, плечей «chord только на ℓ» нет. Это
публикуется как UNANSWERABLE с указанием нужного плеча, а не как «незначимо».
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sb6_track import Trackio, provenance, write_artifact  # noqa: E402

REV = "r1"
RUN_NAME = "exp118_sb6_tb5_layer_attribution_" + REV
Z95, Z80 = 1.96, 0.84


def doc_sums(kl, doc_pos):
    """Σ по позициям внутри каждой докуки (ровно как в машине: cuts по doc_pos)."""
    cuts = [0]
    for c in doc_pos:
        cuts.append(cuts[-1] + int(c))
    assert cuts[-1] == len(kl), f"геометрия позиций рассогласована: {cuts[-1]} != {len(kl)}"
    return np.array([float(sum(kl[cuts[i]:cuts[i + 1]])) for i in range(len(doc_pos))]), \
        np.array([int(c) for c in doc_pos], dtype=float)


def est_from_sums(base_s, other_s, n):
    tot_n = n.sum()
    return float((base_s.sum() - other_s.sum()) / tot_n) if tot_n > 0 else 0.0


def boot_docs(stats_fn, k, nboot, seed):
    """Кластерный bootstrap по докукам; один и тот же набор ресемплов на все статистики
    (common random numbers) — иначе CI разности двух слоёв ловит шум разных выборок."""
    rng = random.Random(seed)
    picks = [[rng.randrange(k) for _ in range(k)] for _ in range(nboot)]
    return np.sort(np.array([stats_fn(np.array(p)) for p in picks], dtype=float))


def ci_of(sorted_vals, nboot):
    return float(sorted_vals[int(0.025 * nboot)]), float(sorted_vals[int(0.975 * nboot)])


def find_scope(mod, n_docs: int, n_pos_cap: int, explicit: str | None = None) -> str:
    """Хэш чекпойнта берём ИЗ ИМЕНИ ФАЙЛА, а не пересчётом `scope_hash()` от ТЕКУЩЕГО sha.

    Иначе любое (самое безобидное) изменение машины после прогона делает её собственные данные
    недоступными ре-анализу, а правило 10 требует пересчитывать вердикты disk-only. Скоуп при
    этом проверяется по полям самого чекпойнта, а `ckpt_load` дополнительно сверяет scope_hash
    с содержимым — т.е. строгость не теряется, теряется только привязка к посвежевшему sha.
    """
    import glob
    import json
    if explicit:
        return explicit
    hits = []
    for p in sorted(glob.glob(str(mod.CKPT_DIR / f"sb5_ckpt_{mod.REV}_*.json"))):
        name = Path(p).name[len(f"sb5_ckpt_{mod.REV}_"):-len(".json")]
        if "_" in name:            # дельта сессии — не самостоятельный скоуп
            continue
        sc = (json.load(open(p, encoding="utf-8")) or {}).get("scope") or {}
        if (sc.get("n_eval_docs") == n_docs and sc.get("n_pos_cap") == n_pos_cap
                and sc.get("dev") == str(mod.DEV) and sc.get("rev") == mod.REV):
            hits.append((name, sc.get("script_sha")))
    assert hits, (f"чекпойнта {mod.REV} на n_docs={n_docs}, cap={n_pos_cap}, dev={mod.DEV} нет — "
                  f"сначала прогон")
    assert len(hits) == 1, f"неоднозначно ({len(hits)} чекпойнта подходят): {hits} — передай --scope-hash"
    return hits[0][0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, required=True)
    ap.add_argument("--n-pos-cap", type=int, default=2000)
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scope-hash", default=None,
                    help="явный хэш чекпойнта (по умолчанию ищется по полям скоупа)")
    args = ap.parse_args()

    os.environ.setdefault("SB5_DEV", "cpu")
    import e16s_sb5 as SB

    prov = provenance(os.path.abspath(__file__))
    s_hash = find_scope(SB, args.n_docs, args.n_pos_cap, args.scope_hash)
    ck = SB.ckpt_load(s_hash)
    assert ck, f"чекпойнт r6 (scope {s_hash}) не найден"
    acc, done = ck["acc"], list(ck.get("done") or [])
    # Провенанс ДАННЫХ берётся из чекпойнта, а не из текущего файла машины: иначе ре-анализ
    # (который и обязан быть возможен после правок кода) рисовал бы в артефакте sha кода,
    # который эти числа никогда не считал — то самое враньё, ради которого заведен G7.
    data_sha = (ck.get("scope") or {}).get("script_sha")
    assert data_sha, f"в чекпойнте нет scope.script_sha — данные без отпечатка, анализ остановлен"
    prov["data_machine"] = {"machine": "e16s_sb5", "revision": SB.REV,
                            "script": "experiments/e16/e16s_sb5.py",
                            "script_sha": data_sha,
                            "script_sha_source": "scope_hash чекпойнта (кто РЕАЛЬНО считал данные)",
                            "git_commit_at_data_run": (ck.get("provenance") or {}).get("git_commit"),
                            "sha_of_machine_now": SB.script_sha(),
                            "machine_changed_since_data": bool(SB.script_sha() != data_sha),
                            "scope_hash": s_hash, "n_docs_done": len(done)}
    tk = Trackio(RUN_NAME, {"device": "cpu", "revision": REV, "nboot": args.nboot,
                            "n_docs_done": len(done), **prov})
    try:
        layers = sorted(acc["base"], key=int)
        # ГЕЙТ спаренности: позиции обязаны быть одними и теми же у всех плеч и слоёв, иначе
        # «разность по слоям» сравнивает разные наборы токенов (тот же класс дефекта, что
        # mispaired-метрика в r2, только между срезами).
        dp0 = acc["base"][layers[0]]["doc_pos"]
        for l in layers:
            for arm in acc:
                assert acc[arm][l]["doc_pos"] == dp0, f"doc_pos расходится: {arm}|{l}"
                assert len(acc[arm][l]["kl_pos"]) == len(acc["base"][l]["kl_pos"]), f"kl_pos: {arm}|{l}"
        k = len(dp0)
        assert k == len(done), f"докук в накопителе {k}, а done={len(done)}"
        tk.stage("load")

        S = {(l, arm): doc_sums(acc[arm][l]["kl_pos"], dp0) for l in layers for arm in acc}
        counts = S[(layers[0], "base")][1]

        rng = random.Random(args.seed)
        picks_idx = np.array([[rng.randrange(k) for _ in range(k)] for _ in range(args.nboot)])

        def boots(stat_fn):
            return np.sort(np.array([stat_fn(p) for p in picks_idx], dtype=float))

        out = {"inputs": {"scope_hash": s_hash, "n_docs": k, "n_pos": int(counts.sum()),
                          "layers": layers, "nboot": args.nboot, "seed": args.seed},
               "controls": {}, "layers": {}, "pairs": {}, "additivity": {}}

        # --- по срезам: D + CI + сверка с машинной оценкой
        D = {}
        for l in layers:
            bs, os_ = S[(l, "base")]
            cs, _ = S[(l, "chord")]
            d = est_from_sums(bs, cs, counts)
            D[l] = d
            sv = boots(lambda p, bs=bs, cs=cs: est_from_sums(bs[p], cs[p], counts[p]))
            lo, hi = ci_of(sv, args.nboot)
            mach = SB.boot_ci_cluster(acc["base"][l]["kl_pos"], acc["chord"][l]["kl_pos"],
                                      dp0, nboot=args.nboot)
            out["layers"][l] = {"D_chord": round(d, 6), "ci": [round(lo, 6), round(hi, 6)],
                                "width": round(hi - lo, 6),
                                "mde80": round((Z95 + Z80) * (hi - lo) / (2 * Z95), 6),
                                "zero_inside": bool(lo <= 0 <= hi)}
            out["controls"][f"self_vs_machine_est_l{l}"] = {
                "mine": round(d, 9), "machine": round(mach[2], 9),
                "abs_diff": abs(d - mach[2]), "ok": abs(d - mach[2]) < 1e-9}
        tot_D = sum(D.values())
        for l in layers:
            share0 = D[l] / tot_D if tot_D else float("nan")
            def share_fn(p, l=l):
                bs, os_ = S[(l, "base")]
                cs, _ = S[(l, "chord")]
                num = est_from_sums(bs[p], cs[p], counts[p])
                den = sum(est_from_sums(S[(x, "base")][0][p], S[(x, "chord")][0][p], counts[p])
                          for x in layers)
                return num / den if den else 0.0
            sv = boots(share_fn)
            lo, hi = ci_of(sv, args.nboot)
            out["layers"][l]["share"] = round(share0, 4)
            out["layers"][l]["share_ci"] = [round(lo, 4), round(hi, 4)]
            out["layers"][l]["dominates_rule"] = bool(lo > 1.0 / len(layers))

        # --- пары слоёв: разность эффектов (та же выборка ресемплов ⇒ парная разность)
        for i in range(len(layers)):
            for j in range(i + 1, len(layers)):
                a, b = layers[i], layers[j]
                def diff_fn(p, a=a, b=b):
                    bsa, csa = S[(a, "base")][0], S[(a, "chord")][0]
                    bsb, csb = S[(b, "base")][0], S[(b, "chord")][0]
                    return (est_from_sums(bsa[p], csa[p], counts[p])
                            - est_from_sums(bsb[p], csb[p], counts[p]))
                sv = boots(diff_fn)
                lo, hi = ci_of(sv, args.nboot)
                se = (hi - lo) / (2 * Z95)
                dd = D[a] - D[b]
                mde = (Z95 + Z80) * se
                out["pairs"][f"{a}_minus_{b}"] = {
                    "diff": round(dd, 6), "ci": [round(lo, 6), round(hi, 6)],
                    "mde80_of_diff": round(mde, 6),
                    "distinguishable": bool(not (lo <= 0 <= hi) and abs(dd) >= mde),
                    "note": "разность|≥ MDE80 разности и CI без 0 (спека §правило)"}
        # --- контроли
        zero = boots(lambda p: 0.0)
        zl, zh = ci_of(zero, args.nboot)
        out["controls"]["degenerate_zero"] = {"ci": [zl, zh], "ok": zl == zh == 0.0}
        bs3, cs3 = S[(layers[-1], "base")], S[(layers[-1], "chord")]
        out["controls"]["k3_vs_k35_l" + layers[-1]] = {
            "k3": round(est_from_sums(bs3[0][:3], cs3[0][:3], counts[:3]), 6),
            "k35": round(est_from_sums(bs3[0], cs3[0], counts), 6),
            "why": "TB4: 3 докуки завышают оценку в 1.5–1.85× — здесь обязана быть та же сторона"}
        out["additivity"] = {
            "question": "равен ли эффект совместного лечения сумме эффектов поодиночке?",
            "status": "UNANSWERABLE",
            "tried": ["r6-чекпойнт 35 доков: плечи base/chord/oracle/null_rand/null_wrong, "
                      "chord бьёт по срезам {3,11,23} ОДНОВРЕМЕННО"],
            "missing_observation": "плечи chord_only_l3 / chord_only_l11 / chord_only_l23 (3 шт.) "
                                   "на том же корпусе ⇒ сравнение D_joint против Σ D_single",
            "next_step": "r7: 3 новых плеча; цена ~+3 форварда/докуку (~+20% к прогону)",
            "budget": "один прогон 35–64 доков (≈1.5 машинного бюджета по 3600 с)",
            "what_this_is_not": "атрибуция выше — НЕ аддитивность: она говорит, где снят ущерб "
                                "при совместном лечении, а не складываются ли эффекты"}
        tk.stage("decide")
        art = write_artifact({"result": out}, "results/E16s/%s.json" % RUN_NAME, meta=prov)
        print("TB5_RESULT " + json.dumps(out, sort_keys=True)[:6000])
        print("TB5_ARTIFACT %s" % art)
        tk.finish({"ok": True, "artifact": art})
        print("TB5_DONE k=%d pairs=%d" % (k, len(out["pairs"])))
        return 0
    except Exception:
        tk.finish(status="crash")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
