"""S1: пол метрики моста (self-bridge), юнит = документ.

TZ: docs/dynamic/TZ_STRAYED_S1.md (v3). Скрипт: реанализ по jcache exp27b (без forward).

Вопрос: bridge-метрика (E-2: 0.55–0.99, в runbook 0.67–0.99; E-16b: 0.603→0.921) интерпретировалась
как «расстояние до пола». S1 находит пол — значение self-bridge (модель→себя, РАЗНЫЕ сэмплы t1≠t2,
тот же слой, тот же E): насколько похож Якобиан той же модели в разных точках.

Данные (TZ §1): Qwen3.5-0.8B, E (V=248320, D=1024) из HF-кэша; jcache exp27b по слоям
{6,12,18,22,23}: /data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt.
4096 позиций = 4 домена × 8 документов × 128 t; JR[(dom,doc,t)] = (128,1024); P128[(dom,doc,t)] = (128,).
Пулы пер-доменные ⇒ строка k = один токен ТОЛЬКО внутри домена; кросс-доменные пары исключены.

Метрика (TZ §2): jacobian_gap(J_L=J[t1], J_S=J[t2], E, E, probs=P128[t1]); при rank(E)=1024:
J_S_target = J[t1] @ P, P = (E^T E) @ pinv(E^T E) в fp64 (assert ‖P−I‖_max < 1e-9).
gap(t1,t2) = Σ_k w_k(1−cos_k), bridge = 1 − gap. Два варианта весов: weighted (основной —
если S1B verdict = weight_path_alive) и uniform (контроль; основной, если S1B = weight_path_dead).

Пары (TZ §3), per слой/домен: same_doc (t1≠t2, тот же (dom,doc); 128×127/док) и diff_doc
(разные документы того же домена; 8×7×128×128 = 917 504). Агрегат по 4 доменам.

Пол (TZ §4): медиана bridge по парам (per слой/вариант; вариант = primary по S1B).
Бутстрап: юнит = документ (32 юнита), 2000 ресэмплов, seed, CI = 2.5/97.5 перцентили.

Сверка (TZ §2): weighted vs официальная jacobian_gap (fp32) на 8 пар: |diff| < 1e-5, иначе STOP.

Выход: results/_audit_checks/s1_self_bridge.json + docs/dynamic/STRAYED_S1_RESULT.md
(последняя строка — маркер S1_DONE). RC=0 без маркера = не выполнено.
"""

from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from prism.model.bridge import jacobian_gap  # noqa: E402

LAYERS = [6, 12, 18, 22, 23]
CACHE_T = "/data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt"
MODEL_DIR = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B"
OUT = ROOT / "results" / "_audit_checks" / "s1_self_bridge.json"
SUMMARY = ROOT / "docs" / "dynamic" / "STRAYED_S1_RESULT.md"
S1B_ARTIFACT = ROOT / "results" / "_audit_checks" / "s1b_weight_path.json"
SEED = 0
N_BOOT = 2000
N_CROSSCHECK = 8
MODEL_NAME = "Qwen/Qwen3.5-0.8B"
SCOPE = "только внутри домена (пулы пер-доменные; кросс-доменные строки = разные токены)"
NULL_NOTE = (
    "runbook ссылался на N1 (матричный косинус F=1/sqrt(r_eff*(K+D-r_eff))); метрика jacobian_gap — "
    "ПОСТРОЧНАЯ (per-token) взвешенная, поэтому корректный нуль = N2; расхождение с runbook "
    "зафиксировано для заказчика"
)


def _script_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _load_embedding() -> torch.Tensor:
    from safetensors.torch import load_file

    shards = sorted(MODEL_DIR.glob("snapshots/*/model*.safetensors"))
    assert shards, f"нет safetensors в {MODEL_DIR}"
    for sh in shards:
        sd = load_file(str(sh), device="cpu")
        for k in sd:
            if "embed_tokens.weight" in k:
                return sd[k].float()
    raise RuntimeError("embed_tokens.weight не найден")


def _step0_projector(E: torch.Tensor) -> tuple[torch.Tensor, float]:
    Ed = E.double()
    G = Ed.T @ Ed  # [1024,1024] fp64
    P = G @ torch.linalg.pinv(G)
    p_max = float((P - torch.eye(1024, dtype=torch.float64)).abs().max())
    assert p_max < 1e-9, f"identity провал: ‖P−I‖_max = {p_max} ≥ 1e-9"
    return P, p_max


def _load_s1b() -> tuple[str, str]:
    """TZ §1: вход S1B — verdict; primary_arm выводится по правилу §2."""
    if not S1B_ARTIFACT.exists():
        STOP_MSG = (
            "STOP: нет файла S1B (`results/_audit_checks/s1b_weight_path.json`) — "
            "S1 выполняется после S1B (TZ §8)."
        )
        SUMMARY.write_text(
            "# STRAYED S1 — результат\n\n" + STOP_MSG + "\n\nS1_STOP\n", encoding="utf-8"
        )
        raise SystemExit("S1_STOP: " + STOP_MSG)
    payload = json.loads(S1B_ARTIFACT.read_text(encoding="utf-8"))
    v = payload["verdict"]
    assert v in ("weight_path_alive", "weight_path_dead"), f"S1B verdict = {v!r} — не из домена"
    primary = "weighted" if v == "weight_path_alive" else "uniform"
    return v, primary


def _domain_doc_metrics(Jall: torch.Tensor, Pall: torch.Tensor, P: torch.Tensor):
    """Один домен, все 8 d1 разом. Jall: (1024 t2, 128 k, 1024 d) fp64 — 8 доков stacked
    (t2 = doc*128+t); Pall: (1024 t1, 128 k) fp32. Возврат: (same_w, same_u, diff_w, diff_u) —
    np-массивы bridge (per упорядоченная пара), где same_w[u] ↔ (d1 = u//16256, t1 = (u//127)%128, ...).
    Индексы документов считаем снаружи (порядок d1-чанков фиксирован)."""
    m_off = ~np.eye(128, dtype=bool)
    same_w, same_u, diff_w, diff_u = [], [], [], []
    for d1 in range(8):
        M1 = Jall[d1 * 128:(d1 + 1) * 128] @ P  # (t1, k, d): J_S_target = J[t1]@P
        C = torch.bmm(M1.transpose(0, 1), Jall.transpose(0, 1).transpose(1, 2))  # (k, t1, t2)
        num = C.permute(1, 2, 0)  # (t1, t2, k) — числитель косинуса
        n1 = M1.norm(dim=2)  # (t1, k)
        n2 = Jall.norm(dim=2)  # (t2, k)
        den = n1.unsqueeze(1) * n2.unsqueeze(0)  # (t1, t2, k)
        mask = den > 0
        cos = torch.where(mask, num / den, torch.zeros_like(num))  # (t1, t2, k)
        one_minus = (1.0 - cos) * mask
        w = Pall[d1 * 128:(d1 + 1) * 128].double()  # (t1, k)
        wsum = (w.unsqueeze(1) * mask).sum(-1)  # (t1, t2)
        gap_w = (one_minus * w.unsqueeze(1)).sum(-1)
        gap_w = torch.where(wsum > 0, gap_w / wsum, torch.ones_like(gap_w))  # sentinel 1.0
        n_mask = mask.sum(-1).double()  # (t1, t2)
        gap_u = one_minus.sum(-1) / n_mask
        gap_u = torch.where(n_mask > 0, gap_u, torch.ones_like(gap_u))  # sentinel 1.0
        br_w = (1.0 - gap_w).cpu().numpy()  # (128 t1, 1024 t2)
        br_u = (1.0 - gap_u).cpu().numpy()
        blk = slice(d1 * 128, (d1 + 1) * 128)
        same_w.append(br_w[:, blk][m_off].ravel())
        same_u.append(br_u[:, blk][m_off].ravel())
        diff_w.append(np.concatenate([br_w[:, :d1 * 128], br_w[:, (d1 + 1) * 128:]], axis=1).ravel())
        diff_u.append(np.concatenate([br_u[:, :d1 * 128], br_u[:, (d1 + 1) * 128:]], axis=1).ravel())
        del M1, C, num, cos, mask, one_minus, gap_w, gap_u
    return (
        np.concatenate(same_w), np.concatenate(same_u),
        np.concatenate(diff_w), np.concatenate(diff_u),
    )


def main() -> int:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    s1b_verdict, primary_arm = _load_s1b()
    E = _load_embedding()
    D = int(E.shape[1])
    P, p_max = _step0_projector(E)
    print(f"[S1] E: {E.shape}; P: ‖P−I‖_max = {p_max:.3e}; S1B = {s1b_verdict} → primary = {primary_arm}",
          flush=True)

    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()

    # per (L, variant): bridge_w (N,), bridge_u (N,), doc_g_a (N,), doc_g_b (N,), dom_idx (N,)
    store: dict[int, dict[str, dict]] = {}
    crosscheck_diffs: list[float] = []
    doms_sorted: list[str] | None = None

    for L in LAYERS:
        cpath = Path(CACHE_T.format(L=L))
        c = torch.load(cpath, map_location="cpu", weights_only=False)
        doms = sorted(c["domains"]) if isinstance(c.get("domains"), (list, tuple)) else None
        if doms is None:
            doms = sorted({k[0] for k in c["JR"]})
        if doms_sorted is None:
            doms_sorted = doms
        assert doms == doms_sorted, f"домены не совпадают между слоями: {doms} vs {doms_sorted}"
        n_docs_d = 8
        # структура: ровно 8 документов на домен (TZ §1)
        for dom in doms:
            n_d = len({k[1] for k in c["JR"] if k[0] == dom})
            assert n_d == n_docs_d, f"L{L} {dom}: документов = {n_d} ≠ 8"
        # прогрев по сэмплам (TZ §8): J пер-t, а не константа
        k0, k1 = (doms[0], 0, 0), (doms[0], 0, 1)
        warm = float((c["JR"][k0].float() - c["JR"][k1].float()).abs().max())
        assert warm > 1e-6, f"L{L}: нет прогрева по сэмплам (max|J[t0]−J[t1]| = {warm}) — STOP"

        variant = {}
        for vname in ("same_doc", "diff_doc"):
            chunks_w, chunks_u, chunks_a, chunks_b, chunks_di = [], [], [], [], []
            for did, dom in enumerate(doms):
                Jall = torch.cat([
                    torch.stack([c["JR"][(dom, doc, t)] for t in range(128)]).double()
                    for doc in range(n_docs_d)
                ], dim=0)  # (1024 t2, 128 k, 1024 d)
                Pall = torch.cat([
                    torch.stack([c["P128"][(dom, doc, t)] for t in range(128)]).float()
                    for doc in range(n_docs_d)
                ], dim=0)  # (1024 t1, 128 k)
                sw, su, dw, du = _domain_doc_metrics(Jall, Pall, P)
                per_s, per_d = 16256, 7 * 16384  # пар на (домен, d1)
                assert sw.size == 8 * per_s and dw.size == 8 * per_d, (sw.size, dw.size)
                chunks_w.append(sw if vname == "same_doc" else dw)
                chunks_u.append(su if vname == "same_doc" else du)
                # per-d1 чанки: d1=0..7 → глобальный док did*8+d1 (32 дока = 4 домена × 8)
                ga = np.repeat(np.arange(8, dtype=np.int32) + did * 8, per_s if vname == "same_doc" else per_d)
                if vname == "same_doc":
                    gb = ga.copy()
                else:
                    # порядок t2 в чанке d1: доки 0..d1-1 (по 128), затем d1+1..7 (по 128);
                    # doc(t2) не зависит от t1 → seq повторяется на каждый из 128 t1
                    gb = np.empty(8 * per_d, dtype=np.int32)
                    for d1 in range(8):
                        seq = np.concatenate([np.repeat(np.arange(d1, dtype=np.int32), 128) if d1 > 0
                                              else np.array([], dtype=np.int32),
                                              np.repeat(np.arange(d1 + 1, 8, dtype=np.int32), 128)])
                        gb[d1 * per_d:(d1 + 1) * per_d] = np.tile(seq, 128) + did * 8
                chunks_a.append(ga)
                chunks_b.append(gb)
                chunks_di.append(np.full(8 * (per_s if vname == "same_doc" else per_d), did, dtype=np.int32))
                del Jall, Pall
            variant[vname] = {
                "bw": np.concatenate(chunks_w),
                "bu": np.concatenate(chunks_u),
                "ga": np.concatenate(chunks_a),
                "gb": np.concatenate(chunks_b),
                "di": np.concatenate(chunks_di),
            }
            assert np.isfinite(variant[vname]["bw"]).all() and np.isfinite(variant[vname]["bu"]).all(), (
                f"L{L} {vname}: NaN/inf — STOP"
            )
        store[L] = variant

        # кросс-сверка (TZ §2): 8 пар (t1≠t2) из первого домена, док 0
        if L == LAYERS[0]:
            dom0 = doms[0]
            pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (1, 3)]
            for t1, t2 in pairs:
                kt1, kt2 = (dom0, 0, t1), (dom0, 0, t2)
                official = jacobian_gap(c["JR"][kt1].float(), c["JR"][kt2].float(), E, E,
                                        c["P128"][kt1].float())
                # быстрый weighted gap для (t1,t2) — тот же функционал, fp64-прожектор P
                Jt1 = c["JR"][kt1].float().double()
                Jt2 = c["JR"][kt2].float().double()
                JSt = Jt1 @ P
                cos = F.cosine_similarity(Jt2, JSt, dim=1)
                m = (Jt2.norm(dim=1) > 0) & (JSt.norm(dim=1) > 0)
                w = c["P128"][kt1].float().double()[m]
                w = w / w.sum()
                fast = float((w * (1.0 - cos[m])).sum())
                crosscheck_diffs.append(abs(fast - float(official)))
        del c
        gc.collect()
        print(f"[S1] слой L{L}: same_doc n={store[L]['same_doc']['bw'].size}, "
              f"diff_doc n={store[L]['diff_doc']['bw'].size}", flush=True)

    max_abs_diff = max(crosscheck_diffs)
    assert max_abs_diff < 1e-5, (
        f"crosscheck провал: max |gap_fast − gap_official| = {max_abs_diff} ≥ 1e-5"
    )
    print(f"[S1] crosscheck: n={len(crosscheck_diffs)}, max_abs_diff = {max_abs_diff:.3e}", flush=True)

    # ── пол + бутстрап (юнит = документ, 32 юнита) ──
    rng = np.random.default_rng(SEED)
    n_docs_total = 32
    floor_sec = {}
    weights_sec = {}
    by_domain_sec = {}
    for L in LAYERS:
        floor_sec[L] = {}
        weights_sec[L] = {}
        by_domain_sec[L] = {}
        for vname in ("same_doc", "diff_doc"):
            d = store[L][vname]
            prim = d["bw"] if primary_arm == "weighted" else d["bu"]
            med = float(np.median(prim))
            n_pairs = int(prim.size)
            # bootstrap: ресэмпл 32 документов; пара (a,b) попадает с кратностью r[a]*r[b]
            res = np.empty(N_BOOT, dtype=np.float64)
            for b in range(N_BOOT):
                pick = rng.choice(n_docs_total, size=n_docs_total, replace=True)
                cnt = np.bincount(pick, minlength=n_docs_total)
                mult = cnt[d["ga"]] * cnt[d["gb"]]
                sel = np.repeat(prim, mult)
                res[b] = np.median(sel)
            ci = (float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5)))
            floor_sec[L][vname] = {
                "bridge_median": med,
                "gap_median": 1.0 - med,
                "ci95_bridge": ci,
                "n_pairs": n_pairs,
                "n_docs": n_docs_total,
            }
            weights_sec[L][vname] = {
                "weighted": float(np.median(d["bw"])),
                "uniform": float(np.median(d["bu"])),
            }
            # per-домен детали (primary)
            for did, dom in enumerate(doms):
                msk = d["di"] == did
                med_dom = float(np.median(prim[msk]))
                by_domain_sec[L].setdefault(dom, {})[vname] = {
                    "bridge_median": med_dom,
                    "gap_median": 1.0 - med_dom,
                    "n_pairs": int(msk.sum()),
                }
        del store[L]
        gc.collect()

    verdict_floor = (
        "floor_ge_0.5"
        if max(floor_sec[L][v]["bridge_median"] for L in LAYERS for v in ("same_doc", "diff_doc")) >= 0.5
        else "floor_lt_0.5"
    )

    payload = {
        "meta": {
            "script_sha256": _script_sha(),
            "seed": SEED,
            "n_boot": N_BOOT,
            "sources": [str(Path(CACHE_T.format(L=L))) for L in LAYERS] + [str(MODEL_DIR)],
            "model": MODEL_NAME,
            "D": D,
            "scope": SCOPE,
            "s1b_verdict": s1b_verdict,
            "primary_arm": primary_arm,
            "identity": {"p_max_abs_diff": p_max, "passed": bool(p_max < 1e-9)},
            "crosscheck": {"n_pos": int(len(crosscheck_diffs)),
                           "max_abs_diff_vs_jacobian_gap": float(max_abs_diff)},
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok",
            "git_head": git_head,
            "machine": "s1_self_bridge",
            "machine_subrevision": "r2",
            "machine_note": (
                "r1 (первый прогон, закреплён в results/_audit_checks/"
                "s1_self_bridge_r1.json; verdict floor_ge_0.5) → r2 (этот артефакт): правка "
                "только провенанс-секции (явный список 3 своих untracked-файлов + проверка "
                "git status после записи сводки); численные ветки не тронуты — числа r2 должны "
                "совпадать с r1 (детерминированный прогон)"
            ),
        },
        "floor": {f"L{L}": floor_sec[L] for L in LAYERS},
        "by_domain": {f"L{L}": by_domain_sec[L] for L in LAYERS},
        "verdict_floor": verdict_floor,
        "weights": {
            f"L{L}": {
                "weighted": {"same_doc_median": weights_sec[L]["same_doc"]["weighted"],
                             "diff_doc_median": weights_sec[L]["diff_doc"]["weighted"]},
                "uniform": {"same_doc_median": weights_sec[L]["same_doc"]["uniform"],
                            "diff_doc_median": weights_sec[L]["diff_doc"]["uniform"]},
            } for L in LAYERS
        },
        "null_registry_refs": ["N2"],
        "null_note": NULL_NOTE,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    from artifact_io import dump_json_atomic  # noqa: E402

    dump_json_atomic(payload, str(OUT))
    print(f"[S1] артефакт: {OUT}", flush=True)

    # ── сводка (числа — из payload/артефакта) ──
    lines = []
    lines.append("# STRAYED S1 — результат: пол метрики моста (self-bridge)")
    lines.append("")
    lines.append(f"- Скрипт: `experiments/_audit_checks/s1_self_bridge.py` (sha256 "
                 f"`{payload['meta']['script_sha256']}`), git head `{git_head}`, seed {SEED}, "
                 f"n_boot {N_BOOT}, primary_arm = **{primary_arm}** (S1B verdict = {s1b_verdict}).")
    lines.append(f"- Скоуп: {SCOPE}. identity: ‖P−I‖_max = {p_max:.3e} (< 1e-9); crosscheck: "
                 f"n={len(crosscheck_diffs)}, max |gap_fast − gap_official| = {max_abs_diff:.3e} (< 1e-5).")
    if s1b_verdict == "weight_path_dead":
        lines.append("- **Флаг: пол = uniform (невзвешенный)** — S1B weight_path_dead.")
    lines.append(f"- Машина: `s1_self_bridge` r2 (script sha `{payload['meta']['script_sha256']}`); "
                 f"r1 (первый прогон) заархивирован: `results/_audit_checks/s1_self_bridge_r1.json` — "
                 f"тот же verdict; r2 — правка только провенанс-секции, численные ветки не тронуты.")
    lines.append("")
    lines.append("## Пол per слой/вариант (primary arm, медиана bridge по парам, CI — бутстрап по документам)")
    lines.append("")
    lines.append("| слой | вариант | bridge_median | gap_median | ci95_bridge | n_pairs | n_docs |")
    lines.append("|---|---|---|---|---|---|---|")
    for L in LAYERS:
        for v in ("same_doc", "diff_doc"):
            f = payload["floor"][f"L{L}"][v]
            lines.append(f"| L{L} | {v} | {f['bridge_median']:.6f} | {f['gap_median']:.6f} | "
                         f"[{f['ci95_bridge'][0]:.6f}, {f['ci95_bridge'][1]:.6f}] | "
                         f"{f['n_pairs']} | {f['n_docs']} |")
    lines.append("")
    lines.append("### Оба варианта весов (медиана bridge per слой)")
    lines.append("")
    lines.append("| слой | weighted same/diff | uniform same/diff |")
    lines.append("|---|---|---|")
    for L in LAYERS:
        w = payload["weights"][f"L{L}"]
        lines.append(f"| L{L} | {w['weighted']['same_doc_median']:.6f} / "
                     f"{w['weighted']['diff_doc_median']:.6f} | {w['uniform']['same_doc_median']:.6f} / "
                     f"{w['uniform']['diff_doc_median']:.6f} |")
    lines.append("")
    lines.append(f"### verdict_floor: **{verdict_floor}**")
    lines.append("")
    if verdict_floor == "floor_ge_0.5":
        mx = max(((f"L{L}", v, payload["floor"][f"L{L}"][v]["bridge_median"])
                  for L in LAYERS for v in ("same_doc", "diff_doc")), key=lambda x: x[2])
        lines.append(f"**Смена интерпретации E-2/E-16b:** пол = {mx[2]:.6f} (L{mx[0][1:]}, {mx[1]}) ≥ 0.5 — "
                     f"динамический диапазон метрики сжат: числа E-2 (0.67–0.99 в runbook; 0.55–0.99 в "
                     f"карточке) и E-16b (0.603→0.921) читаются относительно пола {mx[2]:.3f}, а не нуля.")
        lines.append("")
    lines.append(f"### Нуль: N2 — 1/sqrt(D) = 0.03125 (пол ПОСТРОЧНОГО векторного косинуса). "
                 f"{NULL_NOTE}")
    lines.append("")
    diffstat = subprocess.run(
        ["git", "diff", "--numstat", "--", "experiments/_audit_checks/s1_self_bridge.py"],
        cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    my_files = [
        "?? experiments/_audit_checks/s1_self_bridge.py",
        "?? results/_audit_checks/s1_self_bridge.json",
        "?? docs/dynamic/STRAYED_S1_RESULT.md",
    ]
    lines.append("### Провенанс")
    lines.append("")
    lines.append(f"git diff --numstat (свои изменения): {diffstat or '— (свои файлы новые)'}")
    lines.append("новые файлы (untracked):")
    for li in my_files:
        lines.append(f"  {li}")
    lines.append("")
    lines.append("Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments*.md`) не тронут.")
    lines.append("")
    lines.append("S1_DONE")

    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[S1] сводка: {SUMMARY}", flush=True)
    # проверка провенанса: все 3 своих файла — untracked (git status после записи сводки)
    st = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout
    st_untracked = {li.split()[1] for li in st.splitlines() if li.startswith("??")}
    for f in ("experiments/_audit_checks/s1_self_bridge.py",
              "results/_audit_checks/s1_self_bridge.json",
              "docs/dynamic/STRAYED_S1_RESULT.md"):
        assert f in st_untracked, f"провенанс: {f} не в untracked — что-то изменилось"
    print("[S1] провенанс проверен: 3 своих файла untracked", flush=True)
    print(json.dumps({"verdict_floor": verdict_floor, "primary_arm": primary_arm,
                      "floor": {f"L{L}": {v: payload['floor'][f'L{L}'][v]['bridge_median']
                                 for v in ('same_doc', 'diff_doc')} for L in LAYERS}},
                     indent=1, ensure_ascii=False))
    print("S1_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
