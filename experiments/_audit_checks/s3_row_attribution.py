"""S3: атрибуция моста по строкам (топ-3).

TZ: docs/dynamic/TZ_STRAYED_S3.md (v1.2). Скрипт: реанализ по jcache exp27b (без forward).

Вопрос (runbook S3): насколько мост (S1: self-bridge floor 0.14–0.995, primary arm = uniform
— S1B verdict `weight_path_dead`) сосредоточен в нескольких строках Якобиана J (K=128 строк
= позиций токенов)? Per пара (t1, t2): топ-3 строки с крупнейшим per-row cos; bridge_rm —
мост после удаления топ-3; top3_share = (bridge − bridge_rm)/bridge — относительные потери
моста (величина, НЕ ограниченная сверху; может быть > 1 при bridge_rm < 0); компаньон
share_sum_top3 = Σ_top3 cos / Σ_masked cos — доля суммы cos у топ-3 (носитель null 3/K =
0.0234375 для 3 СЛУЧАЙНЫХ строк; 3/K — НЕ null для top3_share, его i.i.d.-null зависит от
уровня bridge — TZ §4, фикс MAJOR-1).

Данные (TZ §1): Qwen3.5-0.8B, E (V=248320, D=1024) из HF-кэша; jcache exp27b по слоям
{6,12,18,22,23}: /data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt. 4096 позиций =
4 домена × 8 документов × 128 t; JR[(dom,doc,t)] = (128,1024). Пулы пер-доменные ⇒
кросс-доменные пары исключены.

Метрика (TZ §2, ровно S1 uniform): проектор P = (E^T E) @ pinv(E^T E), fp64,
assert ‖P−I‖_max < 1e-9. M1 = J[t1] @ P; cos_k = (M1[k]·J[t2][k])/(‖M1[k]‖·‖J[t2][k]‖);
mask_k = (‖M1[k]‖>0) & (‖J[t2][k]‖>0); bridge = 1 − mean_masked(1−cos_k) — тождественно
uniform-ветке S1 (gap_u = one_minus.sum(-1)/n_mask, sentinel 1.0 при n_mask = 0).
Топ-3 метрики — только для пар с K_m ≥ 4 (K_m = 3 → деление на 0 в bridge_rm; K_m < 3 →
topk-мусор через −inf-сентинелы); пары с K_m < 4 исключаются со счётчиком n_low_mask_pairs.
Медиана bridge (S1-якорь) — по ВСЕМ парам.

Популяции (TZ §3): same_doc (t1≠t2, тот же (dom,doc); 520 192 пар/слой) — primary;
diff_doc (разные документы того же домена; 3 670 016 пар/слой) — диагностика.

Тест/вердикт (TZ §5, пре-рег): test_pass(L) (same_doc) ⟺ top3_share_median(L) ≥ 0.5;
verdict = **attributed**, если ≥3 из 5 слоёв; иначе **distributed**. Агрегация «≥3 из 5»
— r1-правило машины (runbook фиксирует только домен).

Кросс-сверки (TZ §6, STOP при провале):
  1. S1-якорь: per слой same_doc медиана bridge (пересчитана, все пары) =
     s1_self_bridge.json → floor.L{L}.same_doc.bridge_median с точностью < 1e-9.
  2. Монотонность: bridge_rm ≤ bridge + 1e-12 для всех элижиблных пар (K_m ≥ 4).
  3. Прогрев: max|J[t0]−J[t1]| > 1e-6 (как S1).

Выход: results/_audit_checks/s3_row_attribution.json (dump_json_atomic, allow_nan=False)
+ docs/dynamic/STRAYED_S3_RESULT.md (последняя строка — маркер S3_DONE).
RC=0 без маркера = не выполнено.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

LAYERS = [6, 12, 18, 22, 23]
CACHE_T = "/data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt"
MODEL_DIR = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B"
OUT = ROOT / "results" / "_audit_checks" / "s3_row_attribution.json"
SUMMARY = ROOT / "docs" / "dynamic" / "STRAYED_S3_RESULT.md"
S1_ARTIFACT = ROOT / "results" / "_audit_checks" / "s1_self_bridge.json"
S1B_ARTIFACT = ROOT / "results" / "_audit_checks" / "s1b_weight_path.json"
SEED = 0
N_BOOT = 2000
K = 128
TOP_N = 3
K_MIN = 4  # элижибилити топ-3-метрик (TZ §2, MINOR-1 r1-ревью)
TEST_THRESHOLD = 0.5
N_ATTRIB_MIN = 3
MODEL_NAME = "Qwen/Qwen3.5-0.8B"
NULL_NOTE = (
    "per-row cos → N2 (1/√D = 0.03125); N1 (матричный) не применяется (метрика построчная). "
    "Null-ориентировки (§4): строго-uniform null top3_share = 0; 3/K = 0.0234375 — null для "
    "share_sum_top3 (доля Σcos у 3 СЛУЧАЙНЫХ строк), НЕ для top3_share (его i.i.d.-null "
    "зависит от уровня bridge)"
)
NULLS = {"top3_share_uniform": 0.0, "share_sum_top3_random3": 0.0234375}


def _script_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _stop(msg: str) -> None:
    SUMMARY.write_text(
        f"# STRAYED S3 — результат\n\n{msg}\n\nS3_STOP\n", encoding="utf-8"
    )
    print(f"[S3] {msg}", flush=True)
    raise SystemExit("S3_STOP: " + msg)


def _load_s1b_verdict() -> str:
    """TZ §1/§8: assert на ЗНАЧЕНИЕ verdict (MINOR-2 r1-ревью)."""
    if not S1B_ARTIFACT.exists():
        _stop("нет файла S1B (`results/_audit_checks/s1b_weight_path.json`) — S3 выполняется после S1B")
    v = json.loads(S1B_ARTIFACT.read_text(encoding="utf-8"))["verdict"]
    if v != "weight_path_dead":
        _stop(f"S1B verdict = {v!r} ≠ weight_path_dead — primary arm = uniform (TZ §1) не подтверждён")
    return v


def _load_s1_anchor() -> dict:
    """TZ §6.1: s1_self_bridge.json → floor.L{L}.same_doc.bridge_median."""
    if not S1_ARTIFACT.exists():
        _stop("нет файла S1 (`results/_audit_checks/s1_self_bridge.json`)")
    p = json.loads(S1_ARTIFACT.read_text(encoding="utf-8"))
    out = {}
    for L in LAYERS:
        try:
            out[L] = float(p["floor"][f"L{L}"]["same_doc"]["bridge_median"])
        except (KeyError, TypeError):
            _stop(f"S1-артефакт: нет floor.L{L}.same_doc.bridge_median")
    return out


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
    """TZ §2 (как S1 _step0_projector): P = G @ pinv(G), G = E^T E, fp64."""
    Ed = E.double()
    G = Ed.T @ Ed
    P = G @ torch.linalg.pinv(G)
    p_max = float((P - torch.eye(1024, dtype=torch.float64)).abs().max())
    assert p_max < 1e-9, f"identity провал: ‖P−I‖_max = {p_max} ≥ 1e-9"
    return P, p_max


def _domain_doc_metrics(Jall: torch.Tensor, P: torch.Tensor) -> dict:
    """Один домен, 8 d1. Jall: (1024 t2, 128 k, 1024 d) fp64 (8 доков stacked).
    Возврат — конкатенации по (домен, d1) в том же порядке, что S1:
      bridge  (N,)          — все пары (тождественно S1 uniform)
      n_mask  (N,)          — K_m per пара
      sum1m   (N,)          — Σ_masked(1−cos)
      sumt1m  (N,)          — Σ_top3(1−cos) (для K_m<3 — ±inf-мусор, парами отфильтрован)
      sumc    (N,)          — Σ_masked cos
      sumtc   (N,)          — Σ_top3 cos
      top3idx (N_sam, 3)    — индексы топ-3 (same_doc только, для top3_freq)
    """
    m_off = ~np.eye(128, dtype=bool)
    per_s, per_d = 16256, 7 * 16384
    b_s, b_d, nm_s, nm_d, s1_s, s1_d, t1_s, t1_d, sc_s, sc_d, tc_s, tc_d, idx = (
        [], [], [], [], [], [], [], [], [], [], [], [], []
    )
    for d1 in range(8):
        blk = slice(d1 * 128, (d1 + 1) * 128)
        M1 = Jall[blk] @ P  # (128 t1, 128 k, 1024 d)
        C = torch.bmm(M1.transpose(0, 1), Jall.transpose(0, 1).transpose(1, 2))  # (k, t1, t2)
        num = C.permute(1, 2, 0)  # (t1, t2, k) — числитель косинуса (ровно S1)
        n1 = M1.norm(dim=2)  # (t1, k)
        n2 = Jall.norm(dim=2)  # (t2, k)
        den = n1.unsqueeze(1) * n2.unsqueeze(0)  # (t1, t2, k)
        mask = den > 0
        cos = torch.where(mask, num / den, torch.zeros_like(num))  # (t1, t2, k) — ровно S1
        one_minus = (1.0 - cos) * mask
        n_mask = mask.sum(-1).double()  # (t1, t2)
        sum1m = one_minus.sum(-1)
        gap_u = torch.where(n_mask > 0, sum1m / n_mask, torch.ones_like(sum1m))  # sentinel 1.0
        br = 1.0 - gap_u  # (t1, t2)
        # топ-3 по cos среди замаскированных (−inf-сентинелы, TZ §2)
        cos_sent = torch.where(mask, cos, torch.full_like(cos, float("-inf")))
        tv, ti = torch.topk(cos_sent, TOP_N, dim=2)  # (t1, t2, 3)
        sumt1m = (1.0 - tv).sum(-1)
        sumc = cos.sum(-1)  # Σ замаскированных cos (незамаск. = 0)
        sumtc = tv.sum(-1)
        # → numpy (порядок пар: (t1, t2) row-major; same_doc = off-diag, diff = междоковый)
        br_n = br.cpu().numpy()
        nm_n = n_mask.cpu().numpy()
        s1_n = sum1m.cpu().numpy()
        st_n = sumt1m.cpu().numpy()
        sc_n = sumc.cpu().numpy()
        tc_n = sumtc.cpu().numpy()
        ti_n = ti.cpu().numpy()  # (128 t1, 1024 t2, 3)
        diff_blk = np.concatenate([br_n[:, : d1 * 128], br_n[:, (d1 + 1) * 128:]], axis=1)
        b_s.append(br_n[:, blk][m_off].ravel())
        b_d.append(diff_blk.ravel())
        nm_s.append(nm_n[:, blk][m_off].ravel())
        nm_d.append(np.concatenate([nm_n[:, : d1 * 128], nm_n[:, (d1 + 1) * 128:]], axis=1).ravel())
        s1_s.append(s1_n[:, blk][m_off].ravel())
        s1_d.append(np.concatenate([s1_n[:, : d1 * 128], s1_n[:, (d1 + 1) * 128:]], axis=1).ravel())
        t1_s.append(st_n[:, blk][m_off].ravel())
        t1_d.append(np.concatenate([st_n[:, : d1 * 128], st_n[:, (d1 + 1) * 128:]], axis=1).ravel())
        sc_s.append(sc_n[:, blk][m_off].ravel())
        sc_d.append(np.concatenate([sc_n[:, : d1 * 128], sc_n[:, (d1 + 1) * 128:]], axis=1).ravel())
        tc_s.append(tc_n[:, blk][m_off].ravel())
        tc_d.append(np.concatenate([tc_n[:, : d1 * 128], tc_n[:, (d1 + 1) * 128:]], axis=1).ravel())
        idx.append(ti_n[:, blk][m_off])  # (16256, 3) — строка i = пара i (порядок = ravel bridge)
        assert b_s[-1].size == per_s and b_d[-1].size == per_d, (b_s[-1].size, b_d[-1].size)
        del M1, C, num, cos, cos_sent, tv, ti
    return {
        "bridge": (np.concatenate(b_s), np.concatenate(b_d)),
        "n_mask": (np.concatenate(nm_s), np.concatenate(nm_d)),
        "sum1m": (np.concatenate(s1_s), np.concatenate(s1_d)),
        "sumt1m": (np.concatenate(t1_s), np.concatenate(t1_d)),
        "sumc": (np.concatenate(sc_s), np.concatenate(sc_d)),
        "sumtc": (np.concatenate(tc_s), np.concatenate(tc_d)),
        "top3idx": np.concatenate(idx, axis=0),
    }


def _ga_gb(vname: str) -> tuple[np.ndarray, np.ndarray]:
    """Индексы документов (32 глобальных) per пара — ровно порядок S1:
    домены sorted, внутри домена d1 = 0..7 (same_doc: 16256 пар/чанк; diff_doc: 114688)."""
    per_s, per_d = 16256, 7 * 16384
    if vname == "same_doc":
        ga = np.repeat(np.arange(32, dtype=np.int32), per_s)
        return ga, ga.copy()
    gb = np.empty(32 * per_d, dtype=np.int32)
    for did in range(4):
        for d1 in range(8):
            seq = np.concatenate([
                np.repeat(np.arange(d1, dtype=np.int32), 128) if d1 > 0 else np.array([], dtype=np.int32),
                np.repeat(np.arange(d1 + 1, 8, dtype=np.int32), 128),
            ])  # порядок t2: доки 0..d1-1, затем d1+1..7 (по 128)
            gb[did * 8 * per_d + d1 * per_d: did * 8 * per_d + (d1 + 1) * per_d] = np.tile(seq, 128) + did * 8
    ga = np.repeat(np.arange(32, dtype=np.int32), per_d)
    return ga, gb


def _bootstrap(arr: np.ndarray, ga: np.ndarray, gb: np.ndarray, rng: np.random.Generator) -> dict:
    """Канон S1/S2: юнит = документ (32), 2000 ресэмплов, кратность r[a]·r[b]."""
    res = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        pick = rng.choice(32, size=32, replace=True)
        cnt = np.bincount(pick, minlength=32)
        mult = cnt[ga] * cnt[gb]
        sel = np.repeat(arr, mult)
        res[b] = np.median(sel)
    return {
        "se": float(np.std(res, ddof=1)),
        "ci95": [float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5))],
    }


def main() -> int:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    s1b_verdict = _load_s1b_verdict()
    s1_anchor = _load_s1_anchor()
    E = _load_embedding()
    D = int(E.shape[1])
    assert D == 1024, f"D = {D} ≠ 1024"
    P, p_max = _step0_projector(E)
    print(f"[S3] E: {E.shape}; ‖P−I‖_max = {p_max:.3e}; S1B = {s1b_verdict} → uniform", flush=True)

    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()

    layers_payload: dict[str, dict] = {}
    s1_max_diff = 0.0
    n_mono_viol = 0
    test_pass = {}
    rng = np.random.default_rng(SEED)

    for L in LAYERS:
        cpath = Path(CACHE_T.format(L=L))
        if not cpath.exists():
            _stop(f"нет кэша {cpath}")
        c = torch.load(cpath, map_location="cpu", weights_only=False)
        doms = sorted(c["domains"]) if isinstance(c.get("domains"), (list, tuple)) else sorted({k[0] for k in c["JR"]})
        # прогрев (TZ §6.3, как S1)
        k0, k1 = (doms[0], 0, 0), (doms[0], 0, 1)
        warm = float((c["JR"][k0].float() - c["JR"][k1].float()).abs().max())
        if warm <= 1e-6:
            _stop(f"L{L}: нет прогрева по сэмплам (max|J[t0]−J[t1]| = {warm})")

        agg = {v: {"bridge": [], "n_mask": [], "sum1m": [], "sumt1m": [],
                   "sumc": [], "sumtc": [], "top3idx": []} for v in ("same_doc", "diff_doc")}
        for dom in doms:
            Jall = torch.cat([
                torch.stack([c["JR"][(dom, doc, t)] for t in range(128)]).double()
                for doc in range(8)
            ], dim=0)  # (1024 t2, 128 k, 1024 d)
            m = _domain_doc_metrics(Jall, P)
            for v, i in (("same_doc", 0), ("diff_doc", 1)):
                for kname in ("bridge", "n_mask", "sum1m", "sumt1m", "sumc", "sumtc"):
                    agg[v][kname].append(m[kname][i])
                if v == "same_doc":
                    agg[v]["top3idx"].append(m["top3idx"])
            del Jall, m
        del c
        gc.collect()

        for v in ("same_doc", "diff_doc"):
            bridge = np.concatenate(agg[v]["bridge"])
            n_mask = np.concatenate(agg[v]["n_mask"])
            sum1m = np.concatenate(agg[v]["sum1m"])
            sumt1m = np.concatenate(agg[v]["sumt1m"])
            sumc = np.concatenate(agg[v]["sumc"])
            sumtc = np.concatenate(agg[v]["sumtc"])
            n_pairs = int(bridge.size)

            if not (np.isfinite(bridge).all() and np.isfinite(n_mask).all()
                    and np.isfinite(sum1m).all() and np.isfinite(sumc).all()):
                _stop(f"L{L} {v}: NaN/inf в bridge/n_mask/sum1m/sumc")

            # S1-якорь (TZ §6.1): медиана bridge по ВСЕМ парам (same_doc)
            if v == "same_doc":
                med_all = float(np.median(bridge))
                s1_max_diff = max(s1_max_diff, abs(med_all - s1_anchor[L]))

            # элижибилити K_m ≥ 4 (TZ §2, MINOR-1)
            elig = n_mask >= K_MIN
            n_low = int((~elig).sum())
            if not elig.any():
                _stop(f"L{L} {v}: нет элижиблных пар (K_m ≥ 4) — вырожденный слой")
            br_e = bridge[elig]
            n_mask_e = n_mask[elig]
            bridge_rm = 1.0 - (sum1m[elig] - sumt1m[elig]) / (n_mask_e - 3.0)

            # монотонность (TZ §6.2): только элижиблные пары
            n_mono_viol += int(np.sum(bridge_rm > br_e + 1e-12))

            # top3_share (TZ §2): NaN при bridge ≤ 0 → n_nonpositive_bridge
            t3s = np.full(br_e.shape, np.nan, dtype=np.float64)
            pos = br_e > 0
            t3s[pos] = (br_e[pos] - bridge_rm[pos]) / br_e[pos]
            n_nonpos_bridge = int((~pos).sum())

            # share_sum_top3 (TZ §2): NaN при Σcos ≤ 0 → n_nonpositive_cossum
            sct = np.full(br_e.shape, np.nan, dtype=np.float64)
            cospos = sumc[elig] > 0
            sct[cospos] = sumtc[elig][cospos] / sumc[elig][cospos]
            n_nonpos_cossum = int((~cospos).sum())

            # after_removal — ВСЕ элижиблные (включая bridge ≤ 0; TZ §4)
            ar = bridge_rm

            if not np.isfinite(bridge_rm).all():
                _stop(f"L{L} {v}: NaN/inf в bridge_rm (элижиблные)")
            m_t3s = ~np.isnan(t3s)
            m_sct = ~np.isnan(sct)
            if not m_t3s.any():
                _stop(f"L{L} {v}: все элижиблные пары с bridge ≤ 0 — top3_share не определена")
            if not m_sct.any():
                _stop(f"L{L} {v}: все элижиблные пары с Σcos ≤ 0 — share_sum_top3 не определена")
            if not (np.isfinite(t3s[m_t3s]).all() and np.isfinite(sct[m_sct]).all()):
                _stop(f"L{L} {v}: NaN/inf в отфильтрованных top3_share/share_sum_top3")

            ga, gb = _ga_gb(v)
            ga_e, gb_e = ga[elig], gb[elig]

            entry = {
                "n_pairs": n_pairs,
                "n_low_mask_pairs": n_low,
                "n_nonpositive_bridge": n_nonpos_bridge,
                "n_nonpositive_cossum": n_nonpos_cossum,
                "top3_share": {"median": float(np.median(t3s[m_t3s]))},
                "share_sum_top3": {"median": float(np.median(sct[m_sct]))},
                "after_removal": {"median": float(np.median(ar))},
                "nulls": NULLS,
            }
            # бутстрап (фиксированный порядок слой→популяция→метрика; seed 0 — детерминизм)
            # m_t3s/m_sct — по elig-подмножеству ⇒ га/гб — ga_e/gb_e (уже отфильтрованы по elig)
            entry["top3_share"].update(
                _bootstrap(t3s[m_t3s], ga_e[m_t3s], gb_e[m_t3s], rng))
            entry["share_sum_top3"].update(
                _bootstrap(sct[m_sct], ga_e[m_sct], gb_e[m_sct], rng))
            entry["after_removal"].update(
                _bootstrap(ar, ga_e, gb_e, rng))

            if v == "same_doc":
                # top3_freq (TZ §4): знаменатель n_pairs; только элижиблные пары
                top3idx = np.concatenate(agg[v]["top3idx"])
                assert top3idx.shape == (n_pairs, TOP_N), top3idx.shape
                freq = np.bincount(top3idx[elig].ravel(), minlength=K).astype(np.float64) / n_pairs
                # self-check-инвариант (TZ §4): Σ_k = 3·(n_pairs − n_low)/n_pairs
                expected = 3.0 * (n_pairs - n_low) / n_pairs
                if abs(float(freq.sum()) - expected) >= 1e-9:
                    _stop(f"L{L} top3_freq инвариант: Σ = {float(freq.sum())} ≠ {expected}")
                entry["top3_freq"] = [float(x) for x in freq]
                test_pass[L] = bool(entry["top3_share"]["median"] >= TEST_THRESHOLD)
                entry["test_pass"] = test_pass[L]

            layers_payload.setdefault(f"L{L}", {})[v] = entry
            print(f"[S3] L{L} {v}: n={n_pairs}, low_mask={n_low}, nonpos_bridge={n_nonpos_bridge}, "
                  f"nonpos_cossum={n_nonpos_cossum}, top3_share_med={entry['top3_share']['median']:.6f}, "
                  f"share_sum_top3_med={entry['share_sum_top3']['median']:.6f}, "
                  f"after_rm_med={entry['after_removal']['median']:.6f}", flush=True)

        gc.collect()

    # кросс-сверки (TZ §6) — STOP при провале
    if s1_max_diff >= 1e-9:
        _stop(f"S1-якорь провал: max |bridge_median(S3) − bridge_median(S1)| = {s1_max_diff:.3e} ≥ 1e-9")
    if n_mono_viol > 0:
        _stop(f"монотонность провал: {n_mono_viol} нарушений bridge_rm ≤ bridge + 1e-12")
    print(f"[S3] crosscheck: S1-якорь max_abs_diff = {s1_max_diff:.3e} (< 1e-9); "
          f"монотонность нарушений = {n_mono_viol}", flush=True)

    n_pass = sum(test_pass.values())
    verdict = "attributed" if n_pass >= N_ATTRIB_MIN else "distributed"

    payload = {
        "meta": {
            "script_sha256": _script_sha(),
            "seed": SEED,
            "n_boot": N_BOOT,
            "sources": [str(Path(CACHE_T.format(L=L))) for L in LAYERS]
            + [str(MODEL_DIR), str(S1_ARTIFACT), str(S1B_ARTIFACT)],
            "model": MODEL_NAME,
            "D": D,
            "K": K,
            "s1b_verdict": s1b_verdict,
            "primary_arm": "uniform",
            "identity": {"p_max_abs_diff": p_max, "passed": bool(p_max < 1e-9)},
            "crosscheck_s1": {
                "n_layers_checked": len(LAYERS),
                "max_abs_diff_vs_s1_median": float(s1_max_diff),
            },
            "crosscheck_monotonicity": {"n_violations": int(n_mono_viol)},
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok",
            "git_head": git_head,
            "machine": "s3_row_attribution",
            "machine_subrevision": "r1",
            "machine_note": (
                "r1 (первый прогон); S1-якорь сверен с results/_audit_checks/s1_self_bridge.json "
                "(machine s1_self_bridge r2); uniform arm по S1B verdict weight_path_dead; "
                "top-3 метрики — пары с K_m ≥ 4; top3_share — относительные потери моста "
                "(не ограничены сверху), share_sum_top3 — носитель null 3/K (TZ v1.2, фикс MAJOR-1)"
            ),
        },
        "layers": layers_payload,
        "verdict": verdict,
        "verdict_detail": {
            "pass": [f"L{L}" for L in LAYERS if test_pass.get(L)],
            "fail": [f"L{L}" for L in LAYERS if not test_pass.get(L)],
        },
        "null_registry_refs": ["N2"],
        "null_note": NULL_NOTE,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    from artifact_io import dump_json_atomic  # noqa: E402

    dump_json_atomic(payload, str(OUT))
    print(f"[S3] артефакт: {OUT}", flush=True)

    # ── сводка (числа — из payload; TZ §10) ──
    lines = []
    lines.append("# STRAYED S3 — результат: атрибуция моста по строкам (топ-3)")
    lines.append("")
    lines.append(f"- Скрипт: `experiments/_audit_checks/s3_row_attribution.py` (sha256 "
                 f"`{payload['meta']['script_sha256']}`), git head `{git_head}`, seed {SEED}, "
                 f"n_boot {N_BOOT}, primary_arm = **uniform** (S1B = {s1b_verdict}).")
    lines.append(f"- Машина: `s3_row_attribution` r1. identity: ‖P−I‖_max = {p_max:.3e} (< 1e-9); "
                 f"S1-якорь: max |Δмедианы bridge| = {s1_max_diff:.3e} (< 1e-9); монотонность: "
                 f"{n_mono_viol} нарушений (порог 1e-12).")
    lines.append("- Метрика (TZ §2): топ-3 строки пары с крупнейшим per-row cos; K_m ≥ 4 — "
                 "элижибилити (n_low_mask_pairs per слой); top3_share = (bridge−bridge_rm)/bridge — "
                 "относительные потери моста, НЕ ограничены сверху (bridge_rm < 0 ⇒ > 1).")
    lines.append("- **Null-ориентировки (TZ §4, MAJOR-1):** строго-uniform null top3_share = 0 "
                 "(тестовый порог 0.5); 3/K = 0.0234375 — null/нижняя граница для "
                 "**share_sum_top3** (доля Σcos у 3 СЛУЧАЙНЫХ строк), **НЕ** для top3_share "
                 "(его i.i.d.-null зависит от уровня bridge). Сравнение «top3_share >> 3/K — "
                 "концентрация» не публикуется.")
    lines.append("")
    lines.append("## Primary: same_doc (per слой)")
    lines.append("")
    lines.append("| слой | top3_share [95% CI] (null 0) | share_sum_top3 [95% CI] (null 3/K) | after_removal [95% CI] | test_pass (≥0.5) | n_low_mask | n_nonpos_bridge | n_nonpos_cossum |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for L in LAYERS:
        e = layers_payload[f"L{L}"]["same_doc"]
        t = e["top3_share"]
        s = e["share_sum_top3"]
        a = e["after_removal"]
        lines.append(
            f"| L{L} | {t['median']:.6f} [{t['ci95'][0]:.6f}, {t['ci95'][1]:.6f}] | "
            f"{s['median']:.6f} [{s['ci95'][0]:.6f}, {s['ci95'][1]:.6f}] | "
            f"{a['median']:.6f} [{a['ci95'][0]:.6f}, {a['ci95'][1]:.6f}] | "
            f"{e['test_pass']} | {e['n_low_mask_pairs']} | {e['n_nonpositive_bridge']} | {e['n_nonpositive_cossum']} |"
        )
    lines.append("")
    lines.append("## Диагностика: diff_doc (per слой)")
    lines.append("")
    lines.append("| слой | top3_share [95% CI] | share_sum_top3 [95% CI] | after_removal [95% CI] | n_low_mask |")
    lines.append("|---|---|---|---|---|")
    for L in LAYERS:
        e = layers_payload[f"L{L}"]["diff_doc"]
        t = e["top3_share"]
        s = e["share_sum_top3"]
        a = e["after_removal"]
        lines.append(
            f"| L{L} | {t['median']:.6f} [{t['ci95'][0]:.6f}, {t['ci95'][1]:.6f}] | "
            f"{s['median']:.6f} [{s['ci95'][0]:.6f}, {s['ci95'][1]:.6f}] | "
            f"{a['median']:.6f} [{a['ci95'][0]:.6f}, {a['ci95'][1]:.6f}] | {e['n_low_mask_pairs']} |"
        )
    lines.append("")
    lines.append("## top3_freq — профиль «какие позиции систематически шарнирные» (same_doc)")
    lines.append("")
    for L in LAYERS:
        freq = layers_payload[f"L{L}"]["same_doc"]["top3_freq"]
        order = np.argsort(freq)[::-1]
        top10 = ", ".join(f"pos {i} = {freq[i]:.4f}" for i in order[:10])
        lines.append(f"- L{L}: max = {freq[order[0]]:.4f} (pos {order[0]}); топ-10: {top10}")
    lines.append("")
    lines.append(f"### Verdict: **{verdict}** (test_pass на {n_pass} из 5 слоёв; правило: "
                 f"≥{N_ATTRIB_MIN} из 5 → attributed, r1-правило машины)")
    lines.append("")
    if verdict == "distributed":
        lines.append("Мост распределён по строкам: удаление топ-3 строк не уничтожает ≥50 % "
                     "моста ни на 3+ слоях — нет нескольких «шарнирных» позиций.")
    else:
        lines.append("Мост attributed: на 3+ слоях удаление топ-3 строк уничтожает ≥50 % моста — "
                     "несколько «шарнирных» позиций несут мост.")
    lines.append("")
    lines.append(f"### Нуль: N2 — 1/√D = 0.03125. {NULL_NOTE}")
    lines.append("")
    diffstat = subprocess.run(
        ["git", "diff", "--numstat", "--", "experiments/_audit_checks/s3_row_attribution.py"],
        cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    my_files = [
        "?? experiments/_audit_checks/s3_row_attribution.py",
        "?? results/_audit_checks/s3_row_attribution.json",
        "?? docs/dynamic/STRAYED_S3_RESULT.md",
    ]
    lines.append("### Провенанс")
    lines.append("")
    lines.append(f"git diff --numstat (свои изменения): {diffstat or '— (свои файлы новые)'}")
    lines.append("новые файлы (untracked):")
    for li in my_files:
        lines.append(f"  {li}")
    lines.append("")
    lines.append("Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments.md`, "
                 "`docs/strayed_experiments_TZ.md`) не тронут.")
    lines.append("")
    lines.append("S3_DONE")

    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[S3] сводка: {SUMMARY}", flush=True)
    print(json.dumps({"verdict": verdict,
                      "test_pass": {str(k): v for k, v in test_pass.items()},
                      "top3_share_med": {f"L{L}": payload["layers"][f"L{L}"]["same_doc"]["top3_share"]["median"]
                                         for L in LAYERS}},
                     indent=1, ensure_ascii=False))
    print("S3_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
