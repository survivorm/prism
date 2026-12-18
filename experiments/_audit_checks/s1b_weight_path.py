"""S1B: жив ли весовой путь метрики моста `jacobian_gap` (TZ: docs/dynamic/TZ_STRAYED_S1B.md, v3.2; машина r2).

Вопрос: `jacobian_gap` (prism/model/bridge.py) взвешивает построчные косинусы весами `probs_L`
(`_weighted_cosine_loss`: Σ w_k(1−cos_k), w = probs/Σprobs). Несёт ли взвешивание (и привязка
«токен↔токен») сигнал в gap — двигает ли перестановка весов/токенов gap на ≥3·SE.

Данные (TZ §1): Qwen3.5-0.8B, E (V=248320, D=1024) из HF-кэша; грузятся ТОЛЬКО 3 кэша:
  L18 (jc_a), L19 (jc_b), L23 (jc_b). K=128 токенов/позиция, 4096 позиций = 4 домена ×
  8 документов × 128 позиций (t). H в кэшах НЕ сверять (различны по построению).

Базисы (TZ §3):
  jc_a: J_L = L18 (jc_a), J_S = L19 (jc_b)
  jc_b: J_L = L23 (jc_b), J_S = L18 (jc_a)
E_L = E_S = E (одна модель); кросс-слойная пара — тест чувствительности к весам, не величины моста.

Метрика (TZ §2, fp64-быстрый путь): J_S_target = J_L @ P, P = (E^T E) @ pinv(E^T E) в fp64
(assert ‖P−I‖_max < 1e-9); построчный cos, mask на нулевые нормы, w = P128[mask]/Σ,
gap = Σ_k w_k(1−cos_k). Сверка с официальной jacobian_gap (fp32) на ≥8 позициях:
|diff| < 1e-5, иначе STOP.

Плечи (TZ §4), одна фиксированная перестановка perm(128), seed 0, на все позиции:
  baseline / shuffled_probs / shuffled_tokens / both (оба ≡ baseline, assert < 1e-9).

Bootstrap (TZ §5): formal — юнит = позиция (4096), 2000 ресэмплов, seed 0;
robustness — юнит = документ (32), 2000 ресэмплов, тот же seed.
pass = (delta ≥ 3·se) — только increase; verdict alive ⟺ все 4 (плечо × базис) pass.
signal_present — эмпирический факт: |t| ≥ 3 в любом из 4 формальных контрастов.

Выход: results/_audit_checks/s1b_weight_path.json + docs/dynamic/STRAYED_S1B_RESULT.md
(последняя строка — маркер S1B_DONE). RC=0 без маркера = не выполнено.
"""

from __future__ import annotations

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

CACHE_L18_A = Path("/data/stage/jc_a/exp27b_jcache_L18.pt")
CACHE_L19_B = Path("/data/stage/jc_b/exp27b_jcache_L19.pt")
CACHE_L23_B = Path("/data/stage/jc_b/exp27b_jcache_L23.pt")
MODEL_DIR = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B"
OUT = ROOT / "results" / "_audit_checks" / "s1b_weight_path.json"
SUMMARY = ROOT / "docs" / "dynamic" / "STRAYED_S1B_RESULT.md"
SEED = 0
N_BOOT = 2000
K = 128
N_CROSSCHECK = 8
MODEL_NAME = "Qwen/Qwen3.5-0.8B"

PAIR_NOTE = (
    "кросс-слойные пары, E_L=E_S=E: тест чувствительности к весам, не величины моста; "
    "выбор пар L18↔L19 / L23↔L18 — TZ-уровневый (runbook не предписывает); L18 фигурирует в "
    "обеих парах (якорь jc_a, small jc_b) — базисы не независимы"
)
RULE = (
    "alive ⟺ delta≥3·se для shuffled_probs И shuffled_tokens в каждом базисе (все 4); "
    "односторонне (только increase) — пре-регистрированное правило runbook, не изменено"
)
NULL_REF = (
    "N2: 1/sqrt(D)=0.03125 (пол ПОСТРОЧНОГО векторного косинуса, null_registry.json); "
    "gap_null = 1 − 0.03125 = 0.96875; N2 — нуль на строку (sd одного дро), поправка √n к "
    "среднему по позициям не применялась (per-row конвенция, санкционирована runbook)"
)
NOTE = (
    "одна модель, буквальное E_L≠E_S недостижимо; кросс-слойная пара — задокументированное "
    "отклонение от runbook. При weight_path_dead + signal_present=true — сводка: «веса несут "
    "сигнал, направление противоположно ожиданию runbook» (не «веса не несут сигнал»)"
)
OLD_ARTIFACT_NOTE = (
    "results/_audit_checks/s1b_liveness.json (24.11, слабый прежний протокол: 256 позиций, "
    "3 плеча, двухстороннее правило |Δ|≥3·SE, поле weighted_path_alive) — НЕ сопоставим с "
    "этим критерием, НЕ перегенерировать, НЕ цитировать; его 'real≈0.9225' — взвешенный cos "
    "(bridge), не gap. Новый файл — s1b_weight_path.json (rule 5)"
)


def _script_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _load_embedding() -> torch.Tensor:
    """Матрица эмбеддингов 0.8B из локального safetensors-кэша (fp32)."""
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
    """TZ §2 Шаг 0: P = (E^T E) @ pinv(E^T E) в fp64; assert ‖P−I‖_max < 1e-9."""
    Ed = E.double()
    G = Ed.T @ Ed  # [1024, 1024] fp64
    P = G @ torch.linalg.pinv(G)
    p_max = float((P - torch.eye(1024, dtype=torch.float64)).abs().max())
    assert p_max < 1e-9, f"identity провал: ‖P−I‖_max = {p_max} ≥ 1e-9 (E не в полном ранге?)"
    return P, p_max


def _fast_gap(JL: torch.Tensor, JS: torch.Tensor, probs: torch.Tensor, P: torch.Tensor) -> float:
    """fp64-быстрый gap = Σ_k w_k(1−cos_k); mask на нулевой норм на любой из сторон."""
    JSt = JL.double() @ P
    JSd = JS.double()
    cos = F.cosine_similarity(JSd, JSt, dim=1)
    mask = (JSd.norm(dim=1) > 0) & (JSt.norm(dim=1) > 0)
    if int(mask.sum()) == 0:
        return 1.0  # sentinel, как в официальной jacobian_gap
    w = probs.double()[mask]
    w = w / w.sum()
    return float((w * (1.0 - cos[mask])).sum())


def _arms_for_base(
    JL_cache: dict, JS_cache: dict, P: torch.Tensor, perm: torch.Tensor, D: int
) -> tuple[list[tuple[int, int, int]], dict[str, np.ndarray]]:
    """4 плеча per позиция на кросс-слойной паре (TZ §4). Возвращает keys и per-pos массивы."""
    keys = sorted(set(JL_cache["JR"]) & set(JS_cache["JR"]))
    assert len(keys) >= 4000, f"n_positions = {len(keys)} < 4000 — пересечение кэшей неполное"
    n = len(keys)
    out = {
        "baseline": np.empty(n, dtype=np.float64),
        "shuffled_probs": np.empty(n, dtype=np.float64),
        "shuffled_tokens": np.empty(n, dtype=np.float64),
        "both": np.empty(n, dtype=np.float64),
    }
    for i, k in enumerate(keys):
        JL = JL_cache["JR"][k].float()
        JS = JS_cache["JR"][k].float()
        p = JL_cache["P128"][k].float()  # probs большой (J_L) стороны
        assert JL.shape == (K, D) and JS.shape == (K, D) and p.shape == (K,), (
            f"форма не ({K},{D})/({K},) в {k}: {JL.shape} {JS.shape} {p.shape}"
        )
        out["baseline"][i] = _fast_gap(JL, JS, p, P)
        out["shuffled_probs"][i] = _fast_gap(JL, JS, p[perm], P)
        out["shuffled_tokens"][i] = _fast_gap(JL[perm], JS, p[perm], P)
        out["both"][i] = _fast_gap(JL[perm], JS[perm], p[perm], P)
    both_diff = float(np.abs(out["both"] - out["baseline"]).max())
    assert both_diff < 1e-9, f"both-контроль нарушен: max |gap_both − gap_baseline| = {both_diff} ≥ 1e-9 — баг"
    return keys, out


def _bootstrap_contrast(d_pos: np.ndarray, doc_of: np.ndarray, n_docs: int) -> dict:
    """delta/se/t + doc-робастность (TZ §5). d_pos — per-позиционная разность плеча."""
    delta = float(d_pos.mean())
    rng = np.random.default_rng(SEED)
    n = len(d_pos)
    res = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        pick = rng.choice(n, size=n, replace=True)
        res[b] = d_pos[pick].mean()
    se = float(res.std(ddof=1))
    t = delta / se if se > 0 else 0.0

    rng_doc = np.random.default_rng(SEED)
    res_doc = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        # канонический bootstrap: 32 документа с повторением; позиции выбранного
        # документа идут с кратностью = числом его повторений в выборке
        pickd = rng_doc.choice(n_docs, size=n_docs, replace=True)
        cnt = np.bincount(pickd, minlength=n_docs)
        mult = cnt[doc_of]
        res_doc[b] = (d_pos * mult).sum() / mult.sum()
    se_doc = float(res_doc.std(ddof=1))
    t_doc = delta / se_doc if se_doc > 0 else 0.0

    direction = "increase" if t >= 3 else ("decrease" if t <= -3 else "null")
    return {
        "delta": delta,
        "se": se,
        "t": float(t),
        "direction": direction,
        "pass": bool(delta >= 3 * se),
        "se_doc_bootstrap": se_doc,
        "t_doc_bootstrap": float(t_doc),
    }


def _finite_check(arms: dict[str, np.ndarray]) -> None:
    for name, a in arms.items():
        assert np.isfinite(a).all(), f"NaN/inf в плече {name} — стоп"


def main() -> int:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    E = _load_embedding()
    D = int(E.shape[1])
    P, p_max = _step0_projector(E)

    print(f"[S1B] E: {E.shape} (fp32); P: ‖P−I‖_max = {p_max:.3e}", flush=True)

    for name, path in (("jc_a/L18", CACHE_L18_A), ("jc_b/L19", CACHE_L19_B), ("jc_b/L23", CACHE_L23_B)):
        if not path.exists():
            msg = (f"STOP: нет кэша {path} ({name}) — TZ §9. Поиски: /data/stage/jc_a/ "
                   f"(L6/L12/L18), /data/stage/jc_b/ (L19/L22/L23).")
            SUMMARY.write_text(
                f"# STRAYED S1B — результат\n\n{msg}\n\nS1B_STOP\n", encoding="utf-8"
            )
            raise SystemExit("S1B_STOP: " + msg)
    c18a = torch.load(CACHE_L18_A, map_location="cpu", weights_only=False)
    c19b = torch.load(CACHE_L19_B, map_location="cpu", weights_only=False)
    c23b = torch.load(CACHE_L23_B, map_location="cpu", weights_only=False)
    print("[S1B] кэши загружены (3 файла, L6/L12/L22 не грузятся)", flush=True)

    perm = torch.randperm(K, generator=torch.Generator().manual_seed(SEED))

    # ── базис jc_a: J_L = L18 (jc_a), J_S = L19 (jc_b) ──
    keys_a, arms_a = _arms_for_base(c18a, c19b, P, perm, D)
    _finite_check(arms_a)
    n_a = len(keys_a)
    docs_a = np.asarray([(k[0], k[1]) for k in keys_a], dtype=object)
    uniq_a = sorted({tuple(x) for x in docs_a})
    doc_of_a = np.asarray([uniq_a.index(tuple(x)) for x in docs_a], dtype=np.int64)
    n_docs_a = len(uniq_a)
    print(f"[S1B] base jc_a: n_positions={n_a}, n_docs={n_docs_a}", flush=True)

    # ── кросс-сверка с официальной jacobian_gap (fp32) на ≥8 позициях ──
    diffs = []
    for i in range(min(N_CROSSCHECK, n_a)):
        k = keys_a[i]
        official = jacobian_gap(c18a["JR"][k].float(), c19b["JR"][k].float(), E, E,
                                c18a["P128"][k].float())
        diffs.append(abs(arms_a["baseline"][i] - float(official)))
    max_abs_diff = max(diffs)
    assert max_abs_diff < 1e-5, (
        f"crosscheck провал: max |gap_fast − gap_official| = {max_abs_diff} ≥ 1e-5 — быстрый путь расходится"
    )
    print(f"[S1B] crosscheck: n={len(diffs)}, max_abs_diff = {max_abs_diff:.3e}", flush=True)

    # ── базис jc_b: J_L = L23 (jc_b), J_S = L18 (jc_a) ──
    keys_b, arms_b = _arms_for_base(c23b, c18a, P, perm, D)
    _finite_check(arms_b)
    n_b = len(keys_b)
    docs_b = np.asarray([(k[0], k[1]) for k in keys_b], dtype=object)
    uniq_b = sorted({tuple(x) for x in docs_b})
    doc_of_b = np.asarray([uniq_b.index(tuple(x)) for x in docs_b], dtype=np.int64)
    n_docs_b = len(uniq_b)
    print(f"[S1B] base jc_b: n_positions={n_b}, n_docs={n_docs_b}", flush=True)

    def _contrast_block(arms: dict[str, np.ndarray], doc_of: np.ndarray, n_docs: int) -> dict:
        return {
            "shuffled_probs": _bootstrap_contrast(arms["shuffled_probs"] - arms["baseline"],
                                                  doc_of, n_docs),
            "shuffled_tokens": _bootstrap_contrast(arms["shuffled_tokens"] - arms["baseline"],
                                                   doc_of, n_docs),
            "both": _bootstrap_contrast(arms["both"] - arms["baseline"], doc_of, n_docs),
        }

    def _arms_means(arms: dict[str, np.ndarray]) -> dict:
        return {name: float(a.mean()) for name, a in arms.items()}

    ds_a = _contrast_block(arms_a, doc_of_a, n_docs_a)
    ds_b = _contrast_block(arms_b, doc_of_b, n_docs_b)

    contrasts4 = [
        ("shuffled_probs", "jc_a", ds_a["shuffled_probs"]),
        ("shuffled_probs", "jc_b", ds_b["shuffled_probs"]),
        ("shuffled_tokens", "jc_a", ds_a["shuffled_tokens"]),
        ("shuffled_tokens", "jc_b", ds_b["shuffled_tokens"]),
    ]
    passes = {f"{n}|{b}": c["pass"] for n, b, c in contrasts4}
    verdict = "weight_path_alive" if all(passes.values()) else "weight_path_dead"
    signal_present = any(abs(c["t"]) >= 3 for _, _, c in contrasts4)

    print(f"[S1B] verdict = {verdict}, signal_present = {signal_present}", flush=True)

    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()

    payload = {
        "meta": {
            "script_sha": _script_sha(),
            "seed": SEED,
            "n_boot": N_BOOT,
            "n_positions": int(n_a),
            "n_docs": int(n_docs_a),
            "sources": [
                f"{CACHE_L18_A} (J_L(basis jc_a) И J_S(basis jc_b) — один и тот же файл)",
                str(CACHE_L19_B),
                str(CACHE_L23_B),
                str(MODEL_DIR),
            ],
            "model": MODEL_NAME,
            "D": D,
            "K": K,
            "identity": {"p_max_abs_diff": p_max, "passed": bool(p_max < 1e-9)},
            "crosscheck": {
                "n_pos": int(len(diffs)),
                "max_abs_diff_vs_jacobian_gap": float(max_abs_diff),
            },
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok",
            "git_head": git_head,
            "pair_note": PAIR_NOTE,
            "machine": "s1b_weight_path",
            "machine_subrevision": "r2",
            "machine_note": (
                "r1 (первый прогон, script_sha d519696f… — закреплён в results/_audit_checks/"
                "s1b_weight_path_r1.json; вердикт weight_path_dead) → r2 (этот артефакт): правки "
                "внешнего ревью (docs/dynamic/S1B_artifact_review.md, VERDICT: REVISE) — MINOR-1 "
                "doc-бутстрап с кратностью (канонический resample с повторением; se_doc/t_doc "
                "изменились, formal и вердикт — нет), NIT-2 контролируемый STOP при отсутствии "
                "кэшей, NIT-3 константы K/D в assert. Численные ветки r1→r2 не менялись; "
                "формальные числа r2 должны совпадать с r1 (детерминированный прогон)"
            ),
        },
        "bases": {
            "jc_a": {"J_L": "L18", "J_S": "L19",
                     "arms": _arms_means(arms_a), "delta_sigma": ds_a},
            "jc_b": {"J_L": "L23", "J_S": "L18",
                     "arms": _arms_means(arms_b), "delta_sigma": ds_b},
        },
        "verdict": verdict,
        "signal_present": bool(signal_present),
        "rule": RULE,
        "null_ref": NULL_REF,
        "note": NOTE,
        "old_artifact_note": OLD_ARTIFACT_NOTE,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    from artifact_io import dump_json_atomic  # noqa: E402

    dump_json_atomic(payload, str(OUT))
    print(f"[S1B] артефакт: {OUT}", flush=True)

    # ── сводка (числа — из payload/артефакта) ──
    def _row(name, c) -> str:
        return (f"| {name} | {c['delta']:+.6f} | {c['se']:.6f} | {c['t']:+.2f} | "
                f"{c['direction']} | {'PASS' if c['pass'] else 'fail'} | "
                f"{c['se_doc_bootstrap']:.6f} | {c['t_doc_bootstrap']:+.2f} |")

    lines = []
    lines.append("# STRAYED S1B — результат: жив ли весовой путь `jacobian_gap`")
    lines.append("")
    lines.append(f"- Скрипт: `experiments/_audit_checks/s1b_weight_path.py` (sha256 "
                 f"`{payload['meta']['script_sha']}`), git head `{git_head}`, seed {SEED}, "
                 f"n_boot {N_BOOT}.")
    lines.append(f"- Данные: 3 кэша (L18 jc_a, L19 jc_b, L23 jc_b), {n_a} позиций × K=128, "
                 f"{n_docs_a} документов; E_L=E_S=E (одна модель, кросс-слойные пары).")
    lines.append(f"- identity: ‖P−I‖_max = {p_max:.3e} (< 1e-9, passed=true); crosscheck: "
                 f"n={len(diffs)}, max |gap_fast − gap_official| = {max_abs_diff:.3e} (< 1e-5).")
    lines.append("")
    lines.append(f"## Вердикт: **{verdict}**, signal_present = **{signal_present}**")
    lines.append("")
    lines.append(f"Правило: {RULE}")
    lines.append("")
    lines.append(f"Машина: `s1b_weight_path` r2 (script sha `{payload['meta']['script_sha']}`). "
                 f"r1 (первый прогон, sha `d519696f…`) заархивирован: "
                 f"`results/_audit_checks/s1b_weight_path_r1.json` — тот же вердикт; r2 = правки "
                 f"внешнего ревью (MINOR-1: doc-бутстрап с кратностью — se_doc/t_doc изменились; "
                 f"NIT-2/NIT-3 — контролируемый STOP и константы; численные ветки не тронуты).")
    lines.append("")
    lines.append("### 8 arm-чисел (средний gap per плечо/bазис)")
    lines.append("")
    lines.append("| базис | arm | gap (mean) |")
    lines.append("|---|---|---|")
    for b in ("jc_a", "jc_b"):
        for arm in ("baseline", "shuffled_probs", "shuffled_tokens", "both"):
            lines.append(f"| {b} ({payload['bases'][b]['J_L']}→{payload['bases'][b]['J_S']}) "
                         f"| {arm} | {payload['bases'][b]['arms'][arm]:.6f} |")
    lines.append("")
    lines.append("### Delta/SE per плечо (formal — юнит=позиция; doc — юнит=документ)")
    lines.append("")
    lines.append("| контраст | delta | se | t | direction | pass | se_doc | t_doc |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for b in ("jc_a", "jc_b"):
        for arm in ("shuffled_probs", "shuffled_tokens", "both"):
            lines.append(_row(f"{b} / {arm}", payload["bases"][b]["delta_sigma"][arm]))
    lines.append("")
    lines.append("### Направление")
    lines.append("")
    for n, b, c in contrasts4:
        lines.append(f"- {b} / {n}: t = {c['t']:+.2f} ({c['direction']}) — "
                     f"{'gap растёт' if c['t'] > 0 else 'gap падает' if c['t'] < 0 else 'нет сдвига'}")
    if verdict == "weight_path_dead" and signal_present:
        tstr = ", ".join(f"{n}|{b}: t={c['t']:+.2f}" for n, b, c in contrasts4)
        lines.append("")
        lines.append(f"**веса несут сигнал, направление противоположно ожиданию runbook ({tstr})**")
    lines.append("")
    lines.append(f"### Нуль: {NULL_REF}")
    lines.append("")
    for b in ("jc_a", "jc_b"):
        bl = payload["bases"][b]["arms"]["baseline"]
        lines.append(f"- baseline {b} = {bl:.6f} vs gap_null = 0.96875: "
                     f"{'baseline ≪ пола (когерентные слои — мост несёт сигнал)' if bl < 0.96875 else 'baseline ≥ пола (сдвиг)'}")
    lines.append("")
    lines.append("### Провенанс")
    lines.append("")
    diffstat = subprocess.run(
        ["git", "diff", "--numstat", "--", "experiments/_audit_checks/s1b_weight_path.py"],
        cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    my_files = [
        "?? experiments/_audit_checks/s1b_weight_path.py",
        "?? results/_audit_checks/s1b_weight_path.json",
        "?? results/_audit_checks/s1b_weight_path_r1.json",
        "?? docs/dynamic/STRAYED_S1B_RESULT.md",
    ]
    lines.append(f"git diff --numstat (свои изменения): {diffstat or '— (свои файлы новые)'}")
    lines.append("новые файлы (untracked):")
    for li in my_files:
        lines.append(f"  {li}")
    lines.append("")
    lines.append("Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments*.md`) не тронут.")
    lines.append("")
    lines.append("S1B_DONE")

    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[S1B] сводка: {SUMMARY}", flush=True)
    # проверка провенанса: свои файлы — untracked (git status после записи сводки)
    st = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout
    st_untracked = {li.split()[1] for li in st.splitlines() if li.startswith("??")}
    for f in ("experiments/_audit_checks/s1b_weight_path.py",
              "results/_audit_checks/s1b_weight_path.json",
              "results/_audit_checks/s1b_weight_path_r1.json",
              "docs/dynamic/STRAYED_S1B_RESULT.md"):
        assert f in st_untracked, f"провенанс: {f} не в untracked — что-то изменилось"
    print(json.dumps({"verdict": verdict, "signal_present": signal_present,
                      "passes": passes,
                      "arms": {b: payload["bases"][b]["arms"] for b in ("jc_a", "jc_b")}},
                     indent=1, ensure_ascii=False))
    print("S1B_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
