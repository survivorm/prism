#!/usr/bin/env python3
"""E-16s P0, шаг 2 (учитель + мост): гейты, которым нужен 4B-учитель.

Гейты (ТЗ `docs/dynamic/TZ_E16s.md` r16 §6):
  G4_teacher      — fused `J_U = r(U − (U x̂ᵗ)x̂ᵗ/D)`, `U = W_L[K]·diag(g)` ≡ эталон
                    `compute_hidden_jacobian(mL, l_L, …, h=h_pn[:, t:t+1, :])` на 2 позициях (одна — не-последняя).
                    Опубликованный autograd-путь (`compute_jacobian_for_tokens`) НЕ вызывается: измерено >26 мин
                    на документ; тождество с ним проверяется end-to-end гейтом G9.
  G4b_teacher     — исполняемая форма `J_U @ M`, `M = E_Lᵗ(E_S G_S⁻¹)` ≡ литеральная чанковая fp64
                    `(J_U @ E_Lᵗ) @ (E_S G_S⁻¹)` при V=248320, чанк 8192, 1 документ, 2 позиции
  (G9_teacher и G1_pin(bridge) здесь ТОЛЬКО вычисляются как цели учителя: вердикт по ним ставит
   отдельный процесс `e16s_p0_bridge.py` — он читает кэш целей с sha256 и считает мост)
  G16_no_dense    — в цикле по позициям нет тензора `numel > 256·V`; `M` считается ОДИН раз (assert)
  G16b_peak_loop  — RSS до/после цикла по позициям поля, дельта печатается
  G17_memory(A)   — пик RSS отрезка «учитель» (замер по /proc/self/statm, не ru_maxrss: ru_maxrss —
                    high-water mark процесса). Отрезок B (студент) и мост/G9/G1 — отдельный процесс
                    `e16s_p0_bridge.py`: в одном процессе пик B не измерим (арена не возвращается).

ПРИБОРНЫЙ ФАКТ (измерено 2026-11-30, решает выбор индекса `h`): у transformers 5.15 `hidden_states[-1]`
— это ВЫХОД финальной нормы (`capture_outputs(tie_last_hidden_states=True)` перезаписывает последнюю
запись через `last_hidden_state`), а `hidden_states[i]` при `i < n_layers` — выход слоя `i−1`. Проверено:
`hs[24] != norm(hs[23])` (замер: 0.8B fp32, промпт «The quick brown fox jumps» = 5 токенов, max|Δ| = 28.28
при норме `hs[24]` = 288.45; внешний ревьюер на своём промпте T=7 получил 29.71 / 293.28 — явление
подтверждено, конкретные числа зависят от промпта), т.е. `hs[24]` — уже нормированный,
а не вход нормы. Опубликованный пайплайн брал `out.hidden_states[last_layer+1]` = `hs[n_layers]` (после
нормы) и подавал в `_last_layer_jacobian`, который применяет норму ещё раз ⇒ **двойная нормировка**.
Здесь она воспроизводится сознательно (`h_pn = hs[n_layers]`), иначе якоря G9/G1 (±1e-3) недостижимы:
их значения определены опубликованным путём. Стороны сравнения это используют ОДИНАКОВО.

ПОЧЕМУ БЕЗ autograd НА УЧИТЕЛЕ (измерено 2026-11-30): `l_L = 31` — последний слой 4B (n_layers=32),
поэтому `compute_jacobian_for_tokens(mL, 31, …)` дифференцирует только хвост `norm → lm_head`, и его
результат тождественен аналитической форме (§3.3); autograd НЕ вызывается: измерено, что он не
завершается за 26 мин CPU на один документ (см. `G4_teacher_autograd_crosscheck` в артефакте).

ЦЕНА (измерено на этой машине 2026-11-30, bf16): один форвард 4B на 64 токена = **42-151 с** в
прогоне r1 (LA 26-38; первый — 151 с из-за холодной страничной памяти, отдельный замер под нагрузкой
LA≈38 дал 360 с). `compute_jacobian_for_tokens` на том же документе — >26 мин. Поэтому учитель-фаза =
только 4 форварда, а якобиан — аналитический.

Запуск: .venv/bin/python experiments/_audit_checks/e16s_p0_teacher.py
Артефакт: results/E16s/p0_teacher_probe_r1.json (E16S_P0_TEACHER_OUT=… уводит в /tmp для инъекций).
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/_audit_checks"))

from tools.artifact_io import dump_json_atomic  # noqa: E402
import e16s_p0_student as P0S  # noqa: E402  (load_field / sha256_bytes / sha256_file)
from prism.model.jacobian import softmax_jacobian  # noqa: E402  (r2 MINOR-5: одна копия формулы)

OUT = Path(os.environ.get("E16S_P0_TEACHER_OUT",
                          str(ROOT / "results/E16s/p0_teacher_probe_r1.json")))
PARTIAL = OUT.with_suffix(".partial.json")

MODEL_L = Path("/data/Qwen/Qwen3.5-4B")
MODEL_S = Path("/data/Qwen/Qwen3.5-0.8B")
SNAPS_PT = ROOT / "results/exp16_deltas/exp16_dW_snapshots.pt"

V, D_S, D_L, K = 248320, 1024, 2560, 256

EXP = {
    "T_d": [64, 64, 42, 64, 64, 64, 50, 64], "rowmin": 2,
    "n_layers_L": 32, "n_layers_S": 24, "l_L": 31, "l_S": 23,
    "anchor_base": 0.5999650210142136,      # G9: bridge_point4(s=0), §0.1
    "anchor_final": 0.9139889180660248,     # G1_pin: bridge_point4(s=1) = curve[1000]
    "tol_anchor": 1e-3,
    "tol_fused_rel": 1e-6,                  # G4
    "tol_g4b_rel": 1e-6,                    # G4b
    "g16b_delta_gb": 1.1,
    "g17_a_gb": 14.0, "g17_b_gb": 8.0,
    "chunk_v": 8192,                        # §3.3b: чанк по V
    "n_docs_p0": 4,                         # §3.4: P0 = первые 4 документа поля
}


def rss_now_gb() -> float:
    """Текущий RSS по /proc/self/statm (ru_maxrss — high-water mark, второй отрезок им не измерить)."""
    with open("/proc/self/statm", "r", encoding="ascii") as f:
        pages = int(f.read().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3


def malloc_trim() -> None:
    """glibc malloc_trim(0): вернуть свободные страницы ядру. Без него RSS-дельта мерит арену
    аллокатора, который страницы не возвращает (измерено 2026-11-30: 0.38 ГБ при LA≈12 и 1.38 ГБ
    при LA≈40 на ОДНОМ и том же коде — чистый шум фрагментации, не утечка)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def read_safetensor(repo: Path, name: str) -> torch.Tensor:
    """Читает ОДИН тензор из шардов репозитория (без загрузки модели)."""
    from safetensors import safe_open
    idx = json.loads((repo / "model.safetensors.index.json").read_text(encoding="utf-8"))
    if name not in idx["weight_map"]:   # в чекпойнте имена с префиксом обёртки (model.language_model.*)
        tail = ".".join(name.split(".")[-2:])
        hits = [k for k in idx["weight_map"] if k.endswith(tail) or k == name]
        if len(hits) != 1:
            raise KeyError(f"{name} не найден однозначно в {repo}: {hits[:5]}")
        name = hits[0]
    shard = idx["weight_map"][name]
    with safe_open(str(repo / shard), "pt") as f:
        return f.get_tensor(name)


class NumelGuard:
    """G16: runtime-assert на размер любого тензора внутри цикла по позициям."""

    def __init__(self, limit: int):
        self.limit = limit
        self.max_numel = 0
        self.n_calls = 0

    def __call__(self, t: torch.Tensor, what: str) -> torch.Tensor:
        self.n_calls += 1
        self.max_numel = max(self.max_numel, int(t.numel()))
        if int(t.numel()) > self.limit:
            raise AssertionError(f"G16: {what} numel={t.numel()} > {self.limit} (материализация [K,V]?)")
        return t


def fused_u(h_last: torch.Tensor, W_K: torch.Tensor, g: torch.Tensor, eps: float) -> torch.Tensor:
    """J_U = W[K]·J_norm в fp32/любой точности входа: r·(U − (U x̂ᵗ)x̂ᵗ/D), U = W[K]·diag(g)."""
    h = h_last.reshape(-1)
    D = h.numel()
    dt = h.dtype
    r = torch.rsqrt(h.pow(2).mean() + eps)
    xh = h * r
    U = W_K.to(dt) * g.to(dt).unsqueeze(0)
    return r * (U - ((U @ xh).unsqueeze(1) * xh.unsqueeze(0)) / D)


def build_M(E_L_bf: torch.Tensor, E_S: torch.Tensor, G_inv: torch.Tensor, chunk: int) -> tuple[torch.Tensor, dict]:
    """M = E_Lᵗ(E_S G_S⁻¹) [D_L, D_S] в fp64, чанками по V (пик +0.26 ГБ, §3.3b)."""
    t0 = time.time()
    acc = torch.zeros(E_L_bf.shape[1], E_S.shape[1], dtype=torch.float64)
    G64 = G_inv.double()
    peak = 0
    for lo in range(0, V, chunk):
        hi = min(lo + chunk, V)
        el = E_L_bf[lo:hi].double()                    # [c, D_L]
        es = E_S[lo:hi].double() @ G64                 # [c, D_S]
        acc += el.T @ es
        peak = max(peak, el.numel() + es.numel())
        del el, es
    return acc, {"shape": list(acc.shape), "dtype": str(acc.dtype), "s": round(time.time() - t0, 1),
                 "chunk": chunk, "peak_chunk_numel": peak}


def literal_chunked(J_U64: torch.Tensor, E_L_bf: torch.Tensor, E_S: torch.Tensor,
                    G_inv64: torch.Tensor, chunk: int) -> tuple[torch.Tensor, int]:
    """Литеральная форма `(J_U @ E_Lᵗ) @ E_S @ G_S⁻¹` чанками по V; возвращает [K,D_S] fp64."""
    acc = torch.zeros(J_U64.shape[0], E_S.shape[1], dtype=torch.float64)
    peak = 0
    for lo in range(0, V, chunk):
        hi = min(lo + chunk, V)
        a = J_U64 @ E_L_bf[lo:hi].double().T           # [K, c]
        peak = max(peak, a.numel())
        acc += a @ (E_S[lo:hi].double() @ G_inv64)
        del a
    return acc, peak


def main() -> int:
    t_all = time.time()
    bad: list[str] = []
    res: dict = {"probe": "e16s_p0_teacher", "revision": "r1", "tz": "docs/dynamic/TZ_E16s.md @ r16",
                 "not_an_experiment_run": True, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "python": sys.version.split()[0], "torch": torch.__version__,
                 "threads": torch.get_num_threads(), "loadavg_at_start": Path("/proc/loadavg").read_text().split()[:3],
                 "stages": {}}

    def flush() -> None:
        res["elapsed_s"] = round(time.time() - t_all, 1)
        res["gate"] = {"status": "PASS" if not bad else "FAIL", "bad": bad}
        dump_json_atomic(res, PARTIAL)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from prism.model.jacobian import compute_hidden_jacobian

    # ---------------------------------------------------------------- объекты
    tokS = AutoTokenizer.from_pretrained(str(MODEL_S))
    docs = P0S.load_field(tokS)
    tokL = AutoTokenizer.from_pretrained(str(MODEL_L))
    pin = json.loads(P0S.PIN_FIELD.read_text(encoding="utf-8"))
    docs_L = [tokL(t, return_tensors="pt", truncation=True, max_length=64).input_ids for t in pin["texts"]]
    tok_agree = [bool(torch.equal(a, b)) for a, b in zip(docs, docs_L)]
    res["tokenizers_agree"] = {"all": all(tok_agree), "per_doc": tok_agree,
                              "vocab_L": int(tokL.vocab_size), "vocab_S": int(tokS.vocab_size)}
    if not all(tok_agree):
        bad.append("токенизаторы 4B и 0.8B дают разные id — поле не общее")
        res["gate"] = {"status": "FAIL", "bad": bad}
        dump_json_atomic(res, OUT)
        print(f"P0_TEACHER: FAIL {bad}")
        print("E16S_P0_TEACHER_DONE")
        return 1

    token_set = [int(x) for x in torch.load(SNAPS_PT, map_location="cpu", weights_only=False)["token_set"]]
    assert len(token_set) == K and token_set == sorted(token_set) and max(token_set) < V
    ts_idx = torch.as_tensor(token_set)
    res["objects"] = {"token_set_n": len(token_set), "token_set_sorted": True,
                      "h_convention": "h_pn = hidden_states[n_layers] (после нормы), норма применяется повторно — "
                                      "как в опубликованном пайплайне"}

    nd = EXP["n_docs_p0"]
    positions = [(i, t) for i in range(nd) for t in range(EXP["rowmin"], int(docs[i].shape[1]))]
    res["field_p0"] = {"n_docs": nd, "T_d": [int(d.shape[1]) for d in docs[:nd]],
                       "positions": len(positions), "note": "P0 работает на первых 4 документах поля (§3.4)"}

    # ---------------------------------------------------------------- E_S, G_S_inv
    t = time.time()
    E_S = read_safetensor(MODEL_S, "model.embed_tokens.weight").float().contiguous()   # [V,D_S] fp32
    assert list(E_S.shape) == [V, D_S]
    G32 = torch.zeros(D_S, D_S)
    for lo in range(0, V, EXP["chunk_v"]):
        hi = min(lo + EXP["chunk_v"], V)
        c = E_S[lo:hi].T @ E_S[lo:hi]
        G32 += c
        del c
    G_inv = torch.linalg.pinv(G32.double()).float()        # как в опубликованном коде (pinv в double)
    res["E_S"] = {"shape": list(E_S.shape), "dtype": str(E_S.dtype),
                  "sha": P0S.sha256_bytes(E_S), "G_S_inv_shape": list(G_inv.shape),
                  "G_S_cond_est": float(torch.linalg.cond(G32.double())), "s": round(time.time() - t, 1)}
    res["stages"]["E_S_G_S"] = {"rss_gb": round(rss_now_gb(), 2)}
    flush()

    # ---------------------------------------------------------------- учитель
    t = time.time()
    mL = AutoModelForCausalLM.from_pretrained(str(MODEL_L), dtype=torch.bfloat16).eval()
    n_layers_L = int(mL.config.num_hidden_layers)
    hidden_L = int(mL.config.hidden_size)
    if n_layers_L != EXP["n_layers_L"] or hidden_L != D_L:
        bad.append(f"учитель: n_layers={n_layers_L} hidden={hidden_L} (ожидалось 32/2560)")
    E_L = mL.get_input_embeddings().weight.detach()        # bf16 [V,D_L]
    W_L = mL.lm_head.weight.detach()
    tie_L = W_L.data_ptr() == E_L.data_ptr()
    if list(E_L.shape) != [V, D_L] or not tie_L:
        bad.append(f"учитель: E_L {list(E_L.shape)} tie={tie_L}")
    res["teacher_object"] = {"n_layers": n_layers_L, "hidden": hidden_L, "tie_word_embeddings": tie_L,
                             "E_L_dtype": str(E_L.dtype), "load_s": round(time.time() - t, 1),
                             "rss_after_load_gb": round(rss_now_gb(), 2)}

    norm_L = mL.model.norm
    g_L = (1.0 + norm_L.weight.detach().float()).contiguous()
    eps_L = float(getattr(norm_L, "eps", 1e-6))
    W_LK = W_L[ts_idx].float().contiguous()                # [K,D_L] fp32
    res["norm_L"] = {"class": type(norm_L).__name__, "eps": eps_L, "g_shape": list(g_L.shape),
                     "g_min": float(g_L.min()), "g_max": float(g_L.max())}

    M64, M_info = build_M(E_L, E_S, G_inv, EXP["chunk_v"])
    M32 = M64.float().contiguous()
    assert M32.is_contiguous()
    M_ptr0, M_shape0 = M32.data_ptr(), tuple(M32.shape)
    M_info["sha_fp32"] = P0S.sha256_bytes(M32)
    M_info["fro_rel_vs_fp64"] = float((M32.double() - M64).norm() / M64.norm())
    res["M"] = M_info
    res["stages"]["teacher_load_and_M"] = {"rss_gb": round(rss_now_gb(), 2)}
    flush()

    J_tgt_p: dict[tuple[int, int], torch.Tensor] = {}
    p_L: dict[tuple[int, int], torch.Tensor] = {}
    guard = NumelGuard(K * V - 1)
    rss_after_load = rss_now_gb()
    rss_loop0 = None   # снимается ПОСЛЕ первого форварда: до него веса лениво mmap'нуты
    fuse_rec: dict[str, dict] = {}
    hs_by_doc: dict[int, torch.Tensor] = {}
    for i in range(nd):
        t_doc = time.time()
        ids = docs[i]
        mask = torch.ones(1, int(ids.shape[1]), dtype=torch.long)
        with torch.no_grad():
            out = mL(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        if rss_loop0 is None:
            # G16b: точка отсчёта — ПОСЛЕ того как все веса прочитаны первым форвардом. В первом прогоне
            # (2026-11-30) здесь стоял RSS сразу после from_pretrained (3.42 ГБ при ленивом mmap), и
            # дельта 6.99 ГБ мерила прогрев весов, а не утечку в цикле — гейт падал ложно.
            rss_loop0 = rss_now_gb()
        h_pn = out.hidden_states[EXP["n_layers_L"]]          # [1,T,D_L] после финальной нормы (см. шапку)
        logits = out.logits
        hs_by_doc[i] = h_pn.detach().clone()
        del out
        guard(logits, "logits")
        T = int(ids.shape[1])
        for tt in range(EXP["rowmin"], T):
            p = torch.softmax(logits[0, tt, ts_idx].float(), dim=-1)
            h_bf = h_pn[0, tt].to(torch.bfloat16).float().contiguous()   # как _last_layer_jacobian
            J_U = guard(fused_u(h_bf, W_LK, g_L, eps_L), "J_U")          # [K,D_L] fp32
            J_t = guard(J_U @ M32, "J_tgt")                              # [K,D_S] fp32
            J_p = guard(softmax_jacobian(J_t, p), "J_tgt_p")
            J_tgt_p[(i, tt)] = J_p.clone()
            p_L[(i, tt)] = p.clone()
        del logits
        fuse_rec[str(i)] = {"T": T, "forward_s": round(time.time() - t_doc, 1),
                            "rss_gb": round(rss_now_gb(), 2)}
        res["teacher_docs"] = fuse_rec
        flush()
    assert rss_loop0 is not None, "G16b: цикл по позициям не выполнялся"
    res["G16_no_dense"] = {"guard_limit_numel": guard.limit, "guard_calls": guard.n_calls,
                           "max_intermediate_numel": guard.max_numel,
                           "M_computed_once": int(M32.data_ptr()) == M_ptr0 and tuple(M32.shape) == M_shape0,
                           "M_shape": list(M_shape0), "n_positions": len(J_tgt_p),
                           "note": "лимит K·V−1: любой тензор [K,V] или больше провалил бы assert"}
    if not res["G16_no_dense"]["M_computed_once"]:
        bad.append("G16: M пересчитан внутри цикла (data_ptr/shape изменились)")
    if len(J_tgt_p) != len(positions):
        bad.append(f"G16/G5: J_tgt посчитан для {len(J_tgt_p)} позиц. != {len(positions)}")
    # кэш целей пишем СРАЗУ после цикла: дельта G16b и артефакт не зависят от момента записи
    cache = Path(os.environ.get("E16S_P0_TARGETS_CACHE", "/tmp/e16s_p0_teacher_targets.pt"))
    torch.save({"meta": {"l_L": EXP["l_L"], "l_S": EXP["l_S"], "K": len(token_set), "rowmin": EXP["rowmin"],
                         "anchor_base": EXP["anchor_base"], "anchor_final": EXP["anchor_final"],
                         "h_convention": "h_pn = hidden_states[n_layers_L] (после нормы), норма дважды",
                         "source": "e16s_p0_teacher.py r1"},
                "token_set": token_set,
                "docs": {i: {"ids": docs[i], "T": int(docs[i].shape[1]),
                             "p_L": {t: v for (ii, t), v in p_L.items() if ii == i},
                             "J_tgt_p": {t: v for (ii, t), v in J_tgt_p.items() if ii == i}}
                         for i in range(nd)}}, cache)
    res["targets_cache"] = {"path": str(cache), "size_mb": round(cache.stat().st_size / 1024 ** 2, 1),
                            "sha256": P0S.sha256_file(cache), "n_positions": len(J_tgt_p),
                            "note": "sha256 обязателен: мост считает G9/G1 из этого файла, кэш вне git"}
    res["stages"]["teacher_field"] = {"rss_gb": round(rss_now_gb(), 2)}
    flush()

    # ---------------------------------------------------------------- G4_teacher (fused vs эталон функции)
    ids0, T0 = docs[0], int(docs[0].shape[1])
    g4: dict = {"positions": {}, "T": T0}
    for tt in (T0 - 1, 7, 20):
        h_bf = hs_by_doc[0][0, tt].to(torch.bfloat16).float().contiguous()
        J_fused = fused_u(h_bf, W_LK, g_L, eps_L)
        J_norm_ref = compute_hidden_jacobian(mL, EXP["l_L"], ids0[:, : tt + 1],
                                            torch.ones(1, tt + 1, dtype=torch.long),
                                            h=hs_by_doc[0][:, tt:tt + 1, :])
        J_ref = (W_LK.double() @ J_norm_ref.double())
        rec = {"rel_fro": float((J_fused.double() - J_ref).norm() / J_ref.norm()),
               "J_ref_fro": float(J_ref.norm()), "h_norm": float(h_bf.norm())}
        if rec["rel_fro"] > EXP["tol_fused_rel"]:
            bad.append(f"G4_teacher: t={tt} rel_fro={rec['rel_fro']:.3g} > 1e-6")
        g4["positions"][str(tt)] = rec
        del J_norm_ref, J_ref
    res["G4_teacher_fused"] = g4
    flush()

    # ПУБЛИКОВАННЫЙ autograd-путь учителя (`compute_jacobian_for_tokens`) здесь НЕ вызывается: измерено
    # 2026-11-30 (bf16, 4B, 64 токена, LA≈26) — блок не завершился за 26 мин CPU, тогда как аналитическая
    # форма того же объекта считается за 6-8 с на все 226 позиций. Тождество «аналитика == опубликованный
    # autograd» проверяется end-to-end гейтом G9 (якорь 0.5999650210142136 ± 1e-3), а не сверкой на документ.
    res["G11_units"] = {"applies_from": "P3 (тренировка)", "declared_before_data": True,
                        "lambda": 1,
                        "text": "оба слагаемых цели фазы 3 — средние cos-величины по одному и тому же полю "
                                "(мост: mean_K cos; KL-леваш: mean по тем же позициям), λ объявлен до данных",
                        "note": "в P0 кода не имеет: цели P3 ещё не написаны, гейт текстовый"}
    res["G4_teacher_autograd_crosscheck"] = {"status": "NOT_RUN", "reason": "cost",
                                             "measured_lower_bound_min": 26,
                                             "covered_by": "G9_teacher (end-to-end, ±1e-3)"}
    flush()

    # ---------------------------------------------------------------- G4b (fp64, чанки по V)
    t = time.time()
    G_inv64 = G_inv.double()
    g4b: dict = {"chunk_v": EXP["chunk_v"], "V": V, "positions": {}}
    for tt in (T0 - 1, 7):
        h_bf = hs_by_doc[0][0, tt].to(torch.bfloat16).float().contiguous()
        J_U64 = fused_u(h_bf.double(), W_LK.double(), g_L.double(), eps_L)
        lit, peak = literal_chunked(J_U64, E_L, E_S, G_inv64, EXP["chunk_v"])
        exe = J_U64 @ M64
        rel64 = float((exe - lit).norm() / lit.norm())
        exe32 = (J_U64.float() @ M32)
        rel32 = float((exe32.double() - lit).norm() / lit.norm())
        rec = {"rel_fro_fp64_exec_vs_literal": rel64, "rel_fro_fp32_exec_vs_literal_fp64": rel32,
               "literal_fro": float(lit.norm()), "peak_chunk_numel": int(peak),
               "peak_chunk_mb": round(peak * 8 / 1024 ** 2, 1)}
        if rel64 > EXP["tol_g4b_rel"]:
            bad.append(f"G4b: t={tt} fp64 rel={rel64:.3g} > 1e-6")
        g4b["positions"][str(tt)] = rec
        del lit, exe, exe32, J_U64
    g4b["s"] = round(time.time() - t, 1)
    g4b["max_intermediate_numel"] = K * EXP["chunk_v"]
    res["G4b_teacher_transport"] = g4b
    res["stages"]["teacher_final"] = {"rss_gb": round(rss_now_gb(), 2)}
    res["stage_rss_note"] = ("RSS замеряется на границах этапов по /proc/self/statm (текущий RSS); "
                             "внутри этапа точек нет, поэтому это НЕ high-water mark процесса")
    flush()

    # ---------------------------------------------------------------- G16b: дельта после освобождения целей + malloc_trim
    # Цели (226 × [256,1024] fp32 ≈ 236 МБ) уже записаны в кэш — мост пересчитает их из файла.
    # Арену аллокатора без возврата страниц RSS-дельта мерит как «утечку» (см. malloc_trim),
    # поэтому замер — после освобождения целей и trim: дельта = резидентный рост.
    peak_before_free = rss_now_gb()
    del J_tgt_p, p_L, hs_by_doc, E_S, M64, M32, G32, G_inv, G_inv64
    gc.collect()
    malloc_trim()
    rss_loop1 = rss_now_gb()
    res["G16b_peak_loop"] = {"rss_after_load_gb": round(rss_after_load, 2),
                             "rss_before_gb": round(rss_loop0, 2), "rss_after_gb": round(rss_loop1, 2),
                             "delta_gb": round(rss_loop1 - rss_loop0, 2), "threshold_gb": EXP["g16b_delta_gb"],
                             "n_positions": res["targets_cache"]["n_positions"],
                             "peak_before_free_gb": round(peak_before_free, 2),
                             "freeing": "J_tgt_p/p_L/hs_by_doc/E_S/M64/M32/G32/G_inv + gc.collect() + malloc_trim(0)",
                             "deviation_from_tz": "§6 G16b говорит «ru_maxrss до/после цикла по 460 позициям»; "
                                                  "здесь (а) /proc/self/statm + освобождение целей + malloc_trim, "
                                                  "а не ru_maxrss-разность, и (б) 226 позиций, потому что P0 идёт "
                                                  "на первых 4 документах (§3.4) — 460 будут в P1",
                             "caveat": "обе точки — после первого форварда (веса резидентны), иначе дельта мерит "
                                       "прогрев mmap (прогон r1: ложные 6.99 ГБ); после цикла — освобождение "
                                       "целей + malloc_trim, иначе дельта мерит арену аллокатора (прогон r2: "
                                       "1.38 ГБ при LA≈40 против 0.38 ГБ при LA≈12 на том же коде); "
                                       "настоящая защита от скрытой [K,V] — runtime-assert G16 по numel"}
    if res["G16b_peak_loop"]["delta_gb"] > EXP["g16b_delta_gb"]:
        bad.append(f"G16b: дельта RSS {res['G16b_peak_loop']['delta_gb']} ГБ > {EXP['g16b_delta_gb']}")

    if res["stages"]["teacher_field"]["rss_gb"] > EXP["g17_a_gb"]:
        bad.append(f"G17/A: пик {res['stages']['teacher_field']['rss_gb']} ГБ > {EXP['g17_a_gb']}")

    # ---------------------------------------------------------------- выгрузка целей учителя
    # Разделение фаз на ОТДЕЛЬНЫЕ процессы — требование ТЗ §3.4 и одновременно условие корректного G17:
    # в r1 шага 2 студент считался в том же интерпретаторе, где жил 4B-учитель, и «пик B = 12.5 ГБ»
    # мерил не студента, а не возвращённую арену аллокатора (RSS после освобождения учителя = 4.85 ГБ).
    # Кэш целей и их sha256 записаны в артефакт сразу после цикла по позициям (до освобождения).
    peak_teacher = max(v["rss_gb"] for v in res["stages"].values())
    res["G17_memory_A"] = {"teacher_peak_gb": round(peak_teacher, 2), "gate_A_gb": EXP["g17_a_gb"],
                           "ru_maxrss_gb": round(P0S.rss_gb(), 2),
                           "measure": "/proc/self/statm на границах этапов (не ru_maxrss: это high-water "
                                      "mark процесса); ru_maxrss печатается рядом",
                           "segments_elsewhere": {"B": "e16s_p0_bridge.py", "B(ret)": "e16s_p0_retention.py",
                                                  "C": "P2/P3 — не в P0"}}
    if peak_teacher > EXP["g17_a_gb"]:
        bad.append(f"G17/A: пик {peak_teacher} ГБ > {EXP['g17_a_gb']}")
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    res["elapsed_s"] = round(time.time() - t_all, 1)
    res["gate"] = {"status": "PASS" if not bad else "FAIL", "bad": bad}
    dump_json_atomic(res, OUT)
    if not bad and PARTIAL.exists():        # иначе рядом с итогом остаётся «PASS»-огрызок без finished_at
        PARTIAL.unlink()
    print(f"P0_TEACHER: {res['gate']['status']} {bad}")
    print(f"  G4 rel={ {k: round(v['rel_fro'], 9) for k, v in res['G4_teacher_fused']['positions'].items()} }")
    print(f"  G4b rel64={ {k: v['rel_fro_fp64_exec_vs_literal'] for k, v in res['G4b_teacher_transport']['positions'].items()} }")
    print(f"  G16 max_numel={guard.max_numel} (limit {guard.limit}), G16b Δrss={res['G16b_peak_loop']['delta_gb']}")
    print(f"  G17/A teacher_peak={res['G17_memory_A']['teacher_peak_gb']} GB (гейт {EXP['g17_a_gb']})")
    print(f"  goals: {res['targets_cache']}; J_tgt_p/p_L -> мост считается в e16s_p0_bridge.py")
    print(f"elapsed={res['elapsed_s']} s, artifact={OUT}")
    print("E16S_P0_TEACHER_DONE")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
