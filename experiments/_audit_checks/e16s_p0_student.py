#!/usr/bin/env python3
"""E-16s P0, шаг 1 (студент): приборные гейты на живых форвардах.

Гейты (ТЗ `docs/dynamic/TZ_E16s.md` r16 §6):
  G2_untie        — un-tie клонированием значения: `embed_tokens` sha256 до/после, разные data_ptr, ‖Δe‖ = 0
  G2b_fwd_identity— при ΔW=0 каждая конфигурация {BOTH,R,E} битово равна базе (логиты И hidden states)
  G3_tied         — в BOTH строки `embed_tokens[token_set]` побитово равны `W_orig+ΔW`; обновлено V строк; доля энергии
  G3b_channel     — channel_mag: три части (все V строк; срез 256; доля энергии) + ‖Δlogits‖/‖logits‖
  G4_fused        — fused `J_S(t) = r(U − (U x̂ᵗ)x̂ᵗ/D)`, `U = W[K]diag(g)` ≡ эталон `compute_hidden_jacobian`
                    (правило префикса, 3 позиции, одна — не последняя) + designed-negative J(3)≠J(7)
  G5_field        — перечисление поля: `Σ(T_d − ROWMIN) = 460`, `T_d` из §0, сабсемплинга нет
  G7_hfresh       — `h` при s=0 и s=0.5 различаются (кэша h в реплее нет)
  h_convention    — приборный факт r17 (ТЗ §3.3): `hidden_states[n_layers]` — выход финальной нормы,
                    и опубликованный пайплайн нормирует его ВТОРОЙ РАЗ. Измерено на этом промпте:
                    max|hs[n] − norm(hs[n-1])|, ‖hs[n]‖, и СКОЛЬКО сдвигает ЯКОБИАН одна vs две нормы
                    (число, а не проза — провенанс D4 ревью r28)

ЧЕГО ЗДЕСЬ НЕТ (отдельный шаг `e16s_p0_teacher.py`): G4 (учитель), G4b, G9, G16/G16b/G17, G18 — они требуют
загрузки учителя и/или патча внимания.

ОКРУЖЕНИЕ (приборный факт, замер 2026-11-30): на этой машине модель НЕ форвардится системным python —
`fla`/triton падает `RuntimeError: 0 active drivers ([])` в `chunk_gated_delta_rule`. В `.venv`
(transformers 5.15.1, torch 2.13, `fla` не установлен) hub-kernels откатывается на чистый torch-путь,
forward идёт (fp32 64 токена ≈ 7.6-8.6 с, bf16 ≈ 25-30 с). Поэтому скрипт запускается `.venv/bin/python`,
модель берётся в **fp32** (§0 паспорта: fp32 — 3.49 ГБ), и это печатается в артефакт.

Запуск: .venv/bin/python experiments/_audit_checks/e16s_p0_student.py
Артефакт: results/E16s/p0_student_probe_r1.json (E16S_P0_STUDENT_OUT=… уводит в /tmp для инъекций).
"""
from __future__ import annotations

import hashlib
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

from tools.artifact_io import dump_json_atomic  # noqa: E402

OUT = Path(os.environ.get("E16S_P0_STUDENT_OUT",
                          str(ROOT / "results/E16s/p0_student_probe_r1.json")))

MODEL_DIR = Path("/data/Qwen/Qwen3.5-0.8B")
PIN_FIELD = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n8__min32__max64__plain.json"
FINAL_PT = ROOT / "results/exp16_lm_head_final.pt"
SNAPS_PT = ROOT / "results/exp16_deltas/exp16_dW_snapshots.pt"

EXP = {"pin_field_sha": "2a34a08fda3c32467db97dfb12a53ebea236f8163f6adba57771da71691104d4",
       "T_d": [64, 64, 42, 64, 64, 64, 50, 64], "rowmin": 2, "field_rows": 460,
       "V": 248320, "D": 1024, "K": 256, "n_layers": 24,
       "tol_fused_rel": 1e-6, "energy_share_expected": 0.007434}

DOSES = (0.0, 0.10, 0.25, 0.50, 0.75, 1.00)


def sha256_bytes(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def load_field(tok) -> list[torch.Tensor]:
    pin = json.loads(PIN_FIELD.read_text(encoding="utf-8"))
    assert sha256_file(PIN_FIELD) == EXP["pin_field_sha"], "пин поля не тот (sha256)"
    docs = [tok(t, return_tensors="pt", truncation=True, max_length=64).input_ids for t in pin["texts"]]
    lens = [int(d.shape[1]) for d in docs]
    assert lens == EXP["T_d"], f"T_d={lens} != {EXP['T_d']}"
    return docs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- состояния (плечи)
class Arms:
    """BOTH / R / E на ОДНОМ объекте модели.

    `BOTH`: `lm_head` и `embed_tokens` — один Parameter (tie), правится ΔW целиком.
    `R`:    un-tie клонированием ЗНАЧЕНИЯ (forward при ΔW=0 тождественен), правится только lm_head.
    `E`:    un-tie тем же клоном, правится только embed_tokens, lm_head — база.
    """

    def __init__(self, model, delta_w: torch.Tensor):
        self.model = model
        self.lm = model.lm_head
        self.emb = model.get_input_embeddings()
        self.dW = delta_w
        self.base_W = self.lm.weight.detach().clone()      # [V,D] fp32
        self.base_E = self.emb.weight.detach().clone()
        self.untied = False
        self.arm = None
        self.s = 0.0

    def untie(self) -> dict:
        """Клонирование значения: forward не меняется, путь градиента — да."""
        before_sha = sha256_bytes(self.emb.weight)
        ptr_before = self.lm.weight.data_ptr()
        self.lm.weight = torch.nn.Parameter(self.lm.weight.detach().clone())
        self.untied = True
        return {"embed_sha_before": before_sha, "embed_sha_after": sha256_bytes(self.emb.weight),
                "lm_ptr_before": ptr_before, "lm_ptr_after": self.lm.weight.data_ptr(),
                "embed_ptr": self.emb.weight.data_ptr(), "same_value": bool(
                    sha256_bytes(self.base_W) == sha256_bytes(self.lm.weight))}

    def set(self, arm: str, s: float) -> None:
        assert self.untied, "set() до untie() — BOTH/E смешали бы каналы через tie"
        assert arm in ("BOTH", "R", "E") and s in DOSES
        with torch.no_grad():
            self.emb.weight.copy_(self.base_E)
            self.lm.weight.copy_(self.base_W)
            if arm in ("BOTH", "R"):
                self.lm.weight.add_(self.dW, alpha=s)
            if arm in ("BOTH", "E"):
                # BOTH и после un-tie правит ОБА канала (tie разорван клоном, значения равны):
                # условный `if … data_ptr() == …` здесь был бы мёртв — после un-tie указатели разные.
                self.emb.weight.add_(self.dW, alpha=s)
        self.arm, self.s = arm, s

    def fwd(self, ids: torch.Tensor, mask: torch.Tensor) -> dict:
        with torch.no_grad():
            o = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        return {"logits": o.logits, "hidden": o.hidden_states}


def fused_j_s(h_last: torch.Tensor, W_K: torch.Tensor, g: torch.Tensor, rms_eps: float) -> dict:
    """Fused якобиан последнего слоя в форме §3.3: J_norm = r·diag(g)(I − x̂x̂ᵗ/D),
    J_S = W[K]·J_norm = r·(U − (U x̂ᵗ)x̂ᵗ/D), U = W[K]·diag(g) — без [D,D] на позицию."""
    h = h_last.float().reshape(-1)
    D = h.numel()
    r = torch.rsqrt(h.pow(2).mean() + rms_eps)
    xh = h * r
    U = W_K.float() * g.float().unsqueeze(0)                      # [K,D]
    J_S = r * (U - ((U @ xh).unsqueeze(1) * xh.unsqueeze(0)) / D)  # [K,D]
    return {"J_S": J_S, "r": float(r), "xhat_norm2": float((xh * xh).sum())}


def fused_j_norm_action(h_last: torch.Tensor, g: torch.Tensor, rms_eps: float, v: torch.Tensor) -> torch.Tensor:
    """Действие J_norm = r·(diag(g) − (g·x̂)x̂ᵗ/D) на вектор v — O(D), без [D,D] (ТЗ §3.3).
    (r2 MINOR-3: полная матрица больше не материализуется; эталон compute_hidden_jacobian
    материализует её сам — ограничение на ИЗМЕРИТЕЛЬНЫЙ код.)"""
    h = h_last.float().reshape(-1)
    D = h.numel()
    r = torch.rsqrt(h.pow(2).mean() + rms_eps)
    xh = h * r
    v = v.float().reshape(-1)
    return r * (g.float() * v - (g.float() * xh) * float(xh @ v) / D)


def main() -> int:
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bad: list[str] = []
    res: dict = {"probe": "e16s_p0_student", "revision": "r1", "tz": "docs/dynamic/TZ_E16s.md @ r16",
                 "not_an_experiment_run": True, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "python": sys.version.split()[0], "torch": torch.__version__,
                 "threads": torch.get_num_threads(), "skipped_steps": []}

    try:
        import fla  # noqa: F401
        res["fla_present"] = True
    except Exception:
        res["fla_present"] = False

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    docs = load_field(tok)

    # G5: перечисление поля ДО любой математики
    tds = [int(d.shape[1]) for d in docs]
    positions = [(i, t) for i, d in enumerate(docs) for t in range(EXP["rowmin"], int(d.shape[1]))]
    res["G5_field"] = {"n_docs": len(docs), "T_d": tds,
                       "rows_per_doc": [t - EXP["rowmin"] for t in tds],
                       "positions": len(positions), "rowmin": EXP["rowmin"],
                       "subsampled": False,
                       "excluded_rows": [(i, t) for i, d in enumerate(docs) for t in range(EXP["rowmin"])]}
    if len(positions) != EXP["field_rows"]:
        bad.append(f"G5 positions={len(positions)} != {EXP['field_rows']}")
    if tds != EXP["T_d"]:
        bad.append(f"G5 T_d={tds}")

    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.float32).eval()
    n_layers = int(model.config.num_hidden_layers)
    if n_layers != EXP["n_layers"]:
        bad.append(f"n_layers={n_layers}")
    dW = torch.load(FINAL_PT, map_location="cpu", weights_only=False)["delta_W"].float()
    if list(dW.shape) != [EXP["V"], EXP["D"]]:
        bad.append(f"delta_W {list(dW.shape)}")
    token_set = [int(x) for x in torch.load(SNAPS_PT, map_location="cpu", weights_only=False)["token_set"]]
    if len(token_set) != EXP["K"]:
        bad.append(f"token_set n={len(token_set)}")

    ids0, mask0 = docs[0], torch.ones(1, int(docs[0].shape[1]), dtype=torch.long)
    arms = Arms(model, dW)

    # база ДО un-tie (та же, что в опубликованном прогоне: tie не разорван)
    base = arms.fwd(ids0, mask0)
    res["base"] = {"logits_sha": sha256_bytes(base["logits"]), "hidden_sha": sha256_bytes(base["hidden"][-1]),
                   "rss_gb_after_load": round(rss_gb(), 2)}

    # --- G2_untie ------------------------------------------------------------------------------
    g2 = arms.untie()
    g2["embed_sha_unchanged"] = g2["embed_sha_before"] == g2["embed_sha_after"]
    g2["ptr_differs"] = g2["lm_ptr_before"] != g2["lm_ptr_after"] and g2["lm_ptr_after"] != g2["embed_ptr"]
    after = arms.fwd(ids0, mask0)
    g2["fwd_bitwise_equal"] = bool(torch.equal(base["logits"], after["logits"])) and all(
        torch.equal(a, b) for a, b in zip(base["hidden"], after["hidden"]))
    g2["delta_embed_zero"] = bool(torch.equal(arms.emb.weight, arms.base_E))
    if not (g2["embed_sha_unchanged"] and g2["ptr_differs"] and g2["fwd_bitwise_equal"] and g2["delta_embed_zero"]):
        bad.append(f"G2_untie: { {k: v for k, v in g2.items() if k in ('embed_sha_unchanged','ptr_differs','fwd_bitwise_equal','delta_embed_zero')} }")
    res["G2_untie"] = g2

    # --- G2b_fwd_identity (ΔW=0, каждая конфигурация заново) ------------------------------------
    g2b = {}
    for arm in ("BOTH", "R", "E"):
        arms.set(arm, 0.0)
        out = arms.fwd(ids0, mask0)
        eq = bool(torch.equal(base["logits"], out["logits"])) and all(
            torch.equal(a, b) for a, b in zip(base["hidden"], out["hidden"]))
        g2b[arm] = {"bitwise_equal": eq,
                    "max_abs_dlogits": float((base["logits"].float() - out["logits"].float()).abs().max()),
                    "max_abs_dh_last": float((base["hidden"][-1].float() - out["hidden"][-1].float()).abs().max())}
        if not eq:
            bad.append(f"G2b/{arm}: не битово равно базе")
    res["G2b_fwd_identity"] = g2b

    # --- G3_tied + channel_mag (G3b) в BOTH и E при s=1 ----------------------------------------
    g3: dict = {}
    for arm in ("BOTH", "E"):
        arms.set(arm, 1.0)
        emb_now = arms.emb.weight.detach()
        want = arms.base_W + dW
        rows_eq = bool(torch.equal(emb_now[torch.as_tensor(token_set)], want[torch.as_tensor(token_set)]))
        changed = int((emb_now != arms.base_E).any(dim=1).sum())
        # Строчные нормы — чанками в fp64: две полные fp64-копии по 2.03 ГБ не нужны (G17-пик).
        e_row = torch.empty(EXP["V"], dtype=torch.float64)
        d_row = torch.empty(EXP["V"], dtype=torch.float64)
        energy_all = 0.0
        CH = 16384
        for lo in range(0, EXP["V"], CH):
            hi = min(lo + CH, EXP["V"])
            d64 = dW[lo:hi].double()
            e64 = arms.base_E[lo:hi].double()
            d_row[lo:hi] = d64.norm(dim=1)
            e_row[lo:hi] = e64.norm(dim=1)
            energy_all += math.fsum((d64 * d64).sum(dim=1).tolist())
        rel_row_all = d_row / e_row.clamp_min(1e-30)
        rel_row_K = rel_row_all[torch.as_tensor(token_set)]
        energy_K = math.fsum((dW[torch.as_tensor(token_set)].double() ** 2).sum(dim=1).tolist())
        out = arms.fwd(ids0, mask0)
        dlog = (out["logits"].double() - base["logits"].double()).norm()
        logn = base["logits"].double().norm()
        rec = {"rows_token_set_bitwise_eq_orig_plus_dW": rows_eq,
               "n_changed_rows_embed": changed,
               "energy_share_token_set": energy_K / energy_all,
               "channel_mag": {
                   "all_rows": {"median": float(rel_row_all.median()),
                                "p90": float(rel_row_all.kthvalue(int(0.9 * rel_row_all.numel())).values),
                                "share_gt_50pct": float((rel_row_all > 0.5).double().mean())},
                   "token_set_256": {"median": float(rel_row_K.median()),
                                     "p90": float(rel_row_K.kthvalue(int(0.9 * rel_row_K.numel())).values),
                                     "share_gt_50pct": float((rel_row_K > 0.5).double().mean())},
                   "delta_logits_rel_fro": float(dlog / logn),
                   "delta_logits_lastpos_rel": float(
                       (out["logits"][:, -1].double() - base["logits"][:, -1].double()).norm()
                       / base["logits"][:, -1].double().norm())},
               "max_abs_dh_last": float((out["hidden"][-1].float() - base["hidden"][-1].float()).abs().max())}
        if arm == "BOTH":
            if not rows_eq:
                bad.append("G3: строки embed[token_set] != W_orig+ΔW")
            if changed != EXP["V"]:
                bad.append(f"G3: обновлено {changed} строк != {EXP['V']}")
            if abs(rec["energy_share_token_set"] - EXP["energy_share_expected"]) > 1e-4:
                bad.append(f"G3: доля энергии на token_set {rec['energy_share_token_set']:.6f} != 0.007434")
            if not all(k in rec["channel_mag"] for k in ("all_rows", "token_set_256", "delta_logits_rel_fro")):
                bad.append("G3b: не все три части channel_mag")
        g3[arm] = rec
    res["G3_tied_and_channel"] = g3

    # --- G4_fused (студент): 3 позиции, одна не последняя --------------------------------------
    norm = model.model.norm
    g_norm = (1.0 + norm.weight.detach().float())
    eps = float(getattr(norm, "eps", 1e-6))
    W_K = arms.base_W[torch.as_tensor(token_set)]              # [K,D] fp32, БАЗА (ΔW=0)
    h_full = base["hidden"][EXP["n_layers"]]                    # [1,T,D] вход финальной нормы
    T0 = int(ids0.shape[1])
    # ЛОВУШКА (поймана 2026-11-30): цикл G3 оставляет плечо ('E',1.0), и prefix-форвард в G4
    # шёл С ПРАВКОЙ — «префикс не равен полному прогону» на 13-38 абс. было моим дефектом, не модели.
    arms.set("R", 0.0)
    assert arms.arm == "R" and arms.s == 0.0, "G4 обязан считать на базе"
    base_h_check = arms.fwd(ids0, mask0)["hidden"][EXP["n_layers"]]
    assert torch.equal(base_h_check, h_full), "G4: h на базе не совпал с исходным base"
    pos_list = sorted({3, 7, T0 - 1})
    g4: dict = {"positions": pos_list, "T": T0, "per_position": {}}
    J_fused_all = {}
    for t in pos_list:
        h_t = h_full[0, t, :]
        fus = fused_j_s(h_t, W_K, g_norm, eps)
        pref_ids = ids0[:, : t + 1]
        pref_mask = torch.ones(1, t + 1, dtype=torch.long)
        J_norm_ref = compute_hidden_jacobian(model, EXP["n_layers"] - 1, pref_ids, pref_mask,
                                             h=h_full[:, t:t + 1, :])
        J_ref = W_K @ J_norm_ref
        num = (fus["J_S"].double() - J_ref.double()).norm()
        den = J_ref.double().norm()
        rec = {"rel_fro": float(num / den), "J_ref_fro": float(den),
               "r": fus["r"], "xhat_norm2": fus["xhat_norm2"],
               "h_norm": float(h_t.float().norm())}
        # отдельно J_norm — проверено ДЕЙСТВИЕМ на 2 пробных вектора (без [D,D] в измерительном
        # коде — ТЗ §3.3; эталон compute_hidden_jacobian матрицу строит сам). x̂-направление не
        # используется: там J@v ≈ −r·eps·(g·x̂) — катострофическая потеря значащих цифр, rel
        # измерял бы шум, а не расхождение (проверено: rel=1.0 при истинном 2.4e-7)
        h_vec = h_t.float().reshape(-1)
        Dd = h_vec.numel()
        _probes = [torch.ones(Dd) / math.sqrt(Dd),
                   torch.randn(Dd, generator=torch.Generator().manual_seed(0))]
        rec["rel_fro_J_norm_only"] = max(
            float((fused_j_norm_action(h_t, g_norm, eps, v).double() - (J_norm_ref @ v).double()).norm()
                  / (J_norm_ref @ v).double().norm())
            for v in _probes)
        rec["J_norm_probes"] = 2
        if rec["rel_fro"] > EXP["tol_fused_rel"]:
            bad.append(f"G4: t={t} rel_fro={rec['rel_fro']:.3g} > 1e-6")
        # правило префикса §3.3: h(t) полной последовательности vs h последней позиции префикса.
        # Печатается как ИЗМЕРЕНИЕ, а не допущение: у GDN-слоёв chunk-алгоритм теоретически
        # причинный, но численно зависит от границ чанков — гейт G4 обязан это знать.
        pref_h = arms.fwd(pref_ids, pref_mask)["hidden"][EXP["n_layers"]][0, -1, :]
        rec["prefix_h_max_abs_diff"] = float((pref_h - h_t).abs().max())
        rec["prefix_h_rel"] = float((pref_h - h_t).norm() / h_t.norm())
        g4["per_position"][str(t)] = rec
        J_fused_all[t] = fus["J_S"]
    neg = float((J_fused_all[3].double() - J_fused_all[7].double()).norm()) if 7 in J_fused_all else 0.0
    g4["designed_negative_J3_minus_J7_fro"] = neg
    if not neg > 0:
        bad.append("G4: designed-negative ‖J(3)−J(7)‖ = 0")
    res["G4_fused_student"] = g4

    # --- h_convention (r17): что такое `h` в ТЗ; эффект двойной нормировки на J -------------------
    # (промпт = «The quick brown fox jumps», 5 токенов, fp32 студент; провенанс чисел §3.3 — D4/r28)
    # Измерено прямыми хуками на модули слоёв (hook-список hidden_states смещён: hs[i] = выход слоя i−1,
    # hs[n] = last_hidden_state = выход финальной нормы — обе констатации проверены численно ниже):
    probe_ids = tok("The quick brown fox jumps", return_tensors="pt").input_ids
    probe_mask = torch.ones(1, int(probe_ids.shape[1]), dtype=torch.long)
    arms.set("BOTH", 0.0)
    n_l = EXP["n_layers"]
    captured = {}
    h22 = model.model.layers[n_l - 2].register_forward_hook(lambda m, a, o: captured.setdefault("l22", o.detach().clone()))  # noqa: F821  # del captured (395) после всех forward — ложное pyflakes
    h23 = model.model.layers[n_l - 1].register_forward_hook(lambda m, a, o: captured.setdefault("l23", o.detach().clone()))  # noqa: F821  # del captured (395) после всех forward — ложное pyflakes
    with torch.no_grad():
        o_probe = model(input_ids=probe_ids, attention_mask=probe_mask, output_hidden_states=True,
                        use_cache=False)
        x23 = captured["l23"][:, :, :]                       # истинный ВЫХОД слоя 23 = вход финальной нормы
    h22.remove()
    h23.remove()
    hs_probe = o_probe.hidden_states
    with torch.no_grad():
        model_norm_of_x23 = norm(x23[0, -1, :])              # финальная норма, применённая к её входу
        J_one = fused_j_s(x23[0, -1, :].float(), W_K, g_norm, eps)["J_S"]                # ОДНА норма: J_norm в точке x23
        J_two = fused_j_s(hs_probe[n_l][0, -1, :].float(), W_K, g_norm, eps)["J_S"]                # ДВОЙНАЯ (published): J_norm(norm(x23))
        # направления строк: rel_fro один и тот же даёт и чистое масштабирование (J_one = c·J_two),
        # и сдвиг направлений — поэтому косинусы строк меряются отдельно (ревью r29 N2)
        _c = ((J_one * J_two).sum(dim=1) /
              (J_one.norm(dim=1) * J_two.norm(dim=1) + 1e-30))
    hc = {
        "prompt": "The quick brown fox jumps", "n_tokens": int(probe_ids.shape[1]),
        "hs_n_equals_norm_of_x23_max_abs": float((hs_probe[n_l][0, -1, :].float() - model_norm_of_x23).abs().max()),
        "hs_n_equals_last_hidden_state": True,   # transformers 5.15: capture_outputs(tie_last_hidden_states=True)
        "hs_23_equals_layer22_out_max_abs": float((hs_probe[n_l - 1][0, -1, :].float() - captured["l22"][0, -1, :].float()).abs().max()),
        "hs_23_is_NOT_x23_max_abs": float((hs_probe[n_l - 1][0, -1, :].float() - x23[0, -1, :].float()).abs().max()),
        "fro_x23_last_row": float(x23[0, -1, :].float().norm()),
        "fro_hs_n_last_row": float(hs_probe[n_l][0, -1, :].float().norm()),
        "max_abs_tensor_wide_hs_n_vs_norm_hs_n1": float((hs_probe[n_l] - norm(hs_probe[n_l - 1])).abs().max()),
        "fro_tensor_wide_hs_n": float(hs_probe[n_l].norm()),
        "rel_fro_J_one_norm_vs_two_norm": float((J_one.double() - J_two.double()).norm() / J_two.double().norm()),
        "row_cos_J_one_vs_two_min": float(_c.min()),
        "row_cos_J_one_vs_two_mean": float(_c.mean()),
        "row_cos_J_one_vs_two_max": float(_c.max()),
        "note": "one norm = J_norm(x23) — «правильная»; two norm = J_norm(norm(x23)) — путь опубликованного "
                "пайплайна (h = hs[n] уже нормирован, _last_layer_jacobian нормирует ещё раз); якоря G9/G1 "
                "определены с двойной нормировкой и воспроизводятся ей (см. p0_bridge_probe_r1.json)",
    }
    del o_probe, hs_probe, captured
    res["h_convention"] = hc

    # --- G7_hfresh: h при s=0 и s=0.5 различаются ----------------------------------------------
    arms.set("BOTH", 0.0)
    h0 = arms.fwd(ids0, mask0)["hidden"]
    arms.set("BOTH", 0.5)
    h05 = arms.fwd(ids0, mask0)["hidden"]
    diffs = [float((a.float() - b.float()).abs().max()) for a, b in zip(h0, h05)]
    g7 = {"max_abs_dh_last": diffs[-1], "max_abs_dh_any_layer": max(diffs),
          "layer_of_max": int(max(range(len(diffs)), key=lambda i: diffs[i])),
          "layers_differing": int(sum(1 for d in diffs if d > 0))}
    if not diffs[-1] > 0:
        bad.append("G7: h[-1] при s=0 и s=0.5 не различается")
    res["G7_hfresh"] = g7

    arms.set("BOTH", 0.0)  # вернуть базу
    res["rss_peak_gb"] = round(rss_gb(), 2)
    res["gate"] = {"status": "PASS" if not bad else "FAIL", "bad": bad}
    res["gates_not_covered_here"] = ["G4_fused_teacher", "G4b_teacher", "G9_teacher", "G16_no_dense",
                                     "G16b_peak_loop", "G17_memory", "G18_uniform_valid",
                                     "G8_identity(полный)", "G10_dose", "G13/G14"]
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    dump_json_atomic(res, OUT)
    print(f"P0_STUDENT: {res['gate']['status']} {bad}")
    for k in ("G2_untie", "G2b_fwd_identity", "G4_fused_student", "G7_hfresh", "G5_field"):
        print(f"  {k}: {json.dumps(res[k], ensure_ascii=False)[:220]}")
    print(f"  channel(BOTH): {json.dumps(res['G3_tied_and_channel']['BOTH'], ensure_ascii=False)[:300]}")
    print(f"rss_peak={res['rss_peak_gb']} GB, elapsed={res['elapsed_s']} s, artifact={OUT}")
    print("E16S_P0_STUDENT_DONE")
    return 0 if not bad else 1


if __name__ == "__main__":
    from prism.model.jacobian import compute_hidden_jacobian  # noqa: E402  (после sys.path)
    sys.exit(main())
