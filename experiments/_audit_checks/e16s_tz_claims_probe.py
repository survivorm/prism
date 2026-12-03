"""Проверка арифметических утверждений ТЗ E-16s r3, не требующих прогона (P0-pre).

Каждый блок — claim из ТЗ, а не «здоровье кода»:
  1. §5 N2 / G15b: при ‖u‖₂=1 и v = d*·mean_row/‖mean_row‖₂ имеем ‖u·vᵀ‖_F == d* точно.
  2. §3.3b / G4b: переассоциированная форма J_tgt = (J_U·M)·G_S⁻¹ при M = E_LᵀE_S
     эквивалентна литеральной (J_U·E_Lᵀ)·E_S·G_S⁻¹; меряется и выигрыш по FLOPs.
  3. §6 G2: un-tie (lm_head = копия) не меняет forward битово при ΔW=0.
Запуск: .venv/bin/python experiments/_audit_checks/e16s_tz_claims_probe.py
"""
import json
import math
import time
import torch

OUT = {}
D_STAR = 161.85190737449375


def claim_n2(d_star, W_rows, seed=42):
    """‖u vᵀ‖_F == d* при ‖u‖=1, v = d*·mean_row/‖mean_row‖."""
    g = torch.Generator().manual_seed(seed)
    mean_row = W_rows.mean(0).double()
    v = d_star * mean_row / mean_row.norm()
    u = torch.randn(mean_row.numel(), generator=g, dtype=torch.float64)
    u = u / u.norm()
    dW = torch.outer(u, v)
    n = dW.norm(p="fro").item()
    return dict(d_star=d_star, norm_fro=n, rel_err=abs(n / d_star - 1.0),
                cos_u_to_meanrow=(u @ mean_row / mean_row.norm()).item(),
                cos_v_to_meanrow=(v @ mean_row / (v.norm() * mean_row.norm())).item(),
                energy_frac_of_full=(n ** 2 / (W_rows.double().norm() ** 2)).item())


def claim_composition(K=256, D_L=2560, D_S=1024, V=4096, seed=0):
    """§3.3b: (J_U@E_Lᵀ)@E_S@G_S⁻¹  vs  (J_U@(E_Lᵀ@E_S))@G_S⁻¹."""
    g = torch.Generator().manual_seed(seed)
    J_U = torch.randn(K, D_L, generator=g, dtype=torch.float64)
    E_L = torch.randn(V, D_L, generator=g, dtype=torch.float64) / math.sqrt(D_L)
    E_S = torch.randn(V, D_S, generator=g, dtype=torch.float64) / math.sqrt(D_S)
    G_S = E_S.T @ E_S
    G_S_inv = torch.linalg.pinv(G_S)

    t0 = time.time()
    lit = (J_U @ E_L.T) @ E_S @ G_S_inv
    t_lit = time.time() - t0
    t0 = time.time()
    M = E_L.T @ E_S                                   # [D_L, D_S]
    t_M = time.time() - t0
    t0 = time.time()
    rea = (J_U @ M) @ G_S_inv
    t_rea = time.time() - t0

    # FLOP-счёт (MAC) для настоящего V учителя
    V_REAL = 248320
    mac_lit = K * D_L * V_REAL + K * V_REAL * D_S + K * D_S * D_S
    mac_rea = K * D_L * D_S + K * D_S * D_S
    return dict(rel_err=((lit - rea).abs().max() / lit.abs().max()).item(),
                shape=list(lit.shape), t_literal_s=round(t_lit, 4), t_M_s=round(t_M, 4),
                t_reassoc_s=round(t_rea, 4), M_shape=[D_L, D_S],
                M_mb_fp32=M.numel() * 4 / 2 ** 20, V_probe=V, V_real=V_REAL,
                mac_ratio=mac_lit / mac_rea,
                est_literal_s_at_Vreal=round(t_lit * V_REAL / V, 2),
                est_reassoc_s_at_Vreal=round(t_rea, 4))


def claim_untie(model_dir="/data/Qwen/Qwen3.5-0.8B", T=48, seed=0):
    """§6 G2: при ΔW=0 un-tie не меняет forward (битово)."""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                             attn_implementation="eager", local_files_only=True)
    m.eval()
    ids = torch.randint(1000, 20000, (1, T), generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        a = m(input_ids=ids, use_cache=False).logits.clone()
    emb, lm = m.get_input_embeddings().weight, m.lm_head.weight
    tied_before = emb.data_ptr() == lm.data_ptr()
    m.lm_head.weight = torch.nn.Parameter(lm.detach().clone(), requires_grad=False)
    with torch.no_grad():
        b = m(input_ids=ids, use_cache=False).logits
    return dict(tied_before=bool(tied_before),
                untied_after=bool(m.get_input_embeddings().weight.data_ptr() != m.lm_head.weight.data_ptr()),
                max_abs_diff=(a - b).abs().max().item(), bit_equal=bool(torch.equal(a, b)),
                V=int(lm.shape[0]), hidden=int(lm.shape[1]))


if __name__ == "__main__":
    torch.manual_seed(0)
    ck = torch.load("results/exp16_lm_head_final.pt", map_location="cpu")
    dW = ck["delta_W"].double()
    top = torch.topk(dW.abs().max(dim=1).values, 256).indices
    OUT["claim_1_n2_norm"] = claim_n2(D_STAR, dW[top])
    OUT["claim_2_composition"] = claim_composition()
    try:
        OUT["claim_3_untie"] = claim_untie()
    except Exception as e:  # noqa: BLE001
        OUT["claim_3_untie"] = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(OUT, indent=2, ensure_ascii=False))
    with open("/tmp/e16s_tz_claims_probe.json", "w") as f:
        json.dump(OUT, f, indent=2, ensure_ascii=False)
    print("E16S_TZ_CLAIMS_PROBE_DONE")
