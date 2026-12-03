#!/usr/bin/env python3
"""at2f_r3_smoke_mech.py — локальный (CPU) смоук МЕХАНИКИ AT2f r3 ДО T4-канарии.

Проверяет (числа НЕ переносятся в пре-рег):
  1. Модель грузится fp32/eager, layer_types: full_attention = [3,7,11,15,19,23].
  2. Batched-эквивалентность: первые 8 направлений (L3, t32, wiki):
     batch=1 (8 пар форвардов) vs batch=8 (1 парный вызов):
     max_{j,k} ||z_b8(t+k) - z_b1(t+k)||_inf / max(1, ||z0(t+k)||_inf) <= 1e-5.
  3. output_attentions=True: attentions[3] не None, shape (1,8,128,128), row-sums=1±1e-3;
     что возвращают GDN-слои (None/тензор) — без краша.
  4. Floor-замер a_tiny=1e-9*||h|| (порядок ~4e-12 по r2a CPU).
  5. pwin, Грам, пучок — работают (малый набор).

Запуск: .venv/bin/python experiments/_audit_checks/at2f_r3_smoke_mech.py
"""
import os
import sys
import time
sys.modules["fla"] = None  # инвариант: GDN на чистом torch-пути (как AT2e T4 / r2a)

os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

torch.set_num_threads(6)
MODEL_DIR = "/data/Qwen/Qwen3.5-0.8B"
POOL = "/data/prism_kernels/exp27b/results/exp27b_pool_ids_L23.pt"
D = 1024
K_SET = (0, 1, 2, 4, 5, 6, 8, 16)
torch.backends.cuda.matmul.allow_tf32 = False


def logline(s):
    print(f"[r3-smoke] {s}", flush=True)


def main():
    t0 = time.time()
    torch.manual_seed(0)
    np.random.seed(0)

    logline(f"load model ({time.time()-t0:.0f}s elapsed)")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.float32, attn_implementation="eager")
    model.eval()
    model.requires_grad_(False)
    tc = model.config.text_config if hasattr(model.config, "text_config") else model.config
    lt = tc.layer_types
    full = [i for i, x in enumerate(lt) if x == "full_attention"]
    logline(f"layers={len(lt)} full_attention={full}")
    assert full == [3, 7, 11, 15, 19, 23], f"layer_types расходятся с пре-рег: {full}"
    logline(f"model loaded in {time.time()-t0:.0f}s")

    pool = torch.load(POOL, map_location="cpu", weights_only=False)
    ids = torch.as_tensor(np.asarray(pool["ids"]["wiki"][0], dtype=np.int64))
    assert ids.shape == (128,), f"pool doc shape {ids.shape}"
    input_ids = ids[None]
    mask = torch.ones((1, 128), dtype=torch.long)

    # ---------- baseline
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=mask, output_hidden_states=True)
    z0 = out.logits[0]                       # (128, V)
    hs = {L: out.hidden_states[L + 1][0] for L in (3,)}   # выход слоя L
    V = z0.shape[1]
    logline(f"baseline: z0 {tuple(z0.shape)} zmax={float(z0.abs().max()):.3f} "
            f"h3_t32_norm={float(np.linalg.norm(hs[3][32].numpy())):.4f}")

    L, t = 3, 32
    hnorm = float(np.linalg.norm(hs[L][t].numpy()))
    rng = np.random.RandomState(30000)
    X = rng.standard_normal((D, 8))
    B = np.linalg.qr(X)[0][:, :8]           # 8 orthonormal directions (1024, 8)
    BD = B.T.copy()                          # (8, 1024) — строки = направления

    a_probe = 1e-3 * hnorm

    def patch_logits(Bmat, signs, batch):
        """(J,1024) np f32 directions × signs ±1 → logits (J, 128, V) f32 (cpu)."""
        res = np.zeros((Bmat.shape[0], 128, V), dtype=np.float32)
        for s in signs:
            chunk = batch if batch else 1
            for i0 in range(0, Bmat.shape[0], chunk):
                blk = Bmat[i0:i0 + chunk]
                d = torch.as_tensor((s * a_probe * blk).astype(np.float32))
                inb = input_ids.expand(d.shape[0], -1)
                mb = mask.expand(d.shape[0], -1)

                def hook(_m, _i, o):
                    if isinstance(o, (tuple, list)):
                        oo = list(o)
                        oo[0] = oo[0].clone()
                        oo[0][:, t, :] = oo[0][:, t, :] + d
                        return tuple(oo)
                    oo = o.clone()
                    oo[:, t, :] = oo[:, t, :] + d
                    return oo

                h = model.model.layers[L].register_forward_hook(hook)
                try:
                    with torch.no_grad():
                        o2 = model(input_ids=inb, attention_mask=mb)
                finally:
                    h.remove()
                res[i0:i0 + chunk] = o2.logits.numpy()
        return res

    # ---------- 2. batched equivalence
    t1 = time.time()
    zp1 = patch_logits(BD, (1,), 1)          # batch=1
    zm1 = patch_logits(BD, (-1,), 1)
    zp8 = patch_logits(BD, (1,), 8)          # batch=8
    zm8 = patch_logits(BD, (-1,), 8)
    logline(f"patch forwards done in {time.time()-t1:.0f}s (4x8 directions)")

    worst = 0.0
    for k in K_SET:
        s = t + k
        scale = max(1.0, float(np.abs(z0[s].numpy()).max()))
        d1 = np.abs(zp1[:, s] - zp8[:, s]).max() + np.abs(zm1[:, s] - zm8[:, s]).max()
        worst = max(worst, float(d1) / scale)
    logline(f"batched-equivalence: max_rel_diff = {worst:.3e} (gate 1e-5) "
            f"{'PASS' if worst <= 1e-5 else 'FAIL'}")
    assert worst <= 1e-5, "batched equivalence FAIL"

    # ---------- 3. output_attentions on hybrid
    t1 = time.time()
    d1 = torch.as_tensor((a_probe * B[:, 0]).astype(np.float32))  # (1024,)

    def hook_attn(_m, _i, o):
        if isinstance(o, (tuple, list)):
            oo = list(o)
            oo[0] = oo[0].clone()
            oo[0][:, t, :] = oo[0][:, t, :] + d1
            return tuple(oo)
        oo = o.clone()
        oo[:, t, :] = oo[:, t, :] + d1
        return oo

    h = model.model.layers[L].register_forward_hook(hook_attn)
    try:
        with torch.no_grad():
            o3 = model(input_ids=input_ids, attention_mask=mask, output_attentions=True)
    finally:
        h.remove()
    aw = o3.attentions
    logline(f"output_attentions: {len(aw)} entries (ожидаемо 6: только full-attention слои), {time.time()-t1:.1f}s")
    assert len(aw) == len(full), f"attentions entries={len(aw)} != full layers={len(full)}"
    idx3 = full.index(L)
    a3 = aw[idx3]
    logline(f"  layer{L} attn (idx={idx3}): {None if a3 is None else tuple(a3.shape)}")
    if a3 is not None:
        a3n = a3[0].double().numpy()        # (heads, q, k)
        rowsum = a3n.sum(axis=-1)
        logline(f"  rowsums: min={rowsum.min():.6f} max={rowsum.max():.6f} "
                f"maxA={a3n.max():.4f}")
        assert rowsum.min() > 0.999 and rowsum.max() < 1.001, "attention не softmax?"
    for i, gl in enumerate(full):
        logline(f"  full-attn layer{gl} (idx={i}): {None if aw[i] is None else tuple(aw[i].shape)}")
    # GDN-слои в списке attentions отсутствуют (checked: len == 6, не 24)

    # ---------- 4. floor at a_tiny
    a_tiny = 1e-9 * hnorm
    dir0 = B[:, 0]                          # одно направление (1024,)
    def one_sign(sign):
        d = torch.as_tensor((sign * a_tiny * dir0).astype(np.float32))

        def hookf(_m, _i, o):
            if isinstance(o, (tuple, list)):
                oo = list(o)
                oo[0] = oo[0].clone()
                oo[0][:, t, :] = oo[0][:, t, :] + d
                return tuple(oo)
            oo = o.clone()
            oo[:, t, :] = oo[:, t, :] + d
            return oo

        hh = model.model.layers[L].register_forward_hook(hookf)
        try:
            with torch.no_grad():
                o = model(input_ids=input_ids, attention_mask=mask)
        finally:
            hh.remove()
        return o.logits[0].double().numpy()

    zp = one_sign(1)
    zm = one_sign(-1)
    pwin0 = torch.softmax(z0[t].double(), dim=0).numpy()
    floors = {}
    for k in K_SET:
        s = t + k
        dz = (zp[s] - zm[s]) / 2.0
        p = pwin0
        q = max(0.0, float(p @ (dz * dz) - (p @ dz) ** 2))
        floors[k] = q
    logline("floor(a_tiny=1e-9): " + " ".join(f"k{k}={v:.2e}" for k, v in floors.items()))
    logline(f"DONE_SMOKE_MECH total={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
