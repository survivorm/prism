"""Selfcheck for prism/interventions.py (TZ part 2, §4.6).

20 checks on a tiny Qwen3.5 model (tests/helpers/tiny_model.py):
EditSpec (base), make_random_* (norm/projection/determinism),
make_tail_only, make_readout_pull (shape, Adam moved it, restoration,
requires_grad), apply_edit (no-op, exception restore, visibility,
nesting, wrong layer), apply_edit_and_cache (round-trip, restoration,
overwrite=False skip, meta).
"""

import json
import os

import pytest
import torch

from tests.helpers.tiny_model import make_tiny_qwen

from prism.model.interventions import (
    EditSpec,
    make_base,
    make_readout_pull,
    make_random_ortho,
    make_random_matched,
    make_tail_only,
    apply_edit,
    apply_edit_and_cache,
)

K, D_S, R = 8, 64, 3


def _basis():
    Q, _ = torch.linalg.qr(torch.randn(K, R))
    return Q


def _ref():
    return torch.randn(K, D_S)


def _tiny_model():
    torch.manual_seed(0)
    m = make_tiny_qwen(n_layers=4, hidden=D_S)
    # Untie lm_head (helper defaults to tie_word_embeddings=True). Production
    # 0.8B is untied; tied, Adam in make_readout_pull would also update the
    # embedding rows of the input tokens (J_S_p's graph flows through h →
    # embed_tokens), breaking the "only token_set rows change" guarantee.
    import torch.nn as nn
    with torch.no_grad():
        vocab = m.get_output_embeddings().weight.shape[0]
        m.lm_head = nn.Linear(D_S, vocab, bias=False)
        m.lm_head.weight.copy_(m.get_output_embeddings().weight)
    return m


def _sample(model, S=6):
    ids = torch.randint(0, 40, (1, S))
    return {"input_ids": ids, "attention_mask": torch.ones(1, S, dtype=torch.long)}


TS = list(range(K))


# --- 1: make_base -------------------------------------------------------------


def test_make_base():
    edit = make_base(TS)
    assert edit.delta_W is None
    assert edit.norm_frobenius == 0.0
    assert edit.token_set == tuple(TS)
    assert edit.target_layer == "lm_head"
    assert edit.seed is None
    with pytest.raises(Exception):  # frozen
        edit.name = "x"  # type: ignore[misc]


# --- 2-4: make_random_ortho -----------------------------------------------------


def test_random_ortho_norm():
    ref = _ref()
    edit = make_random_ortho(ref, _basis(), TS, seed=0)
    assert abs(edit.norm_frobenius - ref.norm().item()) < 1e-5


def test_random_ortho_projection():
    ref = _ref()
    basis = _basis()
    edit = make_random_ortho(ref, basis, TS, seed=0)
    P = basis @ basis.T
    assert (P @ edit.delta_W).norm().item() / edit.delta_W.norm().item() < 1e-4


def test_random_ortho_determinism():
    ref = _ref()
    b = _basis()
    e1 = make_random_ortho(ref, b, TS, seed=0)
    e2 = make_random_ortho(ref, b, TS, seed=0)
    assert torch.equal(e1.delta_W, e2.delta_W)
    e3 = make_random_ortho(ref, b, TS, seed=1)
    assert not torch.equal(e1.delta_W, e3.delta_W)


def test_random_ortho_errors():
    ref = _ref()
    bad = torch.randn(7, D_S)
    with pytest.raises(ValueError, match="rows = len"):
        make_random_ortho(bad, _basis(), TS, seed=0)
    non_orth = torch.randn(K, R)
    with pytest.raises(ValueError, match="orthonormal"):
        make_random_ortho(ref, non_orth, TS, seed=0)


# --- 5-6: make_random_matched ---------------------------------------------------


def test_random_matched_projection_preserved():
    ref = _ref()
    basis = _basis()
    edit = make_random_matched(ref, basis, TS, seed=0)
    P = basis @ basis.T
    assert (P @ (edit.delta_W - ref)).norm().item() < 1e-4 * ref.norm().item()


def test_random_matched_norm():
    ref = _ref()
    edit = make_random_matched(ref, _basis(), TS, seed=0)
    assert abs(edit.norm_frobenius - ref.norm().item()) < 1e-5


def test_random_matched_all_in_topr_raises():
    basis = _basis()
    ref = basis @ torch.randn(R, D_S)  # entirely in top-r span
    with pytest.raises(RuntimeError, match="entirely in the top-r"):
        make_random_matched(ref, basis, TS, seed=0)


# --- 7: make_tail_only -----------------------------------------------------------


def test_tail_only():
    ref = _ref()
    basis = _basis()
    edit = make_tail_only(ref, basis, TS)
    P = basis @ basis.T
    assert (P @ edit.delta_W).norm().item() / edit.delta_W.norm().item() < 1e-4
    assert edit.delta_W.norm().item() < ref.norm().item()  # strict (ref has top-r part)
    assert torch.allclose(edit.delta_W, ref - basis @ (basis.T @ ref), atol=1e-6)


def test_tail_only_all_in_topr_raises():
    basis = _basis()
    ref = basis @ torch.randn(R, D_S)
    with pytest.raises(RuntimeError, match="entirely in the top-r"):
        make_tail_only(ref, basis, TS)


# --- 8-11: make_readout_pull ------------------------------------------------------


def test_readout_pull_shape_and_restoration():
    model = _tiny_model()
    W_before = model.lm_head.weight.clone()
    sample = _sample(model)
    edit = make_readout_pull(
        model, sample["input_ids"], sample["attention_mask"],
        layer_idx=3, token_set=TS,
        target_J_p=torch.randn(K, D_S), n_steps=3, lr=1e-2, seed=0,
    )
    assert edit.delta_W is not None
    assert edit.delta_W.shape == (K, D_S)
    assert torch.equal(model.lm_head.weight, W_before)  # bitwise restoration
    assert edit.name == "readout_pull"
    assert edit.token_set == tuple(TS)


def test_readout_pull_adam_moved():
    model = _tiny_model()
    sample = _sample(model)
    edit = make_readout_pull(
        model, sample["input_ids"], sample["attention_mask"],
        layer_idx=3, token_set=TS,
        target_J_p=torch.randn(K, D_S), n_steps=3, lr=1e-2, seed=0,
    )
    assert edit.norm_frobenius > 0.0


def test_readout_pull_requires_grad_restoration():
    model = _tiny_model()
    model.lm_head.weight.requires_grad_(False)
    sample = _sample(model)
    make_readout_pull(
        model, sample["input_ids"], sample["attention_mask"],
        layer_idx=3, token_set=TS,
        target_J_p=torch.randn(K, D_S), n_steps=2, lr=1e-2, seed=0,
    )
    assert not model.lm_head.weight.requires_grad


def test_readout_pull_with_top_r_basis_fills_projection():
    model = _tiny_model()
    sample = _sample(model)
    edit = make_readout_pull(
        model, sample["input_ids"], sample["attention_mask"],
        layer_idx=3, token_set=TS,
        target_J_p=torch.randn(K, D_S), n_steps=2, lr=1e-2, seed=0,
        top_r_basis=_basis(),
    )
    assert 0.0 <= edit.projection_onto_top_r <= 1.0 + 1e-6
    assert "target_J_p_hash" in edit.meta and edit.meta["lr"] == 1e-2


def test_readout_pull_errors():
    model = _tiny_model()
    sample = _sample(model)
    ids, mask = sample["input_ids"], sample["attention_mask"]
    with pytest.raises(ValueError, match="target_J_p"):
        make_readout_pull(model, ids, mask, 1, TS, torch.randn(K, D_S - 1), n_steps=1)
    with pytest.raises(ValueError, match="n_steps"):
        make_readout_pull(model, ids, mask, 1, TS, torch.randn(K, D_S), n_steps=0)
    with pytest.raises(ValueError, match="lr"):
        make_readout_pull(model, ids, mask, 1, TS, torch.randn(K, D_S), n_steps=1, lr=0.0)


# --- 12-16: apply_edit -------------------------------------------------------------


def test_apply_edit_base_noop():
    model = _tiny_model()
    W_before = model.lm_head.weight.clone()
    with apply_edit(model, make_base(TS)):
        assert torch.equal(model.lm_head.weight, W_before)
    assert torch.equal(model.lm_head.weight, W_before)


def test_apply_edit_restores_on_exception():
    model = _tiny_model()
    W_before = model.lm_head.weight.clone()
    edit = make_tail_only(_ref(), _basis(), TS)
    with pytest.raises(RuntimeError, match="boom"):
        with apply_edit(model, edit):
            raise RuntimeError("boom")
    assert torch.equal(model.lm_head.weight, W_before)


def test_apply_edit_visible_inside():
    model = _tiny_model()
    W_before = model.lm_head.weight.clone()
    edit = make_tail_only(_ref(), _basis(), TS)
    with apply_edit(model, edit):
        W_now = model.lm_head.weight
        assert not torch.equal(W_now[TS], W_before[TS])
        assert torch.allclose(W_now[TS], W_before[TS] + edit.delta_W)
    assert torch.equal(model.lm_head.weight, W_before)


def test_apply_edit_nesting_raises():
    model = _tiny_model()
    edit = make_tail_only(_ref(), _basis(), TS)
    with pytest.raises(RuntimeError, match="not re-entrant"):
        with apply_edit(model, edit):
            with apply_edit(model, edit):
                pass


def test_apply_edit_wrong_layer_raises():
    model = _tiny_model()
    edit = make_base(TS)
    bad = EditSpec(
        name="x", delta_W=None, token_set=tuple(TS), target_layer="layer.0",
        norm_frobenius=0.0, projection_onto_top_r=0.0, seed=None, meta={},
    )
    assert edit is not None
    with pytest.raises(NotImplementedError, match="lm_head"):
        with apply_edit(model, bad):
            pass


def test_apply_edit_shape_check():
    model = _tiny_model()
    bad = EditSpec(
        name="bad", delta_W=torch.randn(4, D_S), token_set=tuple(TS),
        target_layer="lm_head", norm_frobenius=1.0, projection_onto_top_r=0.0,
        seed=None, meta={},
    )
    with pytest.raises(ValueError, match="delta_W shape"):
        with apply_edit(model, bad):
            pass


# --- 17-20: apply_edit_and_cache ------------------------------------------------------


def test_apply_edit_and_cache_roundtrip(tmp_path):
    model = _tiny_model()
    edit = make_tail_only(_ref(), _basis(), TS)
    samples = [_sample(model, S=6), _sample(model, S=6)]
    model.train()  # must be restored to train after the call (review #3)
    info = apply_edit_and_cache(model, edit, samples, layers=[3],
                                cache_dir=str(tmp_path))
    h_path = str(tmp_path / "tail_only" / "L03" / "doc0000_h.pt")
    p_path = str(tmp_path / "tail_only" / "L03" / "doc0000_p.pt")
    meta_path = str(tmp_path / "tail_only" / "L03" / "doc0000_meta.json")
    assert os.path.exists(h_path)
    h = torch.load(h_path, weights_only=False)["h"]
    p = torch.load(p_path, weights_only=False)["p"]
    assert h.shape == (6, D_S) and h.dtype == torch.float32
    assert p.shape == (6, K) and p.dtype == torch.float32
    # review #1: p_t must be re-normalized on the token_set (sum ≈ 1 per row)
    assert torch.allclose(p.sum(dim=-1), torch.ones(6), atol=1e-5)
    # review #2: meta carries model_dtype
    import json
    meta = json.load(open(meta_path))
    assert "model_dtype" in meta
    assert info["S"] == 6 and info["K"] == K and info["n_docs"] == 2
    assert model.training  # training mode restored


def test_apply_edit_and_cache_mixed_S_raises(tmp_path):
    model = _tiny_model()
    edit = make_tail_only(_ref(), _basis(), TS)
    samples = [_sample(model, S=6), _sample(model, S=7)]
    with pytest.raises(ValueError, match="same S"):
        apply_edit_and_cache(model, edit, samples, layers=[3],
                             cache_dir=str(tmp_path))


def test_apply_edit_and_cache_restores_model(tmp_path):
    model = _tiny_model()
    W_before = model.lm_head.weight.clone()
    edit = make_tail_only(_ref(), _basis(), TS)
    apply_edit_and_cache(model, edit, [_sample(model)], layers=[0, 3],
                         cache_dir=str(tmp_path))
    assert torch.equal(model.lm_head.weight, W_before)


def test_apply_edit_and_cache_overwrite_false_skips(tmp_path):
    model = _tiny_model()
    edit = make_tail_only(_ref(), _basis(), TS)
    samples = [_sample(model)]
    apply_edit_and_cache(model, edit, samples, layers=[3], cache_dir=str(tmp_path))
    h_path = tmp_path / "tail_only" / "L03" / "doc0000_h.pt"
    mtime1 = os.path.getmtime(h_path)
    # second call: consistent cache → skipped, mtime unchanged
    apply_edit_and_cache(model, edit, samples, layers=[3], cache_dir=str(tmp_path),
                         overwrite=False)
    assert os.path.getmtime(h_path) == mtime1


def test_apply_edit_and_cache_meta_consistency(tmp_path):
    model = _tiny_model()
    edit = make_tail_only(_ref(), _basis(), TS)
    apply_edit_and_cache(model, edit, [_sample(model)], layers=[3],
                         cache_dir=str(tmp_path))
    meta_path = tmp_path / "tail_only" / "L03" / "doc0000_meta.json"
    meta = json.loads(meta_path.read_text())
    for key in ("edit", "layer", "doc", "S", "D_S", "K", "torch", "transformers"):
        assert key in meta, key
    assert meta["edit"] == "tail_only" and meta["layer"] == 3 and meta["doc"] == 0

    # mismatch → RuntimeError on re-run with different S
    bad_sample = _sample(model, S=11)
    with pytest.raises(RuntimeError, match="meta mismatch"):
        apply_edit_and_cache(model, edit, [bad_sample], layers=[3],
                             cache_dir=str(tmp_path))


def test_apply_edit_and_cache_errors(tmp_path):
    model = _tiny_model()
    edit = make_base(TS)
    with pytest.raises(ValueError, match="empty"):
        apply_edit_and_cache(model, edit, [], layers=[3], cache_dir=str(tmp_path))
    with pytest.raises(ValueError, match="layer"):
        apply_edit_and_cache(model, edit, [_sample(model)], layers=[99],
                             cache_dir=str(tmp_path))


# --- 21: the cached h must be the OUTPUT of layer L (audit4 B1) -----------


def test_apply_edit_and_cache_stores_layer_output(tmp_path):
    """Hidden-states indexing: hidden_states[0] = embeddings, [l+1] = output of
    layer l. The consumer contract (``compute_jacobian_for_tokens(layer_idx=L)``
    reads ``hidden_states[L+1]`` and replays L+1…n) therefore needs
    ``h_states[L+1]``. Writing ``h_states[L]`` cached the INPUT of L (= output of
    L−1) while the replay skipped L — a J built from the neighbouring layer
    (audit docs/audit4.pdf B1, 10.7 % relative on a check model)."""
    model = _tiny_model()
    edit = make_base(TS)
    sample = _sample(model, S=6)
    apply_edit_and_cache(model, edit, [sample], layers=[2], cache_dir=str(tmp_path))
    h = torch.load(tmp_path / "base" / "L02" / "doc0000_h.pt",
                   weights_only=False)["h"]
    model.eval()
    with torch.no_grad():
        out = model(**sample, output_hidden_states=True, use_cache=False)
    out_L = out.hidden_states[3][0].float()      # output of layer 2
    in_L = out.hidden_states[2][0].float()       # what the buggy line stored
    assert torch.allclose(h, out_L, atol=1e-6, rtol=1e-5), \
        "cached h is not hidden_states[L+1]"
    assert float((h - in_L).norm() / in_L.norm()) > 0.02, \
        "the check is blind: input and output of layer 2 are indistinguishable"


def test_apply_edit_and_cache_rejects_pre_B1_cache(tmp_path):
    """Caches written before the B1 fix have no ``h_source`` key — reusing them
    would silently feed layer-L-1 activations, so the meta check must reject."""
    model = _tiny_model()
    edit = make_base(TS)
    apply_edit_and_cache(model, edit, [_sample(model, S=6)], layers=[2],
                         cache_dir=str(tmp_path))
    meta_path = tmp_path / "base" / "L02" / "doc0000_meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["h_source"] == "hidden_states[L+1]"
    meta.pop("h_source")
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="meta mismatch"):
        apply_edit_and_cache(model, edit, [_sample(model, S=6)], layers=[2],
                             cache_dir=str(tmp_path))


# --- 22: KL leash weight is literal, full-vocabulary (audit4 B3) ----------


def test_kl_leash_reduction_is_a_sum_over_the_full_vocabulary():
    """``F.kl_div(..., reduction="batchmean")`` divides by the size of dim 0.

    The old leash fed a 1-D ``[K]`` tensor, so the KL came out as KL/K — with
    K=128 in production a nominal weight of 0.1 acted as 7.8e-4. The fix feeds
    ``[1, V]`` log-probs with ``log_target=True``: batch size 1 → the true KL,
    and over the full vocabulary so mass leaking out of the token set is visible
    (ref-math «leash»). This pins the exact convention the code now relies on."""
    import torch.nn.functional as F

    logits = torch.randn(1, 200)
    log_edit = torch.log_softmax(logits, dim=-1)
    log_base = torch.log_softmax(torch.randn(1, 200), dim=-1)
    # F.kl_div(input, target) is TARGET-weighted: Σ p_target(log p_target − input)
    # = KL(edit ‖ base) with input = log p_base — the operand order of both the
    # core leash and kaggle_kernel/exp16_tpu/exp16_readout_pull.py.
    manual = float((log_edit.exp() * (log_edit - log_base)).sum())
    got = float(F.kl_div(log_base, log_edit, reduction="batchmean", log_target=True))
    assert abs(got - manual) < 1e-6, "[1,V] batchmean must equal the KL sum"
    # the reverted form (1-D over a K-subset) is K times smaller — the bug
    K = 8
    got_1d = float(F.kl_div(log_base[0, :K], log_edit[0, :K],
                            reduction="batchmean", log_target=True))
    sub_manual = float((log_edit[0, :K].exp()
                        * (log_edit[0, :K] - log_base[0, :K])).sum())
    assert abs(got_1d - sub_manual / K) < 1e-9, "batchmean on 1-D divides by K"


# --- 23: the Adam row mask must write through ------------------------------


def test_readout_pull_grad_mask_is_not_a_noop():
    """``t[~mask].zero_()`` is a silent no-op: boolean indexing returns a COPY.

    The mask that keeps Adam inside ``lm_head.weight[token_set]`` must assign
    (``grad[~mask] = 0``), which goes through ``index_put_``. While the leash was
    a K-subset KL the gradient outside the token set was exactly zero, so the no-op
    was invisible; the full-vocabulary KL (audit4 B3) makes every row of lm_head
    gradient-bearing, and a no-op mask then silently optimizes all V rows — which
    is also what broke ``test_readout_pull_shape_and_restoration`` when the KL was
    fixed."""
    import inspect

    from prism.model import interventions as _iv

    t = torch.arange(12.0).reshape(6, 2)
    m = torch.zeros(6, dtype=torch.bool)
    m[:2] = True
    copy_form = t.clone()
    copy_form.data[~m].zero_()
    assign_form = t.clone()
    assign_form.data[~m] = 0.0
    assert float(copy_form[2:].abs().sum()) > 0, "copy trap changed behaviour"
    assert float(assign_form[2:].abs().sum()) == 0.0

    src = inspect.getsource(_iv.make_readout_pull)
    assert "grad.data[~ts_mask] = 0.0" in src, \
        "row mask must assign (index_put_), not .zero_() on a boolean-indexed copy"
