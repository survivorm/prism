"""PRISM: Jacobian-based analysis of transformer models.

Public API. Import from ``prism`` rather than submodules when possible.
Backward-compatible: ``from prism.jacobian import ...`` continues to work.

The public API is resolved LAZILY (PEP 562 module ``__getattr__``): ``import prism``
loads no submodule, so it pulls in no torch/datasets/transformers. Touching a symbol
imports the submodule that owns it, and if that submodule's own dependency is absent
the failure is a ``ModuleNotFoundError`` naming BOTH the symbol and the missing module.
``from prism import <any name below>`` and ``from prism.<mod> import ...`` behave exactly
as before — the name -> submodule table below is the API, generated from the pre-lazy file.
"""

# NOTE (audit docs/changed_review.md, 2026-07-18): prism.calibration imports
# `datasets` at module level, so `import prism` REQUIRES `datasets` to be
# installed (pre-v6.0 __init__ was docstring-only and had no such dependency).
# Deliberately NOT wrapped in try/except and NOT made a lazy import:
# `load_calibration_data` is a core entry point of the public API, and a
# silent absence would surface as a confusing NameError deep in a
# long-running experiment. If `datasets` is missing, `import prism` fails
# with a clear ModuleNotFoundError at install/import time. To use the rest
# of the package without it: `pip install datasets` (it is small).
#
# ПЕРЕСМОТРЕНО 16.12 (задача CORE2, docs/dynamic/CORE2_R1.md): ленивость ВНЕДРЕНА,
# смысл NOTE сохранён другим механизмом — `ModuleNotFoundError` бьёт в момент обращения
# к символу и именуется и символ, и недостающий модуль (tests/test_prism_lazy_init.py (b)),
# а не глубокий NameError. Две причины, почему старое решение было отменено:
#   1) цена eager-импорта: `import prism` = 5.01 с и 4409 модулей, torch в sys.modules
#      у 16 файлов, которые сами torch не трогают (замер родителя 16.12; перемierzено
#      в этом раунде — см. таблицу «до/после» в отчёте);
#   2) регресс: после переноса dump_json_atomic в ядро (95f318aa) `from
#      tools.artifact_io import dump_json_atomic` падал с «ModuleNotFoundError: NO torch»
#      в лёгком окружении (Kaggle-light) — из-за тяжёлого __init__, а не из-за shim.

import importlib

# name -> submodule. СНЯТО МЕХАНИЧЕСКИ с предыдущей версии этого файла
# (ast-разбор `from .X import (...)`, git show HEAD:prism/__init__.py): 73 имени,
# 15 модулей, дублей нет, порядок совпадает с прежним `__all__`. Это публичный API —
# потеря имени молча ломает 164 файла; править таблицу = править API осознанно.
_LAZY = {
    "jacobian_gap": "bridge",
    "compute_esg": "esg",
    "compute_esg_per_sample": "esg",
    "cross_positional_gramian": "esg",
    "compute_jacobian_for_tokens": "jacobian",
    "compute_hidden_jacobian": "jacobian",
    "compute_hidden_jacobian_rows": "jacobian",
    "softmax_jacobian": "jacobian",
    "uniform_centered": "jacobian",
    "bridge_rows_backward": "jacobian",
    "h_norm_at_perturbed_h": "jacobian",
    "load_calibration_data": "calibration",
    "extract_embeddings": "calibration",
    "uniform_layer_mapping": "calibration",
    "get_layer_types": "calibration",
    "build_global_token_set": "calibration",
    "run_layer_diagnostics": "diagnostics",
    "run_identity_test": "diagnostics",
    "run_heatmap": "diagnostics",
    "select_pairs": "layer_selection",
    "classify_pair": "layer_selection",
    "find_targets_dir": "cache_io",
    "SVDCache": "cache",
    "MetricCache": "cache",
    "bootstrap_ci": "cache",
    "bootstrap_ci_paired": "cache",
    "deterministic_mode": "cache",
    "iter_position_pairs": "cache",
    "top_r_svd": "spectral",
    "spectrum_from_gramian": "spectral",
    "eigengap": "spectral",
    "eigengap_min": "spectral",
    "entropy_effective_rank": "spectral",
    "stable_rank": "spectral",
    "participation_ratio": "spectral",
    "snr_top1_vs_rest": "spectral",
    "snr_e14": "spectral",
    "snr_e14_parts": "spectral",
    "gauge_share": "spectral",
    "gauge_share_top1": "spectral",
    "procrustes_align": "holonomy",
    "holonomy_accumulate": "holonomy",
    "holonomy_spectrum": "holonomy",
    "geodesic_curvature": "holonomy",
    "eigenframe_basis": "holonomy",
    "holonomy_along_path": "holonomy",
    "holonomy_along_2d_loop": "holonomy",
    "build_M_K": "jstruct",
    "decompose_w_vs_uhat": "jstruct",
    "v_pred_from_JT": "jstruct",
    "EditSpec": "interventions",
    "make_base": "interventions",
    "make_readout_pull": "interventions",
    "make_random_ortho": "interventions",
    "make_random_matched": "interventions",
    "make_tail_only": "interventions",
    "apply_edit": "interventions",
    "apply_edit_and_cache": "interventions",
    "calibrate_noise_floor": "noise",
    "validate_signal": "noise",
    "permutation_max_statistic": "permutation",
    "generate_null": "permutation",
    "cluster_based_permutation": "permutation",
    "zigzag_persistence": "topology",
    "project_to_subspace": "topology",
    "project_to_pca_subspace": "topology",
    "ExperimentSpec": "pipeline",
    "OutputArtifacts": "pipeline",
    "run_spec": "pipeline",
    "run_many": "pipeline",
    "validate_spec": "pipeline",
    "load_artifacts": "pipeline",
    "default_output_subdir": "pipeline",
    # 16.12 (указание оператора: общая математика в ядре, отладка один раз):
    # LOPO-проеционная машина, вынесена из experiments/e16/e16s_lopo_proj_floor.py
    "lopo_direction": "lopo",
    "row_channels": "lopo",
    "cluster_multiset_stats": "lopo",
    "mix_band_power": "lopo",
}

__all__ = list(_LAZY)


def __getattr__(name):
    """PEP 562: резолв публичного символа = импорт его подмодуля (см. NOTE выше)."""
    mod = _LAZY.get(name)
    if mod is not None:
        try:
            m = importlib.import_module(f".{mod}", __name__)
        except ModuleNotFoundError as exc:
            err = ModuleNotFoundError(
                f"prism.{name} lives in prism.{mod}, whose own import failed: {exc}"
            )
            err.name = exc.name or f"prism.{mod}"
            raise err from exc
        value = getattr(m, name)
        globals()[name] = value  # кэш: повторное обращение идёт обычный путь
        return value
    # не публичный символ API: пробуем подмодуль (prism.artifact_io, prism.explog, ...)
    try:
        return importlib.import_module(f".{name}", __name__)
    except ModuleNotFoundError as exc:
        if exc.name == f"{__name__}.{name}":
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r}"
            ) from None
        raise  # подмодуль есть, но ему чего-то не хватает — громко и по имени


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
