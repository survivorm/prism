"""PRISM: Jacobian-based analysis of transformer models.

Public API. Import from ``prism`` rather than submodules when possible.
PRISM_PKG (18.12): модули переехали в `prism/{core,model,infra}/`, шимов по
старым путям НЕТ (решение оператора): ``from prism.jacobian import ...``
ломается; работают ``from prism.model.jacobian import ...`` и
``from prism import jacobian`` (fallback `__getattr__` ищет подпакеты).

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
#      у 16 файлов, которые сами torch не трогают (замер родителя 16.12; перемещено
#      в этом раунде — см. таблицу «до/после» в отчёте);
#   2) регресс: после переноса dump_json_atomic в ядро (95f318aa) `from
#      tools.artifact_io import dump_json_atomic` падал с «ModuleNotFoundError: NO torch»
#      в лёгком окружении (Kaggle-light) — из-за тяжёлого __init__, а не из-за shim.

import importlib

# name -> submodule. СНЯТО МЕХАНИЧЕСКИ с предыдущей версии этого файла
# (ast-разбор `from .X import (...)`, git show HEAD:prism/__init__.py): 77 имён
# (73 + 4 LOPO-имена 16.12), значения = пути в подпакетах prism/{core,model,infra}/
# (PRISM_PKG 18.12), дублей нет, порядок совпадает с прежним `__all__`.
# Это публичный API — потеря имени молча ломает 164 файла;
# править таблицу = править API осознанно.
_LAZY = {
    "jacobian_gap": "model.bridge",
    "compute_esg": "model.esg",
    "compute_esg_per_sample": "model.esg",
    "cross_positional_gramian": "model.esg",
    "compute_jacobian_for_tokens": "model.jacobian",
    "compute_hidden_jacobian": "model.jacobian",
    "compute_hidden_jacobian_rows": "model.jacobian",
    "softmax_jacobian": "model.jacobian",
    "uniform_centered": "model.jacobian",
    "bridge_rows_backward": "model.jacobian",
    "h_norm_at_perturbed_h": "model.jacobian",
    "load_calibration_data": "model.calibration",
    "extract_embeddings": "model.calibration",
    "uniform_layer_mapping": "model.calibration",
    "get_layer_types": "model.calibration",
    "build_global_token_set": "model.calibration",
    "run_layer_diagnostics": "model.diagnostics",
    "run_identity_test": "model.diagnostics",
    "run_heatmap": "model.diagnostics",
    "select_pairs": "infra.layer_selection",
    "classify_pair": "infra.layer_selection",
    "find_targets_dir": "infra.cache_io",
    "SVDCache": "infra.cache",
    "MetricCache": "infra.cache",
    "bootstrap_ci": "infra.cache",
    "bootstrap_ci_paired": "infra.cache",
    "deterministic_mode": "infra.cache",
    "iter_position_pairs": "infra.cache",
    "top_r_svd": "model.spectral",
    "spectrum_from_gramian": "model.spectral",
    "eigengap": "model.spectral",
    "eigengap_min": "model.spectral",
    "entropy_effective_rank": "model.spectral",
    "stable_rank": "model.spectral",
    "participation_ratio": "model.spectral",
    "snr_top1_vs_rest": "model.spectral",
    "snr_e14": "model.spectral",
    "snr_e14_parts": "model.spectral",
    "gauge_share": "model.spectral",
    "gauge_share_top1": "model.spectral",
    "procrustes_align": "model.holonomy",
    "holonomy_accumulate": "model.holonomy",
    "holonomy_spectrum": "model.holonomy",
    "geodesic_curvature": "model.holonomy",
    "eigenframe_basis": "model.holonomy",
    "holonomy_along_path": "model.holonomy",
    "holonomy_along_2d_loop": "model.holonomy",
    "build_M_K": "model.jstruct",
    "decompose_w_vs_uhat": "model.jstruct",
    "v_pred_from_JT": "model.jstruct",
    "EditSpec": "model.interventions",
    "make_base": "model.interventions",
    "make_readout_pull": "model.interventions",
    "make_random_ortho": "model.interventions",
    "make_random_matched": "model.interventions",
    "make_tail_only": "model.interventions",
    "apply_edit": "model.interventions",
    "apply_edit_and_cache": "model.interventions",
    "calibrate_noise_floor": "model.noise",
    "validate_signal": "model.noise",
    "permutation_max_statistic": "core.permutation",
    "generate_null": "core.permutation",
    "cluster_based_permutation": "core.permutation",
    "zigzag_persistence": "core.topology",
    "project_to_subspace": "core.topology",
    "project_to_pca_subspace": "core.topology",
    "ExperimentSpec": "infra.pipeline",
    "OutputArtifacts": "infra.pipeline",
    "run_spec": "infra.pipeline",
    "run_many": "infra.pipeline",
    "validate_spec": "infra.pipeline",
    "load_artifacts": "infra.pipeline",
    "default_output_subdir": "infra.pipeline",
    # 16.12 (указание оператора: общая математика в ядре, отладка один раз):
    # LOPO-проеционная машина, вынесена из experiments/e16/e16s_lopo_proj_floor.py
    "lopo_direction": "core.lopo",
    "row_channels": "core.lopo",
    "cluster_multiset_stats": "core.lopo",
    "mix_band_power": "core.lopo",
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
    # не публичный символ API: пробуем подмодули (prism.infra.artifact_io, ...);
    # структура core/model/infra (PRISM_PKG, 18.12) — три уровня глубины
    last_exc = None
    for prefix in ("", "core.", "model.", "infra."):
        try:
            return importlib.import_module(f".{prefix}{name}", __name__)
        except ModuleNotFoundError as exc:
            if exc.name == f"{__name__}.{prefix}{name}":
                last_exc = exc  # подмодуля на этом уровне нет — следующий
                continue
            raise  # подмодуль есть, но ему чего-то не хватает — громко и по имени
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    ) from last_exc


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
