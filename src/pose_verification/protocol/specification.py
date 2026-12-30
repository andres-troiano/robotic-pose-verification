"""Versioned specification for the cross-category transfer comparison."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
from importlib import resources
import json
from pathlib import Path

from pose_verification.datasets.robi_inventory import (
    CATEGORIES as DEVELOPMENT_SPECS,
    PILOT_GENERATOR,
    PILOT_SCENES,
    PILOT_SENSOR,
)
from pose_verification.decisions.selection import TIE_BREAK_SEED
from pose_verification.evaluation.evidence_cache import CACHE_SCHEMA as EVIDENCE_CACHE_SCHEMA
from pose_verification.evaluation.evidence_cache import CODE_CONVENTION
from pose_verification.evaluation.labels import TOLERANCES
from pose_verification.evaluation.probabilities import PROBABILITY_BIN_EDGES
from pose_verification.evaluation.renderer_parity import MAX_CHECKS_PER_SCENE, PARITY_RULE
from pose_verification.evaluation.support import AGREEMENT_BAND_MM
from pose_verification.geometry.conventions import (
    AXIAL_DISPLACEMENT_BOUND_MM as LOCKED_AXIAL_BOUND_MM,
    EYE_BOLT_SURFACE_MEDIAN_REVIEW_MM,
    INTERIOR_PLANE_COUNT,
    PROCEDURE_ID,
    SCREW_REFINEMENT_FACTOR,
    SHAFT_ARC_SAMPLES,
    SHAFT_DRIFT_FLAG_MM,
    SHAFT_HEAD_RADIUS_RATIO,
    SHAFT_MIN_RUN,
    SHAFT_RADIUS_RELATIVE_MAX,
    SHAFT_RELATIVE_RMS_MAX,
    SHAFT_TIP_PLANE_MARGIN,
    SURFACE_CHECK_SEED,
    SURFACE_PLAUSIBLE_SEPARATION_MM,
    SURFACE_SAMPLE_COUNT,
    SURFACE_SAMPLE_SEED,
    SURFACE_TIE_ATOL_MM,
    TUBE_FITTING_TRANSFORM_FINGERPRINT,
)
from pose_verification.geometry.surface import SAMPLE_COUNT
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    CAMERA_POLICY_STRICT,
    PPF_POLICY_ORIENTED,
    PPF_POLICY_STRICT,
    camera_policy_record,
    ppf_policy_record,
)
from pose_verification.models.baselines import MODEL_SETTINGS, PROBABILITY_THRESHOLD
from pose_verification.models.features import FEATURE_CONTRACT
from pose_verification.models.spatial_cache import CACHE_SCHEMA as SPATIAL_CACHE_SCHEMA
from pose_verification.models.spatial_cnn import (
    ADAM_BETAS,
    ADAM_EPS,
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_TRAINABLE_PARAMETERS,
    MODEL_CONTRACT,
    N_EPOCHS,
    SEEDS,
    WEIGHT_DECAY,
)
from pose_verification.models.spatial_maps import PREPROCESSING_CONTRACT, preprocessing_fingerprint
from pose_verification.rendering.depth import NEAR_Z_MM
from pose_verification.rendering.qualification import DEPTH_SHA256, QUALIFICATION

SCHEMA = "transfer_comparison"
VERSION = 6
SPECIFICATION_FILE = "transfer_specification.json"
DRAFT_SPECIFICATION_FILE = "draft_specification.json"
PREVIOUS_SPECIFICATION_FILE = "previous_specification.json"
REFERENCE_RENDERER_SPECIFICATION_FILE = "reference_renderer_specification.json"
PRECEDING_SPECIFICATION_FILE = "preceding_specification.json"
CORRECTED_SPECIFICATION_FILE = "corrected_specification.json"
DRAFT_FINGERPRINT = "a8559f7ed3eb59534e77ba990bda4de2d6bbd13e530817adf9e64c9be56e0ac6"
PREVIOUS_FINGERPRINT = "dc864452783b778b4dff5fcc5fe993c1f71860a8896d2214ec92b77cd04fcd94"
REFERENCE_RENDERER_FINGERPRINT = "a7aaf4a915e387eb991a511348c1dd95e76d2777370d4aa138d1bb3d92727ad5"
PRECEDING_FINGERPRINT = "78350a631e563975161ea58f63d9368d913cb99545cec65e50dbd01c8ebac06d"
CORRECTED_FINGERPRINT = "93dc58cbcf954f3c8182e88ca9f375dc29afbfda64c6eca0f31cd318dfbb0cf5"
DRAFT_VERSION = 1
PREVIOUS_VERSION = 2
REFERENCE_RENDERER_VERSION = 3
PRECEDING_VERSION = 4
CORRECTED_VERSION = 5

DEVELOPMENT_CATEGORIES = ("tube_fitting", "zigzag")
TRANSFER_TARGETS = ("chrome_screw", "din_connector", "d_sub_connector", "eye_bolt", "gear")
ALL_CATEGORIES = DEVELOPMENT_CATEGORIES + TRANSFER_TARGETS

PROBABILITY_METHODS = ("constant", "geometric_support", "fraction_logistic", "signed", "unsigned")
DECISION_METHODS = ("geometric_support", "fraction_logistic", "signed", "unsigned")
SPATIAL_METHODS = ("signed", "unsigned")
EXPLORATORY_METHOD = "agreement_given_valid"
PRIMARY_LABEL = "10pct"
SENSITIVITY_LABELS = ("5pct", "15pct", "2mm")
GEAR_SENSITIVITY_LABEL = "gear_twelvefold_10pct"
COVERAGE_TARGET = 0.80
HIGH_SUPPORT_CUTOFF = 0.70
OFF_IMAGE_SCORE = 0.0
CANDIDATE_TOP_FRACTION = 0.10
CURVE_POINTS = 20
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 20261228
BOOTSTRAP_LEVEL = 0.95
AXIAL_DISPLACEMENT_BOUND_MM = LOCKED_AXIAL_BOUND_MM
SPATIAL_PARAMETERS = 24_817

# Quartile edges of development evidence fractions under equal category mass.
DIAGNOSTIC_BINS = {
    "support": [0.0, 0.177, 0.366, 0.596, 1.0],
    "missing_fraction": [0.0, 0.090, 0.173, 0.277, 1.0],
    "nearer_fraction": [0.0, 0.044, 0.138, 0.289, 1.0],
    "farther_fraction": [0.0, 0.080, 0.206, 0.343, 1.0],
}

REFERENCE_RENDERER = "pose_verification.rendering.depth.render_depth"
COMPILED_RENDERER = "pose_verification.rendering.compiled.render_depth_compiled"
RENDERER_EXECUTION_GUARD = {
    "check": (
        "scope, source, binding, library, build record, reference, host and the local "
        "qualification record are verified before the library is loaded or output is written; "
        "a missing or different value stops the run"
    ),
    "library_load": "each process loads exactly the bytes it hashed",
    "operator_attestation": (
        "required before activation, because the original records do not identify the machine"
    ),
    "compilation": "never implicit",
    "fallback": "none; no renderer is substituted for a run, category, view or proposal",
    "resume": "only with the same specification fingerprint and renderer qualification",
    "reference_runs": "the Python renderer runs under its own specification and run identity",
    "development_features": (
        "fresh outputs of the configured renderer for both development categories; features "
        "produced under an earlier specification are read-only comparison references, with no "
        "relabeling, reuse bridge or mixing"
    ),
    "comparison_records": "never enter features, labels, fitting, predictions or decisions",
}
REUSABLE_STRUCTURAL_CHECKS = (
    "source_identity",
    "inventory_reconciliation",
    "axis_measurement",
    "screw_sampling",
    "frame_alignment",
    "shared_arrangements",
    "visibility_encoding",
)

_CATEGORY_TABLE = {
    "tube_fitting": ("Tube fitting", 24.5, 18938, 0, "sixfold_local_y"),
    "zigzag": ("Zigzag", 76.2, 8739, 2, "identity"),
    "chrome_screw": ("Chrome screw", 29.1, 68696, 0, "axial_shaft_local_z"),
    "din_connector": ("DIN connector", 32.5, 47082, 11, "identity"),
    "d_sub_connector": ("D-Sub connector", 30.2, 107129, 0, "identity"),
    "eye_bolt": ("Eye bolt", 47.2, 16425, 5, "twofold_local_y"),
    "gear": ("Gear", 36.8, 11887, 8, "identity"),
}

_DEVELOPMENT_CAD = {
    "tube_fitting": "220158a13d388584bd2b4a74720533fa7bfc95ab3e6acc2dae8b8d8bfccdd3be",
    "zigzag": "db022821ebc7099aaa4f0283073d6eeb2034feac7cff938a05f5cbc206a988f0",
}


def canonical_json(payload: object) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def fingerprint(payload: object) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _jsonable(payload: object):
    return json.loads(json.dumps(payload))


def fold_plan() -> list[dict[str, object]]:
    return [
        {
            "fold": target,
            "target": target,
            "training": [category for category in ALL_CATEGORIES if category != target],
        }
        for target in TRANSFER_TARGETS
    ]


def _categories() -> dict[str, object]:
    table = {}
    for key in ALL_CATEGORIES:
        name, diameter, proposals, empty, symmetry = _CATEGORY_TABLE[key]
        development = key in DEVELOPMENT_CATEGORIES
        if development:
            spec = DEVELOPMENT_SPECS[key]
            if spec.diameter_mm != diameter or spec.symmetry != symmetry:
                raise RuntimeError(f"development category {key} disagrees with the inventory")
        table[key] = {
            "name": name,
            "role": "development" if development else "transfer_target",
            "nominal_diameter_mm": diameter,
            "primary_tolerance_mm": round(0.10 * diameter, 10),
            "symmetry": symmetry,
            "inventory": {
                "scenes": len(PILOT_SCENES),
                "views": 696,
                "proposals": proposals,
                "empty_lists": empty,
            },
            "cad": {
                "member": f"_CAD_models/{DEVELOPMENT_SPECS[key].cad_name}" if development else None,
                "sha256": _DEVELOPMENT_CAD.get(key),
                "identity": (
                    "pinned SHA-256 of the official STL"
                    if development
                    else "official STL member of the pinned CAD archive; member name and "
                    "SHA-256 are recorded at preflight before any label is computed"
                ),
            },
        }
    return table


def _geometry() -> dict[str, object]:
    return {
        "units": "millimetres",
        "frame_convention": "stored annotation and PPF matrices are object-to-world",
        "object_to_camera": "inverse(camera_pose) @ object_placement",
        "camera_policy": camera_policy_record(CAMERA_POLICY_GRAM),
        "ppf_policy": ppf_policy_record(PPF_POLICY_ORIENTED),
        "annotation_policy": ppf_policy_record(PPF_POLICY_STRICT),
        "generic_inverse_policy": CAMERA_POLICY_STRICT,
        "camera_inversion": "R_inv = R.T; t_inv = -R.T @ t; no matrix inverse and no SO(3) projection",
        "depth": {
            "depth_unit_mm": 0.03125,
            "missing_value": 0,
            "finite_required": True,
            "image_size": [1280, 1024],
        },
        "mesh": "binary STL; vertices merged after rounding to 6 decimals, keeping the first occurrence",
        "renderer": {
            "implementation": COMPILED_RENDERER,
            "scope": (
                "valid proposals of isolated reconstruction in development and reserved "
                "categories; the joint alignment check stays on the reference"
            ),
            "reference": {"implementation": REFERENCE_RENDERER, "sha256": DEPTH_SHA256},
            "qualification": QUALIFICATION,
            "execution_guard": RENDERER_EXECUTION_GUARD,
            "reserved_parity": PARITY_RULE,
            "isolation": "each candidate is rendered alone",
            "near_z_mm": NEAR_Z_MM,
        },
        "evidence": {
            "residual": "measured_depth - rendered_depth",
            "agreement_band_mm": AGREEMENT_BAND_MM,
            "agreement": "valid and abs(residual) <= band",
            "nearer": "valid and residual < -band",
            "farther": "valid and residual > band",
            "missing": "silhouette pixel without a usable return",
            "support": "agreement / silhouette_pixels",
            "cache_schema": EVIDENCE_CACHE_SCHEMA,
            "codes": CODE_CONVENTION,
        },
        "alignment_check": (
            "verify_object_to_world_convention with the inverted-object control on one "
            "deterministic view per scene before fitting; failure blocks the run"
        ),
        "alignment_check_view": "the lowest listed view identifier admitted by the camera policy in each scene",
        "reconstruction_diagnostics": "lean",
    }


def _symmetry() -> dict[str, object]:
    return {
        "procedure_id": PROCEDURE_ID,
        "units": "millimetres",
        "precision": "float64",
        "rotation": "rotation_about_axis with translation c - R c; identity is exact",
        "composition": "compose the object-frame symmetry with the annotation on the right",
        "tube_fitting_transform_fingerprint": TUBE_FITTING_TRANSFORM_FINGERPRINT,
        "conventions": {
            "identity": {"order": 1},
            "sixfold_local_y": {
                "order": 6,
                "direction": [0.0, 1.0, 0.0],
                "point_mm": [0.0, 0.0, 0.0],
                "development_fingerprint": TUBE_FITTING_TRANSFORM_FINGERPRINT,
            },
            "twofold_local_y": {
                "order": 2,
                "direction": [0.0, 1.0, 0.0],
                "offset_rule": (
                    "estimate the transverse axis location from CAD section extrema; "
                    "do not snap a small offset to the origin"
                ),
                "axis_point": "componentwise median of usable section midpoints, axial coordinate 0",
            },
            "axial_shaft_local_z": {
                "nominal_direction": [0.0, 0.0, 1.0],
                "axis_fit": (
                    "select a stable cylindrical shaft interval from 99 interior planes "
                    "perpendicular to local Z and take the componentwise median of the "
                    "fitted circle centres"
                ),
                "r_max": "maximum perpendicular distance from every CAD vertex to the chosen line, including the head",
                "max_displacement_to_nearest_sample_mm": AXIAL_DISPLACEMENT_BOUND_MM,
                "discretization": (
                    "n = axial_sample_count(r_max, 0.05), the smallest n with "
                    "2 r_max sin(pi / (2 n)) <= 0.05 mm; sample 2 pi k / n from zero "
                    "without duplicating the endpoint"
                ),
                "continuous_gap": (
                    "for rigid annotations the continuous optimum lies between "
                    "max(0, e_n - b(n)) and e_n; scale b(n) by max(1, maximum spectral "
                    "norm of accepted annotation linear parts) without modifying them"
                ),
                "borderline": (
                    "check every inclusive cutoff independently; a coarse success is "
                    "definitive; if t < e_n <= t + bound for any cutoff, refine"
                ),
                "refinement_factor": SCREW_REFINEMENT_FACTOR,
                "refinement": (
                    "recompute on the nested 10n grid over all instances, retaining the "
                    "coarse angles; use the finest evaluated minimum for every cutoff"
                ),
                "unresolved_continuous": (
                    "if e_10n remains above a cutoff within the refined bound, keep the "
                    "inclusive 10n discrete label and flag it as unresolved relative to "
                    "continuous rotation; do not claim exact continuous labels"
                ),
            },
        },
        "discrete_offset": {
            "planes": INTERIOR_PLANE_COUNT,
            "schedule": "interior planes at j/100 of the axial extent, j=1,...,99",
            "section_centre": (
                "for each usable nondegenerate section, midpoint of min and max in each "
                "transverse coordinate over all section segments"
            ),
            "aggregate": "componentwise median across usable sections; not an average of mesh vertices",
            "axial_coordinate_mm": 0.0,
            "snap_small_offsets_to_origin": False,
            "diagnostics": [
                "section count",
                "spread",
                "axial trend",
                "displacement from the origin",
                "residual RMS",
            ],
        },
        "shaft_measurement": {
            "planes": INTERIOR_PLANE_COUNT,
            "contour": "largest-area closed exterior contour per usable plane",
            "arc_samples": SHAFT_ARC_SAMPLES,
            "circle_fit": "deterministic least-squares circle with free centre and radius",
            "quality": "normalized radial RMS, not the algebraic objective",
            "reject": "degenerate contours and nonpositive radii",
            "run_length": SHAFT_MIN_RUN,
            "relative_rms_max": SHAFT_RELATIVE_RMS_MAX,
            "radius_relative_max": SHAFT_RADIUS_RELATIVE_MAX,
            "selection": (
                "longest qualifying contiguous interval; ties break by smaller median "
                "radius, then lower median relative RMS, then smaller first plane index"
            ),
            "axis_point": "componentwise median of selected circle centres, with local Z",
            "tilt": "fit transverse centre versus Z as a diagnostic; do not tilt the axis",
            "drift_flag_mm": SHAFT_DRIFT_FLAG_MM,
            "tip_plane_margin": SHAFT_TIP_PLANE_MARGIN,
            "head_radius_ratio": SHAFT_HEAD_RADIUS_RATIO,
            "headed_terminal_resolution": {
                "scope": (
                    "headed Chrome screw category only; not a general classifier "
                    "for mechanical parts"
                ),
                "axis_estimator": "retain the full-profile shaft axis; the interior fit is corroboration only",
                "applies_when": (
                    "the original full-profile winner fails only the terminal-margin "
                    "check, touches exactly one terminal band, and passes every other "
                    "version 2 requirement"
                ),
                "reject": [
                    "a cylinder spanning both terminal bands",
                    "a short tip whose interior intersection is shorter than the minimum run",
                    "a tilted interval that fails the drift gate",
                    "unresolved head or shaft ambiguity",
                ],
                "head_evidence": (
                    "a separate qualifying maximal full-profile run, wholly disjoint "
                    "from the shaft, reaching the opposite terminal band, meeting the "
                    "existing cylinder quality and length conditions"
                ),
                "head_radius": (
                    "the lower edge of the head 3 percent median-radius band must "
                    "exceed the upper edge of the shaft 3 percent band"
                ),
                "head_uniqueness": (
                    "the head must be the unique unambiguous larger physical feature; "
                    "overlapping windows of the same feature are collapsed "
                    "deterministically; a subwindow of the shaft is never counted as a head"
                ),
                "review": (
                    "flag competing plausible features or unresolved coaxiality; "
                    "record the separation between the head and shaft centres; "
                    "the head does not replace the shaft estimator"
                ),
                "coaxiality_flag_mm": SHAFT_DRIFT_FLAG_MM,
                "interior_corroboration": (
                    "enumerate eligible windows over the original interior planes 6-94, "
                    "recompute every eligibility test including interval median, head "
                    "and drift checks; the unique interior winner must be the interior "
                    "intersection of the original shaft and pass those checks"
                ),
                "axis_and_grid_match": (
                    "the full-profile and interior fits must reproduce the same axis "
                    "and grids under the existing deterministic numerical conventions, "
                    "including the locked 1e-9 mm point tolerance; any discrepancy "
                    "withholds automatic certification"
                ),
                "record": (
                    "store the original terminal-margin flag and all supporting checks "
                    "so the decision can be recomputed; bind the record to the "
                    "specification fingerprint and CAD identity"
                ),
            },
            "numerical_status": "project conventions, not claimed sensor accuracy",
        },
        "engineering": {
            "plane_hit": (
                "a vertex on the plane is an intersection; a triangle coplanar with the "
                "plane contributes its three edges; a single isolated hit is ignored"
            ),
            "point_merge_atol_mm": 1e-9,
            "on_plane_atol_mm": 1e-12,
            "extent_atol_mm": 1e-9,
            "degenerate_section": "fewer than two unique points or both transverse extents at most 1e-9 mm",
            "closed_contour": (
                "chain segments by endpoint proximity; reject open chains, fewer than 8 "
                "vertices, nonpositive perimeter or area at most 1e-12 mm^2"
            ),
            "circle_initialization": "Kasa algebraic fit followed by 12 Gauss-Newton radial steps",
            "median": "numpy.median; an even count averages the two central values",
            "unusable_plane_breaks_run": True,
            "surface_rng": "numpy.random.Generator(numpy.random.PCG64(seed))",
            "surface_sample": "area-uniform triangle sampling with the folded-square barycentric map",
            "symmetric_surface_distance": (
                "median of the concatenated forward and backward point-to-triangle distances"
            ),
            "axis_tie_atol_mm": SURFACE_TIE_ATOL_MM,
            "plausible_runner_up_mm": SURFACE_PLAUSIBLE_SEPARATION_MM,
            "eye_bolt_surface_median_review_mm": EYE_BOLT_SURFACE_MEDIAN_REVIEW_MM,
            "gear_angles_deg": [30.0 * k for k in range(1, 12)],
            "pruning": (
                "optional exact angular-block pruning lower-bounds a candidate by the "
                "representative displacement minus the maximum point motion, clamped at "
                "zero, with a 1e-9 mm floating-point margin; prune only when the bound "
                "cannot improve the incumbent"
            ),
            "hull_shortcut": (
                "a convex-hull shortcut may be used only after matching the full mesh on "
                "a sample; the full-vertex calculation remains the reference"
            ),
        },
        "axis_validation": {
            "sample_count": SURFACE_SAMPLE_COUNT,
            "primary_seed": SURFACE_SAMPLE_SEED,
            "check_seed": SURFACE_CHECK_SEED,
            "surface_check": (
                "deterministic area-uniform samples and bidirectional point-to-triangle "
                "distances; reuse the same points across candidate axes"
            ),
            "requirement": (
                "verify the axis line and its offset against the recorded CAD version "
                "before labels are frozen; a frozen procedure is distinct from a "
                "certified geometry instance"
            ),
            "legacy_development_sample": SAMPLE_COUNT,
        },
        "gear_sensitivity": {
            "label": GEAR_SENSITIVITY_LABEL,
            "order": 12,
            "primary_symmetry": "identity for all primary labels and training",
            "use": "separate fixed-score ranking diagnostic on Gear only",
            "axis_rule": (
                "compare local X, Y and Z lines with measured offsets; score the eleven "
                "nonidentity multiples of 30 degrees; minimize the median over angles of "
                "the symmetric median surface distance"
            ),
            "review": "require geometry review on a tie, unstable axis or multiple plausible axes",
            "interpretation": (
                "intentionally approximate Gear symmetry sensitivity; never evidence of "
                "exact C12 symmetry; preserve the known asymmetric feature"
            ),
        },
        "geometry_certification": {
            "schema": "geometry_instance_certification",
            "binds": [
                "CAD hashes",
                "units",
                "measurement parameters",
                "axis transforms",
                "grid sizes",
                "specification fingerprint",
            ],
            "synthetic_evidence": "may exercise the evaluator and cannot authorize an outer run",
        },
    }


def _labels() -> dict[str, object]:
    return {
        "displacement": "min over annotations and symmetries of the max corresponding-vertex distance",
        "vertices": "all merged CAD vertices; a convex-hull shortcut is allowed only after matching the full mesh on a sample",
        "match_tie_atol_mm": 1e-9,
        "annotations": "all annotated placements",
        "inclusive": True,
        "primary": PRIMARY_LABEL,
        "tolerances": [
            {"name": t.name, "kind": t.kind, "value": t.value} for t in TOLERANCES
        ],
        "sensitivities": list(SENSITIVITY_LABELS),
        "sensitivity_use": "fixed scores and winners; ranking diagnostics only, without calibration claims",
    }


def _ledger() -> dict[str, object]:
    return {
        "view_key": "category|scene|sensor|generator|view",
        "candidate_key": "view_key|zero_based_source_index",
        "view_inventory": "every view listed in each scene list.txt",
        "physical_scene": "category|scene; discovered shared arrangements form one group",
        "duplicate_proposals": "retained; exact duplicate float64 transforms within a view are counted",
        "expected_exclusions": {
            "invalid_camera": "view excluded and recorded in the exclusion ledger",
            "invalid_proposal": (
                "row retained with reasons and undefined scores; excluded from ranking, "
                "fitting, candidate weights and availability"
            ),
        },
        "unexpected_failures": [
            "missing, empty, corrupt or unreadable input",
            "inventory counts that differ from the recorded census",
            "duplicate or missing keys",
            "invalid or empty annotation table",
            "non-numeric pose ordering",
            "missing evidence map for a valid on-image proposal",
            "a category or scene without admitted views",
        ],
        "failure_behavior": "stop the run until reconciled; failures never shrink the cohort silently",
        "off_image": {
            "score": OFF_IMAGE_SCORE,
            "candidate_evaluation": True,
            "availability": True,
            "handoff_eligible": False,
            "fitting_eligible": False,
        },
        "zero_valid_returns": "support 0; agreement_given_valid undefined and ineligible for that ranking only",
        "empty_views": "retained in every view denominator",
        "all_ineligible_views": "retained in every view denominator and counted separately",
        "availability": ["all valid proposals", "eligible proposals"],
    }


def _models() -> dict[str, object]:
    return {
        "probability_methods": list(PROBABILITY_METHODS),
        "decision_methods": list(DECISION_METHODS),
        "exploratory_ranking": {
            EXPLORATORY_METHOD: "agreement / valid returns; ranking only and uncalibrated"
        },
        "feature_contract": _jsonable(FEATURE_CONTRACT),
        "baselines": _jsonable(MODEL_SETTINGS),
        "baseline_details": {
            "constant_weights": "hierarchical source weights",
            "geometric_support_weights": "hierarchical source weights",
            "geometric_support_y_range": [0.0, 1.0],
            "geometric_support_clipping": "target support clipped to the fitted source range",
            "fraction_logistic_objective": (
                "mean(pointwise HalfBinomialLoss) + (alpha / sum(sample_weight)) * 0.5 * "
                "||coefficients||_2^2 with an unpenalized intercept"
            ),
            "fraction_logistic_convergence": "non-convergence or reaching max_iter is a failure",
        },
        "spatial": {
            "preprocessing": _jsonable(PREPROCESSING_CONTRACT),
            "preprocessing_fingerprint": preprocessing_fingerprint(),
            "pooling_check": {"atol": 1e-5, "rtol": 1e-5},
            "cache_schema": SPATIAL_CACHE_SCHEMA,
            "architecture": _jsonable(MODEL_CONTRACT),
            "trainable_parameters": SPATIAL_PARAMETERS,
            "parameter_limit": MAX_TRAINABLE_PARAMETERS,
            "optimizer": {
                "name": "AdamW",
                "lr": LEARNING_RATE,
                "betas": list(ADAM_BETAS),
                "eps": ADAM_EPS,
                "weight_decay": WEIGHT_DECAY,
                "amsgrad": False,
            },
            "fitting": {
                "seeds": list(SEEDS),
                "batch_size": BATCH_SIZE,
                "epochs": N_EPOCHS,
                "scheduler": None,
                "early_stopping": None,
                "oversampling": False,
                "weight_normalization": "hierarchical source weights rescaled to global mean one",
                "batch_loss": "mean of weight times per-example BCE; not renormalized by the batch weight sum",
                "pair_initialization": "clone the same initial parameter state within each S/U pair",
                "pair_order": "the same independently generated epoch permutations of source keys",
                "precision": "float32",
                "from_scratch": True,
            },
            "randomness": {
                "initialization": "torch.manual_seed(seed) followed by default PyTorch layer initialization",
                "epoch_order": "random.Random(seed).shuffle of lexicographically sorted source keys, once per epoch",
                "inference_order": "lexicographically sorted target keys in batches of 128",
            },
            "execution": {"device": "cpu", "torch_threads": 1, "deterministic_algorithms": True},
            "ensemble": "arithmetic mean of the three per-seed sigmoid probabilities",
            "seed_selection": False,
            "added_calibration": None,
        },
        "model_selection": None,
        "hyperparameter_search": None,
    }


def _evaluation() -> dict[str, object]:
    return {
        "primary": {
            "metric": "weighted candidate Brier",
            "contrast": "geometric_support_minus_signed",
            "aggregate": "equal-category mean over the five transfer targets",
        },
        "secondary_contrasts": ["unsigned_minus_signed", "fraction_logistic_minus_signed"],
        "operational": {
            "coverage_target": COVERAGE_TARGET,
            "contrast": "geometric_support_minus_signed",
            "context": ["fraction_logistic", "unsigned"],
            "units": "percentage points",
            "boundary": "proportional inclusion of the boundary score group",
            "coverage_tolerance": 1e-15,
            "unsupported": "risk is null when the target coverage is unattainable; no extrapolation",
            "aggregate": "equal-category mean only when all five targets are supported",
        },
        "decisions": {
            "ranking": {
                "geometric_support": "raw_support",
                "fraction_logistic": "probability",
                "signed": "probability",
                "unsigned": "probability",
            },
            "threshold_score": "probability for every method",
            "tie_break": {
                "seed": TIE_BREAK_SEED,
                "algorithm": (
                    "sort eligible candidate keys lexicographically, shuffle with "
                    "random.Random(seed), rank by descending score then shuffled position"
                ),
            },
            "policies": ["always_forward", "probability_threshold"],
            "probability_threshold": PROBABILITY_THRESHOLD,
        },
        "reliability_bin_edges": list(PROBABILITY_BIN_EDGES),
        "winner_reliability": "view weights of views with a winner, normalized within each bin",
        "curves": {
            "risk_coverage_points": CURVE_POINTS,
            "precision_recall": "weighted candidate precision-recall with tied scores grouped",
        },
        "candidate_diagnostics": {
            "top_fraction": CANDIDATE_TOP_FRACTION,
            "false_accepts_per_1000_proposals_threshold": PROBABILITY_THRESHOLD,
            "views_with_surviving_correct_candidate_threshold": PROBABILITY_THRESHOLD,
        },
        "high_support_slice": {
            "rule": "geometric_support winner raw support >= cutoff; same views for every method",
            "cutoff": HIGH_SUPPORT_CUTOFF,
            "interpretation": "exploratory ranking slice",
        },
        "diagnostic_bins": {
            "source": "rounded quartiles of development evidence fractions with equal category mass",
            "edges": DIAGNOSTIC_BINS,
            "closure": "left-closed bins; the last bin includes 1.0",
            "annotation_visibility": {
                "edges": list(PROBABILITY_BIN_EDGES),
                "subject": "matched annotation of each candidate",
                "use": "error analysis only",
            },
        },
        "reporting": [
            "raw counts and weighted rates",
            "four outcomes with incorrect handoffs split by availability",
            "correct handoffs per 1,000 views",
            "tie frequencies",
            "empty and all-ineligible views",
            "per-seed diagnostics",
            "paired corrections and regressions with S as the challenger",
        ],
        "resources": [
            "hardware and software",
            "stage wall time",
            "peak memory",
            "storage",
            "inference latency per view",
        ],
        "separation": "transfer results are reported apart from development results",
    }


def _uncertainty() -> dict[str, object]:
    return {
        "method": "paired scene bootstrap with fixed predictions",
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "rng": "numpy.random.Generator(numpy.random.PCG64(seed))",
        "draw_order": "for each replicate, draw for each target in fold order",
        "sampling": "draw as many physical scenes as observed, with replacement, within each target",
        "weights": "each draw receives equal scene mass; multiplicity is preserved",
        "coverage_boundary": "recomputed for each method in each replicate",
        "interval": {"kind": "percentile", "level": BOOTSTRAP_LEVEL, "quantile_method": "linear"},
        "unsupported": "count unsupported replicates and report the paired supported denominator",
        "leave_one_target_out": "range of the mean after omitting each target",
        "interpretation": "conditional on the fitted models and the observed part types",
    }


def _parity_exception() -> dict[str, object]:
    """Word the single exception to the reserved integrity rule."""

    n_scenes = len(TRANSFER_TARGETS) * len(PILOT_SCENES)
    return {
        "applies_to": "geometry.renderer.reserved_parity only; the rule holds everywhere else",
        "allows": "exact comparison of the two renderers on the predeclared sample",
        "planned_scenes": n_scenes,
        "max_checks_per_scene": MAX_CHECKS_PER_SCENE,
        "max_checks": n_scenes * MAX_CHECKS_PER_SCENE,
        "renderer_choice": (
            "fixed from synthetic and development evidence before any reserved check"
        ),
        "authorization": "a separately authorized run under this version once it is frozen",
        "decided_by": ["equality", "coverage"],
        "excludes": [
            "labels",
            "timing",
            "tuning",
            "alternative selection",
            "performance summaries",
        ],
        "failure": "stops before publishing features or fitting; no change of renderer",
        "later_changes": (
            "explicit review and disclosure under execution.post_freeze_corrections"
        ),
    }


def _structural_evidence() -> dict[str, object]:
    """State when structural checks measured under the preceding version may be reused."""

    return {
        "source": {
            "version": REFERENCE_RENDERER_VERSION,
            "specification_fingerprint": REFERENCE_RENDERER_FINGERPRINT,
        },
        "reusable_conditions": list(REUSABLE_STRUCTURAL_CHECKS),
        "requires": (
            "a separate compatibility record for this version that verifies the content and "
            "coverage of the original evidence and shows, per condition, that its code, settings "
            "and criteria are unchanged"
        ),
        "original_identity": (
            "original evidence is never edited or renamed and keeps the specification, lock, run "
            "and geometry record it was measured under"
        ),
        "before_use": (
            "the current inputs are compared with the original archive, CAD and calibration "
            "identities, including every extracted file; development and calibration files must "
            "be strictly older than the original run manifest, while only the five reserved "
            "categories of the reviewed historical run may use the reviewed first-read limit of "
            "1798500492820703775 ns, applied strictly to both modification and change times; "
            "evidence of any other run keeps the manifest limit for every file"
        ),
        "separate_requirement": "additional scene folders are checked apart from the inventory",
        "never_inherited": [
            "isolated_reconstruction",
            "bounded_memory_cache",
            "geometry.renderer.reserved_parity",
        ],
        "unverified": "blocks transfer; an earlier pass flag is not evidence for this version",
    }


def _execution() -> dict[str, object]:
    return {
        "stages": ["preflight", "reconstruction", "fitting_and_scoring", "sealing", "evaluation"],
        "training_labels": "only the six training categories of the fold",
        "target_label_isolation": "target labels are unavailable to preprocessing, fitting, prediction and decisions",
        "sealing": "all five folds seal predictions, winners and executable decisions before any outcome is computed",
        "integrity_checks": {
            "rule": "keys, shapes, finiteness, ranges and hashes only",
            "exception": _parity_exception(),
        },
        "structural_evidence": _structural_evidence(),
        "restart": "reuse a completed fold or seed only when specification, input and output fingerprints match",
        "mismatch": "fail without overwriting",
        "incomplete_output": "discard and recompute the incomplete unit",
        "failure": "stop; no fold is dropped or replaced",
        "post_freeze_corrections": (
            "disclose the defect, the affected results and the original fingerprint; "
            "issue a new specification version and keep the original outputs"
        ),
        "prohibited": [
            "pooled development-only model",
            "target normalization",
            "cross-fold warm starts",
            "calibration on the held-out category",
            "adaptation following outer results",
        ],
    }


def _unresolved() -> list[dict[str, str]]:
    return []


def _preflight() -> list[dict[str, str]]:
    return [
        {"condition": "source_identity", "detail": "Record archive identities and CAD member names and hashes for the transfer targets."},
        {"condition": "inventory_reconciliation", "detail": "Match listed views, proposals and empty lists to the recorded census."},
        {"condition": "axis_measurement", "detail": "Measure and record the axis lines and offsets for Eye bolt, Chrome screw and the Gear sensitivity."},
        {"condition": "screw_sampling", "detail": "Record the fitted shaft axis, maximum radius and resulting angular sample count."},
        {"condition": "frame_alignment", "detail": "Pass the object-to-world alignment check for every scene."},
        {"condition": "shared_arrangements", "detail": "Check for shared physical arrangements across categories."},
        {"condition": "visibility_encoding", "detail": "Confirm that annotation visibility is a fraction in [0, 1] before using the visibility bins."},
        {"condition": "isolated_reconstruction", "detail": "Store labels apart from model inputs and emit no outcome summaries during reconstruction."},
        {"condition": "bounded_memory_cache", "detail": "Provide one read-only signed cache by full key with bounded-memory batch loading."},
    ]


def build_specification() -> dict[str, object]:
    """Return the specification implied by the installed implementation."""

    unresolved = _unresolved()
    return _jsonable(
        {
            "schema": SCHEMA,
            "version": VERSION,
            "status": "draft" if unresolved else "frozen",
            "purpose": "fixed comparison of pose verifiers on held-out part categories",
            "data": {
                "dataset": "ROBI",
                "sensor": PILOT_SENSOR,
                "generator": PILOT_GENERATOR,
                "scenes": list(PILOT_SCENES),
                "cad_archive_sha256": "7b7c2e7ba736de9957db1ad94481b0cf0b631ceb391e5570bbd798f017886d12",
                "camera_calibration": {
                    "toolkit_revision": "228e67cda9aa49aca3ea03d293948ccad1b06d57",
                    "file": "cam/Ensenso_DEPTH.yml",
                    "sha256": "77e0ff22b95afece583fec3f03471abae14629291bd3f3af5bef20bc5cc95a78",
                },
                "categories": _categories(),
                "prior_exposure": (
                    "An earlier audit examined file coverage, transforms and proximity of "
                    "candidate origins to annotations across all categories."
                ),
            },
            "folds": {
                "plan": fold_plan(),
                "training": "from scratch on the other six categories",
                "disjointness": "category and physical scene within each fold",
                "overlap": "training sets overlap across folds",
            },
            "geometry": _geometry(),
            "symmetry": _symmetry(),
            "labels": _labels(),
            "ledger": _ledger(),
            "weighting": {
                "candidate": "equal category, then scene, then contributing view, then candidate",
                "view": "equal category, then scene, then every admitted view",
                "fitting": "fitting-eligible candidates of the training categories",
                "evaluation": "all valid candidates of the target, including off-image proposals",
                "fold_local": "every normalization and learned transformation uses only the fold's training categories",
            },
            "models": _models(),
            "evaluation": _evaluation(),
            "uncertainty": _uncertainty(),
            "execution": _execution(),
            "preflight_conditions": _preflight(),
            "unresolved_choices": unresolved,
        }
    )


def _differences(expected: object, actual: object, path: str = "") -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        found = []
        for key in sorted(set(expected) | set(actual)):
            child = f"{path}.{key}" if path else str(key)
            if key not in expected:
                found.append(f"unexpected setting {child}")
            elif key not in actual:
                found.append(f"missing setting {child}")
            else:
                found.extend(_differences(expected[key], actual[key], child))
        return found
    if canonical_json(expected) != canonical_json(actual):
        return [f"setting {path} differs from the locked specification"]
    return []


def validate_specification(specification: Mapping[str, object]) -> dict[str, object]:
    """Validate a specification against the installed implementation."""

    if not isinstance(specification, Mapping):
        raise ValueError("specification must be a JSON object")
    if specification.get("schema") != SCHEMA or specification.get("version") != VERSION:
        raise ValueError(f"unsupported specification; expected {SCHEMA} version {VERSION}")
    problems = _differences(build_specification(), _jsonable(specification))
    if problems:
        raise ValueError("invalid transfer specification: " + "; ".join(problems[:10]))
    return copy.deepcopy(dict(specification))


def load_specification(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"specification is not valid JSON: {path}") from exc
    return validate_specification(payload)


def packaged_specification() -> dict[str, object]:
    text = resources.files("pose_verification.protocol").joinpath(SPECIFICATION_FILE).read_text(
        encoding="utf-8"
    )
    return validate_specification(json.loads(text))


def _historical_specification(file: str, version: int, expected: str, label: str) -> dict[str, object]:
    text = resources.files("pose_verification.protocol").joinpath(file).read_text(encoding="utf-8")
    payload = json.loads(text)
    if fingerprint(payload) != expected:
        raise ValueError(f"historical {label} specification fingerprint mismatch")
    if payload.get("schema") != SCHEMA or payload.get("version") != version:
        raise ValueError(f"historical {label} specification identity mismatch")
    return payload


def packaged_draft_specification() -> dict[str, object]:
    return _historical_specification(
        DRAFT_SPECIFICATION_FILE, DRAFT_VERSION, DRAFT_FINGERPRINT, "draft"
    )


def packaged_previous_specification() -> dict[str, object]:
    return _historical_frozen(
        PREVIOUS_SPECIFICATION_FILE, PREVIOUS_VERSION, PREVIOUS_FINGERPRINT, "previous"
    )


def packaged_reference_renderer_specification() -> dict[str, object]:
    """Return the frozen version whose isolated renderer is the Python reference."""

    return _historical_frozen(
        REFERENCE_RENDERER_SPECIFICATION_FILE,
        REFERENCE_RENDERER_VERSION,
        REFERENCE_RENDERER_FINGERPRINT,
        "reference renderer",
    )


def packaged_preceding_specification() -> dict[str, object]:
    """Return the preserved version 4 specification."""

    return _historical_frozen(
        PRECEDING_SPECIFICATION_FILE,
        PRECEDING_VERSION,
        PRECEDING_FINGERPRINT,
        "preceding",
    )


def packaged_corrected_specification() -> dict[str, object]:
    """Return the preserved version 5 specification."""

    return _historical_frozen(
        CORRECTED_SPECIFICATION_FILE,
        CORRECTED_VERSION,
        CORRECTED_FINGERPRINT,
        "corrected",
    )


def _historical_frozen(file: str, version: int, expected: str, label: str) -> dict[str, object]:
    payload = _historical_specification(file, version, expected, label)
    if payload.get("status") != "frozen" or payload.get("unresolved_choices"):
        raise ValueError(f"historical {label} specification is not frozen")
    return payload


def lookup(specification: Mapping[str, object], dotted: str) -> object:
    node: object = specification
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise ValueError(f"unknown setting {dotted}")
        node = node[part]
    return node


def bind_settings(
    specification: Mapping[str, object],
    overrides: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return effective settings and refuse any override that contradicts the specification."""

    validated = validate_specification(specification)
    for dotted, value in (overrides or {}).items():
        locked = lookup(validated, dotted)
        if canonical_json(_jsonable(value)) != canonical_json(locked):
            raise ValueError(f"override {dotted} contradicts the locked specification")
    return validated


def require_frozen(specification: Mapping[str, object]) -> None:
    if isinstance(specification, Mapping) and specification.get("version") == DRAFT_VERSION:
        draft = packaged_draft_specification()
        if fingerprint(specification) != fingerprint(draft):
            raise ValueError("historical draft specification fingerprint mismatch")
        names = ", ".join(item["choice"] for item in draft["unresolved_choices"])
        raise ValueError(f"transfer specification is a draft with unresolved choices: {names}")
    for version, load, label in (
        (PREVIOUS_VERSION, packaged_previous_specification, "previous"),
        (
            REFERENCE_RENDERER_VERSION,
            packaged_reference_renderer_specification,
            "reference renderer",
        ),
        (PRECEDING_VERSION, packaged_preceding_specification, "preceding"),
        (CORRECTED_VERSION, packaged_corrected_specification, "corrected"),
    ):
        if isinstance(specification, Mapping) and specification.get("version") == version:
            if fingerprint(specification) != fingerprint(load()):
                raise ValueError(f"historical {label} specification fingerprint mismatch")
            raise ValueError(f"historical {label} specification is not the active frozen procedure")
    validated = validate_specification(specification)
    if validated["status"] != "frozen" or validated["unresolved_choices"]:
        names = ", ".join(item["choice"] for item in validated["unresolved_choices"])
        raise ValueError(f"transfer specification is a draft with unresolved choices: {names}")
