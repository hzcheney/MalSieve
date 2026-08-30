#!/usr/bin/env python3
"""Protocol-explicit longitudinal graph evaluation harness.

The runner keeps training-only compaction and deployment-time compaction in
separate immutable run directories and writes per-application scores for every
test year. It supports the full graph, deterministic random and degree
controls, canonical MalSieve, its count-normalized and direct-objective
variants, and encoder-decoupled selector training.

Example::

    python run_temporal_eval.py --data-dir DATA --metadata-csv METADATA \
        --data-validation-manifest VALIDATION \
        --methods full malsieve --protocols deployment_compaction \
        --classifier GCN --pooling mean --seeds 42 123 456 789
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import sklearn
import torch
import torch.nn.functional as F
import torch_geometric
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch_geometric.loader import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from classifiers import (  # noqa: E402
    compute_class_weights,
    create_classifier,
    train_classifier,
)
from core.losses.ib_loss import IBLoss  # noqa: E402
from core.pruners.gib_pruner import GIBPruner  # noqa: E402
from data_loader import HiGraphNPZDataset  # noqa: E402
from core.reduction import (  # noqa: E402
    degree_reduce_graphs,
    random_reduce_graphs,
    topk_reduce_graphs,
)
from runners.selector_training import (  # noqa: E402
    MalSieveSelector,
    MODE_DECISION,
    DecisionObjective,
    MODE_FROZEN_SSL,
    MODE_JOINT,
    pretrain_encoder_graph_autoencoder,
    train_selector,
)
from evaluation_contract import (  # noqa: E402
    EXPECTED_RELEASED_GRAPH_COUNT,
    DEFAULT_STUDY_END_YEAR,
    PROTOCOLS,
    PROTOCOL_TRAIN_ONLY,
    build_run_id,
    config_hash,
    file_sha256,
    git_commit,
    git_tracked_clean,
    parse_years,
    protocol_graph_views,
    normalize_retentions,
    uses_reduced_test,
    validate_dataset_manifest,
    validate_dataset_inventory,
    validate_complete_study_window,
    write_manifest,
    write_json_atomic,
    write_jsonl_gzip_atomic,
    write_score_rows,
)


logger = logging.getLogger("temporal")
OPERATING_FPR = 0.01

METHODS = (
    "full",
    "random",
    "degree_high",
    "degree_low",
    "malsieve_count",
    "malsieve_decoupled",
    "malsieve_direct",
    "malsieve_direct_no_budget",
    "malsieve_direct_no_margin",
    "malsieve",
)
# Learned selectors.  malsieve_count / malsieve_decoupled train the selector on the score
# objective (class-weighted cross-entropy + IB keep term).  malsieve_direct trains
# the same architecture, node budget, data and schedule on the decision-aware
# objective (low-FPR tail + near-threshold margin + benign budget, cross-fitted
# threshold); malsieve_direct_no_budget drops the budget term and
# malsieve_direct_no_margin drops the
# margin term so the objective ablation is a matched single-factor change.
LEARNED_METHODS = frozenset({
    "malsieve_count", "malsieve_decoupled", "malsieve_direct",
    "malsieve_direct_no_budget", "malsieve_direct_no_margin",
    "malsieve",
})
DECISION_METHODS = frozenset({
    "malsieve_direct",
    "malsieve_direct_no_budget",
    "malsieve_direct_no_margin",
})
# Selector readout during selector training.  ``count``: masked sum divided
# by the node count (the original MalSieve-J/-D head, whose mask mass scales
# the pooled vector); ``mass``: divided by the mask mass, so the mask can only
# choose which nodes contribute.  Decision methods use ``mass``; malsieve
# is the score objective with the ``mass`` head, the control that separates
# the head change from the objective change.
MASS_POOL_METHODS = DECISION_METHODS | {"malsieve"}


def _runtime_identity(device: str) -> dict[str, Any]:
    """Stable, anonymous software/hardware identity for timing provenance."""
    parsed = torch.device(device)
    identity: dict[str, Any] = {
        "device": str(parsed),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "scikit_learn_version": str(sklearn.__version__),
        "torch_version": str(torch.__version__),
        "torch_geometric_version": str(torch_geometric.__version__),
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
    }
    if parsed.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but unavailable: {device}")
        torch.cuda.init()
        properties = torch.cuda.get_device_properties(parsed)
        identity.update({
            "accelerator_name": properties.name,
            "accelerator_total_memory_bytes": int(properties.total_memory),
            "accelerator_capability": list(
                torch.cuda.get_device_capability(parsed)
            ),
        })
    else:
        identity["accelerator_name"] = parsed.type
    return identity


def selector_pool_for(method: str) -> str | None:
    if method not in LEARNED_METHODS:
        return None
    return "mass" if method in MASS_POOL_METHODS else "count"


def selector_mode_for(method: str) -> str | None:
    if method in {"malsieve_count", "malsieve"}:
        return MODE_JOINT
    if method == "malsieve_decoupled":
        return MODE_FROZEN_SSL
    if method in DECISION_METHODS:
        return MODE_DECISION
    return None


def decision_objective_for(
    method: str, args: argparse.Namespace
) -> DecisionObjective | None:
    if method not in DECISION_METHODS:
        return None
    return DecisionObjective(
        target_fpr=args.decision_target_fpr,
        lowfpr_weight=args.decision_lowfpr_weight,
        margin_weight=(
            0.0
            if method == "malsieve_direct_no_margin"
            else args.decision_margin_weight
        ),
        budget_weight=(
            0.0
            if method == "malsieve_direct_no_budget"
            else args.decision_budget_weight
        ),
        temperature=args.decision_temperature,
        margin_bandwidth=args.decision_margin_bandwidth,
        inner_folds=args.decision_inner_folds,
        scale_mode=args.decision_scale_mode,
        min_scale=args.decision_min_scale,
    )


def _digest_json(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _parse_year(year_month: str) -> int:
    return int(str(year_month).split("-", 1)[0])


def _build_or_load_temporal_split(
    metadata,
    available_hashes: Iterable[str],
    *,
    cache_dir: Path,
    seed: int,
    train_start: int,
    train_end: int,
    test_start: int,
    test_end: int,
) -> tuple[dict[str, Any], Path, dict[str, str]]:
    """Build the exact stratified source split and bind its cache to content."""
    available = sorted(str(hash_id) for hash_id in available_hashes)
    if len(available) != len(set(available)):
        raise RuntimeError("Available graph hashes contain duplicates")

    rows = {}
    for row in metadata.to_dict("records"):
        hash_id = str(row["hash"]).strip().lower()
        rows[hash_id] = {
            "label": int(row["binary_label"]),
            "year_month": str(row["year_month"]),
        }
    missing = [hash_id for hash_id in available if hash_id not in rows]
    if missing:
        raise RuntimeError(
            f"Metadata is missing {len(missing)} released graphs: {missing[:5]}"
        )

    parameters = {
        "seed": int(seed),
        "validation_fraction": 0.1,
        "train_start": int(train_start),
        "train_end": int(train_end),
        "test_start": int(test_start),
        "test_end": int(test_end),
    }
    metadata_rows = [
        {"hash": hash_id, **rows[hash_id]} for hash_id in available
    ]
    identity = {
        "schema_version": 1,
        "split_type": "stratified_temporal",
        "parameters": parameters,
        "available_count": len(available),
        "available_hash_sha256": _digest_json(available),
        "metadata_sha256": _digest_json(metadata_rows),
    }
    cache_key = (
        f"temporal_s{seed}_a{identity['available_hash_sha256'][:16]}"
        f"_m{identity['metadata_sha256'][:16]}"
        f"_tr{train_start}-{train_end}_te{test_start}-{test_end}"
    )
    cache_path = cache_dir / f"{cache_key}.json"

    def validate(split: dict[str, Any]) -> None:
        for key, expected in identity.items():
            if split.get(key) != expected:
                raise RuntimeError(f"Cached split identity mismatch for {key}")
        train = split.get("train", [])
        validation = split.get("validation", [])
        test = split.get("test", [])
        if any(len(values) != len(set(values)) for values in (train, validation, test)):
            raise RuntimeError("Cached split contains duplicate hashes")
        train_set, validation_set, test_set = set(train), set(validation), set(test)
        if train_set & validation_set or train_set & test_set or validation_set & test_set:
            raise RuntimeError("Cached train/validation/test hashes overlap")
        expected_source = {
            hash_id
            for hash_id in available
            if train_start <= _parse_year(rows[hash_id]["year_month"]) <= train_end
        }
        expected_test = {
            hash_id
            for hash_id in available
            if test_start <= _parse_year(rows[hash_id]["year_month"]) <= test_end
        }
        if train_set | validation_set != expected_source:
            raise RuntimeError("Cached source split has incomplete coverage")
        if test_set != expected_test:
            raise RuntimeError("Cached test split has incomplete coverage")

    if cache_path.is_file():
        split = json.loads(cache_path.read_text())
        validate(split)
        return split, cache_path, {
            hash_id: rows[hash_id]["year_month"] for hash_id in available
        }

    source_groups: dict[int, list[str]] = {}
    test_hashes = []
    for hash_id in available:
        year = _parse_year(rows[hash_id]["year_month"])
        if train_start <= year <= train_end:
            source_groups.setdefault(rows[hash_id]["label"], []).append(hash_id)
        elif test_start <= year <= test_end:
            test_hashes.append(hash_id)

    rng = np.random.RandomState(seed)
    train_hashes: list[str] = []
    validation_hashes: list[str] = []
    for label in sorted(source_groups):
        hashes = source_groups[label]
        order = rng.permutation(len(hashes)).tolist()
        shuffled = [hashes[index] for index in order]
        validation_count = max(1, int(len(shuffled) * 0.1))
        validation_hashes.extend(shuffled[:validation_count])
        train_hashes.extend(shuffled[validation_count:])
    rng.shuffle(train_hashes)
    rng.shuffle(validation_hashes)
    rng.shuffle(test_hashes)

    split = {
        **identity,
        "train": train_hashes,
        "validation": validation_hashes,
        "test": test_hashes,
    }
    validate(split)
    write_json_atomic(cache_path, split)
    return split, cache_path, {
        hash_id: rows[hash_id]["year_month"] for hash_id in available
    }


def _threshold_at_fpr(
    labels: list[int], scores: list[float], target_fpr: float
) -> float:
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError(f"target_fpr must be in [0, 1], got {target_fpr}")
    if set(int(label) for label in labels) != {0, 1}:
        raise ValueError("Threshold calibration requires both binary classes")
    fpr, tpr, thresholds = roc_curve(labels, scores)
    valid = np.flatnonzero(fpr <= target_fpr)
    if valid.size == 0:
        return 1.0
    best_tpr = tpr[valid].max()
    candidates = valid[tpr[valid] == best_tpr]
    threshold = float(np.max(thresholds[candidates]))
    return min(max(threshold, 0.0), 1.0) if np.isfinite(threshold) else 1.0


def _expected_calibration_error(
    labels: np.ndarray, scores: np.ndarray, bins: int = 15
) -> float:
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        lower, upper = boundaries[index], boundaries[index + 1]
        mask = (scores >= lower) & (
            scores <= upper if index == bins - 1 else scores < upper
        )
        if np.any(mask):
            error += float(mask.mean()) * abs(
                float(labels[mask].mean()) - float(scores[mask].mean())
            )
    return error


def _tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    false_positive_rates, true_positive_rates, _ = roc_curve(labels, scores)
    valid = true_positive_rates[false_positive_rates <= target_fpr]
    return float(valid.max()) if valid.size else 0.0


def _binary_score_metrics(
    labels: list[int], scores: list[float], threshold: float
) -> dict[str, float | int]:
    label_array = np.asarray(labels, dtype=int)
    score_array = np.asarray(scores, dtype=float)
    if set(label_array.tolist()) != {0, 1}:
        raise ValueError("Binary score metrics require both classes")
    predictions = (score_array >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        label_array, predictions, labels=[0, 1]
    ).ravel()
    result: dict[str, float | int] = {
        "accuracy": float(accuracy_score(label_array, predictions)),
        "f1_macro": float(f1_score(label_array, predictions, average="macro", zero_division=0)),
        "f1_weighted": float(
            f1_score(label_array, predictions, average="weighted", zero_division=0)
        ),
        "precision": float(
            precision_score(label_array, predictions, average="macro", zero_division=0)
        ),
        "recall": float(recall_score(label_array, predictions, average="macro", zero_division=0)),
        "auc_roc": float(roc_auc_score(label_array, score_array)),
        "pr_auc": float(average_precision_score(label_array, score_array)),
        "brier": float(brier_score_loss(label_array, score_array)),
        "ece": _expected_calibration_error(label_array, score_array),
        "oracle_tpr_at_1pct_fpr": _tpr_at_fpr(
            label_array, score_array, 0.01
        ),
        "oracle_tpr_at_0_1pct_fpr": _tpr_at_fpr(
            label_array, score_array, 0.001
        ),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "tpr_at_score_threshold": float(tp / (tp + fn)) if tp + fn else 0.0,
        "fpr_at_score_threshold": float(fp / (fp + tn)) if fp + tn else 0.0,
        "fnr_at_score_threshold": float(fn / (fn + tp)) if fn + tp else 0.0,
        "false_alerts_at_score_threshold": int(fp),
        "score_threshold": float(threshold),
    }
    return result


def _batch_attribute(batch, name: str, count: int, default):
    value = getattr(batch, name, None)
    if value is None:
        return [default(index) if callable(default) else default for index in range(count)]
    if torch.is_tensor(value):
        flattened = value.detach().cpu().reshape(-1).tolist()
        if len(flattened) == count:
            return flattened
    if isinstance(value, (list, tuple)) and len(value) == count:
        return list(value)
    return [value for _ in range(count)]


@torch.no_grad()
def _evaluate_classifier_detailed(
    model,
    graphs,
    *,
    device: str,
    batch_size: int,
    score_threshold: float,
    num_workers: int,
) -> tuple[dict[str, float | int], list[dict[str, Any]]]:
    loader = DataLoader(
        graphs,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory="cuda" in device,
        persistent_workers=num_workers > 0,
    )
    model.eval()
    rows = []
    row_offset = 0
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.edge_index, batch.x, batch.batch)
        scores = F.softmax(logits, dim=-1)[:, 1]
        predictions = (scores >= score_threshold).to(torch.long)
        graph_count = int(batch.ptr.numel() - 1)
        current_nodes = (batch.ptr[1:] - batch.ptr[:-1]).detach().cpu().tolist()
        if batch.edge_index.numel():
            edge_graph = batch.batch[batch.edge_index[0]]
            current_edges = torch.bincount(
                edge_graph, minlength=graph_count
            ).detach().cpu().tolist()
        else:
            current_edges = [0] * graph_count
        hashes = _batch_attribute(
            batch, "hash", graph_count, lambda index: f"row-{row_offset + index}"
        )
        year_months = _batch_attribute(batch, "year_month", graph_count, "unknown")
        families = _batch_attribute(batch, "family", graph_count, "unknown")
        full_nodes = _batch_attribute(batch, "full_num_nodes", graph_count, None)
        full_edges = _batch_attribute(batch, "full_num_edges", graph_count, None)
        full_bytes = _batch_attribute(batch, "full_tensor_bytes", graph_count, None)
        source_bytes = _batch_attribute(
            batch, "source_npz_bytes_full", graph_count, None
        )
        labels = batch.y.detach().cpu().reshape(-1).tolist()
        score_values = scores.detach().cpu().tolist()
        prediction_values = predictions.detach().cpu().tolist()
        feature_dim = int(batch.x.shape[1]) if batch.x.ndim == 2 else 0
        for index in range(graph_count):
            nodes = int(current_nodes[index])
            edges = int(current_edges[index])
            tensor_bytes = (
                nodes * feature_dim * int(batch.x.element_size())
                + edges * 2 * int(batch.edge_index.element_size())
            )
            rows.append({
                "app_hash": str(hashes[index]),
                "year_month": str(year_months[index]),
                "family": str(families[index]),
                "label": int(labels[index]),
                "score": float(score_values[index]),
                "prediction": int(prediction_values[index]),
                "nodes_full": nodes if full_nodes[index] is None else int(full_nodes[index]),
                "edges_full": edges if full_edges[index] is None else int(full_edges[index]),
                "source_npz_bytes_full": (
                    tensor_bytes
                    if source_bytes[index] is None
                    else int(source_bytes[index])
                ),
                "tensor_bytes_full": (
                    tensor_bytes
                    if full_bytes[index] is None
                    else int(full_bytes[index])
                ),
                "nodes_reduced": nodes,
                "edges_reduced": edges,
                "tensor_bytes_reduced": tensor_bytes,
            })
        row_offset += graph_count
    metrics = _binary_score_metrics(
        [row["label"] for row in rows],
        [row["score"] for row in rows],
        score_threshold,
    )
    return metrics, rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Protocol-explicit longitudinal FCG evaluation"
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument(
        "--data-validation-manifest",
        required=True,
        help="Completed extraction and exact-coverage validation manifest",
    )
    parser.add_argument("--results-root", default="results_temporal")
    parser.add_argument(
        "--split-cache-dir",
        default=None,
        help="Shared immutable split-manifest directory; defaults under results root",
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, required=True)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, required=True)
    parser.add_argument(
        "--classifier", nargs="+", choices=("GCN", "GIN", "GAT"), default=["GCN"]
    )
    parser.add_argument("--pooling", nargs="+", choices=("mean", "sum"), default=["mean"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--train-start", type=int, default=2012)
    parser.add_argument("--train-end", type=int, default=2012)
    parser.add_argument(
        "--test-years", nargs="+", default=["2013-2021"],
        help=(
            "Complete chronological range after --train-end; years, comma "
            "lists, or inclusive ranges are accepted (for example 2013-2021)"
        ),
    )
    parser.add_argument(
        "--include-2022-sensitivity",
        action="store_true",
        help=(
            "Extend the complete chronological window through the small 2022 "
            "release slice; results remain sensitivity-only"
        ),
    )
    parser.add_argument("--retention", type=float, default=0.10)
    parser.add_argument(
        "--retentions",
        nargs="+",
        type=float,
        default=None,
        help="Optional retention sweep; selector training is shared across values",
    )
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--decision-target-fpr", type=float, default=0.01)
    parser.add_argument("--decision-lowfpr-weight", type=float, default=1.0)
    parser.add_argument("--decision-margin-weight", type=float, default=1.0)
    parser.add_argument("--decision-budget-weight", type=float, default=1.0)
    parser.add_argument("--decision-temperature", type=float, default=1.0)
    parser.add_argument("--decision-margin-bandwidth", type=float, default=1.0)
    parser.add_argument("--decision-inner-folds", type=int, default=2)
    parser.add_argument(
        "--decision-scale-mode", choices=("benign_std", "fixed"), default="benign_std",
        help="Express temperature/bandwidth in units of the held-out benign score spread",
    )
    parser.add_argument(
        "--decision-min-scale", type=float, default=1.0,
        help="Floor (logit units) on the benign score spread used as temperature scale",
    )
    parser.add_argument(
        "--selector-checkpoint-run-dir",
        action="append",
        default=[],
        metavar="METHOD=RUN_DIR",
        help=(
            "Load an exact selector from a completed run directory instead "
            "of retraining it. Repeat for multiple learned methods. The source "
            "manifest, method, architecture, seed, training window, checkpoint "
            "file, and tensor-state hash are all verified."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=0,
        help="Explicit graph-size cap; 0 keeps every graph (required for primary runs)",
    )
    parser.add_argument("--classifier-epochs", type=int, default=200)
    parser.add_argument("--pruner-epochs", type=int, default=100)
    parser.add_argument("--ssl-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--selector-batch-size", type=int, default=256)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume downstream outputs for full/random/degree methods; learned "
            "runs must be restarted from a separately verified selector checkpoint"
        ),
    )
    return parser.parse_args()


def _configure_logging(results_root: str, level: str) -> None:
    Path(results_root).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(Path(results_root) / "temporal.log", mode="a"),
        ],
    )


def _hashes_for_year(
    year_by_hash: dict[str, str], available: Iterable[str], year: int
) -> list[str]:
    return [
        hash_id
        for hash_id in available
        if _parse_year(year_by_hash[hash_id]) == year
    ]


def _initialized_cuda_device(device: str) -> torch.device | None:
    parsed = torch.device(device)
    if parsed.type != "cuda" or not torch.cuda.is_available():
        return None
    # PyTorch 2.9 raises ``Invalid device argument`` when memory-stat APIs are
    # called before the CUDA context exists, even for an otherwise valid index.
    torch.cuda.init()
    return parsed


def _sync_device(device: str) -> None:
    parsed = _initialized_cuda_device(device)
    if parsed is not None:
        torch.cuda.synchronize(parsed)


def _reset_cuda_peak(device: str) -> None:
    parsed = _initialized_cuda_device(device)
    if parsed is not None:
        torch.cuda.reset_peak_memory_stats(parsed)


def _cuda_peak(device: str, prefix: str) -> dict[str, float]:
    parsed = _initialized_cuda_device(device)
    if parsed is None:
        return {
            f"{prefix}_gpu_peak_allocated_mb": 0.0,
            f"{prefix}_gpu_peak_reserved_mb": 0.0,
        }
    divisor = 1024 * 1024
    return {
        f"{prefix}_gpu_peak_allocated_mb": float(
            torch.cuda.max_memory_allocated(parsed) / divisor
        ),
        f"{prefix}_gpu_peak_reserved_mb": float(
            torch.cuda.max_memory_reserved(parsed) / divisor
        ),
    }


def _process_peak_rss_mb() -> float:
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return peak / divisor


def _model_state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _save_torch_state_atomic(path: Path, state: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _artifact_record(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Required run artifact is missing: {path}")
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def _verify_artifact_record(
    path: Path, record: Any, *, label: str
) -> None:
    if not isinstance(record, dict):
        raise RuntimeError(f"Artifact manifest lacks {label} metadata")
    expected = _artifact_record(path)
    mismatches = {
        key: {"expected": expected[key], "observed": record.get(key)}
        for key in ("file", "bytes", "sha256")
        if record.get(key) != expected[key]
    }
    if mismatches:
        raise RuntimeError(f"Artifact mismatch for {label}: {mismatches}")


def _verify_output_records(run_dir: Path, outputs: Any) -> None:
    """Verify every artifact record in a running or completed manifest."""
    if not isinstance(outputs, dict):
        raise RuntimeError("Run manifest outputs must be a mapping")

    def visit(value: Any, label: str) -> None:
        if value is None:
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{label}[{index}]")
            return
        if not isinstance(value, dict):
            raise RuntimeError(f"Invalid artifact metadata at {label}")
        artifact_fields = {"file", "bytes", "sha256"}
        if artifact_fields.issubset(value):
            file_name = value["file"]
            if not isinstance(file_name, str) or Path(file_name).name != file_name:
                raise RuntimeError(f"Unsafe artifact filename at {label}: {file_name}")
            _verify_artifact_record(
                run_dir / file_name, value, label=label
            )
            return
        for key, item in value.items():
            visit(item, f"{label}.{key}")

    for key, value in outputs.items():
        visit(value, str(key))


def _parse_selector_checkpoint_specs(values: Iterable[str]) -> dict[str, Path]:
    checkpoints: dict[str, Path] = {}
    for raw_value in values:
        if "=" not in raw_value:
            raise ValueError(
                "Selector checkpoint must use METHOD=RUN_DIR syntax: "
                f"{raw_value}"
            )
        method, raw_path = raw_value.split("=", 1)
        method = method.strip().lower()
        if method not in LEARNED_METHODS:
            raise ValueError(f"Selector checkpoint method is not learned: {method}")
        if method in checkpoints:
            raise ValueError(f"Duplicate selector checkpoint for {method}")
        if not raw_path.strip():
            raise ValueError(f"Empty selector checkpoint path for {method}")
        checkpoints[method] = Path(raw_path).expanduser().resolve()
    return checkpoints


def _new_malsieve_selector(
    *, backbone: str, pool_normalize: bool = False
) -> MalSieveSelector:
    hidden_dim = 256
    encoder = create_classifier(
        arch=backbone,
        in_dim=128,
        hidden_dim=hidden_dim,
        out_dim=2,
        num_layers=3,
    )
    pruner = GIBPruner(
        in_channels=hidden_dim,
        hidden_channels=64,
        num_layers=2,
        temperature=1.0,
        hard=False,
        use_topk_retention=False,
    )
    return MalSieveSelector(
        encoder=encoder, pruner=pruner, hidden_dim=hidden_dim, out_dim=2,
        pool_normalize=pool_normalize,
    )


def _load_malsieve_selector_checkpoint(
    run_dir: Path,
    *,
    method: str,
    backbone: str,
    seed: int,
    train_start: int,
    train_end: int,
    beta: float,
    pruner_epochs: int,
    ssl_epochs: int,
    selector_batch_size: int,
    max_nodes: int | None,
    split_manifest_sha256: str,
    metadata_sha256: str,
    dataset_inventory_sha256: str,
    data_validation_manifest_sha256: str,
    code_commit: str,
    device: str,
    objective: DecisionObjective | None = None,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest_path = run_dir / "manifest.json"
    checkpoint_path = run_dir / "pruner.pt"
    history_path = run_dir / "pruner_history.json"
    for required_path in (manifest_path, checkpoint_path, history_path):
        if not required_path.is_file():
            raise RuntimeError(
                f"Selector checkpoint source lacks {required_path.name}: {run_dir}"
            )
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Selector checkpoint source is not complete: {run_dir}")
    outputs = manifest.get("outputs", {})
    _verify_artifact_record(
        checkpoint_path, outputs.get("pruner"), label="pruner"
    )
    _verify_artifact_record(
        history_path, outputs.get("pruner_history"), label="pruner history"
    )
    config = manifest.get("config", {})
    if (
        manifest.get("config_hash") != config_hash(config)
        or manifest.get("run_id") != build_run_id(config)
    ):
        raise RuntimeError(
            f"Selector checkpoint manifest identity mismatch: {run_dir}"
        )
    expected_mode = selector_mode_for(method)
    required_config = {
        "method": method,
        "backbone": backbone,
        "seed": seed,
        "train_start": train_start,
        "train_end": train_end,
        "selector_mode": expected_mode,
        "selector_training_retention_independent": True,
        "beta": beta,
        "pruner_epochs": pruner_epochs,
        "selector_batch_size": selector_batch_size,
        "max_nodes": max_nodes,
        "split_manifest_sha256": split_manifest_sha256,
        "metadata_sha256": metadata_sha256,
        "dataset_inventory_sha256": dataset_inventory_sha256,
        "data_validation_manifest_sha256": data_validation_manifest_sha256,
        "code_commit": code_commit,
    }
    if method == "malsieve_decoupled":
        required_config["ssl_epochs"] = ssl_epochs
    if objective is not None:
        required_config["selector_objective"] = objective.as_dict()
    if config.get("selector_pool") is not None or selector_pool_for(method) == "mass":
        required_config["selector_pool"] = selector_pool_for(method)
    mismatches = {
        key: {"expected": expected, "observed": config.get(key)}
        for key, expected in required_config.items()
        if config.get(key) != expected
    }
    if mismatches:
        raise RuntimeError(
            f"Selector checkpoint metadata mismatch for {run_dir}: {mismatches}"
        )
    expected_state_sha256 = str(config.get("selector_state_sha256", ""))
    if len(expected_state_sha256) != 64:
        raise RuntimeError(
            f"Selector checkpoint source lacks a valid tensor-state hash: {run_dir}"
        )
    model = _new_malsieve_selector(
        backbone=backbone,
        pool_normalize=selector_pool_for(method) == "mass",
    )
    model.load_state_dict(
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    )
    observed_state_sha256 = _model_state_sha256(model)
    if observed_state_sha256 != expected_state_sha256:
        raise RuntimeError(
            "Selector checkpoint tensor-state hash mismatch: "
            f"expected={expected_state_sha256}, observed={observed_state_sha256}"
        )
    history = json.loads(history_path.read_text())
    model = model.to(device)
    model.eval()
    return {
        "pruner": model,
        "history": history,
        "state_sha256": observed_state_sha256,
        "checkpoint_source_run_id": manifest["run_id"],
        "checkpoint_source_code_commit": config.get("code_commit"),
        "checkpoint_manifest_sha256": file_sha256(manifest_path),
        "checkpoint_file_sha256": file_sha256(checkpoint_path),
        "checkpoint_history_sha256": file_sha256(history_path),
    }


def _load_graphs_exact(
    dataset,
    hashes,
    num_workers: int,
    context: str,
    data_dir: Path,
    family_by_hash: dict[str, str],
):
    graphs = dataset.load_graphs_parallel(hashes, num_workers)
    graphs.sort(key=lambda graph: str(graph.hash))
    expected = [str(hash_id) for hash_id in hashes]
    loaded = [str(graph.hash) for graph in graphs]
    if len(loaded) != len(set(loaded)):
        raise RuntimeError(f"Duplicate graph load detected for {context}")
    if len(graphs) != len(expected) or set(loaded) != set(expected):
        loaded_hashes = set(loaded)
        missing = [hash_id for hash_id in expected if hash_id not in loaded_hashes]
        raise RuntimeError(
            f"Incomplete graph load for {context}: expected {len(expected):,}, "
            f"loaded {len(graphs):,}, missing {len(missing):,}; "
            f"first_missing={missing[:5]}"
        )
    for graph in graphs:
        hash_id = str(graph.hash)
        graph.original_node_id = torch.arange(graph.num_nodes, dtype=torch.long)
        graph.family = str(family_by_hash.get(hash_id, "unknown"))
        graph.full_num_nodes = int(graph.num_nodes)
        graph.full_num_edges = int(graph.num_edges)
        graph.full_tensor_bytes = int(
            graph.x.numel() * graph.x.element_size()
            + graph.edge_index.numel() * graph.edge_index.element_size()
        )
        feature_path = data_dir / f"{hash_id}.npz"
        adjacency_path = data_dir / f"{hash_id}_sparse_matrix.npz"
        graph.source_npz_bytes_full = int(
            feature_path.stat().st_size + adjacency_path.stat().st_size
        )
    return graphs


def _train_malsieve_selector(
    train_graphs,
    val_graphs,
    *,
    backbone: str,
    seed: int,
    device: str,
    beta: float,
    pruner_epochs: int,
    ssl_epochs: int,
    selector_mode: str,
    num_workers: int,
    selector_batch_size: int,
    objective: DecisionObjective | None = None,
    method: str = "malsieve_count",
):
    torch.manual_seed(seed)
    hidden_dim = 256
    encoder = create_classifier(
        arch=backbone,
        in_dim=128,
        hidden_dim=hidden_dim,
        out_dim=2,
        num_layers=3,
    )
    history = {}
    if selector_mode == MODE_FROZEN_SSL:
        encoder, ssl_history = pretrain_encoder_graph_autoencoder(
            encoder,
            train_graphs,
            device=device,
            epochs=ssl_epochs,
            num_workers=num_workers,
            batch_size=selector_batch_size,
            seed=seed,
        )
        history.update(ssl_history)

    pruner = GIBPruner(
        in_channels=hidden_dim,
        hidden_channels=64,
        num_layers=2,
        temperature=1.0,
        hard=False,
        use_topk_retention=False,
    )
    model = MalSieveSelector(
        encoder=encoder, pruner=pruner, hidden_dim=hidden_dim, out_dim=2,
        pool_normalize=selector_pool_for(method) == "mass",
    )
    model, selector_history = train_selector(
        model=model,
        train_graphs=train_graphs,
        val_graphs=val_graphs,
        mode=selector_mode,
        ib_loss=IBLoss(beta=beta),
        device=device,
        epochs=pruner_epochs,
        class_weights=compute_class_weights(train_graphs),
        num_workers=num_workers,
        batch_size=selector_batch_size,
        objective=objective,
        seed=seed,
    )
    history.update(selector_history)
    return model, history


def _augment_rows(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    test_year: int,
    timing: dict[str, float],
) -> list[dict[str, Any]]:
    run_id = build_run_id(config)
    common = {
        "run_id": run_id,
        "config_hash": config_hash(config),
        "protocol": config["protocol"],
        "method": config["method"],
        "training_graph_view": config["training_graph_view"],
        "validation_graph_view": config["validation_graph_view"],
        "test_graph_view": config["test_graph_view"],
        "backbone": config["backbone"],
        "pooling": config["pooling"],
        "seed": config["seed"],
        "train_origin": f"{config['train_start']}-{config['train_end']}",
        "test_year": int(test_year),
        "load_ms_per_app": timing.get("load_seconds", 0.0) * 1000 / max(len(rows), 1),
        "selection_ms_per_app": timing.get("selection_seconds", 0.0) * 1000 / max(len(rows), 1),
        "materialization_ms_per_app": (
            timing.get("materialization_seconds", 0.0)
            * 1000
            / max(len(rows), 1)
        ),
        "classification_ms_per_app": (
            timing.get("classification_seconds", 0.0)
            * 1000
            / max(len(rows), 1)
        ),
        "reduction_gpu_peak_allocated_mb": timing.get(
            "reduction_gpu_peak_allocated_mb", 0.0
        ),
        "reduction_gpu_peak_reserved_mb": timing.get(
            "reduction_gpu_peak_reserved_mb", 0.0
        ),
        "classification_gpu_peak_allocated_mb": timing.get(
            "classification_gpu_peak_allocated_mb", 0.0
        ),
        "classification_gpu_peak_reserved_mb": timing.get(
            "classification_gpu_peak_reserved_mb", 0.0
        ),
        "process_peak_rss_mb": timing.get("process_peak_rss_mb", 0.0),
    }
    return [{**common, **row} for row in rows]


def _method_inputs(
    method: str,
    train_graphs,
    val_graphs,
    *,
    backbone: str,
    seed: int,
    retention: float | None,
    args: argparse.Namespace,
    trained_selector=None,
):
    if method == "full":
        return train_graphs, val_graphs, None, None
    if method == "random":
        if retention is None:
            raise RuntimeError("Random reduction requires a retention value")
        return (
            random_reduce_graphs(train_graphs, retention, seed),
            random_reduce_graphs(val_graphs, retention, seed),
            lambda graphs: random_reduce_graphs(
                graphs, retention, seed, return_timing=True
            ),
            None,
        )
    if method in {"degree_high", "degree_low"}:
        if retention is None:
            raise RuntimeError("Degree reduction requires a retention value")
        highest = method == "degree_high"
        return (
            degree_reduce_graphs(
                train_graphs, retention, highest=highest
            ),
            degree_reduce_graphs(
                val_graphs, retention, highest=highest
            ),
            lambda graphs: degree_reduce_graphs(
                graphs,
                retention,
                highest=highest,
                return_timing=True,
            ),
            None,
        )
    if method in LEARNED_METHODS:
        if retention is None or trained_selector is None:
            raise RuntimeError("MalSieve reduction requires retention and selector")
        pruner = trained_selector["pruner"]
        history = trained_selector["history"]
        reduced_train = topk_reduce_graphs(
            pruner, train_graphs, retention, args.device,
            num_workers=args.num_workers,
            batch_size=args.selector_batch_size,
        )
        reduced_val = topk_reduce_graphs(
            pruner, val_graphs, retention, args.device,
            num_workers=args.num_workers,
            batch_size=args.selector_batch_size,
        )
        return (
            reduced_train,
            reduced_val,
            lambda graphs: topk_reduce_graphs(
                pruner, graphs, retention, args.device,
                batch_size=args.selector_batch_size,
                num_workers=args.num_workers,
                return_timing=True,
            ),
            {
                "pruner": pruner,
                "history": history,
                "state_sha256": trained_selector["state_sha256"],
                **{
                    key: trained_selector[key]
                    for key in (
                        "checkpoint_source_run_id",
                        "checkpoint_source_code_commit",
                        "checkpoint_manifest_sha256",
                        "checkpoint_file_sha256",
                        "checkpoint_history_sha256",
                    )
                    if key in trained_selector
                },
            },
        )
    raise ValueError(f"Unsupported method: {method}")


def _selection_rows(graphs):
    for graph in graphs:
        if not hasattr(graph, "original_node_id"):
            raise RuntimeError(f"Reduced graph lacks original_node_id: {graph.hash}")
        yield {
            "app_hash": str(graph.hash),
            "year_month": str(graph.year_month),
            "family": str(graph.family),
            "full_num_nodes": int(graph.full_num_nodes),
            "selected_node_ids": [
                int(value) for value in graph.original_node_id.reshape(-1).tolist()
            ],
        }


def _run_configuration(
    *,
    method: str,
    protocol: str,
    backbone: str,
    pooling: str,
    seed: int,
    retention: float | None,
    train_graphs,
    val_graphs,
    test_hashes: dict[int, list[str]],
    dataset: HiGraphNPZDataset,
    reducer: Callable | None,
    reduced_train,
    reduced_val,
    selector_artifact,
    args: argparse.Namespace,
) -> dict[str, Any]:
    graph_views = protocol_graph_views(method, protocol)
    config = {
        "protocol": protocol,
        "code_commit": args.code_commit,
        "method": method,
        "training_graph_view": graph_views["training"],
        "validation_graph_view": graph_views["validation"],
        "test_graph_view": graph_views["test"],
        "classifier_checkpoint_selection_graph_view": graph_views["validation"],
        "classifier_checkpoint_shared_across_protocols": False,
        "threshold_calibration_graph_view": graph_views["validation"],
        "threshold_calibration_source_period": (
            f"{args.train_start}-{args.train_end}:validation"
        ),
        "threshold_calibration_target_fpr": OPERATING_FPR,
        "threshold_calibration_shared_across_protocols": False,
        "backbone": backbone,
        "pooling": pooling,
        "seed": seed,
        "split_seed": args.split_seed,
        "train_start": args.train_start,
        "train_end": args.train_end,
        "study_end_year": args.study_end_year,
        "includes_2022_sensitivity": args.include_2022_sensitivity,
        "test_years": sorted(test_hashes),
        "retention": retention,
        "retention_sweep": (
            args.retention_schedule
            if method in LEARNED_METHODS else None
        ),
        "selector_training_retention_independent": (
            method in LEARNED_METHODS
        ),
        "selector_state_sha256": (
            selector_artifact.get("state_sha256") if selector_artifact else None
        ),
        "selector_checkpoint_source_run_id": (
            selector_artifact.get("checkpoint_source_run_id")
            if selector_artifact else None
        ),
        "selector_checkpoint_source_code_commit": (
            selector_artifact.get("checkpoint_source_code_commit")
            if selector_artifact else None
        ),
        "selector_checkpoint_manifest_sha256": (
            selector_artifact.get("checkpoint_manifest_sha256")
            if selector_artifact else None
        ),
        "selector_checkpoint_file_sha256": (
            selector_artifact.get("checkpoint_file_sha256")
            if selector_artifact else None
        ),
        "selector_checkpoint_history_sha256": (
            selector_artifact.get("checkpoint_history_sha256")
            if selector_artifact else None
        ),
        "beta": args.beta if method in LEARNED_METHODS else None,
        "selector_mode": selector_mode_for(method),
        "selector_pool": selector_pool_for(method),
        "selector_objective": (
            decision_objective_for(method, args).as_dict()
            if method in DECISION_METHODS else None
        ),
        "selector_threshold_crossfit": (
            "source_train_inner_folds" if method in DECISION_METHODS else None
        ),
        "ssl_objective": (
            "within_graph_edge_reconstruction"
            if method == "malsieve_decoupled" else None
        ),
        "ssl_epochs": args.ssl_epochs if method == "malsieve_decoupled" else None,
        "dataset_directory_name": Path(args.data_dir).resolve().name,
        "metadata_file_name": Path(args.metadata_csv).resolve().name,
        "dataset_inventory_sha256": args.dataset_inventory_sha256,
        "data_validation_manifest_sha256": (
            args.data_validation_manifest_sha256
        ),
        "metadata_sha256": args.metadata_sha256,
        "split_manifest": Path(args.split_manifest_path).name,
        "split_manifest_sha256": args.split_manifest_sha256,
        "classifier_epochs": args.classifier_epochs,
        "pruner_epochs": args.pruner_epochs,
        "patience": args.patience,
        "max_nodes": None if args.max_nodes <= 0 else args.max_nodes,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "selector_batch_size": args.selector_batch_size,
        "num_workers": args.num_workers,
        "device": args.device,
        "runtime_identity": args.runtime_identity,
    }
    run_id = build_run_id(config)
    run_dir = Path(args.results_root) / run_id
    manifest_path = run_dir / "manifest.json"
    existing_manifest = None
    if run_dir.exists():
        if not args.resume:
            raise FileExistsError(
                f"Run directory already exists; pass --resume after inspection: {run_dir}"
            )
        if not manifest_path.is_file():
            raise RuntimeError(f"Cannot resume without manifest: {run_dir}")
        existing_manifest = json.loads(manifest_path.read_text())
        if (
            existing_manifest.get("run_id") != run_id
            or existing_manifest.get("config_hash") != config_hash(config)
            or existing_manifest.get("config") != config
        ):
            raise RuntimeError(f"Resume manifest identity mismatch: {run_dir}")
        if existing_manifest.get("status") not in {"running", "complete"}:
            raise RuntimeError(
                f"Run manifest has invalid status: {existing_manifest.get('status')}"
            )
        _verify_output_records(
            run_dir, existing_manifest.get("outputs", {})
        )
        if existing_manifest["status"] == "complete":
            logger.info("[resume] already complete: %s", run_id)
            return json.loads((run_dir / "result.json").read_text())
        logger.info("[resume] continuing incomplete run: %s", run_id)
    else:
        run_dir.mkdir(parents=True)
        write_manifest(
            manifest_path,
            config,
            repo_dir=SCRIPT_DIR,
            status="running",
        )

    running_outputs = dict(
        existing_manifest.get("outputs", {}) if existing_manifest else {}
    )

    def write_running_manifest() -> None:
        write_manifest(
            manifest_path,
            config,
            repo_dir=SCRIPT_DIR,
            status="running",
            outputs=running_outputs,
        )

    # Re-seed each protocol-specific classifier so paired protocol comparisons
    # do not inherit RNG state from a previously executed configuration.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    effective_train = (
        train_graphs if graph_views["training"] == "full" else reduced_train
    )
    effective_val = (
        val_graphs if graph_views["validation"] == "full" else reduced_val
    )

    train_selection_path = run_dir / "selections_train.jsonl.gz"
    if graph_views["training"] == "reduced":
        if train_selection_path.exists():
            if running_outputs.get("train_selections") is None:
                raise RuntimeError("Unbound training-selection artifact on resume")
        else:
            write_jsonl_gzip_atomic(
                train_selection_path, _selection_rows(reduced_train)
            )
        running_outputs["train_selections"] = _artifact_record(
            train_selection_path
        )
    else:
        running_outputs["train_selections"] = None

    validation_selection_path = run_dir / "selections_validation.jsonl.gz"
    if graph_views["validation"] == "reduced":
        if validation_selection_path.exists():
            if running_outputs.get("validation_selections") is None:
                raise RuntimeError("Unbound validation-selection artifact on resume")
        else:
            write_jsonl_gzip_atomic(
                validation_selection_path, _selection_rows(reduced_val)
            )
        running_outputs["validation_selections"] = _artifact_record(
            validation_selection_path
        )
    else:
        running_outputs["validation_selections"] = None
    write_running_manifest()

    model = create_classifier(
        arch=backbone,
        in_dim=128,
        hidden_dim=256,
        out_dim=2,
        pooling=pooling,
    )
    classifier_path = run_dir / "classifier.pt"
    training_resources_path = run_dir / "training_resources.json"
    if args.resume and classifier_path.is_file():
        if not training_resources_path.is_file():
            raise RuntimeError("Classifier checkpoint lacks training resources")
        _verify_artifact_record(
            classifier_path,
            running_outputs.get("classifier"),
            label="classifier",
        )
        _verify_artifact_record(
            training_resources_path,
            running_outputs.get("training_resources"),
            label="training resources",
        )
        model.load_state_dict(
            torch.load(classifier_path, map_location="cpu", weights_only=True)
        )
        model = model.to(args.device)
        logger.info("[resume] loaded classifier checkpoint")
        training_resources = json.loads(training_resources_path.read_text())
    else:
        _reset_cuda_peak(args.device)
        model = train_classifier(
            model=model,
            train_data=effective_train,
            val_data=effective_val,
            device=args.device,
            epochs=args.classifier_epochs,
            patience=args.patience,
            batch_size=args.train_batch_size,
            class_weights=compute_class_weights(effective_train),
        )
        _sync_device(args.device)
        training_resources = {
            "resumed_checkpoint": False,
            **_cuda_peak(args.device, "training"),
            "process_peak_rss_mb": _process_peak_rss_mb(),
        }
        _save_torch_state_atomic(classifier_path, model.state_dict())
        write_json_atomic(training_resources_path, training_resources)
    running_outputs["classifier"] = _artifact_record(classifier_path)
    running_outputs["training_resources"] = _artifact_record(
        training_resources_path
    )
    if selector_artifact and "pruner" in selector_artifact:
        _save_torch_state_atomic(
            run_dir / "pruner.pt",
            selector_artifact["pruner"].state_dict(),
        )
        write_json_atomic(
            run_dir / "pruner_history.json",
            selector_artifact["history"],
        )
        running_outputs["pruner"] = _artifact_record(run_dir / "pruner.pt")
        running_outputs["pruner_history"] = _artifact_record(
            run_dir / "pruner_history.json"
        )
    else:
        running_outputs["pruner"] = None
        running_outputs["pruner_history"] = None
    write_running_manifest()

    validation_path = run_dir / "validation.json"
    validation_score_path = run_dir / "scores_validation.csv"
    if args.resume and validation_path.is_file() and validation_score_path.is_file():
        _verify_artifact_record(
            validation_path,
            running_outputs.get("validation"),
            label="validation",
        )
        _verify_artifact_record(
            validation_score_path,
            running_outputs.get("validation_scores"),
            label="validation scores",
        )
        validation_payload = json.loads(validation_path.read_text())
        operating_threshold = float(validation_payload["operating_threshold"])
        validation_metrics = validation_payload["metrics"]
        logger.info("[resume] loaded validation threshold and metrics")
    else:
        _sync_device(args.device)
        validation_start = time.perf_counter()
        _, validation_rows = _evaluate_classifier_detailed(
            model,
            effective_val,
            device=args.device,
            score_threshold=0.5,
            num_workers=args.num_workers,
            batch_size=args.eval_batch_size,
        )
        _sync_device(args.device)
        validation_seconds = time.perf_counter() - validation_start
        operating_threshold = _threshold_at_fpr(
            [row["label"] for row in validation_rows],
            [row["score"] for row in validation_rows],
            OPERATING_FPR,
        )
        for row in validation_rows:
            row["prediction"] = int(row["score"] >= operating_threshold)
        validation_metrics = _binary_score_metrics(
            [row["label"] for row in validation_rows],
            [row["score"] for row in validation_rows],
            operating_threshold,
        )
        write_score_rows(
            validation_score_path,
            _augment_rows(
                validation_rows,
                config,
                args.train_end,
                {"classification_seconds": validation_seconds},
            ),
        )
        write_json_atomic(
            validation_path,
            {
                "operating_threshold": operating_threshold,
                "threshold_calibration_graph_view": graph_views["validation"],
                "threshold_calibration_source_period": (
                    f"{args.train_start}-{args.train_end}:validation"
                ),
                "threshold_calibration_target_fpr": OPERATING_FPR,
                "classifier_checkpoint_selection_graph_view": (
                    graph_views["validation"]
                ),
                "metrics": validation_metrics,
            },
        )
    running_outputs["validation"] = _artifact_record(validation_path)
    running_outputs["validation_scores"] = _artifact_record(
        validation_score_path
    )
    write_running_manifest()

    partial_result_path = run_dir / "partial_result.json"
    if args.resume and partial_result_path.is_file():
        _verify_artifact_record(
            partial_result_path,
            running_outputs.get("partial_result"),
            label="partial result",
        )
        yearly_results = json.loads(partial_result_path.read_text()).get("test", {})
    else:
        yearly_results: dict[str, Any] = {}
    test_score_records = running_outputs.get("test_scores", {})
    test_selection_records = running_outputs.get("test_selections", {})
    if not isinstance(test_score_records, dict):
        raise RuntimeError("Run manifest test_scores must be a year mapping")
    if not isinstance(test_selection_records, dict):
        raise RuntimeError("Run manifest test_selections must be a year mapping")
    if not partial_result_path.is_file() and (
        test_score_records or test_selection_records
    ):
        raise RuntimeError("Run manifest has test artifacts without partial results")
    running_outputs["test_scores"] = test_score_records
    running_outputs["test_selections"] = test_selection_records
    for year in sorted(test_hashes):
        score_path = run_dir / f"scores_test_{year}.csv"
        year_key = str(year)
        if args.resume and year_key in yearly_results:
            if not score_path.is_file():
                raise RuntimeError(f"Missing score artifact for resumed year {year}")
            _verify_artifact_record(
                score_path,
                test_score_records.get(year_key),
                label=f"test scores {year}",
            )
            logger.info("[resume] test year %d already complete", year)
            if uses_reduced_test(protocol, method):
                existing_selection = run_dir / f"selections_test_{year}.jsonl.gz"
                if not existing_selection.is_file():
                    raise RuntimeError(
                        f"Missing selection artifact for resumed year {year}"
                    )
                _verify_artifact_record(
                    existing_selection,
                    test_selection_records.get(year_key),
                    label=f"test selections {year}",
                )
            continue
        load_start = time.perf_counter()
        full_test = _load_graphs_exact(
            dataset,
            test_hashes[year],
            args.num_workers,
            f"test year {year}",
            Path(args.data_dir).resolve(),
            args.family_by_hash,
        )
        load_seconds = time.perf_counter() - load_start
        reduction_timing = {
            "selection_seconds": 0.0,
            "materialization_seconds": 0.0,
        }
        reduction_memory = _cuda_peak(args.device, "reduction")
        if uses_reduced_test(protocol, method):
            if reducer is None:
                raise RuntimeError(f"Method {method} has no test reducer")
            _reset_cuda_peak(args.device)
            eval_test, reduction_timing = reducer(full_test)
            _sync_device(args.device)
            reduction_memory = _cuda_peak(args.device, "reduction")
        else:
            eval_test = full_test
            reduction_memory = {
                "reduction_gpu_peak_allocated_mb": 0.0,
                "reduction_gpu_peak_reserved_mb": 0.0,
            }
        _reset_cuda_peak(args.device)
        _sync_device(args.device)
        classification_start = time.perf_counter()
        metrics, rows = _evaluate_classifier_detailed(
            model,
            eval_test,
            device=args.device,
            score_threshold=operating_threshold,
            num_workers=args.num_workers,
            batch_size=args.eval_batch_size,
        )
        _sync_device(args.device)
        classification_seconds = time.perf_counter() - classification_start
        classification_memory = _cuda_peak(args.device, "classification")
        timing = {
            "load_seconds": load_seconds,
            "selection_seconds": reduction_timing["selection_seconds"],
            "materialization_seconds": reduction_timing["materialization_seconds"],
            "classification_seconds": classification_seconds,
            **reduction_memory,
            **classification_memory,
            "process_peak_rss_mb": _process_peak_rss_mb(),
        }
        rows = _augment_rows(rows, config, year, timing)
        write_score_rows(score_path, rows)
        test_score_records[year_key] = _artifact_record(score_path)
        if uses_reduced_test(protocol, method):
            selection_path = run_dir / f"selections_test_{year}.jsonl.gz"
            write_jsonl_gzip_atomic(selection_path, _selection_rows(eval_test))
            test_selection_records[year_key] = _artifact_record(selection_path)
        yearly_results[year_key] = {
            **metrics,
            "applications": len(rows),
            "achieved_node_retention": float(
                sum(row["nodes_reduced"] for row in rows)
                / max(sum(row["nodes_full"] for row in rows), 1)
            ),
            "achieved_byte_retention": float(
                sum(row["tensor_bytes_reduced"] for row in rows)
                / max(sum(row["tensor_bytes_full"] for row in rows), 1)
            ),
            "timing": {
                **timing,
                "load_ms_per_app": load_seconds * 1000 / max(len(rows), 1),
                "selection_ms_per_app": (
                    reduction_timing["selection_seconds"]
                    * 1000
                    / max(len(rows), 1)
                ),
                "materialization_ms_per_app": (
                    reduction_timing["materialization_seconds"]
                    * 1000
                    / max(len(rows), 1)
                ),
                "classification_ms_per_app": classification_seconds * 1000 / max(len(rows), 1),
                "end_to_end_ms_per_app": (
                    load_seconds
                    + reduction_timing["selection_seconds"]
                    + reduction_timing["materialization_seconds"]
                    + classification_seconds
                ) * 1000 / max(len(rows), 1),
            },
        }
        write_json_atomic(
            partial_result_path,
            {
                "run_id": run_id,
                "config_hash": config_hash(config),
                "test": yearly_results,
            },
        )
        running_outputs["partial_result"] = _artifact_record(
            partial_result_path
        )
        write_running_manifest()
        del full_test, eval_test

    result = {
        "schema_version": 1,
        "run_id": run_id,
        "config_hash": config_hash(config),
        "operating_threshold_source_validation": operating_threshold,
        "validation": validation_metrics,
        "training_resources": training_resources,
        "test": yearly_results,
    }
    result_path = run_dir / "result.json"
    write_json_atomic(result_path, result)
    write_manifest(
        run_dir / "manifest.json",
        config,
        repo_dir=SCRIPT_DIR,
        status="complete",
        outputs={
            "result": _artifact_record(result_path),
            "partial_result": _artifact_record(partial_result_path),
            "validation_scores": _artifact_record(validation_score_path),
            "validation": _artifact_record(validation_path),
            "test_scores": {
                str(year): _artifact_record(
                    run_dir / f"scores_test_{year}.csv"
                )
                for year in sorted(test_hashes)
            },
            "train_selections": (
                _artifact_record(train_selection_path)
                if graph_views["training"] == "reduced" else None
            ),
            "validation_selections": (
                _artifact_record(validation_selection_path)
                if graph_views["validation"] == "reduced" else None
            ),
            "test_selections": {
                str(year): _artifact_record(
                    run_dir / f"selections_test_{year}.jsonl.gz"
                )
                for year in sorted(test_hashes)
            } if uses_reduced_test(protocol, method) else {},
            "classifier": _artifact_record(classifier_path),
            "training_resources": _artifact_record(training_resources_path),
            "pruner": (
                _artifact_record(run_dir / "pruner.pt")
                if selector_artifact else None
            ),
            "pruner_history": (
                _artifact_record(run_dir / "pruner_history.json")
                if selector_artifact else None
            ),
        },
    )
    logger.info("Completed %s", run_id)
    return result


def main() -> None:
    args = parse_args()
    required_code_paths = (
        "run_temporal_eval.py",
        "evaluation_contract.py",
        "core/reduction.py",
        "runners/selector_training.py",
    )
    if not git_tracked_clean(SCRIPT_DIR, required_code_paths):
        raise RuntimeError(
            "Authoritative runs require the four evaluation files to be tracked "
            "and all tracked code changes to be committed"
        )
    args.code_commit = git_commit(SCRIPT_DIR)
    args.runtime_identity = _runtime_identity(args.device)
    _configure_logging(args.results_root, args.log_level)
    test_years = parse_years(args.test_years)
    if args.include_2022_sensitivity:
        test_years = sorted(set(test_years) | {2022})
    args.study_end_year = (
        2022 if args.include_2022_sensitivity else DEFAULT_STUDY_END_YEAR
    )
    validate_complete_study_window(
        args.train_end, test_years, args.study_end_year
    )
    retentions = normalize_retentions(args.retention, args.retentions)
    args.retention_schedule = retentions
    selector_checkpoint_dirs = _parse_selector_checkpoint_specs(
        args.selector_checkpoint_run_dir
    )
    unused_checkpoint_methods = sorted(
        set(selector_checkpoint_dirs) - set(args.methods)
    )
    if unused_checkpoint_methods:
        raise ValueError(
            "Selector checkpoints were supplied for methods not being run: "
            f"{unused_checkpoint_methods}"
        )
    learned_methods = set(args.methods) & LEARNED_METHODS
    if args.resume and learned_methods:
        raise RuntimeError(
            "Inline learned runs are intentionally not resumable. Start a new "
            "run with a completed --selector-checkpoint-run-dir instead."
        )
    if selector_checkpoint_dirs and (
        len(args.seeds) != 1 or len(args.classifier) != 1
    ):
        raise RuntimeError(
            "Selector checkpoint reuse requires exactly one seed and one "
            "classifier backbone per invocation"
        )

    data_dir = Path(args.data_dir).resolve()
    metadata_csv = Path(args.metadata_csv).resolve()
    validation_manifest_path = Path(args.data_validation_manifest).resolve()
    validation_manifest = validate_dataset_manifest(validation_manifest_path)
    args.data_validation_manifest_sha256 = file_sha256(
        validation_manifest_path
    )
    inventory = validate_dataset_inventory(data_dir, metadata_csv)
    for key in (
        "feature_files",
        "adjacency_files",
        "paired_graphs",
        "paired_with_metadata",
        "unique_metadata_hashes",
        "metadata_without_pair",
        "duplicate_metadata_rows",
    ):
        if int(validation_manifest.get(key, -1)) != int(inventory[key]):
            raise RuntimeError(
                f"Dataset manifest/current inventory mismatch for {key}: "
                f"manifest={validation_manifest.get(key)}, current={inventory[key]}"
            )
    for key in ("available_hash_sha256", "metadata_sha256"):
        if validation_manifest.get(key) != inventory[key]:
            raise RuntimeError(
                f"Dataset manifest/current identity mismatch for {key}"
            )
    inventory_path = Path(args.results_root).resolve() / "dataset_inventory.json"
    write_json_atomic(inventory_path, inventory)
    args.dataset_inventory_sha256 = file_sha256(inventory_path)
    args.metadata_sha256 = inventory["metadata_sha256"]

    dataset = HiGraphNPZDataset(
        str(data_dir),
        str(metadata_csv),
        max_nodes=sys.maxsize if args.max_nodes <= 0 else args.max_nodes,
    )
    available = dataset.available_hashes
    if len(available) != EXPECTED_RELEASED_GRAPH_COUNT:
        raise RuntimeError(
            "Authoritative runs require the complete HiGraph extraction: "
            f"found {len(available):,} paired graphs, expected exactly "
            f"{EXPECTED_RELEASED_GRAPH_COUNT:,}."
        )
    metadata = dataset.get_all_metadata()
    # HiGraph uses ``benign`` as the benign sentinel and an AVClass family
    # name for malware rows; preserve that released label as provenance.
    args.family_by_hash = {
        str(row["hash"]): str(row["label"])
        for row in metadata.to_dict("records")
    }
    split_cache_dir = (
        Path(args.split_cache_dir).resolve()
        if args.split_cache_dir
        else Path(args.results_root).resolve() / "split_cache"
    )
    split, split_path, year_by_hash = _build_or_load_temporal_split(
        metadata,
        available,
        cache_dir=split_cache_dir,
        seed=args.split_seed,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=min(test_years),
        test_end=max(test_years),
    )
    train_hashes = split["train"]
    val_hashes = split["validation"]
    args.split_manifest_path = str(split_path.resolve())
    args.split_manifest_sha256 = file_sha256(args.split_manifest_path)
    test_hashes = {}
    for year in test_years:
        test_hashes[year] = _hashes_for_year(year_by_hash, available, year)
        if not test_hashes[year]:
            raise ValueError(f"No available graphs for test year {year}")

    logger.info("Loading train=%d val=%d", len(train_hashes), len(val_hashes))
    train_graphs = _load_graphs_exact(
        dataset,
        train_hashes,
        args.num_workers,
        "training split",
        data_dir,
        args.family_by_hash,
    )
    val_graphs = _load_graphs_exact(
        dataset,
        val_hashes,
        args.num_workers,
        "validation split",
        data_dir,
        args.family_by_hash,
    )

    summaries = []
    for backbone in args.classifier:
        for pooling in args.pooling:
            for seed in args.seeds:
                for method in args.methods:
                    trained_selector = None
                    if method in LEARNED_METHODS:
                        objective = decision_objective_for(method, args)
                        if method in selector_checkpoint_dirs:
                            trained_selector = _load_malsieve_selector_checkpoint(
                                selector_checkpoint_dirs[method],
                                method=method,
                                backbone=backbone,
                                seed=seed,
                                train_start=args.train_start,
                                train_end=args.train_end,
                                beta=args.beta,
                                pruner_epochs=args.pruner_epochs,
                                ssl_epochs=args.ssl_epochs,
                                selector_batch_size=args.selector_batch_size,
                                max_nodes=(
                                    None if args.max_nodes <= 0 else args.max_nodes
                                ),
                                split_manifest_sha256=(
                                    args.split_manifest_sha256
                                ),
                                metadata_sha256=args.metadata_sha256,
                                dataset_inventory_sha256=(
                                    args.dataset_inventory_sha256
                                ),
                                data_validation_manifest_sha256=(
                                    args.data_validation_manifest_sha256
                                ),
                                code_commit=args.code_commit,
                                device=args.device,
                                objective=objective,
                            )
                            logger.info(
                                "Loaded verified %s selector checkpoint from %s "
                                "(state=%s)",
                                method,
                                trained_selector["checkpoint_source_run_id"],
                                trained_selector["state_sha256"],
                            )
                        else:
                            selector_mode = selector_mode_for(method)
                            pruner, history = _train_malsieve_selector(
                                train_graphs,
                                val_graphs,
                                backbone=backbone,
                                seed=seed,
                                device=args.device,
                                beta=args.beta,
                                pruner_epochs=args.pruner_epochs,
                                ssl_epochs=args.ssl_epochs,
                                selector_mode=selector_mode,
                                num_workers=args.num_workers,
                                selector_batch_size=args.selector_batch_size,
                                objective=objective,
                                method=method,
                            )
                            trained_selector = {
                                "pruner": pruner,
                                "history": history,
                                "state_sha256": _model_state_sha256(pruner),
                            }
                    protocols = (
                        [PROTOCOL_TRAIN_ONLY]
                        if method == "full"
                        else args.protocols
                    )
                    method_retentions = [None] if method == "full" else retentions
                    for retention in method_retentions:
                        reduced_train, reduced_val, reducer, selector_artifact = (
                            _method_inputs(
                                method,
                                train_graphs,
                                val_graphs,
                                backbone=backbone,
                                seed=seed,
                                retention=retention,
                                args=args,
                                trained_selector=trained_selector,
                            )
                        )
                        for protocol in protocols:
                            summaries.append(_run_configuration(
                                method=method,
                                protocol=protocol,
                                backbone=backbone,
                                pooling=pooling,
                                seed=seed,
                                retention=retention,
                                train_graphs=train_graphs,
                                val_graphs=val_graphs,
                                test_hashes=test_hashes,
                                dataset=dataset,
                                reducer=reducer,
                                reduced_train=reduced_train,
                                reduced_val=reduced_val,
                                selector_artifact=selector_artifact,
                                args=args,
                            ))
                        if method != "full":
                            del reduced_train, reduced_val, reducer
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

    summary_path = Path(args.results_root) / "temporal_summary.json"
    write_json_atomic(summary_path, summaries)
    logger.info("All configurations complete: %s", summary_path)


if __name__ == "__main__":
    main()
