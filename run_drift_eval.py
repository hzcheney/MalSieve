import argparse
import json
import logging
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from data_loader import HiGraphNPZDataset
from split_manager import SplitManager, parse_year
from classifiers import (
    create_classifier,
    train_classifier,
    evaluate_classifier,
    compute_class_weights,
)
from metrics import compute_reduction_stats, aggregate_seed_results

logger = logging.getLogger(__name__)

DEFAULT_CSV = None

TEST_SETS = [
    {"label": "IID_2013", "year": 2013},
    {"label": "NEAR_2014", "year": 2014},
    {"label": "FAR_2020", "year": 2020},
]

METHOD_MAP = {
    "fulldata": "FullData",
    "full": "FullData",
    "malsieve": "MalSieve",
    "g-redux": "MalSieve",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Drift evaluation: train on 2012, test on 2013/2014/2020"
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Directory containing NPZ graph files",
    )
    parser.add_argument(
        "--metadata_csv", type=str, required=True,
        help="Path to HIGRAPH_JSON_LABEL.csv",
    )
    parser.add_argument(
        "--method", nargs="+", required=True,
        help="Methods: full, malsieve",
    )
    parser.add_argument(
        "--classifier", nargs="+", default=["GIN", "GCN", "GAT"],
        choices=["GCN", "GIN", "GAT"],
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[42],
    )
    parser.add_argument(
        "--beta", type=float, default=0.01,
        help="IB loss beta for MalSieve",
    )
    parser.add_argument(
        "--retention", type=float, default=0.3,
        help="Min retention ratio for MalSieve",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--results_dir", type=str, default="results_drift",
    )
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42, help="Split seed")
    parser.add_argument(
        "--log_level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def _get_hashes_by_year(
    split_manager: SplitManager,
    available_hashes: List[str],
    year: int,
) -> List[str]:
    """Filter available hashes to a specific year."""
    return [
        h for h in available_hashes
        if parse_year(split_manager._hash_to_ym.get(h, "0000-01")) == year
    ]


def _prepare_malsieve(
    train_graphs: List[Data],
    val_graphs: List[Data],
    classifier_arch: str,
    seed: int,
    device: str,
    beta: float,
    retention: float,
):
    """Train MalSieve pruner and generate reduced train + val graphs.

    Returns:
        (reduced_train, reduced_val, pruner_model) -- pruner_model is
        kept so we can reduce test graphs at evaluation time.
    """
    from runners.runner_malsieve import (
        MalSievePrunerModel,
        _train_pruner,
        _generate_reduced_graphs,
    )
    from core.pruners.gib_pruner import GIBPruner
    from core.losses.ib_loss import IBLoss

    torch.manual_seed(seed)
    class_weights = compute_class_weights(train_graphs)
    hidden_dim = 256

    encoder = create_classifier(
        arch=classifier_arch, in_dim=128,
        hidden_dim=hidden_dim, out_dim=2, num_layers=3,
    )
    pruner = GIBPruner(
        in_channels=hidden_dim, hidden_channels=64, num_layers=2,
        temperature=1.0, hard=False,
        min_retention_ratio=retention, use_topk_retention=False,
    )
    pruner_model = MalSievePrunerModel(
        encoder=encoder, pruner=pruner,
        hidden_dim=hidden_dim, out_dim=2,
    )
    ib_loss = IBLoss(beta=beta)

    logger.info(
        "MalSieve pruner training | %s | beta=%.3f | retention=%.1f%%",
        classifier_arch, beta, retention * 100,
    )
    pruner_model = _train_pruner(
        model=pruner_model, train_data=train_graphs,
        val_data=val_graphs, ib_loss_fn=ib_loss,
        device=device, epochs=100, class_weights=class_weights,
    )

    reduced_train = _generate_reduced_graphs(
        pruner_model, train_graphs, device=device,
    )
    reduced_val = _generate_reduced_graphs(
        pruner_model, val_graphs, device=device,
    )
    logger.info(
        "MalSieve reduced train %d graphs (avg nodes: %.1f -> %.1f)",
        len(reduced_train),
        sum(g.x.shape[0] for g in train_graphs) / len(train_graphs),
        sum(g.x.shape[0] for g in reduced_train) / max(len(reduced_train), 1),
    )
    return reduced_train, reduced_val, pruner_model


def run_single_method(
    method: str,
    train_graphs: List[Data],
    val_graphs: List[Data],
    test_sets_graphs: Dict[str, List[Data]],
    classifier_arch: str,
    seed: int,
    device: str,
    beta: float,
    retention: float,
    run_dir: str,
) -> Dict[str, Dict]:
    """Train once, evaluate on all test sets.

    Returns:
        Dict mapping test_label -> result dict.
    """
    torch.manual_seed(seed)
    pruner_model = None
    effective_val = val_graphs

    if method == "FullData":
        effective_train = train_graphs
    elif method == "MalSieve":
        effective_train, effective_val, pruner_model = _prepare_malsieve(
            train_graphs, val_graphs, classifier_arch,
            seed, device, beta, retention,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    class_weights = compute_class_weights(effective_train)
    model = create_classifier(
        arch=classifier_arch, in_dim=128, hidden_dim=256, out_dim=2,
    )
    model = train_classifier(
        model=model,
        train_data=effective_train,
        val_data=effective_val,
        device=device,
        epochs=200,
        patience=20,
        class_weights=class_weights,
    )

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        torch.save(
            model.state_dict(), os.path.join(run_dir, "model.pt")
        )
        if pruner_model is not None:
            torch.save(
                pruner_model.state_dict(),
                os.path.join(run_dir, "pruner.pt"),
            )

    reduction_stats = compute_reduction_stats(
        original_graphs=train_graphs,
        reduced_graphs=effective_train,
        num_train_graphs=len(effective_train),
    )

    results = {}
    for test_label, test_graphs in test_sets_graphs.items():
        if pruner_model is not None:
            from runners.runner_malsieve import _generate_reduced_graphs
            eval_graphs = _generate_reduced_graphs(
                pruner_model, test_graphs, device=device,
            )
        else:
            eval_graphs = test_graphs

        if pruner_model is not None:
            avg_full = sum(g.x.shape[0] for g in test_graphs) / len(test_graphs)
            avg_red = sum(g.x.shape[0] for g in eval_graphs) / len(eval_graphs)
            extra_stats = {
                "test_avg_nodes_full": avg_full,
                "test_avg_nodes_reduced": avg_red,
                "test_compression_ratio": 1.0 - avg_red / max(avg_full, 1),
            }
        else:
            extra_stats = {}

        logger.info(
            "Eval %s | %s | %s | seed=%d (%d graphs)",
            method, classifier_arch, test_label, seed, len(eval_graphs),
        )
        test_metrics = evaluate_classifier(model, eval_graphs, device=device)

        result = {
            "method": method,
            "classifier": classifier_arch,
            "seed": seed,
            "test_set": test_label,
            **test_metrics,
            **reduction_stats,
            **extra_stats,
        }
        results[test_label] = result

        if run_dir:
            with open(os.path.join(run_dir, f"result_{test_label}.json"), "w") as f:
                json.dump(result, f, indent=2)

        logger.info(
            "%s | %s | %s | seed=%d | AUC=%.4f F1=%.4f",
            method, classifier_arch, test_label, seed,
            test_metrics["auc_roc"], test_metrics["f1_macro"],
        )

    return results


def main():
    args = parse_args()

    # Setup logging
    os.makedirs(args.results_dir, exist_ok=True)
    log_path = os.path.join(args.results_dir, "run_drift.log")
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="a"),
        ],
    )

    methods = [METHOD_MAP.get(m.lower(), m) for m in args.method]
    logger.info("Methods: %s", methods)

    logger.info("Loading dataset from %s", args.data_dir)
    dataset = HiGraphNPZDataset(
        data_dir=args.data_dir, metadata_csv=args.metadata_csv,
    )
    available = dataset.available_hashes
    logger.info("Available graphs: %d", len(available))

    metadata_df = dataset.get_all_metadata()
    split_manager = SplitManager(
        metadata_df=metadata_df, cache_dir="cache",
        seed=args.seed,
    )

    train_h, val_h, _ = split_manager.get_task1b_split(
        available,
        train_year_start=2012, train_year_end=2012,
        test_year_start=2013, test_year_end=2013,
    )

    logger.info("Loading train (%d) and val (%d) graphs...", len(train_h), len(val_h))
    train_graphs = dataset.load_graphs_parallel(train_h, args.num_workers)
    val_graphs = dataset.load_graphs_parallel(val_h, args.num_workers)

    test_sets_graphs = {}
    for ts in TEST_SETS:
        test_h = _get_hashes_by_year(split_manager, available, ts["year"])
        logger.info("Loading test set %s: %d graphs", ts["label"], len(test_h))
        test_sets_graphs[ts["label"]] = dataset.load_graphs_parallel(
            test_h, args.num_workers,
        )

    all_agg_results = []

    for method in methods:
        for clf_arch in args.classifier:
            seed_results_by_test = {ts["label"]: [] for ts in TEST_SETS}

            for seed in args.seeds:
                logger.info(
                    "=" * 50 + " %s | %s | seed=%d " + "=" * 50,
                    method, clf_arch, seed,
                )
                run_dir = os.path.join(
                    args.results_dir, f"{method}_{clf_arch}_seed{seed}",
                )
                results = run_single_method(
                    method=method,
                    train_graphs=train_graphs,
                    val_graphs=val_graphs,
                    test_sets_graphs=test_sets_graphs,
                    classifier_arch=clf_arch,
                    seed=seed,
                    device=args.device,
                    beta=args.beta,
                    retention=args.retention,
                    run_dir=run_dir,
                )

                for test_label, result in results.items():
                    seed_results_by_test[test_label].append(result)

            # Aggregate across seeds for each test set
            for test_label, seed_results in seed_results_by_test.items():
                agg = aggregate_seed_results(seed_results)
                agg["method"] = method
                agg["classifier"] = clf_arch
                agg["test_set"] = test_label
                all_agg_results.append(agg)

                logger.info(
                    "AGG | %s | %s | %s | AUC: %s | F1: %s",
                    method, clf_arch, test_label,
                    agg.get("auc_roc", "N/A"),
                    agg.get("f1_macro", "N/A"),
                )

    summary_path = os.path.join(args.results_dir, "drift_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_agg_results, f, indent=2)
    logger.info("Summary saved to %s", summary_path)

    logger.info("=" * 60)
    logger.info("Drift evaluation complete. Results in: %s", args.results_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
