"""Protocol and provenance helpers for the longitudinal evaluation harness.

This module intentionally depends only on the Python standard library so its
invariants can be tested without loading PyTorch or the graph dataset.

Run this file directly to build the identity-bound dataset-validation manifest
required by ``run_temporal_eval.py``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PROTOCOL_TRAIN_ONLY = "train_only_compaction"
PROTOCOL_DEPLOYMENT = "deployment_compaction"
PROTOCOL_FULL_FULL_REDUCED = "full_train_full_calibration_reduced_test"
PROTOCOL_FULL_REDUCED_REDUCED = "full_train_reduced_calibration_reduced_test"
PROTOCOLS = (
    PROTOCOL_TRAIN_ONLY,
    PROTOCOL_DEPLOYMENT,
    PROTOCOL_FULL_FULL_REDUCED,
    PROTOCOL_FULL_REDUCED_REDUCED,
)
EXPECTED_RELEASED_GRAPH_COUNT = 493_873
EXPECTED_METADATA_COUNT = 499_981
DEFAULT_STUDY_END_YEAR = 2021

REQUIRED_SCORE_FIELDS = (
    "run_id",
    "config_hash",
    "protocol",
    "method",
    "training_graph_view",
    "validation_graph_view",
    "test_graph_view",
    "backbone",
    "pooling",
    "seed",
    "train_origin",
    "test_year",
    "app_hash",
    "year_month",
    "family",
    "label",
    "score",
    "prediction",
    "nodes_full",
    "edges_full",
    "source_npz_bytes_full",
    "tensor_bytes_full",
    "nodes_reduced",
    "edges_reduced",
    "tensor_bytes_reduced",
    "load_ms_per_app",
    "selection_ms_per_app",
    "materialization_ms_per_app",
    "classification_ms_per_app",
)


def parse_years(values: Sequence[str | int]) -> list[int]:
    """Parse individual years, comma lists, and inclusive ranges."""
    years: set[int] = set()
    for raw_value in values:
        for token in str(raw_value).split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                start_text, end_text = token.split("-", 1)
                start, end = int(start_text), int(end_text)
                if end < start:
                    raise ValueError(f"Descending year range: {token}")
                years.update(range(start, end + 1))
            else:
                years.add(int(token))
    if not years:
        raise ValueError("At least one test year is required")
    return sorted(years)


def validate_chronology(train_end: int, test_years: Sequence[int]) -> None:
    ordered_years = sorted(set(int(year) for year in test_years))
    invalid = [year for year in ordered_years if year <= train_end]
    if invalid:
        raise ValueError(
            "Every test year must follow the final training year; "
            f"train_end={train_end}, invalid={invalid}"
        )
    expected = list(range(train_end + 1, ordered_years[-1] + 1))
    if ordered_years != expected:
        missing = sorted(set(expected) - set(ordered_years))
        raise ValueError(
            "Test years must form the complete chronological sequence after "
            f"the final training year; train_end={train_end}, "
            f"test_years={ordered_years}, missing={missing}"
        )


def validate_complete_study_window(
    train_end: int, test_years: Sequence[int], study_end_year: int
) -> None:
    """Require every post-training year through the declared study endpoint."""
    validate_chronology(train_end, test_years)
    expected = list(range(train_end + 1, study_end_year + 1))
    observed = sorted(set(int(year) for year in test_years))
    if observed != expected:
        raise ValueError(
            "Authoritative runs must cover every post-training year through "
            f"the study endpoint; train_end={train_end}, "
            f"study_end_year={study_end_year}, expected={expected}, "
            f"observed={observed}"
        )


def normalize_retentions(
    single: float, multiple: Sequence[float] | None
) -> list[float]:
    values = [float(single)] if multiple is None else [float(value) for value in multiple]
    if not values:
        raise ValueError("At least one retention value is required")
    invalid = [value for value in values if not 0.0 < value <= 1.0]
    if invalid:
        raise ValueError(f"Retention values must be in (0, 1], invalid={invalid}")
    if len(values) != len(set(values)):
        raise ValueError(f"Retention sweep contains duplicates: {values}")
    return sorted(values, reverse=True)


def protocol_graph_views(method: str, protocol: str) -> dict[str, str]:
    """Return the explicit training, source-validation, and test graph views."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    if method.lower() == "full":
        return {"training": "full", "validation": "full", "test": "full"}
    if protocol == PROTOCOL_TRAIN_ONLY:
        return {"training": "reduced", "validation": "full", "test": "full"}
    if protocol == PROTOCOL_DEPLOYMENT:
        return {
            "training": "reduced",
            "validation": "reduced",
            "test": "reduced",
        }
    if protocol == PROTOCOL_FULL_FULL_REDUCED:
        return {"training": "full", "validation": "full", "test": "reduced"}
    if protocol == PROTOCOL_FULL_REDUCED_REDUCED:
        return {"training": "full", "validation": "reduced", "test": "reduced"}
    raise AssertionError(f"Unhandled evaluation protocol: {protocol}")


def uses_reduced_test(protocol: str, method: str) -> bool:
    """Return whether a method must compact test graphs under a protocol."""
    return protocol_graph_views(method, protocol)["test"] == "reduced"


def canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(config: Mapping[str, Any], length: int = 12) -> str:
    digest = hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()
    return digest[:length]


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset_manifest(
    validation_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Validate the extraction/coverage manifest supplied with the dataset."""
    path = Path(validation_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset validation manifest not found: {path}")
    payload = json.loads(path.read_text())
    required_zero = (
        "feature_without_adjacency",
        "adjacency_without_feature",
        "paired_without_metadata",
        "duplicate_metadata_rows",
    )
    if payload.get("status") != "complete" or payload.get("errors"):
        raise RuntimeError("Dataset validation manifest is not successful")
    if int(payload.get("paired_graphs", 0)) != EXPECTED_RELEASED_GRAPH_COUNT:
        raise RuntimeError("Dataset manifest does not cover the exact graph release")
    if int(payload.get("unique_metadata_hashes", 0)) != EXPECTED_METADATA_COUNT:
        raise RuntimeError("Dataset manifest does not cover the metadata universe")
    nonzero = {
        key: int(payload.get(key, -1))
        for key in required_zero
        if int(payload.get(key, -1)) != 0
    }
    if nonzero:
        raise RuntimeError(f"Dataset validation contains coverage errors: {nonzero}")
    paired = int(payload["paired_graphs"])
    paired_counts = {
        "feature_files": int(payload.get("feature_files", -1)),
        "adjacency_files": int(payload.get("adjacency_files", -1)),
        "paired_with_metadata": int(payload.get("paired_with_metadata", -1)),
    }
    if any(value != paired for value in paired_counts.values()):
        raise RuntimeError(
            "Dataset validation does not prove one-to-one graph coverage: "
            f"paired={paired}, counts={paired_counts}"
        )
    if int(payload.get("source_shard_count", -1)) != 25:
        raise RuntimeError("Dataset validation does not cover all 25 source shards")
    if int(payload.get("source_shards_verified", -1)) != 25:
        raise RuntimeError("Dataset validation does not verify all source shards")
    if payload.get("extraction_status") != "complete":
        raise RuntimeError("Dataset validation does not prove completed extraction")
    for key in (
        "source_shard_manifest_sha256",
        "source_shard_content_sha256",
        "extraction_log_sha256",
        "available_hash_sha256",
        "metadata_sha256",
    ):
        digest = str(payload.get(key, ""))
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise RuntimeError(f"Dataset validation has no valid {key}")
    return payload


def validate_dataset_inventory(
    data_dir: str | os.PathLike[str],
    metadata_csv: str | os.PathLike[str],
) -> dict[str, Any]:
    """Verify exact feature/adjacency pairing and metadata coverage.

    The check deliberately works from the extracted files rather than trusting
    a precomputed manifest. This keeps the public runner self-contained while
    retaining the complete-corpus gate used by the longitudinal study.
    """
    data_dir = Path(data_dir).resolve()
    metadata_csv = Path(metadata_csv).resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Graph directory not found: {data_dir}")
    if not metadata_csv.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    feature_hashes: set[str] = set()
    adjacency_hashes: set[str] = set()
    for entry in os.scandir(data_dir):
        if not entry.is_file() or not entry.name.endswith(".npz"):
            continue
        name = entry.name.lower()
        if name.endswith("_sparse_matrix.npz"):
            adjacency_hashes.add(name[: -len("_sparse_matrix.npz")])
        else:
            feature_hashes.add(name[:-4])

    metadata_hashes: set[str] = set()
    metadata_rows = 0
    duplicate_metadata_rows = 0
    with metadata_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required_columns = {"hash", "label", "year_month"}
        missing_columns = required_columns - set(reader.fieldnames or ())
        if missing_columns:
            raise RuntimeError(
                f"Metadata CSV is missing required columns: {sorted(missing_columns)}"
            )
        for row in reader:
            hash_id = str(row.get("hash", "")).strip().lower()
            if not hash_id:
                raise RuntimeError("Metadata contains an empty application hash")
            metadata_rows += 1
            if hash_id in metadata_hashes:
                duplicate_metadata_rows += 1
            metadata_hashes.add(hash_id)

    paired = feature_hashes & adjacency_hashes
    feature_without_adjacency = len(feature_hashes - adjacency_hashes)
    adjacency_without_feature = len(adjacency_hashes - feature_hashes)
    paired_without_metadata = len(paired - metadata_hashes)
    errors = []
    if feature_without_adjacency:
        errors.append("features_without_adjacency")
    if adjacency_without_feature:
        errors.append("adjacency_without_features")
    if paired_without_metadata:
        errors.append("paired_graphs_without_metadata")
    if duplicate_metadata_rows:
        errors.append("duplicate_metadata_hashes")
    if len(paired) != EXPECTED_RELEASED_GRAPH_COUNT:
        errors.append("released_graph_count_mismatch")
    if len(metadata_hashes) != EXPECTED_METADATA_COUNT:
        errors.append("metadata_count_mismatch")

    report = {
        "schema_version": 1,
        "status": "failed" if errors else "complete",
        "metadata_sha256": file_sha256(metadata_csv),
        "available_hash_sha256": hashlib.sha256(
            "\n".join(sorted(paired)).encode("ascii")
        ).hexdigest(),
        "feature_files": len(feature_hashes),
        "adjacency_files": len(adjacency_hashes),
        "paired_graphs": len(paired),
        "paired_with_metadata": len(paired & metadata_hashes),
        "feature_without_adjacency": feature_without_adjacency,
        "adjacency_without_feature": adjacency_without_feature,
        "paired_without_metadata": paired_without_metadata,
        "metadata_rows": metadata_rows,
        "unique_metadata_hashes": len(metadata_hashes),
        "metadata_without_pair": len(metadata_hashes - paired),
        "duplicate_metadata_rows": duplicate_metadata_rows,
        "errors": errors,
    }
    if errors:
        raise RuntimeError(f"Dataset inventory validation failed: {report}")
    return report


def git_commit(repo_dir: str | os.PathLike[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_tracked_clean(
    repo_dir: str | os.PathLike[str],
    required_paths: Sequence[str] = (),
) -> bool:
    """Return whether tracked and staged files match HEAD.

    Untracked data/results are intentionally ignored; authoritative code must be
    committed before a run starts.
    """
    try:
        for required_path in required_paths:
            tracked = subprocess.call(
                ["git", "ls-files", "--error-unmatch", required_path],
                cwd=repo_dir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if tracked != 0:
                return False
        unstaged = subprocess.call(
            ["git", "diff", "--quiet", "HEAD", "--"], cwd=repo_dir
        )
        staged = subprocess.call(
            ["git", "diff", "--cached", "--quiet", "HEAD", "--"], cwd=repo_dir
        )
        return unstaged == 0 and staged == 0
    except OSError:
        return False


def build_run_id(config: Mapping[str, Any]) -> str:
    fields = [
        "temporal",
        str(config["protocol"]),
        str(config["method"]),
        str(config["backbone"]),
        str(config["pooling"]),
        f"tr{config['train_start']}-{config['train_end']}",
        f"r{config.get('retention', 'na')}",
        f"s{config['seed']}",
        config_hash(config),
    ]
    return "_".join(fields).replace("/", "-")


def environment_record(repo_dir: str | os.PathLike[str]) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "commit": git_commit(repo_dir),
    }


def write_json_atomic(path: str | os.PathLike[str], payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, target)


def write_manifest(
    path: str | os.PathLike[str],
    config: Mapping[str, Any],
    *,
    repo_dir: str | os.PathLike[str],
    status: str,
    outputs: Mapping[str, Any] | None = None,
) -> None:
    payload = {
        "schema_version": 1,
        "run_id": build_run_id(config),
        "config_hash": config_hash(config),
        "status": status,
        "config": dict(config),
        "environment": environment_record(repo_dir),
        "outputs": dict(outputs or {}),
    }
    write_json_atomic(path, payload)


def validate_score_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        missing = [field for field in REQUIRED_SCORE_FIELDS if field not in row]
        if missing:
            raise ValueError(f"Score row {index} is missing fields: {missing}")
        if int(row["nodes_reduced"]) > int(row["nodes_full"]):
            raise ValueError(f"Score row {index} has more reduced than full nodes")
        if int(row["edges_reduced"]) > int(row["edges_full"]):
            raise ValueError(f"Score row {index} has more reduced than full edges")
        if int(row["tensor_bytes_reduced"]) > int(row["tensor_bytes_full"]):
            raise ValueError(
                f"Score row {index} has more reduced than full tensor bytes"
            )
        score = float(row["score"])
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"Score row {index} has invalid probability {score}")
        normalized.append(dict(row))
    return normalized


def write_score_rows(
    path: str | os.PathLike[str], rows: Iterable[Mapping[str, Any]]
) -> None:
    normalized = validate_score_rows(rows)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(normalized[0].keys()))
        writer.writeheader()
        writer.writerows(normalized)
    os.replace(temporary, target)


def write_jsonl_gzip_atomic(
    path: str | os.PathLike[str], rows: Iterable[Mapping[str, Any]]
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    with temporary.open("wb") as raw_stream:
        with gzip.GzipFile(
            filename="", fileobj=raw_stream, mode="wb", mtime=0
        ) as stream:
            for row in rows:
                line = json.dumps(dict(row), sort_keys=True) + "\n"
                stream.write(line.encode("utf-8"))
    os.replace(temporary, target)


def build_dataset_validation_manifest(
    data_dir: str | os.PathLike[str],
    metadata_csv: str | os.PathLike[str],
    source_shard_manifest: str | os.PathLike[str],
    source_shard_dir: str | os.PathLike[str],
    extraction_log: str | os.PathLike[str],
) -> dict[str, Any]:
    """Build an identity-bound validation record for the released corpus."""
    inventory = validate_dataset_inventory(data_dir, metadata_csv)
    shard_manifest_path = Path(source_shard_manifest).resolve()
    shard_dir = Path(source_shard_dir).resolve()
    extraction_log_path = Path(extraction_log).resolve()
    if not shard_manifest_path.is_file():
        raise FileNotFoundError(
            f"Source shard manifest not found: {shard_manifest_path}"
        )
    if not shard_dir.is_dir():
        raise FileNotFoundError(f"Source shard directory not found: {shard_dir}")
    if not extraction_log_path.is_file():
        raise FileNotFoundError(f"Extraction log not found: {extraction_log_path}")

    with shard_manifest_path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required_columns = {"shard", "bytes", "sha256"}
        missing_columns = required_columns - set(reader.fieldnames or ())
        if missing_columns:
            raise RuntimeError(
                "Source shard manifest is missing required columns: "
                f"{sorted(missing_columns)}"
            )
        shard_rows = list(reader)
    expected_shards = [f"shard_{index:05d}.tar" for index in range(25)]
    observed_shards = [str(row.get("shard", "")) for row in shard_rows]
    if observed_shards != expected_shards:
        raise RuntimeError(
            "Source shard manifest must list the 25 official shards in order"
        )
    if any(int(row.get("bytes", 0)) <= 0 for row in shard_rows):
        raise RuntimeError("Source shard manifest contains an empty shard")

    verified_shards = []
    for row in shard_rows:
        name = str(row["shard"])
        expected_bytes = int(row["bytes"])
        expected_sha256 = str(row["sha256"]).strip().lower()
        if len(expected_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in expected_sha256
        ):
            raise RuntimeError(f"Source shard manifest has invalid SHA-256: {name}")
        shard_path = shard_dir / name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Source shard not found: {shard_path}")
        observed_bytes = shard_path.stat().st_size
        if observed_bytes != expected_bytes:
            raise RuntimeError(
                f"Source shard size mismatch for {name}: "
                f"expected={expected_bytes}, observed={observed_bytes}"
            )
        observed_sha256 = file_sha256(shard_path)
        if observed_sha256 != expected_sha256:
            raise RuntimeError(
                f"Source shard SHA-256 mismatch for {name}: "
                f"expected={expected_sha256}, observed={observed_sha256}"
            )
        verified_shards.append(
            {"shard": name, "bytes": expected_bytes, "sha256": expected_sha256}
        )

    extraction_text = extraction_log_path.read_text()
    extracted_shards = re.findall(
        r"^extracting=([^ ]+) at=", extraction_text, re.MULTILINE
    )
    completed = re.search(r"^completed_at=(.+)$", extraction_text, re.MULTILINE)
    if extracted_shards != expected_shards or completed is None:
        raise RuntimeError("Extraction log does not prove all 25 completed shards")

    return {
        **inventory,
        "validation_code_commit": git_commit(Path(__file__).resolve().parent),
        "source_shard_count": len(shard_rows),
        "source_shards_verified": len(verified_shards),
        "source_shard_manifest_file": shard_manifest_path.name,
        "source_shard_manifest_sha256": file_sha256(shard_manifest_path),
        "source_shard_content_sha256": hashlib.sha256(
            canonical_json({"shards": verified_shards}).encode("utf-8")
        ).hexdigest(),
        "extraction_log_file": extraction_log_path.name,
        "extraction_log_sha256": file_sha256(extraction_log_path),
        "extraction_status": "complete",
        "extraction_completed_at": completed.group(1),
    }


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the dataset validation manifest used by temporal runs"
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--source-shard-manifest", required=True)
    parser.add_argument("--source-shard-dir", required=True)
    parser.add_argument("--extraction-log", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    repo_dir = Path(__file__).resolve().parent
    if not git_tracked_clean(repo_dir, ("evaluation_contract.py",)):
        raise RuntimeError(
            "Dataset validation requires committed evaluation-contract code"
        )
    report = build_dataset_validation_manifest(
        args.data_dir,
        args.metadata_csv,
        args.source_shard_manifest,
        args.source_shard_dir,
        args.extraction_log,
    )
    write_json_atomic(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
