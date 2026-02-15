# MalSieve

A data-centric framework serving as the standard, best-practice pipeline for scalable graph-based malware analysis. MalSieve systematically reduces graph size by learning **task-aware node retention masks**, acting as a universal pre-processor that preserves semantic equivalence. This significantly lowers the barrier for training Graph Neural Networks (GNNs) and facilitates efficient analysis on large-scale security datasets.

Evaluation on the [HiGraph](https://huggingface.co/datasets/hzcheney/Hi-Graph) benchmark confirms our pipeline reduces computational overhead by **99%** without sacrificing detection performance, establishing a new baseline for scalable graph learning.

## Prerequisites

1.  **Download** preprocessed features from [Hugging Face](https://huggingface.co/datasets/hzcheney/Hi-Graph/tree/main/processed_features).
2.  **Extract** the downloaded `.tar` files. You can use the following parallel command (replace `/scratch/$USER/npz_data` with your target directory and `/scratch/$USER/npz_shards/*.tar` with your download path):

    ```bash
    parallel -j 8 "tar -xf {} -C /scratch/$USER/npz_data" ::: /scratch/$USER/npz_shards/*.tar
    ```

### Data format

Each graph is stored as two NPZ files:

- `{hash}.npz` — node features `x` (N x 128, float32) + one-hot label `y`
- `{hash}_sparse_matrix.npz` — scipy CSR sparse adjacency (N x N)

A metadata CSV (`HIGRAPH_JSON_LABEL.csv`) maps each hash to its label
(`benign`/`malware`) and `year_month` (e.g., `2012-06`).

## Usage

All commands assume you are in the repo root.

```bash
# FullData baseline
uv run python run_drift_eval.py \
    --data_dir /path/to/npz_data \
    --metadata_csv /path/to/HIGRAPH_JSON_LABEL.csv \
    --method full \
    --classifier GIN GCN GAT \
    --seeds 42 123 \
    --device cuda:0

# MalSieve (ours)
uv run python run_drift_eval.py \
    --data_dir /path/to/npz_data \
    --metadata_csv /path/to/HIGRAPH_JSON_LABEL.csv \
    --method malsieve \
    --classifier GIN GCN GAT \
    --seeds 42 123 456 789 \
    --beta 0.01 --retention 0.3 \
    --device cuda:0
```

## File Structure

```
MalSieve/
  run_drift_eval.py        # Main orchestration script
  data_loader.py           # HiGraphNPZDataset loader
  split_manager.py         # Temporal split management
  classifiers.py           # GCN/GIN/GAT classifiers + train/eval protocol
  metrics.py               # F1, AUC, reduction stats, seed aggregation
  runners/
    runner_malsieve.py     # MalSieve GIB pruner pipeline
  core/
    pruners/
      base.py              # BasePruner abstract class
      gib_pruner.py        # GIBPruner + NodeScorer (Gumbel-Softmax selection)
    losses/
      ib_loss.py           # Information Bottleneck loss
```
