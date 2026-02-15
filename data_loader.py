"""
Data loader for Hi-Graph NPZ dataset.

Loads per-graph NPZ files (node features + sparse adjacency) from disk
and converts to PyG Data objects.

Data format per graph:
  - {hash}.npz: Contains 'x' (N x 128, float32) and 'y' (one-hot label)
  - {hash}_sparse_matrix.npz: Scipy CSR sparse adjacency (N x N)
"""

import os
import logging
from typing import List, Optional, Tuple, Dict
from multiprocessing import Pool
from functools import partial

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from tqdm import tqdm
from torch_geometric.data import Data

logger = logging.getLogger(__name__)

DEFAULT_CSV_PATH = None


def _load_single_graph_np(
    hash_id: str,
    data_dir: str,
    max_nodes: int,
) -> Optional[Dict]:
    """Load a single graph from NPZ files as numpy arrays.

    Returns:
        Dict with 'x', 'edge_index', 'label', 'hash' or None on failure.
    """
    feat_path = os.path.join(data_dir, f"{hash_id}.npz")
    adj_path = os.path.join(data_dir, f"{hash_id}_sparse_matrix.npz")

    if not os.path.exists(feat_path) or not os.path.exists(adj_path):
        return None

    try:
        feat_data = np.load(feat_path)
        x = feat_data["x"]  # (N, 128)
        y_onehot = feat_data["y"]  # one-hot label

        adj = sp.load_npz(adj_path)  # CSR sparse (N, N)

        # Skip graphs exceeding max_nodes
        if x.shape[0] > max_nodes:
            return None

        adj = adj.tocoo()
        mask = adj.row != adj.col
        row = adj.row[mask].astype(np.int64)
        col = adj.col[mask].astype(np.int64)

        edge_index = np.stack([row, col], axis=0)
        label = int(np.argmax(y_onehot))

        return {
            "x": x.astype(np.float32),
            "edge_index": edge_index,
            "label": label,
            "hash": hash_id,
        }

    except Exception as e:
        logger.warning("Failed to load graph %s: %s", hash_id, e)
        return None


def _np_to_pyg(raw: Dict) -> Data:
    """Convert numpy dict from _load_single_graph_np to PyG Data."""
    data = Data(
        x=torch.from_numpy(raw["x"]),
        edge_index=torch.from_numpy(raw["edge_index"]),
        y=torch.tensor(raw["label"], dtype=torch.long),
    )
    data.hash = raw["hash"]
    return data


class HiGraphNPZDataset:
    """Load Hi-Graph NPZ files and convert to PyG Data objects.

    Args:
        data_dir: Directory containing NPZ files.
        metadata_csv: Path to HIGRAPH_JSON_LABEL.csv.
        max_nodes: Skip graphs with more nodes than this.
    """

    def __init__(
        self,
        data_dir: str,
        metadata_csv: str = DEFAULT_CSV_PATH,
        max_nodes: int = 46000,
    ):
        self.data_dir = data_dir
        self.max_nodes = max_nodes

        # Load metadata CSV → {hash: (label_str, year_month)}
        self.metadata_df = pd.read_csv(metadata_csv)
        self.metadata_df["hash"] = (
            self.metadata_df["hash"].astype(str).str.strip().str.lower()
        )
        self.metadata_df["year_month"] = (
            self.metadata_df["year_month"].astype(str).str.strip()
        )

        self._hash_to_meta: Dict[str, Tuple[str, str]] = {}
        for _, row in self.metadata_df.iterrows():
            h = row["hash"]
            self._hash_to_meta[h] = (row["label"], row["year_month"])

        # Scan data_dir to find available hashes (those with both files)
        self._available_hashes: List[str] = []
        self._scan_available()

        logger.info(
            "HiGraphNPZDataset: %d available graphs (of %d in CSV)",
            len(self._available_hashes),
            len(self.metadata_df),
        )

    def _scan_available(self):
        """Scan data_dir for hashes that have both NPZ files."""
        seen = set()
        all_files = os.listdir(self.data_dir)
        for fname in tqdm(all_files, desc="Scanning NPZ files", unit="file"):
            if fname.endswith(".npz") and not fname.endswith(
                "_sparse_matrix.npz"
            ):
                h = fname[:-4]  # strip .npz
                adj_path = os.path.join(
                    self.data_dir, f"{h}_sparse_matrix.npz"
                )
                if os.path.exists(adj_path) and h in self._hash_to_meta:
                    seen.add(h)

        self._available_hashes = sorted(seen)

    def load_graph(self, hash_id: str) -> Optional[Data]:
        """Load a single graph by hash ID.

        Returns PyG Data with attributes:
            x: [N, 128] node features
            edge_index: [2, E] edges (no self-loops)
            y: scalar binary label (0=benign, 1=malware)
            hash: str hash identifier
            year_month: str temporal metadata
        """
        raw = _load_single_graph_np(hash_id, self.data_dir, self.max_nodes)
        if raw is None:
            return None
        data = _np_to_pyg(raw)
        if hash_id in self._hash_to_meta:
            label_str, ym = self._hash_to_meta[hash_id]
            data.y = torch.tensor(
                0 if label_str == "benign" else 1, dtype=torch.long
            )
            data.year_month = ym
        return data

    def load_graphs_parallel(
        self,
        hash_list: List[str],
        num_workers: int = 8,
    ) -> List[Data]:
        """Load multiple graphs in parallel.

        Args:
            hash_list: List of hash IDs to load.
            num_workers: Number of parallel workers.

        Returns:
            List of successfully loaded Data objects.
        """
        loader_fn = partial(
            _load_single_graph_np,
            data_dir=self.data_dir,
            max_nodes=self.max_nodes,
        )

        raw_results: List[Dict] = []
        if num_workers <= 1:
            for h in tqdm(hash_list, desc="Loading graphs", unit="graph"):
                r = loader_fn(h)
                if r is not None:
                    raw_results.append(r)
        else:
            with Pool(num_workers) as pool:
                for r in tqdm(
                    pool.imap_unordered(loader_fn, hash_list),
                    total=len(hash_list),
                    desc="Loading graphs",
                    unit="graph",
                ):
                    if r is not None:
                        raw_results.append(r)

        # Post-process: convert numpy → torch and assign metadata labels
        loaded = []
        for raw in tqdm(raw_results, desc="Converting to PyG", unit="graph"):
            data = _np_to_pyg(raw)
            h = raw["hash"]
            if h in self._hash_to_meta:
                label_str, ym = self._hash_to_meta[h]
                data.y = torch.tensor(
                    0 if label_str == "benign" else 1, dtype=torch.long
                )
                data.year_month = ym
            loaded.append(data)

        logger.info(
            "Loaded %d / %d graphs (%d failed)",
            len(loaded), len(hash_list), len(hash_list) - len(loaded),
        )
        return loaded

    def get_all_metadata(self) -> pd.DataFrame:
        """Return metadata DataFrame for splitting (no graph loading)."""
        available_set = set(self._available_hashes)
        df = self.metadata_df[
            self.metadata_df["hash"].isin(available_set)
        ].copy()
        df["binary_label"] = df["label"].apply(
            lambda x: 0 if x == "benign" else 1
        )
        return df

    @property
    def available_hashes(self) -> List[str]:
        return list(self._available_hashes)

    def __len__(self) -> int:
        return len(self._available_hashes)


