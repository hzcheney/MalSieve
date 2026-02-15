import os
import json
import logging
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def parse_year(year_month: str) -> int:
    """Extract year from 'YYYY-MM' string."""
    return int(year_month.split("-")[0])


class SplitManager:
    """Manage train/val/test temporal splits for drift evaluation.

    Args:
        metadata_df: DataFrame with columns [hash, label, year_month, binary_label].
        cache_dir: Directory to cache split indices for reproducibility.
        seed: Random seed.
    """

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        cache_dir: str = "cache",
        seed: int = 42,
    ):
        self.df = metadata_df.copy()
        self.cache_dir = cache_dir
        self.seed = seed
        os.makedirs(cache_dir, exist_ok=True)

        self._hash_to_label: Dict[str, int] = {}
        self._hash_to_ym: Dict[str, str] = {}
        for _, row in self.df.iterrows():
            h = row["hash"]
            self._hash_to_label[h] = int(row["binary_label"])
            self._hash_to_ym[h] = row["year_month"]

    def _try_load_cache(self, cache_key: str) -> Optional[Dict]:
        """Load cached split from disk if available."""
        path = os.path.join(self.cache_dir, f"{cache_key}.json")
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return None

    def _save_cache(self, cache_key: str, split_dict: Dict):
        """Save split to cache."""
        path = os.path.join(self.cache_dir, f"{cache_key}.json")
        with open(path, "w") as f:
            json.dump(split_dict, f)

    def get_task1b_split(
        self,
        available_hashes: List[str],
        train_year_start: int = 2012,
        train_year_end: int = 2020,
        test_year_start: int = 2021,
        test_year_end: int = 2022,
    ) -> Tuple[List[str], List[str], List[str]]:
        """Temporal split.

        Train: [train_year_start, train_year_end] (with 10% held out as val)
        Test:  [test_year_start, test_year_end]

        Args:
            available_hashes: List of hash IDs with loaded graphs.
            train_year_start: First year of training range (inclusive).
            train_year_end: Last year of training range (inclusive).
            test_year_start: First year of test range (inclusive).
            test_year_end: Last year of test range (inclusive).

        Returns:
            (train_hashes, val_hashes, test_hashes)
        """
        cache_key = (
            f"task1b_seed{self.seed}_n{len(available_hashes)}"
            f"_tr{train_year_start}-{train_year_end}"
            f"_te{test_year_start}-{test_year_end}"
        )
        cached = self._try_load_cache(cache_key)
        if cached is not None:
            logger.info("Loaded task1b split from cache")
            return cached["train"], cached["val"], cached["test"]

        rng = np.random.RandomState(self.seed)
        train_pool, test_h = [], []

        for h in available_hashes:
            ym = self._hash_to_ym.get(h, "")
            year = parse_year(ym) if ym else None
            if year is None:
                train_pool.append(h)
            elif train_year_start <= year <= train_year_end:
                train_pool.append(h)
            elif test_year_start <= year <= test_year_end:
                test_h.append(h)

        logger.info(
            "Task 1b temporal: train years [%d-%d] → %d, test years [%d-%d] → %d",
            train_year_start, train_year_end, len(train_pool),
            test_year_start, test_year_end, len(test_h),
        )

        # Hold out 10% of train_pool as validation (stratified)
        groups: Dict[int, List[str]] = defaultdict(list)
        for h in train_pool:
            groups[self._hash_to_label.get(h, 0)].append(h)

        train_h, val_h = [], []
        for label, hashes in groups.items():
            perm = rng.permutation(len(hashes)).tolist()
            shuffled = [hashes[i] for i in perm]
            n = len(shuffled)
            val_count = max(1, int(n * 0.1))
            val_h.extend(shuffled[:val_count])
            train_h.extend(shuffled[val_count:])

        rng.shuffle(train_h)
        rng.shuffle(val_h)
        rng.shuffle(test_h)

        split = {"train": train_h, "val": val_h, "test": test_h}
        self._save_cache(cache_key, split)
        logger.info(
            "Task 1b split: train=%d, val=%d, test=%d",
            len(train_h), len(val_h), len(test_h),
        )
        return train_h, val_h, test_h

    def get_year_month_distribution(
        self,
        hashes: List[str],
    ) -> Dict[str, int]:
        """Get distribution of hashes by year_month for diagnostics."""
        counts: Dict[str, int] = defaultdict(int)
        for h in hashes:
            ym = self._hash_to_ym.get(h, "unknown")
            counts[ym] += 1
        return dict(sorted(counts.items()))
