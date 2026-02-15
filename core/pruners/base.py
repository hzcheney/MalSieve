from abc import ABC, abstractmethod
from typing import Tuple, Optional

import torch
import torch.nn as nn
from torch import Tensor


class BasePruner(nn.Module, ABC):
    """
    Abstract base class for graph pruning algorithms.

    All pruners must implement the forward() method that takes graph data
    and returns masks indicating which nodes/edges to keep.

    Attributes:
        name: Identifier for this pruner type.
        learnable: Whether this pruner has trainable parameters.
    """

    def __init__(self, name: str = "base", learnable: bool = False):
        super().__init__()
        self.name = name
        self.learnable = learnable

    @abstractmethod
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute node and edge masks for graph reduction.

        Args:
            x: Node feature matrix of shape [num_nodes, num_features].
            edge_index: Graph connectivity in COO format [2, num_edges].
            batch: Batch vector mapping nodes to graphs [num_nodes].
                   None for single graph input.

        Returns:
            Tuple containing:
                - node_mask: Binary/soft mask for nodes [num_nodes].
                - edge_mask: Binary/soft mask for edges [num_edges].
                - aux_loss: Auxiliary loss (e.g., sparsity regularization).
                            Return torch.tensor(0.0) if not applicable.
        """
        raise NotImplementedError("Subclasses must implement forward()")

    def apply_mask(
        self,
        x: Tensor,
        edge_index: Tensor,
        node_mask: Tensor,
        edge_mask: Optional[Tensor] = None,
        threshold: float = 0.5,
        batch: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """
        Apply computed masks to the graph with hard thresholding.

        Performs actual node/edge removal (not soft weighting) by:
        1. Thresholding node mask to get binary keep decisions
        2. Filtering node features to keep only selected nodes
        3. Remapping edge indices to the new node numbering
        4. Filtering edges whose endpoints were removed

        Args:
            x: Node features [num_nodes, num_features].
            edge_index: Edge connectivity [2, num_edges].
            node_mask: Node selection mask [num_nodes], values in [0, 1].
            edge_mask: Optional edge mask [num_edges]. If None, derived from node_mask.
            threshold: Threshold for converting soft mask to hard mask.
            batch: Optional batch vector [num_nodes]. If provided, also remapped.

        Returns:
            Tuple of (masked_x, masked_edge_index, masked_batch).
            masked_batch is None if input batch was None.
        """
        hard_node_mask = (node_mask > threshold).bool()
        keep_indices = hard_node_mask.nonzero(as_tuple=True)[0]
        num_kept = keep_indices.shape[0]

        # Handle edge case: no nodes kept
        if num_kept == 0:
            empty_x = x[:0]  # Empty tensor with correct feature dim
            empty_edge_index = torch.zeros((2, 0), dtype=edge_index.dtype, device=edge_index.device)
            empty_batch = None if batch is None else torch.zeros(0, dtype=batch.dtype, device=batch.device)
            return empty_x, empty_edge_index, empty_batch

        masked_x = x[keep_indices]

        # Nodes not kept map to -1
        node_mapping = torch.full((x.shape[0],), -1, dtype=torch.long, device=x.device)
        node_mapping[keep_indices] = torch.arange(num_kept, device=x.device)

        src_nodes = edge_index[0]
        dst_nodes = edge_index[1]

        # An edge is kept if both endpoints are kept
        src_kept = hard_node_mask[src_nodes]
        dst_kept = hard_node_mask[dst_nodes]
        edge_keep_mask = src_kept & dst_kept

        if edge_mask is not None:
            hard_edge_mask = (edge_mask > threshold).bool()
            edge_keep_mask = edge_keep_mask & hard_edge_mask

        kept_src = src_nodes[edge_keep_mask]
        kept_dst = dst_nodes[edge_keep_mask]
        masked_edge_index = torch.stack([
            node_mapping[kept_src],
            node_mapping[kept_dst]
        ], dim=0)

        masked_batch = None
        if batch is not None:
            masked_batch = batch[keep_indices]

        return masked_x, masked_edge_index, masked_batch

    def get_reduction_stats(
        self,
        node_mask: Tensor,
        edge_mask: Tensor,
        original_num_nodes: int,
        original_num_edges: int,
    ) -> dict:
        """
        Compute reduction statistics for logging.

        Returns:
            Dictionary with keys:
                - node_reduction_rate: 1 - (kept_nodes / original_nodes)
                - edge_reduction_rate: 1 - (kept_edges / original_edges)
                - kept_nodes: Number of nodes kept
                - kept_edges: Number of edges kept
        """
        kept_nodes = node_mask.sum().item()
        kept_edges = edge_mask.sum().item()

        return {
            "node_reduction_rate": 1.0 - (kept_nodes / original_num_nodes),
            "edge_reduction_rate": 1.0 - (kept_edges / original_num_edges),
            "kept_nodes": int(kept_nodes),
            "kept_edges": int(kept_edges),
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, learnable={self.learnable})"
