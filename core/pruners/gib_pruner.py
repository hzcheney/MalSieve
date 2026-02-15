"""
Graph Information Bottleneck (GIB) Pruner.

This is the CORE contribution: a learnable graph reduction mechanism
that uses Gumbel-Softmax for differentiable node selection, optimized
via the Information Bottleneck principle.

Key idea:
    - Maximize I(Z; Y): The reduced graph Z should preserve class information Y.
    - Minimize I(G; Z): The reduced graph should be a compressed version of G.
"""

from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from core.pruners.base import BasePruner


class NodeScorer(nn.Module):
    """
    MLP that scores each node's importance for selection.

    Takes node embeddings and outputs a scalar logit per node,
    which is then passed through Gumbel-Softmax for differentiable sampling.

    Optionally applies degree penalty to discourage keeping high-degree nodes
    (library functions like logging utilities that are called by many functions).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 2,
        activation: str = "relu",
        use_degree_penalty: bool = False,
        degree_penalty_alpha: float = 0.5,
    ):
        """
        Args:
            in_channels: Input feature dimension.
            hidden_channels: Hidden layer dimension.
            num_layers: Number of MLP layers.
            activation: Activation function ("relu", "gelu", "leaky_relu").
            use_degree_penalty: If True, penalize high-degree nodes in scoring.
            degree_penalty_alpha: Weight for degree penalty. Higher = stronger penalty.
        """
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.use_degree_penalty = use_degree_penalty
        self.degree_penalty_alpha = degree_penalty_alpha

        layers = []
        current_dim = in_channels

        for i in range(num_layers - 1):
            layers.append(nn.Linear(current_dim, hidden_channels))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "gelu":
                layers.append(nn.GELU())
            elif activation == "leaky_relu":
                layers.append(nn.LeakyReLU(0.2))
            current_dim = hidden_channels

        # Final layer outputs 2 logits (keep, drop) for binary Gumbel-Softmax
        layers.append(nn.Linear(current_dim, 2))

        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        x: Tensor,
        edge_index: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute importance score for each node.

        Args:
            x: Node features [num_nodes, in_channels].
            edge_index: Edge connectivity [2, num_edges]. Required if use_degree_penalty.

        Returns:
            Logits for node selection [num_nodes, 2] (keep, drop).
        """
        logits = self.mlp(x)

        if self.use_degree_penalty and edge_index is not None:
            degrees = self._compute_degrees(edge_index, x.shape[0], x.device)
            degree_penalty = self.degree_penalty_alpha * torch.log(degrees.float() + 1)
            # Subtract penalty from "keep" logit (index 0), effectively encouraging drop
            logits = logits.clone()
            logits[:, 0] = logits[:, 0] - degree_penalty

        return logits

    def _compute_degrees(
        self,
        edge_index: Tensor,
        num_nodes: int,
        device: torch.device,
    ) -> Tensor:
        """Compute total degree (in + out) for each node."""
        degrees = torch.zeros(num_nodes, device=device)

        if edge_index.numel() == 0:
            return degrees

        src = edge_index[0]
        dst = edge_index[1]

        # Out-degree
        degrees.scatter_add_(0, src, torch.ones_like(src, dtype=degrees.dtype))
        # In-degree
        degrees.scatter_add_(0, dst, torch.ones_like(dst, dtype=degrees.dtype))

        return degrees


class GIBPruner(BasePruner):
    """
    Graph Information Bottleneck Pruner.

    Uses Gumbel-Softmax to learn a differentiable node selection mask
    that maximizes downstream task performance while minimizing graph size.

    Supports degree penalty to discourage keeping high-degree nodes (library functions).

    Reference:
        - Gumbel-Softmax: https://arxiv.org/abs/1611.01144
        - Information Bottleneck: https://arxiv.org/abs/1503.02406
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 2,
        temperature: float = 1.0,
        hard: bool = False,
        prior_channels: int = 0,
        use_degree_penalty: bool = False,
        degree_penalty_alpha: float = 0.5,
        min_retention_ratio: float = 0.2,
        use_topk_retention: bool = True,
    ):
        """
        Args:
            in_channels: Input node feature dimension.
            hidden_channels: Hidden dimension for scorer MLP.
            num_layers: Number of layers in scorer MLP.
            temperature: Gumbel-Softmax temperature (lower = more discrete).
            hard: If True, use straight-through estimator for hard sampling.
            prior_channels: Number of prior feature channels (e.g., reachability scores).
                           If > 0, prior features are concatenated to node features.
            use_degree_penalty: If True, penalize high-degree nodes in scoring.
            degree_penalty_alpha: Weight for degree penalty (default 0.5).
            min_retention_ratio: Minimum fraction of nodes to retain (0.0-1.0).
                               Prevents over-pruning. Default 0.2 (keep at least 20%).
            use_topk_retention: If True, use Top-K retention based on prior features
                               (reachability scores) to ensure critical nodes are kept.
        """
        super().__init__(name="gib", learnable=True)
        self.temperature = temperature
        self.hard = hard
        self.prior_channels = prior_channels
        self.use_degree_penalty = use_degree_penalty
        self.degree_penalty_alpha = degree_penalty_alpha
        self.min_retention_ratio = min_retention_ratio
        self.use_topk_retention = use_topk_retention

        # Node importance scorer
        scorer_input_dim = in_channels + prior_channels
        self.scorer = NodeScorer(
            in_channels=scorer_input_dim,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            use_degree_penalty=use_degree_penalty,
            degree_penalty_alpha=degree_penalty_alpha,
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
        prior_features: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute differentiable node selection mask using Gumbel-Softmax.

        Args:
            x: Node features [num_nodes, in_channels].
            edge_index: Edge connectivity [2, num_edges].
            batch: Batch assignment [num_nodes], or None for single graph.
            prior_features: Optional prior features [num_nodes, prior_channels].
                           E.g., reachability scores from sensitive API analysis.
                           Must match prior_channels specified in __init__.

        Returns:
            Tuple of:
                - node_mask: Soft/hard selection mask [num_nodes].
                - edge_mask: Derived from node_mask [num_edges].
                - aux_loss: Sparsity regularization loss (scalar).
        """
        if prior_features is not None:
            if self.prior_channels == 0:
                raise ValueError(
                    "prior_features provided but prior_channels=0. "
                    "Initialize GIBPruner with prior_channels > 0."
                )
            scorer_input = torch.cat([x, prior_features], dim=-1)
        else:
            if self.prior_channels > 0:
                zeros = torch.zeros(
                    x.shape[0], self.prior_channels,
                    dtype=x.dtype, device=x.device
                )
                scorer_input = torch.cat([x, zeros], dim=-1)
            else:
                scorer_input = x

        # Pass edge_index for degree penalty computation if enabled
        logits = self.scorer(scorer_input, edge_index)  # [num_nodes, 2]

        # Output: [num_nodes, 2] where [:, 0] = keep probability
        soft_decisions = F.gumbel_softmax(
            logits,
            tau=self.temperature,
            hard=self.hard,
            dim=-1
        )

        # Node mask is the "keep" probability (first column)
        node_mask = soft_decisions[:, 0]  # [num_nodes]

        if self.use_topk_retention and self.min_retention_ratio > 0:
            node_mask = self._apply_topk_retention(
                node_mask, prior_features, batch
            )

        # An edge is kept if both its endpoints are kept
        edge_mask = self._derive_edge_mask(node_mask, edge_index)

        # Mean of node keep probabilities = expected proportion of kept nodes
        aux_loss = node_mask.mean()

        return node_mask, edge_mask, aux_loss

    def _apply_topk_retention(
        self,
        node_mask: Tensor,
        prior_features: Optional[Tensor],
        batch: Optional[Tensor],
    ) -> Tensor:
        """
        Apply Top-K retention to ensure minimum node retention.

        Uses prior features (reachability scores) to prioritize which nodes
        to retain when the learned mask would prune too aggressively.

        Args:
            node_mask: Learned node selection mask [num_nodes].
            prior_features: Prior features like reachability [num_nodes, prior_channels].
            batch: Batch assignment [num_nodes].

        Returns:
            Adjusted node_mask with Top-K retention applied.
        """
        num_nodes = node_mask.shape[0]
        min_keep = max(1, int(num_nodes * self.min_retention_ratio))

        if prior_features is not None and prior_features.shape[0] == num_nodes:
            # Use reachability as priority for retention
            # Higher reachability = higher priority to keep
            priority_scores = prior_features.squeeze(-1) if prior_features.dim() > 1 else prior_features
        else:
            # Fall back to learned mask as priority
            priority_scores = node_mask

        # Per-graph Top-K retention (if batched)
        if batch is not None:
            adjusted_mask = node_mask.clone()
            unique_batches = batch.unique()

            for b in unique_batches:
                batch_mask = (batch == b)
                batch_indices = batch_mask.nonzero(as_tuple=True)[0]
                batch_size = batch_indices.shape[0]
                batch_min_keep = max(1, int(batch_size * self.min_retention_ratio))

                batch_priorities = priority_scores[batch_indices]
                batch_node_mask = node_mask[batch_indices]

                # Find top-k indices by priority
                _, topk_indices = torch.topk(
                    batch_priorities, min(batch_min_keep, batch_size)
                )

                # Boost the mask for top-k nodes
                boost = torch.zeros_like(batch_node_mask)
                boost[topk_indices] = 1.0

                # Soft combination: max of learned mask and retention boost
                boosted_mask = torch.maximum(batch_node_mask, boost * batch_priorities[topk_indices].max())
                adjusted_mask[batch_indices] = boosted_mask
        else:
            # Single graph case
            _, topk_indices = torch.topk(
                priority_scores, min(min_keep, num_nodes)
            )

            adjusted_mask = node_mask.clone()
            retention_floor = torch.zeros_like(node_mask)
            retention_floor[topk_indices] = priority_scores[topk_indices].clamp(min=0.5)

            # Take maximum of learned mask and retention floor
            adjusted_mask = torch.maximum(adjusted_mask, retention_floor)

        return adjusted_mask

    def _derive_edge_mask(
        self,
        node_mask: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        """
        Derive edge mask from node mask.

        An edge is kept only if both its source and target nodes are kept.

        Args:
            node_mask: Node selection mask [num_nodes].
            edge_index: Edge connectivity [2, num_edges].

        Returns:
            Edge mask [num_edges].
        """
        src_nodes = edge_index[0]  # [num_edges]
        dst_nodes = edge_index[1]  # [num_edges]
        
        # Edge is kept if both endpoints are kept
        # Using multiplication for differentiable AND operation
        edge_mask = node_mask[src_nodes] * node_mask[dst_nodes]
        
        return edge_mask

    def anneal_temperature(self, decay: float = 0.99, min_temp: float = 0.1):
        """
        Anneal the Gumbel-Softmax temperature during training.

        Called at the end of each epoch to gradually make sampling more discrete.

        Args:
            decay: Multiplicative decay factor.
            min_temp: Minimum temperature to prevent collapse.
        """
        self.temperature = max(self.temperature * decay, min_temp)

    def __repr__(self) -> str:
        return (
            f"GIBPruner(temperature={self.temperature:.3f}, "
            f"hard={self.hard}, min_retention={self.min_retention_ratio:.2f}, "
            f"topk={self.use_topk_retention})"
        )
