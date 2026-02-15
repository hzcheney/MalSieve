import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class IBLoss(nn.Module):
    """
    Combined loss for Information Bottleneck graph reduction.

    Loss = CrossEntropy(pred, target) + beta * Compression(mask)

    where Compression is approximated by the mean of the selection mask.
    """

    def __init__(
        self,
        beta: float = 0.01,
        sparsity_target: float = 0.3,
        sparsity_weight: float = 0.0,
    ):
        """
        Args:
            beta: Weight for compression term. Higher = more compression.
            sparsity_target: Target fraction of nodes to keep (for regularization).
            sparsity_weight: Additional weight for sparsity regularization.
                             If > 0, adds penalty for deviation from target.
        """
        super().__init__()
        self.beta = beta
        self.sparsity_target = sparsity_target
        self.sparsity_weight = sparsity_weight

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        node_mask: Tensor,
        aux_loss: Tensor = None,
    ) -> dict:
        """
        Compute the IB loss.

        Args:
            pred: Class predictions [batch_size, num_classes].
            target: Ground truth labels [batch_size].
            node_mask: Node selection mask [num_nodes] in range [0, 1].
            aux_loss: Additional auxiliary loss from pruner (optional).

        Returns:
            Dictionary containing:
                - total_loss: Combined loss for backprop.
                - cls_loss: Classification loss only.
                - compress_loss: Compression loss only.
                - sparsity: Actual sparsity (mean of mask).
        """
        # Term 1: Classification loss (maximize I(Z; Y))
        cls_loss = F.cross_entropy(pred, target)

        # Term 2: Compression loss (minimize I(G; Z))
        # Approximated by the expected number of kept nodes
        compress_loss = node_mask.mean()

        # Optional: Sparsity regularization to hit target
        sparsity_reg = torch.tensor(0.0, device=pred.device)
        if self.sparsity_weight > 0:
            # Penalize deviation from target sparsity
            sparsity_reg = self.sparsity_weight * (
                compress_loss - self.sparsity_target
            ).pow(2)

        # Combine losses
        total_loss = cls_loss + self.beta * compress_loss + sparsity_reg

        if aux_loss is not None:
            total_loss = total_loss + aux_loss

        return {
            "total_loss": total_loss,
            "cls_loss": cls_loss,
            "compress_loss": compress_loss,
            "sparsity": compress_loss.detach(),  # For logging
        }

    def __repr__(self) -> str:
        return (
            f"IBLoss(beta={self.beta}, "
            f"sparsity_target={self.sparsity_target})"
        )
