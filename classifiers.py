"""
Unified GCN/GIN/GAT classifiers for graph classification.

Provides a unified create_classifier() factory and a train/eval protocol
with early stopping on validation F1-macro.
"""

import copy
import logging
from typing import Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch_geometric.nn import (
    GCNConv,
    GINConv,
    GATConv,
    global_mean_pool,
    global_add_pool,
)
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model Definitions
# ---------------------------------------------------------------------------

class GraphGCN(nn.Module):
    """GCN for graph classification. Follows GC-Bench GCN pattern."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 3,
        dropout: float = 0.5,
        pooling: str = "mean",
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden_dim))
        self.norms.append(nn.BatchNorm1d(hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(nn.BatchNorm1d(hidden_dim))
        self.project = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout
        self.pooling = pooling

    def forward(self, edge_index, x, batch, edge_weight=None):
        for i in range(len(self.convs)):
            x = self.convs[i](x, edge_index, edge_weight)
            x = self.norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        if self.pooling == "mean":
            x = global_mean_pool(x, batch)
        else:
            x = global_add_pool(x, batch)
        return self.project(x)

    def embed(self, edge_index, x, batch, edge_weight=None):
        """Return embeddings before final projection."""
        for i in range(len(self.convs)):
            x = self.convs[i](x, edge_index, edge_weight)
            x = self.norms[i](x)
            x = F.relu(x)
        if self.pooling == "mean":
            x = global_mean_pool(x, batch)
        else:
            x = global_add_pool(x, batch)
        return x


class GraphGIN(nn.Module):
    """GIN for graph classification. Follows GC-Bench G_GIN pattern."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 3,
        dropout: float = 0.5,
        pooling: str = "mean",
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.convs.append(
            GINConv(nn.Linear(in_dim, hidden_dim), train_eps=True)
        )
        self.norms.append(nn.BatchNorm1d(hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(
                GINConv(nn.Linear(hidden_dim, hidden_dim), train_eps=True)
            )
            self.norms.append(nn.BatchNorm1d(hidden_dim))
        self.project = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout
        self.pooling = pooling

    def forward(self, edge_index, x, batch, edge_weight=None):
        for i in range(len(self.convs) - 1):
            x = self.convs[i](x, edge_index, edge_weight)
            x = self.norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index, edge_weight)
        if self.pooling == "mean":
            x = global_mean_pool(x, batch)
        else:
            x = global_add_pool(x, batch)
        return self.project(x)

    def embed(self, edge_index, x, batch, edge_weight=None):
        for i in range(len(self.convs) - 1):
            x = self.convs[i](x, edge_index, edge_weight)
            x = self.norms[i](x)
            x = F.relu(x)
        x = self.convs[-1](x, edge_index, edge_weight)
        if self.pooling == "mean":
            x = global_mean_pool(x, batch)
        else:
            x = global_add_pool(x, batch)
        return x


class GraphGAT(nn.Module):
    """Multi-head GAT for graph classification.

    Same structure as GCN/GIN: multi-layer conv + BatchNorm + pooling + linear.
    Uses multi-head attention; output heads are concatenated (except last layer).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 3,
        dropout: float = 0.5,
        pooling: str = "mean",
        heads: int = 4,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        # First layer: in_dim → hidden_dim (heads concatenated)
        self.convs.append(GATConv(in_dim, hidden_dim // heads, heads=heads))
        self.norms.append(nn.BatchNorm1d(hidden_dim))

        # Middle layers: hidden_dim → hidden_dim
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_dim, hidden_dim // heads, heads=heads)
            )
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        # Last conv layer: single head output
        if num_layers > 1:
            self.convs.append(GATConv(hidden_dim, hidden_dim, heads=1))
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        self.project = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout
        self.pooling = pooling

    def forward(self, edge_index, x, batch, edge_weight=None):
        for i in range(len(self.convs)):
            x = self.convs[i](x, edge_index)
            x = self.norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        if self.pooling == "mean":
            x = global_mean_pool(x, batch)
        else:
            x = global_add_pool(x, batch)
        return self.project(x)

    def embed(self, edge_index, x, batch, edge_weight=None):
        for i in range(len(self.convs)):
            x = self.convs[i](x, edge_index)
            x = self.norms[i](x)
            x = F.relu(x)
        if self.pooling == "mean":
            x = global_mean_pool(x, batch)
        else:
            x = global_add_pool(x, batch)
        return x


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_classifier(
    arch: str,
    in_dim: int = 128,
    hidden_dim: int = 256,
    out_dim: int = 2,
    num_layers: int = 3,
    dropout: float = 0.5,
    pooling: str = "mean",
) -> nn.Module:
    """Create a graph classifier by architecture name.

    Args:
        arch: One of 'GCN', 'GIN', 'GAT'.
        in_dim: Input feature dimension (default 128).
        hidden_dim: Hidden layer dimension.
        out_dim: Number of output classes.
        num_layers: Number of graph conv layers.
        dropout: Dropout rate.
        pooling: 'mean' or 'sum' global pooling.

    Returns:
        nn.Module instance.
    """
    arch = arch.upper()
    if arch == "GCN":
        return GraphGCN(in_dim, hidden_dim, out_dim, num_layers, dropout, pooling)
    elif arch == "GIN":
        return GraphGIN(in_dim, hidden_dim, out_dim, num_layers, dropout, pooling)
    elif arch == "GAT":
        return GraphGAT(in_dim, hidden_dim, out_dim, num_layers, dropout, pooling)
    else:
        raise ValueError(f"Unknown architecture: {arch}")


# ---------------------------------------------------------------------------
# Training Protocol
# ---------------------------------------------------------------------------

def train_classifier(
    model: nn.Module,
    train_data: List[Data],
    val_data: List[Data],
    device: str = "cuda",
    epochs: int = 200,
    lr: float = 0.001,
    weight_decay: float = 5e-4,
    patience: int = 5,
    batch_size: int = 512,
    class_weights: Optional[torch.Tensor] = None,
) -> nn.Module:
    """Train a graph classifier with early stopping on val F1-macro.

    Args:
        model: PyG graph classifier.
        train_data: Training Data objects.
        val_data: Validation Data objects.
        device: Device string.
        epochs: Max training epochs.
        lr: Learning rate.
        weight_decay: L2 regularization.
        patience: Early stopping patience on val F1-macro.
        batch_size: Mini-batch size.
        class_weights: Optional class weights for CE loss.

    Returns:
        Best model (by val F1-macro).
    """
    from metrics import compute_metrics

    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=50, gamma=0.5
    )

    use_cuda = "cuda" in device
    loader_kwargs = dict(
        num_workers=4,
        pin_memory=use_cuda,
        persistent_workers=True,
    )
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, **loader_kwargs,
    )
    val_loader = DataLoader(
        val_data, batch_size=1024, shuffle=False, **loader_kwargs,
    )

    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    logger.info(
        "Training: %s | train=%d val=%d | bs=%d lr=%.4f epochs=%d patience=%d",
        model.__class__.__name__, len(train_data), len(val_data),
        batch_size, lr, epochs, patience,
    )

    best_val_f1 = -1.0
    best_state = None
    wait = 0

    epoch_bar = tqdm(range(epochs), desc="Training", unit="epoch")
    for epoch in epoch_bar:
        # Training
        model.train()
        total_loss = 0.0
        n_samples = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.edge_index, batch.x, batch.batch)
            loss = criterion(out, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.y.size(0)
            n_samples += batch.y.size(0)

        scheduler.step()
        avg_loss = total_loss / max(n_samples, 1)

        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            metrics = _evaluate_model(model, val_loader, device)
            val_f1 = metrics["f1_macro"]

            epoch_bar.set_postfix(
                loss=f"{avg_loss:.4f}",
                val_f1=f"{val_f1:.4f}",
                best_f1=f"{max(best_val_f1, val_f1):.4f}",
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = copy.deepcopy(model.state_dict())
                wait = 0
            else:
                wait += 1

            if wait >= patience:
                epoch_bar.close()
                logger.info(
                    "Early stopping at epoch %d (best val F1: %.4f)",
                    epoch + 1, best_val_f1,
                )
                break
        else:
            epoch_bar.set_postfix(loss=f"{avg_loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    logger.info(
        "Training complete: best val F1=%.4f at ~epoch %d/%d",
        best_val_f1, max(0, epoch + 1 - wait * 10), epoch + 1,
    )
    return model


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    test_data: List[Data],
    device: str = "cuda",
    batch_size: int = 1024,
) -> dict:
    """Evaluate a classifier on test data.

    Returns:
        Dict with accuracy, f1_macro, f1_weighted, auc_roc, etc.
    """
    logger.info("Evaluating on %d graphs (batch_size=%d)", len(test_data), batch_size)
    use_cuda = "cuda" in device
    loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=use_cuda, persistent_workers=True,
    )
    metrics = _evaluate_model(model, loader, device)
    logger.info(
        "Eval results: AUC=%.4f F1_macro=%.4f Acc=%.4f",
        metrics.get("auc_roc", 0), metrics.get("f1_macro", 0),
        metrics.get("accuracy", 0),
    )
    return metrics


@torch.no_grad()
def _evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> dict:
    """Internal evaluation on a DataLoader."""
    from metrics import compute_metrics

    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []

    for batch in tqdm(loader, desc="Evaluating", unit="batch", leave=False):
        batch = batch.to(device)
        out = model(batch.edge_index, batch.x, batch.batch)
        probs = F.softmax(out, dim=-1)
        preds = out.argmax(dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())
        all_labels.extend(batch.y.cpu().tolist())

    return compute_metrics(
        y_true=all_labels,
        y_pred=all_preds,
        y_prob=all_probs,
    )


def compute_class_weights(train_data: List[Data]) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced data.

    Returns:
        Tensor of shape [num_classes] with weights proportional to
        inverse class frequency, normalized so min weight = 1.0.
    """
    labels = [d.y.item() for d in train_data]
    counts = np.bincount(labels)
    weights = len(labels) / (len(counts) * counts.astype(float))
    weights = weights / weights.min()  # Normalize so min is 1.0
    return torch.tensor(weights, dtype=torch.float32)
