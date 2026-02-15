import copy
import logging
import os
from typing import List, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from tqdm import tqdm

from core.pruners.gib_pruner import GIBPruner
from core.losses.ib_loss import IBLoss

from classifiers import (
    create_classifier,
    train_classifier,
    evaluate_classifier,
    compute_class_weights,
)
from metrics import compute_reduction_stats

logger = logging.getLogger(__name__)


class MalSievePrunerModel(nn.Module):
    """End-to-end model: GNN encoder + GIBPruner + classifier head.

    During training, the pruner learns which nodes to keep/drop via
    Gumbel-Softmax, optimized with IB loss.
    """

    def __init__(
        self,
        encoder: nn.Module,
        pruner: GIBPruner,
        hidden_dim: int = 256,
        out_dim: int = 2,
    ):
        super().__init__()
        self.encoder = encoder
        self.pruner = pruner
        self.classifier_head = nn.Linear(hidden_dim, out_dim)

    def encode_nodes(self, x, edge_index):
        """Compute node-level embeddings (no pooling)."""
        for i, conv in enumerate(self.encoder.convs):
            x = conv(x, edge_index)
            if i < len(self.encoder.norms):
                x = self.encoder.norms[i](x)
            x = F.relu(x)
        return x

    def forward(self, edge_index, x, batch):
        """Forward pass through encoder → pruner → pool → classify.

        Returns:
            pred: [batch_size, out_dim] class logits
            node_mask: [num_nodes] selection mask
            aux_loss: scalar sparsity regularization
        """
        node_emb = self.encode_nodes(x, edge_index)

        node_mask, edge_mask, aux_loss = self.pruner(
            node_emb, edge_index, batch
        )

        # Masked global pooling: weight node contributions by mask
        masked_emb = node_emb * node_mask.unsqueeze(-1)
        pooled = global_mean_pool(masked_emb, batch)

        pred = self.classifier_head(pooled)
        return pred, node_mask, aux_loss


def _train_pruner(
    model: MalSievePrunerModel,
    train_data: List[Data],
    val_data: List[Data],
    ib_loss_fn: IBLoss,
    device: str = "cuda",
    epochs: int = 100,
    lr: float = 0.001,
    batch_size: int = 512,
    class_weights: Optional[torch.Tensor] = None,
    temp_decay: float = 0.99,
    temp_min: float = 0.1,
    save_diagnostics: bool = False,
) -> "tuple[MalSievePrunerModel, dict]":
    """Train the pruner model end-to-end with IB loss.

    Returns:
        Tuple of (trained model, training_history dict).
        training_history has keys: total_loss, ce_loss, compress_loss per epoch.
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=30, gamma=0.5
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

    if class_weights is not None:
        class_weights = class_weights.to(device)

    best_state = None
    best_val_loss = float("inf")

    history = {
        "total_loss": [],
        "ce_loss": [],
        "compress_loss": [],
    }

    logger.info(
        "Pruner training: %d graphs | bs=%d | epochs=%d | lr=%.4f",
        len(train_data), batch_size, epochs, lr,
    )

    epoch_bar = tqdm(range(epochs), desc="Pruner training", unit="epoch")
    for epoch in epoch_bar:
        model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_compress = 0.0
        n_samples = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            pred, node_mask, aux_loss = model(
                batch.edge_index, batch.x, batch.batch
            )

            # IB loss with optional class weights
            if class_weights is not None:
                ce_loss = F.cross_entropy(pred, batch.y, weight=class_weights)
            else:
                ce_loss = F.cross_entropy(pred, batch.y)

            # Compression loss (IB term: minimize I(G;Z) ≈ mask.mean())
            compress_loss = node_mask.mean()

            # Sparsity regularization from IBLoss (penalizes deviation from target)
            sparsity_reg = torch.tensor(0.0, device=device)
            if ib_loss_fn.sparsity_weight > 0:
                sparsity_reg = ib_loss_fn.sparsity_weight * (
                    compress_loss - ib_loss_fn.sparsity_target
                ).pow(2)

            loss = ce_loss + ib_loss_fn.beta * compress_loss + sparsity_reg

            loss.backward()
            optimizer.step()

            bs = batch.y.size(0)
            total_loss += loss.item() * bs
            total_ce += ce_loss.item() * bs
            total_compress += compress_loss.item() * bs
            n_samples += bs

        scheduler.step()
        model.pruner.anneal_temperature(decay=temp_decay, min_temp=temp_min)
        avg_loss = total_loss / max(n_samples, 1)
        avg_ce = total_ce / max(n_samples, 1)
        avg_compress = total_compress / max(n_samples, 1)
        avg_sparsity = 1.0 - avg_compress

        if save_diagnostics:
            history["total_loss"].append(avg_loss)
            history["ce_loss"].append(avg_ce)
            history["compress_loss"].append(avg_compress)

        # Validation check every 10 epochs
        if (epoch + 1) % 10 == 0:
            val_loss = _eval_pruner_loss(
                model, val_data, ib_loss_fn, device, class_weights
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())

            epoch_bar.set_postfix(
                loss=f"{avg_loss:.4f}",
                val=f"{val_loss:.4f}",
                spar=f"{avg_sparsity:.1%}",
            )
        else:
            epoch_bar.set_postfix(
                loss=f"{avg_loss:.4f}",
                spar=f"{avg_sparsity:.1%}",
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info("Pruner training complete (best val_loss=%.4f)", best_val_loss)
    return model, history


@torch.no_grad()
def _eval_pruner_loss(model, data, ib_loss_fn, device, class_weights):
    """Compute validation loss for pruner."""
    model.eval()
    use_cuda = "cuda" in device
    loader = DataLoader(
        data, batch_size=1024, shuffle=False,
        num_workers=4, pin_memory=use_cuda, persistent_workers=True,
    )
    total = 0.0
    count = 0
    for batch in loader:
        batch = batch.to(device)
        pred, node_mask, aux_loss = model(
            batch.edge_index, batch.x, batch.batch
        )
        if class_weights is not None:
            ce = F.cross_entropy(pred, batch.y, weight=class_weights)
        else:
            ce = F.cross_entropy(pred, batch.y)
        loss = ce + ib_loss_fn.beta * node_mask.mean()
        total += loss.item() * batch.y.size(0)
        count += batch.y.size(0)
    return total / max(count, 1)


@torch.no_grad()
def _generate_reduced_graphs(
    model: MalSievePrunerModel,
    graphs: List[Data],
    device: str = "cuda",
    batch_size: int = 256,
    threshold: float = 0.5,
    collect_diagnostics: bool = False,
) -> "tuple[List[Data], dict]":
    """Apply trained pruner to generate reduced graphs.

    Returns:
        Tuple of (reduced_graphs, diagnostics_dict).
        diagnostics_dict is empty when collect_diagnostics=False;
        otherwise contains per-graph compression ratios, mask values,
        node degrees for kept/pruned nodes.
    """
    model.eval()
    model.pruner.hard = True
    use_cuda = "cuda" in device
    loader = DataLoader(
        graphs, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=use_cuda, persistent_workers=True,
    )

    reduced = []
    all_mask_values = []        # Raw node mask values (before threshold)
    per_graph_compression = []  # Per-graph compression ratio
    kept_degrees = []           # Degree of kept nodes
    pruned_degrees = []         # Degree of pruned nodes
    orig_sizes = []             # Original graph sizes

    for batch_data in tqdm(loader, desc="Reducing graphs", unit="batch"):
        batch_data = batch_data.to(device)

        # Batched forward: encode + prune all graphs in batch at once
        node_emb = model.encode_nodes(batch_data.x, batch_data.edge_index)
        node_mask, _, _ = model.pruner(
            node_emb, batch_data.edge_index, batch_data.batch
        )

        keep_mask = node_mask > threshold
        ptr = batch_data.ptr
        src_all, dst_all = batch_data.edge_index
        num_graphs = ptr.size(0) - 1

        for g_idx in range(num_graphs):
            ns = ptr[g_idx].item()
            ne = ptr[g_idx + 1].item()
            orig_n = ne - ns

            g_keep = keep_mask[ns:ne]
            keep_local = g_keep.nonzero(as_tuple=True)[0]

            if keep_local.numel() == 0:
                best = node_mask[ns:ne].argmax()
                keep_local = best.unsqueeze(0)
                g_keep = torch.zeros(ne - ns, dtype=torch.bool, device=device)
                g_keep[best] = True

            new_x = batch_data.x[ns:ne][g_keep].cpu()

            local_map = torch.full(
                (ne - ns,), -1, dtype=torch.long, device=device
            )
            local_map[keep_local] = torch.arange(
                keep_local.size(0), device=device
            )

            edge_in_g = (src_all >= ns) & (src_all < ne)
            g_src = src_all[edge_in_g] - ns
            g_dst = dst_all[edge_in_g] - ns
            both_kept = g_keep[g_src] & g_keep[g_dst]

            new_edge_index = torch.stack([
                local_map[g_src[both_kept]],
                local_map[g_dst[both_kept]],
            ], dim=0).cpu()

            reduced.append(Data(
                x=new_x,
                edge_index=new_edge_index,
                y=batch_data.y[g_idx].cpu(),
            ))

            if collect_diagnostics:
                kept_n = keep_local.numel()
                per_graph_compression.append(1.0 - kept_n / max(orig_n, 1))
                orig_sizes.append(orig_n)
                all_mask_values.extend(
                    node_mask[ns:ne].cpu().numpy().tolist()
                )


                n_local_edges = g_src.numel()
                if n_local_edges > 0:
                    degrees = torch.zeros(orig_n, device=device)
                    degrees.scatter_add_(
                        0, g_src,
                        torch.ones(n_local_edges, device=device),
                    )
                    degrees.scatter_add_(
                        0, g_dst,
                        torch.ones(n_local_edges, device=device),
                    )
                    kept_degrees.extend(
                        degrees[g_keep].cpu().numpy().tolist()
                    )
                    pruned_degrees.extend(
                        degrees[~g_keep].cpu().numpy().tolist()
                    )

    diagnostics = {}
    if collect_diagnostics:
        diagnostics = {
            "mask_values": np.array(all_mask_values, dtype=np.float32),
            "per_graph_compression": np.array(
                per_graph_compression, dtype=np.float32
            ),
            "orig_sizes": np.array(orig_sizes, dtype=np.int32),
            "kept_degrees": np.array(kept_degrees, dtype=np.float32),
            "pruned_degrees": np.array(pruned_degrees, dtype=np.float32),
        }

    return reduced, diagnostics


def run_malsieve(
    train_graphs: List[Data],
    val_graphs: List[Data],
    test_graphs: List[Data],
    classifier_arch: str = "GIN",
    seed: int = 42,
    device: str = "cuda",
    beta: float = 1.0,
    min_retention_ratio: float = 0.3,
    pruner_epochs: int = 100,
    classifier_epochs: int = 200,
    hidden_dim: int = 256,
    num_layers: int = 3,
    patience: int = 5,
    save_dir: str = "",
    # --- Ablation parameters ---
    use_topk_retention: bool = False,
    use_degree_penalty: bool = False,
    degree_penalty_alpha: float = 0.5,
    sparsity_target: float = 0.3,
    sparsity_weight: float = 0.0,
    temp_decay: float = 0.99,
    temp_min: float = 0.1,
    pruner_hidden: int = 64,
    pruner_layers: int = 2,
    variant_name: str = "",
    save_diagnostics: bool = False,
) -> Dict:
    """Run MalSieve pipeline for one seed.

    Args:
        train_graphs: Training Data objects (full graphs).
        val_graphs: Validation Data objects.
        test_graphs: Test Data objects (always full).
        classifier_arch: 'GCN', 'GIN', or 'GAT'.
        seed: Random seed.
        device: CUDA device.
        beta: IB loss compression weight.
        min_retention_ratio: Minimum fraction of nodes to keep.
        pruner_epochs: Epochs for pruner training.
        classifier_epochs: Epochs for downstream classifier training.
        hidden_dim: Hidden dimension for encoder and classifier.
        num_layers: Number of GNN layers.
        patience: Early stopping patience.
        save_dir: Directory to save model weights and diagnostics.
        use_topk_retention: Use Top-K retention floor in GIBPruner.
        use_degree_penalty: Penalize high-degree nodes in scorer.
        degree_penalty_alpha: Weight for degree penalty.
        sparsity_target: Target node-keeping fraction for sparsity reg.
        sparsity_weight: Weight for sparsity deviation penalty.
        temp_decay: Gumbel-Softmax temperature decay per epoch.
        temp_min: Minimum Gumbel-Softmax temperature.
        pruner_hidden: Hidden dim for pruner scorer MLP.
        pruner_layers: Number of layers in pruner scorer MLP.
        variant_name: Tag for result JSON (e.g. 'no_compress').
        save_diagnostics: If True, save diagnostics.npz with masks/losses.

    Returns:
        Dict with test metrics and reduction stats.
    """
    torch.manual_seed(seed)

    class_weights = compute_class_weights(train_graphs)

    encoder = create_classifier(
        arch=classifier_arch,
        in_dim=128,
        hidden_dim=hidden_dim,
        out_dim=2,
        num_layers=num_layers,
    )

    pruner = GIBPruner(
        in_channels=hidden_dim,
        hidden_channels=pruner_hidden,
        num_layers=pruner_layers,
        temperature=1.0,
        hard=False,
        min_retention_ratio=min_retention_ratio,
        use_topk_retention=use_topk_retention,
        use_degree_penalty=use_degree_penalty,
        degree_penalty_alpha=degree_penalty_alpha,
    )

    pruner_model = MalSievePrunerModel(
        encoder=encoder,
        pruner=pruner,
        hidden_dim=hidden_dim,
        out_dim=2,
    )

    ib_loss = IBLoss(
        beta=beta,
        sparsity_target=sparsity_target,
        sparsity_weight=sparsity_weight,
    )

    logger.info(
        "MalSieve | %s | seed=%d | beta=%.3f | retention=%.1f%% | variant=%s",
        classifier_arch, seed, beta, min_retention_ratio * 100,
        variant_name or "full",
    )

    pruner_model, train_history = _train_pruner(
        model=pruner_model,
        train_data=train_graphs,
        val_data=val_graphs,
        ib_loss_fn=ib_loss,
        device=device,
        epochs=pruner_epochs,
        class_weights=class_weights,
        temp_decay=temp_decay,
        temp_min=temp_min,
        save_diagnostics=save_diagnostics,
    )

    reduced_train, train_diag = _generate_reduced_graphs(
        pruner_model, train_graphs, device=device,
        collect_diagnostics=save_diagnostics,
    )
    logger.info(
        "Reduced %d train graphs (avg nodes: %.1f → %.1f)",
        len(reduced_train),
        sum(g.x.shape[0] for g in train_graphs) / len(train_graphs),
        sum(g.x.shape[0] for g in reduced_train) / max(len(reduced_train), 1),
    )

    fresh_model = create_classifier(
        arch=classifier_arch,
        in_dim=128,
        hidden_dim=hidden_dim,
        out_dim=2,
        num_layers=num_layers,
    )

    fresh_model = train_classifier(
        model=fresh_model,
        train_data=reduced_train,
        val_data=val_graphs,
        device=device,
        epochs=classifier_epochs,
        patience=patience,
        class_weights=class_weights,
    )

    reduced_test, test_diag = _generate_reduced_graphs(
        pruner_model, test_graphs, device=device,
        collect_diagnostics=save_diagnostics,
    )
    test_metrics = evaluate_classifier(
        fresh_model, reduced_test, device=device
    )
    logger.info("MalSieve (test=reduced) | AUC=%.4f F1=%.4f",
                test_metrics["auc_roc"], test_metrics["f1_macro"])

    reduction_stats = compute_reduction_stats(
        original_graphs=train_graphs,
        reduced_graphs=reduced_train,
        num_train_graphs=len(reduced_train),
    )

    test_avg_nodes_full = sum(
        g.x.shape[0] for g in test_graphs
    ) / max(len(test_graphs), 1)
    test_avg_nodes_reduced = sum(
        g.x.shape[0] for g in reduced_test
    ) / max(len(reduced_test), 1)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        torch.save(fresh_model.state_dict(), os.path.join(save_dir, "model.pt"))
        torch.save(pruner_model.state_dict(), os.path.join(save_dir, "pruner.pt"))
        logger.info("Saved models to %s", save_dir)

    if save_diagnostics and save_dir:
        diag_path = os.path.join(save_dir, "diagnostics.npz")
        diag_data = {}
        # Training history
        for k, v in train_history.items():
            diag_data[f"train_{k}"] = np.array(v, dtype=np.float32)
        # Train graph diagnostics
        for k, v in train_diag.items():
            diag_data[f"train_{k}"] = v
        # Test graph diagnostics
        for k, v in test_diag.items():
            diag_data[f"test_{k}"] = v
        np.savez_compressed(diag_path, **diag_data)
        logger.info("Saved diagnostics to %s", diag_path)

    result = {
        "method": "MalSieve",
        "classifier": classifier_arch,
        "seed": seed,
        "beta": beta,
        "min_retention_ratio": min_retention_ratio,
        **test_metrics,
        # Reduction stats
        **reduction_stats,
        "test_avg_nodes_full": test_avg_nodes_full,
        "test_avg_nodes_reduced": test_avg_nodes_reduced,
        "test_compression_ratio": 1.0 - (test_avg_nodes_reduced / max(test_avg_nodes_full, 1)),
    }

    # Include ablation configuration in result for downstream grouping
    if variant_name:
        result["variant_name"] = variant_name
    result["ablation_config"] = {
        "use_topk_retention": use_topk_retention,
        "use_degree_penalty": use_degree_penalty,
        "degree_penalty_alpha": degree_penalty_alpha,
        "sparsity_target": sparsity_target,
        "sparsity_weight": sparsity_weight,
        "temp_decay": temp_decay,
        "temp_min": temp_min,
        "pruner_hidden": pruner_hidden,
        "pruner_layers": pruner_layers,
    }

    logger.info(
        "MalSieve | %s | seed=%d | AUC=%.4f F1=%.4f | compress=%.2f",
        classifier_arch, seed,
        test_metrics["auc_roc"], test_metrics["f1_macro"],
        reduction_stats["compression_ratio"],
    )

    return result
