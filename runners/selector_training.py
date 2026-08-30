"""Selector models and source-only training protocols for MalSieve."""

from __future__ import annotations

import copy
import logging
import math
import random
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import negative_sampling

from core.losses.ib_loss import IBLoss


logger = logging.getLogger(__name__)


class MalSieveSelector(nn.Module):
    """GNN encoder, stochastic training mask, and selector classification head.

    Evaluation is deterministic: it uses scorer logits directly instead of
    drawing a new Gumbel sample. pool_normalize selects between the original
    count-normalized readout and mask-mass normalization.
    """

    def __init__(
        self,
        encoder: nn.Module,
        pruner,
        hidden_dim: int = 256,
        out_dim: int = 2,
        pool_normalize: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.pruner = pruner
        self.classifier_head = nn.Linear(hidden_dim, out_dim)
        self.pool_normalize = bool(pool_normalize)

    def encode_nodes(self, x, edge_index):
        for index, convolution in enumerate(self.encoder.convs):
            x = convolution(x, edge_index)
            if index < len(self.encoder.norms):
                x = self.encoder.norms[index](x)
            x = F.relu(x)
        return x

    def ranking_scores(self, node_embeddings, edge_index):
        """Return the keep-minus-drop logit used for exact top-k ranking."""
        logits = self.pruner.scorer(node_embeddings, edge_index)
        return logits[:, 0] - logits[:, 1]

    def _deterministic_mask(self, node_embeddings, edge_index):
        logits = self.pruner.scorer(node_embeddings, edge_index)
        temperature = max(float(self.pruner.temperature), 1e-8)
        return F.softmax(logits / temperature, dim=-1)[:, 0]

    def forward(self, edge_index, x, batch):
        node_embeddings = self.encode_nodes(x, edge_index)
        if self.training:
            node_mask, _, auxiliary_loss = self.pruner(
                node_embeddings, edge_index, batch
            )
        else:
            node_mask = self._deterministic_mask(node_embeddings, edge_index)
            auxiliary_loss = node_mask.mean()

        masked = node_embeddings * node_mask.unsqueeze(-1)
        pooled = global_mean_pool(masked, batch)
        if self.pool_normalize:
            mask_mass = global_mean_pool(node_mask.unsqueeze(-1), batch)
            pooled = pooled / mask_mass.clamp_min(1e-6)
        return self.classifier_head(pooled), node_mask, auxiliary_loss

MODE_JOINT = "joint"
MODE_FROZEN_SSL = "frozen_ssl"
MODE_DECISION = "decision"
SELECTOR_MODES = (MODE_JOINT, MODE_FROZEN_SSL, MODE_DECISION)


@dataclass(frozen=True)
class DecisionObjective:
    """Decision-aware selector objective.

    The selector is trained against the deployed object D_B = (R, f, tau_B):
    a score threshold fixed at a source false-positive target.  Instead of a
    mean classification loss the selector's own head is optimised for

    * ``lowfpr``: malware must rank above the benign tail at the target FPR
      (in-batch benign-tail surrogate of TPR@FPR);
    * ``margin``: every sample keeps a signed margin on the correct side of the
      cross-fitted operating threshold, weighted towards near-threshold
      samples;
    * ``budget``: benign score mass must not cross the cross-fitted operating
      threshold (realized-FPR overrun surrogate).

    The operating threshold is *cross-fitted*: source training graphs are split
    into two inner folds; every epoch the threshold is estimated on the fold
    that is not being fitted, using only that fold's benign scores.  Source
    validation graphs are never used to set a threshold during selector
    training, so the final source calibration stays untouched.
    """

    target_fpr: float = 0.01
    lowfpr_weight: float = 1.0
    margin_weight: float = 1.0
    budget_weight: float = 1.0
    # Softplus temperature and margin bandwidth are expressed in units of the
    # benign score spread on the held-out fold (``scale_mode='benign_std'``),
    # floored at ``min_scale`` logit units.  Above the floor the objective is
    # invariant to the scale of the score, so it cannot be reduced by
    # inflating scores (keeping every node in the masked mean readout
    # saturates the mask); below the floor the temperature is fixed, so it
    # cannot be reduced by shrinking scores either (an unopposed retention
    # term otherwise collapses the mask to a handful of nodes).
    # ``scale_mode='fixed'`` uses the raw values.
    temperature: float = 1.0
    margin_bandwidth: float = 1.0
    inner_folds: int = 2
    scale_mode: str = "benign_std"
    min_scale: float = 1.0

    def __post_init__(self):
        if self.scale_mode not in ("benign_std", "fixed"):
            raise ValueError(f"Unknown scale_mode: {self.scale_mode}")
        if not 0.0 < self.target_fpr < 1.0:
            raise ValueError("target_fpr must be strictly between 0 and 1")
        if min(self.lowfpr_weight, self.margin_weight, self.budget_weight) < 0:
            raise ValueError("Decision-objective weights must be non-negative")
        if self.temperature <= 0 or self.margin_bandwidth <= 0:
            raise ValueError("Temperature and margin bandwidth must be positive")
        if self.inner_folds < 2:
            raise ValueError("Decision-aware training requires at least two folds")
        if self.min_scale <= 0:
            raise ValueError("min_scale must be positive")

    def as_dict(self) -> dict:
        return asdict(self)


def decision_score(logits: torch.Tensor) -> torch.Tensor:
    """Monotone score of the malware class: logit difference."""
    return logits[:, 1] - logits[:, 0]


def threshold_at_fpr(benign_scores: torch.Tensor, target_fpr: float) -> torch.Tensor:
    """Lowest score such that at most ``target_fpr`` of benign scores exceed it.

    Mirrors ``metrics.threshold_at_fpr`` (score > threshold is an alert) on a
    tensor; differentiable with respect to the selected order statistic.
    """
    count = benign_scores.numel()
    if count == 0:
        raise ValueError("threshold_at_fpr requires at least one benign score")
    allowed = int(math.floor(target_fpr * count))
    ordered = torch.sort(benign_scores, descending=True).values
    if allowed <= 0:
        return ordered[0]
    if allowed >= count:
        return ordered[-1]
    # ``allowed`` benign scores are permitted above the threshold; the
    # threshold itself is the next order statistic (alert = score > threshold).
    return ordered[allowed]


def decision_surrogate_losses(
    scores: torch.Tensor,
    targets: torch.Tensor,
    operating_threshold: torch.Tensor,
    objective: DecisionObjective,
    score_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Three decision-aware surrogate terms for one batch.

    ``operating_threshold`` is the cross-fitted (detached) threshold and
    ``score_scale`` the cross-fitted benign score spread; temperature and
    margin bandwidth are multiplied by it under ``scale_mode='benign_std'``.
    The ``lowfpr`` term uses the in-batch benign tail instead of the
    cross-fitted threshold, so it remains informative even when that
    threshold is far from the batch.
    """
    zero = scores.new_tensor(0.0)
    scale = (
        max(float(score_scale), objective.min_scale)
        if objective.scale_mode == "benign_std"
        else 1.0
    )
    temperature = objective.temperature * scale
    bandwidth = objective.margin_bandwidth * scale
    is_malware = targets == 1
    is_benign = ~is_malware
    malware = scores[is_malware]
    benign = scores[is_benign]

    lowfpr = zero
    if malware.numel() and benign.numel():
        batch_tail = threshold_at_fpr(benign, objective.target_fpr)
        lowfpr = F.softplus((batch_tail - malware) / temperature).mean()

    signed = torch.where(is_malware, scores - operating_threshold, operating_threshold - scores)
    weights = torch.exp(-signed.abs().detach() / bandwidth)
    margin = (weights * F.softplus(-signed / temperature)).sum() / weights.sum().clamp_min(1e-6)

    budget = zero
    if benign.numel():
        budget = F.softplus((benign - operating_threshold) / temperature).mean()

    total = (
        objective.lowfpr_weight * lowfpr
        + objective.margin_weight * margin
        + objective.budget_weight * budget
    )
    return {"lowfpr": lowfpr, "margin": margin, "budget": budget, "total": total}


def inner_folds(graph_count: int, folds: int, seed: int) -> list[list[int]]:
    """Deterministic index folds over the source training graphs."""
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(graph_count, generator=generator).tolist()
    return [order[fold::folds] for fold in range(folds)]


@torch.no_grad()
def crossfit_threshold(
    model,
    graphs,
    *,
    objective: DecisionObjective,
    device: str,
    num_workers: int,
) -> tuple[float, float]:
    """Operating threshold at the target FPR and benign score spread of a fold."""
    model.eval()
    loader = DataLoader(
        graphs,
        batch_size=1024,
        shuffle=False,
        num_workers=num_workers,
        pin_memory="cuda" in device,
        persistent_workers=num_workers > 0,
    )
    benign_scores = []
    for batch in loader:
        batch = batch.to(device)
        logits, _, _ = model(batch.edge_index, batch.x, batch.batch)
        scores = decision_score(logits)
        benign_scores.append(scores[batch.y == 0].detach().cpu())
    benign_scores = torch.cat(benign_scores)
    threshold = float(threshold_at_fpr(benign_scores, objective.target_fpr).item())
    spread = float(benign_scores.std(unbiased=False).item()) if benign_scores.numel() > 1 else 0.0
    return threshold, spread


def encode_nodes(encoder, x, edge_index):
    """Mirror MalSieveSelector.encode_nodes without graph pooling."""
    for index, convolution in enumerate(encoder.convs):
        x = convolution(x, edge_index)
        if index < len(encoder.norms):
            x = encoder.norms[index](x)
        x = F.relu(x)
    return x


def sample_within_graph_negatives(edge_index, ptr):
    """Sample one negative per positive edge without crossing graph boundaries."""
    negative_parts = []
    src = edge_index[0]
    for graph_index in range(ptr.numel() - 1):
        start = int(ptr[graph_index].item())
        end = int(ptr[graph_index + 1].item())
        node_count = end - start
        if node_count < 2:
            continue
        in_graph = (src >= start) & (src < end)
        local_edges = edge_index[:, in_graph] - start
        if local_edges.numel() == 0:
            continue
        negatives = negative_sampling(
            local_edges,
            num_nodes=node_count,
            num_neg_samples=local_edges.shape[1],
            method="sparse",
        )
        if negatives.numel():
            negative_parts.append(negatives + start)
    if not negative_parts:
        return edge_index.new_empty((2, 0))
    return torch.cat(negative_parts, dim=1)


def pretrain_encoder_graph_autoencoder(
    encoder,
    graphs,
    *,
    device: str,
    epochs: int = 50,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    num_workers: int = 4,
    seed: int = 0,
):
    """Label-free within-graph edge reconstruction pretraining.

    Positive examples are observed FCG edges. Negative edges are sampled within
    the same application graph, avoiding the trivial cross-application negatives
    used by the earlier kill-switch prototype.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    encoder = encoder.to(device)
    optimizer = torch.optim.Adam(
        encoder.parameters(), learning_rate, weight_decay=5e-4
    )
    loader = DataLoader(
        graphs,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory="cuda" in device,
        persistent_workers=num_workers > 0,
    )
    history = {"ssl_loss": []}
    for epoch in range(epochs):
        encoder.train()
        total_loss = 0.0
        graph_count = 0
        for batch in loader:
            batch = batch.to(device)
            if batch.edge_index.numel() == 0:
                continue
            negatives = sample_within_graph_negatives(
                batch.edge_index, batch.ptr
            )
            if negatives.numel() == 0:
                continue
            optimizer.zero_grad()
            embeddings = encode_nodes(
                encoder, batch.x, batch.edge_index
            )
            pos_src, pos_dst = batch.edge_index
            neg_src, neg_dst = negatives
            positive_logits = (
                embeddings[pos_src] * embeddings[pos_dst]
            ).sum(dim=-1)
            negative_logits = (
                embeddings[neg_src] * embeddings[neg_dst]
            ).sum(dim=-1)
            logits = torch.cat([positive_logits, negative_logits])
            targets = torch.cat([
                torch.ones_like(positive_logits),
                torch.zeros_like(negative_logits),
            ])
            loss = F.binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs
            graph_count += batch.num_graphs
        epoch_loss = total_loss / max(graph_count, 1)
        history["ssl_loss"].append(epoch_loss)
        logger.info(
            "SSL epoch %d/%d | within-graph edge loss=%.6f",
            epoch + 1,
            epochs,
            epoch_loss,
        )
    return encoder, history


@torch.no_grad()
def _selector_validation_loss(
    model,
    graphs,
    *,
    ib_loss: IBLoss,
    device: str,
    class_weights: Optional[torch.Tensor],
    num_workers: int,
    objective: Optional[DecisionObjective] = None,
    operating_threshold: Optional[float] = None,
    score_scale: float = 1.0,
):
    model.eval()
    loader = DataLoader(
        graphs,
        batch_size=1024,
        shuffle=False,
        num_workers=num_workers,
        pin_memory="cuda" in device,
        persistent_workers=num_workers > 0,
    )
    total_loss = 0.0
    sample_count = 0
    for batch in loader:
        batch = batch.to(device)
        logits, node_mask, _ = model(
            batch.edge_index, batch.x, batch.batch
        )
        if objective is None:
            fit_term = F.cross_entropy(
                logits, batch.y, weight=class_weights
            )
        else:
            # Validation graphs never set the threshold: the cross-fitted
            # source-train threshold is carried over unchanged.
            fit_term = decision_surrogate_losses(
                decision_score(logits),
                batch.y,
                logits.new_tensor(operating_threshold),
                objective,
                score_scale=score_scale,
            )["total"]
        loss = fit_term + ib_loss.beta * node_mask.mean()
        total_loss += loss.item() * batch.y.numel()
        sample_count += batch.y.numel()
    return total_loss / max(sample_count, 1)


def train_selector(
    model: MalSieveSelector,
    train_graphs,
    val_graphs,
    *,
    mode: str,
    ib_loss: IBLoss,
    device: str,
    epochs: int,
    class_weights: Optional[torch.Tensor],
    num_workers: int = 4,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    temp_decay: float = 0.99,
    temp_min: float = 0.1,
    objective: Optional[DecisionObjective] = None,
    seed: int = 0,
):
    if mode not in SELECTOR_MODES:
        raise ValueError(f"Unknown selector mode: {mode}")
    if (mode == MODE_DECISION) != (objective is not None):
        raise ValueError("DecisionObjective is required exactly for the decision mode")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = model.to(device)
    if class_weights is not None:
        class_weights = class_weights.to(device)
    if mode == MODE_FROZEN_SSL:
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(False)

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(
        trainable, lr=learning_rate, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=30, gamma=0.5
    )
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory="cuda" in device,
        persistent_workers=num_workers > 0,
    )
    folds = None
    fold_loaders = None
    if objective is not None:
        folds = inner_folds(len(train_graphs), objective.inner_folds, seed)
        fold_graphs = [[train_graphs[i] for i in fold] for fold in folds]
        fold_loaders = [DataLoader(g, **loader_kwargs) for g in fold_graphs]
        logger.info(
            "Decision selector: %d inner folds of sizes %s | objective=%s",
            len(folds), [len(f) for f in folds], objective.as_dict(),
        )
    else:
        loader = DataLoader(train_graphs, **loader_kwargs)
    history = {"selector_total_loss": [], "selector_ce_loss": [], "selector_keep": []}
    if objective is not None:
        history.update({
            "selector_lowfpr_loss": [],
            "selector_margin_loss": [],
            "selector_budget_loss": [],
            "selector_crossfit_threshold": [],
            "selector_crossfit_scale": [],
            "selector_crossfit_fold": [],
        })
    best_state = None
    best_validation = float("inf")
    operating_threshold = None
    score_scale = 1.0
    for epoch in range(epochs):
        if objective is not None:
            fit_fold = epoch % len(folds)
            threshold_fold = (epoch + 1) % len(folds)
            operating_threshold, score_scale = crossfit_threshold(
                model,
                fold_graphs[threshold_fold],
                objective=objective,
                device=device,
                num_workers=num_workers,
            )
            loader = fold_loaders[fit_fold]
            history["selector_crossfit_threshold"].append(operating_threshold)
            history["selector_crossfit_scale"].append(score_scale)
            history["selector_crossfit_fold"].append(threshold_fold)
        model.train()
        if mode == MODE_FROZEN_SSL:
            model.encoder.eval()
        total_loss = 0.0
        total_ce = 0.0
        total_keep = 0.0
        total_terms = {"lowfpr": 0.0, "margin": 0.0, "budget": 0.0}
        sample_count = 0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, node_mask, _ = model(
                batch.edge_index, batch.x, batch.batch
            )
            if objective is None:
                classification = F.cross_entropy(
                    logits, batch.y, weight=class_weights
                )
            else:
                terms = decision_surrogate_losses(
                    decision_score(logits),
                    batch.y,
                    logits.new_tensor(operating_threshold),
                    objective,
                    score_scale=score_scale,
                )
                classification = terms["total"]
                for key in total_terms:
                    total_terms[key] += terms[key].item() * batch.y.numel()
            keep = node_mask.mean()
            sparsity_regularizer = keep.new_tensor(0.0)
            if ib_loss.sparsity_weight > 0:
                sparsity_regularizer = ib_loss.sparsity_weight * (
                    keep - ib_loss.sparsity_target
                ).pow(2)
            loss = classification + ib_loss.beta * keep + sparsity_regularizer
            loss.backward()
            optimizer.step()
            count = batch.y.numel()
            total_loss += loss.item() * count
            total_ce += classification.item() * count
            total_keep += keep.item() * count
            sample_count += count
        scheduler.step()
        model.pruner.anneal_temperature(decay=temp_decay, min_temp=temp_min)
        history["selector_total_loss"].append(total_loss / max(sample_count, 1))
        history["selector_ce_loss"].append(total_ce / max(sample_count, 1))
        history["selector_keep"].append(total_keep / max(sample_count, 1))
        if objective is not None:
            for key in total_terms:
                history[f"selector_{key}_loss"].append(
                    total_terms[key] / max(sample_count, 1)
                )
        if (epoch + 1) % 10 == 0:
            validation = _selector_validation_loss(
                model,
                val_graphs,
                ib_loss=ib_loss,
                device=device,
                class_weights=class_weights,
                num_workers=num_workers,
                objective=objective,
                operating_threshold=operating_threshold,
                score_scale=score_scale,
            )
            if validation < best_validation:
                best_validation = validation
                best_state = copy.deepcopy(model.state_dict())
            logger.info(
                "Selector %s epoch %d/%d | val=%.6f | keep=%.6f",
                mode,
                epoch + 1,
                epochs,
                validation,
                history["selector_keep"][-1],
            )
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
