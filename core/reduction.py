"""Deterministic graph-reduction and exact materialization utilities."""

from __future__ import annotations

import hashlib
import time
from typing import Iterable

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


def _graph_seed(base_seed: int, graph: Data, index: int) -> int:
    identity = str(getattr(graph, "hash", index))
    digest = hashlib.sha256(f"{base_seed}:{identity}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def _tensor_bytes(graph: Data) -> int:
    return (
        graph.x.numel() * graph.x.element_size()
        + graph.edge_index.numel() * graph.edge_index.element_size()
    )


def _sync_if_cuda(device: str) -> None:
    if "cuda" in device and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _copy_metadata(source: Data, target: Data, *, full_bytes: int) -> Data:
    for name in ("hash", "year_month", "family"):
        if hasattr(source, name):
            setattr(target, name, getattr(source, name))
    target.full_num_nodes = int(source.num_nodes)
    target.full_num_edges = int(source.num_edges)
    target.full_tensor_bytes = int(full_bytes)
    if hasattr(source, "source_npz_bytes_full"):
        target.source_npz_bytes_full = int(source.source_npz_bytes_full)
    return target


def induced_subgraph(graph: Data, keep_local: torch.Tensor) -> Data:
    """Materialize an induced subgraph and retain audit metadata."""
    keep_local = keep_local.to(dtype=torch.long, device=graph.x.device)
    keep_local = torch.unique(keep_local, sorted=True)
    if keep_local.numel() == 0:
        raise ValueError("At least one node must be retained")

    keep_mask = torch.zeros(graph.num_nodes, dtype=torch.bool, device=graph.x.device)
    keep_mask[keep_local] = True
    local_map = torch.full(
        (graph.num_nodes,), -1, dtype=torch.long, device=graph.x.device
    )
    local_map[keep_local] = torch.arange(keep_local.numel(), device=graph.x.device)

    src, dst = graph.edge_index
    both_kept = keep_mask[src] & keep_mask[dst]
    new_edge_index = torch.stack(
        [local_map[src[both_kept]], local_map[dst[both_kept]]], dim=0
    )
    reduced = Data(
        x=graph.x[keep_local].cpu(),
        edge_index=new_edge_index.cpu(),
        y=graph.y.cpu(),
    )
    if hasattr(graph, "original_node_id"):
        reduced.original_node_id = graph.original_node_id[keep_local].cpu()
    else:
        reduced.original_node_id = keep_local.cpu()
    return _copy_metadata(graph, reduced, full_bytes=_tensor_bytes(graph))


def random_reduce_graphs(
    graphs: Iterable[Data],
    retention: float,
    seed: int,
    *,
    return_timing: bool = False,
):
    if not 0.0 < retention <= 1.0:
        raise ValueError(f"Retention must be in (0, 1], got {retention}")
    reduced: list[Data] = []
    selection_seconds = 0.0
    materialization_seconds = 0.0
    for index, graph in enumerate(graphs):
        selection_start = time.perf_counter()
        keep_n = max(1, int(graph.num_nodes * retention))
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_graph_seed(seed, graph, index))
        keep = torch.randperm(graph.num_nodes, generator=generator)[:keep_n]
        selection_seconds += time.perf_counter() - selection_start
        materialization_start = time.perf_counter()
        reduced.append(induced_subgraph(graph.cpu(), keep))
        materialization_seconds += time.perf_counter() - materialization_start
    if return_timing:
        return reduced, {
            "selection_seconds": selection_seconds,
            "materialization_seconds": materialization_seconds,
        }
    return reduced


def degree_reduce_graphs(
    graphs: Iterable[Data],
    retention: float,
    *,
    highest: bool,
    return_timing: bool = False,
):
    """Retain nodes by total directed degree with stable local-ID tie breaks."""
    if not 0.0 < retention <= 1.0:
        raise ValueError(f"Retention must be in (0, 1], got {retention}")
    reduced: list[Data] = []
    selection_seconds = 0.0
    materialization_seconds = 0.0
    for graph in graphs:
        selection_start = time.perf_counter()
        node_count = int(graph.num_nodes)
        keep_n = max(1, int(node_count * retention))
        source, destination = graph.edge_index.cpu()
        degree = torch.bincount(source, minlength=node_count) + torch.bincount(
            destination, minlength=node_count
        )
        ranking = torch.argsort(degree, descending=highest, stable=True)
        keep = ranking[:keep_n]
        selection_seconds += time.perf_counter() - selection_start
        materialization_start = time.perf_counter()
        reduced.append(induced_subgraph(graph.cpu(), keep))
        materialization_seconds += time.perf_counter() - materialization_start
    if return_timing:
        return reduced, {
            "selection_seconds": selection_seconds,
            "materialization_seconds": materialization_seconds,
        }
    return reduced


@torch.no_grad()
def topk_reduce_graphs(
    model,
    graphs: Iterable[Data],
    retention: float,
    device: str,
    batch_size: int = 256,
    num_workers: int = 4,
    return_timing: bool = False,
):
    """Materialize exact-retention subgraphs from a trained node scorer."""
    if not 0.0 < retention <= 1.0:
        raise ValueError(f"Retention must be in (0, 1], got {retention}")
    total_start = time.perf_counter()
    graph_list = list(graphs)
    model.eval()
    loader = DataLoader(
        graph_list,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory="cuda" in device,
        persistent_workers=num_workers > 0,
    )
    reduced: list[Data] = []
    materialization_seconds = 0.0
    for batch_data in loader:
        batch_data = batch_data.to(device)
        node_emb = model.encode_nodes(batch_data.x, batch_data.edge_index)
        # Use deterministic keep-minus-drop logits. Selector training remains
        # stochastic, but materialization must select the same node IDs on
        # repeated evaluations of a frozen checkpoint.
        ranking_scores = model.ranking_scores(
            node_emb, batch_data.edge_index
        )
        ptr = batch_data.ptr
        src_all, dst_all = batch_data.edge_index
        for graph_index in range(ptr.numel() - 1):
            start = int(ptr[graph_index].item())
            end = int(ptr[graph_index + 1].item())
            node_count = end - start
            keep_count = max(1, int(node_count * retention))
            ranking = torch.argsort(
                ranking_scores[start:end], descending=True, stable=True
            )
            keep_local = ranking[: min(keep_count, node_count)].sort().values
            _sync_if_cuda(device)

            materialization_start = time.perf_counter()
            local_x = batch_data.x[start:end]
            edge_in_graph = (src_all >= start) & (src_all < end)
            local_edges = torch.stack(
                [src_all[edge_in_graph] - start, dst_all[edge_in_graph] - start]
            )
            graph = Data(
                x=local_x.cpu(),
                edge_index=local_edges.cpu(),
                y=batch_data.y[graph_index].cpu(),
            )
            if hasattr(batch_data, "original_node_id"):
                graph.original_node_id = batch_data.original_node_id[
                    start:end
                ].cpu()
            if hasattr(batch_data, "hash"):
                graph.hash = batch_data.hash[graph_index]
            if hasattr(batch_data, "year_month"):
                graph.year_month = batch_data.year_month[graph_index]
            if hasattr(batch_data, "family"):
                graph.family = batch_data.family[graph_index]
            if hasattr(batch_data, "source_npz_bytes_full"):
                graph.source_npz_bytes_full = int(
                    batch_data.source_npz_bytes_full[graph_index]
                )
            reduced.append(induced_subgraph(graph, keep_local.cpu()))
            materialization_seconds += time.perf_counter() - materialization_start
    _sync_if_cuda(device)
    total_seconds = time.perf_counter() - total_start
    selection_seconds = max(total_seconds - materialization_seconds, 0.0)
    if return_timing:
        return reduced, {
            "selection_seconds": selection_seconds,
            "materialization_seconds": materialization_seconds,
        }
    return reduced
