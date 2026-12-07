from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph, subgraph


logger = logging.getLogger(__name__)

_EDGE_GROUP_TO_ATTR_IDS = {
    # NOTE: edge_attr ids are repo-graph dependent, but for GREPO pyggraphs we observed a stable mapping:
    #   contain (+reverse): 0,1,2,3
    #   call    (+reverse): 4,5
    #   inherit (+reverse): 6,7
    # This mapping is used only for ablation convenience and can be overridden by --ablate_drop_edge_attr_ids.
    "contain": (0, 1, 2, 3),
    "call": (4, 5),
    "inherit": (6, 7),
}

def create_nhop_subgraph_fast(anchor_nodes: torch.Tensor, 
                              edge_index: torch.Tensor,
                              num_nodes: int, 
                              num_hops: int = 2,
                              max_size: int = 8000,
                              *,
                              graph_data: Optional[Data] = None) -> torch.Tensor:
    """
    Select an N-hop subgraph node set around anchor nodes.

    Notes:
    - For hop=1 we keep the existing `k_hop_subgraph` behavior for speed/compat.
    - For hop>=2, `k_hop_subgraph` can explode on large graphs; we use a capped,
      neighbor-sampled expansion when `graph_data` is provided.
    """
    
    valid_anchor_nodes = anchor_nodes[(0 <= anchor_nodes) & (anchor_nodes < int(num_nodes))]
    if valid_anchor_nodes.numel() == 0:
        return valid_anchor_nodes

    num_hops_i = int(num_hops)
    max_size_i = int(max_size)
    if num_hops_i <= 1 or graph_data is None or max_size_i <= 0:
        subset, _, _, _ = k_hop_subgraph(
            node_idx=valid_anchor_nodes,
            num_hops=num_hops_i,
            edge_index=edge_index,
            relabel_nodes=False,
            num_nodes=num_nodes,
            flow='source_to_target',
        )
        return subset

    # The capped multi-hop path uses the optional sparse sampling backend.
    from torch_sparse import SparseTensor

    # Build (or reuse) a CPU CSR adjacency for fast neighbor sampling.
    adj_t: Optional[SparseTensor] = getattr(graph_data, "_adj_t_cpu", None)
    adj_num_nodes = int(getattr(graph_data, "_adj_t_cpu_num_nodes", -1) or -1)
    if adj_t is None or adj_num_nodes != int(num_nodes):
        ei = getattr(graph_data, "edge_index", None)
        if ei is None:
            ei = edge_index
        ei = ei.detach()
        if ei.is_cuda:
            ei = ei.cpu()
        adj_t = SparseTensor(row=ei[0], col=ei[1], sparse_sizes=(int(num_nodes), int(num_nodes)))
        graph_data._adj_t_cpu = adj_t
        graph_data._adj_t_cpu_num_nodes = int(num_nodes)

    device = valid_anchor_nodes.device
    # Keep order-by-hop: seeds first, then newly discovered nodes (capped).
    visited = torch.unique(valid_anchor_nodes).detach().cpu()
    if visited.numel() > max_size_i:
        visited = visited[:max_size_i]
        return visited.to(device)

    frontier = visited
    # Neighbor sampling budget: keep it small; it auto-shrinks as frontier grows.
    base_per_node = 50
    for _ in range(num_hops_i):
        remaining = max_size_i - int(visited.numel())
        if remaining <= 0 or frontier.numel() == 0:
            break
        # Try to keep total sampled nodes under remaining budget.
        per_node = max(1, min(base_per_node, int(remaining // max(1, int(frontier.numel())))))
        _, n_id = SparseTensor.sample_adj(adj_t, frontier, per_node, replace=False)
        # n_id = [frontier..., sampled_neighbors...]
        new_nodes = n_id[int(frontier.numel()):]
        if new_nodes.numel() == 0:
            break
        new_nodes = new_nodes[~torch.isin(new_nodes, visited)]
        if new_nodes.numel() == 0:
            break
        if new_nodes.numel() > remaining:
            new_nodes = new_nodes[:remaining]
        visited = torch.cat((visited, new_nodes), dim=0)
        frontier = new_nodes
        if visited.numel() >= max_size_i:
            break

    return visited.to(device)


def create_inferer_filtered_subgraph(
    inferer_nodes: torch.Tensor,
    edge_index: torch.Tensor,
    node_types: torch.Tensor,
    num_nodes: int,
    num_hops: int = 2,
    max_size: int = 8000,
    *,
    allowed_node_types: Optional[Sequence[int]] = None,
    graph_data: Optional[Data] = None,
) -> torch.Tensor:
    valid_inferer_nodes = inferer_nodes[(0 <= inferer_nodes) & (inferer_nodes < int(num_nodes))]
    if valid_inferer_nodes.numel() == 0:
        return valid_inferer_nodes

    subset = create_nhop_subgraph_fast(
        valid_inferer_nodes,
        edge_index,
        num_nodes,
        num_hops=int(num_hops),
        max_size=int(max_size),
        graph_data=graph_data,
    )
    
    subset_types = node_types[subset]
    # NOTE: default behavior keeps only file(+dir) nodes (types 3/4) like the original pipeline.
    # Caller can override allowed_node_types (e.g. [1,2,3,4]) for file+func experiments.
    if allowed_node_types is None:
        allowed_node_types = (3, 4)
    allowed_node_types_set = set(int(t) for t in allowed_node_types)
    keep_mask = torch.zeros_like(subset_types, dtype=torch.bool)
    for t in allowed_node_types_set:
        keep_mask |= subset_types == int(t)
    filtered_subset = subset[keep_mask]
    
    return filtered_subset


def create_query_enhanced_features(node_embeddings: torch.Tensor, 
                                 query_embeddings: torch.Tensor) -> torch.Tensor:

    #TODO:
    if query_embeddings.device != node_embeddings.device:
        query_embeddings = query_embeddings.to(node_embeddings.device)
    if query_embeddings.dtype != node_embeddings.dtype:
        query_embeddings = query_embeddings.to(dtype=node_embeddings.dtype)

    similarities = torch.matmul(node_embeddings, query_embeddings.T)  # [num_nodes, num_queries]
    # weights = F.softmax(similarities, dim=1)  # [num_nodes, num_queries]
    # weighted_query_features = torch.matmul(weights, query_embeddings)  # [num_nodes, query_dim]
    # enhanced_features = torch.cat([node_embeddings, weighted_query_features], dim=1)
    
    #return enhanced_features
    return similarities # [num_nodes, num_queries]


def _ablate_drop_edge_types(
    sub_edge_index: torch.Tensor,
    sub_edge_attr: torch.Tensor,
    sub_edge_weight: Optional[torch.Tensor],
    *,
    args,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Paper-style edge ablations: drop specific edge type groups (contain/call/inherit)."""

    if sub_edge_index.numel() == 0:
        return sub_edge_index, sub_edge_attr, sub_edge_weight
    if args is None:
        return sub_edge_index, sub_edge_attr, sub_edge_weight

    drop_ids: List[int] = []
    if bool(getattr(args, "ablate_wo_contain_edges", False)):
        drop_ids.extend(list(_EDGE_GROUP_TO_ATTR_IDS.get("contain", ())))
    if bool(getattr(args, "ablate_wo_call_edges", False)):
        drop_ids.extend(list(_EDGE_GROUP_TO_ATTR_IDS.get("call", ())))
    if bool(getattr(args, "ablate_wo_inherit_edges", False)):
        drop_ids.extend(list(_EDGE_GROUP_TO_ATTR_IDS.get("inherit", ())))

    extra = getattr(args, "ablate_drop_edge_attr_ids", None)
    if extra:
        try:
            drop_ids.extend([int(x) for x in extra])
        except Exception:
            pass

    if not drop_ids:
        return sub_edge_index, sub_edge_attr, sub_edge_weight

    # sub_edge_attr is expected to be 1D long (edge type ids) here.
    try:
        drop_t = torch.tensor(sorted(set(drop_ids)), device=sub_edge_attr.device, dtype=sub_edge_attr.dtype)
        keep = ~torch.isin(sub_edge_attr, drop_t)
    except Exception:
        return sub_edge_index, sub_edge_attr, sub_edge_weight

    if keep.sum().item() == 0:
        return sub_edge_index[:, :0], sub_edge_attr[:0], (sub_edge_weight[:0] if sub_edge_weight is not None else None)

    sub_edge_index = sub_edge_index[:, keep]
    sub_edge_attr = sub_edge_attr[keep]
    if sub_edge_weight is not None:
        sub_edge_weight = sub_edge_weight[keep]
    return sub_edge_index, sub_edge_attr, sub_edge_weight


def _ablate_wo_edge_type(sub_edge_attr: torch.Tensor, *, args) -> torch.Tensor:
    """Paper-style edge ablation: keep edges but remove edge types (edge_attr -> const/zero)."""

    if args is None or (not bool(getattr(args, "ablate_wo_edge_type", False))):
        return sub_edge_attr
    return torch.zeros_like(sub_edge_attr)


def _apply_temporal_edge_bins(selected_nodes: torch.Tensor,
                              sub_edge_index: torch.Tensor,
                              sub_edge_attr: torch.Tensor,
                              graph_data: Data,
                              issue_time: Any,
                              args) -> Tuple[torch.Tensor, torch.Tensor]:
    bins = int(getattr(args, "temporal_edge_bins", 0) or 0)
    # If using DTFormer-style continuous edge time encoding, keep edge_attr as raw edge types (no bins),
    # but still apply strict/window/topk pruning here.
    if int(getattr(args, "temporal_edge_timeencode_dim", 0) or 0) > 0:
        bins = 0
    window = int(getattr(args, "temporal_edge_window", 0) or 0)
    strict = bool(getattr(args, "temporal_edge_strict", False)) or window > 0
    topk_per_src = int(getattr(args, "temporal_edge_topk_per_src", 0) or 0)
    if (not strict) and bins <= 0:
        return sub_edge_index, sub_edge_attr
    if issue_time is None:
        return sub_edge_index, sub_edge_attr
    if not hasattr(graph_data, "starttimestamp"):
        return sub_edge_index, sub_edge_attr
    issue_time_t = torch.tensor(int(issue_time), device=sub_edge_index.device)
    time_source = getattr(args, "temporal_edge_time_source", "start")
    if time_source == "end":
        node_time = graph_data.endtimestamp
    else:
        node_time = graph_data.starttimestamp
    node_time = node_time.to(sub_edge_index.device)
    src = selected_nodes[sub_edge_index[0]]
    dst = selected_nodes[sub_edge_index[1]]
    if time_source == "end":
        edge_time = torch.minimum(node_time[src], node_time[dst])
    else:
        edge_time = torch.maximum(node_time[src], node_time[dst])
    if strict:
        keep = edge_time <= issue_time_t
        if window > 0:
            keep = keep & ((issue_time_t - edge_time) <= window)
        if keep.sum().item() == 0:
            return sub_edge_index[:, :0], sub_edge_attr[:0]
        sub_edge_index = sub_edge_index[:, keep]
        sub_edge_attr = sub_edge_attr[keep]
        edge_time = edge_time[keep]

    # Optional per-source top-k pruning by recency (smaller delta = more recent).
    if topk_per_src > 0 and sub_edge_index.numel() > 0:
        delta_for_topk = (issue_time_t - edge_time).clamp(min=0)
        src_local = sub_edge_index[0]
        perm = torch.argsort(delta_for_topk, stable=True)
        perm = perm[torch.argsort(src_local[perm], stable=True)]
        src_sorted = src_local[perm]
        is_new = torch.ones_like(src_sorted, dtype=torch.bool)
        if src_sorted.numel() > 1:
            is_new[1:] = src_sorted[1:] != src_sorted[:-1]
        group_id = is_new.cumsum(0) - 1
        group_starts = torch.where(is_new)[0]
        start = group_starts[group_id]
        rank = torch.arange(src_sorted.numel(), device=src_sorted.device) - start
        keep2 = rank < topk_per_src
        if keep2.sum().item() == 0:
            return sub_edge_index[:, :0], sub_edge_attr[:0]
        keep_idx = perm[keep2]
        sub_edge_index = sub_edge_index[:, keep_idx]
        sub_edge_attr = sub_edge_attr[keep_idx]
        edge_time = edge_time[keep_idx]

    if bins <= 0:
        return sub_edge_index, sub_edge_attr

    delta = (issue_time_t - edge_time).clamp(min=0)
    max_delta = float(getattr(args, "temporal_edge_max_delta", 0) or 0)
    if max_delta <= 0:
        max_delta = float(delta.max().item()) if delta.numel() > 0 else 1.0
    if max_delta <= 0:
        return sub_edge_index, sub_edge_attr
    boundaries = torch.linspace(0, max_delta, steps=bins + 1, device=delta.device)[1:-1]
    bin_ids = torch.bucketize(delta, boundaries)
    edge_type_count = getattr(graph_data, "edge_type_count", None)
    if edge_type_count is None:
        edge_type_count = int(graph_data.edge_attr.max().item()) + 1
    sub_edge_attr = sub_edge_attr.to(bin_ids.device)
    new_attr = sub_edge_attr + bin_ids * edge_type_count
    if new_attr.numel() > 0 and int(new_attr.max().item()) >= 100:
        raise ValueError(
            f"temporal_edge_bins too large: max edge_attr {int(new_attr.max().item())} >= 100; "
            "reduce bins or enlarge edge_emb in QAGNN"
        )
    return sub_edge_index, new_attr


_TIMEENC_W_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _get_timeencode_w(time_dim: int, device: torch.device) -> torch.Tensor:
    key = (int(time_dim), str(device))
    w = _TIMEENC_W_CACHE.get(key)
    if w is not None:
        return w
    weights = (1 / 10 ** np.linspace(0, 9, int(time_dim), dtype=np.float32)).reshape(-1)
    w = torch.from_numpy(weights).to(device=device, dtype=torch.float32)
    _TIMEENC_W_CACHE[key] = w
    return w


def _compute_temporal_edge_time_features(selected_nodes: torch.Tensor,
                                        sub_edge_index: torch.Tensor,
                                        sub_edge_attr: torch.Tensor,
                                        graph_data: Data,
                                        issue_time: Any,
                                        args) -> torch.Tensor | None:
    """DTFormer-inspired continuous-time edge features: [edge_type_onehot, cos(delta*w)]."""

    time_dim = int(getattr(args, "temporal_edge_timeencode_dim", 0) or 0)
    if time_dim <= 0:
        return None

    if issue_time is None:
        return None

    edge_type_count = int(getattr(graph_data, "edge_type_count", 0) or 0)
    if edge_type_count <= 0:
        edge_type_count = int(sub_edge_attr.max().item()) + 1 if sub_edge_attr.numel() > 0 else 8
    feat_dim = edge_type_count + time_dim
    expected_edge_dim = int(getattr(args, "edge_dim", feat_dim) or feat_dim)
    if feat_dim != expected_edge_dim:
        raise ValueError(
            f"edge_dim mismatch for temporal_edge_timeencode_dim: "
            f"edge_feat_dim={feat_dim} (edge_type_count={edge_type_count}, time_dim={time_dim}) "
            f"but args.edge_dim={getattr(args,'edge_dim',None)}"
        )

    if sub_edge_index.numel() == 0:
        return torch.zeros((0, feat_dim), device=sub_edge_index.device, dtype=torch.float32)
    if not hasattr(graph_data, "starttimestamp"):
        return None

    issue_time_t = torch.tensor(int(issue_time), device=sub_edge_index.device, dtype=torch.float32)
    time_source = getattr(args, "temporal_edge_time_source", "start")
    if time_source == "end":
        node_time = graph_data.endtimestamp
    else:
        node_time = graph_data.starttimestamp
    node_time = node_time.to(device=sub_edge_index.device, dtype=torch.float32)

    src_global = selected_nodes[sub_edge_index[0]]
    dst_global = selected_nodes[sub_edge_index[1]]
    if time_source == "end":
        edge_time = torch.minimum(node_time[src_global], node_time[dst_global])
    else:
        edge_time = torch.maximum(node_time[src_global], node_time[dst_global])

    delta = (issue_time_t - edge_time).clamp(min=0.0)
    window = float(getattr(args, "temporal_edge_window", 0) or 0)
    max_delta = float(getattr(args, "temporal_edge_max_delta", 0) or 0)
    clamp_max = window if window > 0 else max_delta
    if clamp_max <= 0:
        clamp_max = float(delta.max().item()) if delta.numel() > 0 else 1.0
    if clamp_max > 0:
        delta = delta.clamp(max=float(clamp_max))

    onehot = F.one_hot(sub_edge_attr.to(torch.long), num_classes=edge_type_count).to(torch.float32)
    w = _get_timeencode_w(time_dim, device=delta.device)
    time_enc = torch.cos(delta.unsqueeze(-1) * w.unsqueeze(0))
    edge_feat = torch.cat([onehot, time_enc], dim=1)
    return edge_feat.to(device=sub_edge_index.device, dtype=torch.float32)


def _compute_temporal_node_time_features(selected_nodes: torch.Tensor,
                                        sub_edge_index: torch.Tensor,
                                        graph_data: Data,
                                        issue_time: Any,
                                        args) -> torch.Tensor | None:
    """DTFormer-inspired per-node temporal features derived from latest incident edge_time (no-future).

    - --temporal_node_recency: append exp(-normalized_delta) (shape [N,1])
    - --temporal_node_timeencode_dim D: append cos(delta*w) (shape [N,D])
    """

    time_dim = int(getattr(args, "temporal_node_timeencode_dim", 0) or 0)
    use_recency = bool(getattr(args, "temporal_node_recency", False))
    if (not use_recency) and time_dim <= 0:
        return None
    if issue_time is None:
        return None
    if sub_edge_index.numel() == 0:
        feat_dim = (1 if use_recency else 0) + max(time_dim, 0)
        return torch.zeros((int(selected_nodes.numel()), feat_dim), device=sub_edge_index.device, dtype=torch.float32)
    if not hasattr(graph_data, "starttimestamp"):
        return None

    num_nodes_sub = int(selected_nodes.numel())
    issue_time_t = torch.tensor(int(issue_time), device=sub_edge_index.device, dtype=torch.float32)
    time_source = getattr(args, "temporal_edge_time_source", "start")
    if time_source == "end":
        node_time_all = graph_data.endtimestamp
    else:
        node_time_all = graph_data.starttimestamp
    node_time_all = node_time_all.to(device=sub_edge_index.device, dtype=torch.float32)

    src_global = selected_nodes[sub_edge_index[0]]
    dst_global = selected_nodes[sub_edge_index[1]]
    if time_source == "end":
        edge_time = torch.minimum(node_time_all[src_global], node_time_all[dst_global])
    else:
        edge_time = torch.maximum(node_time_all[src_global], node_time_all[dst_global])

    # strict no-future (node selection should already be strict, but keep safe)
    keep = edge_time <= issue_time_t
    if keep.sum().item() == 0:
        feat_dim = (1 if use_recency else 0) + max(time_dim, 0)
        return torch.zeros((num_nodes_sub, feat_dim), device=sub_edge_index.device, dtype=torch.float32)
    edge_time = edge_time[keep]
    sub_edge_index_kept = sub_edge_index[:, keep]

    src_idx = sub_edge_index_kept[0]
    dst_idx = sub_edge_index_kept[1]
    neg_inf = torch.tensor(-1e18, device=sub_edge_index.device, dtype=torch.float32)
    last_time = torch.full((num_nodes_sub,), neg_inf, device=sub_edge_index.device, dtype=torch.float32)
    last_time = last_time.scatter_reduce(0, src_idx, edge_time, reduce="amax", include_self=True)
    last_time = last_time.scatter_reduce(0, dst_idx, edge_time, reduce="amax", include_self=True)

    missing = last_time <= neg_inf / 2
    if missing.any():
        node_self_time = node_time_all[selected_nodes].to(torch.float32)
        node_self_time = torch.minimum(node_self_time, issue_time_t)
        last_time = torch.where(missing, node_self_time, last_time)

    delta = (issue_time_t - last_time).clamp(min=0.0)
    feats: list[torch.Tensor] = []
    if use_recency:
        window = float(getattr(args, "temporal_edge_window", 0) or 0)
        if window > 0:
            delta_norm = (delta / window).clamp(min=0.0)
        else:
            max_delta = float(getattr(args, "temporal_edge_max_delta", 0) or 0)
            if max_delta <= 0:
                max_delta = float(delta.max().item()) if delta.numel() > 0 else 1.0
            if max_delta <= 0:
                max_delta = 1.0
            delta_norm = (delta / max_delta).clamp(min=0.0)
        feats.append(torch.exp(-delta_norm).unsqueeze(-1))
    if time_dim > 0:
        window = float(getattr(args, "temporal_edge_window", 0) or 0)
        clamp_max = window if window > 0 else float(getattr(args, "temporal_edge_max_delta", 0) or 0)
        if clamp_max <= 0:
            clamp_max = float(delta.max().item()) if delta.numel() > 0 else 1.0
        delta_enc = delta
        if clamp_max > 0:
            delta_enc = delta_enc.clamp(max=float(clamp_max))
        w = _get_timeencode_w(time_dim, device=delta_enc.device)
        feats.append(torch.cos(delta_enc.unsqueeze(-1) * w.unsqueeze(0)))
    if not feats:
        return None
    return torch.cat(feats, dim=1).to(sub_edge_index.device)


def _compute_temporal_edge_decay_weights(selected_nodes: torch.Tensor,
                                        sub_edge_index: torch.Tensor,
                                        graph_data: Data,
                                        issue_time: Any,
                                        args) -> torch.Tensor | None:
    tau = float(getattr(args, "temporal_edge_decay_tau", 0) or 0)
    if tau <= 0:
        return None
    if issue_time is None:
        return None
    if sub_edge_index.numel() == 0:
        return None
    if not hasattr(graph_data, "starttimestamp"):
        return None

    issue_time_t = torch.tensor(int(issue_time), device=sub_edge_index.device, dtype=torch.float32)
    time_source = getattr(args, "temporal_edge_time_source", "start")
    if time_source == "end":
        node_time = graph_data.endtimestamp
    else:
        node_time = graph_data.starttimestamp
    node_time = node_time.to(sub_edge_index.device).to(torch.float32)

    src = selected_nodes[sub_edge_index[0]]
    dst = selected_nodes[sub_edge_index[1]]
    if time_source == "end":
        edge_time = torch.minimum(node_time[src], node_time[dst])
    else:
        edge_time = torch.maximum(node_time[src], node_time[dst])

    delta = (issue_time_t - edge_time).clamp(min=0.0)
    return torch.exp(-delta / tau)


def _compute_temporal_candidates_edge_gate(
    sub_edge_index: torch.Tensor,
    temporal_candidate_feat: torch.Tensor | None,
    args,
) -> torch.Tensor | None:
    """Compute per-edge gating weights from temporal candidate node scores.

    This enables a *structure-level* fusion: temporal retriever scores influence GNN message passing
    by reweighting edges (via `edge_weight` in QAGNN).
    """
    if not bool(getattr(args, "temporal_candidates_edge_gate", False)):
        return None
    if temporal_candidate_feat is None or temporal_candidate_feat.numel() == 0:
        return None
    if sub_edge_index.numel() == 0:
        return None
    if temporal_candidate_feat.dim() != 2 or temporal_candidate_feat.size(-1) != 1:
        raise ValueError(f"temporal_candidate_feat must be [N,1], got {tuple(temporal_candidate_feat.shape)}")

    # Node scores in [N]
    scores = temporal_candidate_feat[:, 0].to(dtype=torch.float32)
    # If the current subgraph contains no temporal-candidate hits (all zeros),
    # avoid applying a constant gate (e.g., sigmoid(0)=0.5) that would rescale the
    # entire subgraph and hurt the baseline. We implement this without a CPU sync:
    # when `has_hit==0`, force the gate to 1.0 (neutral) for all edges.
    has_hit = (scores != 0).any().to(dtype=torch.float32)
    src_sc = scores[sub_edge_index[0]]
    dst_sc = scores[sub_edge_index[1]]

    mode = str(getattr(args, "temporal_candidates_edge_gate_mode", "max") or "max").lower()
    if mode == "max":
        edge_sc = torch.maximum(src_sc, dst_sc)
    elif mode == "mean":
        edge_sc = 0.5 * (src_sc + dst_sc)
    elif mode == "prod":
        edge_sc = src_sc * dst_sc
    else:
        raise ValueError(f"Unsupported temporal_candidates_edge_gate_mode={mode} (expected max/mean/prod)")

    gamma = float(getattr(args, "temporal_candidates_edge_gate_gamma", 1.0) or 1.0)
    bias = float(getattr(args, "temporal_candidates_edge_gate_bias", 0.0) or 0.0)
    style = str(getattr(args, "temporal_candidates_edge_gate_style", "sigmoid") or "sigmoid").lower()
    if style not in {"sigmoid", "residual_sigmoid"}:
        raise ValueError(f"Unsupported temporal_candidates_edge_gate_style={style} (expected sigmoid/residual_sigmoid)")

    # Base gate in (0,1) for stability (works even if edge_sc is unbounded).
    gate01 = torch.sigmoid((edge_sc - bias) * gamma)
    if style == "residual_sigmoid":
        # Center the gate at 1.0 so edges without signal remain neutral, while
        # high-score candidate edges can be amplified (>1) instead of globally damped (<1).
        alpha = float(getattr(args, "temporal_candidates_edge_gate_residual_alpha", 1.0) or 1.0)
        alpha = max(0.0, alpha)
        gate = 1.0 + alpha * (gate01 - 0.5) * 2.0  # in [1-alpha, 1+alpha]
    else:
        gate = gate01

    # Even if `has_hit==1`, most edges still connect non-candidate nodes (both ends score==0).
    # For sigmoid gate, those edges would become `sigmoid(0)=0.5` and globally damp message passing.
    # Make them neutral (1.0) so only edges touching candidate-scored nodes are affected.
    zero_edge = (src_sc == 0) & (dst_sc == 0)
    gate = torch.where(zero_edge, torch.ones_like(gate), gate)

    # No candidate nodes in this subgraph -> neutral gate (avoid constant scaling).
    gate = gate * has_hit + (1.0 - has_hit)
    return gate.to(device=sub_edge_index.device, dtype=torch.float32)


def _append_temporal_virtual_edges(
    *,
    base_selected_nodes_graph: torch.Tensor,
    selected_nodes_graph: torch.Tensor,
    sub_edge_index: torch.Tensor,
    sub_edge_attr: torch.Tensor,
    sub_edge_weight: torch.Tensor | None,
    temporal_candidate_feat: torch.Tensor | None,
    extractor_anchor_nodes_graph: torch.Tensor,
    args,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Append query-conditioned "virtual edges" from anchors to temporal candidates.

    Motivation:
    - In no-inject settings, temporal candidates may not be in the subgraph, so temporal priors
      cannot participate in message passing (coverage ceiling).
    - Candidate injection can add lots of noisy original edges.
    - Virtual edges add *controlled*, issue-conditioned connections without relying on the
      candidate nodes' original neighborhoods.

    Implementation details:
    - We assume `selected_nodes_graph = [base_nodes..., extra_nodes...]` where extra nodes are
      temporal candidates not already in the base subgraph.
    - We create edges only between `extractor_anchor_nodes_graph` (subset of base nodes) and the
      extra candidate nodes (last segment), with a dedicated edge type id.
    - The actual weighting is handled downstream by existing `temporal_candidates_edge_gate` /
      `edge_weight` logic (we set base weights=1 for new edges and let the gate decide).
    """
    if not bool(getattr(args, "temporal_candidates_virtual_edges", False)):
        return sub_edge_index, sub_edge_attr, sub_edge_weight
    if selected_nodes_graph.numel() <= base_selected_nodes_graph.numel():
        return sub_edge_index, sub_edge_attr, sub_edge_weight
    if extractor_anchor_nodes_graph.numel() == 0:
        return sub_edge_index, sub_edge_attr, sub_edge_weight

    # Only connect to the "extra" candidate nodes appended after the base subgraph.
    num_base = int(base_selected_nodes_graph.numel())
    num_all = int(selected_nodes_graph.numel())
    num_extra = num_all - num_base
    if num_extra <= 0:
        return sub_edge_index, sub_edge_attr, sub_edge_weight

    # Limit number of anchors used to control edge count.
    anchor_topk = int(getattr(args, "temporal_candidates_virtual_edges_anchor_topk", 50) or 50)
    if anchor_topk > 0 and int(extractor_anchor_nodes_graph.numel()) > anchor_topk:
        extractor_anchor_nodes_graph = extractor_anchor_nodes_graph[:anchor_topk]

    # Find anchor positions within the base node list (0..num_base-1).
    # NOTE: base_selected_nodes_graph is not sorted; use isin + nonzero to get indices.
    mask_anchor = torch.isin(base_selected_nodes_graph, extractor_anchor_nodes_graph)
    anchor_idx = mask_anchor.nonzero(as_tuple=False).view(-1)
    if anchor_idx.numel() == 0:
        return sub_edge_index, sub_edge_attr, sub_edge_weight

    # Candidate indices are the appended segment: [num_base, ..., num_all-1]
    cand_idx = torch.arange(num_base, num_all, device=base_selected_nodes_graph.device, dtype=torch.long)
    if cand_idx.numel() == 0:
        return sub_edge_index, sub_edge_attr, sub_edge_weight

    # Limit number of candidates to control edge count. Prefer top-K by temporal score when available.
    cand_topk = int(getattr(args, "temporal_candidates_virtual_edges_candidate_topk", 200) or 200)
    if cand_topk > 0 and int(cand_idx.numel()) > cand_topk:
        if (
            temporal_candidate_feat is not None
            and temporal_candidate_feat.numel() >= int(selected_nodes_graph.numel())
            and temporal_candidate_feat.dim() == 2
            and temporal_candidate_feat.size(-1) == 1
        ):
            cand_sc = temporal_candidate_feat[cand_idx, 0].to(dtype=torch.float32)
            topk_idx = torch.topk(cand_sc, k=int(cand_topk), largest=True).indices
            cand_idx = cand_idx[topk_idx]
        else:
            cand_idx = cand_idx[:cand_topk]

    # Build complete bipartite edges anchor <-> candidate.
    # Edges count: 2 * |A| * |C|
    a = anchor_idx
    c = cand_idx
    src = a.repeat_interleave(int(c.numel()))
    dst = c.repeat(int(a.numel()))
    virt_ei = torch.cat(
        (torch.stack((src, dst), dim=0), torch.stack((dst, src), dim=0)),
        dim=1,
    )

    # Edge type id for virtual edges.
    # Keep it within the embedding vocab (default edge_vocab_size=100 in QAGNN).
    virt_type = int(getattr(args, "temporal_candidates_virtual_edges_type_id", 99) or 99)
    virt_type = max(0, min(virt_type, 99))

    if sub_edge_attr.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        virt_attr = torch.full(
            (virt_ei.size(1),),
            fill_value=int(virt_type),
            device=sub_edge_attr.device,
            dtype=sub_edge_attr.dtype,
        )
    else:
        # Continuous edge_attr: [E, edge_dim]
        if sub_edge_attr.dim() != 2:
            raise ValueError(f"Expected continuous sub_edge_attr as [E,edge_dim], got {tuple(sub_edge_attr.shape)}")
        virt_attr = torch.zeros((virt_ei.size(1), sub_edge_attr.size(1)), device=sub_edge_attr.device, dtype=sub_edge_attr.dtype)

    # Edge weights for virtual edges.
    # Default: neutral (1.0), then the existing edge gate can reweight them based on temporal_candidate_feat.
    if sub_edge_weight is not None:
        wmode = str(getattr(args, "temporal_candidates_virtual_edges_weight_mode", "one") or "one").lower()
        if wmode not in {"one", "score"}:
            raise ValueError(
                f"Unsupported temporal_candidates_virtual_edges_weight_mode={wmode} (expected one/score)"
            )

        if (
            wmode == "score"
            and temporal_candidate_feat is not None
            and temporal_candidate_feat.numel() >= int(selected_nodes_graph.numel())
            and temporal_candidate_feat.dim() == 2
            and temporal_candidate_feat.size(-1) == 1
        ):
            cand_sc = temporal_candidate_feat[cand_idx, 0].to(dtype=sub_edge_weight.dtype)
            cand_sc = cand_sc.clamp(min=0.0)
            if float(cand_sc.max().item()) <= 0.0:
                virt_one = torch.ones((virt_ei.size(1),), device=sub_edge_weight.device, dtype=sub_edge_weight.dtype)
                sub_edge_weight = torch.cat((sub_edge_weight, virt_one), dim=0)
            else:
                # Match the edge construction order:
                # src = anchors repeat_interleave(|C|), dst = candidates repeat(|A|).
                # So the candidate scores repeat |A| times.
                w_one_dir = cand_sc.repeat(int(a.numel()))
                virt_w = torch.cat((w_one_dir, w_one_dir), dim=0).to(device=sub_edge_weight.device)
                sub_edge_weight = torch.cat((sub_edge_weight, virt_w), dim=0)
        else:
            virt_one = torch.ones((virt_ei.size(1),), device=sub_edge_weight.device, dtype=sub_edge_weight.dtype)
            sub_edge_weight = torch.cat((sub_edge_weight, virt_one), dim=0)

    sub_edge_index = torch.cat((sub_edge_index, virt_ei.to(device=sub_edge_index.device)), dim=1)
    sub_edge_attr = torch.cat((sub_edge_attr, virt_attr.to(device=sub_edge_attr.device)), dim=0)
    return sub_edge_index, sub_edge_attr, sub_edge_weight


def _compute_temporal_neighbor_count_features(selected_nodes: torch.Tensor,
                                             sub_edge_index: torch.Tensor,
                                             graph_data: Data,
                                             issue_time: Any,
                                             args) -> torch.Tensor | None:
    """DTFormer-inspired: per-node histogram of incident edges by time-bin.

    Returns a float32 feature tensor of shape [num_nodes_sub, feat_dim] on the same device as
    `sub_edge_index` (caller can move it).
    """

    bins_list = getattr(args, "temporal_neighbor_counts_bins", None)
    if not bins_list:
        return None
    bins_list = [int(b) for b in bins_list if int(b) > 0]
    if not bins_list:
        return None

    mode = str(getattr(args, "temporal_neighbor_counts_mode", "both")).lower()
    if mode not in {"both", "out", "in", "undirected"}:
        raise ValueError(f"Unsupported temporal_neighbor_counts_mode={mode}")
    use_log1p = bool(getattr(args, "temporal_neighbor_counts_log1p", True))
    strict_edges = bool(getattr(args, "temporal_edge_strict", False))

    if mode == "both":
        feat_dim = int(sum(2 * int(b) for b in bins_list))
    else:
        feat_dim = int(sum(int(b) for b in bins_list))
    if feat_dim <= 0:
        return None

    def _zeros() -> torch.Tensor:
        return torch.zeros((int(selected_nodes.numel()), feat_dim), device=sub_edge_index.device, dtype=torch.float32)

    if issue_time is None:
        return _zeros()
    if sub_edge_index.numel() == 0:
        return _zeros()
    if not hasattr(graph_data, "starttimestamp"):
        return _zeros()

    device = sub_edge_index.device
    issue_time_t = torch.tensor(int(issue_time), device=device)

    time_source = getattr(args, "temporal_edge_time_source", "start")
    if time_source == "end":
        node_time_all = graph_data.endtimestamp
    else:
        node_time_all = graph_data.starttimestamp

    node_time_dev = node_time_all.device
    selected_nodes_for_index = selected_nodes.to(node_time_dev)
    sub_edge_index_for_index = sub_edge_index.to(node_time_dev)
    src_global = selected_nodes_for_index[sub_edge_index_for_index[0]]
    dst_global = selected_nodes_for_index[sub_edge_index_for_index[1]]
    if time_source == "end":
        edge_time = torch.minimum(node_time_all[src_global], node_time_all[dst_global])
    else:
        edge_time = torch.maximum(node_time_all[src_global], node_time_all[dst_global])

    if strict_edges:
        keep = edge_time <= torch.tensor(int(issue_time), device=node_time_dev)
        if keep.sum().item() == 0:
            return _zeros()
        edge_time = edge_time[keep]
        sub_edge_index_for_counts = sub_edge_index[:, keep.to(sub_edge_index.device)]
    else:
        sub_edge_index_for_counts = sub_edge_index

    delta = (torch.tensor(int(issue_time), device=node_time_dev) - edge_time).clamp(min=0)
    max_delta = float(getattr(args, "temporal_edge_max_delta", 0) or 0)
    if max_delta <= 0:
        max_delta = float(delta.max().item()) if delta.numel() > 0 else 1.0
    if max_delta <= 0:
        return _zeros()

    delta_dev = delta.to(device)
    src_idx = sub_edge_index_for_counts[0]
    dst_idx = sub_edge_index_for_counts[1]

    num_nodes_sub = int(selected_nodes.numel())
    feats: List[torch.Tensor] = []
    for bins in bins_list:
        boundaries = torch.linspace(0, max_delta, steps=bins + 1, device=device)[1:-1]
        bin_ids = torch.bucketize(delta_dev, boundaries)

        def _scatter_counts(node_index: torch.Tensor) -> torch.Tensor:
            flat = node_index * bins + bin_ids
            out = torch.zeros(num_nodes_sub * bins, device=device, dtype=torch.float32)
            out.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
            out = out.view(num_nodes_sub, bins)
            if use_log1p:
                out = torch.log1p(out)
            return out

        if mode == "undirected":
            node_idx = torch.cat([src_idx, dst_idx], dim=0)
            bin_idx = torch.cat([bin_ids, bin_ids], dim=0)
            flat = node_idx * bins + bin_idx
            out = torch.zeros(num_nodes_sub * bins, device=device, dtype=torch.float32)
            out.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
            out = out.view(num_nodes_sub, bins)
            if use_log1p:
                out = torch.log1p(out)
            feats.append(out)
        elif mode == "out":
            feats.append(_scatter_counts(src_idx))
        elif mode == "in":
            feats.append(_scatter_counts(dst_idx))
        else:
            feats.append(_scatter_counts(src_idx))
            feats.append(_scatter_counts(dst_idx))

    if not feats:
        return None
    return torch.cat(feats, dim=1)


def _build_sub_gt_labels(selected_nodes: torch.Tensor, gt_nodes: List[int] | None, device: torch.device) -> torch.Tensor:
    if not gt_nodes:
        return torch.zeros(len(selected_nodes), dtype=torch.float32, device=device)
    gt_tensor = torch.tensor(gt_nodes, dtype=selected_nodes.dtype, device=device)
    return torch.isin(selected_nodes.to(device), gt_tensor).to(torch.float32)


def _maybe_pin_graph_tensors_to_device(graph_data: Data, device: torch.device, repo_name: str) -> Data:
    """Move commonly used graph tensors to `device` once per repo.

    This avoids repeated CPU->GPU copies inside the per-issue loop. If the graph does not fit
    on GPU, fall back to CPU for that repo.
    """

    if device.type != "cuda":
        return graph_data
    if not isinstance(graph_data, Data):
        return graph_data
    if getattr(graph_data, "_grepo_graph_device", None) == str(device):
        return graph_data

    tensor_attrs = [
        "edge_index",
        "edge_attr",
        "type",
        "starttimestamp",
        "endtimestamp",
        "temporal_features",
    ]
    try:
        for attr in tensor_attrs:
            if not hasattr(graph_data, attr):
                continue
            value = getattr(graph_data, attr)
            if isinstance(value, torch.Tensor) and value.device != device:
                setattr(graph_data, attr, value.to(device))
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "out of memory" in msg or "cuda error" in msg:
            logger.warning("CUDA OOM while pinning graph tensors; keep repo %s graph on CPU.", repo_name)
            for attr in tensor_attrs:
                if not hasattr(graph_data, attr):
                    continue
                value = getattr(graph_data, attr)
                if isinstance(value, torch.Tensor) and value.device.type == "cuda":
                    setattr(graph_data, attr, value.cpu())
            torch.cuda.empty_cache()
            setattr(graph_data, "_grepo_graph_device", "cpu")
            return graph_data
        raise

    setattr(graph_data, "_grepo_graph_device", str(device))
    return graph_data

