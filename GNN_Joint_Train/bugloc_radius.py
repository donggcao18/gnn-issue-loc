"""Deterministic, jointly capped neighborhoods for the E9 radius comparison."""
import torch


def radius_neighborhoods(extractor, inferer, edge_index, node_types, num_nodes,
                         hops, max_size, allowed_node_types=None):
    """Expand incoming edges like the one-hop baseline. Break ties by node ID."""
    if hops < 0 or max_size <= 0:
        raise ValueError("Expected a nonnegative radius and a positive node limit.")
    src, dst = edge_index
    device = edge_index.device

    def seeds(ids):
        mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        mask[ids[(ids >= 0) & (ids < num_nodes)]] = True
        return mask

    ext, inf = seeds(extractor), seeds(inferer)
    allowed = (3, 4) if allowed_node_types is None else allowed_node_types
    eligible = torch.zeros_like(ext)
    eligible[:node_types.numel()] = torch.isin(node_types.flatten()[:num_nodes], node_types.new_tensor(allowed))
    selected = torch.zeros_like(ext)
    remaining = max_size
    for depth in range(hops + 1):
        # As in the baseline, filter inferer outputs but allow paths through all types.
        layer = (ext | (inf & eligible)) & ~selected
        ids = layer.nonzero(as_tuple=True)[0][:remaining]
        selected[ids] = True
        remaining -= ids.numel()
        if not remaining or depth == hops:
            break
        # Both masks accumulate all nodes reachable within the current radius.
        ext[src[ext[dst]]] = True
        inf[src[inf[dst]]] = True

    nodes = selected.nonzero(as_tuple=True)[0]
    return nodes[ext[nodes]], nodes[inf[nodes] & eligible[nodes]], nodes
