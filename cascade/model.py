import numpy as np
import torch
from torch import nn


class ReservePolicy(nn.Module):
    """Two mean GraphSAGE layers or a nodewise MLP with the same graph readout."""
    def __init__(self, kind, width=64, *, extended=False, load_anchor=False):
        super().__init__()
        if kind not in ("sage", "mlp"):
            raise ValueError(kind)
        self.use_edges = kind == "sage"
        self.extended = extended
        self.load_anchor = load_anchor
        inputs = 8 if extended else 4
        factor = 2 if self.use_edges else 1
        self.layers = nn.ModuleList([nn.Linear(inputs * factor, width), nn.Linear(width * factor, width)])
        self.readout = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, net, budget):
        x = torch.as_tensor(np.column_stack((net.degree, np.log1p(net.load), net.clustering,
                                             np.full(net.n, budget))), dtype=torch.float32)
        if self.extended:
            x = torch.cat((x, torch.as_tensor(net.extra_features, dtype=x.dtype)), dim=1)
        if self.use_edges:
            pairs = np.array(net.graph.get_edgelist(), dtype=np.int64).reshape(-1, 2)
            source, target = torch.from_numpy(np.concatenate([pairs, pairs[:, ::-1]])).T
            degree = x[:, :1].clamp_min(1)
        for linear in self.layers:
            if self.use_edges:
                neighbors = torch.zeros_like(x).index_add_(0, target, x[source]) / degree
                x = torch.cat((x, neighbors), dim=1)
            x = linear(x).relu()
        context = x.mean(dim=0).expand_as(x)
        delta = self.readout(torch.cat((x, context), dim=1)).flatten()
        if self.load_anchor:
            # Eligible nodes have strictly positive load; masked nodes never receive reserve.
            anchor = torch.from_numpy(np.where(net.eligible, net.load, 1.)).log()
            return delta.double() + anchor
        return delta

    @torch.no_grad()
    def allocate(self, net, budget):
        if not budget:
            return np.zeros(net.n)
        if budget < 0 or not net.eligible.any():
            raise ValueError("Invalid relative budget or no eligible nodes")
        logits = self(net, budget).double().masked_fill(~torch.from_numpy(net.eligible), -torch.inf)
        return (net.n * budget * logits.softmax(0)).numpy()
