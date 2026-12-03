"""Exact, synchronous cascades on simple undirected graphs."""
from functools import cached_property, lru_cache
from time import perf_counter

import igraph as ig
import numpy as np


class Network:
    def __init__(self, graph: ig.Graph):
        start = perf_counter()
        if not graph.vcount() or graph.is_directed() or not graph.is_simple() or not graph.is_connected():
            raise ValueError("Expected a nonempty, connected, simple undirected graph")
        self.graph = graph.copy()
        self.n = graph.vcount()
        self.load = np.asarray(graph.betweenness(directed=False))
        self.degree = np.asarray(graph.degree(), dtype=float)
        self.clustering = np.asarray(graph.transitivity_local_undirected(mode="zero"))
        self.features_seconds = perf_counter() - start
        self.eligible = self.load > 0
        self.maxima = np.flatnonzero(np.isclose(self.load, self.load.max(), rtol=1e-12, atol=1e-12))
        # Different allocations often visit identical subgraphs, especially at round one.
        self.state = lru_cache(maxsize=256)(self._state)
        self.calls = 0

    @cached_property
    def extra_features(self):
        # Midrank percentiles assign equal values to ties, independent of node IDs.
        ordered = np.sort(self.load)
        left = ordered.searchsorted(self.load, side="left")
        right = ordered.searchsorted(self.load, side="right")
        percentile = (left + right) / (2 * self.n)
        neighbor_mean = np.array([self.load[ids].mean() if ids else 0.
                                  for ids in self.graph.get_adjlist()])
        # A pseudocount allows a positive-load node surrounded by zero-load leaves.
        log_ratio = np.log1p(self.load) - np.log1p(neighbor_mean)
        return np.column_stack((percentile, log_ratio, self.graph.coreness(),
                                np.full(self.n, np.log1p(self.n))))

    def _state(self, removed):
        alive = np.flatnonzero(~np.isin(np.arange(self.n), removed))
        remaining = self.graph.induced_subgraph(alive.tolist())
        load = np.asarray(remaining.betweenness(directed=False))
        largest = max(remaining.connected_components().sizes(), default=0)
        return alive, load, largest

    def cascade(self, alpha, first):
        self.calls += 1
        cap = self.load * (1 + alpha)
        removed = (int(first),)
        while True:
            alive, load, largest = self.state(removed)
            limit = cap[alive]
            overloaded = alive[load > limit + 1e-12 * np.maximum(1, limit)]
            if not len(overloaded):
                return largest / self.n
            removed = tuple(sorted((*removed, *overloaded.tolist())))

    def evaluate(self, alpha, random_nodes, peak_nodes=None):
        """Return means for each scenario and the equally weighted mixture."""
        if peak_nodes is None:
            peak_nodes = self.maxima
        firsts = np.union1d(random_nodes, peak_nodes)
        scores = {node: self.cascade(alpha, node) for node in firsts}
        random = float(np.mean([scores[i] for i in random_nodes]))
        peak = float(np.mean([scores[i] for i in peak_nodes]))
        return {"random": random, "peak": peak, "mixture": (random + peak) / 2}


HEURISTICS = ("uniform", "random", "degree", "load")


def allocate(net, budget, weights):
    """budget denotes the mean relative reserve per original node."""
    weights = np.where(net.eligible, weights, 0.0)
    if budget == 0:
        return np.zeros(net.n)
    if budget < 0 or not np.isfinite(budget) or np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Invalid budget or weights")
    if not weights.sum():
        raise ValueError("Positive budget requires a recipient with positive weight")
    return (budget * net.n) * (weights / weights.sum())


def heuristic(net, budget, method, rng):
    if method == "random":
        weights = rng.exponential(size=net.n)
    elif method == "uniform":
        weights = np.ones(net.n)
    elif method == "degree":
        weights = net.degree
    elif method == "load":
        weights = net.load
    else:
        raise ValueError(method)
    return allocate(net, budget, weights)
