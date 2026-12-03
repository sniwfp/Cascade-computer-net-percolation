import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import igraph as ig
import networkx as nx
import numpy as np
import torch

from cascade.benchmark import balanced_scores
from cascade.evaluate import paired_report
from cascade.model import ReservePolicy
from cascade.simulator import HEURISTICS, Network, heuristic
from cascade.synthetic import BUDGETS, cases
from cascade.zoo import snapshots


class CascadeTests(unittest.TestCase):
    def test_cycle_threshold_and_zero_budget(self):
        net = Network(ig.Graph.Ring(4))
        np.testing.assert_allclose(net.load, .5)
        self.assertEqual(net.cascade(np.array([0, 0, 1, 0]), 0), .75)
        self.assertEqual(net.cascade(np.zeros(4), 0), .25)
        self.assertEqual(net.cascade(np.array([0, 0, .99, 0]), 0), .25)

    def test_reference_rounds_in_disconnected_graphs(self):
        # Independent implementation preserves original vertex labels after deletions.
        g = nx.barabasi_albert_graph(24, 2, seed=321)
        net = Network(ig.Graph(len(g), list(g.edges())))
        alpha = np.linspace(0, .4, len(g))
        cap = (1 + alpha) * np.array([nx.betweenness_centrality(g, normalized=False)[i] for i in g])
        for first in g:
            remaining = g.copy()
            remaining.remove_node(first)
            while True:
                load = nx.betweenness_centrality(remaining, normalized=False)
                failed = [i for i, value in load.items() if value > cap[i] + 1e-10]
                if not failed:
                    break
                remaining.remove_nodes_from(failed)
            expected = max(map(len, nx.connected_components(remaining)), default=0) / len(g)
            self.assertEqual(net.cascade(alpha, first), expected)

    def test_two_scenarios_ties_and_original_denominator(self):
        net = Network(ig.Graph.Tree(4, 1))
        self.assertEqual(set(net.maxima), {1, 2})
        result = net.evaluate(np.zeros(4), [0, 3])
        self.assertEqual(result, {"random": .75, "peak": .5, "mixture": .625})

    def test_allocations_zero_load_and_model_initialization(self):
        net = Network(ig.Graph.Tree(5, 1))
        rng = np.random.default_rng(42)
        for method in HEURISTICS:
            for budget in BUDGETS:
                alpha = heuristic(net, budget, method, rng)
                self.assertAlmostEqual(alpha.sum(), net.n * budget)
                self.assertTrue((alpha >= 0).all())
                self.assertTrue((alpha[~net.eligible] == 0).all())
        for kind in ("mlp", "sage"):
            policy = ReservePolicy(kind)
            np.testing.assert_allclose(policy.allocate(net, .2), heuristic(net, .2, "uniform", rng))
            np.testing.assert_array_equal(policy.allocate(net, 0), np.zeros(5))

    def test_graphsage_relabel_equivariance(self):
        g = ig.Graph.Tree(11, 2)
        order = [8, 2, 9, 7, 1, 6, 5, 10, 3, 0, 4]
        relabeled = ig.Graph(11, [(order[a], order[b]) for a, b in g.get_edgelist()])
        torch.manual_seed(5)
        model = ReservePolicy("sage")
        torch.nn.init.normal_(model.readout[-1].weight)
        a = model.allocate(Network(g), .2)
        b = model.allocate(Network(relabeled), .2)
        np.testing.assert_allclose(a, b[order], rtol=1e-5, atol=1e-8)

    def test_complete_graph_has_no_recipients(self):
        net = Network(ig.Graph.Full(4))
        with self.assertRaises(ValueError):
            heuristic(net, .2, "uniform", np.random.default_rng(3))
        self.assertEqual(net.evaluate(np.zeros(4), range(4))["mixture"], .75)


class ProtocolTests(unittest.TestCase):
    def test_splits_and_family_macro_average(self):
        train = list(cases("train", 1, sizes=(32,)))
        val = list(cases("validation", 1, sizes=(32,)))
        self.assertFalse({c.seed for c in train} & {c.seed for c in val})
        self.assertEqual({c.family for c in train}, {"BA", "ER"})
        self.assertIn("WS", {c.family for c in val})
        rows = [dict(graph=str(i), family=family, budget=.1, method="x", mixture=score)
                for i, (family, score) in enumerate([("A", 1), ("B", 0), ("B", 0)])]
        self.assertEqual(balanced_scores(rows)["x"], .5)

    def test_latest_snapshot_then_lcc_and_multiedges(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name, date, layer in [("old", "2011_11", "IP"), ("new", "2012_02", "IP"), ("other", "2013", "Optical")]:
                g = ig.Graph.Ring(10)
                g.add_vertices(1)
                g.add_edges([(0, 0), (0, 1)])
                for k, v in dict(Network="Example", Layer=layer, Backbone=1, NetworkDate=date).items():
                    g[k] = v
                g.write_graphml(str(root / f"{name}.graphml"))
            cohort, manifest = snapshots(root)
            self.assertEqual(len(cohort), 1)
            self.assertEqual(manifest[0]["file"], "new.graphml")
            self.assertAlmostEqual(manifest[0]["retained"], 10/11)
            self.assertEqual(cohort[0].net.graph.ecount(), 10)

    def test_paired_bootstrap_averages_operators_and_ignores_zero(self):
        rows = []
        for op, improvement in [("a", .1), ("b", .3)]:
            for b in BUDGETS:
                for method, value in [("sage", improvement if b else 1), ("load", 0.)]:
                    rows.append(dict(graph=op, budget=b, method=method, random=value, peak=value, mixture=value))
        pairs, report = paired_report(rows, "load", draws=1000, seed=0)
        self.assertEqual(len(pairs), 2)
        self.assertAlmostEqual(report["mixture"]["mean_pp"], 20)
        np.testing.assert_allclose(report["mixture"]["ci95_pp"], [10, 30])
