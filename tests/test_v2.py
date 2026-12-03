import unittest

import igraph as ig
import numpy as np
import torch

from cascade.model import ReservePolicy
from cascade.simulator import Network, heuristic
from cascade.synthetic import cases
from cascade.v2 import VARIANTS, average


class V2Tests(unittest.TestCase):
    def test_all_variants_start_at_declared_anchor_and_respect_mask(self):
        net = Network(ig.Graph.Tree(11, 2))
        for variant in VARIANTS:
            model = variant.model()
            expected = heuristic(net, .1, "load" if variant.anchor else "uniform", None)
            np.testing.assert_allclose(model.allocate(net, .1), expected, rtol=1e-12)
            np.testing.assert_array_equal(model.allocate(net, 0), np.zeros(net.n))
            torch.nn.init.normal_(model.readout[-1].weight)
            a = model.allocate(net, .1)
            self.assertAlmostEqual(a.sum(), net.n * .1)
            self.assertTrue((a[~net.eligible] == 0).all())

    def test_features_and_policy_permute_together(self):
        g = ig.Graph.Tree(11, 2)
        a = Network(g)
        order = np.random.default_rng(91).permutation(a.n)
        b = Network(ig.Graph(a.n, [(order[i], order[j]) for i, j in g.get_edgelist()]))
        np.testing.assert_allclose(a.extra_features, b.extra_features[order])
        self.assertTrue(np.isfinite(Network(ig.Graph.Star(10)).extra_features).all())
        # All leaves have tied zero loads and receive the same midrank.
        np.testing.assert_allclose(a.extra_features[~a.eligible, 0],
                                   (~a.eligible).sum() / (2 * a.n))
        for kind in ("sage", "mlp"):
            model = ReservePolicy(kind, extended=True, load_anchor=True)
            torch.nn.init.normal_(model.readout[-1].weight, std=.1)
            np.testing.assert_allclose(model.allocate(a, .1), model.allocate(b, .1)[order], rtol=1e-5)

    def test_ensemble_means_allocations_before_simulation(self):
        net = Network(ig.Graph.Ring(4))
        first = lambda net, b: np.array([0., 0., 4*b, 0.])
        second = lambda net, b: np.array([0., 4*b, 0., 0.])
        a = average([first, second])(net, .25)
        np.testing.assert_allclose(a, [0, .5, .5, 0])
        s = net.cascade(a, 0)
        self.assertNotEqual(s, (net.cascade(first(net,.25),0) + net.cascade(second(net,.25),0))/2)

    def test_split_streams_and_unseen_family(self):
        seen = set()
        for split in ("train", "validation", "pilot", "v2_train", "v2_validation", "v2_test"):
            batch = list(cases(split, 1, sizes=(32,)))
            seeds = {c.seed for c in batch}
            self.assertFalse(seen & seeds)
            seen |= seeds
            if split.startswith("v2"):
                self.assertEqual(any(c.family == "WS" for c in batch), split != "v2_train")
