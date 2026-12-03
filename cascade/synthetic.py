from dataclasses import dataclass
from itertools import product

import igraph as ig
import networkx as nx
import numpy as np

from .simulator import Network

BUDGETS = (0.0, 0.05, 0.1, 0.2, 0.5)
SIZES = (32, 64, 128)
DEGREES = (4, 6)
SEEDS = {"train": 111, "validation": 222, "pilot": 333,
         "v2_train": 4101, "v2_validation": 4102, "v2_test": 4103}
FAMILIES = ("ER", "BA", "WS")


@dataclass
class Case:
    name: str
    family: str
    net: Network
    seed: int


def cases(split, repeats, sizes=SIZES, *, repeat_start=0):
    families = FAMILIES if split in ("validation", "v2_validation", "v2_test") else FAMILIES[:2]
    for family, n, degree, rep in product(families, sizes, DEGREES, range(repeat_start, repeat_start + repeats)):
        seed = int(np.random.SeedSequence([SEEDS[split], FAMILIES.index(family), n, degree, rep]).generate_state(1)[0])
        rng = np.random.default_rng(seed)
        while True:
            draw = int(rng.integers(2**32))
            if family == "ER":
                g = nx.fast_gnp_random_graph(n, degree / (n - 1), seed=draw)
            elif family == "BA":
                g = nx.barabasi_albert_graph(n, degree // 2, seed=draw)
            else:
                g = nx.watts_strogatz_graph(n, degree, 0.15, seed=draw)
            if nx.is_connected(g):
                break
        yield Case(f"{split}-{family}-{n}-{degree}-{rep}", family,
                   Network(ig.Graph(n, list(g.edges()))), seed)
