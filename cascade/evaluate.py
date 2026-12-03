import json
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from .benchmark import benchmark, write_csv, write_json
from .model import ReservePolicy
from .simulator import HEURISTICS, allocate
from .synthetic import BUDGETS, cases
from .train import digest
from .zoo import ZOO_REV, load_zoo


def frozen_policies(out):
    torch.set_num_threads(1)
    freeze = json.loads((out / "freeze.json").read_text())
    if freeze["budgets"] != list(BUDGETS) or freeze["zoo_revision"] != ZOO_REV:
        raise ValueError("Protocol differs from freeze.json")
    policies = dict.fromkeys(HEURISTICS)
    for kind in ("sage", "mlp"):
        path = out / f"{kind}.pt"
        if digest(path) != freeze["weights_sha256"][kind]:
            raise ValueError(f"Checkpoint mismatch: {kind}")
        model = ReservePolicy(kind)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        policies[kind] = model.eval().allocate
    return freeze, policies


def paired_report(rows, reference, draws, seed, candidate="sage"):
    """Average repeats first, budgets second, and give each operator equal weight."""
    groups = defaultdict(list)
    for row in rows:
        if row["budget"] > 0:
            groups[row["graph"], row["budget"], row["method"]].append(row)
    operators = sorted({operator for operator, _, _ in groups})
    pairs = []
    for operator in operators:
        record = {"operator": operator, "reference": reference}
        for metric in ("mixture", "random", "peak"):
            deltas = []
            for budget in BUDGETS[1:]:
                def score(method):
                    values = groups[operator, budget, method]
                    if not values:
                        raise ValueError(f"Incomplete pair: {operator}, {budget}, {method}")
                    return np.mean([r[metric] for r in values])
                deltas.append(score(candidate) - score(reference))
            record[metric] = 100 * float(np.mean(deltas))
        pairs.append(record)
    index = np.random.default_rng(seed).integers(len(pairs), size=(draws, len(pairs)))
    report = {}
    for metric in ("mixture", "random", "peak"):
        delta = np.asarray([p[metric] for p in pairs])
        ci = np.quantile(delta[index].mean(axis=1), [.025, .975])
        report[metric] = {"mean_pp": float(delta.mean()), "ci95_pp": ci.tolist()}
    return pairs, report


def real_test(out, zoo):
    freeze, policies = frozen_policies(out)
    cohort, manifest = load_zoo(zoo)
    rows = [r for case in cohort for r in benchmark(case, policies)]
    all_pairs = []
    report = {"operators": len(cohort), "revision": ZOO_REV, "comparisons": {}}
    for method in (freeze["comparator"], "mlp"):
        pairs, scores = paired_report(rows, method, **freeze["bootstrap"])
        report["comparisons"][method] = scores
        all_pairs.extend(pairs)
    write_csv(out / "cohort.csv", manifest)
    write_csv(out / "real.csv", rows)
    write_csv(out / "paired.csv", all_pairs)
    write_json(out / "real_summary.json", report)
    print(json.dumps(report, indent=2))


def pso(net, budget, rng, swarm=8, rounds=8):
    if net.n > 32:
        raise ValueError("PSO experiment is limited to synthetic graphs of at most 32 nodes")
    if not budget:
        return np.zeros(net.n)
    # Optimize log-weights. Particle zero starts at the uniform heuristic.
    x = rng.normal(size=(swarm, int(net.eligible.sum())))
    x[0] = 0
    velocity = np.zeros_like(x)
    best_x = x.copy()
    best_score = np.full(swarm, -np.inf)
    nodes = np.arange(net.n)

    def allocation(position):
        weights = np.zeros(net.n)
        weights[net.eligible] = np.exp(position - position.max())
        return allocate(net, budget, weights)

    for _ in range(rounds):
        scores = np.array([net.evaluate(allocation(p), nodes)["mixture"] for p in x])
        improved = scores > best_score
        best_score[improved] = scores[improved]
        best_x[improved] = x[improved]
        leader = best_x[best_score.argmax()]
        velocity = (.6 * velocity + 1.4 * rng.random(x.shape) * (best_x - x)
                    + 1.4 * rng.random(x.shape) * (leader - x))
        x = np.clip(x + velocity, -10, 10)
    return allocation(best_x[best_score.argmax()])


def pso_experiment(out):
    _, policies = frozen_policies(out)
    rows = []
    for case in cases("pilot", 3, sizes=(32,)):
        rows.extend(benchmark(case, policies))
        net = case.net
        for idx, budget in enumerate(BUDGETS):
            rng = np.random.default_rng([case.seed, idx])
            start = perf_counter()
            before = net.calls
            alpha = pso(net, budget, rng)
            inference = net.features_seconds + perf_counter() - start
            start = perf_counter()
            score = net.evaluate(alpha, np.arange(net.n))
            rows.append(dict(graph=case.name, family=case.family, n=net.n, budget=budget,
                             method="pso", repeat=0, **score, added_capacity=float(alpha @ net.load),
                             calls=net.calls-before, inference_seconds=inference,
                             simulation_seconds=perf_counter()-start))
    write_csv(out / "pso.csv", rows)
