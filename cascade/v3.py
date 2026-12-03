"""Controlled comparison of dense and mixed-topology synthetic training."""
import argparse
import json
from collections import defaultdict
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import igraph as ig
import numpy as np
import torch

from .benchmark import benchmark, balanced_scores, write_csv, write_json
from .evaluate import pso
from .model import ReservePolicy
from .simulator import Network, heuristic
from .synthetic import Case, cases, BUDGETS
from .train import digest
from .v2 import ROOT, SEEDS, average, atomic_json, load_json
from .v2_holdout import disjoint_cohort


def sparse_case(case):
    """Keep a random spanning tree and about 0.22*N additional edges."""
    graph = case.net.graph
    rng = np.random.default_rng([64719, case.seed])
    edges = graph.get_edgelist()
    tree = graph.spanning_tree(weights=rng.random(len(edges)), return_tree=False)
    others = rng.permutation(sorted(set(range(len(edges))) - set(tree)))
    keep = list(tree) + list(others[:round(.22 * graph.vcount())])
    net = Network(ig.Graph(graph.vcount(), [edges[i] for i in keep]))
    return Case(case.name + "-sparse", case.family + "-sparse", net, case.seed)


def dataset(split, repeats, sizes=(32, 64, 128)):
    # Use v2 generator on new, disjoint repetition indices. No v2 graphs reused.
    offset = {"train": 1000, "validation": 2000, "test": 3000}[split]
    source = "v2_train" if split == "train" else "v2_test"
    # Generate only the requested repetitions without materializing preceding graphs.
    for case in cases(source, repeats, sizes, repeat_start=offset):
        yield case


def validation(repeats, sizes):
    for case in dataset("validation", repeats, sizes):
        yield case
        yield sparse_case(case)


def update(model, optimizer, case, budget, rng):
    net = case.net
    mean = model(net, budget)[torch.from_numpy(net.eligible)]
    dist = torch.distributions.Normal(mean, .8)
    actions = dist.sample((8,))
    shares = actions.double().softmax(dim=1).numpy()
    nodes = rng.choice(net.n, 3, replace=False)
    peak = net.maxima[int(rng.random() * len(net.maxima))]
    rewards = []
    start = perf_counter()
    for share in shares:
        alpha = np.zeros(net.n)
        alpha[net.eligible] = budget * net.n * share
        # Keep 32 calls per update even when a sampled node coincides with the peak.
        random_score = np.mean([net.cascade(alpha, int(i)) for i in nodes])
        peak_score = net.cascade(alpha, int(peak))
        rewards.append((random_score + peak_score) / 2)
    simulation = perf_counter() - start
    reward = torch.tensor(rewards, dtype=mean.dtype)
    advantage = reward - (reward.sum() - reward) / 7
    loss = -(advantage * dist.log_prob(actions).sum(1)).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
    optimizer.step()
    return simulation


def fit(task):
    out, arm, seed, repeats, val_repeats, sizes = task
    key = f"{arm}_{seed}"
    path = out / f"{key}.pt"
    record = out / f"{key}.json"
    if record.exists():
        value = load_json(record)
        if digest(path) != value["sha256"]:
            raise ValueError(f"Corrupt checkpoint {key}")
        return value
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    base = list(dataset("train", repeats, sizes))
    training = [sparse_case(c) if arm == "mixed" and i % 2 == 0 else c
                for i, c in enumerate(base)]
    val = list(validation(val_repeats, sizes))
    model = ReservePolicy("sage", extended=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    best, best_epoch = -np.inf, 0
    history = []
    simulation = total = 0.
    for epoch in range(3):
        if epoch:
            for i in rng.permutation(len(training)):
                budget = rng.choice(BUDGETS[1:])
                start = perf_counter()
                simulation += update(model, optimizer, training[i], budget, rng)
                total += perf_counter() - start
        rows = [r for c in val for r in benchmark(c, {"model": model.allocate}, sample=8)]
        score = balanced_scores(rows)["model"]
        history.append(dict(epoch=epoch, validation_s=score))
        if score > best:
            best, best_epoch = score, epoch
            tmp = path.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(path)
    value = dict(arm=arm, seed=seed, history=history, best_epoch=best_epoch,
                 training_graphs=len(training), updates=2*len(training),
                 training_calls=64*len(training), simulation_seconds=simulation,
                 other_update_seconds=total-simulation, sha256=digest(path))
    atomic_json(record, value)
    print(key, best, flush=True)
    return value


def policies(out):
    protocol = load_json(out / "protocol.json")
    freeze = load_json(out / "freeze.json")
    if digest(out / "protocol.json") != freeze["protocol_sha256"]:
        raise ValueError("Protocol changed")
    result = {"load": None, "uniform": None}
    for arm in ("dense", "mixed"):
        members = []
        for seed in protocol["seeds"]:
            key = f"{arm}_{seed}"
            path = out / f"{key}.pt"
            if digest(path) != freeze["sha256"][key]:
                raise ValueError("Checkpoint changed")
            model = ReservePolicy("sage", extended=True)
            model.load_state_dict(torch.load(path, weights_only=True))
            member = model.eval().allocate
            result[key] = member
            members.append(member)
        result[arm] = average(members)
    return result


def evaluate(out, test_repeats):
    torch.set_num_threads(1)
    methods = policies(out)
    rows = []
    for original in dataset("test", test_repeats, (32,)):
        for case in (original, sparse_case(original)):
            net = case.net
            result = benchmark(case, methods)
            # Best of load heuristic and three independent PSO runs is a feasible
            # reference, never a mathematical optimum.
            for bidx, budget in enumerate(BUDGETS[1:]):
                allocations = [heuristic(net, budget, "load", None)]
                allocations += [pso(net, budget, np.random.default_rng([7301, case.seed, bidx, s]),
                                    swarm=8, rounds=16) for s in range(3)]
                score = max(net.evaluate(a, np.arange(net.n))["mixture"] for a in allocations)
                result.append(dict(graph=case.name, family=case.family, n=net.n,
                                   budget=budget, method="search_reference", repeat=0,
                                   random="", peak="", mixture=score, added_capacity="",
                                   calls="", inference_seconds="", simulation_seconds=""))
            rows.extend(result)
    write_csv(out / "test.csv", rows)
    summary = {}
    for family in sorted({r["family"] for r in rows}):
        selected = [r for r in rows if r["family"] == family]
        scores = balanced_scores(selected)
        base, ref = scores["load"], scores["search_reference"]
        summary[family] = dict(scores=scores, gap_closed={arm: (scores[arm]-base)/(ref-base)
                                                        if ref > base else None
                                                        for arm in ("dense", "mixed")})
    write_json(out / "summary.json", summary)
    aggregate_results(out, rows)
    print(json.dumps(summary, indent=2), flush=True)


def aggregate_results(out, rows):
    # Pair the arms on each graph and average budgets before resampling graphs.
    aggregates = {}
    for stage, suffix in (("original", False), ("sparse", True)):
        selected = [r for r in rows if r["family"].endswith("-sparse") == suffix and r["budget"] > 0]
        scores = balanced_scores(selected)
        per_graph = defaultdict(dict)
        for method in ("dense", "mixed"):
            for graph in {r["graph"] for r in selected}:
                per_graph[graph][method] = np.mean([r["mixture"] for r in selected
                                                   if r["method"] == method and r["graph"] == graph])
        delta = np.array([v["mixed"]-v["dense"] for v in per_graph.values()])
        draws = np.random.default_rng(991).integers(len(delta), size=(10000, len(delta)))
        lo, hi = np.quantile(delta[draws].mean(axis=1)*100, [.025, .975])
        ref, baseline = scores["search_reference"], scores["load"]
        aggregates[stage] = dict(scores=scores, mixed_minus_dense_pp=100*delta.mean(),
            ci95_pp=[lo, hi], gap_closed={arm:(scores[arm]-baseline)/(ref-baseline)
                                         for arm in ("dense", "mixed")},
            graphs=len(per_graph))
    write_json(out / "aggregate.json", aggregates)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/v3"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--real", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.real:
        cohort, manifest = disjoint_cohort(args.real, ROOT / "results/cohort.csv")
        p = policies(args.out)
        rows = [r for c in cohort for r in benchmark(c, p)]
        write_csv(args.out / "real.csv", rows)
        write_json(args.out / "real_summary.json", balanced_scores(rows))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    repeats, val_repeats, test_repeats = (1, 1, 1) if args.smoke else (84, 3, 4)
    sizes = (32,) if args.smoke else (32, 64, 128)
    seeds = SEEDS[:1] if args.smoke else SEEDS
    protocol = json.loads(json.dumps(dict(repeats=repeats, sizes=sizes, seeds=seeds,
        epochs=2, validation_repeats=val_repeats, test_repeats=test_repeats,
        training_sparse_fraction=.5, extra_edges_fraction=.22, candidates=8,
        training_calls_per_update=32, torch=str(torch.__version__), numpy=np.__version__)))
    path = args.out / "protocol.json"
    if path.exists() and load_json(path) != protocol:
        raise ValueError("Use a fresh output directory")
    atomic_json(path, protocol)
    tasks = [(args.out, arm, seed, repeats, val_repeats, sizes)
             for arm in ("dense", "mixed") for seed in seeds]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        records = list(pool.map(fit, tasks))
    atomic_json(args.out / "freeze.json", dict(protocol_sha256=digest(path),
        sha256={f"{r['arm']}_{r['seed']}": r["sha256"] for r in records}))
    evaluate(args.out, test_repeats)


if __name__ == "__main__":
    main()
