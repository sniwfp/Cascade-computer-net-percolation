from collections import Counter
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch

from .benchmark import balanced_scores, benchmark, write_csv, write_json
from .model import ReservePolicy
from .simulator import HEURISTICS
from .synthetic import BUDGETS, cases
from .zoo import ZOO_REV

STEPS = 192
CHECKPOINTS = (0, 96, STEPS)
NOISE = (0.35, 0.8)
CANDIDATES = 8


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def policy_step(model, optimizer, case, budget, sigma, rng):
    net = case.net
    mean = model(net, budget)[torch.from_numpy(net.eligible)]
    policy = torch.distributions.Normal(mean, sigma)
    actions = policy.sample((CANDIDATES,))
    shares = actions.double().softmax(dim=1).numpy()
    nodes = rng.choice(net.n, 3, replace=False)
    peak = rng.choice(net.maxima, 1)
    start_sim = perf_counter()
    scores = []
    for share in shares:
        alpha = np.zeros(net.n)
        alpha[net.eligible] = net.n * budget * share
        scores.append(net.evaluate(alpha, nodes, peak)["mixture"])
    simulation_seconds = perf_counter() - start_sim
    reward = torch.tensor(scores, dtype=mean.dtype)
    advantage = reward - (reward.sum() - reward) / (CANDIDATES - 1)
    loss = -(advantage * policy.log_prob(actions).sum(dim=1)).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    optimizer.step()
    return simulation_seconds


def train(out):
    # A frozen experiment is immutable. Start a new output directory to rerun.
    if (out / "freeze.json").exists():
        raise FileExistsError("Use a fresh output directory for another experiment")
    torch.set_num_threads(1)
    training = list(cases("train", 8))
    validation = list(cases("validation", 2))
    baseline_rows = [r for c in validation for r in benchmark(c, HEURISTICS, sample=6)]
    baseline = balanced_scores(baseline_rows)
    write_csv(out / "validation_heuristics.csv", baseline_rows)
    log = []
    selected = {}
    for kind in ("mlp", "sage"):
        best = -np.inf
        for sigma in NOISE:
            torch.manual_seed(901)
            rng = np.random.default_rng(902)
            schedule = np.concatenate([rng.permutation(len(training)) for _ in range(2)])
            model = ReservePolicy(kind)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            seconds = 0.
            calls = Counter()
            for step in range(STEPS + 1):
                if step in CHECKPOINTS:
                    rows = [r for c in validation for r in benchmark(c, {kind: model.allocate}, sample=6)]
                    quality = balanced_scores(rows)[kind]
                    log.append(dict(model=kind, noise=sigma, step=step, score=quality,
                                    training_calls=calls.total(), training_seconds=seconds,
                                    validation_calls=sum(r["calls"] for r in rows)))
                    if quality > best:
                        best = quality
                        torch.save(model.state_dict(), out / f"{kind}.pt")
                        selected[kind] = log[-1]
                if step == STEPS:
                    break
                case = training[schedule[step]]
                budget = rng.choice(BUDGETS[1:])
                start = perf_counter()
                before = case.net.calls
                policy_step(model, optimizer, case, budget, sigma, rng)
                calls[case.name] += case.net.calls - before
                seconds += perf_counter() - start
            print(f"{kind} noise={sigma}: best validation S={best:.4f}", flush=True)
    write_csv(out / "training.csv", log)
    write_json(out / "freeze.json", {
        "zoo_revision": ZOO_REV, "budgets": list(BUDGETS), "heuristic_scores": baseline,
        "comparator": max(baseline, key=baseline.get), "models": selected,
        "weights_sha256": {k: digest(out / f"{k}.pt") for k in selected},
        "primary": "Paired operator mean delta in mixture S, averaged over positive budgets",
        "bootstrap": {"draws": 10000, "seed": 904}, "train_graphs": len(training),
        "validation_graphs": len(validation),
    })
