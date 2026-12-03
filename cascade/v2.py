"""Factorial feature/anchor study, seed ensemble and locked synthetic evaluation."""
import argparse
import json
import os
import platform
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import igraph
import networkx
import numpy as np
import torch

from .benchmark import balanced_scores, benchmark, write_csv, write_json
from .evaluate import frozen_policies
from .model import ReservePolicy
from .simulator import heuristic
from .synthetic import BUDGETS, cases
from .train import digest, policy_step

SEEDS = (5101, 5102, 5103, 5104, 5105)
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Profile:
    train_repeats: int = 84
    val_repeats: int = 3
    test_repeats: int = 4
    epochs: int = 2
    sizes: tuple = (32, 64, 128)


@dataclass(frozen=True)
class Variant:
    kind: str
    extended: bool
    anchor: bool

    @property
    def name(self):
        return f"{self.kind}_{'extended' if self.extended else 'base'}_{'load' if self.anchor else 'uniform'}"

    def model(self):
        return ReservePolicy(self.kind, extended=self.extended, load_anchor=self.anchor)


VARIANTS = [Variant(kind, extended, anchor) for kind in ("sage", "mlp")
            for extended in (False, True) for anchor in (False, True)]


def load_json(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    write_json(tmp, value)
    os.replace(tmp, path)


def job_name(variant, seed):
    return f"{variant.name}_{seed}"


def fit(task):
    out, variant, seed, profile = task
    key = job_name(variant, seed)
    path = out / f"{key}.pt"
    record = out / f"{key}.json"
    if record.exists():
        saved = load_json(record)
        if digest(path) != saved["sha256"]:
            raise ValueError(f"Checkpoint mismatch for {key}")
        return saved
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    training = list(cases("v2_train", profile.train_repeats, profile.sizes))
    val = list(cases("v2_validation", profile.val_repeats, profile.sizes))
    model = variant.model()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    logs = []
    best = -np.inf
    best_epoch = 0
    sim_seconds = update_seconds = 0.
    calls = 0
    for epoch in range(profile.epochs + 1):
        if epoch:
            for i in rng.permutation(len(training)):
                case = training[i]
                budget = rng.choice(BUDGETS[1:])
                before = case.net.calls
                start = perf_counter()
                elapsed_sim = policy_step(model, optimizer, case, budget, .8, rng)
                update_seconds += perf_counter() - start
                sim_seconds += elapsed_sim
                calls += case.net.calls - before
        rows = [r for c in val for r in benchmark(c, {"policy": model.allocate}, sample=8)]
        score = balanced_scores(rows)["policy"]
        logs.append({"epoch": epoch, "validation_s": score})
        if score > best:
            best, best_epoch = score, epoch
            tmp = path.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(path)
    result = dict(variant=asdict(variant), name=key, seed=seed, best_epoch=best_epoch,
                  validation_s=best, history=logs, training_calls=calls,
                  simulation_seconds=sim_seconds, other_update_seconds=update_seconds-sim_seconds,
                  sha256=digest(path))
    atomic_json(record, result)
    print(f"{key}: validation={best:.5f}, epoch={best_epoch}", flush=True)
    return result


def jobs(out, variants, seeds, profile, workers):
    tasks = [(out, v, s, profile) for v in variants for s in seeds]
    if workers == 1:
        return [fit(t) for t in tasks]
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(fit, tasks))


def experiment(out, profile, workers):
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(profile=asdict(profile), seeds=SEEDS, budgets=BUDGETS,
                    optimizer={"lr": .001, "noise": .8, "candidates": 8},
                    real_cohort="new Zoo IP operator names; latest IP snapshot; LCC 10..200; exclude v1 isomorphs",
                    v1_cohort_sha256=digest(ROOT / "results/cohort.csv"),
                    python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                    igraph=igraph.__version__, networkx=networkx.__version__)
    protocol = json.loads(json.dumps(protocol))
    path = out / "protocol.json"
    if path.exists() and load_json(path) != protocol:
        raise ValueError("Use a new output directory for a different protocol or runtime")
    atomic_json(path, protocol)
    first = jobs(out, VARIANTS, SEEDS[:1], profile, workers)
    scores = {item["name"]: item["validation_s"] for item in first}
    winner = max((v for v in VARIANTS if v.kind == "sage"),
                 key=lambda v: scores[job_name(v, SEEDS[0])])
    control = Variant("mlp", winner.extended, winner.anchor)
    extra = jobs(out, [winner, control], SEEDS[1:], profile, workers)
    frozen = dict(winner=asdict(winner), control=asdict(control), seeds=SEEDS,
                  sha256={r["name"]: r["sha256"] for r in first + extra},
                  protocol_sha256=digest(path))
    atomic_json(out / "freeze_v2.json", frozen)
    policies = load_policies(out, include_ablation=True)
    rows = [r for c in cases("v2_test", profile.test_repeats, profile.sizes)
            for r in benchmark(c, policies)]
    write_csv(out / "synthetic_test.csv", rows)
    summary = balanced_scores(rows)
    write_json(out / "synthetic_scores.json", summary)
    print("Frozen winner:", winner.name, "ensemble test S:", summary["sage_ensemble"], flush=True)


def average(policies):
    def predict(net, budget):
        return np.mean([p(net, budget) for p in policies], axis=0)
    return predict


def load_policies(out, include_ablation=False):
    torch.set_num_threads(1)
    frozen = load_json(out / "freeze_v2.json")
    if digest(out / "protocol.json") != frozen["protocol_sha256"]:
        raise ValueError("Protocol changed after freeze")
    winner, control = (Variant(**frozen[key]) for key in ("winner", "control"))
    def load(variant, seed):
        key = job_name(variant, seed)
        path = out / f"{key}.pt"
        if digest(path) != frozen["sha256"][key]:
            raise ValueError(f"Checkpoint mismatch for {key}")
        model = variant.model()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return model.eval().allocate

    _, old = frozen_policies(ROOT / "results")
    policies = dict.fromkeys(("uniform", "load", "degree"))
    policies["v1_sage"] = old["sage"]
    policies["v1_sage_load_50"] = average([old["sage"], lambda n, b: heuristic(n, b, "load", None)])
    for variant in (winner, control):
        members = [load(variant, seed) for seed in frozen["seeds"]]
        for seed, member in zip(frozen["seeds"], members):
            policies[f"{variant.kind}_{seed}"] = member
        policies[f"{variant.kind}_ensemble"] = average(members)
    if include_ablation:
        for variant in VARIANTS:
            if variant not in (winner, control):
                policies[variant.name] = load(variant, frozen["seeds"][0])
    return policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/v2"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--real", type=Path, metavar="ZOO_CHECKOUT")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.real:
        from .v2_holdout import evaluate_holdout
        evaluate_holdout(args.out, args.real)
    else:
        profile = Profile(1, 1, 1, 1, (32,)) if args.smoke else Profile()
        experiment(args.out, profile, args.workers)


if __name__ == "__main__":
    main()
