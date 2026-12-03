import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .simulator import HEURISTICS, heuristic
from .synthetic import BUDGETS, cases


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def benchmark(case, policies, sample=None):
    net = case.net
    nodes = np.arange(net.n)
    if sample is not None:
        nodes = np.random.default_rng(case.seed).choice(nodes, min(net.n, sample), replace=False)
    rows = []
    for budget_idx, budget in enumerate(BUDGETS):
        for method in policies:
            repeats = 3 if method == "random" and budget else 1
            for repeat in range(repeats):
                rng = np.random.default_rng([case.seed, budget_idx, repeat])
                start = perf_counter()
                if method in HEURISTICS:
                    alpha = heuristic(net, budget, method, rng)
                else:
                    alpha = policies[method](net, budget)
                inference = net.features_seconds + perf_counter() - start
                before = net.calls
                start = perf_counter()
                score = net.evaluate(alpha, nodes)
                rows.append(dict(graph=case.name, family=case.family, n=net.n,
                                 budget=budget, method=method, repeat=repeat, **score,
                                 added_capacity=float(alpha @ net.load), calls=net.calls-before,
                                 inference_seconds=inference, simulation_seconds=perf_counter()-start))
    return rows


def balanced_scores(rows):
    graph_values = defaultdict(list)
    for r in rows:
        if r["budget"] > 0:
            graph_values[r["method"], r["family"], r["graph"], r["budget"]].append(r["mixture"])
    family_values = defaultdict(list)
    for (method, family, _, _), values in graph_values.items():
        family_values[method, family].append(np.mean(values))
    totals = defaultdict(list)
    for (method, _), values in family_values.items():
        totals[method].append(np.mean(values))
    return {k: float(np.mean(v)) for k, v in totals.items()}


def pilot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for case in cases("pilot", 3):
        rows.extend(benchmark(case, HEURISTICS, sample=12))
    write_csv(out / "pilot.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    for axis_row, family in zip(axes, ("ER", "BA")):
        for ax, metric, label in zip(axis_row, ("random", "peak"), ("случайный отказ", "максимальная нагрузка")):
            for method in HEURISTICS:
                avg = [np.mean([r[metric] for r in rows if (r["family"], r["method"], r["budget"]) == (family, method, b)]) for b in BUDGETS]
                ax.plot(BUDGETS, avg, marker="o", ms=3, label=method)
            ax.set_title(f"{family} · {label}")
            ax.grid(alpha=.2)
            ax.set_ylim(0, 1)
    fig.supxlabel("Средний относительный резерв")
    fig.supylabel("Доля узлов в крупнейшей компоненте")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4)
    fig.tight_layout(rect=(.025, .02, 1, .94))
    fig.savefig(out / "pilot.png", dpi=160)
    plt.close(fig)
