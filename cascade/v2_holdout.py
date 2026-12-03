"""Disjoint graph-level replication on other IP networks in the same Zoo archive."""
import csv
from collections import defaultdict

from .benchmark import balanced_scores, benchmark, write_csv, write_json
from .evaluate import paired_report
from .train import digest
from .v2 import ROOT, load_json, load_policies
from .zoo import load_zoo, read_snapshot


def disjoint_cohort(zoo, old_manifest):
    cases, manifest = load_zoo(zoo, require_backbone=False)
    with old_manifest.open() as f:
        old = [r for r in csv.DictReader(f) if r["selection"] == "included"]
    excluded_names = {r["operator"] for r in old}
    shapes = defaultdict(list)
    def add(graph):
        shapes[graph.vcount(), graph.ecount()].append(graph)
    for row in old:
        _, graph = read_snapshot(zoo / "graphml" / row["file"])
        add(graph.connected_components().giant())
    by_name = {r["operator"]: r for r in manifest}
    selected = []
    for case in cases:
        graph = case.net.graph
        if case.name in excluded_names:
            by_name[case.name]["selection"] = "v1 operator"
        elif any(graph.isomorphic_bliss(other) for other in shapes[graph.vcount(), graph.ecount()]):
            by_name[case.name]["selection"] = "duplicate topology"
        else:
            selected.append(case)
            add(graph)
    if not selected:
        raise ValueError("No disjoint topologies")
    return selected, manifest


def evaluate_holdout(out, zoo):
    old_manifest = ROOT / "results/cohort.csv"
    protocol = load_json(out / "protocol.json")
    if protocol["v1_cohort_sha256"] != digest(old_manifest):
        raise ValueError("The v1 cohort changed")
    if protocol["profile"]["train_repeats"] != 84:
        raise ValueError("Real evaluation requires the full training profile")
    policies = load_policies(out)
    cohort, manifest = disjoint_cohort(zoo, old_manifest)
    rows = [r for c in cohort for r in benchmark(c, policies)]
    write_csv(out / "real_cohort.csv", manifest)
    write_csv(out / "real_scores.csv", rows)
    comparisons = {}
    for ref in ("load", "v1_sage_load_50", "mlp_ensemble", "sage_5101"):
        _, comparisons[ref] = paired_report(rows, ref, 10000, 904, candidate="sage_ensemble")
    write_json(out / "real_summary.json", dict(operators=len(cohort), scores=balanced_scores(rows),
                                              differences_pp=comparisons))
