"""Select offline graphs from a pinned Topology Zoo checkout."""
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import igraph as ig

from .simulator import Network
from .synthetic import Case

ZOO_REV = "51118849b99534f01010d885d66321433a7eef9e"
NS = {"g": "http://graphml.graphdrawing.org/xmlns"}


def read_snapshot(path):
    root = ET.parse(path).getroot()
    keys = {k.get("id"): k.get("attr.name") for k in root.findall("g:key", NS)}
    graph = root.find("g:graph", NS)
    meta = {keys[d.get("key")]: (d.text or "").strip() for d in graph.findall("g:data", NS)}
    ids = {n.get("id"): i for i, n in enumerate(graph.findall("g:node", NS))}
    edges = [(ids[e.get("source")], ids[e.get("target")]) for e in graph.findall("g:edge", NS)]
    return meta, ig.Graph(len(ids), edges).simplify()


def snapshots(directory, *, require_backbone=True):
    by_operator = defaultdict(list)
    for path in sorted(directory.glob("*.graphml")):
        meta, graph = read_snapshot(path)
        if meta.get("Layer", "").casefold() != "ip":
            continue
        if require_backbone and meta.get("Backbone", "").casefold() not in {"1", "true"}:
            continue
        operator = " ".join(meta["Network"].casefold().split())
        date = tuple(int(s) for s in re.findall(r"\d+", meta.get("NetworkDate", ""))[:2])
        by_operator[operator].append((date, path.name, graph, meta))
    cohort = []
    manifest = []
    for operator, records in sorted(by_operator.items()):
        date, filename, graph, meta = max(records, key=lambda r: (r[0], r[1]))
        core = graph.connected_components().giant()
        n = core.vcount()
        reason = "included"
        if not 10 <= n <= 200:
            reason = "component size outside 10..200"
        elif core.is_complete():
            reason = "positive budget infeasible"
        manifest.append(dict(operator=operator, file=filename, date=meta.get("NetworkDate", ""),
                             snapshots=len(records), nodes=graph.vcount(), lcc=n,
                             retained=n / graph.vcount(), selection=reason))
        if reason == "included":
            cohort.append(Case(operator, "Zoo", Network(core), len(cohort) + 30000))
    if not cohort:
        raise ValueError("No eligible topologies")
    return cohort, manifest


def load_zoo(root, *, require_backbone=True):
    root = Path(root)
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if rev != ZOO_REV:
        raise ValueError(f"Expected Topology Zoo revision {ZOO_REV}")
    status = subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--", "graphml"], text=True)
    if status:
        raise ValueError("GraphML checkout differs from the pinned revision")
    return snapshots(root / "graphml", require_backbone=require_backbone)
