"""Distance-biased graph Transformer distilled from feasible simulator allocations."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .benchmark import write_csv, write_json
from .simulator import heuristic
from .synthetic import BUDGETS, cases
from .v3 import sparse_case


class AttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.distance_bias = nn.Embedding(17, heads)
        self.projection = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GELU(), nn.Dropout(.1), nn.Linear(4 * width, width))

    def forward(self, x, distance, valid):
        batch, nodes, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(
            batch, nodes, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4).unbind()
        bias = self.distance_bias(distance).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~valid[:, None, None, :], -torch.inf)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.projection(attn.transpose(1, 2).reshape(batch, nodes, width))
        return x + self.ff(x)


class CapacityTransformer(nn.Module):
    def __init__(self, width=192, heads=6, layers=6):
        super().__init__()
        self.input = nn.Linear(8, width)
        self.blocks = nn.ModuleList(AttentionBlock(width, heads) for _ in range(layers))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, distance, valid, eligible):
        h = self.input(x)
        for block in self.blocks:
            h = block(h, distance, valid)
        # Bounded correction to log initial load. Exact zero initialization gives load allocation.
        logits = x[:, :, 1].expm1().clamp_min(1e-12).log() + 4 * self.output(h).squeeze(-1).tanh()
        return logits.masked_fill(~eligible, -torch.inf)


def example(net, budget, target=None):
    x = np.column_stack((np.log1p(net.degree), np.log1p(net.load), net.clustering,
                         np.full(net.n, budget), net.extra_features))
    return (torch.tensor(x, dtype=torch.float32),
            torch.tensor(np.minimum(net.graph.distances(), 16), dtype=torch.long),
            torch.from_numpy(net.eligible), target)


def batchify(items, device):
    size = max(len(x) for x, *_ in items)
    batch = len(items)
    features = torch.zeros(batch, size, 8)
    distances = torch.zeros(batch, size, size, dtype=torch.long)
    valid = torch.zeros(batch, size, dtype=torch.bool)
    eligible = torch.zeros_like(valid)
    targets = torch.zeros(batch, size)
    for i, (x, d, mask, target) in enumerate(items):
        n = len(x)
        features[i, :n], distances[i, :n, :n] = x, d
        valid[i, :n], eligible[i, :n] = True, mask
        if target is not None:
            targets[i, :n] = torch.from_numpy(target)
    return [a.to(device) for a in (features, distances, valid, eligible, targets)]


def teacher(net, budget, rng, small):
    # Sampled scenarios are shared across candidates. Include uniform and load as anchors.
    nodes = rng.choice(net.n, min(net.n, 12), replace=False)
    peaks = net.maxima
    fractions = np.stack([heuristic(net, budget, name, rng)[net.eligible] / (budget * net.n)
                          for name in ("uniform", "load", "degree")])
    best_score, best = -1., fractions[1]
    center, scale = np.log(best), 1.
    for _ in range(2 if small else 5):
        z = center + scale * rng.normal(size=(4 if small else 20, len(best)))
        raw = np.exp(z - z.max(axis=1, keepdims=True))
        candidates = np.concatenate((fractions, raw / raw.sum(axis=1, keepdims=True)))
        scores = []
        for candidate in candidates:
            alpha = np.zeros(net.n)
            alpha[net.eligible] = budget * net.n * candidate
            scores.append(net.evaluate(alpha, nodes, peaks)["mixture"])
        elite = np.argsort(scores)[-4:]
        if scores[elite[-1]] > best_score:
            best_score, best = scores[elite[-1]], candidates[elite[-1]].copy()
        center = np.log(candidates[elite]).mean(axis=0)
        scale *= .8
    target = np.zeros(net.n, dtype=np.float32)
    target[net.eligible] = best
    return target


def graphs(split, smoke):
    repetitions = {"train": 64, "validation": 3, "test": 4}
    offsets = {"train": 5100, "validation": 6100, "test": 7100}
    source = "v2_train" if split == "train" else "v2_test"
    for i, case in enumerate(cases(source, 1 if smoke else repetitions[split],
                                   (16,) if smoke else (32, 64), repeat_start=offsets[split])):
        yield sparse_case(case) if i % 2 == 0 else case


@torch.no_grad()
def evaluate(model, dataset, device):
    model.eval()
    rows = []
    for case in dataset:
        net = case.net
        for b in BUDGETS[1:]:
            x, d, valid, eligible, _ = batchify([example(net, b)], device)
            shares = model(x, d, valid, eligible).double().softmax(dim=1)[0].cpu().numpy()
            alpha = shares * net.n * b
            if not np.isfinite(alpha).all() or not np.isclose(alpha.sum(), net.n*b) or alpha[~net.eligible].any():
                raise ValueError("Invalid allocation")
            for name, a in (("transformer", alpha), ("load", heuristic(net, b, "load", None))):
                rows.append(dict(graph=case.name, budget=b, method=name,
                                 **net.evaluate(a, np.arange(net.n))))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(841)
    device = torch.device("cpu" if args.smoke else "cuda")
    model = CapacityTransformer().to(device)
    params = sum(p.numel() for p in model.parameters())
    print("Device", device, "parameters", params, flush=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(841)
    data = []
    for i, c in enumerate(graphs("train", args.smoke)):
        for b in BUDGETS[1:]:
            data.append(example(c.net, b, teacher(c.net, b, rng, args.smoke)))
        if i % 32 == 0:
            print("Teacher graphs", i+1, flush=True)
    val = list(graphs("validation", args.smoke))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.01)
    epochs = 2 if args.smoke else 60
    batch_size = 4 if args.smoke else 32
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-5)
    best = -1.
    history = []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(data))
        for start in range(0,len(order),batch_size):
            x,d,valid,mask,target = batchify([data[j] for j in order[start:start+batch_size]],device)
            logits = model(x,d,valid,mask)
            loss = -(target * logits.log_softmax(1).masked_fill(~mask,0)).sum(1).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        schedule.step()
        if args.smoke or (epoch+1)%5==0 or epoch==0:
            rows = evaluate(model,val,device)
            score = np.mean([r["mixture"] for r in rows if r["method"]=="transformer"])
            history.append(dict(epoch=epoch+1,validation_s=score))
            print(history[-1],flush=True)
            if score > best:
                best = score
                torch.save(model.state_dict(),out/"best.pt")
    model.load_state_dict(torch.load(out/"best.pt",map_location=device,weights_only=True))
    rows = evaluate(model,graphs("test",args.smoke),device)
    write_csv(out/"test.csv",rows)
    write_json(out/"metrics.json",dict(smoke=args.smoke,device=str(device),
        hardware=torch.cuda.get_device_name() if device.type=="cuda" else "CPU", parameters=params,
        train_graphs=len(data)//4,history=history,test={
            m:np.mean([r["mixture"] for r in rows if r["method"]==m]) for m in ("load","transformer")}))


if __name__=="__main__":
    main()
