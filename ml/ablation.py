"""
GNN Architecture Ablation Study for AtmoGraph.

Compares RippleGNN depth (2, 3, and 5 message-passing layers) and hidden width
(32 vs 64) on held-out synthetic supply chain networks to justify why 5 layers
matches the 4-hop Tier-2 -> Tier-1 -> Manufacturer -> Port -> Distributor topology.

Run:
  python -m ml.ablation
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from ml.features import EDGE_FEATURES, NODE_FEATURES
from ml.model import RippleGNN
from ml.train import build_samples, evaluate, model_predict, random_graph, run_epoch

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "ml" / "artifacts" / "ablation_results.json"


def run_ablation(epochs: int = 8) -> dict:
    torch.manual_seed(42)
    rng = random.Random(42)

    train_graphs = [random_graph(4000 + i, rng) for i in range(10)]
    val_graphs = [random_graph(4100 + i, rng) for i in range(3)]
    test_graphs = [random_graph(4200 + i, rng) for i in range(4)]

    train_data = build_samples(train_graphs, per_graph=10, seed=11)
    val_data = build_samples(val_graphs, per_graph=8, seed=12)
    test_data = build_samples(test_graphs, per_graph=10, seed=13)

    configs = [
        {"name": "2-layer (h=64)", "layers": 2, "hidden": 64},
        {"name": "3-layer (h=64)", "layers": 3, "hidden": 64},
        {"name": "5-layer (h=32)", "layers": 5, "hidden": 32},
        {"name": "5-layer (h=64, full)", "layers": 5, "hidden": 64},
    ]

    results = []
    for cfg in configs:
        t0 = time.time()
        model = RippleGNN(len(NODE_FEATURES), len(EDGE_FEATURES), hidden=cfg["hidden"], layers=cfg["layers"])
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        tl = DataLoader(train_data, batch_size=8, shuffle=True)
        vl = DataLoader(val_data, batch_size=8)

        best_val, best_state = float("inf"), None
        for _ in range(epochs):
            run_epoch(model, tl, opt)
            va = run_epoch(model, vl)
            if va < best_val:
                best_val = va
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        metrics = evaluate(test_data, lambda d, m=model: model_predict(m, d))
        results.append({
            "config": cfg["name"],
            "layers": cfg["layers"],
            "hidden": cfg["hidden"],
            "parameters": sum(p.numel() for p in model.parameters()),
            "train_seconds": round(time.time() - t0, 1),
            "delay_mae_affected": metrics["delay_mae_affected"],
            "delay_r2_in_scope": metrics["delay_r2_in_scope"],
            "affected_f1": metrics["affected_f1"],
            "arrival_mae_days": metrics["arrival_mae_days"],
        })

    payload = {"epochs": epochs, "comparisons": results}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_ablation(), indent=2))
