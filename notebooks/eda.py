"""
AtmoGraph Exploratory Data Analysis (EDA) script.

Computes structural supply-chain metrics on the 1,088-node network:
  - Node and edge distributions by tier/stage
  - Country and industry concentration
  - Top bottleneck ports and suppliers by multi-hop downstream reach
  - Inventory buffer & transit/lead-time statistics

Run:
  python notebooks/eda.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

from generate_graph import generate
from ml.graph import from_generator

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "notebooks" / "output"


def run_eda() -> dict:
    raw_nodes, raw_edges = generate()
    g = from_generator(raw_nodes, raw_edges)

    G = nx.DiGraph()
    for n in g.nodes:
        G.add_node(n["id"], **n)
    for s_idx, d_idx, w, d in zip(g.src, g.dst, g.weight, g.days):
        G.add_edge(g.nodes[s_idx]["id"], g.nodes[d_idx]["id"], weight=w, days=d)

    stage_names = {0: "Tier-2 Supplier", 1: "Tier-1 Supplier", 2: "Manufacturer", 3: "Port", 4: "Distributor"}
    stage_counts = Counter(stage_names[n["stage"]] for n in g.nodes)
    country_counts = Counter(n["country"] for n in g.nodes if n.get("country"))
    industry_counts = Counter(n["industry"] for n in g.nodes if n.get("industry"))

    # Compute downstream reach for every Port and Manufacturer
    port_reach = []
    for n in g.nodes:
        if n["label"] == "Port":
            desc = nx.descendants(G, n["id"])
            anc = nx.ancestors(G, n["id"])
            port_reach.append({
                "id": n["id"],
                "name": n["name"],
                "country": n["country"],
                "upstream_suppliers_and_mfrs": len(anc),
                "downstream_distributors": len(desc),
                "in_degree": G.in_degree(n["id"]),
                "out_degree": G.out_degree(n["id"]),
            })
    port_reach.sort(key=lambda x: x["upstream_suppliers_and_mfrs"], reverse=True)

    in_degrees = [G.in_degree(n["id"]) for n in g.nodes]
    out_degrees = [G.out_degree(n["id"]) for n in g.nodes]
    buffers = [n["buffer_days"] for n in g.nodes]

    summary = {
        "total_nodes": g.num_nodes,
        "total_edges": g.num_edges,
        "density": round(nx.density(G), 6),
        "is_dag": nx.is_directed_acyclic_graph(G),
        "stage_counts": dict(stage_counts),
        "country_counts": dict(country_counts.most_common()),
        "industry_counts": dict(industry_counts.most_common()),
        "degree_stats": {
            "mean_in_degree": round(float(np.mean(in_degrees)), 2),
            "max_in_degree": int(np.max(in_degrees)),
            "mean_out_degree": round(float(np.mean(out_degrees)), 2),
            "max_out_degree": int(np.max(out_degrees)),
        },
        "edge_days_stats": {
            "mean_days": round(float(np.mean(g.days)), 2),
            "median_days": round(float(np.median(g.days)), 2),
            "max_days": int(np.max(g.days)),
        },
        "buffer_days_stats": {
            "mean_buffer": round(float(np.mean(buffers)), 2),
            "median_buffer": round(float(np.median(buffers)), 2),
        },
        "top_bottleneck_ports": port_reach[:6],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_eda()
    print(json.dumps(res, indent=2))
