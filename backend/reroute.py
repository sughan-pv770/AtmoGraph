"""
AtmoGraph Proactive Shipment Rerouting & Mitigation Engine.

Implements the core executive use-case: when a port or supplier experiences a
disruption, recommends low-risk alternate routes that still reach the impacted
downstream manufacturers or regional distribution hubs, estimating delay days saved.
"""
from __future__ import annotations

from typing import Any

from ml.graph import SupplyGraph


def suggest_reroutes(
    g: SupplyGraph,
    disrupted_ids: list[str],
    predicted_delays: dict[str, float] | None = None,
    max_suggestions: int = 8,
) -> dict[str, Any]:
    """Return ranked rerouting options for disrupted ports or suppliers."""
    disrupted_set = {nid for nid in disrupted_ids if nid in g.index}
    delays = predicted_delays or {}

    if not disrupted_set:
        return {"disrupted_count": 0, "recommendations": []}

    # Index healthy candidates by stage and their downstream targets
    healthy_by_stage: dict[int, list[int]] = {}
    for idx, node in enumerate(g.nodes):
        nid = node["id"]
        if nid not in disrupted_set and node.get("risk", 0.0) < 0.3 and delays.get(nid, 0.0) < 2.0:
            healthy_by_stage.setdefault(node["stage"], []).append(idx)

    recommendations: list[dict[str, Any]] = []

    for nid in sorted(disrupted_set):
        v = g.index[nid]
        node = g.nodes[v]
        stage = node["stage"]
        base_delay = float(delays.get(nid, 18.0))

        # Downstream targets directly served by the disrupted node
        target_edges = g.out_edges[v]
        if not target_edges:
            continue

        direct_targets = {g.dst[e]: g.days[e] for e in target_edges}
        candidates = []

        for cand_idx in healthy_by_stage.get(stage, []):
            cand_node = g.nodes[cand_idx]
            cand_targets = {g.dst[e]: g.days[e] for e in g.out_edges[cand_idx]}
            shared = set(direct_targets) & set(cand_targets)
            if not shared:
                continue

            avg_orig_days = sum(direct_targets[t] for t in shared) / len(shared)
            avg_alt_days = sum(cand_targets[t] for t in shared) / len(shared)
            extra_transit = max(0.0, avg_alt_days - avg_orig_days)
            est_days_saved = round(max(0.0, base_delay - extra_transit), 1)

            candidates.append({
                "alternate_id": cand_node["id"],
                "alternate_name": cand_node["name"],
                "alternate_country": cand_node.get("country") or cand_node.get("region"),
                "shared_downstream_targets": [g.nodes[t]["name"] for t in sorted(shared)],
                "coverage_ratio": round(len(shared) / len(direct_targets), 2),
                "extra_transit_days": round(extra_transit, 1),
                "estimated_delay_saved_days": est_days_saved,
            })

        candidates.sort(
            key=lambda c: (c["coverage_ratio"], c["estimated_delay_saved_days"]),
            reverse=True,
        )

        if candidates:
            recommendations.append({
                "disrupted_id": nid,
                "disrupted_name": node["name"],
                "stage": stage,
                "baseline_delay_days": round(base_delay, 1),
                "best_alternates": candidates[:3],
            })

    recommendations.sort(key=lambda r: r["baseline_delay_days"], reverse=True)
    return {
        "disrupted_count": len(disrupted_set),
        "recommendations": recommendations[:max_suggestions],
    }
