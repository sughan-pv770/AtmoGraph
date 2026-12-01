"""CSV and JSON Risk Report Exporter for AtmoGraph simulations."""
from __future__ import annotations

import csv
import io
from typing import Any


STAGE_LABEL = {
    0: "Tier-2 Supplier",
    1: "Tier-1 Supplier",
    2: "Manufacturer",
    3: "Port",
    4: "Distributor",
}


def prediction_to_csv(prediction: dict[str, Any], horizon_days: int = 90) -> str:
    """Serialize impacted supply chain nodes within horizon_days into a CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Node ID",
        "Entity Name",
        "Supply Chain Stage",
        "Is Origin Seed",
        "Predicted Delay (Days)",
        "Risk Score",
        "Wave Arrival (Day)",
    ])

    nodes = [
        n for n in prediction.get("nodes", [])
        if n.get("affected") and (n.get("arrival_day") is None or n["arrival_day"] <= horizon_days)
    ]
    nodes.sort(key=lambda x: (x.get("predicted_delay", 0.0), x.get("risk", 0.0)), reverse=True)

    for n in nodes:
        writer.writerow([
            n["id"],
            n["name"],
            STAGE_LABEL.get(n.get("stage", 2), n.get("label", "Entity")),
            "Yes" if n.get("is_seed") else "No",
            n.get("predicted_delay", 0.0),
            n.get("risk", 0.0),
            n.get("arrival_day") if n.get("arrival_day") is not None else 0,
        ])
    return buf.getvalue()
