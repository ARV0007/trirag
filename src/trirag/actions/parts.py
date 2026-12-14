"""Parts agent: what is needed for the fix, and is it in the store?

The store is a small JSON file standing in for the plant's inventory system. The parts agent
never orders anything: when stock is zero it adds a purchase-request DRAFT to the work order,
which a person approves (same rule as work orders).
"""

from __future__ import annotations

import json
from pathlib import Path

INVENTORY = Path(__file__).resolve().parents[3] / "data" / "processed" / "inventory.json"
DEFAULT_STOCK = {
    "6205-2RS": {"name": "Bearing 6205-2RS (deep groove ball, double sealed)", "qty": 2, "lead_days": 2},
    "6203-2RS": {"name": "Bearing 6203-2RS (deep groove ball, double sealed)", "qty": 0, "lead_days": 3},
    "GREASE-LGMT2": {"name": "General purpose bearing grease (NLGI 2)", "qty": 5, "lead_days": 1},
    "SEAL-KIT-6205": {"name": "Contact seal kit for 6205 housing", "qty": 1, "lead_days": 4},
    "INSULATED-6205": {"name": "Insulated (ceramic-coated) bearing 6205", "qty": 0, "lead_days": 10},
    "GROUNDING-RING": {"name": "Shaft grounding ring", "qty": 0, "lead_days": 7},
}
# root cause -> extra parts the fix usually needs (beyond the bearing itself)
EXTRA_FOR_CAUSE = {
    "c_lubrication": ["GREASE-LGMT2"],
    "c_contamination": ["SEAL-KIT-6205", "GREASE-LGMT2"],
    "c_current": ["INSULATED-6205", "GROUNDING-RING"],
}


def stock(path: Path = INVENTORY) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return DEFAULT_STOCK


def bearing_code(bearing_name: str) -> str | None:
    """'6205-2RS JEM SKF' -> '6205-2RS'; '6205' -> '6205-2RS'."""
    if not bearing_name:
        return None
    code = bearing_name.split()[0].upper()
    return code if "-" in code else f"{code}-2RS"


def plan_parts(bearing_name: str, cause_id: str | None, inventory: dict | None = None) -> dict:
    inv = inventory if inventory is not None else stock()
    wanted = [c for c in [bearing_code(bearing_name)] + EXTRA_FOR_CAUSE.get(cause_id or "", []) if c]
    lines, to_order = [], []
    for code in wanted:
        item = inv.get(code)
        if item is None:
            lines.append({"code": code, "name": code, "in_stock": None})
            to_order.append({"code": code, "qty": 1, "lead_days": None})
            continue
        lines.append({"code": code, "name": item["name"], "in_stock": item["qty"]})
        if item["qty"] <= 0:
            to_order.append({"code": code, "qty": 1, "lead_days": item["lead_days"]})
    return {"parts": lines, "purchase_request_draft": to_order}
