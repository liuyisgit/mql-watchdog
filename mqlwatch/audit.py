"""People's decisions on what the agent and the AI said.

Every approve or overrule is appended to a CSV with who, when and why. An
overrule that says "this is expected" teaches the agent: the incident is shown
as expected from then on instead of open.
"""

from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

STATE_DIR = Path(os.environ.get("WATCHDOG_STATE_DIR", ".watchdog"))
DECISIONS = STATE_DIR / "decisions.csv"
FIELDS = ["at", "by", "item_type", "item_id", "ai_source", "ai_said", "decision", "reason"]

AGREE = "Agree"
OVERRULE_CAUSE = "Overrule: different cause"
OVERRULE_EXPECTED = "Overrule: this is expected, stop flagging it"
APPROVE = "Approve the action"
REJECT = "Overrule the action"


def record(item_type: str, item_id: str, decision: str, reason: str = "", ai_source: str = "",
           ai_said: str = "", by: str | None = None) -> dict:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "by": by or os.environ.get("WATCHDOG_USER", "reviewer"),
        "item_type": item_type, "item_id": item_id, "ai_source": ai_source,
        "ai_said": ai_said, "decision": decision, "reason": reason,
    }
    new = not DECISIONS.exists()
    with DECISIONS.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    return row


def load() -> pd.DataFrame:
    if not DECISIONS.exists():
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(DECISIONS, dtype=str, keep_default_na=False)


def latest_for(item_id: str) -> dict | None:
    df = load()
    df = df[df["item_id"].eq(item_id)]
    return None if df.empty else df.iloc[-1].to_dict()


def expected_keys() -> set:
    """Incident keys a person marked as expected, unless a later decision undid it."""
    df = load()
    if df.empty:
        return set()
    last = df[df["item_type"].eq("incident")].groupby("item_id").tail(1)
    return set(last.loc[last["decision"].eq(OVERRULE_EXPECTED), "item_id"])
