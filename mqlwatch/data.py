"""Load the data package from a folder or a zip file, parse types and check it.

Uploaded files are treated as untrusted: a zip is read in memory (nothing is
extracted to disk), only the expected CSV names are read, and oversized files
are skipped.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# File -> columns the engine needs. Extra columns are fine.
EXPECTED_COLUMNS = {
    "accounts": ["account_id", "account_name", "region", "country", "segment", "fit_tier",
                 "customer_status", "account_owner", "ad_owner"],
    "contacts": ["contact_id", "account_id", "first_name", "last_name", "email", "country",
                 "title", "seniority", "created_date", "lifecycle_stage"],
    "form_submissions": ["submission_id", "contact_id", "timestamp", "form_id", "form_name",
                         "page", "campaign_id", "source"],
    "mql_events": ["mql_id", "contact_id", "mql_timestamp", "trigger_form_id",
                   "trigger_submission_id", "source", "owner_at_mql", "priority", "status_today"],
    "mql_status_history": ["history_id", "mql_id", "changed_at", "old_status", "new_status",
                           "changed_by", "note"],
    "routing_log": ["routing_id", "mql_id", "assigned_at", "assigned_to", "assigned_by", "reason"],
    "notifications_log": ["notification_id", "mql_id", "channel", "recipient", "sent_at",
                          "delivered", "error"],
    "ad_activity": ["activity_id", "contact_id", "account_id", "timestamp", "type", "user_id"],
    "campaigns": ["campaign_id", "name", "channel", "region", "start_date", "end_date", "spend_usd"],
    "opportunities": ["opp_id", "account_id", "contact_id", "type", "product", "stage", "amount",
                      "created_date", "close_date"],
    "team": ["user_id", "name", "role", "region", "active", "end_date"],
    "territory_changes": ["account_id", "old_ad", "new_ad", "effective_date"],
    "marketing_ops_changelog": ["date", "owner", "change"],
    "weekly_report": ["week_start", "mqls_created", "mqls_worked", "worked_pct"],
}

TIMESTAMP_COLUMNS = {
    "form_submissions": ["timestamp"],
    "mql_events": ["mql_timestamp"],
    "mql_status_history": ["changed_at"],
    "routing_log": ["assigned_at"],
    "notifications_log": ["sent_at"],
    "ad_activity": ["timestamp"],
}
# Dates become midnight UTC so they compare cleanly with timestamps.
DATE_COLUMNS = {
    "contacts": ["created_date"],
    "campaigns": ["start_date", "end_date"],
    "opportunities": ["created_date", "close_date"],
    "team": ["end_date"],
    "territory_changes": ["effective_date"],
    "marketing_ops_changelog": ["date"],
    "weekly_report": ["week_start"],
}
NUMERIC_COLUMNS = {
    "campaigns": ["spend_usd"],
    "opportunities": ["amount"],
    "weekly_report": ["mqls_created", "mqls_worked", "worked_pct"],
}
BOOLEAN_COLUMNS = {"team": ["active"], "notifications_log": ["delivered"]}

MAX_FILE_BYTES = 50 * 1024 * 1024


@dataclass
class Package:
    tables: dict[str, pd.DataFrame]
    source: str
    problems: list[str] = field(default_factory=list)
    readme: str | None = None

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.tables[name]

    @property
    def ok(self) -> bool:
        return not self.problems

    def manifest(self) -> pd.DataFrame:
        rows = []
        for name in EXPECTED_COLUMNS:
            df = self.tables.get(name)
            rows.append({
                "file": f"{name}.csv",
                "rows": 0 if df is None else len(df),
                "status": "missing" if df is None else "ok",
            })
        return pd.DataFrame(rows)


def _clean(name: str, raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for col in df.columns:
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
        df[col] = df[col].where(df[col].map(lambda v: v not in ("", None)), None)
    for col in TIMESTAMP_COLUMNS.get(name, []):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    for col in DATE_COLUMNS.get(name, []):
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.tz_localize("UTC")
    for col in NUMERIC_COLUMNS.get(name, []):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in BOOLEAN_COLUMNS.get(name, []):
        df[col] = df[col].map(lambda v: str(v).strip().lower() == "true")
    return df


def _check(tables: dict[str, pd.DataFrame]) -> list[str]:
    problems = []
    for name, cols in EXPECTED_COLUMNS.items():
        if name not in tables:
            problems.append(f"{name}.csv is missing")
            continue
        missing = [c for c in cols if c not in tables[name].columns]
        if missing:
            problems.append(f"{name}.csv is missing columns: {', '.join(missing)}")
    return problems


def _read_csv(handle) -> pd.DataFrame:
    return pd.read_csv(handle, dtype=object, keep_default_na=False)


def load_folder(path: str | Path) -> Package:
    """Read every expected CSV from a folder (searched recursively)."""
    root = Path(path).expanduser()
    tables, readme = {}, None
    if not root.exists():
        return Package({}, str(root), [f"Folder not found: {root}"])
    for name in EXPECTED_COLUMNS:
        hits = sorted(root.rglob(f"{name}.csv"))
        if hits and hits[0].stat().st_size <= MAX_FILE_BYTES:
            tables[name] = _clean(name, _read_csv(hits[0]))
    readmes = sorted(root.rglob("README.md"))
    if readmes:
        readme = readmes[0].read_text(encoding="utf-8", errors="replace")
    return Package(tables, str(root), _check(tables), readme)


def load_zip(data: bytes, label: str = "uploaded zip") -> Package:
    """Read the expected CSVs from a zip held in memory. Nothing is extracted."""
    tables, readme = {}, None
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return Package({}, label, ["That file isn't a valid zip."])
    with archive:
        for info in archive.infolist():
            if info.is_dir() or info.file_size > MAX_FILE_BYTES:
                continue
            base = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
            stem = base[:-4] if base.endswith(".csv") else None
            if stem in EXPECTED_COLUMNS and stem not in tables:
                with archive.open(info) as fh:
                    tables[stem] = _clean(stem, _read_csv(fh))
            elif base == "README.md" and readme is None:
                readme = archive.read(info).decode("utf-8", errors="replace")
    return Package(tables, label, _check(tables), readme)
