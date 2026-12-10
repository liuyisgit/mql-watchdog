"""Numbers for the metrics view: the weekly report rebuilt, the real worked rate,
how many leads reach an owner each month, and where leads stop."""

from __future__ import annotations

import pandas as pd

from . import config as cfg
from .data import Package


def _week_start(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert(None).dt.to_period("W-SUN").dt.start_time


def weekly(leads: pd.DataFrame, pkg: Package) -> pd.DataFrame:
    """The weekly report next to the same week rebuilt from raw files, and the real worked rate.

    The report counts an MQL as worked when anyone moved its status off MQL inside
    the window. The real rate counts seller contact (call, email or meeting).
    """
    mqls = leads[leads["kind"].eq("mql")].copy()
    mqls["week_start"] = _week_start(mqls["created_at"])
    rebuilt = mqls.groupby("week_start").agg(
        mqls=("lead_id", "size"),
        status_moved=("report_worked", "sum"),
        seller_contact=("worked", "sum"),
    )
    report = pkg["weekly_report"].copy()
    report["week_start"] = report["week_start"].dt.tz_convert(None)
    out = report.set_index("week_start")[["mqls_created", "mqls_worked"]].join(rebuilt, how="outer").fillna(0)
    out = out.astype(int)
    out["report_pct"] = (out["mqls_worked"] / out["mqls_created"].where(out["mqls_created"] > 0) * 100).round(1)
    out["real_pct"] = (out["seller_contact"] / out["mqls"].where(out["mqls"] > 0) * 100).round(1)
    out["matches_report"] = out["mqls_created"].eq(out["mqls"]) & out["mqls_worked"].eq(out["status_moved"])
    return out.reset_index()


def counted_form_leads(leads: pd.DataFrame) -> pd.DataFrame:
    """Form leads that should have reached a seller.

    Leaves out list imports, duplicates and personal-email fills on low-intent
    forms (those may be filtered on purpose and are held for review).
    """
    held = (leads["kind"].eq("form_fill") & leads["personal_email"]
            & ~leads["form_type"].isin(cfg.HIGH_INTENT_TYPES))
    return leads[leads["source"].eq("form") & ~leads["duplicate"] & ~held]


def reach_by_month(leads: pd.DataFrame) -> pd.DataFrame:
    """Share of form leads that reached an active owner through a delivered alert,
    and how often those were worked."""
    form = counted_form_leads(leads).copy()
    form["month"] = form["created_at"].dt.tz_convert(None).dt.to_period("M").dt.start_time
    form["worked_reached"] = form["reached_owner"] & form["worked"]
    out = form.groupby("month").agg(
        leads=("lead_id", "size"),
        reached=("reached_owner", "sum"),
        worked=("worked_reached", "sum"),
    ).reset_index()
    out["reach_pct"] = (out["reached"] / out["leads"] * 100).round(1)
    out["worked_pct"] = (out["worked"] / out["reached"].where(out["reached"] > 0) * 100).round(1)
    return out


STOP_ORDER = [
    "Worked in time",
    "Never became an MQL",
    "Badge scan loaded as an MQL, no alert",
    "Sent to #mql-unassigned",
    "Routed to an AD who had left",
    "Alert failed",
    "Alert reached an active AD, not worked",
]


def where_stopped(leads: pd.DataFrame) -> pd.Series:
    """The first step where each lead stopped (personal-email fills held for review are left out)."""
    held = (leads["kind"].eq("form_fill") & leads["personal_email"]
            & ~leads["form_type"].isin(cfg.HIGH_INTENT_TYPES))
    rows = leads[~leads["duplicate"] & ~held]
    labels = []
    for r in rows.itertuples(index=False):
        if r.worked:
            labels.append(STOP_ORDER[0])
        elif r.kind == "form_fill":
            labels.append(STOP_ORDER[1])
        elif r.source == "list_import":
            labels.append(STOP_ORDER[2])
        elif r.assigned_to == cfg.UNASSIGNED_OWNER:
            labels.append(STOP_ORDER[3])
        elif not r.owner_active or r.wrong_owner:
            labels.append(STOP_ORDER[4])
        elif str(r.alert_delivered).lower() == "false":
            labels.append(STOP_ORDER[5])
        else:
            labels.append(STOP_ORDER[6])
    counts = pd.Series(labels).value_counts()
    return counts.reindex(STOP_ORDER, fill_value=0)


def worked_by_type(leads: pd.DataFrame) -> pd.DataFrame:
    mqls = leads[leads["kind"].eq("mql")]
    out = mqls.groupby("form_type").agg(mqls=("lead_id", "size"), worked=("worked", "sum"),
                                         status_moved=("report_worked", "sum")).reset_index()
    out["real_pct"] = (out["worked"] / out["mqls"] * 100).round(1)
    out["report_pct"] = (out["status_moved"] / out["mqls"] * 100).round(1)
    out["form_type"] = out["form_type"].map(lambda t: cfg.FORM_TYPE_LABELS.get(t, t))
    return out.sort_values("mqls", ascending=False)
