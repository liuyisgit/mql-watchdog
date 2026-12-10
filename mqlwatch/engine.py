"""The watchdog engine.

It follows every lead through the five steps of the handoff:

    1. The form fill became an MQL
    2. The MQL has an owner
    3. The owner is the right person and still works here
    4. The owner's alert was delivered
    5. A seller contacted the person inside the response window

For each problem it records when the problem became visible, and the action the
agent takes. Problems that share a cause are grouped into incidents.

Everything here is deterministic. No AI model is called in this file: the rules
decide, and llm.py only explains. Running the engine "as of" a moment shows
exactly what the agent would have known and done at that moment.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time

import pandas as pd
from pandas.tseries.offsets import BDay

from . import config as cfg
from .data import Package

STEPS = {
    1: "Became an MQL",
    2: "Has an owner",
    3: "Right owner",
    4: "Alert delivered",
    5: "Seller acted",
}
BLOCKING_CHECKS = {"missing_mql", "no_owner", "owner_inactive", "alert_missing", "alert_failed"}
SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}

# Which checks make up each kind of incident, and how to describe what the agent did.
DEFINING_CHECKS = {
    "new_forms": {"missing_mql"}, "partial_form": {"missing_mql"}, "personal_email_fills": {"missing_mql"},
    "channel": {"alert_failed"}, "routing_stale": {"owner_inactive", "owner_left"}, "unassigned": {"no_owner"},
    "list_import": {"alert_missing"}, "alerts_missing": {"alert_missing"},
    "auto_convert": {"converted_without_contact"}, "customers_to_ads": {"customer_to_ad"},
    "ignored": {"sla_breached"},
}
# (one, many) wording for what the agent did, used by the digest and the incident cards
DONE_PHRASES = {
    "missing_mql": ("missed MQL created and routed", "missed MQLs created and routed"),
    "no_owner": ("unassigned lead routed", "unassigned leads routed"),
    "owner_inactive": ("lead re-routed", "leads re-routed"),
    "owner_left": ("lead re-routed", "leads re-routed"),
    "alert_failed": ("failed alert re-sent as a DM", "failed alerts re-sent as DMs"),
    "alert_missing": ("missing alert sent", "missing alerts sent"),
    "customer_to_ad": ("AE told about their customer's lead", "AEs told about their customers' leads"),
    "converted_without_contact": ("record flagged", "records flagged"),
    "sla_at_risk": ("owner nudged", "owners nudged"),
    "sla_breached": ("missed window escalated", "missed windows escalated"),
}
WAITING_PHRASES = {
    "missing_mql": ("personal-email fill held for review", "personal-email fills held for review"),
    "no_owner": ("routing suggestion waiting for a yes", "routing suggestions waiting for a yes"),
    "alert_missing": ("imported lead held for a decision", "imported leads held for a decision"),
}
ESCALATED_PHRASES = {
    "missing_mql": ("missed MQL sent to a person to route", "missed MQLs sent to a person to route"),
    "no_owner": ("unassigned lead with nothing to route on sent to a person",
                 "unassigned leads with nothing to route on sent to a person"),
    "owner_inactive": ("lead sent to a person to re-route", "leads sent to a person to re-route"),
    "owner_left": ("lead sent to a person to re-route", "leads sent to a person to re-route"),
    "sla_breached": ("missed window escalated", "missed windows escalated"),
}


def describe(check: str, mode: str, n: int) -> str:
    """'4 failed alerts re-sent as DMs', for digests and incident cards."""
    table = {"approval": WAITING_PHRASES, "escalate": ESCALATED_PHRASES}.get(mode, DONE_PHRASES)
    fallback = {"approval": ("waiting for a yes",) * 2, "escalate": ("sent to a person",) * 2}.get(mode, (check, check))
    one, many = table.get(check, fallback)
    return f"{n} {one if n == 1 else many}"


@dataclass
class Result:
    leads: pd.DataFrame
    findings: pd.DataFrame
    incidents: pd.DataFrame
    actions: pd.DataFrame
    people: dict
    pkg: Package

    def who(self, user_id) -> str:
        return who(self.people, user_id)


def who(people: dict, user_id) -> str:
    if not isinstance(user_id, str):
        return "nobody"
    name = people.get(user_id)
    return f"{name} ({user_id})" if name else user_id


def form_type(name, page) -> str:
    name = name if isinstance(name, str) else ""
    page = page if isinstance(page, str) else ""
    if name in cfg.FORM_TYPES_BY_NAME:
        return cfg.FORM_TYPES_BY_NAME[name]
    if name.startswith(cfg.GATED_NAME_PREFIX):
        return "gated_content"
    if page in cfg.FORM_TYPES_BY_PAGE:
        return cfg.FORM_TYPES_BY_PAGE[page]
    if page.startswith(cfg.GATED_PAGE_PREFIX):
        return "gated_content"
    return "other"


def deadline_for(created_at: pd.Timestamp, ftype: str) -> pd.Timestamp:
    if ftype in cfg.HAND_RAISER_TYPES:
        return created_at + cfg.HAND_RAISER_WINDOW
    return created_at + BDay(cfg.DEFAULT_WINDOW_BUSINESS_DAYS)


def day(ts) -> str:
    """'Sep 1' on every platform (strftime's %-d isn't portable)."""
    return f"{ts:%b} {ts.day}" if isinstance(ts, pd.Timestamp) and pd.notna(ts) else ""


def stamp(ts) -> str:
    """'2026-09-01 16:08 UTC': unambiguous for people and for the model."""
    return f"{pd.Timestamp(ts):%Y-%m-%d %H:%M} UTC" if pd.notna(ts) else "none"


def is_personal(email) -> bool:
    if not isinstance(email, str) or "@" not in email:
        return False
    return email.rsplit("@", 1)[1].lower() in cfg.PERSONAL_EMAIL_DOMAINS


# --- Routing -------------------------------------------------------------------

class Router:
    """Works out who should own a lead at a given moment, using a fixed fallback chain."""

    def __init__(self, pkg: Package):
        team = pkg["team"]
        self.team = team.set_index("user_id")
        self.accounts = pkg["accounts"].set_index("account_id")
        self.moves = pkg["territory_changes"].sort_values("effective_date")
        known = (pkg["accounts"].dropna(subset=["country", "region"])
                 .groupby("country")["region"].agg(lambda s: s.mode().iat[0]).to_dict())
        self.country_region = {**cfg.COUNTRY_REGION_FALLBACK, **known}
        ads = team[team["role"].eq("AD")]
        self.ads_by_region = {r: sorted(ads.loc[ads["region"].eq(r), "user_id"]) for r in cfg.REGIONS}
        log = pkg["routing_log"]
        self.assignments = {
            user: pd.DatetimeIndex(grp["assigned_at"].sort_values())
            for user, grp in log.groupby("assigned_to")
        }

    def is_active(self, user, at) -> bool:
        if not isinstance(user, str) or user not in self.team.index:
            return False
        end = self.team.at[user, "end_date"]
        return pd.isna(end) or at < end

    def account_ad(self, account_id, at):
        """The AD on the account at that moment, applying territory moves by their effective date."""
        if not isinstance(account_id, str) or account_id not in self.accounts.index:
            return None, None
        owner = self.accounts.at[account_id, "ad_owner"]
        moved_on = None
        moves = self.moves[self.moves["account_id"].eq(account_id)]
        for _, move in moves.iterrows():
            if at >= move["effective_date"]:
                owner, moved_on = move["new_ad"], move["effective_date"]
            else:
                owner = move["old_ad"]
                break
        return (owner if isinstance(owner, str) else None), moved_on

    def _load(self, user, at) -> int:
        idx = self.assignments.get(user)
        if idx is None:
            return 0
        start = at - pd.Timedelta(days=cfg.LOAD_BALANCE_DAYS)
        return int(idx.searchsorted(at) - idx.searchsorted(start))

    def least_loaded(self, region, at):
        options = [u for u in self.ads_by_region.get(region, []) if self.is_active(u, at)]
        if not options:
            return None
        return min(options, key=lambda u: (self._load(u, at), u))

    def route(self, account_id, country, at) -> dict:
        ad, _ = self.account_ad(account_id, at)
        if ad and self.is_active(ad, at):
            return {"owner": ad, "rule": "account_owner", "confidence": "high",
                    "why": "the AD on the account"}
        if isinstance(account_id, str) and account_id in self.accounts.index:
            account = self.accounts.loc[account_id]
            region = account["region"]
            if isinstance(region, str):
                user = self.least_loaded(region, at)
                if user:
                    return {"owner": user, "rule": "account_region", "confidence": "high",
                            "why": f"least-loaded AD in {region}, the account's region"}
            ae = account["account_owner"]
            if isinstance(ae, str) and ae in self.team.index:
                region = self.team.at[ae, "region"]
                user = self.least_loaded(region, at)
                if user:
                    return {"owner": user, "rule": "account_ae_region", "confidence": "medium",
                            "why": f"least-loaded AD in {region}, inferred from the account's AE {ae}"}
        if isinstance(country, str):
            region = self.country_region.get(country)
            user = self.least_loaded(region, at) if region else None
            if user:
                return {"owner": user, "rule": "contact_country", "confidence": "medium",
                        "why": f"least-loaded AD in {region}, from the contact's country ({country})"}
        return {"owner": None, "rule": "no_match", "confidence": "none",
                "why": "no account, region or country to route on"}


# --- Leads ---------------------------------------------------------------------

def build_leads(pkg: Package, router: Router) -> pd.DataFrame:
    subs = pkg["form_submissions"].copy()
    subs["form_type"] = [form_type(n, p) for n, p in zip(subs["form_name"], subs["page"])]
    mql = pkg["mql_events"].copy()
    sub_cols = ["submission_id", "form_id", "form_name", "page", "form_type", "campaign_id", "source"]

    # Leads that are MQLs
    m = mql.merge(subs[sub_cols].rename(columns={"source": "traffic_source"}),
                  left_on="trigger_submission_id", right_on="submission_id", how="left")
    m["lead_id"] = m["mql_id"]
    m["created_at"] = m["mql_timestamp"]
    m["kind"] = "mql"
    m["form_id"] = m["form_id"].fillna(m["trigger_form_id"])
    m["form_type"] = m["form_type"].fillna("other")
    m.loc[m["source"].eq("list_import"), "form_type"] = "list_import"

    # Qualifying form fills that never became an MQL
    made = set(mql["trigger_submission_id"].dropna())
    o = subs[~subs["submission_id"].isin(made) & subs["form_type"].isin(cfg.QUALIFYING_TYPES)].copy()
    o = o.rename(columns={"source": "traffic_source"})
    o["lead_id"] = "F-" + o["submission_id"].astype(str)
    o["created_at"] = o["timestamp"]
    o["kind"] = "form_fill"
    o["mql_id"] = None
    o["source"] = "form"
    o["priority"] = None
    o["status_today"] = None

    cols = ["lead_id", "kind", "mql_id", "contact_id", "created_at", "source", "submission_id",
            "form_id", "form_name", "page", "form_type", "campaign_id", "traffic_source",
            "priority", "status_today"]
    leads = pd.concat([m[cols], o[cols]], ignore_index=True)

    # A repeat fill from someone with a recent MQL is a duplicate, not a missed MQL.
    leads["duplicate"] = False
    fills = leads[leads["kind"].eq("form_fill")]
    if len(fills):
        prior = mql[["contact_id", "mql_timestamp"]]
        pairs = fills[["lead_id", "contact_id", "created_at"]].merge(prior, on="contact_id")
        gap = pairs["created_at"] - pairs["mql_timestamp"]
        dupes = set(pairs.loc[(gap >= pd.Timedelta(0)) & (gap <= cfg.DUPLICATE_MQL_LOOKBACK), "lead_id"])
        leads.loc[leads["lead_id"].isin(dupes), "duplicate"] = True

    # People and accounts
    contact_cols = ["contact_id", "account_id", "first_name", "last_name", "email", "country", "title", "seniority"]
    leads = leads.merge(pkg["contacts"][contact_cols], on="contact_id", how="left")
    account_cols = ["account_id", "account_name", "region", "segment", "fit_tier", "customer_status",
                    "account_owner", "ad_owner"]
    leads = leads.merge(pkg["accounts"][account_cols], on="account_id", how="left")
    leads["personal_email"] = leads["email"].map(is_personal)

    # Routing and alerts as they happened
    leads = leads.merge(pkg["routing_log"][["mql_id", "assigned_at", "assigned_to", "reason"]]
                        .rename(columns={"reason": "routing_reason"}), on="mql_id", how="left")
    alerts = (pkg["notifications_log"].sort_values("sent_at")
              .drop_duplicates("mql_id", keep="last")
              [["mql_id", "channel", "recipient", "sent_at", "delivered", "error"]]
              .rename(columns={"channel": "alert_channel", "sent_at": "alert_sent_at",
                               "delivered": "alert_delivered", "error": "alert_error"}))
    leads = leads.merge(alerts, on="mql_id", how="left")

    # Deadlines
    leads["deadline"] = [deadline_for(c, t) for c, t in zip(leads["created_at"], leads["form_type"])]
    leads["nudge_at"] = leads["created_at"] + (leads["deadline"] - leads["created_at"]) * cfg.NUDGE_AT_FRACTION

    # First seller contact after the lead was created
    activity = pkg["ad_activity"].merge(pkg["team"][["user_id", "role"]], on="user_id", how="left")
    seller = activity[activity["type"].isin(cfg.WORKED_ACTIVITY_TYPES) & activity["role"].isin(cfg.SELLER_ROLES)]
    pairs = leads[["lead_id", "contact_id", "created_at"]].merge(
        seller[["contact_id", "timestamp", "user_id", "type"]], on="contact_id")
    pairs = pairs[pairs["timestamp"] >= pairs["created_at"]].sort_values("timestamp")
    first = pairs.drop_duplicates("lead_id", keep="first").set_index("lead_id")
    leads["first_touch_at"] = leads["lead_id"].map(first["timestamp"])
    leads["first_touch_by"] = leads["lead_id"].map(first["user_id"])
    leads["first_touch_type"] = leads["lead_id"].map(first["type"])
    leads["worked"] = leads["first_touch_at"].notna() & (leads["first_touch_at"] <= leads["deadline"])

    # Status changes (what the weekly report counts)
    hist = pkg["mql_status_history"].sort_values("changed_at")
    off = hist[hist["old_status"].eq("MQL")].drop_duplicates("mql_id", keep="first").set_index("mql_id")
    leads["status_moved_at"] = leads["mql_id"].map(off["changed_at"])
    leads["status_moved_to"] = leads["mql_id"].map(off["new_status"])
    leads["status_moved_by"] = leads["mql_id"].map(off["changed_by"])
    leads["report_worked"] = leads["status_moved_at"].notna() & (leads["status_moved_at"] <= leads["deadline"])
    tool = hist[hist["changed_by"].eq("lead_routing_tool") & hist["new_status"].eq("Converted")]
    tool = tool.drop_duplicates("mql_id", keep="first").set_index("mql_id")
    leads["tool_converted_at"] = leads["mql_id"].map(tool["changed_at"])

    # Who the agent says should own it, and what the owner looked like at assignment
    owner_role = pkg["team"].set_index("user_id")["role"]
    leads["owner_role"] = leads["assigned_to"].map(owner_role)
    expected, rules, confidence, why, moved_on = [], [], [], [], []
    for row in leads.itertuples(index=False):
        at = row.assigned_at if pd.notna(row.assigned_at) else row.created_at
        decision = router.route(row.account_id, row.country, at)
        _, moved = router.account_ad(row.account_id, at)
        expected.append(decision["owner"])
        rules.append(decision["rule"])
        confidence.append(decision["confidence"])
        why.append(decision["why"])
        moved_on.append(moved)
    leads["agent_owner"] = expected
    leads["agent_rule"] = rules
    leads["agent_confidence"] = confidence
    leads["agent_why"] = why
    leads["territory_moved_on"] = moved_on
    leads["owner_active"] = [router.is_active(u, at if pd.notna(at) else c)
                             for u, at, c in zip(leads["assigned_to"], leads["assigned_at"], leads["created_at"])]
    wrong = (leads["agent_rule"].eq("account_owner") & leads["agent_owner"].notna()
             & leads["assigned_to"].notna() & leads["agent_owner"].ne(leads["assigned_to"]))
    leads["wrong_owner"] = wrong & leads["assigned_to"].ne(cfg.UNASSIGNED_OWNER)
    keeps_owner = (leads["kind"].eq("mql") & leads["assigned_to"].notna()
                   & leads["assigned_to"].ne(cfg.UNASSIGNED_OWNER) & leads["owner_active"] & ~leads["wrong_owner"])
    leads["effective_owner"] = leads["assigned_to"].where(keeps_owner, leads["agent_owner"])
    leads["reached_owner"] = keeps_owner & leads["alert_delivered"].map(lambda v: str(v).lower() == "true")
    return leads.sort_values("created_at").reset_index(drop=True)


# --- Findings --------------------------------------------------------------------

def _s(value):
    """A user ID or None. After a merge, a missing ID can be NaN, which is truthy."""
    return value if isinstance(value, str) else None


def _severity(row) -> str:
    if row.form_type in cfg.HIGH_INTENT_TYPES:
        return "high"
    if row.form_type == "list_import":
        return "low"
    return "medium"


def build_findings(leads: pd.DataFrame, people: dict, forms_with_mqls: set, router: Router) -> pd.DataFrame:
    out = []

    def owner_at(row, when):
        """The owner to act on at `when`. Owners can leave after a lead was routed to them."""
        owner = _s(row.effective_owner)
        if owner is None or router.is_active(owner, when):
            return owner
        return _s(router.route(row.account_id, row.country, when)["owner"])

    def add(row, check, step, severity, detect_at, title, action, mode, target=None,
            incident=None, resolved_at=None, detail=""):
        out.append({
            "lead_id": row.lead_id, "check": check, "step": step, "severity": severity,
            "detect_at": detect_at, "resolved_at": resolved_at, "title": title, "detail": detail,
            "action": action, "action_mode": mode, "action_target": target, "incident_key": incident,
        })

    for row in leads.itertuples(index=False):
        sev = _severity(row)
        label = cfg.FORM_TYPE_LABELS.get(row.form_type, row.form_type)
        held = False

        # Step 1: did the form fill become an MQL?
        if row.kind == "form_fill" and not row.duplicate:
            detect = row.created_at + cfg.MISSING_MQL_GRACE
            if row.personal_email and row.form_type not in cfg.HIGH_INTENT_TYPES:
                held = True
                add(row, "missing_mql", 1, "low", detect,
                    f"{label} fill from a personal email didn't become an MQL",
                    "Hold for review. Personal emails may be filtered on purpose.", "approval",
                    incident="personal_email_fills",
                    detail=f"Form {row.form_id}. Other fills on this form still become MQLs.")
            else:
                target = _s(row.agent_owner)
                action = (f"Create the MQL and route it to {who(people, target)} ({row.agent_why})"
                          if target else "Create the MQL and send it to a person to route")
                add(row, "missing_mql", 1, sev, detect, f"{label} didn't become an MQL",
                    action, "auto" if target else "escalate", target,
                    incident="new_forms" if row.form_id not in forms_with_mqls else f"partial_form:{row.form_id}",
                    detail=f"Form {row.form_id} on {row.page}. The MQL rule doesn't recognise it.")

        if row.kind == "mql":
            assigned_at = row.assigned_at if pd.notna(row.assigned_at) else row.created_at

            # Step 2: does it have an owner?
            if row.assigned_to == cfg.UNASSIGNED_OWNER:
                target = _s(row.agent_owner)
                if row.source == "list_import":
                    incident = "list_import"
                else:
                    incident = "unassigned"
                if target and row.agent_confidence == "high":
                    action, mode = f"Route to {who(people, target)} ({row.agent_why})", "auto"
                elif target:
                    action, mode = f"Suggest {who(people, target)} ({row.agent_why}). Needs a yes.", "approval"
                else:
                    action, mode = "Send to a person with the lead's details. Nothing to route on.", "escalate"
                add(row, "no_owner", 2, sev, assigned_at, f"No owner: sent to {cfg.UNASSIGNED_CHANNEL}",
                    action, mode, target, incident=incident,
                    detail=f"Routing said '{row.routing_reason}'.")

            # Step 3: is it the right owner, and are they still here?
            elif isinstance(row.assigned_to, str):
                if not row.owner_active or row.wrong_owner:
                    if not row.owner_active:
                        title = f"Routed to {who(people, row.assigned_to)}, who has left"
                    else:
                        title = f"Routed to {who(people, row.assigned_to)}, not the account's AD"
                    moved = row.territory_moved_on
                    reason = (f"the account moved to them on {day(moved)}" if isinstance(moved, pd.Timestamp)
                              else row.agent_why)
                    target = _s(row.agent_owner)
                    add(row, "owner_inactive", 3, sev, assigned_at, title,
                        f"Re-route to {who(people, target)} ({reason})" if target
                        else "Send to a person to re-route", "auto" if target else "escalate",
                        target, incident="routing_stale")
                end = router.team.at[row.assigned_to, "end_date"] if row.assigned_to in router.team.index else None
                untouched = pd.isna(row.first_touch_at) or (pd.notna(end) and row.first_touch_at > end)
                if (row.owner_active and not row.wrong_owner and pd.notna(end)
                        and row.created_at < end < row.deadline and untouched):
                    target = owner_at(row, end)
                    add(row, "owner_left", 3, sev, end, f"{who(people, row.assigned_to)} left with this lead still open",
                        f"Re-route to {who(people, target)}" if target else "Send to a person to re-route",
                        "auto" if target else "escalate", target, incident="routing_stale")
                if row.customer_status == "Customer" and row.owner_role == "AD":
                    add(row, "customer_to_ad", 3, "medium", assigned_at,
                        "Existing customer sent to an AD; the AE wasn't told",
                        f"Tell {who(people, row.account_owner)}, the AE on the account", "auto",
                        _s(row.account_owner), incident="customers_to_ads")

            # Step 4: was the alert delivered?
            if pd.isna(row.alert_sent_at):
                if row.source == "list_import":
                    held = True
                    add(row, "alert_missing", 4, "low", assigned_at + cfg.MISSING_ALERT_GRACE,
                        "Imported as an MQL with no alert",
                        "Hold. Ask marketing ops whether badge scans should alert sellers.", "approval",
                        incident="list_import")
                else:
                    owner = _s(row.effective_owner)
                    add(row, "alert_missing", 4, sev, assigned_at + cfg.MISSING_ALERT_GRACE,
                        "No alert sent", f"Send the alert as a DM to {who(people, owner)}", "auto",
                        owner, incident="alerts_missing")
            elif str(row.alert_delivered).lower() == "false":
                owner = _s(row.effective_owner)
                add(row, "alert_failed", 4, sev, row.alert_sent_at,
                    f"Alert failed in {row.alert_channel}: {row.alert_error}",
                    f"Re-send as a DM to {who(people, owner)} and flag {row.alert_channel} in {cfg.OPS_CHANNEL}",
                    "auto", owner, incident=f"channel:{row.alert_channel}")

            # Data check: converted by a tool with nobody having spoken to the person
            if pd.notna(row.tool_converted_at) and not (
                    pd.notna(row.first_touch_at) and row.first_touch_at <= row.tool_converted_at):
                add(row, "converted_without_contact", 5, "low", row.tool_converted_at,
                    "Marked Converted by the routing tool; no seller ever contacted them",
                    "Flag the record so reports count it as unworked", "auto", None,
                    incident="auto_convert")

        # Step 5: did a seller act in time? Held leads wait for a person's decision instead.
        if held or row.duplicate:
            continue
        owner = owner_at(row, row.nudge_at)
        touched = row.first_touch_at
        if isinstance(owner, str) and (pd.isna(touched) or touched > row.nudge_at):
            add(row, "sla_at_risk", 5, sev, row.nudge_at, "Half the response window gone, no contact yet",
                f"Nudge {who(people, owner)} with the lead's details", "auto", owner,
                resolved_at=touched if pd.notna(touched) else None)
        if pd.isna(touched) or touched > row.deadline:
            if row.form_type in cfg.HAND_RAISER_TYPES:
                action = (f"Escalate to the {cfg.ESCALATION_TARGET} and offer another AD in "
                          f"{row.region if isinstance(row.region, str) else 'the region'}")
            else:
                action = f"Escalate to the {cfg.ESCALATION_TARGET}"
            add(row, "sla_breached", 5, sev, row.deadline, "Response window missed", action, "escalate",
                cfg.ESCALATION_TARGET, resolved_at=touched if pd.notna(touched) else None)

    findings = pd.DataFrame(out)
    if findings.empty:
        return findings
    findings = findings.sort_values(["detect_at", "lead_id"]).reset_index(drop=True)
    findings.insert(0, "finding_id", [f"FND-{i + 1:05d}" for i in range(len(findings))])
    return findings


# --- Incidents -------------------------------------------------------------------

INCIDENTS = {
    "new_forms": {
        "title": "Form IDs that never create MQLs",
        "owner": "Marketing ops and web",
        "fix": ("Add the new form IDs to the MQL rule, or better, qualify on form type instead of ID. "
                "Then backfill the leads already missed."),
    },
    "partial_form": {
        "title": "Some fills on {form} don't create MQLs",
        "owner": "Marketing ops",
        "fix": "Find the rule that skips these fills and decide whether it should exist.",
    },
    "personal_email_fills": {
        "title": "Personal-email fills stopped creating MQLs",
        "owner": "Marketing ops",
        "fix": ("Ask marketing ops whether this filter is on purpose. If it is, write it down and "
                "tell the watchdog it's expected. If not, remove it."),
    },
    "channel": {
        "title": "Alerts failing in {channel}",
        "owner": "IT and marketing ops",
        "fix": ("Restore the channel or point alerts at a new one. Until then the watchdog DMs each owner."),
    },
    "routing_stale": {
        "title": "Leads routed to ADs who left or lost the territory",
        "owner": "Sales ops",
        "fix": "Load the current territories into the routing table and re-route open leads.",
    },
    "unassigned": {
        "title": "Unassigned queue growing",
        "owner": "Marketing ops and sales ops",
        "fix": ("Give accounts a region, route companies that aren't in the CRM by country, and send "
                "what's left to a named person instead of a channel."),
    },
    "list_import": {
        "title": "Imported list loaded as MQLs with no alerts",
        "owner": "Marketing ops and events",
        "fix": ("Decide whether badge scans are MQLs. If yes, alert their owners. If not, load them as "
                "leads for nurture so they stop counting against the worked rate."),
    },
    "alerts_missing": {
        "title": "MQLs created without an alert",
        "owner": "Marketing ops",
        "fix": "Find the path that skips the alert step and fix it.",
    },
    "auto_convert": {
        "title": "Routing tool marks untouched leads as Converted",
        "owner": "Marketing ops",
        "fix": ("Stop the routing tool from setting Converted. Use a separate 'stale' status so "
                "conversion reports only count real conversions."),
    },
    "customers_to_ads": {
        "title": "Existing customers routed to ADs; their AEs aren't told",
        "owner": "Sales ops and RevOps",
        "fix": "Send existing-customer MQLs to the account's AE, or at least copy them in.",
    },
    "ignored": {
        "title": "{label} MQLs reach ADs but nobody works them",
        "owner": "Sales and marketing leadership",
        "fix": ("Ask sales leadership whether these should still go to ADs. If not, stop calling "
                "them MQLs and nurture them instead."),
    },
}


def _info(key: str) -> dict:
    base = key.split(":", 1)[0]
    return INCIDENTS.get(base, {"title": key, "owner": "Marketing ops", "fix": ""})


def _queue_rate(times: list, at: pd.Timestamp) -> tuple[int, float]:
    """Leads in the 7 days up to `at`, and the weekly average over the 8 weeks before that."""
    week = pd.Timedelta(days=7)
    recent = sum(1 for x in times if at - week < x <= at)
    before = sum(1 for x in times if at - 9 * week < x <= at - week) / 8
    return recent, before


def _spike_time(times: list) -> pd.Timestamp | None:
    """First moment the unassigned queue is clearly above its normal level."""
    times = sorted(times)
    for i, t in enumerate(times):
        recent, before = _queue_rate(times[: i + 1], t)
        if recent >= cfg.UNASSIGNED_SPIKE_MIN and recent >= cfg.UNASSIGNED_SPIKE_RATIO * before:
            return t
    return None


def _ignored_runs(leads: pd.DataFrame) -> list[dict]:
    """Runs of alerted, correctly owned MQLs of one form type that all passed their deadline unworked."""
    eligible = leads[leads["kind"].eq("mql") & leads["reached_owner"]
                     & leads["form_type"].isin(cfg.QUALIFYING_TYPES)].sort_values("deadline")
    runs = []
    for ftype, grp in eligible.groupby("form_type"):
        current = []
        for row in grp.itertuples(index=False):
            if row.worked:
                if len(current) >= cfg.IGNORED_RUN_LENGTH:
                    runs.append({"form_type": ftype, "rows": current, "closed_at": row.first_touch_at})
                current = []
            else:
                current.append(row)
        if len(current) >= cfg.IGNORED_RUN_LENGTH:
            runs.append({"form_type": ftype, "rows": current, "closed_at": None})
    return runs


def incident_evidence(kind: str, key: str, lead_ids, times, pkg: Package, lead_ix: pd.DataFrame,
                      at: pd.Timestamp | None = None) -> dict:
    """What the agent can see about an incident, using only the leads given (so a replay never sees the future).

    `at` is the replay moment. Without one, it's the latest lead given.
    """
    lead_ids, times = list(lead_ids), list(times)
    if not lead_ids:
        return {"leads affected": 0}
    at = max(times) if at is None else at
    members = lead_ix.loc[lead_ids]
    first = members.iloc[0]
    person = " ".join(str(v) for v in (first.get("first_name"), first.get("last_name")) if isinstance(v, str))
    where = first["account_name"] if isinstance(first.get("account_name"), str) else "a company not in the CRM"
    evidence = {
        "leads affected": len(lead_ids),
        "first lead": (f"{lead_ids[0]}: {person or 'unknown person'} at {where}, "
                       f"{cfg.FORM_TYPE_LABELS.get(first['form_type'], first['form_type']).lower()}"),
    }
    if kind == "ignored":
        # An ignored run's times are response deadlines, not arrivals. Claude read the first deadline as the day
        # the first unworked lead came in, so name the deadlines as such and give the arrival too.
        evidence.update({"first unworked lead came in": stamp(members["created_at"].min()),
                         "first missed deadline": stamp(min(times)), "latest missed deadline": stamp(max(times))})
    else:
        evidence.update({"first affected lead": stamp(min(times)), "latest affected lead": stamp(max(times))})
    if kind == "unassigned":
        recent, weekly = _queue_rate(times, at)  # the same windows the spike rule uses
        evidence.update({
            f"leads in the 7 days to {at:%Y-%m-%d}": recent,
            "weekly average in the 8 weeks before": round(weekly, 1),
            "account has no region": int((members["account_id"].notna() & members["region"].isna()).sum()),
            "no account, contact gave a country": int((members["account_id"].isna() & members["country"].notna()).sum()),
            "no account and no country": int((members["account_id"].isna() & members["country"].isna()).sum()),
            "routing reasons": members["routing_reason"].value_counts().to_dict(),
        })
    elif kind in ("new_forms", "partial_form"):
        fills = pkg["form_submissions"]
        ids = sorted(members["form_id"].dropna().unique())
        pages = sorted(members["page"].dropna().unique())
        same_page = fills[fills["page"].isin(pages) & ~fills["form_id"].isin(ids)
                          & (fills["timestamp"] <= max(times))]
        evidence.update({
            "form IDs": ids, "pages": pages,
            "fills by form ID": members["form_id"].value_counts().to_dict(),
            "MQLs created from these IDs": 0,
            "older form IDs on the same pages": sorted(same_page["form_id"].unique()),
            "last fill on an older ID": stamp(same_page["timestamp"].max()) if len(same_page) else "none",
        })
    elif kind == "personal_email_fills":
        evidence.update({
            "forms": members["form_id"].value_counts().to_dict(),
            "share from personal email domains": f"{members['personal_email'].mean():.0%}",
            "email domains": members["email"].str.rsplit("@", n=1).str[1].value_counts().to_dict(),
            "same forms still create MQLs for company emails": "yes",
        })
    elif kind == "channel":
        channel = key.split(":", 1)[1]
        alerts = pkg["notifications_log"]
        alerts = alerts[alerts["sent_at"] <= max(times)]
        ok = alerts[alerts["channel"].eq(channel) & alerts["delivered"].eq(True)]
        failing = sorted(set(alerts.loc[alerts["delivered"].eq(False), "channel"]) - {channel})
        evidence.update({
            "channel": channel,
            "error": members["alert_error"].mode().iat[0] if members["alert_error"].notna().any() else "",
            "last successful alert in this channel": stamp(ok["sent_at"].max()) if len(ok) else "none",
            "other channels failing": failing or "none",
        })
    elif kind == "routing_stale":
        team = pkg["team"].set_index("user_id")
        owners = members["assigned_to"].value_counts().to_dict()
        ends = team["end_date"].where(team["end_date"] <= at)  # only leaving dates that had passed by then
        evidence.update({
            "routed to": {f"{team.at[u, 'name']} ({u})": (f"{n} leads, left {ends[u]:%Y-%m-%d}"
                          if pd.notna(ends[u]) else f"{n} leads") for u, n in owners.items()},
            "territory moves effective": sorted({str(t.date()) for t in members["territory_moved_on"].dropna()}),
            "account records already show the new AD": "yes",
        })
    elif kind == "list_import":
        evidence.update({
            "imported at": stamp(members["created_at"].min()),
            "fit tiers": members["fit_tier"].fillna("not scored").value_counts().to_dict(),
            "alerts sent": 0,
            "assigned to the unassigned queue": int(members["assigned_to"].eq(cfg.UNASSIGNED_OWNER).sum()),
        })
    elif kind == "auto_convert":
        days = (pd.Series(times, index=lead_ids) - members["created_at"]).dt.days
        evidence.update({"days from MQL to Converted": f"{days.min()} to {days.max()}",
                         "seller contact before conversion": 0})
    elif kind == "customers_to_ads":
        evidence.update({"AEs never told": members["account_owner"].value_counts().to_dict()})
    elif kind == "ignored":
        evidence.update({
            "form type": cfg.FORM_TYPE_LABELS.get(first["form_type"], first["form_type"]),
            "alerted MQLs in a row with no seller contact": len(lead_ids),
            "alerts delivered": "all",
            "status changes by sellers": int((members["status_moved_by"].isin(["ad", "ae"])
                                              & (members["status_moved_at"] <= at)).sum()),
        })
    return evidence


def worst_severity(severities) -> str:
    """The most serious of these: high, then medium, then low."""
    return min(severities, key=lambda s: SEVERITY_RANK.get(s, 9))


def build_incidents(findings: pd.DataFrame, leads: pd.DataFrame, pkg: Package) -> pd.DataFrame:
    rows = []
    lead_ix = leads.set_index("lead_id")

    def add(key, opened_at, members, detect_times, severity, title=None, closed_at=None):
        info = _info(key)
        kind = key.split(":", 1)[0]
        rows.append({
            "incident_id": "INC-" + key.replace(":", "-").replace("#", ""),
            "key": key, "kind": kind,
            "title": title or info["title"], "owner_team": info["owner"], "fix": info["fix"],
            "opened_at": opened_at, "closed_at": closed_at, "severity": severity,
            "members": tuple(members), "member_times": tuple(detect_times),
            "evidence": incident_evidence(kind, key, members, detect_times, pkg, lead_ix),
        })

    grouped = findings[findings["incident_key"].notna()].groupby("incident_key")
    for key, grp in grouped:
        grp = grp.sort_values("detect_at").drop_duplicates("lead_id")
        kind = key.split(":", 1)[0]
        opened = grp["detect_at"].min()
        severity = worst_severity(grp["severity"])
        title = None
        if kind == "unassigned":
            grp = grp[lead_ix.loc[grp["lead_id"], "source"].values == "form"]
            opened = _spike_time(list(grp["detect_at"]))
            if opened is None:
                continue
        elif kind == "partial_form":
            title = _info(key)["title"].format(form=key.split(":", 1)[1])
        elif kind == "channel":
            title = _info(key)["title"].format(channel=key.split(":", 1)[1])
        add(key, opened, list(grp["lead_id"]), list(grp["detect_at"]), severity, title=title)

    for i, run in enumerate(_ignored_runs(leads)):
        label = cfg.FORM_TYPE_LABELS.get(run["form_type"], run["form_type"])
        rws = run["rows"]
        add(f"ignored:{run['form_type']}:{i}", rws[cfg.IGNORED_RUN_LENGTH - 1].deadline,
            [r.lead_id for r in rws], [r.deadline for r in rws], "medium",
            title=_info("ignored")["title"].format(label=label), closed_at=run["closed_at"])

    incidents = pd.DataFrame(rows)
    if incidents.empty:
        return incidents
    return incidents.sort_values("opened_at").reset_index(drop=True)


# --- Actions (dry run) ----------------------------------------------------------------

def build_actions(findings: pd.DataFrame, incidents: pd.DataFrame) -> pd.DataFrame:
    status = {"auto": "done (dry run)", "approval": "waiting for a yes", "escalate": "escalated (dry run)"}
    acts = findings[["detect_at", "lead_id", "check", "action", "action_mode", "action_target", "finding_id"]].copy()
    acts = acts.rename(columns={"detect_at": "at", "action_mode": "mode", "action_target": "target"})
    acts["status"] = acts["mode"].map(status)
    if not incidents.empty:
        inc = pd.DataFrame({
            "at": incidents["opened_at"], "lead_id": None, "check": "incident",
            "action": "Open incident: " + incidents["title"] + f". Post the likely cause and fix in {cfg.OPS_CHANNEL}.",
            "mode": "auto", "target": incidents["owner_team"], "finding_id": incidents["incident_id"],
            "status": "done (dry run)",
        })
        acts = pd.concat([acts, inc], ignore_index=True)
    return acts.sort_values("at").reset_index(drop=True)


# --- Running it -------------------------------------------------------------------------

def run(pkg: Package) -> Result:
    router = Router(pkg)
    people = pkg["team"].set_index("user_id")["name"].to_dict()
    leads = build_leads(pkg, router)
    forms_with_mqls = set(pkg["mql_events"]["trigger_form_id"].dropna())
    findings = build_findings(leads, people, forms_with_mqls, router)
    incidents = build_incidents(findings, leads, pkg)
    actions = build_actions(findings, incidents)
    return Result(leads, findings, incidents, actions, people, pkg)


# The data package was pulled on Oct 8, so the replay ends there.
PULL_DATE = date(2026, 10, 8)


def end_of_day(d: date) -> pd.Timestamp:
    """The replay moment for a day: 23:59:59 UTC, so everything that happened that day counts."""
    return pd.Timestamp(datetime.combine(d, time(23, 59, 59)), tz="UTC")


def jump_moments(result: Result, pull_date: date = PULL_DATE) -> dict[str, date]:
    """The sidebar's Jump to list: the pull date, then the day each incident opened.

    run_agent.py --warm-cache asks Claude about every incident on each of these days.
    """
    moments = {f"Pull date ({day(pd.Timestamp(pull_date))})": pull_date}
    for row in result.incidents.itertuples(index=False):
        moments[f"{day(row.opened_at)}: {row.title}"] = row.opened_at.date()
    return moments


def incidents_as_of(result: Result, at: pd.Timestamp, suppressed: set | None = None) -> pd.DataFrame:
    """Incidents the agent would have opened by `at`, with counts and severity as of then."""
    inc = result.incidents
    if inc.empty:
        return inc
    inc = inc[inc["opened_at"] <= at].copy()
    # The worst severity among the findings detected by then, each lead's first one, as build_incidents counts them.
    # Incidents with no findings of their own (ignored runs) keep theirs.
    seen = result.findings[result.findings["incident_key"].notna() & (result.findings["detect_at"] <= at)]
    firsts = seen.sort_values("detect_at").drop_duplicates(["incident_key", "lead_id"])
    worst = firsts.groupby("incident_key")["severity"].agg(worst_severity)
    inc["severity"] = [worst.get(k, s) for k, s in zip(inc["key"], inc["severity"])]
    inc["leads_so_far"] = [sum(1 for t in times if t <= at) for times in inc["member_times"]]
    inc["last_seen"] = [max((t for t in times if t <= at), default=None) for times in inc["member_times"]]
    lead_ix = result.leads.set_index("lead_id")
    evidence = []
    for row in inc.itertuples(index=False):
        pairs = [(m, t) for m, t in zip(row.members, row.member_times) if t <= at]
        evidence.append(incident_evidence(row.kind, row.key, [m for m, _ in pairs], [t for _, t in pairs],
                                          result.pkg, lead_ix, at))
    inc["evidence"] = evidence
    inc["status"] = ["closed" if pd.notna(c) and c <= at else "open" for c in inc["closed_at"]]
    if suppressed:
        hit = inc["incident_id"].isin(suppressed) | inc["kind"].isin(suppressed) | inc["key"].isin(suppressed)
        inc.loc[hit, "status"] = "expected (overruled)"
    return inc


def queue_as_of(result: Result, at: pd.Timestamp, days: int = 14) -> pd.DataFrame:
    """Leads from the last `days` days and where each one stands at `at`."""
    leads = result.leads
    recent = leads[(leads["created_at"] <= at) & (leads["created_at"] > at - pd.Timedelta(days=days))].copy()
    seen = result.findings[result.findings["detect_at"] <= at]
    still_open = seen[seen["resolved_at"].isna() | (seen["resolved_at"] > at)]
    blocking = still_open[still_open["check"].isin(BLOCKING_CHECKS)].sort_values(["step", "detect_at"])
    first_block = blocking.drop_duplicates("lead_id").set_index("lead_id")
    latest = still_open.sort_values(["detect_at"]).drop_duplicates("lead_id", keep="last").set_index("lead_id")

    recent["problem"] = recent["lead_id"].map(first_block["title"])
    recent["agent_action"] = recent["lead_id"].map(first_block["action"])
    recent["action_mode"] = recent["lead_id"].map(first_block["action_mode"])
    # An empty lookup gives number columns, and pandas 3 won't put text in them (Apr 1 to 9 crashed)
    recent = recent.astype({"problem": object, "agent_action": object, "action_mode": object})
    no_block = recent["problem"].isna()
    recent.loc[no_block, "problem"] = recent.loc[no_block, "lead_id"].map(latest["title"])
    recent.loc[no_block, "agent_action"] = recent.loc[no_block, "lead_id"].map(latest["action"])
    recent.loc[no_block, "action_mode"] = recent.loc[no_block, "lead_id"].map(latest["action_mode"])

    touched = recent["first_touch_at"].notna() & (recent["first_touch_at"] <= at)
    state = pd.Series("waiting", index=recent.index)
    state[recent["nudge_at"] <= at] = "at risk"
    state[recent["deadline"] <= at] = "missed"
    state[recent["lead_id"].isin(first_block.index)] = "blocked"
    state[touched & (recent["first_touch_at"] > recent["deadline"])] = "contacted late"
    state[touched & (recent["first_touch_at"] <= recent["deadline"])] = "worked"
    state[recent["duplicate"]] = "duplicate"
    recent["state"] = state
    recent["time_left"] = (recent["deadline"] - at).where(recent["deadline"] > at)
    order = {"blocked": 0, "missed": 1, "at risk": 2, "waiting": 3, "contacted late": 4, "worked": 5, "duplicate": 6}
    recent["_o"] = recent["state"].map(order)
    recent["_s"] = recent["form_type"].map(lambda t: 0 if t in cfg.HIGH_INTENT_TYPES else 1)
    return recent.sort_values(["_o", "_s", "deadline"]).drop(columns=["_o", "_s"])
