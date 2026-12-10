"""MQL Watchdog: the UI.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import altair as alt
import pandas as pd

try:  # read ANTHROPIC_API_KEY and friends from a .env file if there is one
    from dotenv import load_dotenv
    load_dotenv(override=True)  # .env wins, and a key pasted in later is read on the next refresh
except ImportError:
    pass
import streamlit as st

from mqlwatch import audit, engine, llm, metrics
from mqlwatch import config as cfg
from mqlwatch.data import load_folder, load_zip

st.set_page_config(page_title="MQL Watchdog", page_icon=":material/radar:", layout="wide")
APP_DIR = Path(__file__).resolve().parent
st.html(APP_DIR / "assets" / "brand.css")  # the TRM look; colors and fonts are in .streamlit/config.toml

# The sidebar's name and tagline. assets/brand.css draws the radar mark beside them.
BRAND = ('<div class="mw-brand"><div><div class="mw-name">MQL Watchdog</div>'
         '<div class="mw-tag">Follows every lead from form fill to seller contact.</div></div></div>')

STATE_COLORS = {"blocked": "red", "missed": "orange", "at risk": "orange", "waiting": "blue",
                "contacted late": "gray", "worked": "green", "duplicate": "gray"}
MODE_LABELS = {"auto": "Fixed automatically", "approval": "Needs a yes", "escalate": "Sent to a person"}
BLUE, GREY, GUIDE = "#1F64F6", "#8F8984", "#B5B0AB"  # chart colors: the series that matters, context, marker lines
FIRST_DAY, LAST_DAY = date(2026, 4, 1), engine.PULL_DATE


# --- Helpers --------------------------------------------------------------------------------

def fmt(ts, with_time=True) -> str:
    if ts is None or (isinstance(ts, float) and pd.isna(ts)) or pd.isna(ts):
        return ""
    ts = pd.Timestamp(ts)
    text = f"{ts:%b} {ts.day}"
    return f"{text}, {ts:%H:%M}" if with_time else text


def plain(value) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{k}: {v}" for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(v) for v in value)
    return str(value)


def person(row) -> str:
    first = row.get("first_name") if isinstance(row.get("first_name"), str) else ""
    last = row.get("last_name") if isinstance(row.get("last_name"), str) else ""
    return f"{first} {last}".strip() or row.get("contact_id", "")


def empty_state(title: str, hint: str) -> None:
    """A plain message where a table or list would be, saying why it's empty and what to try."""
    st.markdown(f'<div class="mw-empty"><p class="mw-empty-title">{title}</p><p>{hint}</p></div>',
                   unsafe_allow_html=True)


def company(row) -> str:
    name = row.get("account_name")
    return name if isinstance(name, str) else "Not in the CRM"


@st.cache_resource(show_spinner="Running the watchdog over every lead...")
def get_result(key: str, folder: str | None, _zip: bytes | None):
    pkg = load_zip(_zip, key) if _zip is not None else load_folder(folder)
    if not pkg.ok:
        return pkg, None
    return pkg, engine.run(pkg)


def folder_key(folder: str) -> str:
    root = Path(folder).expanduser()
    stamps = [p.stat().st_mtime for p in root.rglob("*.csv")] if root.exists() else []
    return f"{root.resolve()}|{len(stamps)}|{max(stamps, default=0)}"


# --- Sidebar: data, replay time, AI -------------------------------------------------------------

st.sidebar.html(BRAND)

st.sidebar.subheader("Data package")
source = st.sidebar.radio("Load from", ["Folder", "Zip file"], horizontal=True, label_visibility="collapsed")
zip_bytes, folder = None, None
if source == "Folder":
    folder = st.sidebar.text_input("Folder with the CSV files", value=os.environ.get("WATCHDOG_DATA", "data"))
    key = folder_key(folder)
else:
    upload = st.sidebar.file_uploader("Data package zip", type=["zip"])
    if upload is None:
        empty_state("No data loaded yet", "Upload the data package zip in the sidebar to start.")
        st.stop()
    zip_bytes = upload.getvalue()
    key = f"zip:{upload.name}:{len(zip_bytes)}"

pkg, result = get_result(key, folder, zip_bytes)
if result is None:
    st.error("The data package didn't load:\n\n- " + "\n- ".join(pkg.problems))
    st.stop()
st.sidebar.caption(f"{len(pkg['mql_events']):,} MQLs, {len(pkg['form_submissions']):,} form fills, "
                   f"{len(pkg.tables)} files from `{Path(pkg.source).name or pkg.source}`")

st.sidebar.subheader("Replay")
moments = {"Choose a moment": None, **engine.jump_moments(result, LAST_DAY)}  # --warm-cache uses the same list
if "as_of" not in st.session_state:
    # ?as_of=2026-08-18 in the URL opens the replay on that day, handy for bookmarking demo moments
    try:
        st.session_state["as_of"] = date.fromisoformat(st.query_params.get("as_of", LAST_DAY.isoformat()))
    except ValueError:
        st.session_state["as_of"] = LAST_DAY


def _jump():
    picked = moments.get(st.session_state["jump"])
    if picked is not None:
        st.session_state["as_of"] = picked


st.sidebar.selectbox("Jump to", list(moments), key="jump", on_change=_jump)
as_of_day = st.sidebar.slider("As of the end of", FIRST_DAY, LAST_DAY, key="as_of", format="MMM D")
AT = engine.end_of_day(as_of_day)

st.sidebar.subheader("AI")
ai_ready = llm.available()
use_ai = st.sidebar.toggle("Use Claude for explanations", value=ai_ready, disabled=not ai_ready)
if ai_ready:
    st.sidebar.caption(f"Model: `{llm.model_name()}`. Answers are cached and logged.")
else:
    st.sidebar.caption("No ANTHROPIC_API_KEY set, so explanations come from the rules. Everything else works.")
st.sidebar.divider()
st.sidebar.caption("Dry run. Every action is logged here and nothing is sent to Slack or the CRM.")

# --- State as of the chosen moment -----------------------------------------------------------------

expected = audit.expected_keys()
incidents = engine.incidents_as_of(result, AT, expected)
queue = engine.queue_as_of(result, AT, days=14)
actions = result.actions[result.actions["at"] <= AT]

st.html('<div class="mw-eyebrow">Replay <span class="mw-pill">Dry run</span></div>')
st.title("MQL handoff watchdog")
st.caption(f"As of {fmt(AT, False)}, 23:59 UTC. Replaying the data package as if the agent had been running.")

open_inc = incidents[incidents["status"].eq("open")] if not incidents.empty else incidents
new_week = open_inc[open_inc["opened_at"] > AT - pd.Timedelta(days=7)] if not open_inc.empty else open_inc
blocked = queue[queue["state"].eq("blocked")]
urgent = queue[queue["form_type"].isin(cfg.HIGH_INTENT_TYPES) & queue["state"].isin(["blocked", "missed", "at risk"])]
due = result.leads[(result.leads["deadline"] <= AT) & (result.leads["deadline"] > AT - pd.Timedelta(days=28))
                   & result.leads["kind"].eq("mql")]
real = due["worked"].mean() * 100 if len(due) else 0
reported = due["report_worked"].mean() * 100 if len(due) else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Open incidents", len(open_inc), f"{len(new_week)} new this week" if len(new_week) else None,
          delta_color="inverse", height="stretch")
k2.metric("Leads blocked, last 14 days", len(blocked), height="stretch",
          help="Stuck before reaching a seller: no MQL, no owner, wrong owner or no alert.")
k3.metric("High-intent leads needing action", len(urgent), height="stretch",
          help="Demo, contact and partner requests from the last 14 days that are blocked, at risk or missed.")
k4.metric("Worked in time, last 4 weeks", f"{real:.0f}%", f"report says {reported:.0f}%", delta_color="off",
          delta_arrow="off", height="stretch",
          help="Seller call, email or meeting inside the window. The weekly report counts status changes.")

tab_inc, tab_queue, tab_replay, tab_metrics, tab_audit, tab_rules = st.tabs(
    ["Incidents", "Lead queue", "Replay", "Metrics", "Audit log", "Rules"])


# --- Incidents ------------------------------------------------------------------------------------------

def explanation_for(inc: dict) -> tuple[dict, bool]:
    """Claude's answer if Claude was asked about exactly the evidence on screen, otherwise the rules answer.

    The second value says whether it's Claude's. Answers are cached by prompt fingerprint, so an answer
    given for another replay date's evidence never shows here.
    """
    changelog = pkg["marketing_ops_changelog"]
    stored = llm.cached_explanation(inc, changelog, AT)
    return (stored, True) if stored else (llm.rules_explanation(inc, changelog, AT), False)


with tab_inc:
    if incidents.empty:
        empty_state("No incidents yet on this date",
                    "Nothing had broken badly enough to open one. Move the replay date forward, "
                    "or use Jump to in the sidebar to land on the day each break started.")
    else:
        order = incidents.assign(_o=incidents["status"].map({"open": 0}).fillna(1))
        order = order.sort_values(["_o", "opened_at"], ascending=[True, False])
        for i, inc in enumerate(order.to_dict("records")):
            badge = {"open": ":red[open]", "closed": ":gray[closed]"}.get(inc["status"], ":gray[expected]")
            n = inc["leads_so_far"]
            label = f"{inc['title']}  ·  {n} lead{'' if n == 1 else 's'}  ·  since {fmt(inc['opened_at'], False)}"
            with st.expander(label, expanded=(i == 0)):
                left, right = st.columns([3, 2], gap="large")
                with left:
                    st.markdown(f"{badge}  ·  opened {fmt(inc['opened_at'])} UTC  ·  "
                                f"owner: **{inc['owner_team']}**  ·  severity: {inc['severity']}")
                    facts = pd.DataFrame([(k, plain(v)) for k, v in inc["evidence"].items()],
                                         columns=["What the agent saw", "Value"])
                    st.table(facts, hide_index=True)  # a static table wraps long evidence instead of cutting it off
                    st.markdown(f"**Fix:** {inc['fix']}")
                    members = set(t for t, when in zip(inc["members"], inc["member_times"]) if when <= AT)
                    checks = engine.DEFINING_CHECKS.get(inc["kind"], set())
                    done = actions[actions["lead_id"].isin(members) & actions["check"].isin(checks)]
                    if len(done):
                        parts = [engine.describe(c, m, n) for (c, m), n in done.groupby(["check", "mode"]).size().items()]
                        st.markdown("**What the agent did so far:** " + "; ".join(parts) + ".")
                with right:
                    ans, from_claude = explanation_for(inc)
                    st.markdown("**Likely cause**")
                    st.write(ans["likely_cause"])
                    st.caption(f"Source: {ans.get('source', 'rules')}  ·  confidence: {ans.get('confidence', '')}  ·  "
                               f"changelog entry: {ans.get('changelog_date', 'none')}")
                    st.write(ans.get("reasoning", ""))
                    st.markdown(f"**Check next:** {ans.get('check_next', '')}")
                    if use_ai and not from_claude and st.button("Ask Claude", key=f"ask-{inc['incident_id']}"):
                        with st.spinner("Asking Claude..."):
                            llm.explain_incident(inc, pkg["marketing_ops_changelog"], AT, use_ai=True)
                        st.rerun()
                    last = audit.latest_for(inc["incident_id"])
                    if last:
                        st.markdown(f"**Decision:** {last['decision']} ({last['by']}, "
                                    f"{last['at'][:16].replace('T', ' ')})"
                                    + (f"  \n**Reason:** {last['reason']}" if last["reason"] else ""))
                    with st.form(key=f"decide-{inc['incident_id']}", border=False):
                        choice = st.radio("Your call", [audit.AGREE, audit.OVERRULE_CAUSE, audit.OVERRULE_EXPECTED],
                                          key=f"choice-{inc['incident_id']}")
                        reason = st.text_input("Why", key=f"reason-{inc['incident_id']}",
                                               placeholder="Required when you overrule")
                        if st.form_submit_button("Save decision", type="primary"):
                            if choice != audit.AGREE and not reason.strip():
                                st.warning("Add a reason when you overrule.")
                            else:
                                audit.record("incident", inc["incident_id"], choice, reason.strip(),
                                             ai_source=ans.get("source", ""), ai_said=ans.get("likely_cause", ""))
                                st.rerun()


# --- Lead queue -------------------------------------------------------------------------------------------

with tab_queue:
    c1, c2, c3 = st.columns([3, 3, 1])
    states = c1.multiselect("Show", ["blocked", "missed", "at risk", "waiting", "contacted late", "worked"],
                            default=["blocked", "missed", "at risk"])
    labels = sorted({cfg.FORM_TYPE_LABELS.get(t, t) for t in queue["form_type"].dropna()})
    picked = c2.multiselect("Form type", labels, default=[])
    days = c3.selectbox("Days", [7, 14, 30], index=1)
    view = engine.queue_as_of(result, AT, days=days)
    view = view[view["state"].isin(states)]
    if picked:
        view = view[view["form_type"].map(lambda t: cfg.FORM_TYPE_LABELS.get(t, t)).isin(picked)]
    table = pd.DataFrame({
        "Lead": view["lead_id"],
        "Created": view["created_at"].map(fmt),
        "Person": [person(r) for r in view.to_dict("records")],
        "Company": [company(r) for r in view.to_dict("records")],
        "Form": view["form_type"].map(lambda t: cfg.FORM_TYPE_LABELS.get(t, t)),
        "State": view["state"],
        "Problem": view["problem"].fillna(""),
        "What the agent does": view["agent_action"].fillna(""),
        "How": view["action_mode"].map(MODE_LABELS).fillna(""),
        "Deadline": view["deadline"].map(fmt),
    })
    if table.empty:
        empty_state("No leads match these filters",
                    f"Nothing in the last {days} days is in the states you picked. "
                    "Add a state under Show, clear Form type, or pick more days.")
    else:
        st.caption(f"{len(table)} leads. Hand-raisers first, then by deadline. Times are UTC.")
        st.dataframe(table, hide_index=True, width="stretch", height=380, column_config={
            "Lead": st.column_config.TextColumn(width="small"),
            "Created": st.column_config.TextColumn(width="medium"),
            "Form": st.column_config.TextColumn(width="medium"),
            "State": st.column_config.TextColumn(width="small"),
            "Problem": st.column_config.TextColumn(width="medium"),
            "What the agent does": st.column_config.TextColumn(width="large"),
            "How": st.column_config.TextColumn(width="medium"),
            "Deadline": st.column_config.TextColumn(width="medium"),
        })

    if len(view):
        options = list(view["lead_id"])
        names = {r["lead_id"]: f"{r['lead_id']} · {person(r)} · {company(r)}" for r in view.to_dict("records")}
        chosen = st.selectbox("Open a lead", options, format_func=lambda x: names.get(x, x))
        lead = result.leads[result.leads["lead_id"].eq(chosen)].iloc[0].to_dict()
        lf = result.findings[result.findings["lead_id"].eq(chosen) & (result.findings["detect_at"] <= AT)]
        a, b = st.columns([2, 3], gap="large")
        with a:
            st.markdown(f"#### {person(lead)}")
            title = lead.get("title")  # form fills from people not in the CRM have no title (NaN, which is truthy)
            st.write(f"{title if isinstance(title, str) and title.strip() else 'No title'} at {company(lead)}")
            facts = {
                "Segment": lead.get("segment"),
                "Fit": lead.get("fit_tier") if isinstance(lead.get("fit_tier"), str) else "not scored",
                "Customer status": lead.get("customer_status"), "Country": lead.get("country"),
                "Form": cfg.FORM_TYPE_LABELS.get(lead.get("form_type"), lead.get("form_type")),
                "Form ID": lead.get("form_id"),
                "Assigned to": (result.who(lead.get("assigned_to")) if lead["kind"] == "mql"
                                else "never assigned, it isn't an MQL"),
                "Agent's owner": result.who(lead.get("effective_owner")),
                "Deadline": fmt(lead.get("deadline")),
            }
            st.table(pd.DataFrame([(k, "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
                                   for k, v in facts.items()], columns=["Field", "Value"]), hide_index=True)
            note = llm.cached("note", chosen)
            note = note["answer"] if note else {"text": llm.template_note(lead), "source": "template"}
            st.markdown("**Note for the seller**")
            st.write(note["text"])
            st.caption(f"Source: {note['source']}")
            if use_ai and st.button("Write the note with Claude", key=f"note-{chosen}"):
                with st.spinner("Writing..."):
                    llm.lead_note(lead, use_ai=True)
                st.rerun()
        with b:
            events = [(lead["created_at"], "Form fill" if lead["kind"] == "form_fill" else "MQL created",
                       f"{lead.get('form_name') or ''} ({lead.get('form_id') or 'no form'})")]
            if pd.notna(lead.get("assigned_at")):
                events.append((lead["assigned_at"], "Routed", f"to {result.who(lead['assigned_to'])} ({lead.get('routing_reason')})"))
            if pd.notna(lead.get("alert_sent_at")):
                ok = str(lead.get("alert_delivered")).lower() == "true"
                events.append((lead["alert_sent_at"], "Alert" if ok else "Alert failed",
                               f"{lead.get('alert_channel')}" + ("" if ok else f": {lead.get('alert_error')}")))
            if pd.notna(lead.get("status_moved_at")):
                events.append((lead["status_moved_at"], "Status changed",
                               f"to {lead['status_moved_to']} by {lead['status_moved_by']}"))
            if pd.notna(lead.get("first_touch_at")):
                events.append((lead["first_touch_at"], "Seller contact",
                               f"{lead['first_touch_type']} by {result.who(lead['first_touch_by'])}"))
            for f in lf.to_dict("records"):
                events.append((f["detect_at"], "Watchdog", f"{f['title']}. {f['action']} ({MODE_LABELS[f['action_mode']].lower()})"))
            timeline = pd.DataFrame([e for e in events if e[0] <= AT], columns=["When (UTC)", "What", "Detail"])
            timeline = timeline.sort_values("When (UTC)")
            timeline["When (UTC)"] = timeline["When (UTC)"].map(fmt)
            st.markdown("**Timeline**")
            st.table(timeline, hide_index=True)
            pending = lf[lf["action_mode"].eq("approval")]
            if len(pending):
                f = pending.iloc[-1]
                st.markdown(f"**Waiting for a yes:** {f['action']}")
                last = audit.latest_for(f["finding_id"])
                if last:
                    st.markdown(f"**Decision:** {last['decision']}" + (f". {last['reason']}" if last["reason"] else ""))
                with st.form(key=f"approve-{f['finding_id']}", border=False):
                    choice = st.radio("Your call", [audit.APPROVE, audit.REJECT], horizontal=True)
                    reason = st.text_input("Why", placeholder="Required when you overrule")
                    if st.form_submit_button("Save", type="primary"):
                        if choice == audit.REJECT and not reason.strip():
                            st.warning("Add a reason when you overrule.")
                        else:
                            audit.record("action", f["finding_id"], choice, reason.strip(),
                                         ai_source="rules", ai_said=f["action"])
                            st.rerun()


# --- Replay ----------------------------------------------------------------------------------------------

with tab_replay:
    st.markdown(f"#### What the agent posted in {cfg.OPS_CHANNEL} on {fmt(AT, False)}")
    day_start = AT.normalize()
    today = result.actions[(result.actions["at"] > day_start) & (result.actions["at"] <= AT)]
    if today.empty:
        st.write("A quiet day. Nothing to report.")
    else:
        for a in today[today["check"].eq("incident")].itertuples(index=False):
            st.markdown(f"- **New incident:** {a.action.replace('Open incident: ', '')}")
        rest = today[today["check"].ne("incident")]
        for (check, mode), n in rest.groupby(["check", "mode"]).size().items():
            st.markdown(f"- {engine.describe(check, mode, n)}")
    st.caption("Use Jump to in the sidebar to land on the day each break started.")

    st.markdown("#### When the agent would have caught each break")
    if incidents.empty:
        st.write("The agent hasn't opened an incident by this date.")
    else:
        rows = []
        for inc in incidents.to_dict("records"):
            times = [t for t in inc["member_times"] if t <= AT]
            rows.append({
                "Incident": inc["title"],
                "Agent opens it (UTC)": fmt(inc["opened_at"]),
                "Leads so far": len(times),
                "Leads since it opened": sum(1 for t in times if t > inc["opened_at"]),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"Incidents the agent had opened by {fmt(AT, False)}, with their leads up to then. "
                   "Without the agent, none of these were noticed until the data was pulled on Oct 8.")



# --- Metrics ------------------------------------------------------------------------------------------------

with tab_metrics:
    first_lead, last_lead = result.leads["created_at"].min(), result.leads["created_at"].max()
    st.caption(f"This tab looks back at the whole period, {fmt(first_lead, False)} to {fmt(last_lead, False)}. "
               "It doesn't move with the replay date.")
    st.markdown("#### Leads reaching an owner fell; the ADs' worked rate didn't")
    reach = metrics.reach_by_month(result.leads)
    long = reach.melt(id_vars=["month"], value_vars=["reach_pct", "worked_pct"], var_name="series", value_name="pct")
    long["series"] = long["series"].map({"reach_pct": "Reached an active AD", "worked_pct": "Worked, of those reached"})
    long["month"] = pd.to_datetime(long["month"]) + pd.Timedelta(days=14)
    marks = result.incidents[result.incidents["kind"].isin(["unassigned", "new_forms", "channel", "routing_stale"])]
    rules_df = pd.DataFrame({"when": marks["opened_at"].dt.tz_convert(None), "label": marks["title"]})
    base = alt.Chart(long).encode(
        x=alt.X("month:T", title=None, axis=alt.Axis(format="%b", tickCount="month"),
                scale=alt.Scale(domain=[pd.Timestamp("2026-04-01"), pd.Timestamp("2026-10-01")])),
        y=alt.Y("pct:Q", title="% of form leads", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("series:N", title=None,
                        scale=alt.Scale(domain=["Reached an active AD", "Worked, of those reached"],
                                        range=[BLUE, GREY]),
                        legend=alt.Legend(orient="bottom", labelLimit=300)),
        tooltip=["series:N", alt.Tooltip("month:T", format="%B"), alt.Tooltip("pct:Q", format=".0f")],
    )
    lines = base.mark_line(point=True, strokeWidth=2.5)
    rule = alt.Chart(rules_df).mark_rule(strokeDash=[4, 4], color=GUIDE).encode(
        x="when:T", tooltip=["label:N", alt.Tooltip("when:T", format="%b %d")])
    st.altair_chart((lines + rule).properties(height=320), width="stretch")
    st.caption("Dashed lines mark when the agent opens each incident. "
               "Badge scans and personal-email fills held for review are left out.")

    weekly = metrics.weekly(result.leads, pkg)
    matched = int(weekly["matches_report"].sum())
    st.markdown("#### The weekly report against real seller contact")
    st.caption(f"Rebuilt from the raw files, the report's definition (status moved off MQL by anyone in the window) "
               f"matches the published numbers in {matched} of {len(weekly)} weeks.")
    wl = weekly.melt(id_vars=["week_start"], value_vars=["report_pct", "real_pct"], var_name="series", value_name="pct")
    wl["series"] = wl["series"].map({"report_pct": "Weekly report (status changes)", "real_pct": "Real (seller contact)"})
    chart = alt.Chart(wl).mark_line(point=True).encode(
        x=alt.X("week_start:T", title=None),
        y=alt.Y("pct:Q", title="% of MQLs worked in the window"),
        color=alt.Color("series:N", title=None,
                        scale=alt.Scale(domain=["Weekly report (status changes)", "Real (seller contact)"],
                                        range=[GREY, BLUE]),
                        legend=alt.Legend(orient="bottom", labelLimit=300)),
        tooltip=["series:N", alt.Tooltip("week_start:T", format="%b %d"), alt.Tooltip("pct:Q", format=".1f")])
    st.altair_chart(chart.properties(height=340), width="stretch")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Where every lead stopped")
        stopped = metrics.where_stopped(result.leads).rename("Leads").reset_index().rename(columns={"index": "Stopped at"})
        stopped.columns = ["Stopped at", "Leads"]
        st.dataframe(stopped, hide_index=True, width="stretch")
    with c2:
        st.markdown("#### Worked rate by form type")
        wt = metrics.worked_by_type(result.leads).rename(columns={
            "form_type": "Form", "mqls": "MQLs", "worked": "Real", "status_moved": "Report",
            "real_pct": "Real %", "report_pct": "Report %"})
        st.dataframe(wt, hide_index=True, width="stretch")


# --- Audit log -----------------------------------------------------------------------------------------------

with tab_audit:
    st.markdown(f"#### Agent actions up to {fmt(AT, False)}")
    modes = st.multiselect("How", list(MODE_LABELS.values()), default=list(MODE_LABELS.values()))
    log = actions[actions["mode"].map(MODE_LABELS).isin(modes)].sort_values("at", ascending=False)
    shown = pd.DataFrame({"When (UTC)": log["at"].map(fmt), "Lead": log["lead_id"].fillna(""),
                          "Action": log["action"], "How": log["mode"].map(MODE_LABELS), "Status": log["status"]})
    if shown.empty:
        empty_state("No agent actions to show",
                    "The agent hadn't acted by this date, or every kind is filtered out under How.")
    else:
        st.dataframe(shown, hide_index=True, width="stretch", height=320)
    st.download_button("Download actions as CSV", log.to_csv(index=False).encode("utf-8"),
                       file_name="watchdog_actions.csv", mime="text/csv")
    st.markdown("#### Decisions: where a person agreed with or overruled the agent")
    st.caption("Decisions and AI calls are logged in real time and aren't part of the replay. "
               "They show everything so far, whatever the replay date.")
    decisions = audit.load()
    if decisions.empty:
        st.caption("None yet. Decisions you save on incidents and leads show up here.")
    else:
        st.dataframe(decisions.iloc[::-1], hide_index=True, width="stretch")
        st.download_button("Download decisions as CSV", decisions.to_csv(index=False).encode("utf-8"),
                           file_name="watchdog_decisions.csv", mime="text/csv")
    st.markdown("#### AI calls")
    calls = llm.read_call_log()
    if calls.empty:
        st.caption("No AI calls yet.")
    else:
        st.dataframe(calls.iloc[::-1], hide_index=True, width="stretch")


# --- Rules ------------------------------------------------------------------------------------------------------

with tab_rules:
    st.markdown("#### Rules decide. Claude explains.")
    st.markdown(
        "Every action below comes from plain rules in `mqlwatch/config.py`. Claude only suggests the likely "
        "cause of an incident and writes the note a seller reads, and a person can overrule either.")
    fills = pkg["form_submissions"][pkg["form_submissions"]["timestamp"] <= AT]
    mqls = pkg["mql_events"][pkg["mql_events"]["mql_timestamp"] <= AT]
    forms = fills.groupby(["form_id", "form_name", "page"]).size().reset_index(name="fills")
    forms["type"] = [cfg.FORM_TYPE_LABELS.get(engine.form_type(n, p), "Not qualifying")
                     for n, p in zip(forms["form_name"], forms["page"])]
    forms["creates MQLs today"] = forms["form_id"].isin(set(mqls["trigger_form_id"].dropna())).map(
        {True: "yes", False: "no"})
    st.markdown("**Qualifying forms are matched by name and page, not ID.** That's why the rebuilt forms are caught.")
    forms = forms.rename(columns={"form_id": "Form ID", "form_name": "Name", "page": "Page", "fills": "Fills",
                                  "type": "Type", "creates MQLs today": "Creates MQLs today"})
    st.dataframe(forms, hide_index=True, width="stretch")
    st.caption(f"Forms filled in up to {fmt(AT, False)}, the replay date.")
    st.markdown(f"""
**Response windows.** Demo and partner requests: {int(cfg.HAND_RAISER_WINDOW.total_seconds() // 3600)} hours.
Everything else: {cfg.DEFAULT_WINDOW_BUSINESS_DAYS} business days. Owners are nudged when
{int(cfg.NUDGE_AT_FRACTION * 100)}% of the window has gone by with no contact.

**Worked** means an AD or AE logged a call, email or meeting with the person inside the window.

**Routing fallback when a lead has no owner:**
1. The AD on the account, applying territory moves by their effective date (fixed automatically)
2. The least-loaded AD in the account's region (fixed automatically)
3. The least-loaded AD in the region of the account's AE (needs a yes)
4. The least-loaded AD in the region of the contact's country (needs a yes)
5. Otherwise a person decides

**What the agent does on its own:** creates a missed MQL for a lead it can route, re-routes leads from
people who left, re-sends failed alerts as DMs, tells AEs about customer leads, nudges owners and
flags records. **What waits for a yes:** routing it had to infer, personal-email fills and imported
lists. **What goes to a person:** missed windows and leads with nothing to route on.

**Incidents** open when problems share a cause. The unassigned queue counts as an incident at
{cfg.UNASSIGNED_SPIKE_MIN} or more in 7 days and {cfg.UNASSIGNED_SPIKE_RATIO:.0f} times its usual level.
A form type counts as ignored after {cfg.IGNORED_RUN_LENGTH} alerted MQLs in a row miss their window.
""")
