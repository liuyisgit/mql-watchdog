"""Run the watchdog from the command line, the way a scheduler would.

    python run_agent.py --as-of 2026-08-18          what the agent saw and did that day
    python run_agent.py --as-of 2026-09-30 --days 30
    python run_agent.py --check-ai                  confirm the API key and model work
    python run_agent.py --warm-cache                before a demo, ask Claude about every incident on each Jump to date
    python run_agent.py --out actions.jsonl         write the actions to a file

In production this would run every 15 minutes against the CRM and Slack APIs, in
dry-run mode first. Here it runs against the CSV files.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

import pandas as pd

try:  # read ANTHROPIC_API_KEY and friends from a .env file if there is one
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from mqlwatch import audit, engine, llm
from mqlwatch.data import load_folder

MODE = {"auto": "fixed", "approval": "needs a yes", "escalate": "sent to a person"}


def warm_cache(result: engine.Result, changelog: pd.DataFrame) -> int:
    """Ask Claude about every incident the app shows on each Jump to date, with that date's evidence.

    Answers are cached by prompt fingerprint, which is what the app looks up. Returns the number of failed calls.
    """
    expected = audit.expected_keys()
    days = sorted(set(engine.jump_moments(result).values()))
    print(f"\nAsking Claude about each incident on the {len(days)} Jump to dates, at the end of each day UTC:")
    asked = reused = failed = 0
    for d in days:
        at = engine.end_of_day(d)
        shown = engine.incidents_as_of(result, at, expected)
        n = len(shown)
        print(f"\n{d:%b} {d.day}, as of {at:%H:%M} UTC: {n} incident{'' if n == 1 else 's'}", flush=True)
        for inc in shown.to_dict("records"):
            ans = llm.cached_explanation(inc, changelog, at)
            if ans:
                reused += 1
                note = " (cached)"
            else:
                ans = llm.explain_incident(inc, changelog, at, use_ai=True)
                asked += 1
                if not ans["source"].startswith("Claude"):
                    failed += 1
                note = ""
            print(f"  {inc['title']} ({inc['leads_so_far']} leads)\n"
                  f"    {ans['source']}{note}: {ans['likely_cause']} "
                  f"[{ans['confidence']}, changelog entry: {ans['changelog_date']}]", flush=True)
    print(f"\n{asked} questions sent to Claude ({failed} failed). "
          f"{reused} answers were already cached for the same evidence.")
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data", help="folder with the data package CSVs")
    parser.add_argument("--as-of", default=engine.PULL_DATE.isoformat(), help="YYYY-MM-DD, end of day UTC")
    parser.add_argument("--days", type=int, default=1, help="report actions from this many days before --as-of")
    parser.add_argument("--check-ai", action="store_true", help="make one tiny call to check the key and model")
    parser.add_argument("--warm-cache", action="store_true",
                        help="ask Claude about every incident on each Jump to date and cache the answers")
    parser.add_argument("--out", help="write the actions in the window to this JSONL file")
    args = parser.parse_args()

    if args.check_ai:
        if not llm.available():
            print("No ANTHROPIC_API_KEY found (or the anthropic package isn't installed).")
            return 1
        try:
            result = llm.check_connection()
        except Exception as exc:  # show the real error so it can be fixed
            print(f"The AI call failed with model {llm.model_name()}: {type(exc).__name__}: {exc}")
            return 1
        print(f"AI ready. Model {llm.model_name()} replied {result['text']!r} and returned a structured answer:")
        print(f"  {result['structured'].get('likely_cause', '')} [{result['structured'].get('confidence', '')}]")
        return 0

    pkg = load_folder(args.data)
    if not pkg.ok:
        print("The data package didn't load:\n  " + "\n  ".join(pkg.problems))
        return 1
    result = engine.run(pkg)
    at = engine.end_of_day(date.fromisoformat(args.as_of))
    since = at - pd.Timedelta(days=args.days)

    incidents = engine.incidents_as_of(result, at)
    open_now = incidents[incidents["status"].eq("open")] if not incidents.empty else incidents
    print(f"Watchdog as of {at:%Y-%m-%d %H:%M} UTC on {pkg.source}")
    print(f"{len(result.leads):,} leads checked, {len(open_now)} incidents open\n")
    for inc in open_now.itertuples(index=False):
        new = " (new)" if inc.opened_at > since else ""
        print(f"  {inc.opened_at:%b %d}  {inc.title}: {inc.leads_so_far} leads{new}")

    window = result.actions[(result.actions["at"] > since) & (result.actions["at"] <= at)]
    print(f"\nActions from {since:%b %d %H:%M} to {at:%b %d %H:%M} UTC (dry run): {len(window)}")
    for (check, mode), n in window.groupby(["check", "mode"]).size().items():
        print(f"  {n:>4}  {check} ({MODE.get(mode, mode)})")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            for row in window.to_dict("records"):
                fh.write(json.dumps(row, default=str) + "\n")
        print(f"\nWrote {len(window)} actions to {args.out}")

    if args.warm_cache:
        if not llm.available():
            print("\nNo ANTHROPIC_API_KEY, so there's nothing to warm.")
            return 1
        if warm_cache(result, pkg["marketing_ops_changelog"]):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
