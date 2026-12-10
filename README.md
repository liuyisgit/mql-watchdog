# MQL Watchdog

Quillon's MQLs stopped reaching sellers, and nobody noticed for two months. Each time another team changed a system, the handoff broke in a new place: the CMS migration, the Slack cleanup, the territory change. The weekly report couldn't show it, because it counts status changes, not seller contact.

This agent follows every lead through the five steps of the handoff and checks each one against the rules:

1. The form fill became an MQL
2. The MQL has an owner
3. The owner is the right person and still works here
4. The owner's alert was delivered
5. A seller contacted the person inside the response window

When a step fails, the agent fixes it if there's only one right answer. If the fix is a guess, it waits for a person to say yes. If it can't route the lead at all, it hands it to a person. When several leads fail the same way, it opens an incident and suggests the likely cause from the changelog.

It runs on the data package as a replay, so you can watch it catch each break on the day it started.

## Run it on your laptop

You need Python 3.10 or newer (`python3 --version` to check).

On a Mac:

```bash
cd mql-watchdog
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, in PowerShell:

```powershell
cd mql-watchdog
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

PowerShell often blocks `activate`, so on Windows run every command through `.venv\Scripts\python.exe`. For example: `.venv\Scripts\python.exe -m streamlit run app.py`.

The data package is already in `data/`. To use a different copy, put its CSVs there (any subfolder works). Then:

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser. You can also load the zip straight from the sidebar instead of using `data/`.

To turn on the AI explanations, copy `.env.example` to `.env` and paste your Anthropic API key into it. Then check the key works:

```bash
python run_agent.py --check-ai
python run_agent.py --warm-cache     # optional: before a demo, ask Claude about every incident on each Jump to date
```

`--warm-cache` replays each date in the sidebar's **Jump to** list at the end of the day UTC. On each date it asks Claude about every incident the app shows, with the evidence on screen and only the changelog entries logged by then. On this data package that's 49 questions. Each answer is cached under a fingerprint of its prompt, so an incident panel only shows Claude's answer for the evidence on screen. When there isn't one, as on most days you pick with the slider, the panel shows the rules answer and an **Ask Claude** button.

Everything works without a key. The explanations then come from a rules-based match against the changelog.

An API key comes from the Claude Console and is billed separately from a Claude plan. Max and Ultra plans include [monthly API credits](https://support.claude.com/en/articles/17154008-monthly-api-credits-for-max-ultra-and-team-plans). One Ask Claude click costs about a cent on Claude Sonnet 5.5, so a demo with rehearsals costs well under a dollar.

## Moments worth showing

Use **Jump to** in the sidebar, or open these links directly:

| Date | What the agent sees | Link |
| --- | --- | --- |
| Jul 9 | Unassigned queue jumps from about 1 a week to 7 | http://localhost:8501/?as_of=2026-07-09 |
| Jul 13 | Personal-email fills stop creating MQLs, with nothing in the changelog | http://localhost:8501/?as_of=2026-07-13 |
| Aug 5 | The first contact-us fill on the rebuilt form doesn't become an MQL. Incident opens 10 minutes later | http://localhost:8501/?as_of=2026-08-05 |
| Aug 18 | The first EMEA alert fails with channel_not_found. Alerts go out as DMs instead | http://localhost:8501/?as_of=2026-08-18 |
| Sep 1 | The first lead routed to an AD who left that morning gets re-routed to the account's new AD | http://localhost:8501/?as_of=2026-09-01 |
| Oct 8 | The pull date: everything at once | http://localhost:8501/?as_of=2026-10-08 |

## How it decides

The rules live in `mqlwatch/config.py`. They're plain values a person can read and change.

- **Qualifying forms are matched by name and page, not form ID.** That's why the rebuilt forms are caught.
- **Response windows** come from the README: 24 hours for demo and partner requests, 5 business days for everything else. The owner is nudged halfway through.
- **Worked** means an AD or AE logged a call, email or meeting with the person inside the window. Tasks don't count.
- **Routing when a lead has no owner** tries, in order: the AD on the account (with territory moves applied by date), the least-loaded AD in the account's region, the least-loaded AD in the region of the account's AE, the least-loaded AD in the region of the contact's country. Then it hands the lead to a person.

What the agent does on its own:
- creates a missed MQL it can route
- re-routes leads from people who left
- re-sends failed alerts as DMs
- tells AEs about leads from their customers
- nudges owners
- flags records the routing tool marked Converted without any contact

What waits for a yes: routing it had to infer, personal-email fills and imported lists.

What goes to a person: missed windows and leads with nothing to route on.

Everything runs as a dry run. Each action is logged with its time, target and reason, and nothing is sent anywhere.

## Where the AI fits, and how to overrule it

The rules decide every action. Claude does two things, and only when you ask:

1. **Suggests the likely cause of an incident.** It reads the incident's evidence and the marketing ops changelog, and says which entry explains it, or that none does.
2. **Writes the note the seller reads**, so the AD gets context instead of a bare alert.

The model's answers can't trigger an action. CRM text and the changelog go to the model wrapped in `<data>` tags, with an instruction to ignore any instructions inside them. Every answer is cached and logged with its model, timing and output (Audit log tab), and falls back to the rules if the call fails.

Every incident has an **Agree / Overrule** choice with a required reason, saved to `.watchdog/decisions.csv`. If you overrule with "this is expected", the agent stops treating that incident as open. That's how it learns a rule nobody wrote down.

`OVERRULES.md` logs the times the AI got the build wrong while we were making it, and how each was caught.

## Tests

```bash
python -m pytest -q
```

The unit tests need no data. The package tests pin the numbers from the analysis, so a change that breaks them fails loudly:
- 48 missed MQLs on the rebuilt forms
- 61 failed EMEA alerts
- 28 leads routed to ADs who left
- the weekly report rebuilt exactly in all 27 weeks
- the monthly reach numbers

One test checks the agent never routes a lead to someone after their end date. It caught a real bug.
Another opens the app on every Jump to date with Streamlit's AppTest, with no API calls, and fails on any exception.

## Running it for real

Only these first steps are needed for the demo:
1. Run `run_agent.py` every 15 minutes against the CRM and Slack APIs instead of CSVs, in dry run.
2. Post a daily digest to #mql-ops (see the Replay tab).

After two weeks of agreeing with what it would have done:
3. Turn on the safest action first: re-sending failed alerts as DMs.
4. Then routing fixes.
5. Escalations go to sales managers as one daily list per manager, not a message per lead.

## Tradeoffs and risks

- **The replay uses what really happened.** A lead the agent re-routed still shows a missed window, because at the time nobody acted on it. The replay shows when the agent would have caught each break. It can't show what an AD would have done with the lead.
- **Rules first means less clever, more predictable.** Every action can be traced to a line in `config.py` and tested. The model only explains, so a bad answer costs a wrong suggestion, never a wrong action.
- **Least-loaded routing stands in for the real routing table**, which isn't in the package.
- **Thresholds were set on six months of data.** The unassigned-queue spike threshold and the "20 alerted MQLs in a row" rule will need tuning on live volume.
- **Too many alerts is a real risk.** At this volume, missed windows would mean about 30 escalations a week. That's why they'd batch into a daily list per manager.
- **Holding personal-email fills could hide real buyers.** It's a held decision rather than a drop for that reason.
- **"Worked" depends on sellers logging activity.** A seller who calls and doesn't log it counts as not worked. The agent can't fix that, but it makes it visible.
- **CRM text goes to the model.** Prompt injection is handled by keeping the model away from actions, wrapping data and logging every call.

## Put it on GitHub and Railway

```bash
git init
git add .
git commit -m "MQL watchdog: rules engine, replay UI, tests"
gh repo create mql-watchdog --private --source=. --push
```

`.gitignore` keeps `.env`, the data and local state out of the repo. GitHub Actions runs the tests on every push (`.github/workflows/ci.yml`).

For a link the panel can open:
1. On Railway, create a project from the GitHub repo. The `Procfile` starts the app.
2. Add `ANTHROPIC_API_KEY` as a variable.
3. Upload the data zip from the sidebar once it's running.

## Files

| Path | What it does |
| --- | --- |
| `app.py` | The Streamlit UI |
| `run_agent.py` | The same agent from the command line, the way a scheduler runs it |
| `mqlwatch/config.py` | Every rule, in plain values |
| `mqlwatch/engine.py` | The checks, incidents, actions and replay |
| `mqlwatch/llm.py` | Claude: incident causes and seller notes, with rules fallback, cache and call log |
| `mqlwatch/audit.py` | Agree and overrule decisions |
| `mqlwatch/metrics.py` | The weekly report rebuilt, real worked rate, reach by month |
| `mqlwatch/data.py` | Loads the package from a folder or a zip, read in memory |
| `tests/` | Unit tests and checks against the package |
