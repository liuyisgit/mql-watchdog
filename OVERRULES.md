# Where the AI got it wrong

This log covers the build, which Claude wrote and Yi directed. Each entry says what the AI did or said, who or what caught it, and what changed. Overrules made inside the app are saved separately to `.watchdog/decisions.csv`.

| Date | What the AI did | Caught by | What changed |
| --- | --- | --- | --- |
| Dec 9 | Claude said choosing between two diagnoses, silent handoff breaks or a loose MQL definition, was still open. | Yi: the data points one way. The ADs' worked rate held at about 30% while the share of leads reaching them fell from 97% to 39%. | The handoff breaks are the diagnosis. The MQL definition became the "what I'd do next" answer. |
| Dec 9 | The first engine marked 56 unassigned leads with nothing to route on as "needs a yes" for an owner called "nobody". A missing owner read from the data counted as true. | The count test against the analysis | Missing owners are now handled explicitly. Those 56 go to a person. |
| Dec 9 | The agent would have nudged Boris Petrov at 07:54 on Sep 1 about a lead it had suggested routing to him on Aug 28. He had left that morning. | The test that no action targets someone after their end date | The owner is checked again at the moment of each action, not only at routing. |
| Dec 9 | The code package was named `watchdog`. That's also the name of a library Streamlit uses to watch files, so the app wouldn't start. | Starting the app and reading the error | Renamed the package to `mqlwatch`. |
| Dec 9 | The weekly report chart coloured the report blue and real contact grey. The charting library sorted the series alphabetically. | Reviewing a screenshot | The colour order is now set explicitly, with the real rate in blue. |
| Dec 9 | On Aug 18 the replay showed 61 failed EMEA alerts and a last failure on Sep 30. The agent could only have seen 4 by then. | Reviewing the replay on Aug 18 | Incident evidence now uses only what the agent could see on the replay date. |
| Dec 9 | The AI layer forced Claude to answer through a tool. Claude Sonnet 5.5 rejects that with an error. Every Ask Claude click would have quietly fallen back to the rules, and `--check-ai`, a plain text call, would still have said ready. | Two separate checks: Claude reading the current API docs before the first live call, and Claude Code in VS Code reading the code on Yi's laptop | Switched to the pattern the docs give for this model: a strict tool, tool choice left on auto, and a prompt that names the tool. Low effort, with room for thinking. `--check-ai` now makes the same structured call the app does. |

Add new rows as you go. Write what the AI did, who or what caught it, and what changed.
