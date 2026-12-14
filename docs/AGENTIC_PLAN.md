# TriRAG v2 — the agentic upgrade

Goal: TriRAG stops being a smart pipeline and becomes an agent that **decides what to do next,
acts, checks its own work, remembers each machine, and learns from outcomes**.
Build mode: Claude writes and tests the code (Aman switched modes on Day 6); docs explain every piece.

| # | Feature | What the agent does by itself | How we prove it works |
|---|---|---|---|
| 1 | Machine memory | Keeps a history per machine: diagnoses, repairs, greasing, readings | Unit tests; history shown in the UI |
| 2 | Closed loop + learning | After a repair, re-checks a new recording; if the fault is still there it reopens and tries the next cause; confirmed outcomes update cause priors | Simulation: top-1 accuracy rises as outcomes accumulate |
| 3 | Smart next action | Chooses between a question, a measurement, or a photo by information gained per unit of effort | Eval: same accuracy with less technician effort than questions-only |
| 4 | Damage photo | Reads a photo of the opened bearing, names the ISO 15243 damage type, uses it as evidence | Labelled test photos; belief shift checked |
| 5 | Agent crew | Supervisor + vibration analyst + manual researcher + parts agent + checker + **safety officer** (blocks repair steps until lockout is confirmed) | Tests: no answer ever skips the safety gate; checker catches planted wrong claims |
| 6 | Watchdog | Scheduled checks on every machine; tracks fault strength over time, estimates remaining life, drafts a work order early | Replay of a run-to-failure series: alert lead time |
| 7 | Self-extending knowledge | Notices questions it can't answer, finds a manual, ingests it with grounding checks, after approval | Gap questions answered after ingestion |
| 8 | Evals + red-team | Whole-conversation scoring, LLM judge for Hindi, prompt-injection attacks hidden in manual pages | Attack success rate (target 0), judge scores in CI |

Order matters: 1 is the foundation (2, 3 and 6 need history), 5 restructures the agent, 8 tests all of it.

## Status (Day 6, 14 Dec 2026)

| # | Feature | Status | Result |
|---|---|---|---|
| 1 | Machine memory | done | `memory/machines.py`, 4 tests |
| 2 | Closed loop + learning | done | solved 90% vs 38% one-fix; first-fix 37.7% -> 43.4% with learning (`learning.md`) |
| 3 | Smart next action | done | top-1 63.0% vs 49.6% (3 questions) at less effort than asking all (`next_action.md`) |
| 4 | Damage photo | done, live eval on Mac | 61 SKF handbook photos, images only (`damage_photos.md`) |
| 5 | Agent crew + safety officer + checker | done | API, UI, MCP, CLI all use the crew; 10 tests |
| 6 | Watchdog | done | 40/40 simulated failures caught, 0/20 false alarms, median 20 d warning vs 10 (`watchdog.md`) |
| 7 | Self-extending knowledge | done, run live | worm-gearbox gap -> DuckDuckGo found 2 manuals -> approved -> 63 chunks -> gap resolved -> answered from p.9; partial-coverage gap for oil grade; 9 tests |
| 8 | Evals + red-team | done | 150 trajectories, every rule 100%; live judge + red-team on Mac (`judge.md`, `redteam.md`) |
