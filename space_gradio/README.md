---
title: TriRAG
sdk: gradio
app_file: app.py
python_version: "3.12"
startup_duration_timeout: 1h
preload_from_hub:
  - BAAI/bge-m3
---

# TriRAG: live demo

A Hindi-first maintenance copilot: vibration physics + fault graph + manual retrieval, run by an
agent crew that asks the next best question, gates repairs behind lockout, checks its own answers
and cites manual pages.

**About this demo:** the first start after a restart downloads the public manuals and bearing
recordings and builds the search index (about 15 minutes). After that, answers take 20–60 seconds.
Each visitor gets a limited number of questions an hour; web search for new manuals is off here.

Code, results and the full setup: https://github.com/ARV0007/trirag ·
Interactive tour: https://arv0007.github.io/demos/trirag/
