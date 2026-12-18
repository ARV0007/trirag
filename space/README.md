---
title: TriRAG
emoji: 🔧
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Hindi-first maintenance copilot with an agent crew
---

# TriRAG: live demo

A Hindi-first maintenance copilot: vibration physics + fault graph + manual retrieval, run by an
agent crew that asks the next best question, gates repairs behind lockout, checks its own answers
and cites manual pages.

Pick a sample bearing recording, describe the problem in Hindi, Hinglish or English, and answer
the crew's questions.

**About this demo:** it runs on a free CPU, so answers take 20–60 seconds, and each visitor gets a
limited number of questions an hour. Web search for new manuals is switched off here. The graph is
read from its seed file instead of Neo4j, and the vector store is embedded Qdrant.

Code, results and the full setup: https://github.com/ARV0007/trirag
