# Notes

## Day 0 — Sun 13 Dec 2026

- Project chosen after comparing Mistri, Kadam (knee-rehab coach), Chaukas (scam-call shield) and
  Surya (rooftop solar). Mistri scored highest on uniqueness, data, evals and personal fit
  (mechanical B.Tech + signals background).
- Lives at `~/Documents/Coding/mistri`, next to forgeflow and transakt.
- Stack: Python 3.12 via uv, Qdrant + Neo4j in Docker, BGE-M3 + bge-reranker-v2-m3 local,
  Gemini for vision and Hindi, Ollama for offline steps, LangGraph for the agent.
- Ports: Qdrant 6333/6334, Neo4j 7474/7687, API 8090.
- Dependency set resolves cleanly: 203 packages in `uv.lock` (torch 2.15, transformers 5.27,
  FlagEmbedding 1.4.2, docling 2.158, langgraph 1.3).
- CWRU file links: `https://engineering.case.edu/sites/default/files/<N>.mat`. Nominal speeds:
  0 HP 1797 rpm, 1 HP 1772, 2 HP 1750, 3 HP 1730.
- To verify on Day 1: sampling rate of the normal-baseline files vs the 12k fault files.
