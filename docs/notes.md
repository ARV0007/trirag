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

## Day 1 — Sun 13 Dec 2026 (pulled forward)

- Setup script finished on the Mac: uv sync OK, Qdrant + Neo4j up (HTTP 200), qwen3:8b pulled
  (16 GB M4), BGE-M3 + reranker loaded, Hindi/Hinglish/English smoke test all OK.
- CWRU: 37/40 recordings downloaded. 235, 236, 237 (outer race 0.021 in, 1-3 HP) failed with
  server 503 / cut-off transfers. Re-run `python3 scripts/download_cwru.py` later; it skips
  finished files.
- **Gotcha: normal-baseline files (97-100) are 48 kHz, fault files are 12 kHz.** Proven by
  sub-harmonics: read at 12 kHz, normal files show peaks at 1/4, 2/4, 3/4 of shaft speed (SNR
  10-30), fault files do not (SNR ~1-2). Loader resamples them 48k -> 12k.
- Other file quirks: 99.mat also contains 98's channels; not every file has an RPM variable.
- Bearing 6205 multipliers from geometry match CWRU's published values exactly
  (BPFI 5.4152, BPFO 3.5848, BSF 4.7135 [2x convention], FTF 0.3983).
- Physics diagnosis: inner race 100%, normal 100%, outer race 50% (0.014 in outer-race files
  look almost healthy in the envelope), ball 1%. Ball faults are a known weak spot of envelope
  analysis on CWRU; extra evidence (1x spin, cage sidebands) did not separate them either.
- ML: random forest, leave-one-load-out 92.3% (stats) -> 96.4% (stats + physics).
  Leave-one-fault-size-out 31.5% -> 70.9%: **physics features more than double accuracy on a
  fault size the model never saw.** This is the headline result for the README.
- Design consequence for the agent: physics is trusted for race faults; when physics is
  unsure (ball faults, weak outer-race), the agent should use the ML vote + ask a follow-up
  question rather than say "healthy" with confidence.
