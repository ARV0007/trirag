# Understanding Mistri, from scratch

This file explains Mistri in the order it gets built. Every chapter ends with counter-questions:
the kind an interviewer would ask. If you can answer them out loud, you own that chapter.

---

## Chapter 0 — The big picture: a workshop

Picture a small workshop with one brilliant senior mechanic. Mistri copies how he works.

| In the workshop | In Mistri |
|---|---|
| The mechanic puts a screwdriver on the motor and *listens* | **Vibration brain**: reads the vibration signal and finds the "tick" of a damaged bearing |
| A shelf of manuals with an index card for every page | **Qdrant**: every manual chunk stored as vectors so it can be found fast |
| A librarian who understands Hindi and English and files every page twice: once by *meaning*, once by *key words* | **BGE-M3**: one model that makes a dense vector (meaning) and a sparse vector (key words), across languages |
| A foreman who takes the librarian's top 50 pages and picks the best 5 | **Reranker** |
| The chart on the wall: symptom -> fault -> cause -> fix -> spare part | **Neo4j fault graph** |
| The mechanic himself: decides what to check next, asks one smart question, knows when he is sure | **LangGraph agent** |
| His voice, explaining in Hindi | **Gemini / Ollama** (the LLM) |
| The counter where jobs come in | **FastAPI** |
| Portable cabins that hold the shelf and the wall chart | **Docker** containers |
| The tool trolley that brings exactly the right tools | **uv** (Python packages) |

### Words you will meet (plain English)

- **Vibration signal**: thousands of numbers per second saying how much the machine shakes.
- **Frequency**: how many times per second something repeats. A ball rolling over a crack makes a
  tick that repeats at a fixed frequency.
- **FFT (spectrum)**: turns a signal into "how much energy at each frequency", like an equaliser.
- **Envelope analysis**: a bearing tick is tiny and buried in noise. Envelope analysis pulls out the
  rhythm of the ticks so their frequency stands out.
- **BPFO / BPFI / BSF / FTF**: the four tick frequencies of a damaged bearing (outer race, inner
  race, ball, cage). You calculate them from the bearing's size and the shaft speed.
- **Embedding / vector**: a list of numbers that captures the meaning of a piece of text. Similar
  meaning -> nearby vectors.
- **Dense vs sparse**: dense = meaning ("grinding noise" ~ "abnormal sound"); sparse = exact
  important words ("6205", "BPFI").
- **RRF (Reciprocal Rank Fusion)**: a simple way to merge two ranked lists: things ranked high in
  either list float to the top.
- **Knowledge graph**: facts stored as dots (things) and arrows (relationships), so you can walk
  from a symptom to a fix.
- **Agent**: a loop where the LLM decides the next step (search, ask, answer) instead of running a
  fixed script.

### Counter-questions
1. Why can't plain vector search answer "the motor is grinding, what do I do?" well on its own?
2. Why does Mistri need *both* a vector store and a graph store?
3. Which part of Mistri would still work if the internet went down? Which part would not?

---

## Chapter 1 — The environment (Day 0)

### What we set up and why

- **uv** manages Python and packages. `pyproject.toml` lists what we need; `uv.lock` pins the exact
  versions of all ~200 packages so the project installs the same way on any machine.
- **Docker** runs two databases in containers, so nothing gets installed into macOS itself.
  `docker-compose.yml` describes both; one command starts them.
- **Qdrant** (port 6333) stores manual chunks as vectors. It has a dashboard in the browser.
- **Neo4j** (ports 7474 and 7687) stores the fault graph. 7474 is the browser UI, 7687 is the port
  Python talks to.
- **.env** holds secrets and settings (API keys, passwords). It is gitignored.
- **CWRU dataset**: real vibration recordings from a test motor at Case Western Reserve University,
  with bearings deliberately damaged in known places. Because we know the true answer for every
  file, we can measure accuracy honestly.
- **BGE-M3 + reranker**: downloaded once, then run on the Mac with no internet and no rate limits.

### Counter-questions
1. Why pin exact versions with a lockfile instead of just `pip install docling`?
2. What happens to the Neo4j data if you run `docker compose down`? And `down -v`?
3. Why keep models and datasets out of git?
4. The smoke test checks that a Hindi sentence lands closer to the right English sentence than to an
   unrelated one. Why is that the single most important check for Mistri?
