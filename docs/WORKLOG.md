# Work log

## Day 0 — Sun 13 Dec 2026 — Environment

Done
- Created the project skeleton: `pyproject.toml`, `uv.lock`, `docker-compose.yml`, `.env.example`,
  `.gitignore`, package folders, docs.
- Wrote `scripts/check_env.sh`, `scripts/download_cwru.py`, `scripts/download_models.py`.
- Wrote the design: `docs/architecture.md`.

To finish today (on the Mac)
- [ ] `bash scripts/check_env.sh` and review the output
- [ ] `git init` + first commit
- [ ] `uv sync`
- [ ] `cp .env.example .env` and fill in keys
- [ ] `docker compose up -d`, open both dashboards
- [ ] `python3 scripts/download_cwru.py`
- [ ] `uv run python scripts/download_models.py` (smoke test must say "All models ready.")

Next (Day 1): the vibration brain.
