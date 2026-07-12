# MetaAnalysisLabs

An AI-powered platform that runs the complete systematic review and meta-analysis workflow
end to end — from a research question to a publication-ready manuscript — with a human in the
loop at every step and reproducible, auditable outputs.

## Pipeline

**Search → Screen → Confirm → Extract → Analyze → Report**, with validation throughout.

- **Sensitivity-first search** — Claude extracts PICO and builds a `Population AND Intervention`
  PubMed query (no outcome filter, so eligible studies aren't silently dropped), with an
  optional publication-date range and up to 10,000 records.
- **Fast advisory screening** — a two-model cascade (Haiku first pass → Sonnet escalation on
  uncertain cases), advisory only (the human decides), with near-duplicate detection, a
  seed-based recall check, a random-sample exclude audit, and dual independent human review
  with Cohen's κ.
- **Full-text stage** — upload PDFs for the confirmed set and re-screen against the criteria.
- **Confirmation gate** — the human locks the final analysis set before any extraction.
- **Timepoint-aware extraction** — distinct outcomes per timepoint, per-number provenance,
  percentage → events and median/IQR → mean/SD (Wan et al.) and CI → SE conversions, and
  **dual extraction** that flags numeric disagreements for verification.
- **Rigorous meta-analysis** — random-effects with **REML + Hartung-Knapp**, Mantel-Haenszel
  and Peto for rare events, heterogeneity (I², τ², prediction interval), leave-one-out and
  trim-and-fill, **GRADE certainty** and **risk of bias**, forest/funnel plots, and a baseline
  table.
- **Reproducible outputs** — a dataset CSV plus standalone **R (`metafor`)** and **Python**
  scripts that reproduce every number independently.
- **Manuscript** — a PRISMA-2020 Methods & Results section with a PRISMA flow diagram and a
  **DOCX** export.
- **Validation harness** — measure search/screening recall and pooled-estimate agreement
  against known-answer published reviews.

## Product

- Modern single-page web app (served at `/`)
- **Authentication** (JWT + bcrypt) and **multi-tenancy** — projects are scoped to their owner,
  with enforced isolation on every data endpoint
- **Cost/usage tracking** and **durable background jobs**
- Postgres + Redis/Celery ready; one-command Docker deployment (see `DEPLOY.md`)

## Quick start (development)

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add ANTHROPIC_API_KEY, OPENAI_API_KEY, (optional) NCBI_API_KEY
uvicorn app.main:app --reload
```

Open http://localhost:8000 — the web app — or http://localhost:8000/docs for the API.

## Production

See [DEPLOY.md](DEPLOY.md) for the Docker Compose stack (Postgres + Redis + web + Celery worker)
with authentication enforced.

## Testing

```bash
pytest tests/ -v
```

## Tech stack

FastAPI · SQLAlchemy (SQLite / Postgres) · Claude (reasoning, screening, extraction, writing) ·
OpenAI embeddings · NumPy/SciPy statistics · Matplotlib · python-docx · Celery/Redis · Docker

## License

MIT
