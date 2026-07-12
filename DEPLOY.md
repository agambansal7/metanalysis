# Deploying MetaAnalysisLabs (production)

The production stack is **Postgres + Redis + a web server + a Celery worker**, orchestrated
by `docker-compose.yml`. Authentication is enforced and projects are scoped per user.

## 1. Prerequisites
- Docker + Docker Compose
- `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` (and optionally `NCBI_API_KEY`)

## 2. Configure secrets
Create a `.env` next to `docker-compose.yml`:

```bash
JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
POSTGRES_PASSWORD=$(python -c "import secrets; print(secrets.token_urlsafe(24))")
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
NCBI_API_KEY=...
```

## 3. Launch
```bash
docker compose up -d --build
```

This starts:
- **db** — Postgres 16 (persistent volume `pgdata`)
- **redis** — Celery broker/result backend
- **web** — FastAPI (uvicorn) on `:8000`, `REQUIRE_AUTH=true`
- **worker** — Celery worker for screening/analysis jobs

Tables are created automatically on first web start (`create_tables()` also runs the
lightweight, DB-agnostic column migrations). Open `http://localhost:8000` and create the
first account via the sign-in screen.

## 4. What changes vs. dev
| Concern | Dev (default) | Production |
|---|---|---|
| Database | SQLite | Postgres (`DATABASE_URL`) |
| Auth | off (`REQUIRE_AUTH=false`) | on — token required, projects per-user |
| Long jobs | in-process BackgroundTasks | Celery worker (`USE_CELERY=true`, `REDIS_URL` set) |
| Job durability | in-memory + `jobs` table | `jobs` table + Celery, survives web restart |

## 5. Scaling
- Scale the worker: `docker compose up -d --scale worker=3`.
- Put the web service behind a reverse proxy (nginx/Caddy) for TLS.
- Point `DATABASE_URL` at a managed Postgres and `REDIS_URL` at a managed Redis for HA.

## 6. Notes / hardening still recommended
- Per-endpoint ownership checks on sub-resources (search/screening/studies/analysis) —
  project-level scoping is enforced today; sub-resources trust the project id.
- Rotate `JWT_SECRET` via your secrets manager; consider refresh tokens.
- Object storage (S3) for uploaded PDFs instead of the local `uploads` volume.
- Alembic for versioned migrations if the schema churns frequently.
