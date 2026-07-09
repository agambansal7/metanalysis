# Metanalysis

An auditable, human-governed platform for systematic reviews and pairwise
meta-analysis. AI can suggest search terms, prioritise records, and propose
extracted values; it cannot make final eligibility, extraction, certainty, or
publication decisions.

This software supports a trained review team. It does not by itself make a
review “PRISMA compliant” or publication-ready; the publication endpoint opens
only after its machine-checkable governance and provenance gates pass.

## Safety model

- API access fails closed until one or more high-entropy `APP_API_KEYS` are set.
- A complete protocol must be versioned and signed before evidence retrieval.
- The executed search query must exactly match the latest signed protocol.
- Eligibility requires two independent reviewer credentials; conflicts require
  a third credential for adjudication.
- Uploaded PDFs are size-limited, hash-recorded, structurally parsed, and
  rejected if spoofed, corrupt, empty, or encrypted.
- Every synthesis value must link to a quote verified on a page of that exact
  hashed PDF. Corrections invalidate verification.
- Extraction requires two independent approvals (or independent adjudication).
- Analyses accept only verified studies and pre-specified outcome/effect/model
  combinations. Random-effects inference uses REML with modified HKSJ.
- Protocol, review, extraction, analysis, and report events form a
  tamper-evident hash chain.
- Reports and PRISMA counts are deterministic. Report files are SHA-256 hashed
  into the audit trail.
- Experimental Bayesian analysis, heuristic GRADE, trim-and-fill estimates,
  bulk AI confirmation, and AI-authored manuscripts are disabled by default.

## Install and run

Python 3.11 or 3.12 is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Generate at least three independent credentials for a two-reviewer plus
adjudicator workflow:

```bash
openssl rand -hex 32
openssl rand -hex 32
openssl rand -hex 32
```

Place them comma-separated in `APP_API_KEYS`. Each API request must include one
as `X-API-Key`. The bundled local UI asks for a key and keeps it only in browser
session storage.

Apply migrations, then start the service:

```bash
alembic upgrade head
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- UI: <http://127.0.0.1:8000/static/index.html>
- API: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>

By default startup also upgrades the database and fails if migration cannot
complete. If your process manager runs migrations separately, set
`RUN_MIGRATIONS_ON_STARTUP=false` after `alembic upgrade head` has succeeded.
SQLite is suitable for a single-machine evaluation. A managed PostgreSQL
database, encrypted backups, TLS/identity-aware proxy, secret manager, and
external job runner are required before a multi-user production deployment.

## Governed workflow

1. Create a project. Version 1 of its protocol is created as a draft.
2. Complete `information_sources`, database-specific `search_strategy`,
   `outcomes`, `analysis_plan.analyses`, `risk_of_bias_plan`, and
   `certainty_plan`; create and sign the protocol through `/api/governance`.
3. Execute the exact signed queries. Retrieval errors fail loudly.
4. Run AI screening only as prioritisation. Submit record-level human decisions
   from two different API keys at title/abstract and full-text stages.
5. Upload the report PDF, extract candidate data, correct it, and attach
   page/quote evidence for each required field.
6. Approve extraction from two different API keys. Resolve disagreements with
   a third key.
7. Run only a pre-specified analysis. Ratio effects are stored internally on
   the log scale and transformed in reader-facing forest plots/reports.
8. Inspect `/api/governance/{project_id}/audit/verify` and
   `/api/reports/{project_id}/prisma`.
9. Generate the deterministic DOCX report. A `409` response lists every
   unresolved publication-readiness blocker.

## Verification

```bash
python -m compileall app tests migrations
pytest -q --cov=app --cov-report=term-missing
pip check
pip-audit -r requirements.txt
```

CI runs Python 3.11 and 3.12 tests, the coverage ratchet, and dependency audit.

## Important limitations

- Automated suggestions and extraction remain fallible and require human
  verification against source reports.
- The current synthesis engine covers conventional pairwise fixed/random
  effects, not network, multivariate, IPD, diagnostic-accuracy, or living
  meta-analysis workflows.
- Automatic GRADE is intentionally unavailable. Certainty judgments require a
  dedicated human-governed workflow before a Summary of Findings table can be
  considered publication-ready.
- Search coverage depends on configured source APIs and licenses. Teams remain
  responsible for peer-reviewing strategies and searching every protocol source.
- The bundled browser client is for trusted local use, not an internet-facing
  authentication system.

## License

MIT. See [LICENSE](LICENSE).
