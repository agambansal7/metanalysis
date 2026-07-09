Run `alembic upgrade head` before starting the application. The first migration
supports both a fresh database and the repository's former pre-Alembic schema;
legacy single-review extraction approvals are deliberately reset.
