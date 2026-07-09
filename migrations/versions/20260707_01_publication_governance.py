"""Create or upgrade to the publication-governance schema.

Revision ID: 20260707_01
Revises: None
"""

from alembic import op
import sqlalchemy as sa

from app.models.database import Base

revision = "20260707_01"
down_revision = None
branch_labels = None
depends_on = None

NEW_TABLES = [
    "audit_events",
    "extraction_adjudications",
    "extraction_verifications",
    "evidence_sources",
    "adjudications",
    "review_decisions",
    "protocol_versions",
]


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    had_studies = "studies" in inspector.get_table_names()

    # Fresh installations receive the full current schema. For pre-Alembic
    # installations, create_all adds only the new governance tables.
    Base.metadata.create_all(bind=bind)

    if had_studies:
        columns = {column["name"] for column in sa.inspect(bind).get_columns("studies")}
        if "pdf_sha256" not in columns:
            op.add_column("studies", sa.Column("pdf_sha256", sa.String(length=64)))

    # Old single-review flags are not valid evidence of dual verification.
    if had_studies:
        op.execute(sa.text("UPDATE studies SET extraction_verified = 0"))


def downgrade() -> None:
    bind = op.get_bind()
    tables = set(sa.inspect(bind).get_table_names())
    for name in NEW_TABLES:
        if name in tables:
            op.drop_table(name)
    if "studies" in tables:
        columns = {column["name"] for column in sa.inspect(bind).get_columns("studies")}
        if "pdf_sha256" in columns:
            with op.batch_alter_table("studies") as batch:
                batch.drop_column("pdf_sha256")
