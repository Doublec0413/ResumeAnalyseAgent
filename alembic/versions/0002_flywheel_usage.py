"""add flywheel reuse statistics

Revision ID: 0002_flywheel_usage
Revises: 0001_mvp_schema
"""

from alembic import op
import sqlalchemy as sa


revision = "0002_flywheel_usage"
down_revision = "0001_mvp_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "flywheel_cases",
        sa.Column("reuse_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "flywheel_cases",
        sa.Column("last_reused_at", sa.Float(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("flywheel_cases", "last_reused_at")
    op.drop_column("flywheel_cases", "reuse_count")
