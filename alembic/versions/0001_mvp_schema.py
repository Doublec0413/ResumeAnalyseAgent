"""Create the v1.4 MVP schema."""
import os

from alembic import op

revision = "0001_mvp_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    dim = int(os.getenv("EMBEDDING_DIM", "1024"))
    if dim <= 0 or dim > 16000:
        raise ValueError("EMBEDDING_DIM is outside pgvector limits")
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""CREATE TABLE jobs (job_id TEXT PRIMARY KEY, jd_raw TEXT NOT NULL, jd_profile_json JSONB, status TEXT NOT NULL, total_resumes INTEGER NOT NULL, done_resumes INTEGER DEFAULT 0, created_at DOUBLE PRECISION NOT NULL, updated_at DOUBLE PRECISION NOT NULL, workflow_config_json JSONB NOT NULL)""")
    op.execute("""CREATE TABLE resumes (resume_id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(job_id), filename TEXT NOT NULL, source_format TEXT, file_sha256 TEXT NOT NULL, raw_doc_json JSONB, index_status TEXT DEFAULT 'PENDING', status TEXT NOT NULL, stage TEXT NOT NULL, error_json JSONB, elapsed_ms INTEGER DEFAULT 0, result_json JSONB, UNIQUE(job_id,file_sha256))""")
    op.execute("CREATE INDEX idx_resumes_job ON resumes(job_id,status)")
    op.execute("""CREATE TABLE extractions (extraction_id TEXT PRIMARY KEY, resume_id TEXT NOT NULL REFERENCES resumes(resume_id), profile_json JSONB NOT NULL, prompt_id TEXT NOT NULL, prompt_version TEXT NOT NULL, model TEXT NOT NULL, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, unmapped_text_ratio REAL NOT NULL, revision_round INTEGER DEFAULT 0, trace_id TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL)""")
    op.execute("""CREATE TABLE match_results (match_id TEXT PRIMARY KEY, resume_id TEXT NOT NULL REFERENCES resumes(resume_id), job_id TEXT NOT NULL REFERENCES jobs(job_id), score INTEGER NOT NULL CHECK(score BETWEEN 0 AND 100), recommend_interview BOOLEAN NOT NULL, dimension_json JSONB NOT NULL, reasons_json JSONB NOT NULL, payload_json JSONB NOT NULL, prompt_version TEXT NOT NULL, revision_round INTEGER DEFAULT 0, trace_id TEXT NOT NULL)""")
    op.execute("""CREATE TABLE question_sets (qset_id TEXT PRIMARY KEY, resume_id TEXT NOT NULL REFERENCES resumes(resume_id), job_id TEXT NOT NULL REFERENCES jobs(job_id), questions_json JSONB NOT NULL, question_count INTEGER NOT NULL, prompt_version TEXT NOT NULL, revision_round INTEGER DEFAULT 0, trace_id TEXT NOT NULL)""")
    op.execute("""CREATE TABLE followup_sets (fset_id TEXT PRIMARY KEY, resume_id TEXT NOT NULL REFERENCES resumes(resume_id), followups_json JSONB NOT NULL, followup_count INTEGER NOT NULL, prompt_version TEXT NOT NULL, revision_round INTEGER DEFAULT 0, trace_id TEXT NOT NULL)""")
    op.execute("""CREATE TABLE checker_reports (report_id TEXT PRIMARY KEY, resume_id TEXT NOT NULL REFERENCES resumes(resume_id), round INTEGER NOT NULL, status TEXT NOT NULL, issues_json JSONB NOT NULL, revision_feedback_json JSONB NOT NULL, should_retry BOOLEAN NOT NULL, rule_ms INTEGER DEFAULT 0, llm_ms INTEGER DEFAULT 0, created_at DOUBLE PRECISION NOT NULL)""")
    op.execute("""CREATE TABLE traces (span_id TEXT PRIMARY KEY, trace_id TEXT NOT NULL, job_id TEXT NOT NULL, resume_id TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL, start_ts DOUBLE PRECISION NOT NULL, end_ts DOUBLE PRECISION NOT NULL, duration_ms INTEGER NOT NULL, attrs_json JSONB NOT NULL)""")
    op.execute("CREATE INDEX idx_traces_trace ON traces(trace_id,start_ts)")
    op.execute("""CREATE TABLE embedding_cache (cache_key TEXT PRIMARY KEY, model TEXT NOT NULL, dim INTEGER NOT NULL, vec BYTEA NOT NULL, created_at DOUBLE PRECISION NOT NULL, hit_count INTEGER DEFAULT 0)""")
    op.execute("""CREATE TABLE flywheel_cases (case_id TEXT PRIMARY KEY, kind TEXT NOT NULL, jd_role TEXT NOT NULL, payload_json JSONB NOT NULL, human_rating INTEGER NOT NULL, human_edit_json JSONB NOT NULL, reusable BOOLEAN NOT NULL, source_resume_id TEXT NOT NULL REFERENCES resumes(resume_id), created_at DOUBLE PRECISION NOT NULL)""")
    op.execute("CREATE INDEX idx_flywheel_kind ON flywheel_cases(kind,jd_role,human_rating)")
    op.execute(f"""CREATE TABLE resume_chunks (chunk_id TEXT PRIMARY KEY, resume_id TEXT NOT NULL REFERENCES resumes(resume_id), section TEXT NOT NULL, block_ids JSONB NOT NULL, text TEXT NOT NULL, char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, embedding vector({dim}), embedding_model TEXT NOT NULL, embedding_sha TEXT NOT NULL, index_status TEXT DEFAULT 'READY')""")
    op.execute("CREATE INDEX idx_resume_chunks_ivf ON resume_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)")
    op.execute(f"""CREATE TABLE jd_chunks (chunk_id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(job_id), requirement_id TEXT NOT NULL, text TEXT NOT NULL, embedding vector({dim}), embedding_model TEXT NOT NULL, embedding_sha TEXT NOT NULL)""")


def downgrade() -> None:
    for table in ("jd_chunks", "resume_chunks", "flywheel_cases", "embedding_cache", "traces", "checker_reports", "followup_sets", "question_sets", "match_results", "extractions", "resumes", "jobs"):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
