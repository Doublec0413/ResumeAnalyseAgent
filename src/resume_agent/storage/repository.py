import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON, Boolean, Float, Integer, LargeBinary, String, Text, func, select, text, update,
)
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from resume_agent.config import settings
from resume_agent.schemas import (
    CheckerReport, FollowUpSet, MatchResult, QuestionSet, ResumeProfile,
)


class Base(DeclarativeBase):
    pass


class JobRow(Base):
    __tablename__ = "jobs"
    job_id: Mapped[str] = mapped_column(String, primary_key=True)
    jd_raw: Mapped[str] = mapped_column(Text)
    jd_profile_json: Mapped[dict | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String)
    total_resumes: Mapped[int] = mapped_column(Integer)
    done_resumes: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[float] = mapped_column(Float)
    updated_at: Mapped[float] = mapped_column(Float)
    workflow_config_json: Mapped[dict] = mapped_column(JSON)


class ResumeRow(Base):
    __tablename__ = "resumes"
    resume_id: Mapped[str] = mapped_column(String, primary_key=True)
    job_id: Mapped[str] = mapped_column(String, index=True)
    filename: Mapped[str] = mapped_column(String)
    source_format: Mapped[str | None] = mapped_column(String)
    file_sha256: Mapped[str] = mapped_column(String)
    raw_doc_json: Mapped[dict | None] = mapped_column(JSON)
    index_status: Mapped[str] = mapped_column(String, default="PENDING")
    status: Mapped[str] = mapped_column(String)
    stage: Mapped[str] = mapped_column(String)
    error_json: Mapped[dict | None] = mapped_column(JSON)
    elapsed_ms: Mapped[int] = mapped_column(Integer, default=0)
    result_json: Mapped[dict | None] = mapped_column(JSON)


class ExtractionRow(Base):
    __tablename__ = "extractions"
    extraction_id: Mapped[str] = mapped_column(String, primary_key=True)
    resume_id: Mapped[str] = mapped_column(String, index=True)
    profile_json: Mapped[dict] = mapped_column(JSON)
    prompt_id: Mapped[str] = mapped_column(String)
    prompt_version: Mapped[str] = mapped_column(String)
    model: Mapped[str] = mapped_column(String)
    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    unmapped_text_ratio: Mapped[float] = mapped_column(Float)
    revision_round: Mapped[int] = mapped_column(Integer, default=0)
    trace_id: Mapped[str] = mapped_column(String)
    created_at: Mapped[float] = mapped_column(Float)


class MatchResultRow(Base):
    __tablename__ = "match_results"
    match_id: Mapped[str] = mapped_column(String, primary_key=True)
    resume_id: Mapped[str] = mapped_column(String, index=True)
    job_id: Mapped[str] = mapped_column(String, index=True)
    score: Mapped[int] = mapped_column(Integer)
    recommend_interview: Mapped[bool] = mapped_column(Boolean)
    dimension_json: Mapped[list] = mapped_column(JSON)
    reasons_json: Mapped[list] = mapped_column(JSON)
    payload_json: Mapped[dict] = mapped_column(JSON)
    prompt_version: Mapped[str] = mapped_column(String)
    revision_round: Mapped[int] = mapped_column(Integer, default=0)
    trace_id: Mapped[str] = mapped_column(String)


class QuestionSetRow(Base):
    __tablename__ = "question_sets"
    qset_id: Mapped[str] = mapped_column(String, primary_key=True)
    resume_id: Mapped[str] = mapped_column(String, index=True)
    job_id: Mapped[str] = mapped_column(String, index=True)
    questions_json: Mapped[dict] = mapped_column(JSON)
    question_count: Mapped[int] = mapped_column(Integer)
    prompt_version: Mapped[str] = mapped_column(String)
    revision_round: Mapped[int] = mapped_column(Integer, default=0)
    trace_id: Mapped[str] = mapped_column(String)


class FollowUpSetRow(Base):
    __tablename__ = "followup_sets"
    fset_id: Mapped[str] = mapped_column(String, primary_key=True)
    resume_id: Mapped[str] = mapped_column(String, index=True)
    followups_json: Mapped[dict] = mapped_column(JSON)
    followup_count: Mapped[int] = mapped_column(Integer)
    prompt_version: Mapped[str] = mapped_column(String)
    revision_round: Mapped[int] = mapped_column(Integer, default=0)
    trace_id: Mapped[str] = mapped_column(String)


class CheckerReportRow(Base):
    __tablename__ = "checker_reports"
    report_id: Mapped[str] = mapped_column(String, primary_key=True)
    resume_id: Mapped[str] = mapped_column(String, index=True)
    round: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String)
    issues_json: Mapped[list] = mapped_column(JSON)
    revision_feedback_json: Mapped[dict] = mapped_column(JSON)
    should_retry: Mapped[bool] = mapped_column(Boolean)
    rule_ms: Mapped[int] = mapped_column(Integer, default=0)
    llm_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[float] = mapped_column(Float)


class TraceRow(Base):
    __tablename__ = "traces"
    span_id: Mapped[str] = mapped_column(String, primary_key=True)
    trace_id: Mapped[str] = mapped_column(String, index=True)
    job_id: Mapped[str] = mapped_column(String)
    resume_id: Mapped[str] = mapped_column(String)
    name: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    start_ts: Mapped[float] = mapped_column(Float)
    end_ts: Mapped[float] = mapped_column(Float)
    duration_ms: Mapped[int] = mapped_column(Integer)
    attrs_json: Mapped[dict] = mapped_column(JSON)


class FlywheelRow(Base):
    __tablename__ = "flywheel_cases"
    case_id: Mapped[str] = mapped_column(String, primary_key=True)
    kind: Mapped[str] = mapped_column(String, index=True)
    jd_role: Mapped[str] = mapped_column(String, index=True)
    payload_json: Mapped[dict] = mapped_column(JSON)
    human_rating: Mapped[int] = mapped_column(Integer)
    human_edit_json: Mapped[dict] = mapped_column(JSON)
    reusable: Mapped[bool] = mapped_column(Boolean)
    source_resume_id: Mapped[str] = mapped_column(String)
    created_at: Mapped[float] = mapped_column(Float)
    reuse_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    last_reused_at: Mapped[float | None] = mapped_column(Float, nullable=True)


class CacheRow(Base):
    __tablename__ = "embedding_cache"
    cache_key: Mapped[str] = mapped_column(String, primary_key=True)
    model: Mapped[str] = mapped_column(String)
    dim: Mapped[int] = mapped_column(Integer)
    vec: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[float] = mapped_column(Float)
    hit_count: Mapped[int] = mapped_column(Integer, default=0)


class ResumeChunkRow(Base):
    __tablename__ = "resume_chunks"
    chunk_id: Mapped[str] = mapped_column(String, primary_key=True)
    resume_id: Mapped[str] = mapped_column(String, index=True)
    section: Mapped[str] = mapped_column(String)
    block_ids: Mapped[list] = mapped_column(JSON)
    text: Mapped[str] = mapped_column(Text)
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    embedding: Mapped[list | None] = mapped_column(JSON)
    embedding_model: Mapped[str] = mapped_column(String)
    embedding_sha: Mapped[str] = mapped_column(String)
    index_status: Mapped[str] = mapped_column(String, default="READY")


class JDChunkRow(Base):
    __tablename__ = "jd_chunks"
    chunk_id: Mapped[str] = mapped_column(String, primary_key=True)
    job_id: Mapped[str] = mapped_column(String, index=True)
    requirement_id: Mapped[str] = mapped_column(String)
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list | None] = mapped_column(JSON)
    embedding_model: Mapped[str] = mapped_column(String)
    embedding_sha: Mapped[str] = mapped_column(String)


def _sqlite_column_decl(column) -> str:
    type_name = type(column.type).__name__.upper()
    mapping = {
        "VARCHAR": "VARCHAR",
        "STRING": "VARCHAR",
        "TEXT": "TEXT",
        "INTEGER": "INTEGER",
        "FLOAT": "FLOAT",
        "BOOLEAN": "BOOLEAN",
        "JSON": "JSON",
        "LARGEBINARY": "BLOB",
    }
    return mapping.get(type_name, "TEXT")


def _ensure_sqlite_columns(sync_conn) -> None:
    """create_all 不会改已有表；按 ORM 元数据为本地 SQLite 补齐缺失列。"""
    for table in Base.metadata.sorted_tables:
        existing = {
            row[1]
            for row in sync_conn.execute(text(f"PRAGMA table_info({table.name})")).fetchall()
        }
        if not existing:
            continue
        for column in table.columns:
            if column.name in existing:
                continue
            sync_conn.execute(
                text(f"ALTER TABLE {table.name} ADD COLUMN {column.name} {_sqlite_column_decl(column)}")
            )


class Repository:
    def __init__(self) -> None:
        self.engine: AsyncEngine | None = None
        self.sessions: async_sessionmaker | None = None
        self._database_url = ""
        self._trace_lock = asyncio.Lock()

    async def init(self) -> None:
        url = settings().database_url
        if self.engine is not None and self._database_url == url:
            return
        await self.close()
        self._database_url = url
        self.engine = create_async_engine(url)
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)
        if url.startswith("sqlite"):
            async with self.engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
                await conn.run_sync(_ensure_sqlite_columns)
        else:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1 FROM alembic_version"))

    async def close(self) -> None:
        if self.engine is not None:
            await self.engine.dispose()
        self.engine = None
        self.sessions = None
        self._database_url = ""

    def _session_factory(self) -> async_sessionmaker:
        if self.sessions is None:
            raise RuntimeError("repository is not initialized")
        return self.sessions

    async def create_job(self, job_id: str, jd_raw: str, profile: dict, resumes: list[dict]) -> None:
        now = time.time()
        async with self._session_factory()() as session:
            session.add(JobRow(job_id=job_id, jd_raw=jd_raw, jd_profile_json=profile, status="QUEUED", total_resumes=len(resumes), done_resumes=0, created_at=now, updated_at=now, workflow_config_json={"version": "resume_agent_v1", "hybrid": True}))
            session.add_all([ResumeRow(resume_id=item["resume_id"], job_id=job_id, filename=item["filename"], source_format=Path(item["filename"]).suffix.lower().lstrip("."), file_sha256=item["sha"], raw_doc_json=None, index_status="PENDING", status="QUEUED", stage="upload", error_json=None, elapsed_ms=0, result_json=None) for item in resumes])
            await session.commit()

    async def update_job(self, job_id: str, **values: Any) -> None:
        async with self._session_factory()() as session:
            row = await session.get(JobRow, job_id)
            if row:
                for key, value in values.items():
                    setattr(row, key, value)
                row.updated_at = time.time()
                await session.commit()

    async def update_resume(self, resume_id: str, **values: Any) -> None:
        async with self._session_factory()() as session:
            row = await session.get(ResumeRow, resume_id)
            if row:
                for key, value in values.items():
                    setattr(row, key, value)
                await session.commit()

    async def get_job(self, job_id: str) -> dict | None:
        async with self._session_factory()() as session:
            job = await session.get(JobRow, job_id)
            if not job:
                return None
            resumes = (await session.execute(select(ResumeRow).where(ResumeRow.job_id == job_id))).scalars().all()
            return {"job_id": job.job_id, "status": job.status, "total_resumes": job.total_resumes, "done_resumes": job.done_resumes, "jd_profile": job.jd_profile_json, "batch_result": job.workflow_config_json.get("batch_result"), "resumes": [{"resume_id": row.resume_id, "filename": row.filename, "status": row.status, "stage": row.stage, "elapsed_ms": row.elapsed_ms, "error": row.error_json, "result": row.result_json} for row in resumes]}

    async def get_resume(self, resume_id: str) -> dict | None:
        async with self._session_factory()() as session:
            row = await session.get(ResumeRow, resume_id)
            return None if row is None else {"resume_id": row.resume_id, "job_id": row.job_id, "result": row.result_json}

    async def trace(self, span_id: str, trace_id: str, job_id: str, resume_id: str, name: str, status: str, start: float, duration: int, attrs: dict) -> None:
        async with self._session_factory()() as session:
            session.add(TraceRow(span_id=span_id, trace_id=trace_id, job_id=job_id, resume_id=resume_id, name=name, status=status, start_ts=start, end_ts=start + duration / 1000, duration_ms=duration, attrs_json=attrs))
            await session.commit()
        event = {"timestamp": start, "level": "ERROR" if status == "ERROR" else "INFO", "trace_id": trace_id, "job_id": job_id, "resume_id": resume_id, "span": name, "attempt": attrs.get("attempt", 0), "duration_ms": duration, "status": status, "error_code": attrs.get("error_code"), "model": attrs.get("model"), "prompt_version": attrs.get("prompt_version"), "input_tokens": attrs.get("input_tokens", 0), "output_tokens": attrs.get("output_tokens", 0), "cache_hit": attrs.get("cache_hit"), "schema_first_pass": attrs.get("schema_first_pass"), "evidence_exact_hit_rate": attrs.get("evidence_exact_hit_rate"), "quality_retry": attrs.get("quality_retry"), "embedding_cache_hit_rate": attrs.get("embedding_cache_hit_rate"), "flywheel_retrieved_count": attrs.get("flywheel_retrieved_count"), "flywheel_injected_count": attrs.get("flywheel_injected_count"), "flywheel_case_ids": attrs.get("flywheel_case_ids")}
        path = Path(settings().data_dir) / "traces.jsonl"
        async with self._trace_lock:
            await asyncio.to_thread(self._append_jsonl, path, event)

    @staticmethod
    def _append_jsonl(path: Path, event: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")

    async def traces(self, job_id: str) -> list[dict]:
        async with self._session_factory()() as session:
            rows = (await session.execute(select(TraceRow).where(TraceRow.job_id == job_id).order_by(TraceRow.start_ts))).scalars().all()
            return [{"trace_id": row.trace_id, "resume_id": row.resume_id, "span": row.name, "status": row.status, "duration_ms": row.duration_ms, "attrs": row.attrs_json} for row in rows]

    async def add_case(self, row: dict) -> None:
        async with self._session_factory()() as session:
            session.add(FlywheelRow(**row))
            await session.commit()

    @staticmethod
    def _case_to_dict(row: FlywheelRow, *, include_payload: bool = False) -> dict:
        preview = ""
        edit = row.human_edit_json or {}
        if isinstance(edit, dict):
            preview = str(edit.get("question") or edit.get("recommendation_reason") or "")[:160]
        data = {
            "case_id": row.case_id,
            "kind": row.kind,
            "jd_role": row.jd_role,
            "human_rating": row.human_rating,
            "human_edit": row.human_edit_json,
            "reusable": row.reusable,
            "source_resume_id": row.source_resume_id,
            "created_at": row.created_at,
            "reuse_count": row.reuse_count or 0,
            "last_reused_at": row.last_reused_at,
            "preview": preview,
        }
        if include_payload:
            data["payload"] = row.payload_json
        return data

    async def list_cases(
        self,
        *,
        jd_role: str | None = None,
        reusable: bool | None = None,
        kind: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        async with self._session_factory()() as session:
            stmt = select(FlywheelRow)
            if jd_role:
                stmt = stmt.where(FlywheelRow.jd_role == jd_role)
            if reusable is not None:
                stmt = stmt.where(FlywheelRow.reusable.is_(reusable))
            if kind:
                stmt = stmt.where(FlywheelRow.kind == kind)
            stmt = stmt.order_by(FlywheelRow.created_at.desc()).limit(min(max(limit, 1), 500))
            rows = (await session.execute(stmt)).scalars().all()
            return [self._case_to_dict(row) for row in rows]

    async def get_case(self, case_id: str) -> dict | None:
        async with self._session_factory()() as session:
            row = await session.get(FlywheelRow, case_id)
            if row is None:
                return None
            return self._case_to_dict(row, include_payload=True)

    async def update_case(self, case_id: str, **fields: Any) -> dict | None:
        async with self._session_factory()() as session:
            row = await session.get(FlywheelRow, case_id)
            if row is None:
                return None
            for key, value in fields.items():
                if value is not None and hasattr(row, key):
                    setattr(row, key, value)
            await session.commit()
            await session.refresh(row)
            return self._case_to_dict(row, include_payload=True)

    async def delete_case(self, case_id: str) -> bool:
        async with self._session_factory()() as session:
            row = await session.get(FlywheelRow, case_id)
            if row is None:
                return False
            await session.delete(row)
            await session.commit()
            return True

    async def reusable_question_cases(self, role: str, limit: int = 3) -> list[dict]:
        """返回可注入生成器的白名单字段，不泄露旧简历或旧证据。"""
        async with self._session_factory()() as session:
            rows = (await session.execute(
                select(FlywheelRow).where(
                    FlywheelRow.kind == "question",
                    FlywheelRow.jd_role == role,
                    FlywheelRow.human_rating >= 4,
                    FlywheelRow.reusable.is_(True),
                ).order_by(
                    FlywheelRow.human_rating.desc(),
                    func.coalesce(FlywheelRow.reuse_count, 0).asc(),
                    FlywheelRow.created_at.desc(),
                ).limit(min(max(limit, 1), 10))
            )).scalars().all()
            safe: list[dict] = []
            for row in rows:
                edit = row.human_edit_json if isinstance(row.human_edit_json, dict) else {}
                safe.append({
                    "case_id": row.case_id,
                    "question": edit.get("question"),
                    "category": edit.get("category"),
                    "focus_points": edit.get("focus_points") or [],
                    "difficulty": edit.get("difficulty"),
                    "scoring_rubric": edit.get("scoring_rubric") or [],
                    "expected_minutes": edit.get("expected_minutes"),
                })
            return safe

    async def mark_cases_reused(
        self, case_ids: list[str], reused_at: float | None = None,
    ) -> None:
        """在最终题集通过 Checker 后，原子登记本次案例注入。"""
        unique_ids = list(dict.fromkeys(case_ids))
        if not unique_ids:
            return
        async with self._session_factory()() as session:
            await session.execute(
                update(FlywheelRow).where(
                    FlywheelRow.case_id.in_(unique_ids),
                    FlywheelRow.kind == "question",
                    FlywheelRow.reusable.is_(True),
                ).values(
                    reuse_count=func.coalesce(FlywheelRow.reuse_count, 0) + 1,
                    last_reused_at=reused_at or time.time(),
                )
            )
            await session.commit()

    async def cache_get(self, key: str) -> list[float] | None:
        async with self._session_factory()() as session:
            row = await session.get(CacheRow, key)
            if row:
                row.hit_count += 1
                await session.commit()
                return json.loads(row.vec)
        return None

    async def cache_put(self, key: str, model: str, vec: list[float]) -> None:
        async with self._session_factory()() as session:
            session.add(CacheRow(cache_key=key, model=model, dim=len(vec), vec=json.dumps(vec).encode(), created_at=time.time(), hit_count=0))
            try:
                await session.commit()
            except IntegrityError:
                # Concurrent resumes may compute the same text before either cache insert commits.
                await session.rollback()

    async def save_raw_doc(self, resume_id: str, raw_doc: dict) -> None:
        await self.update_resume(resume_id, raw_doc_json=raw_doc)

    async def save_extraction(self, resume_id: str, profile: ResumeProfile, trace_id: str) -> None:
        meta = profile.extraction_meta
        async with self._session_factory()() as session:
            session.add(ExtractionRow(extraction_id=str(uuid.uuid4()), resume_id=resume_id, profile_json=profile.model_dump(mode="json"), prompt_id=meta.prompt_id, prompt_version=meta.prompt_version, model=meta.model, input_tokens=meta.input_tokens, output_tokens=meta.output_tokens, unmapped_text_ratio=meta.unmapped_text_ratio, revision_round=0, trace_id=trace_id, created_at=time.time()))
            await session.commit()

    async def save_match(self, resume_id: str, job_id: str, value: MatchResult, trace_id: str) -> None:
        payload = value.model_dump(mode="json")
        async with self._session_factory()() as session:
            session.add(MatchResultRow(match_id=str(uuid.uuid4()), resume_id=resume_id, job_id=job_id, score=value.score, recommend_interview=value.recommend_interview, dimension_json=payload["dimension_scores"], reasons_json=payload["reasons"], payload_json=payload, prompt_version=value.scoring_policy_version, revision_round=0, trace_id=trace_id))
            await session.commit()

    async def save_questions(self, resume_id: str, job_id: str, value: QuestionSet, trace_id: str) -> None:
        async with self._session_factory()() as session:
            session.add(QuestionSetRow(qset_id=str(uuid.uuid4()), resume_id=resume_id, job_id=job_id, questions_json=value.model_dump(mode="json"), question_count=len(value.questions), prompt_version="v1", revision_round=0, trace_id=trace_id))
            await session.commit()

    async def save_followups(self, resume_id: str, value: FollowUpSet, trace_id: str) -> None:
        async with self._session_factory()() as session:
            session.add(FollowUpSetRow(fset_id=str(uuid.uuid4()), resume_id=resume_id, followups_json=value.model_dump(mode="json"), followup_count=len(value.followups), prompt_version="v1", revision_round=0, trace_id=trace_id))
            await session.commit()

    async def save_checker(self, resume_id: str, value: CheckerReport, rule_ms: int = 0, llm_ms: int = 0) -> None:
        payload = value.model_dump(mode="json")
        async with self._session_factory()() as session:
            session.add(CheckerReportRow(report_id=str(uuid.uuid4()), resume_id=resume_id, round=value.round, status=value.status, issues_json=payload["issues"], revision_feedback_json=payload["revision_feedback"], should_retry=value.should_retry, rule_ms=rule_ms, llm_ms=llm_ms, created_at=time.time()))
            await session.commit()

    async def save_jd_chunks(self, job_id: str, values: list[dict]) -> None:
        async with self._session_factory()() as session:
            if self._database_url.startswith("sqlite"):
                session.add_all([JDChunkRow(**value) for value in values])
                await session.commit()
                return
        await self._upsert_vector_rows("jd_chunks", values)

    async def save_chunks(self, chunks: list, vectors: dict[str, list[float]]) -> bool:
        if self._database_url.startswith("sqlite"):
            async with self._session_factory()() as session:
                session.add_all([ResumeChunkRow(chunk_id=chunk.chunk_id, resume_id=chunk.resume_id, section=chunk.section, block_ids=chunk.block_ids, text=chunk.text, char_start=chunk.char_start, char_end=chunk.char_end, embedding=vectors[chunk.chunk_id], embedding_model=chunk.embedding_model, embedding_sha=chunk.embedding_sha, index_status="READY") for chunk in chunks])
                await session.commit()
            return True
        values = [{"chunk_id": chunk.chunk_id, "resume_id": chunk.resume_id, "section": chunk.section, "block_ids": chunk.block_ids, "text": chunk.text, "char_start": chunk.char_start, "char_end": chunk.char_end, "embedding": vectors[chunk.chunk_id], "embedding_model": chunk.embedding_model, "embedding_sha": chunk.embedding_sha, "index_status": "READY"} for chunk in chunks]
        try:
            await self._upsert_vector_rows("resume_chunks", values)
            return True
        except SQLAlchemyError:
            # §A④ keeps structured truth usable when pgvector indexing is temporarily unavailable.
            await self.update_resume(chunks[0].resume_id, index_status="STALE")
            return False

    async def _upsert_vector_rows(self, table: str, values: list[dict]) -> None:
        if self.engine is None:
            raise RuntimeError("repository is not initialized")
        async with self.engine.begin() as conn:
            for value in values:
                params = dict(value)
                params["embedding"] = "[" + ",".join(f"{item:.8f}" for item in value["embedding"]) + "]"
                if table == "resume_chunks":
                    params["block_ids"] = json.dumps(value["block_ids"])
                    statement = text("""INSERT INTO resume_chunks(chunk_id,resume_id,section,block_ids,text,char_start,char_end,embedding,embedding_model,embedding_sha,index_status) VALUES (:chunk_id,:resume_id,:section,CAST(:block_ids AS jsonb),:text,:char_start,:char_end,CAST(:embedding AS vector),:embedding_model,:embedding_sha,:index_status) ON CONFLICT (chunk_id) DO UPDATE SET embedding=EXCLUDED.embedding, embedding_sha=EXCLUDED.embedding_sha, index_status='READY'""")
                else:
                    statement = text("""INSERT INTO jd_chunks(chunk_id,job_id,requirement_id,text,embedding,embedding_model,embedding_sha) VALUES (:chunk_id,:job_id,:requirement_id,:text,CAST(:embedding AS vector),:embedding_model,:embedding_sha) ON CONFLICT (chunk_id) DO UPDATE SET embedding=EXCLUDED.embedding, embedding_sha=EXCLUDED.embedding_sha""")
                await conn.execute(statement, params)


repo = Repository()
