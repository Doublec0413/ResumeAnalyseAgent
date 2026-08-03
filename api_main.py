import asyncio
import hashlib
import re
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from resume_agent.config import settings
from resume_agent.generation.engine import parse_jd
from resume_agent.schemas import FollowUp, InterviewQuestion, MatchResult
from resume_agent.storage.repository import repo
from resume_agent.workflow import run_job

_tasks: set[asyncio.Task] = set()
MIME = {
    ".pdf": {"application/pdf", "application/octet-stream"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/octet-stream",
    },
}


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["question"]
    human_rating: int = Field(ge=1, le=5)
    human_edit: dict
    reusable: bool = False


class CaseUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    human_rating: int | None = Field(default=None, ge=1, le=5)
    reusable: bool | None = None
    human_edit: dict | None = None
    jd_role: str | None = Field(default=None, min_length=1, max_length=200)


def _validate_edit(kind: str, value: dict) -> dict:
    models: dict[str, type[BaseModel]] = {
        "question": InterviewQuestion, "match": MatchResult, "followup": FollowUp
    }
    model = models[kind]
    return model.model_validate(value).model_dump()


def _redact(value):
    if isinstance(value, dict):
        blocked = {"name", "phone", "email", "contact"}
        return {k: _redact(v) for k, v in value.items() if k.lower() not in blocked}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        value = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "[PHONE]", value)
        return re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", value)
    return value


def _validate_docx(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            total = sum(item.file_size for item in members)
            packed = sum(max(1, item.compress_size) for item in members)
            required = {"[Content_Types].xml", "word/document.xml"}
            if len(members) > 2000 or total > 50 * 1024 * 1024 or total / packed > 100:
                raise ValueError
            if not required.issubset(archive.namelist()):
                raise ValueError
    except (zipfile.BadZipFile, ValueError) as exc:
        raise HTTPException(400, "DOCX 结构无效或压缩比例异常") from exc


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings().validate_runtime()
    await repo.init()
    yield
    if _tasks:
        await asyncio.gather(*_tasks, return_exceptions=True)
    await repo.close()


app = FastAPI(title="AI Resume Agent MVP", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "schema_version": "1.0.0"}


@app.post("/jobs", status_code=202)
async def create_job(
    jd_text: str = Form(..., min_length=20), files: list[UploadFile] = File(...)
):
    if not files:
        raise HTTPException(400, "至少上传一份简历")
    job_id = str(uuid.uuid4())
    root = Path(settings().data_dir) / "uploads" / job_id
    root.mkdir(parents=True, mode=0o700)
    items = []
    limit = settings().max_upload_mb * 1024 * 1024
    for upload in files:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in MIME or upload.content_type not in MIME[suffix]:
            raise HTTPException(400, f"{upload.filename}: 仅支持 PDF/DOCX")
        data = await upload.read(limit + 1)
        if not data or len(data) > limit:
            raise HTTPException(413, f"{upload.filename}: 文件为空或超过限制")
        signature_ok = (suffix == ".pdf" and data.startswith(b"%PDF")) or (
            suffix == ".docx" and data.startswith(b"PK")
        )
        if not signature_ok:
            raise HTTPException(400, f"{upload.filename}: 文件签名不一致")
        resume_id = str(uuid.uuid4())
        path = root / f"{uuid.uuid4()}{suffix}"
        path.write_bytes(data)
        path.chmod(0o600)
        if suffix == ".docx":
            _validate_docx(path)
        items.append(
            {
                "resume_id": resume_id,
                "filename": Path(upload.filename or "resume").name,
                "sha": hashlib.sha256(data).hexdigest(),
                "path": str(path),
            }
        )
    jd = parse_jd(job_id, jd_text)
    await repo.create_job(job_id, jd_text, jd.model_dump(), items)
    task = asyncio.create_task(run_job(job_id, jd_text, items), name=f"job:{job_id}")
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return {"job_id": job_id, "status": "QUEUED"}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    value = await repo.get_job(job_id)
    if value is None:
        raise HTTPException(404, "任务不存在")
    return value


@app.get("/jobs/{job_id}/traces")
async def get_traces(job_id: str):
    if await repo.get_job(job_id) is None:
        raise HTTPException(404, "任务不存在")
    return {"items": await repo.traces(job_id)}


@app.get("/jobs/{job_id}/export")
async def export_job(job_id: str):
    value = await repo.get_job(job_id)
    if value is None:
        raise HTTPException(404, "任务不存在")
    if value["status"] not in {"DONE", "PARTIAL_FAILED", "FAILED"}:
        raise HTTPException(409, "任务尚未完成")
    headers = {"Content-Disposition": f"attachment; filename=assessment-{job_id}.json"}
    return JSONResponse(value.get("batch_result") or value, headers=headers)


@app.post("/resumes/{resume_id}/feedback", status_code=201)
async def save_feedback(resume_id: str, body: Feedback):
    row = await repo.get_resume(resume_id)
    if row is None or row["result"] is None:
        raise HTTPException(404, "简历结果不存在")
    try:
        edit = _validate_edit(body.kind, body.human_edit)
    except Exception as exc:
        raise HTTPException(422, f"人工修订不符合契约: {exc}") from exc
    job = await repo.get_job(row["job_id"])
    if job is None:
        raise HTTPException(404, "所属任务不存在")
    case_id = str(uuid.uuid4())
    await repo.add_case(
        {
            "case_id": case_id,
            "kind": body.kind,
            "jd_role": job["jd_profile"]["title"],
            "payload_json": _redact(row["result"]),
            "human_rating": body.human_rating,
            "human_edit_json": _redact(edit),
            "reusable": body.reusable,
            "source_resume_id": resume_id,
            "created_at": time.time(),
        }
    )
    return {"status": "saved", "case_id": case_id, "reusable": body.reusable}


@app.get("/cases")
async def list_cases(
    limit: int = 100,
):
    # 案例库只承载面试题；历史遗留的其他类型不对外展示。
    items = await repo.list_cases(kind="question", limit=limit)
    return {"items": items, "total": len(items)}


@app.get("/cases/{case_id}")
async def get_case(case_id: str):
    row = await repo.get_case(case_id)
    if row is None:
        raise HTTPException(404, "案例不存在")
    return row


@app.patch("/cases/{case_id}")
async def update_case(case_id: str, body: CaseUpdate):
    current = await repo.get_case(case_id)
    if current is None:
        raise HTTPException(404, "案例不存在")
    fields: dict = {}
    if body.human_rating is not None:
        fields["human_rating"] = body.human_rating
    if body.reusable is not None:
        fields["reusable"] = body.reusable
    if body.jd_role is not None:
        fields["jd_role"] = body.jd_role.strip()
    if body.human_edit is not None:
        try:
            edit = _validate_edit(current["kind"], body.human_edit)
        except Exception as exc:
            raise HTTPException(422, f"人工修订不符合契约: {exc}") from exc
        fields["human_edit_json"] = _redact(edit)
    if not fields:
        raise HTTPException(400, "没有可更新字段")
    updated = await repo.update_case(case_id, **fields)
    return updated


@app.delete("/cases/{case_id}")
async def delete_case(case_id: str):
    ok = await repo.delete_case(case_id)
    if not ok:
        raise HTTPException(404, "案例不存在")
    return {"status": "deleted", "case_id": case_id}
