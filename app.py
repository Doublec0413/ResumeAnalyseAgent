import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

import httpx
import streamlit as st

API = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MIN_JD_LENGTH = 20
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
RECENT_JD_PATH = Path(__file__).resolve().parent / "data" / "recent_jds.json"
MAX_RECENT_JDS = 15

JOB_STATUS = {
    "QUEUED": "排队中",
    "RUNNING": "分析中",
    "DONE": "已完成",
    "PARTIAL_FAILED": "部分成功",
    "FAILED": "失败",
    "DONE_WITH_WARNING": "完成（有警告）",
}
RESUME_STATUS = {
    "QUEUED": "等待处理",
    "RUNNING": "处理中",
    "DONE": "成功",
    "DONE_WITH_WARNING": "成功（有警告）",
    "FAILED": "失败",
}
STAGE_LABEL = {
    "upload": "已上传",
    "parse": "解析简历",
    "extract": "提取信息",
    "chunk_embed": "切片向量化",
    "retrieve": "检索证据",
    "score": "匹配打分",
    "retrieve_cases": "召回高质量案例",
    "generate": "生成面试题",
    "checker_round_0": "质量检查第1轮",
    "checker_round_1": "质量检查第2轮",
    "checker_round_2": "质量检查第3轮",
    "revise_round_0": "按检查意见修订",
    "revise_round_1": "二次修订",
    "register_case_reuse": "登记案例复用",
    "done": "全部完成",
    "job_setup": "任务准备",
    "checker": "质量检查",
    "internal": "内部处理",
}
VERDICT_LABEL = {
    "strong": "强匹配",
    "partial": "部分匹配",
    "weak": "弱匹配",
    "none": "未体现",
}
VERDICT_TONE = {
    "strong": "tone-strong",
    "partial": "tone-partial",
    "weak": "tone-weak",
    "none": "tone-none",
}
CATEGORY_LABEL = {
    "resume_deep_dive": "深挖简历经历",
    "jd_core": "岗位核心能力",
    "system_design": "系统设计",
    "gap_validation": "缺口核验",
}
DIFFICULTY_LABEL = {"easy": "简单", "medium": "中等", "hard": "较难"}
AMBIGUITY_LABEL = {
    "ambiguous": "表述含糊",
    "unverifiable": "难以核验",
    "exaggeration_risk": "可能夸大",
}
CHECK_LABEL = {
    "schema": "结构完整性",
    "field_completeness": "字段完整",
    "grounding": "原文可定位",
    "score_consistency": "分数一致性",
    "question_quality": "题目质量",
    "semantic_judge": "语义审查",
}
DIMENSION_LABEL = {
    "hard_skills": "硬技能",
    "experience": "工作经验",
    "project_impact": "项目影响力",
    "role_domain": "岗位匹配",
    "education": "学历",
    "bonus": "加分项",
}
KIND_LABEL = {
    "question": "面试题",
    "match": "匹配结论",
    "followup": "风险追问",
}

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,500;8..60,700&display=swap');

:root {
  --ink: #132033;
  --ink-soft: #3d4f63;
  --muted: #6b7c8f;
  --line: rgba(19, 32, 51, 0.10);
  --panel: rgba(255, 255, 255, 0.72);
  --panel-solid: #f7fafc;
  --accent: #0f8f7b;
  --accent-deep: #0a6b5c;
  --accent-soft: rgba(15, 143, 123, 0.12);
  --warn: #b7791f;
  --danger: #c53030;
  --good: #0f8f7b;
  --radius: 18px;
  --shadow: 0 18px 50px rgba(19, 32, 51, 0.08);
}

html, body {
  font-family: "Outfit", "PingFang SC", "Hiragino Sans GB", sans-serif;
  color: var(--ink);
}

.stApp {
  background:
    radial-gradient(1200px 520px at 8% -10%, rgba(15, 143, 123, 0.16), transparent 55%),
    radial-gradient(900px 480px at 92% 0%, rgba(47, 111, 176, 0.14), transparent 50%),
    linear-gradient(180deg, #eef4f7 0%, #f8fbfc 42%, #f3f6f8 100%);
}

.stApp::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  opacity: 0.35;
  background-image:
    linear-gradient(rgba(19, 32, 51, 0.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(19, 32, 51, 0.035) 1px, transparent 1px);
  background-size: 28px 28px;
  mask-image: radial-gradient(ellipse at center, black 30%, transparent 78%);
}

#MainMenu, footer, header { visibility: hidden; }
.block-container {
  padding-top: 1.4rem !important;
  padding-bottom: 3rem !important;
  max-width: 1120px;
}

h1, h2, h3, h4, .brand-name {
  font-family: "Source Serif 4", "Songti SC", serif !important;
  letter-spacing: -0.02em;
  color: var(--ink) !important;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
.stCaption, label, .stTextInput, .stTextArea {
  color: var(--ink-soft);
}

.hero {
  position: relative;
  margin: 0 0 1.6rem;
  padding: 1.7rem 1.8rem 1.5rem;
  border: 1px solid var(--line);
  border-radius: 28px;
  background:
    linear-gradient(135deg, rgba(255,255,255,0.88), rgba(247,250,252,0.78)),
    linear-gradient(120deg, rgba(15,143,123,0.08), transparent 45%);
  box-shadow: var(--shadow);
  overflow: hidden;
  animation: rise 0.55s ease-out both;
}

.hero::after {
  content: "";
  position: absolute;
  right: -40px;
  top: -50px;
  width: 220px;
  height: 220px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(15,143,123,0.18), transparent 70%);
  animation: drift 8s ease-in-out infinite alternate;
}

.brand-kicker {
  display: inline-block;
  margin-bottom: 0.55rem;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--accent-deep);
}

.brand-name {
  margin: 0;
  font-size: clamp(2rem, 4vw, 2.7rem);
  line-height: 1.08;
  font-weight: 700;
}

.brand-desc {
  margin: 0.7rem 0 0;
  max-width: 46rem;
  font-size: 1.02rem;
  line-height: 1.55;
  color: var(--ink-soft);
}

.step-rail {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.75rem;
  margin: 0 0 1.25rem;
  animation: rise 0.65s ease-out both;
}

.step-chip {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  padding: 0.85rem 1rem;
  border: 1px solid var(--line);
  border-radius: 16px;
  background: var(--panel);
  backdrop-filter: blur(8px);
}

.step-num {
  width: 1.7rem;
  height: 1.7rem;
  border-radius: 999px;
  display: grid;
  place-items: center;
  font-size: 0.82rem;
  font-weight: 700;
  color: white;
  background: var(--accent);
  flex-shrink: 0;
}

.step-chip span {
  font-size: 0.92rem;
  font-weight: 600;
  color: var(--ink);
}

.panel {
  margin: 0 0 1rem;
  padding: 1.15rem 1.2rem 1.05rem;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: var(--panel);
  backdrop-filter: blur(10px);
  box-shadow: 0 10px 30px rgba(19, 32, 51, 0.04);
  animation: rise 0.7s ease-out both;
}

.panel-title {
  margin: 0 0 0.25rem;
  font-size: 1.15rem;
  font-weight: 700;
  font-family: "Source Serif 4", serif;
  color: var(--ink);
}

.panel-sub {
  margin: 0 0 0.85rem;
  color: var(--muted);
  font-size: 0.92rem;
}

.score-hero {
  display: grid;
  grid-template-columns: 180px 1fr;
  gap: 1rem;
  align-items: stretch;
  margin: 0 0 1rem;
}

.score-ring {
  display: grid;
  place-items: center;
  padding: 1.1rem;
  border-radius: 22px;
  border: 1px solid var(--line);
  background:
    radial-gradient(circle at 30% 20%, rgba(15,143,123,0.16), transparent 55%),
    var(--panel-solid);
}

.score-value {
  font-family: "Source Serif 4", serif;
  font-size: 3.2rem;
  font-weight: 700;
  line-height: 1;
  color: var(--ink);
}

.score-label {
  margin-top: 0.35rem;
  font-size: 0.85rem;
  color: var(--muted);
}

.score-meta {
  display: grid;
  gap: 0.75rem;
}

.meta-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0.75rem;
}

.meta-card {
  padding: 0.95rem 1rem;
  border-radius: 16px;
  border: 1px solid var(--line);
  background: rgba(255,255,255,0.7);
}

.meta-card .k {
  font-size: 0.78rem;
  color: var(--muted);
  margin-bottom: 0.25rem;
}

.meta-card .v {
  font-size: 1.15rem;
  font-weight: 700;
  color: var(--ink);
}

.badge {
  display: inline-flex;
  align-items: center;
  padding: 0.18rem 0.55rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  border: 1px solid transparent;
}

.tone-strong { background: rgba(15,143,123,0.12); color: #0a6b5c; border-color: rgba(15,143,123,0.22); }
.tone-partial { background: rgba(183,121,31,0.12); color: #8a5a12; border-color: rgba(183,121,31,0.25); }
.tone-weak { background: rgba(197,48,48,0.10); color: #9b2c2c; border-color: rgba(197,48,48,0.18); }
.tone-none { background: rgba(107,124,143,0.14); color: #4a5a6b; border-color: rgba(107,124,143,0.22); }
.tone-pass { background: rgba(15,143,123,0.12); color: #0a6b5c; }
.tone-warn { background: rgba(183,121,31,0.14); color: #8a5a12; }
.tone-fail { background: rgba(197,48,48,0.12); color: #9b2c2c; }

.dim-list { display: grid; gap: 0.55rem; margin: 0.4rem 0 0.8rem; }
.dim-row {
  display: grid;
  grid-template-columns: 96px 1fr 52px;
  gap: 0.65rem;
  align-items: center;
}
.dim-name { font-size: 0.88rem; color: var(--ink-soft); font-weight: 600; }
.dim-track {
  height: 8px;
  border-radius: 999px;
  background: rgba(19,32,51,0.08);
  overflow: hidden;
}
.dim-fill {
  height: 100%;
  border-radius: inherit;
  background: linear-gradient(90deg, #0f8f7b, #2f6fb0);
  animation: fill-in 0.8s ease-out both;
}
.dim-score { font-size: 0.85rem; font-weight: 700; color: var(--ink); text-align: right; }

.reason-card, .q-card, .follow-card {
  margin: 0 0 0.7rem;
  padding: 0.9rem 1rem;
  border: 1px solid var(--line);
  border-radius: 14px;
  background: rgba(255,255,255,0.66);
}

.quote {
  margin: 0.55rem 0 0;
  padding: 0.7rem 0.85rem;
  border-left: 3px solid var(--accent);
  border-radius: 0 10px 10px 0;
  background: rgba(15,143,123,0.06);
  color: var(--ink-soft);
  font-size: 0.9rem;
  line-height: 1.5;
  white-space: pre-wrap;
}
.kw-hit {
  background: rgba(15, 143, 123, 0.22);
  color: var(--ink);
  padding: 0 0.18em;
  border-radius: 3px;
  font-weight: 600;
}
/* expander 标题只原生支持有限 Markdown；用行内代码承载题干引文并改成高亮样式。 */
[data-testid="stExpander"] summary code {
  background: linear-gradient(135deg, rgba(15, 143, 123, 0.14), rgba(47, 111, 176, 0.09));
  color: var(--accent-deep);
  border: 1px solid rgba(15, 143, 123, 0.20);
  border-radius: 5px;
  padding: 0.06em 0.3em;
  box-shadow: inset 0 -1px 0 rgba(15, 143, 123, 0.12);
  font-family: inherit;
  font-size: inherit;
  font-weight: 600;
  white-space: normal;
}

.table-wrap {
  overflow-x: auto;
  border: 1px solid var(--line);
  border-radius: 14px;
  background: rgba(255,255,255,0.7);
}
.table-wrap table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9rem;
}
.table-wrap th {
  text-align: left;
  padding: 0.7rem 0.85rem;
  background: rgba(19,32,51,0.04);
  color: var(--muted);
  font-weight: 600;
  border-bottom: 1px solid var(--line);
}
.table-wrap td {
  padding: 0.7rem 0.85rem;
  border-bottom: 1px solid rgba(19,32,51,0.06);
  color: var(--ink-soft);
  vertical-align: top;
}
.table-wrap tr:last-child td { border-bottom: none; }

.case-table {
  margin: 0.45rem 0 1.25rem;
  overflow: hidden;
  border: 1px solid rgba(19, 32, 51, 0.09);
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.76);
  box-shadow: 0 12px 34px rgba(19, 32, 51, 0.06);
}
.case-table-head, .case-table-row {
  display: grid;
  grid-template-columns: minmax(150px, 190px) 72px 72px minmax(0, 1fr);
  column-gap: 1.15rem;
  align-items: start;
}
.case-table-head {
  padding: 0.72rem 1.05rem;
  background: linear-gradient(90deg, rgba(15, 143, 123, 0.09), rgba(47, 111, 176, 0.05));
  color: var(--muted);
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.04em;
}
.case-table-row {
  position: relative;
  padding: 1rem 1.05rem;
  border-top: 1px solid rgba(19, 32, 51, 0.065);
  transition: background 0.16s ease, box-shadow 0.16s ease;
}
.case-table-row:hover {
  z-index: 1;
  background: rgba(15, 143, 123, 0.045);
  box-shadow: inset 3px 0 0 rgba(15, 143, 123, 0.45);
}
.case-role {
  display: inline-flex;
  width: fit-content;
  max-width: 100%;
  padding: 0.3rem 0.58rem;
  border-radius: 8px;
  background: rgba(47, 111, 176, 0.09);
  color: #285d91;
  font-size: 0.82rem;
  font-weight: 650;
  line-height: 1.45;
}
.case-rating {
  display: inline-flex;
  align-items: baseline;
  justify-content: center;
  gap: 0.08rem;
  width: 52px;
  padding: 0.25rem 0;
  border: 1px solid rgba(15, 143, 123, 0.18);
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent-deep);
  font-size: 0.95rem;
  font-weight: 750;
}
.case-rating small {
  color: var(--muted);
  font-size: 0.68rem;
  font-weight: 600;
}
.case-rating.rating-low {
  border-color: rgba(197, 48, 48, 0.16);
  background: rgba(197, 48, 48, 0.08);
  color: #9b2c2c;
}
.case-question {
  min-width: 0;
  color: var(--ink-soft);
  font-size: 0.91rem;
  line-height: 1.72;
  overflow-wrap: anywhere;
}

.section-head {
  margin: 1.1rem 0 0.55rem;
  font-size: 1.2rem;
  font-weight: 700;
  font-family: "Source Serif 4", serif;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.35rem 0.75rem;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent-deep);
  font-weight: 700;
  font-size: 0.9rem;
}

div[data-testid="stTabs"] [role="tablist"] {
  gap: 0.35rem;
  border-bottom: 1px solid var(--line);
  padding-bottom: 0.35rem;
}
div[data-testid="stTabs"] button[role="tab"] {
  border-radius: 999px !important;
  padding: 0.4rem 0.9rem !important;
  color: var(--ink-soft) !important;
  background: transparent !important;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
  background: var(--accent-soft) !important;
  color: var(--accent-deep) !important;
  font-weight: 700 !important;
}

.stButton > button,
div[data-testid="stDownloadButton"] > button {
  border-radius: 12px !important;
  font-weight: 600 !important;
  border: 1px solid transparent !important;
  transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
button[kind="primary"],
button[data-testid="baseButton-primary"],
button[kind="primary"] *,
button[data-testid="baseButton-primary"] *,
div[data-testid="stDownloadButton"] button,
div[data-testid="stDownloadButton"] button * {
  color: #ffffff !important;
  -webkit-text-fill-color: #ffffff !important;
}
button[kind="primary"],
button[data-testid="baseButton-primary"],
div[data-testid="stDownloadButton"] button {
  background: linear-gradient(135deg, var(--accent), #2f6fb0) !important;
  box-shadow: 0 10px 24px rgba(15, 143, 123, 0.28) !important;
}
.stButton > button:hover,
div[data-testid="stDownloadButton"] button:hover {
  transform: translateY(-1px);
}

div[data-testid="stFileUploader"] section,
.stTextArea textarea {
  border-radius: 14px !important;
  border-color: rgba(19,32,51,0.12) !important;
  background: rgba(255,255,255,0.85) !important;
}
div[data-testid="stFileUploaderDropzone"] {
  min-height: 96px !important;
}
section[data-testid="stFileUploader"] {
  overflow: visible !important;
}

div[data-testid="stAlert"] {
  border-radius: 14px !important;
}

.result-download-spacer {
  height: 0.75rem;
}

@keyframes rise {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes drift {
  from { transform: translate(0, 0); }
  to { transform: translate(-18px, 12px); }
}
@keyframes fill-in {
  from { width: 0 !important; }
}

@media (max-width: 800px) {
  .step-rail { grid-template-columns: 1fr; }
  .score-hero, .meta-row, .dim-row { grid-template-columns: 1fr; }
  .dim-score { text-align: left; }
  .case-table-head { display: none; }
  .case-table-row {
    grid-template-columns: 1fr auto;
    gap: 0.65rem 0.8rem;
    padding: 0.9rem;
  }
  .case-question {
    grid-column: 1 / -1;
    padding-top: 0.15rem;
  }
}
</style>
"""


def jd_title_from_text(text: str) -> str:
    for line in text.splitlines():
        cleaned = line.strip(" -•\t")
        if len(cleaned) > 2:
            return cleaned[:60]
    return "未命名岗位"


def _jd_fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def load_recent_jds() -> list[dict]:
    if not RECENT_JD_PATH.exists():
        return []
    try:
        payload = json.loads(RECENT_JD_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return []
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []
    cleaned: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or len(text.strip()) < MIN_JD_LENGTH:
            continue
        cleaned.append(
            {
                "id": str(item.get("id") or uuid.uuid4()),
                "title": str(item.get("title") or jd_title_from_text(text)),
                "text": text,
                "fingerprint": str(item.get("fingerprint") or _jd_fingerprint(text)),
                "used_at": float(item.get("used_at") or 0),
            }
        )
    cleaned.sort(key=lambda item: item["used_at"], reverse=True)
    return cleaned[:MAX_RECENT_JDS]


def _write_recent_jds(items: list[dict]) -> None:
    RECENT_JD_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECENT_JD_PATH.write_text(
        json.dumps({"items": items[:MAX_RECENT_JDS]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_recent_jd(text: str) -> None:
    stripped = text.strip()
    if len(stripped) < MIN_JD_LENGTH:
        return
    fingerprint = _jd_fingerprint(stripped)
    items = [
        item for item in load_recent_jds() if item.get("fingerprint") != fingerprint
    ]
    items.insert(
        0,
        {
            "id": str(uuid.uuid4()),
            "title": jd_title_from_text(stripped),
            "text": stripped,
            "fingerprint": fingerprint,
            "used_at": time.time(),
        },
    )
    _write_recent_jds(items)


def delete_recent_jd(jd_id: str) -> None:
    items = [item for item in load_recent_jds() if item["id"] != jd_id]
    _write_recent_jds(items)


def label(mapping: dict, key: str | None, default: str | None = None) -> str:
    if key is None:
        return default or "-"
    return mapping.get(key, default or key)


def esc(value: object) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def highlight_terms(text: str, terms: list[str]) -> str:
    """在证据原文中高亮命中词；先定位再转义，避免 HTML 注入。"""
    if not text:
        return ""
    cleaned = [term for term in terms if isinstance(term, str) and term.strip()]
    if not cleaned:
        return esc(text)
    ordered = sorted(set(cleaned), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(term) for term in ordered), re.IGNORECASE)
    parts: list[str] = []
    cursor = 0
    for match in pattern.finditer(text):
        parts.append(esc(text[cursor:match.start()]))
        parts.append(f'<mark class="kw-hit">{esc(match.group(0))}</mark>')
        cursor = match.end()
    parts.append(esc(text[cursor:]))
    return "".join(parts)


_QUESTION_QUOTE_PATTERN = re.compile(r"‘([^’\n]+)’|“([^”\n]+)”|'([^'\n]+)'")


def highlight_question_quotes(text: object) -> str:
    """把面试题中成对引号内的引文转成 expander 支持的行内高亮。"""
    value = str(text or "")

    def escape_markdown(part: str) -> str:
        # expander 标题会解析 Markdown；转义普通文本中的控制字符。
        return re.sub(r"([\\`*_[\]])", r"\\\1", part)

    def inline_code(part: str) -> str:
        # 选择比引文内最长反引号序列更长的分隔符，避免截断高亮范围。
        runs = [len(item) for item in re.findall(r"`+", part)]
        fence = "`" * (max(runs, default=0) + 1)
        return f"{fence}{part}{fence}"

    rendered: list[str] = []
    cursor = 0
    for match in _QUESTION_QUOTE_PATTERN.finditer(value):
        rendered.append(escape_markdown(value[cursor:match.start()]))
        quoted = next(group for group in match.groups() if group is not None)
        opener, closer = match.group(0)[0], match.group(0)[-1]
        rendered.append(f"{opener}{inline_code(quoted)}{closer}")
        cursor = match.end()
    rendered.append(escape_markdown(value[cursor:]))
    return "".join(rendered)


def show_table(rows: list[dict]) -> None:
    """用 HTML 表格代替 st.dataframe，避免部分环境下 pyarrow 段错误。"""
    if not rows:
        st.caption("暂无数据")
        return
    headers = list(rows[0].keys())
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = []
    for row in rows:
        cells = "".join(
            f"<td>{esc(str(row.get(header, '')).replace(chr(10), ' '))}</td>"
            for header in headers
        )
        body.append(f"<tr>{cells}</tr>")
    st.markdown(
        f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def show_case_table(cases: list[dict]) -> None:
    """以适合长题干的四列布局展示案例与复用次数。"""
    rows: list[str] = []
    for item in cases:
        rating = item.get("human_rating", "-")
        try:
            low_rating = int(rating) < 4
        except (TypeError, ValueError):
            low_rating = False
        question = (
            (item.get("human_edit") or {}).get("question")
            or item.get("preview")
            or "-"
        )
        rows.append(
            '<div class="case-table-row">'
            f'<div><span class="case-role">{esc(item.get("jd_role") or "-")}</span></div>'
            f'<div><span class="case-rating{" rating-low" if low_rating else ""}">'
            f'{esc(rating)}<small>/5</small></span></div>'
            f'<div>{esc(item.get("reuse_count") or 0)} 次</div>'
            f'<div class="case-question">{esc(str(question).replace(chr(10), " "))}</div>'
            '</div>'
        )
    st.markdown(
        '<div class="case-table">'
        '<div class="case-table-head"><div>岗位</div><div>评分</div><div>复用</div><div>题目</div></div>'
        + "".join(rows)
        + '</div>',
        unsafe_allow_html=True,
    )


def api_error_message(response: httpx.Response) -> str:
    if response.status_code == 422:
        return "职位描述至少需要 20 个字符，请补充完整后重试。"
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str) and detail:
        return detail
    return f"API 请求失败（HTTP {response.status_code}）"


def fetch_job(job_id: str) -> dict:
    response = httpx.get(f"{API}/jobs/{job_id}", timeout=10)
    response.raise_for_status()
    return response.json()


def format_elapsed(ms: object) -> str:
    try:
        value = max(0, int(ms or 0))
    except (TypeError, ValueError):
        value = 0
    if value < 1000:
        return f"{value} ms"
    return f"{value / 1000:.1f} s"


def render_progress(job: dict) -> None:
    status = job.get("status", "")
    st.markdown(
        f'<div class="panel-title">当前进度</div>'
        f'<div style="margin:0.55rem 0 0.9rem"><span class="status-pill">'
        f'{esc(label(JOB_STATUS, status))}</span></div>',
        unsafe_allow_html=True,
    )
    rows = []
    for row in job.get("resumes", []):
        rows.append(
            {
                "简历文件": row.get("filename", "-"),
                "处理结果": label(RESUME_STATUS, row.get("status")),
                "当前步骤": label(STAGE_LABEL, row.get("stage")),
                "已耗时": format_elapsed(row.get("elapsed_ms", 0)),
            }
        )
    if rows:
        show_table(rows)


def render_overview(result: dict) -> None:
    match = result["match_result"]
    profile = result.get("resume_profile", {})
    basic = profile.get("basic") or {}
    score = int(match.get("score") or 0)
    recommend = bool(match.get("recommend_interview"))
    education = basic.get("highest_education") or "未提及"
    reason = match.get("recommendation_reason") or "已按评分策略给出建议。"

    st.markdown(
        f"""
<div class="score-hero">
  <div class="score-ring">
    <div class="score-value">{score}</div>
    <div class="score-label">匹配分 / 100</div>
  </div>
  <div class="score-meta">
    <div class="meta-row">
      <div class="meta-card">
        <div class="k">面试建议</div>
        <div class="v">{'建议推进' if recommend else '暂不建议'}</div>
      </div>
      <div class="meta-card">
        <div class="k">候选人学历</div>
        <div class="v">{esc(education)}</div>
      </div>
    </div>
    <div class="meta-card">
      <div class="k">结论说明</div>
      <div style="color:var(--ink-soft);line-height:1.5;margin-top:0.2rem">{esc(reason)}</div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-head">各维度得分</div>', unsafe_allow_html=True)
    dim_html = ['<div class="dim-list">']
    for item in match.get("dimension_scores", []):
        earned = float(item.get("earned") or 0)
        maximum = float(item.get("max") or 0) or 1
        pct = max(0, min(100, round(earned / maximum * 100)))
        dim_html.append(
            f'<div class="dim-row">'
            f'<div class="dim-name">{esc(label(DIMENSION_LABEL, item.get("dimension")))}</div>'
            f'<div class="dim-track"><div class="dim-fill" style="width:{pct}%"></div></div>'
            f'<div class="dim-score">{esc(f"{int(earned)}/{int(maximum)}")}</div>'
            f"</div>"
        )
    dim_html.append("</div>")
    st.markdown("".join(dim_html), unsafe_allow_html=True)

    missing = match.get("missing_requirements") or []
    if missing:
        st.warning("简历中较弱/缺失的要求：\n- " + "\n- ".join(missing))

    st.markdown(
        '<div class="section-head">匹配理由与原文证据</div>',
        unsafe_allow_html=True,
    )
    for reason_item in match.get("reasons", []):
        verdict = reason_item.get("verdict")
        tone = VERDICT_TONE.get(verdict, "tone-none")
        evidence = reason_item.get("evidence") or {}
        quote = evidence.get("quote")
        hit_terms = [str(x) for x in (reason_item.get("hit_terms") or []) if x]
        # 只高亮当前证据原文里真正出现的命中词；没有就不标。
        quote_hits = [
            term for term in hit_terms if quote and term.lower() in quote.lower()
        ]
        body = (
            f'<div class="quote">{highlight_terms(quote, quote_hits)}</div>'
            if quote
            else '<p class="panel-sub" style="margin:0.5rem 0 0">没有找到可引用原文。</p>'
        )
        st.markdown(
            f'<div class="reason-card">'
            f'<span class="badge {tone}">{esc(label(VERDICT_LABEL, verdict))}</span>'
            f'<div style="margin-top:0.45rem;font-weight:600;color:var(--ink)">'
            f'{esc(reason_item.get("reason", ""))}</div>{body}</div>',
            unsafe_allow_html=True,
        )


def render_questions(result: dict) -> None:
    st.markdown(
        '<div class="section-head">面试题</div>',
        unsafe_allow_html=True,
    )
    for question in result.get("question_set", {}).get("questions", []):
        title = (
            f"{question.get('id', '')}｜"
            f"{label(CATEGORY_LABEL, question.get('category'))}｜"
            f"{label(DIFFICULTY_LABEL, question.get('difficulty'))}｜"
            f"{highlight_question_quotes(question.get('question', ''))}"
        )
        with st.expander(title):
            st.markdown(
                "**考察点：** "
                + "、".join(question.get("focus_points") or [])
            )
            st.markdown("**评分标准：**")
            for level in question.get("scoring_rubric") or []:
                st.write(f"- {level.get('score')} 分：{level.get('criteria')}")
            source = question.get("source") or {}
            if source.get("quote"):
                st.markdown(
                    f'<div class="quote">{esc(source["quote"])}</div>',
                    unsafe_allow_html=True,
                )

    st.markdown(
        '<div class="section-head">追问题</div>'
        '<p class="panel-sub">用于核实个人贡献、指标口径、时间范围等风险点。</p>',
        unsafe_allow_html=True,
    )
    for followup in result.get("followup_set", {}).get("followups", []):
        kind = label(AMBIGUITY_LABEL, followup.get("ambiguity_type"))
        evidence = (followup.get("evidence") or {}).get("quote")
        flags = followup.get("red_flags") or []
        quote_html = (
            f'<div class="quote">{esc(evidence)}</div>' if evidence else ""
        )
        flag_html = (
            f'<p class="panel-sub" style="margin:0.45rem 0 0">红旗信号：'
            f'{esc("；".join(flags))}</p>'
            if flags
            else ""
        )
        st.markdown(
            f'<div class="follow-card">'
            f'<span class="badge tone-warn">{esc(kind)}</span>'
            f'<div style="margin-top:0.45rem;font-weight:600">'
            f'{esc(followup.get("question", ""))}</div>'
            f"{quote_html}{flag_html}</div>",
            unsafe_allow_html=True,
        )


def render_checker(result: dict) -> None:
    report = result.get("checker_report") or {}
    status = report.get("status", "-")
    st.markdown('<div class="section-head">质量检查结果</div>', unsafe_allow_html=True)
    if status == "PASS":
        st.success("检查通过：结构、原文归因和题目质量均达标。")
    elif status == "WARNING":
        st.warning("检查通过但有警告：结果可用，建议人工再看一眼。")
    else:
        st.error("检查未通过：系统已尝试自动修订，仍存在问题。")

    checks = report.get("checks") or {}
    if checks:
        st.markdown("**分项检查：**")
        show_table(
            [
                {
                    "检查项": label(CHECK_LABEL, key),
                    "结果": value,
                }
                for key, value in checks.items()
            ]
        )

    issues = report.get("issues") or []
    if issues:
        st.markdown("**发现的问题：**")
        for issue in issues:
            st.write(
                f"- [{issue.get('severity', '-')}] "
                f"{issue.get('type', '-')}: {issue.get('suggestion', '')}"
            )
    else:
        st.caption("本轮没有需要修复的问题。")

    history = result.get("reflection_history") or []
    if history:
        st.markdown("**自动修订过程：**")
        show_table(
            [
                {
                    "轮次": item.get("round", 0) + 1,
                    "结果": item.get("status", "-"),
                    "解决问题数": len(item.get("resolved_issue_ids") or []),
                    "修改路径": "、".join(item.get("changed_paths") or []) or "无",
                }
                for item in history
            ]
        )


def render_trace(job_id: str) -> None:
    st.markdown(
        '<div class="section-head">处理时间线</div>'
        '<p class="panel-sub">方便排查卡在哪一步；普通使用可忽略。</p>',
        unsafe_allow_html=True,
    )
    try:
        traces = httpx.get(f"{API}/jobs/{job_id}/traces", timeout=10).json()
        items = traces.get("items") or []
        if not items:
            st.caption("暂无时间线数据。")
            return
        show_table(
            [
                {
                    "步骤": label(STAGE_LABEL, item.get("span"), item.get("span")),
                    "状态": item.get("status", "-"),
                    "耗时(ms)": item.get("duration_ms", 0),
                }
                for item in items
            ]
        )
    except Exception as exc:
        st.error(f"读取时间线失败：{exc}")


def render_feedback(result: dict, resume_id: str) -> None:
    st.markdown(
        '<div class="section-head">人工修订面试题</div>'
        '<p class="panel-sub">选择任意题目，修改后可评分并放入案例库，供后续同类岗位复用。'
        "保存后可在顶部「案例库」中查看与再编辑。</p>",
        unsafe_allow_html=True,
    )
    questions = result.get("question_set", {}).get("questions") or []
    if not questions:
        st.caption("没有可修订的题目。")
        return

    def question_label(index: int) -> str:
        question = str(questions[index].get("question", "")).strip()
        summary = question if len(question) <= 48 else f"{question[:48]}…"
        return f"第 {index + 1} 题｜{summary or '未命名题目'}"

    selected_index = st.selectbox(
        "选择要反馈的题目",
        options=range(len(questions)),
        format_func=question_label,
        key=f"feedback_question_index_{resume_id}",
    )
    base = questions[selected_index]
    question_id = str(base.get("id") or selected_index)
    widget_key = f"{resume_id}_{selected_index}_{question_id}"

    st.caption(f"题目编号：{base.get('id') or f'q{selected_index + 1:02d}'}")
    edited_question = st.text_area(
        "修改题干",
        str(base.get("question", "")),
        height=100,
        key=f"feedback_question_edit_{widget_key}",
    )
    rating = st.slider(
        "你对这道题的质量评分",
        1,
        5,
        5,
        key=f"feedback_rating_{widget_key}",
    )
    reusable = st.checkbox(
        "值得作为高质量案例复用",
        True,
        key=f"feedback_reusable_{widget_key}",
    )
    if st.button("保存所选题目到案例库", key=f"feedback_save_{widget_key}"):
        payload = dict(base)
        payload["question"] = edited_question
        try:
            response = httpx.post(
                f"{API}/resumes/{resume_id}/feedback",
                json={
                    "kind": "question",
                    "human_rating": rating,
                    "human_edit": payload,
                    "reusable": reusable,
                },
                timeout=10,
            )
            response.raise_for_status()
            st.success(
                f"第 {selected_index + 1} 题已保存到案例库；"
                "可切换到「案例库」查看与修改。"
            )
        except Exception as exc:
            st.error(f"保存失败：{exc}")


def fetch_cases() -> list[dict]:
    response = httpx.get(f"{API}/cases", params={"limit": 200}, timeout=10)
    response.raise_for_status()
    return response.json().get("items") or []


def render_case_library() -> None:
    st.markdown(
        '<div class="section-head">案例库</div>'
        '<p class="panel-sub">评分≥4 且标记可复用的题目，会作为考察范式参与同岗位后续出题；'
        '系统会重新绑定新简历证据，案例不会改变匹配分数或推荐结论。</p>',
        unsafe_allow_html=True,
    )
    try:
        all_cases = fetch_cases()
    except Exception as exc:
        st.error(f"读取案例库失败：{exc}")
        return

    if not all_cases:
        st.info("案例库为空。完成一次分析后，在结果页「人工反馈」中保存题目即可。")
        return

    filter_cols = st.columns([5, 1])
    with filter_cols[0]:
        question_query = st.text_input(
            "筛选题目",
            placeholder="输入题干关键词",
        ).strip()
    with filter_cols[1]:
        if st.button("刷新", use_container_width=True):
            st.rerun()

    query = question_query.casefold()
    cases = [
        item
        for item in all_cases
        if not query
        or query
        in str(
            (item.get("human_edit") or {}).get("question")
            or item.get("preview")
            or ""
        ).casefold()
    ]

    st.caption(f"共 {len(cases)} 道面试题")
    if not cases:
        st.info("没有找到题干包含该关键词的面试题。")
        return

    show_case_table(cases)

    case_ids = {item["case_id"]: item for item in cases}
    selected_id = st.selectbox(
        "选择要编辑的案例",
        list(case_ids.keys()),
        format_func=lambda cid: (
            f"{case_ids[cid].get('jd_role') or '-'}｜"
            f"{(case_ids[cid].get('preview') or '')[:48]}"
        ),
    )
    case = case_ids[selected_id]
    edit = dict(case.get("human_edit") or {})
    last_reused_at = case.get("last_reused_at")
    reuse_caption = f"已复用 {int(case.get('reuse_count') or 0)} 次"
    if last_reused_at:
        reuse_caption += (
            "｜最近复用："
            + datetime.fromtimestamp(float(last_reused_at)).strftime("%Y-%m-%d %H:%M")
        )
    st.caption(reuse_caption)

    st.markdown("**编辑选中案例**")
    jd_role = st.text_input("岗位标签", case.get("jd_role") or "", key=f"case_role_{selected_id}")
    rating = st.slider(
        "质量评分",
        1,
        5,
        int(case.get("human_rating") or 3),
        key=f"case_rating_{selected_id}",
    )
    reusable = st.checkbox(
        "值得作为高质量案例复用",
        bool(case.get("reusable")),
        key=f"case_reuse_{selected_id}",
    )

    edited_text = st.text_area(
        "题干",
        edit.get("question", ""),
        height=120,
        key=f"case_q_{selected_id}",
    )
    edit["question"] = edited_text

    with st.expander("完整案例 JSON", expanded=False):
        st.json(edit)

    save_col, delete_col = st.columns(2)
    with save_col:
        if st.button("保存修改", type="primary", use_container_width=True):
            try:
                response = httpx.patch(
                    f"{API}/cases/{selected_id}",
                    json={
                        "jd_role": jd_role.strip() or case.get("jd_role"),
                        "human_rating": rating,
                        "reusable": reusable,
                        "human_edit": edit,
                    },
                    timeout=10,
                )
                response.raise_for_status()
                st.success("案例已更新")
                st.rerun()
            except httpx.HTTPStatusError as exc:
                st.error(f"更新失败：{api_error_message(exc.response)}")
            except Exception as exc:
                st.error(f"更新失败：{exc}")
    with delete_col:
        if st.button("删除此案例", use_container_width=True):
            try:
                response = httpx.delete(f"{API}/cases/{selected_id}", timeout=10)
                response.raise_for_status()
                st.success("案例已删除")
                st.rerun()
            except httpx.HTTPStatusError as exc:
                st.error(f"删除失败：{api_error_message(exc.response)}")
            except Exception as exc:
                st.error(f"删除失败：{exc}")


def render_finished_job(job_id: str, job: dict) -> None:
    exported = httpx.get(f"{API}/jobs/{job_id}/export", timeout=10).content
    st.markdown('<div class="result-download-spacer"></div>', unsafe_allow_html=True)
    st.download_button(
        "下载完整结果 JSON",
        exported,
        f"assessment-{job_id}.json",
        "application/json",
        help="给开发或归档用；日常看下面的中文面板即可。",
    )

    failed = [row for row in job.get("resumes", []) if row.get("status") == "FAILED"]
    for row in failed:
        error = row.get("error") or {}
        st.error(
            f"简历「{row.get('filename')}」失败："
            f"{error.get('message', '未知错误')} "
            f"（步骤：{label(STAGE_LABEL, row.get('stage'))}）"
        )

    successful = [row for row in job.get("resumes", []) if row.get("result")]
    if not successful:
        st.warning("本批没有成功解析的简历。")
        return

    selected = st.selectbox(
        "选择要查看的候选人",
        successful,
        format_func=lambda row: (
            f"{row.get('filename')}｜"
            f"{row['result']['match_result']['score']} 分｜"
            f"{'建议面试' if row['result']['match_result']['recommend_interview'] else '暂不建议'}"
        ),
    )
    result = selected["result"]
    tabs = st.tabs(
        ["匹配结论", "面试题与追问", "质量检查", "处理时间线", "人工反馈"]
    )
    with tabs[0]:
        render_overview(result)
    with tabs[1]:
        render_questions(result)
    with tabs[2]:
        render_checker(result)
    with tabs[3]:
        render_trace(job_id)
    with tabs[4]:
        render_feedback(result, selected["resume_id"])


st.set_page_config(
    page_title="ResumeAgent · AI 简历面试助手",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(THEME_CSS, unsafe_allow_html=True)

st.markdown(
    """
<div class="hero">
  <div class="brand-kicker">ResumeAgent</div>
  <h1 class="brand-name">AI 简历面试助手</h1>
  <p class="brand-desc">
    粘贴职位描述、上传简历，即可得到匹配分、面试建议、结构化面试题与风险追问。
    结果仅供辅助决策，不用于自动淘汰。
  </p>
</div>
""",
    unsafe_allow_html=True,
)

page = st.radio(
    "页面",
    ["新建分析", "案例库"],
    horizontal=True,
    label_visibility="collapsed",
    key="app_page",
)

if page == "案例库":
    render_case_library()
    st.stop()

st.markdown(
    """
<div class="step-rail">
  <div class="step-chip"><div class="step-num">1</div><span>粘贴职位描述</span></div>
  <div class="step-chip"><div class="step-num">2</div><span>上传简历文件</span></div>
  <div class="step-chip"><div class="step-num">3</div><span>开始分析</span></div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="panel-title">职位描述（JD）</div>'
    '<p class="panel-sub">建议包含岗位职责、必备技能与经验要求，至少 20 字。'
    "成功分析后会自动记住；可从「最近 JD」一键填入或删除。</p>",
    unsafe_allow_html=True,
)

recent_jds = load_recent_jds()
if recent_jds:
    with st.expander(f"最近 JD（{len(recent_jds)}）", expanded=True):
        for item in recent_jds:
            title_col, fill_col, del_col = st.columns([5, 1, 1])
            with title_col:
                st.markdown(
                    f"**{esc(item['title'])}**"
                    f'<span class="panel-sub"> · {len(item["text"])} 字</span>',
                    unsafe_allow_html=True,
                )
            with fill_col:
                if st.button(
                    "填入",
                    key=f"recent_jd_fill_{item['id']}",
                    use_container_width=True,
                ):
                    st.session_state.jd_input = item["text"]
                    st.rerun()
            with del_col:
                if st.button(
                    "删除",
                    key=f"recent_jd_del_{item['id']}",
                    use_container_width=True,
                ):
                    delete_recent_jd(item["id"])
                    st.toast(f"已删除：{item['title']}")
                    st.rerun()

jd = st.text_area(
    "职位描述",
    height=170,
    placeholder="例如：高级后端工程师，3年以上经验，熟悉 Python / FastAPI / PostgreSQL…",
    label_visibility="collapsed",
    key="jd_input",
)

st.markdown(
    '<div class="panel-title" style="margin-top:1.1rem">上传简历</div>'
    f'<p class="panel-sub">支持 PDF / DOCX；可一次多选，也可分多次添加。'
    f"单文件不超过 {MAX_UPLOAD_MB}MB，PDF 需有可选中文本层。</p>",
    unsafe_allow_html=True,
)
if "pending_resumes" not in st.session_state:
    st.session_state.pending_resumes = {}
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

picked = st.file_uploader(
    "简历文件",
    type=["pdf", "docx"],
    accept_multiple_files=True,
    label_visibility="collapsed",
    key=f"resume_uploader_{st.session_state.uploader_key}",
    help="可分多次上传；同名文件会被覆盖。",
)
if picked:
    for item in picked:
        st.session_state.pending_resumes[item.name] = {
            "name": item.name,
            "type": item.type or "application/octet-stream",
            "data": item.getvalue(),
            "size": item.size,
        }
    # 清空控件，方便继续添加下一份（避免再次选择被当成替换）
    st.session_state.uploader_key += 1
    st.rerun()

pending = st.session_state.pending_resumes
if pending:
    st.caption(f"已添加 {len(pending)} 份简历：")
    for name in list(pending):
        left, right = st.columns([5, 1])
        size_kb = pending[name]["size"] / 1024
        left.write(f"• {name}（{size_kb:.0f} KB）")
        if right.button("移除", key=f"remove_resume_{name}"):
            del st.session_state.pending_resumes[name]
            st.rerun()
    if st.button("清空全部简历"):
        st.session_state.pending_resumes = {}
        st.session_state.uploader_key += 1
        st.rerun()
else:
    st.caption("尚未添加简历。")

jd_text = jd.strip()
jd_valid = len(jd_text) >= MIN_JD_LENGTH
oversized = [name for name, item in pending.items() if item["size"] > MAX_UPLOAD_BYTES]

if jd_text and not jd_valid:
    st.warning(
        f"职位描述至少 {MIN_JD_LENGTH} 个字符，当前 {len(jd_text)} 个。"
        "请补充岗位职责、技能要求和经验要求。"
    )
if oversized:
    st.error(f"以下文件超过 {MAX_UPLOAD_MB}MB：{'、'.join(oversized)}")

can_submit = jd_valid and bool(pending) and not oversized

st.markdown(
    '<div class="panel-title" style="margin-top:1.1rem">开始分析</div>'
    '<p class="panel-sub">创建任务后通常需要 30–90 秒，取决于模型响应速度。</p>',
    unsafe_allow_html=True,
)
if st.button("开始分析", type="primary", disabled=not can_submit) and pending:
    files = [
        ("files", (item["name"], item["data"], item["type"]))
        for item in pending.values()
    ]
    try:
        response = httpx.post(
            f"{API}/jobs", data={"jd_text": jd_text}, files=files, timeout=30
        )
        response.raise_for_status()
        save_recent_jd(jd_text)
        st.session_state.job_id = response.json()["job_id"]
        st.session_state.job_complete = False
        st.session_state.pop("job_snapshot", None)
        st.session_state.pending_resumes = {}
        st.session_state.uploader_key += 1
        st.success("任务已创建，正在分析…")
    except httpx.HTTPStatusError as exc:
        st.error(f"创建任务失败：{api_error_message(exc.response)}")
    except httpx.RequestError:
        st.error("创建任务失败：无法连接 API 服务，请确认服务已启动。")
    except (KeyError, ValueError):
        st.error("创建任务失败：API 返回了无法识别的数据。")
elif not can_submit:
    st.caption("请先填写完整 JD，并上传至少一份简历。")

@st.fragment(run_every=2)
def poll_job_progress(job_id: str) -> None:
    """用 fragment 原地刷新，避免 sleep+rerun 把进度区叠成两份。"""
    job = fetch_job(job_id)
    st.session_state.job_snapshot = job
    render_progress(job)
    if job["status"] in {"QUEUED", "RUNNING"}:
        st.caption("正在分析中，自动刷新进度与耗时…")
        if st.button("立即刷新", type="primary", key=f"refresh_{job_id}"):
            st.rerun(scope="fragment")
        return
    st.session_state.job_complete = True
    st.rerun()


job_id = st.session_state.get("job_id")
if job_id:
    st.markdown(
        '<div class="section-head">分析结果</div>',
        unsafe_allow_html=True,
    )
    try:
        if st.session_state.get("job_complete"):
            job = fetch_job(job_id)
            st.session_state.job_snapshot = job
            if job["status"] in {"QUEUED", "RUNNING"}:
                st.session_state.job_complete = False
                poll_job_progress(job_id)
            else:
                render_progress(job)
                render_finished_job(job_id, job)
        else:
            poll_job_progress(job_id)
    except Exception as exc:
        st.error(f"读取任务失败：{exc}")
        if st.button("重试读取"):
            st.rerun()
