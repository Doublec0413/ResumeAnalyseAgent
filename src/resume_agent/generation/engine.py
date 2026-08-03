import copy
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field

from resume_agent.schemas import (
    Basic, CheckerIssue, DimensionScore, Evidence, Experience, ExtractionMeta, FollowUp,
    FollowUpSet, HardConstraints, Highlight, InterviewQuestion, JDProfile,
    MatchReason, MatchResult, QuestionCoverage, QuestionSet, RawDoc,
    Requirement, ResumeProfile, RevisionFeedback, RubricLevel, Skill, SourceRef,
)
from resume_agent.scoring import degree_satisfies, load_scoring_policy, recommendation
from resume_agent.experience import extract_work_years

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUBRIC = [
    RubricLevel(score=0, criteria="无法给出与问题相关的事实或方法说明"),
    RubricLevel(score=1, criteria="能描述基本做法但缺少数据与关键权衡"),
    RubricLevel(score=2, criteria="方法完整且包含指标、验证与至少一项权衡"),
    RubricLevel(score=3, criteria="事实完整且可核验，并能说明边界、风险与后续改进"),
]
VALID_CATEGORIES = {"resume_deep_dive", "jd_core", "system_design", "gap_validation"}
VALID_DIFFICULTY = {"easy", "medium", "hard"}
_BROAD_QUESTION_TERMS = {
    "ai", "agent", "prompt", "项目", "经历", "系统", "技术", "方法",
    "问题", "具体", "说明", "描述", "解释", "如何", "什么", "结果",
}
_GENERIC_QUESTION_PHRASES = {
    "请说明", "请描述", "请解释", "请分享", "请给出", "项目中如何",
    "具体方法", "具体措施", "遇到的挑战", "解决方法", "技术实现",
    "事实依据", "技术权衡", "结果验证", "个人职责", "关键决策",
}
_DOMAIN_QUESTION_TERMS = {
    "回滚", "复盘", "故障", "事故", "压测", "灰度", "降级", "隔离",
    "吞吐", "延迟", "容量", "扩容", "缓存", "并发", "可用性", "一致性",
    "监控", "告警", "验证", "指标", "基线", "迁移", "优化", "改造",
}
_UNSUPPORTED_PREMISE_TERMS = {
    "跨机房", "rpo", "rto", "降级", "扩容", "缓存", "并发",
}
_RESUME_SECTION_HEADING = re.compile(
    r"^(?:个人信息|基本信息|求职意向|教育经历|教育背景|工作经历|实习经历|"
    r"项目经历|项目经验|技能|技能特长|专业技能|技术栈|个人技能|"
    r"获奖经历|荣誉奖项|证书|自我评价|个人总结|作品集|"
    r"profile|education|experience|projects?|skills?|awards?|summary)\s*[:：]?$",
    re.I,
)


def _is_resume_section_heading(text: str) -> bool:
    """识别只有栏目名称、没有事实内容的简历文本块。"""
    compact = re.sub(r"[\s　]+", "", str(text or "").strip())
    return bool(compact and _RESUME_SECTION_HEADING.fullmatch(compact))


class LooseRubricLevel(BaseModel):
    model_config = ConfigDict(extra="ignore")
    score: int | None = None
    criteria: str | None = None


class LooseInterviewQuestion(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str | None = None
    category: str | None = None
    question: str | None = None
    focus_points: list[str] = Field(default_factory=list)
    difficulty: str | None = None
    scoring_rubric: list[LooseRubricLevel] = Field(default_factory=list)
    source: dict[str, Any] | None = None
    jd_requirement_ids: list[str] = Field(default_factory=list)
    expected_minutes: int | None = None


class LooseQuestionSet(BaseModel):
    """供 LLM structured output 使用的宽松契约，生成后再规范为 QuestionSet。"""
    model_config = ConfigDict(extra="ignore")
    questions: list[LooseInterviewQuestion] = Field(default_factory=list)
    coverage: dict[str, Any] = Field(default_factory=dict)


class LooseResumeProfile(BaseModel):
    """供 LLM 抽取使用的宽松契约，生成后再规范为 ResumeProfile。"""
    model_config = ConfigDict(extra="ignore")
    resume_id: str | None = None
    basic: dict[str, Any] = Field(default_factory=dict)
    educations: list[dict[str, Any]] = Field(default_factory=list)
    experiences: list[dict[str, Any]] = Field(default_factory=list)
    projects: list[dict[str, Any]] = Field(default_factory=list)
    skills: list[dict[str, Any]] = Field(default_factory=list)
    gaps: list[dict[str, Any]] = Field(default_factory=list)
    extraction_meta: dict[str, Any] = Field(default_factory=dict)


EDU_LEVELS = {"高中及以下", "大专", "本科", "硕士", "博士", "未提及"}


def load_prompt_system(step: str, version: str = "v1") -> str:
    path = ROOT / "prompts" / step / f"{version}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(data["system"]).strip()


def question_diff_paths(before: dict, after: dict) -> list[str]:
    paths: list[str] = []
    for index, (old, new) in enumerate(zip(before.get("questions", []), after.get("questions", []))):
        if old == new:
            continue
        if old.get("scoring_rubric") != new.get("scoring_rubric"):
            paths.append(f"question_set.questions[{index}].scoring_rubric")
        else:
            paths.append(f"question_set.questions[{index}]")
    return paths


def _normalize_rubric(raw_rubric: Any) -> list[dict]:
    by_score: dict[int, dict] = {}
    if isinstance(raw_rubric, list):
        for item in raw_rubric:
            if not isinstance(item, dict):
                continue
            try:
                score = int(item.get("score"))
            except (TypeError, ValueError):
                continue
            if score not in (0, 1, 2, 3):
                continue
            criteria = str(item.get("criteria") or "").strip()
            if len(criteria) < 8:
                criteria = DEFAULT_RUBRIC[score].criteria
            by_score[score] = {"score": score, "criteria": criteria}
    return [
        by_score.get(score) or DEFAULT_RUBRIC[score].model_dump()
        for score in (0, 1, 2, 3)
    ]


def _looks_chinese(text: str) -> bool:
    """题干/考察点等展示文案需以中文为主体；允许夹杂英文技术词。"""
    if not text or not str(text).strip():
        return False
    value = str(text)
    cjk = sum(1 for char in value if "\u4e00" <= char <= "\u9fff")
    latin = sum(1 for char in value if char.isascii() and char.isalpha())
    if cjk >= 8:
        return True
    if cjk == 0 and latin >= 10:
        return False
    return cjk > 0 and cjk >= latin * 0.35


def _question_terms(text: str) -> set[str]:
    """提取可用于题目与引文配对的高辨识度英文词、数字和中文短语。"""
    lowered = text.casefold()
    terms = set(re.findall(r"[a-z][a-z0-9+#._-]{1,}|\d+(?:\.\d+)?%?", lowered))
    chinese_runs = re.findall(r"[\u4e00-\u9fff]{4,}", lowered)
    for run in chinese_runs:
        for width in (8, 7, 6, 5, 4):
            if len(run) < width:
                continue
            for start in range(len(run) - width + 1):
                term = run[start:start + width]
                if term in _GENERIC_QUESTION_PHRASES:
                    continue
                if any(term in phrase for phrase in _GENERIC_QUESTION_PHRASES):
                    continue
                terms.add(term)
    terms.update(term for term in _DOMAIN_QUESTION_TERMS if term in lowered)
    return terms


def question_source_relevant(question: str, focus_points: list[str], quote: str) -> bool:
    """保守判断题意是否由引文支撑，防止只做“原文存在性”校验。"""
    if not question or not quote or _is_resume_section_heading(quote):
        return False
    prompt_text = " ".join([question, *focus_points]).casefold()
    quote_text = quote.casefold()
    question_terms = _question_terms(prompt_text)
    quote_terms = _question_terms(quote_text)
    # 非假设、非缺口题不得凭一个相关词扩写出原文没有的技术前提。
    # 例如原文只有“回滚”，不能据此断言候选人还做过故障隔离、降级和跨机房灾备。
    explicitly_hypothetical = bool(re.search(r"假设|如果|若岗位需要|场景设计", prompt_text))
    explicitly_gap = bool(re.search(r"未体现|尚未说明|缺少|缺口|如果你有|若确实没有", prompt_text))
    introduced_premises = (question_terms & _UNSUPPORTED_PREMISE_TERMS) - quote_terms
    if introduced_premises and not (explicitly_hypothetical or explicitly_gap):
        return False
    shared = question_terms & quote_terms
    if any(re.fullmatch(r"\d+(?:\.\d+)?%?", term) for term in shared):
        return True
    # 一个有辨识度的技术/项目词即可建立明确锚点；AI、Agent 等宽泛词需组合命中。
    specific_latin = {
        term for term in shared
        if term.isascii() and len(term) >= 4 and term not in _BROAD_QUESTION_TERMS
    }
    if specific_latin:
        return True
    meaningful_chinese = {
        term for term in shared
        if not term.isascii() and len(term) >= 4 and term not in _BROAD_QUESTION_TERMS
    }
    domain_shared = shared & _DOMAIN_QUESTION_TERMS
    if domain_shared:
        return True
    if any(len(term) >= 5 for term in meaningful_chinese):
        return True
    broad_shared = {term for term in shared if term in _BROAD_QUESTION_TERMS}
    return len(meaningful_chinese) >= 2 or len(broad_shared) >= 2


def normalize_question_set_dict(
    payload: dict,
    jd: JDProfile,
    raw: RawDoc,
    reusable_cases: list[dict] | None = None,
) -> dict:
    """把 LLM 不完整题集修成可通过严格契约的结构。"""
    fallback = questions(jd, raw, reusable_cases).model_dump()
    out = copy.deepcopy(payload) if isinstance(payload, dict) else {}
    qs = [copy.deepcopy(item) for item in (out.get("questions") or []) if isinstance(item, dict)]
    while len(qs) < 10:
        qs.append(copy.deepcopy(fallback["questions"][len(qs)]))
    req_ids = [item.id for item in jd.must_have] or ["m1"]
    for index, question in enumerate(qs):
        fb = fallback["questions"][min(index, len(fallback["questions"]) - 1)]
        question["id"] = str(question.get("id") or fb["id"])
        category = str(question.get("category") or fb["category"])
        question["category"] = category if category in VALID_CATEGORIES else fb["category"]
        text = str(question.get("question") or "").strip()
        question["question"] = text if len(text) >= 12 and _looks_chinese(text) else fb["question"]
        focus = [str(x).strip() for x in (question.get("focus_points") or []) if str(x).strip()]
        if len(focus) < 2 or not all(_looks_chinese(item) for item in focus):
            focus = fb["focus_points"]
        question["focus_points"] = focus
        difficulty = str(question.get("difficulty") or fb["difficulty"])
        question["difficulty"] = difficulty if difficulty in VALID_DIFFICULTY else fb["difficulty"]
        rubric = _normalize_rubric(question.get("scoring_rubric"))
        if any(not _looks_chinese(str(item.get("criteria") or "")) for item in rubric):
            rubric = [item.model_dump() for item in DEFAULT_RUBRIC]
        question["scoring_rubric"] = rubric
        source = question.get("source")
        quote = source.get("quote") if isinstance(source, dict) else None
        located = _locate_continuous_quote(quote, raw.full_text) if isinstance(quote, str) else None
        resolved_source = _normalize_source(located, raw) if located else None
        resolved_quote = resolved_source.get("quote") if resolved_source else None
        # 题干与引文必须成对有效。只替换引文会把模型题目错误绑定到无关原文。
        if not (
            isinstance(resolved_quote, str)
            and resolved_quote in raw.full_text
            and not _is_resume_section_heading(resolved_quote)
            and question_source_relevant(text, focus, resolved_quote)
        ):
            qs[index] = copy.deepcopy(fb)
            continue
        question["source"] = resolved_source
        ids = [str(x) for x in (question.get("jd_requirement_ids") or []) if str(x)]
        question["jd_requirement_ids"] = ids or [req_ids[index % len(req_ids)]]
        try:
            minutes = int(question.get("expected_minutes", fb["expected_minutes"]))
        except (TypeError, ValueError):
            minutes = fb["expected_minutes"]
        question["expected_minutes"] = min(15, max(3, minutes))
    counts = Counter(item["category"] for item in qs)
    out["questions"] = qs
    out["coverage"] = {
        "resume_deep_dive": counts.get("resume_deep_dive", 0),
        "jd_core": counts.get("jd_core", 0),
        "system_design": counts.get("system_design", 0),
        "gap_validation": counts.get("gap_validation", 0),
        "total": len(qs),
    }
    return out


def coerce_question_set(
    value: Any,
    jd: JDProfile,
    raw: RawDoc,
    reusable_cases: list[dict] | None = None,
) -> QuestionSet:
    if isinstance(value, QuestionSet):
        payload = value.model_dump()
    elif isinstance(value, BaseModel):
        payload = value.model_dump()
    elif isinstance(value, dict):
        payload = value
    else:
        payload = {}
    try:
        normalized = QuestionSet.model_validate(
            normalize_question_set_dict(payload, jd, raw, reusable_cases)
        )
        return _adapt_reusable_cases(normalized, raw, reusable_cases)
    except Exception:
        return questions(jd, raw, reusable_cases)


def _fold_with_map(text: str) -> tuple[str, list[int]]:
    """去掉空白并统一常见中英文标点，同时保留紧凑串到原文的下标映射。"""
    table = str.maketrans({
        "，": ",",
        "。": ".",
        "：": ":",
        "；": ";",
        "、": ",",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
    })
    folded: list[str] = []
    mapping: list[int] = []
    for index, char in enumerate(text):
        if char.isspace():
            continue
        mapped = char.translate(table)
        folded.append(mapped.casefold())
        mapping.append(index)
    return "".join(folded), mapping


def _locate_continuous_quote(quote: str, text: str) -> str | None:
    """在原文中定位与 quote 等价的连续片段；允许空白与常见标点差异。"""
    cleaned = quote.replace("...", "").replace("…", "").strip()
    if len(cleaned) < 4:
        return None
    if cleaned in text:
        return cleaned[:400]
    folded_quote, _ = _fold_with_map(cleaned)
    if len(folded_quote) < 4:
        return None
    folded_text, index_map = _fold_with_map(text)
    pos = folded_text.find(folded_quote)
    if pos < 0:
        return None
    start = index_map[pos]
    end = index_map[pos + len(folded_quote) - 1] + 1
    span = text[start:end]
    return span[:400] if len(span) >= 4 else None


def _resolve_followup_evidence(quote: Any, raw: RawDoc) -> dict | None:
    """把模型给出的 quote 归一成可落地的连续原文；失败返回 None。"""
    if not isinstance(quote, str):
        return None
    located = _locate_continuous_quote(quote, raw.full_text)
    if not located:
        return None
    evidence = _normalize_source(located, raw)
    resolved = evidence.get("quote") if isinstance(evidence, dict) else None
    if not isinstance(resolved, str) or len(resolved) < 4 or resolved not in raw.full_text:
        return None
    # 教育/纯日期行不能作为夸大或不可核验主张的引文。
    if _is_edu_only_block(resolved):
        return None
    return evidence


def coerce_followup_set(value: Any, raw: RawDoc) -> FollowUpSet:
    fallback = followups(raw).model_dump()
    if isinstance(value, FollowUpSet):
        payload = value.model_dump()
    elif isinstance(value, BaseModel):
        payload = value.model_dump()
    elif isinstance(value, dict):
        payload = value
    else:
        payload = {}
    items = [
        copy.deepcopy(item)
        for item in (payload.get("followups") or [])
        if isinstance(item, dict)
    ]
    while len(items) < 3:
        items.append(copy.deepcopy(fallback["followups"][len(items)]))
    items = items[:5]
    fixed = []
    for index, item in enumerate(items):
        fb = fallback["followups"][min(index, len(fallback["followups"]) - 1)]
        question = str(item.get("question") or "").strip()
        trigger = str(item.get("trigger") or "").strip()
        target = str(item.get("verification_target") or "").strip()
        flags = [str(x).strip() for x in (item.get("red_flags") or []) if str(x).strip()]
        kind = str(item.get("ambiguity_type") or fb["ambiguity_type"])
        if kind not in {"ambiguous", "unverifiable", "exaggeration_risk"}:
            kind = fb["ambiguity_type"]
        raw_evidence = item.get("evidence") if isinstance(item.get("evidence"), dict) else {}
        evidence = _resolve_followup_evidence(raw_evidence.get("quote"), raw)
        question_ok = len(question) >= 12 and _looks_chinese(question)
        # 问题与引文必须成对来自同一来源，禁止“模型问题 + 兜底引文”错配。
        if not (question_ok and evidence is not None):
            fixed.append(
                {
                    "id": str(item.get("id") or fb["id"]),
                    "ambiguity_type": fb["ambiguity_type"],
                    "trigger": fb["trigger"],
                    "question": fb["question"],
                    "verification_target": fb["verification_target"],
                    "evidence": fb["evidence"],
                    "red_flags": fb["red_flags"],
                }
            )
            continue
        if len(trigger) < 8 or not _looks_chinese(trigger):
            trigger = fb["trigger"]
        if len(target) < 4 or not _looks_chinese(target):
            target = fb["verification_target"]
        if not flags or not all(_looks_chinese(flag) for flag in flags):
            flags = fb["red_flags"]
        fixed.append(
            {
                "id": str(item.get("id") or fb["id"]),
                "ambiguity_type": kind,
                "trigger": trigger[:200],
                "question": question[:300],
                "verification_target": target[:120],
                "evidence": evidence,
                "red_flags": flags[:5],
            }
        )
    try:
        return FollowUpSet.model_validate({"followups": fixed})
    except Exception:
        return followups(raw)


def _normalize_source(quote: Any, raw: RawDoc) -> dict:
    fallback = source_for(raw).model_dump()
    if not isinstance(quote, str):
        return fallback
    cleaned = quote.replace("...", "").replace("…", "").strip()
    if len(cleaned) < 4:
        return fallback
    if cleaned in raw.full_text:
        clipped = cleaned[:400]
        if clipped in raw.full_text and len(clipped) >= 4:
            start = raw.full_text.find(clipped)
            return {
                "quote": clipped,
                "block_id": None,
                "char_start": start,
                "char_end": start + len(clipped),
                "derivation": None,
            }
    return source_for(raw, cleaned[:40]).model_dump()


def _fix_nested_sources(item: dict, raw: RawDoc) -> None:
    source = item.get("source")
    quote = source.get("quote") if isinstance(source, dict) else None
    item["source"] = _normalize_source(quote, raw)
    evidence = item.get("role_evidence")
    if isinstance(evidence, dict):
        item["role_evidence"] = _normalize_source(evidence.get("quote"), raw)
    highlights = item.get("highlights")
    if isinstance(highlights, list):
        fixed = []
        for highlight in highlights:
            if not isinstance(highlight, dict):
                continue
            hs = highlight.get("source")
            hq = hs.get("quote") if isinstance(hs, dict) else None
            highlight["source"] = _normalize_source(hq, raw)
            fixed.append(highlight)
        item["highlights"] = fixed


def coerce_resume_profile(value: Any, raw: RawDoc) -> ResumeProfile:
    if isinstance(value, ResumeProfile):
        payload = value.model_dump()
    elif isinstance(value, BaseModel):
        payload = value.model_dump()
    elif isinstance(value, dict):
        payload = copy.deepcopy(value)
    else:
        payload = {}
    payload["resume_id"] = raw.resume_id
    basic = payload.get("basic") if isinstance(payload.get("basic"), dict) else {}
    education = basic.get("highest_education")
    basic["highest_education"] = education if education in EDU_LEVELS else "未提及"
    try:
        years = float(basic.get("years_of_experience") or 0)
    except (TypeError, ValueError):
        years = 0.0
    basic["years_of_experience"] = max(0.0, min(50.0, years))
    basic["contact_present"] = bool(basic.get("contact_present", False))
    payload["basic"] = basic
    for key in ("educations", "experiences", "projects", "skills", "gaps"):
        items = payload.get(key)
        if not isinstance(items, list):
            items = []
        cleaned: list[dict] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if key != "gaps":
                _fix_nested_sources(item, raw)
            if key == "skills":
                try:
                    item["evidence_count"] = max(0, int(item.get("evidence_count") or 0))
                except (TypeError, ValueError):
                    item["evidence_count"] = 0
                item["normalized"] = str(item.get("normalized") or item.get("name") or "").lower()
                item["name"] = str(item.get("name") or item["normalized"] or "skill")
            if key == "experiences":
                start, end = item.get("start"), item.get("end")
                if start and end and str(end) < str(start):
                    item["end"] = None
            cleaned.append(item)
        payload[key] = cleaned[:60] if key == "skills" else cleaned
    meta = payload.get("extraction_meta") if isinstance(payload.get("extraction_meta"), dict) else {}
    meta.setdefault("prompt_id", "extract_resume")
    meta.setdefault("prompt_version", "v1")
    meta.setdefault("model", str(meta.get("model") or "llm"))
    payload["extraction_meta"] = meta
    try:
        return ResumeProfile.model_validate(payload)
    except Exception:
        return extract_profile(raw)


def revise_question_set(
    candidate: dict,
    feedback: RevisionFeedback,
    issues: list[CheckerIssue],
    jd: JDProfile,
    raw: RawDoc,
) -> QuestionSet:
    """按 Checker revision_feedback 局部修复题集（mock / LLM 失败兜底共用）。"""
    repaired = normalize_question_set_dict(candidate, jd, raw)
    fallback = questions(jd, raw).model_dump()
    question_issues = [
        issue for issue in issues
        if issue.severity == "ERROR" and issue.repairable and issue.repair_scope == "questions"
    ]
    if not question_issues and feedback.must_fix:
        question_issues = [
            CheckerIssue(
                issue_id="feedback",
                target="question_set",
                type="REVISION_FEEDBACK",
                severity="ERROR",
                evidence={"must_fix": feedback.must_fix},
                suggestion="; ".join(feedback.must_fix)[:200] or "按反馈修复题集",
                repair_scope="questions",
                repairable=True,
            )
        ]
    for issue in question_issues:
        match = re.search(r"questions\[(\d+)\]", issue.target)
        targets = [int(match.group(1))] if match else list(range(len(repaired.get("questions", []))))
        for index in targets:
            if index >= len(repaired.get("questions", [])):
                continue
            # 引文错配必须把题目、考察点与引文作为一个整体重建。只修 rubric
            # 或只换 source 都可能保留原来的错误语义绑定。
            if issue.type == "QUESTION_SOURCE_MISMATCH":
                if index < len(fallback.get("questions", [])):
                    repaired["questions"][index] = copy.deepcopy(
                        fallback["questions"][index]
                    )
            question = repaired["questions"][index]
            question["scoring_rubric"] = _normalize_rubric(question.get("scoring_rubric"))
    return coerce_question_set(repaired, jd, raw)

SKILLS = [
    "Python", "Java", "JavaScript", "TypeScript", "Go",
    "Spring Boot", "Kubernetes", "Docker", "Kafka", "Redis",
    "MySQL", "PostgreSQL", "SQL", "PyTorch", "TensorFlow",
    "CUDA", "FastAPI", "React", "Vue", "Linux",
]
_TERM_ALIASES = {
    "kubernetes": ("k8s",),
    "postgresql": ("postgres",),
    "模型评估": ("模型评估", "离线评估", "auc", "ndcg", "f1"),
    "线上效果验证": (
        "线上效果", "线上实验", "在线验证", "a/b", "ab实验", "小流量观察",
    ),
    "训练优化": ("训练优化", "训练吞吐", "训练效率", "混合精度"),
    "离线实验": ("离线实验", "留出测试集", "回归集", "离线评估", "时间外验证"),
    "高并发": ("高并发", "qps", "服务吞吐"),
    "高并发服务": ("高并发", "qps", "服务吞吐"),
    "容量规划": ("容量规划", "容量评估", "容量审查", "峰值压测"),
    "故障隔离": ("故障隔离", "隔离流量", "现场止损"),
    "技术复盘": ("技术复盘", "故障复盘", "事故复盘"),
    "工作流原型": ("工作流工具搭建原型", "搭建原型", "工作流原型"),
    "能力验证": ("验证", "评测", "测试集", "失败样例", "能力边界"),
    "实战产出": (
        "agent", "prompt 模板", "prompt模板", "自动化脚本", "代码仓库",
        "运行说明", "协作记录", "评测集",
    ),
    "业务理解": ("业务理解", "业务问题", "跟岗", "访谈", "流程梳理", "业务流程"),
    "业务落地": ("业务落地", "真实场景", "真实试用", "用户试用", "影子试用", "生产"),
    "量化提效": ("提效", "耗时", "效率", "节省", "降到", "降低", "提升"),
    "技术沟通": ("技术沟通", "技术同事", "研发", "工程师"),
    "问题转译": ("问题转译", "拆成", "转化为", "转成", "可验证节点"),
    "团队协作": ("团队协作", "团队讨论", "协作", "评审", "反馈"),
    "全勤实习": ("全勤", "可实习", "实习个月", "实习 6 个月"),
    "美术基础": ("美术基础", "透视", "色彩", "光影", "造型", "素描", "人体结构"),
    "概念设计": ("概念设计", "角色设定", "场景设定", "气氛图", "概念稿"),
    "原画作品集": ("作品集", "角色原画", "场景原画", "概念设计", "插画作品"),
    "剧本世界观设计": ("剧本", "世界观", "文字设定", "项目设定"),
    "画面设计": ("构图", "氛围", "比例", "结构", "视觉统一", "画面节奏"),
    "风格转换": ("风格转换", "多种艺术风格", "风格测试", "风格化"),
    "三维协作": ("三维", "blender", "灰盒", "建模", "还原"),
    "ai绘画工作流": ("ai 绘画工作流", "ai绘画工作流", "comfyui", "controlnet", "stable diffusion", "midjourney"),
    "商家增长运营": (
        "商家运营", "增长运营", "用户增长", "活动运营", "商家分层",
        "分层触达", "拉新", "激活", "留存运营", "产业带商家",
    ),
    "电商漏斗": (
        "转化漏斗", "曝光", "点击", "询盘", "支付转化", "复购", "gmv",
        "客单价", "留存",
    ),
    "商家调研复盘": ("商家访谈", "商户访谈", "运营 sop", "上新 sop", "a/b 测试", "随机实验", "运营复盘"),
    "数据分析工具": ("sql", "python", "pandas", "tableau", "power bi", "bi 看板"),
    "统计实验": ("置信区间", "假设检验", "a/b 测试", "ab测试", "效应量", "样本偏差", "因果推断"),
    "分析闭环": ("指标体系", "专题分析", "数据清洗", "口径", "数据量", "可执行建议", "数据质量"),
    "产品文档原型": ("prd", "需求文档", "流程图", "原型", "figma", "axure", "验收标准"),
    "用户研究": ("用户访谈", "商家访谈", "用户调研", "用户反馈", "可用性测试", "需求收集"),
    "产品交付": ("研发协作", "跨团队协作", "推进上线", "版本交付", "研发测试团队", "验收清单"),
    "产品边界迭代": ("异常流程", "需求优先级", "rice", "范围取舍", "上线指标", "埋点", "产品迭代"),
    "前端基础": ("javascript", "typescript", "html", "css"),
    "react工程": ("react", "next.js", "vite", "webpack", "zustand", "redux", "组件库"),
    "前端质量": ("jest", "vitest", "playwright", "端到端测试", "兼容性", "lcp", "首屏性能", "可访问性"),
    "测试自动化": ("pytest", "junit", "selenium", "playwright", "rest assured", "接口自动化", "ui 自动化"),
    "测试分析": ("测试用例", "功能测试", "接口测试", "回归测试", "缺陷定位", "异常场景"),
    "质量工程": ("jmeter", "性能测试", "持续集成", "gitlab ci", "jenkins", "mock", "质量指标"),
    "容器交付": ("docker", "kubernetes", "k8s", "ci/cd", "gitlab ci", "github actions", "容器编排"),
    "基础设施自动化": ("terraform", "ansible", "基础设施即代码", "部署模板", "自动化部署"),
    "可观测性": ("prometheus", "grafana", "loki", "sli", "slo", "告警", "错误率", "p95 延迟"),
    "稳定性治理": ("故障响应", "故障复盘", "容量评估", "阶梯压测", "健康检查", "资源限制"),
    "推荐搜索建模": ("推荐系统", "商品推荐", "搜索排序", "召回", "排序模型", "双塔", "wide & deep", "向量检索"),
    "推荐训练方法": ("负采样", "时间切分", "防止泄漏", "过拟合", "特征工程", "误差分析", "训练验证集"),
    "推荐评测": ("recall@", "ndcg", "auc", "离线指标", "小流量实验", "点击率", "多样性"),
    "大模型开发": ("agent", "rag", "prompt", "大模型", "工具调用", "结构化输出", "模型 api"),
    "ai评测": ("评测集", "评测报告", "失败案例", "准确率", "引用命中率", "采纳率"),
    "ai业务试用": ("业务访谈", "流程梳理", "真实用户试用", "运营中试用", "客服中试用", "处理时长"),
    "java生态": ("java", "spring boot", "spring cloud", "jvm"),
    "后端数据层": ("mysql", "postgresql", "数据库索引", "事务", "慢 sql"),
    "分布式组件": ("redis", "kafka", "消息队列", "缓存一致性", "幂等"),
    "后端工程质量": ("junit", "单元测试", "接口测试", "压测", "日志定位", "线上排障", "代码评审"),
    "原画工业流程": ("三视图", "材质拆分", "草图", "气氛图", "细节拆分", "视觉叙事"),
    "原画协作迭代": ("模型师", "策划协作", "按反馈修改", "多种风格", "按节点交付"),
    "测开基础": ("python", "java", "sql", "linux", "http", "git"),
    "sre基础": ("linux", "shell", "python", "网络", "dns"),
    "算法工具": ("python", "sql", "pytorch", "tensorflow"),
}
_NEGATIVE_PREFIX = re.compile(
    r"(?:不|未|没有|无|无法|不会|不具备|尚未|并非|不以|不主导|不负责|不承担|不包含|不维护|仅由|由).{0,35}$",
    re.I,
)
_WEAK_PREFIX = re.compile(r"(?:了解|基础|入门|能阅读|概念|学习中|接触过).{0,10}$", re.I)
_WEAK_SUFFIX = re.compile(r"^.{0,10}(?:基础|概念|入门|学习中|仅限阅读)", re.I)


def _term_occurrences(text: str, term: str) -> tuple[int, int]:
    """Return positive and weak mentions, excluding explicit negation."""
    lowered = text.casefold()
    aliases = (term.casefold(),) + tuple(
        alias.casefold() for alias in _TERM_ALIASES.get(term.casefold(), ())
    )
    positive = weak = 0
    spans: set[tuple[int, int]] = set()
    for alias in aliases:
        for match in re.finditer(re.escape(alias), lowered):
            if match.span() in spans:
                continue
            spans.add(match.span())
            before = lowered[max(0, match.start() - 40) : match.start()]
            after = lowered[match.end() : match.end() + 30]
            before = re.split(r"[\n。；;，,]", before)[-1]
            after = re.split(r"[\n。；;，,]", after)[0]
            if _NEGATIVE_PREFIX.search(before) or re.match(
                r"^.{0,12}(?:未使用|不熟悉|不是主要|不作为|由.+负责)", after, re.I
            ):
                continue
            if _WEAK_PREFIX.search(before) or _WEAK_SUFFIX.match(after):
                weak += 1
            else:
                positive += 1
    return positive, weak


def _term_support(text: str, term: str) -> float:
    positive, weak = _term_occurrences(text, term)
    return 1.0 if positive else 0.35 if weak else 0.0


def _candidate_evidence_text(text: str) -> str:
    """Remove evaluation metadata that is not authored resume evidence."""
    return re.split(
        r"(?:^|\n)\s*(?:测试标签(?:[（(]非候选人自评[）)])?|人工预期)"
        r"\s*(?:\n|[:：])",
        text,
        maxsplit=1,
        flags=re.I,
    )[0].strip()


def source_for(raw:RawDoc,text:str|None=None)->SourceRef:
    block=None; local_start=0
    if text:
        for candidate in raw.blocks:
            local_start=candidate.text.lower().find(text.lower())
            if local_start>=0:
                block=candidate; break
    if block and len(block.text)>=4:
        window_start=min(local_start,max(0,len(block.text)-180))
        quote=block.text[window_start:window_start+180]
        start=block.char_start+window_start
        return SourceRef(quote=quote,block_id=block.block_id,char_start=start,char_end=start+len(quote))
    if block:
        # §S4 的最短引用约束要求短姓名等文本向相邻连续原文扩窗，不能补写字符。
        start=max(0,min(block.char_start,len(raw.full_text)-4))
        end=min(len(raw.full_text),max(block.char_end,start+4))
        quote=raw.full_text[start:min(len(raw.full_text),start+180,end+176)]
        return SourceRef(quote=quote,block_id=block.block_id,char_start=start,char_end=start+len(quote))
    fallback=max(raw.blocks,key=lambda b:len(b.text))
    if len(fallback.text)>=4:
        quote=fallback.text[:180]; start=fallback.char_start
        return SourceRef(quote=quote,block_id=fallback.block_id,char_start=start,char_end=start+len(quote))
    quote=raw.full_text[:180]
    return SourceRef(quote=quote,char_start=0,char_end=len(quote))
_JD_HEADINGS = {
    "职位描述", "职位要求", "岗位职责", "任职要求", "工作内容",
    "岗位要求", "职位名称", "岗位名称", "加分项",
}


def _clean_jd_line(value: str) -> str:
    value = value.strip(" -•\t")
    value = re.sub(r"^\d+[.、）)]\s*", "", value)
    return value.strip()


def _jd_line_priority(value: str) -> tuple[int, int]:
    """优先保留可在面试中验证的核心能力，而不是章节标题或宣传文案。"""
    lowered = value.lower()
    score = 0
    for term, points in (
        ("硬性", 12), ("agent", 9), ("prompt", 9), ("工作流", 8),
        ("ai实战", 9), ("作品", 7), ("原型", 7), ("业务落地", 8),
        ("提效", 7), ("量化", 6), ("业务问题", 6), ("学习与迁移", 5),
        ("开发", 4), ("实践", 4), ("能力", 2),
        ("作品集", 12), ("美术基础", 11), ("概念设计", 10),
        ("角色", 7), ("场景", 7), ("世界观", 8), ("剧本", 7),
        ("构图", 8), ("透视", 8), ("色彩", 7), ("光影", 7),
        ("风格", 8), ("三维", 7), ("绘画工作流", 10),
    ):
        if term in lowered:
            score += points
    if re.search(r"工作地点|实习时长|\d+个月|全勤", value):
        score -= 8
    if re.search(r"表现出色|会被认真对待|我们更看重", value):
        score -= 3
    return score, -len(value)


def parse_jd(job_id: str, text: str) -> JDProfile:
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = "未命名岗位"
    responsibilities: list[str] = []
    requirement_lines: list[str] = []
    section: str | None = None

    for raw_line in raw_lines:
        if re.match(r"^(职位|岗位)名称\s*[:：]", raw_line):
            title = re.split(r"[:：]", raw_line, maxsplit=1)[1].strip()[:80]
            continue
        heading = raw_line.strip(" ：:")
        if heading in {"职位描述", "岗位职责", "工作内容"}:
            section = "responsibility"
            continue
        if heading in {"职位要求", "任职要求", "岗位要求"}:
            section = "requirement"
            continue
        cleaned = _clean_jd_line(raw_line)
        if not cleaned or cleaned in _JD_HEADINGS:
            continue
        if title == "未命名岗位" and section is None:
            title = cleaned[:80]
            continue
        if section == "responsibility":
            responsibilities.append(cleaned[:180])
        elif section == "requirement":
            requirement_lines.append(cleaned[:180])
        else:
            requirement_lines.append(cleaned[:180])

    skill_hits = [skill for skill in SKILLS if skill.lower() in text.lower()]
    candidates: list[str] = []
    # 对无结构的技术 JD，把技能拆成独立、可检索的要求；结构化 JD 则保留完整语义。
    if skill_hits and len(requirement_lines) <= 1 and not responsibilities:
        candidates.extend(f"具备 {skill} 实践经验" for skill in skill_hits[:5])
    candidates.extend(requirement_lines)
    candidates.extend(responsibilities)
    candidates = [
        item for item in candidates
        if item and item.strip(" ：:") not in _JD_HEADINGS
    ]
    candidates = list(dict.fromkeys(candidates))
    competency = [
        item for item in candidates
        if not re.search(r"工作地点|实习时长|\d+个月起|全勤", item)
    ]
    selected = sorted(competency, key=_jd_line_priority, reverse=True)[:5]
    # 若实习时长是明确硬要求，保留一条用于匹配，但不让它挤掉核心能力。
    duration = next(
        (item for item in requirement_lines if re.search(r"实习时长|\d+个月|全勤", item)),
        None,
    )
    if duration and len(selected) < 6:
        selected.append(duration)
    while len(selected) < 3:
        fallback = "相关岗位项目经验"
        if fallback not in selected:
            selected.append(fallback)
        else:
            selected.append(f"能够说明岗位能力的可核验实践 {len(selected) + 1}")

    reqs = [
        Requirement(
            id=f"m{index}",
            requirement=value[:140],
            weight=20,
            query=value[:140],
        )
        for index, value in enumerate(selected, 1)
    ]
    years_match = re.search(r"(\d+(?:\.\d+)?)\s*年(?:以上|及以上)?", text)
    degree = next((item for item in ["博士", "硕士", "本科", "大专"] if item in text), None)
    location_match = re.search(r"(?:工作地点|地点)\s*[:：]\s*([^\s，,。；;]+)", text)
    return JDProfile(
        job_id=job_id,
        title=title,
        must_have=reqs,
        nice_to_have=[],
        responsibilities=responsibilities[:8],
        hard_constraints=HardConstraints(
            min_years=float(years_match.group(1)) if years_match else None,
            degree=degree,
            location=location_match.group(1)[:40] if location_match else None,
        ),
    )
def extract_profile(raw:RawDoc)->ResumeProfile:
    text=_candidate_evidence_text(raw.full_text); first=next((b.text for b in raw.blocks if b.text.strip()),"未提及"); name=re.split(r"[ |,，\n]",first)[0][:20]
    degree=next((x for x in ["博士","硕士","本科","大专","高中及以下"] if x in text),"未提及")
    years=extract_work_years(text)
    found=[]
    for s in SKILLS:
        positive, weak = _term_occurrences(text, s)
        if positive or weak:
            found.append(Skill(name=s,normalized=s.lower(),level_claim="了解" if not positive else None,evidence_count=positive+weak,source=source_for(raw,s)))
    title_match = re.search(
        r"(?:求职方向|求职意向|目标岗位)\s*[:：]\s*([^\n｜|@]{2,60})",
        text[:800],
        re.I,
    )
    title = title_match.group(1).strip(" ：:，,;；") if title_match else next((x for x in [
        "AI 应用与业务自动化实习生", "电商运营 / AI 应用实习生",
        "数据分析与流程自动化实习生", "AI 视觉工作流 / 概念设计实习生",
        "游戏概念设计 / AI 绘画工作流实习生", "场景概念设计实习生",
        "角色原画实习生", "插画与视觉设计实习生",
        "动画美术与内容工具实习生", "UX / 视觉设计实习生",
        "Java 后端开发实习生", "财务实习生",
        "机器学习平台高级工程师", "高级后端工程师", "后端工程师",
        "算法工程师", "数据工程师", "全栈工程师", "产品经理", "工程师",
    ] if x in text[:500]),None)
    highlights=[]
    for b in raw.blocks:
        if b.char_start >= len(text):
            continue
        if re.search(r"提升|降低|负责|主导|优化|developed|led|improved",b.text,re.I): highlights.append(Highlight(text=b.text[:300],source=source_for(raw,b.text[:20])))
    exp=[]
    if highlights: exp=[Experience(company="简历所述组织",title=title,highlights=highlights[:6],tech_stack=[x.name for x in found],source=highlights[0].source)]
    return ResumeProfile(resume_id=raw.resume_id,basic=Basic(name=name,years_of_experience=round(years,1),highest_education=degree,current_title=title,contact_present=bool(re.search(r"@|1[3-9]\d{9}",text))),experiences=exp,skills=found,extraction_meta=ExtractionMeta(input_tokens=len(text)//3,unmapped_text_ratio=0.0))
_TERM_STOP = {
    "具备", "相关", "经验", "工作", "能力", "熟悉", "了解", "掌握", "以上", "优先",
    "负责", "参与", "进行", "通过", "以及", "或者", "可以", "这个", "那些", "什么",
    "程度", "一线", "环节", "场景", "真实", "可用", "快速", "要求", "岗位", "我们",
    "你们", "他们", "一个", "一些", "如何", "哪些", "被", "并", "把", "让", "到",
    "了", "的", "与", "和", "或", "等", "及", "ai",
}
_DOMAIN_KEYWORDS = [
    "python", "java", "go", "fastapi", "pytorch", "cuda", "kubernetes", "docker",
    "kafka", "redis", "mysql", "postgresql", "react", "langchain", "llamaindex",
    "ai", "agent", "llm", "prompt", "rag", "gpt", "openai",
    "大模型", "智能体", "多智能体", "工作流", "自动化", "提效", "数字员工",
    "检索", "向量", "微调", "推理", "agentic",
]
_COMPETENCY_CUES = {
    "工作流原型": r"工作流工具搭建原型|搭建原型|工作流.*原型",
    "能力验证": r"验证能力边界|评测|验证",
    "实战产出": r"实战产出|代码仓库|自动化脚本|完整协作记录",
    "业务理解": r"理解业务|业务一线|业务问题",
    "业务落地": r"业务落地|真实场景运行|正式业务",
    "量化提效": r"量化.*提效|提效数据|可量化",
    "技术沟通": r"技术同事沟通|及时沟通|沟通理解",
    "问题转译": r"转译为.*问题|ai可解决",
    "团队协作": r"团队讨论|团队协作|团队沟通",
    "全勤实习": r"全勤实习|实习.*个月",
    "美术基础": r"美术基础|透视|色彩|光影|造型|素描",
    "概念设计": r"概念设计|原画方向",
    "原画作品集": r"原画.*作品集|插画作品集|角色、场景原画|高质量插画",
    "剧本世界观设计": r"剧本|世界观|文字.*设计视觉",
    "画面设计": r"画面节奏|构图|氛围|比例|结构|视觉统一",
    "风格转换": r"艺术风格|风格转换|风格化表达",
    "三维协作": r"三维动画|三维项目",
    "ai绘画工作流": r"ai\s*绘画工作流|ai\s*辅助设计|midjourney|stable diffusion",
}


def _requirement_terms(text: str) -> list[str]:
    lowered = text.casefold()
    concepts = [
        concept for concept, pattern in _COMPETENCY_CUES.items()
        if re.search(pattern, lowered, re.I)
    ]
    parts = re.split(r"[,，。；;、/]|(?:以及|并且|或者|和|与|及)", lowered)
    terms: list[str] = list(concepts)
    for part in parts:
        for english in re.findall(r"[a-z][a-z0-9+#.-]+", part):
            if english not in _TERM_STOP:
                terms.append(english)
        chinese = "".join(re.findall(r"[\u4e00-\u9fff]+", part))
        chinese = re.sub(
            r"^(?:负责|熟悉|掌握|具备|拥有|能够|优先考虑|要求|本科|硕士|博士|大专)+",
            "",
            chinese,
        )
        chinese = re.sub(r"^\d*年以上(?:工作)?经验", "", chinese)
        chinese = re.sub(r"(?:等技术|等能力|经验|能力|优先)$", "", chinese)
        # 已识别为标准能力时不再保留不可泛化的整句；短技术名仍保留。
        if not concepts and 3 <= len(chinese) <= 12 and chinese not in _TERM_STOP:
            terms.append(chinese)
    return list(dict.fromkeys(terms))[:20]


def _evidence_quality(best: Evidence | None) -> float:
    if best is None:
        return 0.0
    bm25 = min(1.0, max(0.0, float(best.bm25_score) / 6.0))
    rrf = min(1.0, max(0.0, float(best.rrf_score) * 25.0))
    dense = min(1.0, max(0.0, (float(best.dense_score) + 1.0) / 2.0))
    return 0.5 * bm25 + 0.3 * rrf + 0.2 * dense


def _term_hits_in(text: str, terms: list[str]) -> int:
    return sum(1 for term in terms if _term_support(text, term) > 0)


def _pick_evidence(candidates: list[Evidence], hit_terms: list[str]) -> Evidence | None:
    """优先选 quote 含命中词的证据；同档再比 RRF。"""
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda item: (_term_hits_in(item.quote, hit_terms), item.rrf_score),
    )


def _fallback_source_for_hits(raw: RawDoc, hit_terms: list[str]):
    """检索候选都无命中词时，从原文块中切一段含命中词的证据。"""
    if not hit_terms:
        return None
    best_block = None
    best_score = 0
    for block in raw.blocks:
        score = _term_hits_in(block.text, hit_terms)
        if score > best_score:
            best_score = score
            best_block = block
    if best_block is None or best_score == 0:
        return None
    text_l = best_block.text.casefold()
    aliases = [
        alias.casefold()
        for term in hit_terms
        for alias in (term, *_TERM_ALIASES.get(term.casefold(), ()))
    ]
    positions = [text_l.find(alias) for alias in aliases if alias in text_l]
    if not positions:
        return None
    anchor = min(positions)
    window_start = max(0, anchor - 40)
    quote = best_block.text[window_start : window_start + 180]
    if len(quote) < 4:
        return None
    start = best_block.char_start + window_start
    return SourceRef(
        quote=quote,
        block_id=best_block.block_id,
        char_start=start,
        char_end=start + len(quote),
    )


def _allocate_scores(raw: dict[str, float], caps: dict[str, int]) -> dict[str, int]:
    """按最大余数法把浮点维度分摊成整数，避免四舍五入后总分撞车。"""
    clipped = {key: max(0.0, min(float(caps[key]), value)) for key, value in raw.items()}
    base = {key: int(value) for key, value in clipped.items()}
    remainders = sorted(
        ((clipped[key] - base[key], key) for key in clipped),
        reverse=True,
    )
    target = int(round(sum(clipped.values())))
    target = max(0, min(sum(caps.values()), target))
    current = sum(base.values())
    for _, key in remainders:
        if current >= target:
            break
        if base[key] < caps[key]:
            base[key] += 1
            current += 1
    return base


def _generic_requirement(value: str) -> bool:
    return bool(re.search(r"相关岗位项目经验|可核验实践|岗位能力的可核验", value))


def _requirement_text(req: Requirement) -> str:
    requirement = req.requirement.strip()
    query = req.query.strip()
    return requirement if query.casefold() == requirement.casefold() else f"{requirement} {query}"


def _role_family(value: str) -> str:
    lowered = value.casefold()
    families = (
        ("ai_visual", r"ai\s*视觉|ai\s*绘画|comfyui.*概念|概念设计.*comfyui"),
        ("ai_business", r"ai\s*应用|ai\s*业务|业务自动化|智能化.*ai"),
        ("qa", r"测试开发|测试工程|质量工程|qa\b"),
        ("frontend", r"前端|front[ -]?end|react.*开发"),
        ("ecommerce_operations", r"商家增长运营|电商运营|商家运营|活动运营|用户增长|增长运营"),
        ("automation", r"流程自动化|rpa"),
        ("data_analysis", r"商业数据分析|数据分析|经营分析|business\s*anal"),
        ("concept_art", r"角色原画|场景原画|原画设计|游戏概念|场景概念|角色概念"),
        ("illustration", r"插画|illustrat"),
        ("visual", r"ux.*视觉|视觉设计|动画美术|美术综合|品牌视觉"),
        ("ml_platform", r"机器学习平台|ml\s*platform"),
        ("mlops", r"mlops|模型部署|模型推理|推理工程"),
        ("algorithm", r"算法|推荐|机器学习工程|搜索工程"),
        ("data_science", r"数据科学|data\s*scient"),
        ("data_engineering", r"数据工程|数仓|etl"),
        ("fullstack", r"全栈|full[ -]?stack"),
        ("sre", r"devops|sre|运维|平台工程|可靠性工程"),
        ("backend", r"后端|服务端|微服务|backend"),
        ("product", r"产品经理|产品实习|product\s*manager|产品设计"),
        ("finance", r"财务|会计|审计"),
    )
    return next((family for family, pattern in families if re.search(pattern, lowered)), "unknown")


def _role_affinity(jd: JDProfile, profile: ResumeProfile, raw: RawDoc) -> float:
    jd_family = _role_family(jd.title)
    if jd_family == "unknown":
        jd_family = _role_family(
            " ".join([*jd.responsibilities, *(x.requirement for x in jd.must_have)])
        )
    # 岗位方向以候选人自述标题为主，头部文本仅用于标题抽取失败时兜底。
    candidate_family = _role_family(profile.basic.current_title or "")
    if candidate_family == "unknown":
        candidate_family = _role_family(raw.full_text[:400])
    if jd_family == candidate_family and jd_family != "unknown":
        return 1.0
    affinity = {
        "ai_business": {
            "ai_visual": 0.78, "automation": 0.65, "visual": 0.25,
            "backend": 0.15, "concept_art": 0.12, "illustration": 0.08,
            "product": 0.35, "finance": 0.05,
        },
        "concept_art": {
            "ai_visual": 0.88, "illustration": 0.78, "visual": 0.50,
            "ai_business": 0.10, "automation": 0.08, "backend": 0.05,
            "product": 0.08, "finance": 0.03,
        },
        "backend": {
            "ml_platform": 0.82, "mlops": 0.68, "fullstack": 0.55,
            "sre": 0.45, "data_engineering": 0.28, "algorithm": 0.12,
            "data_science": 0.12, "product": 0.08,
        },
        "algorithm": {
            "ml_platform": 0.88, "mlops": 0.72, "data_science": 0.65,
            "data_engineering": 0.25, "backend": 0.10, "fullstack": 0.10,
            "sre": 0.10, "product": 0.06,
        },
        "ecommerce_operations": {
            "product": 0.45, "data_analysis": 0.42, "ai_business": 0.32,
        },
        "data_analysis": {
            "data_science": 0.68, "ecommerce_operations": 0.42,
            "algorithm": 0.38, "automation": 0.30, "product": 0.22,
        },
        "product": {
            "ecommerce_operations": 0.48, "data_analysis": 0.30,
            "ai_business": 0.35,
        },
        "frontend": {"fullstack": 0.66, "backend": 0.22, "visual": 0.18},
        "qa": {"backend": 0.42, "frontend": 0.32, "sre": 0.30},
        "sre": {"backend": 0.48, "mlops": 0.55, "data_engineering": 0.28},
    }
    if jd_family in affinity:
        return affinity[jd_family].get(candidate_family, 0.15)
    return 0.15 if candidate_family != "unknown" else 0.10


# Each tuple is one independent competency dimension.  Alternatives inside a
# dimension are interchangeable; a lone generic tool therefore cannot stand
# in for an entire role.  These concepts are derived from the JD family, never
# from a filename, directory name or evaluation label.
_ROLE_CORE_GROUPS: dict[str, tuple[tuple[str, ...], ...]] = {
    "ai_business": (
        ("大模型开发",), ("ai评测",), ("ai业务试用",),
        ("业务理解", "问题转译"), ("量化提效",),
    ),
    "ecommerce_operations": (
        ("商家增长运营",), ("电商漏斗",), ("商家调研复盘",),
        ("sql", "excel"),
    ),
    "data_analysis": (
        ("sql",), ("python",), ("tableau", "power bi", "bi 看板"),
        ("统计实验",), ("分析闭环",),
    ),
    "backend": (
        ("java生态",), ("后端数据层",), ("分布式组件",),
        ("后端工程质量",),
    ),
    "product": (
        ("产品文档原型",), ("用户研究",), ("产品交付",),
        ("产品边界迭代",),
    ),
    "concept_art": (
        ("美术基础",), ("原画作品集",), ("原画工业流程",),
        ("原画协作迭代",),
    ),
    "frontend": (
        ("前端基础",), ("react工程",), ("前端质量",),
    ),
    "qa": (
        ("测开基础",), ("测试分析",), ("测试自动化",),
        ("质量工程",),
    ),
    "sre": (
        ("sre基础",), ("容器交付",), ("可观测性",),
        ("稳定性治理", "基础设施自动化"),
    ),
    "algorithm": (
        ("算法工具",), ("推荐搜索建模",), ("推荐训练方法",),
        ("推荐评测",),
    ),
}


def _jd_role_family(jd: JDProfile) -> str:
    family = _role_family(jd.title)
    if family != "unknown":
        return family
    return _role_family(
        " ".join([*jd.responsibilities, *(item.requirement for item in jd.must_have)])
    )


def role_core_evidence(jd: JDProfile, text: str) -> tuple[float, int, list[str]]:
    """Return independent core-group coverage for the JD's role family."""
    evidence_text = _candidate_evidence_text(text)
    groups = _ROLE_CORE_GROUPS.get(_jd_role_family(jd), ())
    if not groups:
        return 0.0, 0, []
    values: list[float] = []
    labels: list[str] = []
    for alternatives in groups:
        value = max(_term_support(evidence_text, term) for term in alternatives)
        values.append(value)
        if value > 0:
            labels.append(alternatives[0])
    return sum(values) / len(values), sum(value >= 1.0 for value in values), labels


_AI_WORK_SAMPLE_OUTPUT = re.compile(
    r"(?:"
    r"(?:搭建|自建|编写|开发|实现|完成|制作|设计|整理|附|提供|开源|发布)"
    r".{0,55}(?:agent|智能体|prompt(?:\s*模板)?|自动化脚本|ai\s*脚本|"
    r"大模型.{0,12}脚本|代码仓库|github|dify.{0,12}工作流|"
    r"comfyui.{0,20}(?:工作流|流程|节点)|多模态模型工作流|分享文章|协作过程记录)"
    r"|(?:agent|智能体|prompt(?:\s*模板)?|自动化脚本|ai\s*脚本|"
    r"代码仓库|github|dify.{0,12}工作流|comfyui.{0,20}(?:工作流|流程|节点)|"
    r"多模态模型工作流|分享文章|协作过程记录)"
    r".{0,35}(?:原型|导出|源码|仓库|附件|作品|完成|搭建|自建|编写|开发|发布)"
    r")",
    re.I | re.S,
)
_AI_WORK_SAMPLE_REPRODUCIBLE = re.compile(
    r"代码仓库|github|源码|导出(?:文件|包)?|工作流\s*json|json\s*(?:schema|输出校验)|"
    r"运行说明|安装包|参数说明|节点说明|示例数据|课程样例|演示视频|"
    r"prompt\s*(?:v?\d|迭代|对比|变更记录)|完整过程记录",
    re.I,
)
_AI_WORK_SAMPLE_VALIDATION = re.compile(
    r"评测集|测试表|失败(?:案例|样例)|局限说明|\d+\s*(?:条|次|张).{0,20}(?:评测|测试|样例|记录)|"
    r"(?:评测|测试|试用|抽查).{0,25}\d+|供\s*\d+\s*名.{0,10}复现",
    re.I,
)
_AI_WORK_SAMPLE_EXPLICIT_ABSENCE = re.compile(
    r"(?:没有|无|无法提供|不含|尚未).{0,18}(?:ai\s*(?:项目|作品|工作流)|"
    r"agent|prompt\s*(?:模板|工作流)|模型\s*api)|"
    r"(?:ai\s*绘画|ai\s*生图|midjourney|stable diffusion).{0,18}"
    r"(?:仅|只).{0,10}(?:灵感|参考|入门)",
    re.I,
)


def requires_ai_work_sample(jd: JDProfile) -> bool:
    """Whether the JD explicitly makes an AI work sample a resume gate."""
    text = " \n".join(
        [jd.title, *jd.responsibilities, *(item.requirement for item in jd.must_have)]
    )
    return bool(
        re.search(r"ai\s*实战产出.{0,12}硬性|硬性.{0,12}ai\s*(?:能力)?作品", text, re.I)
        or re.search(
            r"投递时.{0,35}(?:agent|prompt\s*模板|自动化脚本|github|分享文章|协作.*过程记录)",
            text,
            re.I | re.S,
        )
    )


def assess_ai_work_sample(text: str) -> tuple[bool, float, list[str]]:
    """Assess a concrete, inspectable AI output without rewarding AI buzzwords.

    A qualifying sample needs an authored deliverable plus reproducibility or
    validation evidence. This excludes merely trying an image generator or an
    abandoned one-off model experiment.
    """
    compact = re.sub(r"[ \t\r\n]+", " ", text).casefold()
    output = bool(_AI_WORK_SAMPLE_OUTPUT.search(compact))
    reproducible = bool(_AI_WORK_SAMPLE_REPRODUCIBLE.search(compact))
    validated = bool(_AI_WORK_SAMPLE_VALIDATION.search(compact))
    absence = bool(_AI_WORK_SAMPLE_EXPLICIT_ABSENCE.search(compact))
    # A nearby negative sentence can contain the same keywords as a deliverable
    # (for example "未记录 Prompt 或评测过程"). In that case require an
    # independently reproducible attachment. This still accepts a submitted
    # script/repository when the candidate separately says they have not built
    # an Agent, while rejecting an AI inspiration-only portfolio.
    passed = (
        output
        and (reproducible or validated)
        and not (absence and not reproducible)
    )
    signals = [
        label
        for label, present in (
            ("authored_output", output),
            ("reproducible_material", reproducible),
            ("validation_record", validated),
            ("explicit_absence", absence),
        )
        if present
    ]
    quality = min(1.0, 0.55 * output + 0.25 * reproducible + 0.20 * validated)
    return passed, quality, signals


def recommendation_evidence_flags(
    jd: JDProfile, text: str, score_value: int, strong_core_count: int
) -> tuple[bool, bool, bool]:
    """Build shared recommendation flags for the scorer and Checker."""
    del strong_core_count  # kept for API compatibility with stored/checker callers
    evidence_text = _candidate_evidence_text(text)
    work_sample_required = requires_ai_work_sample(jd)
    work_sample_pass, _, _ = assess_ai_work_sample(evidence_text)
    core_coverage, core_group_count, _ = role_core_evidence(jd, evidence_text)
    if work_sample_required:
        core_evidence_pass = work_sample_pass
        # The JD explicitly accepts many output forms. A grounded sample can
        # therefore enter manual verification despite modest lexical coverage.
        # This is an evidence gate rather than a score shortcut: the authored
        # deliverable must also include reproducibility or validation material.
        allow_evidence_review = work_sample_pass
    else:
        has_role_model = bool(_ROLE_CORE_GROUPS.get(_jd_role_family(jd)))
        core_evidence_pass = (
            not has_role_model
            or (core_coverage >= 0.50 and core_group_count >= 2)
        )
        allow_evidence_review = (
            score_value >= load_scoring_policy().interview_no
            and (not has_role_model or core_coverage >= 0.55)
            and (not has_role_model or core_group_count >= 2)
        )
    return core_evidence_pass, allow_evidence_review, work_sample_required


def score(jd: JDProfile, profile: ResumeProfile, evidence: list[Evidence], raw: RawDoc) -> MatchResult:
    policy = load_scoring_policy()
    evidence_text = _candidate_evidence_text(raw.full_text)
    reasons: list[MatchReason] = []
    levels: list[float] = []
    strengths: list[float] = []
    coverages: list[float] = []
    scored_requirements: list[Requirement] = []

    for req in jd.must_have + jd.nice_to_have:
        terms = _requirement_terms(_requirement_text(req))
        candidates = [item for item in evidence if item.requirement_id == req.id]
        support = {term: _term_support(evidence_text, term) for term in terms}
        coverage = sum(support.values()) / max(1, len(terms))
        hit_terms = [term for term in terms if support[term] > 0]
        miss_terms = [term for term in terms if term not in hit_terms]
        positive_hits = sum(_term_occurrences(evidence_text, term)[0] > 0 for term in terms)
        best = _pick_evidence(candidates, hit_terms)
        evidence_ref = source_for(raw, best.quote) if best else source_for(raw)
        # 召回片段都不含命中词时，改用原文中含命中词的片段展示。
        if hit_terms and (
            evidence_ref is None or _term_hits_in(evidence_ref.quote, hit_terms) == 0
        ):
            fallback = _fallback_source_for_hits(raw, hit_terms)
            if fallback is not None:
                evidence_ref = fallback
        quality_source = best if best and _term_hits_in(best.quote, hit_terms) > 0 else None
        ev_quality = _evidence_quality(quality_source)
        generic = _generic_requirement(req.requirement)
        strength = 0.0 if generic else min(1.0, 0.85 * coverage + 0.15 * ev_quality)
        if generic:
            verdict = "none"
        elif coverage >= 0.72 and positive_hits >= min(2, len(terms)):
            verdict = "strong"
        elif coverage >= 0.38:
            verdict = "partial"
        elif coverage > 0:
            verdict = "weak"
        else:
            verdict = "none"
        if not generic:
            levels.append({"strong": 1.0, "partial": 0.6, "weak": 0.3, "none": 0.0}[verdict])
            strengths.append(strength)
            coverages.append(coverage)
            scored_requirements.append(req)
        reason = (
            "none：通用兜底要求不参与评分" if generic else
            f"{verdict}：直接证据命中 {len(hit_terms)}/{len(terms)}，覆盖度 {coverage:.2f}"
        )[:200]
        reasons.append(
            MatchReason(
                requirement_id=req.id,
                verdict=verdict,
                reason=reason,
                evidence=evidence_ref,
                hit_terms=hit_terms,
                miss_terms=miss_terms,
            )
        )

    weights = policy.weights
    avg_strength = sum(strengths) / max(1, len(strengths))
    avg_coverage = sum(coverages) / max(1, len(coverages))

    jd_terms = {
        term
        for req in scored_requirements
        for term in _requirement_terms(_requirement_text(req))
    }
    technical_terms = [
        term for term in jd_terms
        if term in _TERM_ALIASES
        or term in {skill.casefold() for skill in SKILLS}
        or term in _DOMAIN_KEYWORDS
    ]
    technical_coverage = (
        sum(_term_support(evidence_text, term) for term in technical_terms)
        / max(1, len(technical_terms))
    )
    core_coverage, core_group_count, _ = role_core_evidence(jd, evidence_text)
    has_role_model = bool(_ROLE_CORE_GROUPS.get(_jd_role_family(jd)))
    technical_signal = (
        0.72 * core_coverage + 0.28 * technical_coverage
        if has_role_model else technical_coverage
    )
    role_affinity = _role_affinity(jd, profile, raw)
    relevance = (
        0.35 * avg_coverage + 0.50 * core_coverage + 0.15 * role_affinity
        if has_role_model else 0.65 * avg_coverage + 0.35 * role_affinity
    )

    highlights = [
        item for exp in profile.experiences for item in (exp.highlights or [])
    ]
    years = float(profile.basic.years_of_experience or 0)
    min_years = float(jd.hard_constraints.min_years or 0)
    if "实习" in jd.title and min_years == 0:
        # 实习岗看重可核验实践而非累计正式工龄。半年实习或三条项目成果均可
        # 达到经验维度上限；后续仍乘岗位相关性，避免无关项目靠数量抬分。
        duration_ratio = min(1.0, years / 0.5)
        practice_ratio = min(1.0, len(highlights) / 3)
        year_ratio = max(duration_ratio, practice_ratio)
    else:
        year_target = min_years if min_years > 0 else 3.0
        year_ratio = min(1.0, years / year_target)
    experience_ratio = year_ratio * (0.20 + 0.80 * relevance)

    metric_hits = sum(
        1
        for item in highlights
        if re.search(r"\d+\s*%|\d+(\.\d+)?\s*倍|[提升降低增长减少]\s*\d+", item.text)
    )
    highlight_chars = sum(len(item.text) for item in highlights)
    if not highlights:
        base_impact = 0.0
    else:
        base_impact = min(
            1.0,
            0.28
            + 0.14 * min(5, len(highlights))
            + 0.14 * min(3, metric_hits)
            + 0.0007 * min(400, highlight_chars),
        )

    edu_ratio = 0.8 if profile.basic.highest_education != "未提及" else 0.2
    required_degree = jd.hard_constraints.degree
    if required_degree:
        order = ["高中及以下", "大专", "本科", "硕士", "博士"]
        have = profile.basic.highest_education or "未提及"
        if have in order and required_degree in order:
            if order.index(have) < order.index(required_degree):
                edu_ratio = 0.25
            else:
                edu_ratio = 1.0

    raw_scores = {
        "hard_skills": weights["hard_skills"]
        * (0.72 * technical_signal + 0.28 * avg_coverage),
        "experience": weights["experience"] * experience_ratio,
        "project_impact": weights["project_impact"] * base_impact * (0.15 + 0.85 * relevance),
        "role_domain": weights["role_domain"]
        * (
            0.65 * core_coverage + 0.25 * role_affinity + 0.10 * avg_coverage
            if has_role_model else 0.70 * role_affinity + 0.30 * avg_coverage
        ),
        "education": weights["education"] * edu_ratio,
        "bonus": weights["bonus"]
        * relevance
        * (0.45 * avg_strength + 0.35 * technical_signal
           + 0.20 * min(1.0, metric_hits / 2)),
    }
    earned = _allocate_scores(raw_scores, weights)
    dims = [
        DimensionScore(dimension=key, earned=earned[key], max=weights[key])
        for key in (
            "hard_skills",
            "experience",
            "project_impact",
            "role_domain",
            "education",
            "bonus",
        )
    ]
    total = max(0, min(100, sum(item.earned for item in dims)))
    years_ok = (
        jd.hard_constraints.min_years is None
        or profile.basic.years_of_experience >= jd.hard_constraints.min_years
    )
    degree_ok = degree_satisfies(
        profile.basic.highest_education, jd.hard_constraints.degree
    )
    hard_constraints_pass = years_ok and degree_ok
    core_evidence_pass, allow_evidence_review, work_sample_required = (
        recommendation_evidence_flags(
            jd, evidence_text, total, core_group_count
        )
    )
    recommend = recommendation(
        policy,
        total,
        hard_constraints_pass,
        core_evidence_pass,
        allow_evidence_review,
    )
    if recommend:
        if total >= policy.interview_yes:
            reason = (
                f"依据 {policy.version}：分数 {total} 达到推进阈值，"
                "硬约束与核心证据门槛通过"
            )
        elif work_sample_required:
            reason = (
                f"依据 {policy.version}：AI 实战作品硬门槛通过；分数 {total} "
                "进入补充面试，重点核验业务迁移与真实落地能力"
            )
        else:
            reason = (
                f"依据 {policy.version}：分数 {total} 处于灰区，但核心强证据充足"
            )
    elif not hard_constraints_pass:
        parts: list[str] = []
        if not years_ok:
            parts.append(
                f"年限不足（{profile.basic.years_of_experience} < {jd.hard_constraints.min_years}）"
            )
        if not degree_ok:
            parts.append(
                f"学历未达门槛（有 {profile.basic.highest_education}，要求 ≥ {jd.hard_constraints.degree}）"
            )
        reason = f"依据 {policy.version}：分数 {total}，但硬约束未通过——" + "；".join(parts)
    elif not core_evidence_pass:
        reason = (
            f"依据 {policy.version}：未提供可核验的 AI 实战作品，"
            "不满足 JD 明确的硬性投递要求"
        )
    elif total < policy.interview_no:
        reason = f"依据 {policy.version}：分数 {total} 低于暂不建议阈值 {policy.interview_no}"
    else:
        reason = (
            f"依据 {policy.version}：分数 {total} 处于灰区 "
            f"[{policy.interview_no},{policy.interview_yes})，强证据不足"
        )
    return MatchResult(
        score=total,
        dimension_scores=dims,
        reasons=reasons,
        missing_requirements=[
            req.requirement
            for req, level in zip(scored_requirements, levels)
            if level == 0
        ] + (["可核验的 AI 实战作品（硬性）"] if work_sample_required and not core_evidence_pass else []),
        recommend_interview=recommend,
        recommendation_reason=reason,
        scoring_policy_version=policy.version,
    )
def _question_sources(raw: RawDoc) -> list[SourceRef]:
    """提取适合出题的精确原文片段，避免把整页文本绑定到每一道题。"""
    sources: list[SourceRef] = []
    seen: set[str] = set()

    def push(block: Any, local_start: int, local_end: int) -> None:
        value = block.text[local_start:local_end]
        leading = len(value) - len(value.lstrip())
        value = value.strip()
        local_start += leading
        if (
            len(value) < 4
            or _is_edu_only_block(value)
            or _is_resume_section_heading(value)
        ):
            return
        if len(value) > 180:
            value = value[:180].rstrip()
        if value in seen:
            return
        seen.add(value)
        start = block.char_start + local_start
        sources.append(SourceRef(
            quote=value,
            block_id=block.block_id,
            char_start=start,
            char_end=start + len(value),
        ))

    # 第一遍优先提取“主导/实现/提升/Led/Improved”等可深挖的完整主张句。
    for block in raw.blocks:
        for sentence in re.finditer(r"[^。！？!?；;\n]+[。！？!?；;]?", block.text):
            if _has_positive_claim(sentence.group()):
                # 保留完整句，不能从动作词开始截断，否则会丢掉主语、职责边界
                # 或“不/未”等否定词，把原文含义反转。
                push(block, sentence.start(), sentence.end())

    # 技能栏也是有效证据，应与成果主张共同覆盖，避免十道题都绑定同一句经历。
    for block in raw.blocks:
        skill_count = sum(skill.lower() in block.text.lower() for skill in SKILLS)
        if skill_count >= 2 or re.search(r"技能|技术栈|skills?\s*[:：]", block.text, re.I):
            push(block, 0, len(block.text))

    # 仍无可用证据时，再使用普通非教育、非联系方式句兜底。
    if not sources:
        for block in raw.blocks:
            if re.search(r"@|(?:联系方式|电话|手机)\s*[:：]", block.text, re.I):
                continue
            for sentence in re.finditer(r"[^。！？!?；;\n]+[。！？!?；;]?", block.text):
                push(block, sentence.start(), sentence.end())

    return sources


_REUSABLE_FOCUS_THEMES: tuple[tuple[re.Pattern[str], tuple[str, str]], ...] = (
    (re.compile(r"指标|数据|量化|基线|口径|效果|结果"), ("指标口径与验证", "量化结果与证据")),
    (re.compile(r"职责|贡献|分工|协作|主导"), ("个人职责边界", "团队协作与贡献")),
    (re.compile(r"选型|决策|权衡|替代|方案"), ("关键决策依据", "方案权衡与替代路径")),
    (re.compile(r"风险|兜底|异常|故障|复盘|回滚"), ("风险识别与处置", "复盘改进与兜底机制")),
    (re.compile(r"业务|需求|流程|落地|用户"), ("业务问题抽象", "落地过程与实际成效")),
    (re.compile(r"验证|测试|评估|实验"), ("验证方法与判定标准", "证据质量与适用边界")),
    (re.compile(r"学习|迁移|迭代|反馈"), ("学习迁移过程", "反馈吸收与迭代改进")),
)


def _abstract_case_focus(case: dict) -> list[str]:
    """把旧案例内容收敛为通用考察主题，避免传播候选人专属事实。"""
    text = " ".join([
        str(case.get("question") or ""),
        *(str(item) for item in (case.get("focus_points") or [])),
    ])
    focus: list[str] = []
    for pattern, labels in _REUSABLE_FOCUS_THEMES:
        if pattern.search(text):
            focus.extend(labels)
        if len(focus) >= 2:
            break
    return list(dict.fromkeys(focus))[:2] or ["事实复盘与个人行动", "可核验结果与改进"]


def _safe_case_rubric(case: dict) -> list[dict]:
    """只接受不含专属名称、引号或量化事实的通用评分标准。"""
    raw_rubric = case.get("scoring_rubric")
    if not isinstance(raw_rubric, list) or len(raw_rubric) != 4:
        return [item.model_dump() for item in DEFAULT_RUBRIC]
    criteria = " ".join(
        str(item.get("criteria") or "")
        for item in raw_rubric if isinstance(item, dict)
    )
    if (
        re.search(r"[‘’“”\"]|\d{2,}|%|有限公司|公司|候选人姓名", criteria)
        or len(criteria) > 360
        or not _looks_chinese(criteria)
    ):
        return [item.model_dump() for item in DEFAULT_RUBRIC]
    return _normalize_rubric(raw_rubric)


def prepare_reusable_question_patterns(cases: list[dict] | None) -> list[dict]:
    """把数据库案例转换为可安全进入生成上下文的岗位内通用范式。"""
    patterns: list[dict] = []
    for case in (cases or [])[:3]:
        if not isinstance(case, dict) or not case.get("case_id"):
            continue
        difficulty = str(case.get("difficulty") or "medium")
        patterns.append({
            "case_id": str(case["case_id"]),
            "category": (
                str(case.get("category"))
                if str(case.get("category")) in VALID_CATEGORIES
                else "resume_deep_dive"
            ),
            "focus_points": _abstract_case_focus(case),
            "difficulty": difficulty if difficulty in VALID_DIFFICULTY else "medium",
            "scoring_rubric": _safe_case_rubric(case),
            "expected_minutes": case.get("expected_minutes"),
        })
    return patterns


def _adapt_reusable_cases(
    qset: QuestionSet, raw: RawDoc, reusable_cases: list[dict] | None,
) -> QuestionSet:
    """将人工认可案例重写为绑定当前简历证据的新题，而非复制旧题。"""
    if not reusable_cases:
        return qset
    sources = _question_sources(raw) or [source_for(raw)]
    questions_out = list(qset.questions)
    used_indexes: set[int] = set()

    def anchor(source: SourceRef) -> str:
        lines = [line.strip() for line in source.quote.splitlines() if len(line.strip()) >= 4]
        return (lines[0] if lines else source.quote.strip())[:72]

    for case in reusable_cases[:3]:
        if not isinstance(case, dict):
            continue
        category = str(case.get("category") or "")
        candidates = [
            index for index, question in enumerate(questions_out)
            if index not in used_indexes and question.category == category
        ]
        if not candidates:
            candidates = [index for index in range(len(questions_out)) if index not in used_indexes]
        if not candidates:
            break
        index = candidates[0]
        base = questions_out[index]
        pattern_text = " ".join([
            str(case.get("question") or ""),
            *(str(item) for item in (case.get("focus_points") or [])),
        ])
        pattern_terms = _question_terms(pattern_text)
        src = max(
            sources,
            key=lambda item: (
                len(pattern_terms & _question_terms(item.quote)),
                int(_has_positive_claim(item.quote)),
                len(item.quote),
            ),
        )
        focus = _abstract_case_focus(case)
        focus_summary = "、".join(focus)
        if base.category == "system_design":
            rewritten = (
                f"假设需要在当前岗位中进一步应用简历原文‘{anchor(src)}’体现的能力，"
                f"请围绕“{focus_summary}”设计可验证方案，说明步骤、指标、风险与人工兜底；"
                "这是假设场景，不代表你已经做过。"
            )
        elif base.category == "gap_validation":
            rewritten = (
                f"当前简历原文‘{anchor(src)}’尚未说明“{focus_summary}”的完整证据。"
                "请补充最接近的真实案例、个人行动和可核验结果；若没有，请明确说明。"
            )
        else:
            rewritten = (
                f"基于当前简历原文‘{anchor(src)}’，请围绕“{focus_summary}”复盘具体背景、"
                "个人行动、验证结果与后续改进；回答必须以该经历为准。"
            )
        difficulty = str(case.get("difficulty") or base.difficulty)
        if difficulty not in VALID_DIFFICULTY:
            difficulty = base.difficulty
        try:
            minutes = min(15, max(3, int(case.get("expected_minutes") or base.expected_minutes)))
        except (TypeError, ValueError):
            minutes = base.expected_minutes
        adapted = base.model_copy(update={
            "question": rewritten,
            "focus_points": focus,
            "difficulty": difficulty,
            "scoring_rubric": [RubricLevel.model_validate(item) for item in _safe_case_rubric(case)],
            "source": src,
            "expected_minutes": minutes,
        })
        if question_source_relevant(adapted.question, adapted.focus_points, src.quote):
            questions_out[index] = adapted
            used_indexes.add(index)

    return qset.model_copy(update={"questions": questions_out})


def questions(
    jd: JDProfile, raw: RawDoc, reusable_cases: list[dict] | None = None,
) -> QuestionSet:
    qs: list[InterviewQuestion] = []
    sources = _question_sources(raw)
    if not sources:
        sources = [source_for(raw)]

    def anchor(source: SourceRef) -> str:
        lines = [line.strip() for line in source.quote.splitlines() if len(line.strip()) >= 4]
        value = lines[0] if lines else source.quote.strip()
        return value[:72]

    def jd_excerpt(text: str, limit: int = 80) -> str:
        """生成适合嵌入题目的 JD 摘要，避免截断英文单词或半个分句。"""
        value = re.sub(r"\s+", " ", text).strip()
        if len(value) <= limit:
            return value
        prefix = value[:limit]
        boundaries = [match.end() for match in re.finditer(r"[，。；！？、,;!?]", prefix)]
        natural = [position for position in boundaries if position >= limit // 2]
        if natural:
            prefix = prefix[:natural[-1]]
        else:
            spaces = [match.start() for match in re.finditer(r"\s+", prefix)]
            if spaces and spaces[-1] >= limit // 2:
                prefix = prefix[:spaces[-1]]
            else:
                while prefix and prefix[-1].isascii() and prefix[-1].isalnum():
                    prefix = prefix[:-1]
        return prefix.rstrip("，,；;：: " ) + "…"

    claim_sources = [source for source in sources if _has_positive_claim(source.quote)]
    skill_sources = [
        source for source in sources
        if sum(skill.lower() in source.quote.lower() for skill in SKILLS) >= 2
        or re.search(r"技能|技术栈|skills?\s*[:：]", source.quote, re.I)
    ]
    claim = claim_sources[0] if claim_sources else sources[0]
    skill = skill_sources[0] if skill_sources else sources[-1]
    claim_text = claim.quote
    metric = re.search(r"(?:提升|降低|增长|减少)?\s*\d+(?:\.\d+)?%", claim_text)
    role = _first_positive_claim_match(
        claim_text, re.compile(r"主导|负责|参与|实现|设计|开发|搭建|优化")
    )
    action = next(
        (term for term in ["压测", "灰度", "回滚", "离线评估", "上线验证", "自动化测试", "接口", "页面"] if term in claim_text),
        None,
    )

    entries: list[tuple[str, str, list[str], SourceRef, str | None]] = []
    if metric:
        entries.append((
            "resume_deep_dive",
            f"简历原文提到‘{anchor(claim)}’。其中“{metric.group().strip()}”的基线、统计口径、测量周期和对照条件分别是什么？",
            ["指标口径与基线", "测量方法与可核验证据"], claim, None,
        ))
    else:
        entries.append((
            "resume_deep_dive",
            f"简历原文提到‘{anchor(claim)}’。请按背景、目标、行动和结果复盘这项工作，并指出哪些结果可以现场核验？",
            ["事实复盘", "结果证据"], claim, None,
        ))
    if role:
        entries.append((
            "resume_deep_dive",
            f"简历原文写到‘{anchor(claim)}’。这里的“{role.group()}”具体覆盖哪些个人职责，哪些由团队其他成员承担，你做了哪些关键决策？",
            ["个人职责边界", "团队分工与关键决策"], claim, None,
        ))
    else:
        entries.append((
            "resume_deep_dive",
            f"围绕简历原文‘{anchor(claim)}’，请区分你的个人贡献、团队协作和最终交付物？",
            ["个人贡献", "团队协作与交付物"], claim, None,
        ))
    if action:
        entries.append((
            "resume_deep_dive",
            f"原文明确提到‘{anchor(claim)}’。请深入说明“{action}”的目标、具体步骤、判定标准以及当时得到的结论？",
            [f"{action}实施过程", "判定标准与结论"], claim, None,
        ))
    else:
        entries.append((
            "resume_deep_dive",
            f"基于原文‘{anchor(claim)}’，当时最难验证的技术判断是什么，你用哪些事实排除了其他解释？",
            ["技术判断依据", "验证过程"], claim, None,
        ))
    entries.append((
        "resume_deep_dive",
        f"简历技能证据为‘{anchor(skill)}’。请选择其中你实际使用最深入的一项技术，结合一个具体任务说明选型原因、使用边界和替代方案；不要只介绍概念。",
        ["技能的真实使用深度", "选型边界与替代方案"], skill, None,
    ))

    requirements = jd.must_have or [Requirement(id="m1", requirement="相关岗位项目经验", weight=20, query="相关项目经验")]

    def source_for_requirement(requirement: Requirement, offset: int) -> tuple[SourceRef, list[str]]:
        req_text = (requirement.requirement + " " + requirement.query).lower()
        terms = [
            term for term in [*SKILLS, *_DOMAIN_KEYWORDS, "业务", "作品", "原型", "落地", "评估", "测试"]
            if term.lower() in req_text
        ]
        ranked = sorted(
            sources,
            key=lambda source: sum(_term_support(source.quote, term) for term in terms),
            reverse=True,
        )
        best = ranked[0] if ranked else sources[offset % len(sources)]
        hits = [term for term in terms if _term_support(best.quote, term) > 0]
        return best, hits

    for offset, requirement in enumerate(requirements[:3]):
        src, hits = source_for_requirement(requirement, offset)
        req_label = jd_excerpt(requirement.requirement, 80)
        if hits:
            question = (
                f"岗位核心要求是“{req_label}”，简历证据为‘{anchor(src)}’。"
                f"请用一个真实案例说明你如何运用其中的“{hits[0]}”完成任务，并给出可核验的产出与局限。"
            )
            focus = [f"岗位要求{offset + 1}的证据对应", "真实产出与局限"]
        else:
            question = (
                f"岗位要求“{req_label}”，但当前简历仅显示‘{anchor(src)}’，未体现该要求的直接证据。"
                "如果你有最接近的真实经历，请说明具体行动和产出；如果没有，请明确说明，不要假设自己做过。"
            )
            focus = [f"岗位要求{offset + 1}的缺口核实", "最接近的真实证据"]
        entries.append(("jd_core", question, focus, src, requirement.id))

    scenarios = jd.responsibilities[:2] or [item.requirement for item in requirements[:2]]
    while len(scenarios) < 2:
        scenarios.append("完成与岗位相关的真实业务任务并验证结果")
    for offset, scenario in enumerate(scenarios[:2]):
        src = skill if offset == 0 else claim
        entries.append((
            "system_design",
            f"假设岗位需要“{jd_excerpt(scenario, 80)}”。以简历中的‘{anchor(src)}’为已有能力起点，请设计一份可在两周内验证的方案，说明输入、关键步骤、成功指标、风险和人工兜底；这是假设场景，不代表你已经做过。",
            [f"假设场景{offset + 1}的方案设计", "成功指标、风险与人工兜底"],
            src, requirements[offset % len(requirements)].id,
        ))

    gap_req = requirements[3] if len(requirements) > 3 else requirements[-1]
    gap_src, _ = source_for_requirement(gap_req, 3)
    entries.append((
        "gap_validation",
        f"简历原文‘{anchor(gap_src)}’尚未说明岗位要求“{jd_excerpt(gap_req.requirement, 80)}”的证据。请提供一个可核验的作品、数据或现场任务方案；若确实没有相关经历，请直接说明。",
        ["关键缺口确认", "可核验证据或现场任务"], gap_src, gap_req.id,
    ))

    for index, (category, question, focus, src, requirement_id) in enumerate(entries[:10], 1):
        req_id = requirement_id or requirements[(index - 1) % len(requirements)].id
        qs.append(InterviewQuestion(
            id=f"q{index:02d}",
            category=category,
            question=question,
            focus_points=focus,
            difficulty="hard" if category == "system_design" else "medium",
            scoring_rubric=list(DEFAULT_RUBRIC),
            source=src,
            jd_requirement_ids=[req_id],
            expected_minutes=8 if category == "system_design" else 6,
        ))
    counts=Counter(x.category for x in qs)
    coverage=QuestionCoverage(
        resume_deep_dive=counts["resume_deep_dive"],
        jd_core=counts["jd_core"],
        system_design=counts["system_design"],
        gap_validation=counts["gap_validation"],
        total=len(qs),
    )
    return _adapt_reusable_cases(
        QuestionSet(questions=qs, coverage=coverage), raw, reusable_cases,
    )
_CLAIM_HINT = re.compile(
    r"负责|参与|主导|提升|降低|优化|实现|设计|搭建|研发|开发|完成|推动|%|吞吐|延迟|准确率|召回"
    r"|led|developed|built|designed|implemented|improved|optimized|increased|reduced",
    re.I,
)
_EDU_OR_META = re.compile(
    r"学士|硕士|博士|本科|大专|大学|学院|高中|专业|软件工程|计算机|学历|毕业|入学"
)


def _claim_is_negated(text: str, match: re.Match[str]) -> bool:
    """判断动作词是否被同一分句中的否定或职责转移修饰。"""
    before = text[max(0, match.start() - 40):match.start()]
    before = re.split(r"[\n。！？!?；;，,]", before)[-1]
    after = text[match.end():match.end() + 30]
    after = re.split(r"[\n。！？!?；;，,]", after)[0]
    return bool(
        _NEGATIVE_PREFIX.search(before)
        or re.match(r"^.{0,12}(?:未|不|没有|无|由.+负责)", after, re.I)
    )


def _has_positive_claim(text: str) -> bool:
    """仅把未被否定的成果/职责动作视为可深挖主张。"""
    return any(not _claim_is_negated(text, match) for match in _CLAIM_HINT.finditer(text))


def _first_positive_claim_match(
    text: str, pattern: re.Pattern[str]
) -> re.Match[str] | None:
    return next(
        (match for match in pattern.finditer(text) if not _claim_is_negated(text, match)),
        None,
    )


def _is_edu_only_block(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    if re.fullmatch(r"[\d./\-\s至到~—]+", cleaned):
        return True
    return bool(_EDU_OR_META.search(cleaned) and not _CLAIM_HINT.search(cleaned))


def _is_claim_block(text: str) -> bool:
    """兜底引文应指向可追问的经历/项目陈述，而非教育或纯日期行。"""
    cleaned = text.strip()
    if len(cleaned) < 12:
        return False
    if _is_edu_only_block(cleaned):
        return False
    return bool(_CLAIM_HINT.search(cleaned))


def followups(raw: RawDoc) -> FollowUpSet:
    sources: list[SourceRef] = []
    seen: set[str] = set()

    def _push(quote: str, block_id: str | None, start: int) -> None:
        clipped = quote[:180]
        if len(clipped) < 4 or clipped in seen:
            return
        seen.add(clipped)
        sources.append(
            SourceRef(
                quote=clipped,
                block_id=block_id,
                char_start=start,
                char_end=start + len(clipped),
            )
        )

    for block in raw.blocks:
        if _is_claim_block(block.text):
            _push(block.text, block.block_id, block.char_start)

    # 主张块不足时，在全文上滑动窗口，仍优先认主张句，最后才接受任意连续原文。
    width = min(80, max(4, len(raw.full_text)))
    max_start = max(0, len(raw.full_text) - 4)
    step = max(1, min(20, max_start or 1))
    for prefer_claim in (True, False):
        if len(sources) >= 3:
            break
        cursor = 0
        while cursor <= max_start and len(sources) < 3:
            quote = raw.full_text[cursor : cursor + width]
            if prefer_claim and not _is_claim_block(quote):
                cursor += step
                continue
            _push(quote, None, cursor)
            cursor += step

    if len(sources) < 3 and len(raw.full_text) >= 4:
        # 仅在仍不足时，于全文前缀上穷尽不同起止子串（避免长文 O(n^2)）。
        text = raw.full_text[:400]
        for start in range(0, max(1, len(text) - 3)):
            if len(sources) >= 3:
                break
            for end in range(start + 4, min(len(text), start + 180) + 1):
                _push(text[start:end], None, start)
                if len(sources) >= 3:
                    break

    kinds = ["ambiguous", "unverifiable", "exaggeration_risk"]
    out = []
    for i, (kind, src) in enumerate(zip(kinds, sources[:3]), 1):
        out.append(
            FollowUp(
                id=f"f{i:02d}",
                ambiguity_type=kind,
                trigger="原文缺少职责边界、验证条件或结果口径的完整说明",
                question="请补充这项陈述的时间范围、个人贡献、验证方法和可核验结果？",
                verification_target="核实陈述口径与个人贡献",
                evidence=src,
                red_flags=["无法说明口径", "无法区分团队与个人贡献"],
            )
        )
    return FollowUpSet(followups=out)
