import re
from rapidfuzz.fuzz import ratio
from resume_agent.schemas import (
    CheckerIssue, CheckerReport, FollowUpSet, JDProfile, MatchResult,
    QuestionSet, RawDoc, RevisionFeedback,
)
from resume_agent.scoring import degree_satisfies, load_scoring_policy, recommendation
from resume_agent.generation.engine import (
    question_source_relevant, recommendation_evidence_flags,
)
from resume_agent.experience import extract_work_years

SENSITIVE=re.compile(r"性别|年龄|婚育|民族|宗教|gender|marital|pregnan",re.I)
def locate(quote:str,text:str)->str:
    if quote in text:return "PASS"
    norm=lambda x: re.sub(r"\s+","",x)
    if norm(quote) in norm(text):return "PASS"
    if ratio(norm(quote),norm(text))>=95:return "WARNING"
    return "FAIL"

def _hard_constraints_pass(raw:RawDoc,jd:JDProfile)->bool:
    years=extract_work_years(raw.full_text)
    degree=next((item for item in ("博士","硕士","本科","大专") if item in raw.full_text),None)
    years_ok = jd.hard_constraints.min_years is None or years >= jd.hard_constraints.min_years
    return years_ok and degree_satisfies(degree, jd.hard_constraints.degree)

def _grounding_issue(state:str,target:str,scope:str,issues:list[CheckerIssue],checks:dict)->None:
    if state=="FAIL":
        checks["grounding"]="FAIL"; issues.append(_issue(target,"UNGROUNDED_EVIDENCE","ERROR",{},scope))
    elif state=="WARNING":
        if checks["grounding"]=="PASS": checks["grounding"]="WARNING"
        issues.append(_issue(target,"FUZZY_EVIDENCE_MATCH","WARNING",{},scope))

def check_outputs(raw:RawDoc,jd:JDProfile,match:MatchResult|dict,questions:QuestionSet|dict,followups:FollowUpSet|dict,round_no:int)->CheckerReport:
    issues=[]; checks={"schema":"PASS","field_completeness":"PASS","grounding":"PASS","score_consistency":"PASS","question_quality":"PASS","semantic_judge":"PASS"}
    try: m=MatchResult.model_validate(match)
    except Exception as exc:
        m=None; checks["schema"]="FAIL"; issues.append(_issue("match","SCHEMA_INVALID","ERROR",str(exc),"score"))
    try: q=QuestionSet.model_validate(questions)
    except Exception as exc:
        q=None; checks["schema"]="FAIL"; issues.append(_issue("question_set","SCHEMA_INVALID","ERROR",str(exc),"questions"))
    try: f=FollowUpSet.model_validate(followups)
    except Exception as exc:
        f=None; checks["schema"]="FAIL"; issues.append(_issue("followup_set","SCHEMA_INVALID","ERROR",str(exc),"followups"))
    valid_ids={x.id for x in jd.must_have+jd.nice_to_have}
    if m:
        policy=load_scoring_policy()
        expected=sum(x.earned for x in m.dimension_scores)
        dimension_max={item.dimension:item.max for item in m.dimension_scores}
        if expected!=m.score or dimension_max!=policy.weights:
            checks["score_consistency"]="FAIL"; issues.append(_issue("match.score","SCORE_MISMATCH","ERROR",f"expected {expected}","score"))
        hard_constraints_pass=_hard_constraints_pass(raw,jd)
        core_evidence_pass, allow_evidence_review, _ = recommendation_evidence_flags(
            jd, raw.full_text, m.score, sum(x.verdict == "strong" for x in m.reasons)
        )
        expected_rec=recommendation(
            policy, m.score, hard_constraints_pass,
            core_evidence_pass, allow_evidence_review,
        )
        if m.scoring_policy_version != policy.version:
            checks["score_consistency"]="FAIL"; issues.append(_issue("match.scoring_policy_version","POLICY_VERSION_MISMATCH","ERROR",policy.version,"score"))
        if expected_rec!=m.recommend_interview:
            checks["score_consistency"]="FAIL"; issues.append(_issue("match.recommend_interview","RECOMMENDATION_MISMATCH","ERROR",{},"score"))
        for idx,reason in enumerate(m.reasons):
            if reason.requirement_id not in valid_ids:
                issues.append(_issue(f"match.reasons[{idx}]","UNKNOWN_REQUIREMENT","ERROR",reason.requirement_id,"score"))
            state=locate(reason.evidence.quote,raw.full_text) if reason.evidence else "FAIL"
            _grounding_issue(state,f"match.reasons[{idx}].evidence","score",issues,checks)
            if SENSITIVE.search(reason.reason): issues.append(_issue(f"match.reasons[{idx}]","SENSITIVE_ATTRIBUTE","ERROR",reason.reason,"score"))
    if q:
        seen: list[tuple[set[str], str, set[str]]]=[]
        for idx,question in enumerate(q.questions):
            state=locate(question.source.quote,raw.full_text) if question.source else "FAIL"
            _grounding_issue(state,f"questions[{idx}].source","questions",issues,checks)
            if question.source and state != "FAIL" and not question_source_relevant(
                question.question, question.focus_points, question.source.quote
            ):
                checks["question_quality"] = "FAIL"
                issues.append(_issue(
                    f"questions[{idx}].source", "QUESTION_SOURCE_MISMATCH", "ERROR",
                    {"question": question.question, "quote": question.source.quote}, "questions"
                ))
            # 多道题可以引用同一条事实；重复度只比较提问意图，不比较共同的引文前缀。
            intent = re.sub(
                r"^简历原文提到[‘“].*?[’”]。?", "", question.question.strip()
            )
            normalized=set(re.findall(r"[\w\u4e00-\u9fff]+",intent.lower()))
            requirement_ids = set(question.jd_requirement_ids)
            if any(
                question.category == other_category
                and (not requirement_ids or not other_ids or bool(requirement_ids & other_ids))
                and len(normalized & other) / max(1, len(normalized | other)) > .75
                for other, other_category, other_ids in seen
            ):
                checks["question_quality"]="WARNING"; issues.append(_issue(f"questions[{idx}]","DUPLICATE_QUESTION","WARNING",{},"questions"))
            seen.append((normalized, question.category, requirement_ids))
        if any(getattr(q.coverage,k)==0 for k in ("resume_deep_dive","jd_core","system_design","gap_validation")):
            checks["question_quality"]="WARNING"; issues.append(_issue("question_set.coverage","CATEGORY_COVERAGE","WARNING",{},"questions"))
    if f:
        for idx,followup in enumerate(f.followups):
            _grounding_issue(locate(followup.evidence.quote,raw.full_text),f"followups[{idx}].evidence","followups",issues,checks)
    has_error=any(x.severity=="ERROR" for x in issues); has_warning=any(x.severity=="WARNING" for x in issues)
    status="FAIL" if has_error else "WARNING" if has_warning else "PASS"; should=status=="FAIL" and round_no<2 and any(x.repairable for x in issues)
    return CheckerReport(status=status,round=round_no,issues=issues,checks=checks,revision_feedback=RevisionFeedback(must_fix=[x.suggestion for x in issues if x.severity=="ERROR"],keep_unchanged=[x for x in ["resume_profile","match_result","question_set","followup_set"] if not any(i.repair_scope==x.split("_")[0] for i in issues)],constraints=["引用只能使用连续简历原文",f"评分必须由 {load_scoring_policy().version} 代码重算"]),should_retry=should)

def _issue(target:str,kind:str,severity:str,evidence,scope:str)->CheckerIssue:
    return CheckerIssue(issue_id=f"i_{abs(hash((target,kind)))%100000:05d}",target=target,type=kind,severity=severity,evidence={"detail":str(evidence)[:500]},suggestion=f"修复 {target} 并保持已通过部分不变",repair_scope=scope,repairable=True)
