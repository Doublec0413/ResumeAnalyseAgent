from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

class SourceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    quote: str = Field(min_length=4, max_length=400)
    block_id: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    derivation: str | None = None
    @field_validator("quote")
    @classmethod
    def no_ellipsis(cls, value: str) -> str:
        if "..." in value or "…" in value:
            raise ValueError("quote must be a continuous source span")
        return value

class RawBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")
    block_id: str; page: int | None; kind: str; text: str
    char_start: int; char_end: int; bbox: list[float] | None = None

class RawDoc(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resume_id: str; source_format: Literal["pdf", "docx"]
    page_count: int; char_count: int; text_layer_ratio: float
    full_text: str; blocks: list[RawBlock]; warnings: list[str] = []

class Basic(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None; years_of_experience: float = Field(ge=0, le=50)
    highest_education: Literal["高中及以下", "大专", "本科", "硕士", "博士", "未提及"] = "未提及"
    current_title: str | None = None; location: str | None = None; contact_present: bool = False

class Metric(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str; from_value: float | None = Field(default=None, alias="from"); to: float | None = None; unit: str | None = None

class Highlight(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str; metrics: list[Metric] = []; source: SourceRef

class Education(BaseModel):
    model_config = ConfigDict(extra="forbid")
    school: str; degree: str; major: str | None = None; start: str | None = None; end: str | None = None; source: SourceRef

class Experience(BaseModel):
    model_config = ConfigDict(extra="forbid")
    company: str; title: str | None = None; start: str | None = None; end: str | None = None
    is_current: bool = False; highlights: list[Highlight] = []; tech_stack: list[str] = []; source: SourceRef
    @model_validator(mode="after")
    def timeline(self):
        if self.start and self.end and self.end < self.start: raise ValueError("experience timeline reversed")
        return self

class Project(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str; role: str | None = None; role_confidence: float = Field(ge=0, le=1, default=0.5)
    role_evidence: SourceRef | None = None; description: str = ""; tech_stack: list[str] = []; outcome: str | None = None; source: SourceRef

class Skill(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str; normalized: str; level_claim: str | None = None; evidence_count: int = Field(ge=0); source: SourceRef

class Gap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str; detail: str; months: int | None = None

class ExtractionMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt_id: str = "extract_resume"; prompt_version: str = "v1"; model: str = "mock"
    input_tokens: int = 0; output_tokens: int = 0; unmapped_text_ratio: float = 0.0

class ResumeProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resume_id: str; basic: Basic; educations: list[Education] = []; experiences: list[Experience] = []
    projects: list[Project] = []; skills: list[Skill] = Field(default_factory=list, max_length=60)
    gaps: list[Gap] = []; extraction_meta: ExtractionMeta = ExtractionMeta()

class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str; requirement: str; weight: int = Field(ge=0); query: str

class HardConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_years: float | None = None; degree: str | None = None; location: str | None = None

class JDProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str; title: str; must_have: list[Requirement] = []; nice_to_have: list[Requirement] = []
    responsibilities: list[str] = []; hard_constraints: HardConstraints = HardConstraints()

class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str; resume_id: str; section: str; text: str; block_ids: list[str]
    char_start: int; char_end: int; token_len: int; embedding_model: str; embedding_sha: str; cache_hit: bool = False

class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: str; chunk_id: str; quote: str; block_ids: list[str]; dense_score: float = 0; bm25_score: float = 0; rrf_score: float = 0; rank: int = 1

class DimensionScore(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dimension: str; earned: int; max: int

class MatchReason(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: str
    verdict: Literal["strong", "partial", "weak", "none"]
    reason: str = Field(min_length=8, max_length=200)
    evidence: SourceRef | None = None
    hit_terms: list[str] = []
    miss_terms: list[str] = []

class MatchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    score: int = Field(ge=0, le=100); dimension_scores: list[DimensionScore]; reasons: list[MatchReason] = Field(min_length=3)
    missing_requirements: list[str]; recommend_interview: bool; recommendation_reason: str; scoring_policy_version: str

class RubricLevel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    score: Literal[0,1,2,3]; criteria: str = Field(min_length=8)

class InterviewQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str; category: Literal["resume_deep_dive","jd_core","system_design","gap_validation"]
    question: str = Field(min_length=12); focus_points: list[str] = Field(min_length=2, max_length=6)
    difficulty: Literal["easy","medium","hard"]; scoring_rubric: list[RubricLevel] = Field(min_length=4,max_length=4)
    source: SourceRef | None = None; jd_requirement_ids: list[str] = []; expected_minutes: int = Field(ge=3, le=15)
    @model_validator(mode="after")
    def rubric_complete(self):
        if {x.score for x in self.scoring_rubric} != {0,1,2,3}: raise ValueError("rubric must contain 0..3")
        return self

class QuestionCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resume_deep_dive: int = 0; jd_core: int = 0; system_design: int = 0; gap_validation: int = 0; total: int = Field(ge=10)

class QuestionSet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    questions: list[InterviewQuestion] = Field(min_length=10); coverage: QuestionCoverage
    @model_validator(mode="after")
    def counts(self):
        if len({q.id for q in self.questions}) != len(self.questions): raise ValueError("duplicate question id")
        if self.coverage.total != len(self.questions): raise ValueError("coverage total mismatch")
        for k in ("resume_deep_dive","jd_core","system_design","gap_validation"):
            if sum(q.category == k for q in self.questions) != getattr(self.coverage,k): raise ValueError("coverage mismatch")
        return self

class FollowUp(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str; ambiguity_type: Literal["ambiguous","unverifiable","exaggeration_risk"]; trigger: str = Field(min_length=8,max_length=200)
    question: str = Field(min_length=12,max_length=300); verification_target: str = Field(min_length=4,max_length=120); evidence: SourceRef; red_flags: list[str] = Field(min_length=1,max_length=5)

class FollowUpSet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    followups: list[FollowUp] = Field(min_length=3,max_length=5)
    @model_validator(mode="after")
    def unique(self):
        if len({x.id for x in self.followups}) != len(self.followups): raise ValueError("duplicate followup id")
        if any(sum(x.evidence.quote == y.evidence.quote for y in self.followups) > 2 for x in self.followups): raise ValueError("quote reused >2")
        return self

class CheckerIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    issue_id: str; target: str; type: str; severity: Literal["INFO","WARNING","ERROR"]; evidence: dict[str,Any]; suggestion: str = Field(min_length=4); repair_scope: str; repairable: bool

class RevisionFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    must_fix: list[str]; keep_unchanged: list[str]; constraints: list[str]

class CheckerReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["PASS","WARNING","FAIL"]; round: int = Field(ge=0,le=2); issues: list[CheckerIssue]
    checks: dict[str,Literal["PASS","WARNING","FAIL","SKIPPED"]]; revision_feedback: RevisionFeedback; should_retry: bool
    @model_validator(mode="after")
    def state(self):
        has_error = any(i.severity == "ERROR" for i in self.issues); repairable = any(i.severity == "ERROR" and i.repairable for i in self.issues)
        if self.status == "PASS" and (has_error or self.should_retry): raise ValueError("invalid PASS")
        if self.status == "FAIL" and self.should_retry and not repairable: raise ValueError("unrepairable retry")
        if self.round == 2 and self.should_retry: raise ValueError("retry limit")
        return self

class ReflectionRound(BaseModel):
    model_config = ConfigDict(extra="forbid")
    round: int; status: str; issue_ids: list[str] = []; changed_paths: list[str] = []; resolved_issue_ids: list[str] = []; new_issue_ids: list[str] = []

class FinalResumeAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1.0.0"] = "1.0.0"; job_id: str; resume_id: str; resume_profile: ResumeProfile; match_result: MatchResult
    question_set: QuestionSet; followup_set: FollowUpSet; checker_report: CheckerReport; reflection_history: list[ReflectionRound] = Field(max_length=3)
    status: Literal["DONE","DONE_WITH_WARNING","FAILED"]

class ResumeFailure(BaseModel):
    resume_id: str; filename: str; stage: str; code: str; message: str; retryable: bool = False

class BatchSummary(BaseModel):
    total: int; succeeded: int; failed: int; recommended: int; elapsed_ms: int

class BatchAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1.0.0"] = "1.0.0"; job: JDProfile; results: list[FinalResumeAssessment]; failures: list[ResumeFailure]; summary: BatchSummary

class SemanticJudgeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["PASS","WARNING","FAIL"]
    summary: str = Field(min_length=4,max_length=300)
    issue_targets: list[str] = []
