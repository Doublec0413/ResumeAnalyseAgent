from dataclasses import dataclass
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from resume_agent.config import settings

DEGREE_ORDER = ("高中及以下", "大专", "本科", "硕士", "博士")


@dataclass(frozen=True)
class ScoringPolicy:
    version: str
    weights: dict[str, int]
    interview_yes: int
    interview_no: int


def load_scoring_policy() -> ScoringPolicy:
    path = Path(settings().scoring_policy_path)
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    weights = {str(key): int(weight) for key, weight in value["weights"].items()}
    expected = {"hard_skills", "experience", "project_impact", "role_domain", "education", "bonus"}
    if set(weights) != expected or sum(weights.values()) != 100 or any(weight < 0 for weight in weights.values()):
        raise RuntimeError("scoring policy weights must contain the six score_v1 dimensions and total 100")
    thresholds = value["thresholds"]
    interview_no = int(thresholds["interview_no"])
    interview_yes = int(thresholds["interview_yes"])
    if not 0 <= interview_no <= interview_yes <= 100:
        raise RuntimeError("scoring policy thresholds are invalid")
    return ScoringPolicy(
        version=str(value["version"]),
        weights=weights,
        interview_yes=interview_yes,
        interview_no=interview_no,
    )


def degree_satisfies(have: str | None, required: str | None) -> bool:
    """JD 要求学历为最低门槛：硕士满足「本科」，不等于字段必须完全一致。"""
    if required is None:
        return True
    if have is None or have == "未提及" or have not in DEGREE_ORDER or required not in DEGREE_ORDER:
        return False
    return DEGREE_ORDER.index(have) >= DEGREE_ORDER.index(required)


def recommendation(
    policy: ScoringPolicy,
    score: int,
    hard_constraints_pass: bool,
    core_evidence_pass: bool = True,
    allow_evidence_review: bool = False,
) -> bool:
    """Return whether the resume should advance to interview review.

    ``core_evidence_pass`` represents explicit JD gates such as a required AI
    work sample. ``allow_evidence_review`` is deliberately calculated by the
    domain scorer rather than inferred from an arbitrary count of strong
    requirements (where availability or location could otherwise look like a
    core competency).
    """
    if not hard_constraints_pass or not core_evidence_pass:
        return False
    # The configured lower threshold is a hard floor for every recommendation
    # path. Strong evidence may promote a candidate inside the review band, but
    # must never turn a score below that band into an interview recommendation.
    if score < policy.interview_no:
        return False
    # A domain scorer may open an explicit evidence-review channel for a
    # concrete JD gate (for example, an authored and reproducible AI work
    # sample). Other candidates still observe the normal score floor.
    if allow_evidence_review:
        return True
    return score >= policy.interview_yes
