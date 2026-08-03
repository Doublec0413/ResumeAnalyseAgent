import re
from datetime import date


_WORK_SECTION = re.compile(
    r"(?:工作经历|职业经历|实习经历|employment|work\s+experience)", re.I
)
_NEXT_SECTION = re.compile(
    r"(?:项目经历|教育经历|专业技能|技能清单|个人项目|补充说明|"
    r"projects?|education|skills?|summary)",
    re.I,
)
_DATE_RANGE = re.compile(
    r"(20\d{2})[./-](\d{1,2})\s*(?:[-–—~至到]|\s{2,})\s*"
    r"(?:(20\d{2})[./-](\d{1,2})|至今|现在|目前|present|current)",
    re.I,
)


def _work_section(text: str) -> str:
    match = _WORK_SECTION.search(text)
    if not match:
        return ""
    tail = text[match.end() :]
    end = _NEXT_SECTION.search(tail)
    return tail[: end.start()] if end else tail


def _merged_months(ranges: list[tuple[int, int]]) -> int:
    if not ranges:
        return 0
    total = 0
    start, end = sorted(ranges)[0]
    for next_start, next_end in sorted(ranges)[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


def extract_work_years(text: str, today: date | None = None) -> float:
    """Extract employment duration without counting education or project dates.

    An explicit ``N years work experience`` statement is preferred. Otherwise only
    date ranges inside the employment section are merged, so overlapping jobs are
    not double-counted.
    """
    if re.search(r"应届生|暂无工作经验|无工作经验|零工作经验", text):
        return 0.0
    explicit = re.search(
        r"(\d+(?:\.\d+)?)\s*年(?:以上)?(?:全职)?工作经验|"
        r"(?:工作经验|从业年限)\s*[:：]?\s*(\d+(?:\.\d+)?)\s*年",
        text,
        re.I,
    )
    if explicit:
        return min(50.0, float(explicit.group(1) or explicit.group(2)))

    current = today or date.today()
    ranges: list[tuple[int, int]] = []
    for match in _DATE_RANGE.finditer(_work_section(text)):
        start = int(match.group(1)) * 12 + int(match.group(2)) - 1
        if match.group(3):
            end = int(match.group(3)) * 12 + int(match.group(4)) - 1
        else:
            end = current.year * 12 + current.month - 1
        if start <= end and end - start <= 50 * 12:
            ranges.append((start, end))
    return round(min(50.0, _merged_months(ranges) / 12.0), 1)
