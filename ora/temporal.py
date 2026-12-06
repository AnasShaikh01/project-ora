import re
from datetime import datetime, time, timedelta
import dateparser
from ora import config

_AMBIGUOUS_PATTERNS = (
    r"\bjab\s+possible\b",
    r"\bwhenever\b",
    r"\basap\b",
    r"\bsoon\b",
    r"\blater\b",
    r"\bsometime\b",
    r"\btbd\b",
    r"\bnot\s+sure\b",
    r"\bagar\s+time\s+mila\b",
    r"\bpost[- ]?(?:demo|launch|release)\b",
    r"\bnext\s+sprint\b",
    r"\bnext\s+week\b",
    r"\bnext\s+month\b",
    r"\bin\s+v\d+",
)

_DURATION_MINUTES_RE = re.compile(
    r"(?:in\s+)?(\d+)\s*(?:mins?|minutes?|मिनट)\b(?:\s*(?:mein|me|में))?",
    re.IGNORECASE,
)
_DURATION_HOURS_RE = re.compile(
    r"(?:in\s+)?(\d+)\s*(?:hrs?|hours?|ghante|ghanta|घंटे|घंटा)\b(?:\s*(?:mein|me|में))?",
    re.IGNORECASE,
)

_WEEKDAY_MAP: dict[str, int] = {
    "monday": 0,
    "mon": 0,
    "somwar": 0,
    "somvaar": 0,
    "सोमवार": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "mangalwar": 1,
    "mangalvaar": 1,
    "मंगलवार": 1,
    "wednesday": 2,
    "wed": 2,
    "budhwar": 2,
    "budhvaar": 2,
    "बुधवार": 2,
    "thursday": 3,
    "thu": 3,
    "thurs": 3,
    "guruwar": 3,
    "guruvaar": 3,
    "ब्रहस्पतिवार": 3,
    "गुरुवार": 3,
    "friday": 4,
    "fri": 4,
    "shukrawar": 4,
    "shukravaar": 4,
    "शुक्रवार": 4,
    "saturday": 5,
    "sat": 5,
    "shaniwar": 5,
    "shanivaar": 5,
    "शनिवार": 5,
    "sunday": 6,
    "sun": 6,
    "raviwar": 6,
    "ravivaar": 6,
    "रविवार": 6,
}

_WEEKDAY_ALTERNATION = "|".join(
    sorted((re.escape(k) for k in _WEEKDAY_MAP), key=len, reverse=True)
)
_NEXT_WEEKDAY_RE = re.compile(
    rf"(?:next|agle|अगले)\s+({_WEEKDAY_ALTERNATION})(?=$|\s|[^\w\u0900-\u097F])",
    re.IGNORECASE,
)
_BARE_WEEKDAY_RE = re.compile(
    rf"(?:^|(?<=[^\w\u0900-\u097F]))({_WEEKDAY_ALTERNATION})(?=$|[^\w\u0900-\u097F])",
    re.IGNORECASE,
)

_EXPLICIT_TIME_RE = re.compile(
    r"(?:^|(?<=\s))(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje|बजे)(?=$|\s|[^\w\u0900-\u097F])",
    re.IGNORECASE,
)
_24H_TIME_RE = re.compile(r"(?:^|(?<=\s))(\d{1,2}):(\d{2})(?=$|\s|[^\w])")

_SUBAH_RE = re.compile(
    r"(?:^|(?<=[^\w\u0900-\u097F]))(?:subah|morning|सुबह)(?=$|[^\w\u0900-\u097F])",
    re.IGNORECASE,
)
_DOPAHAR_RE = re.compile(
    r"(?:^|(?<=[^\w\u0900-\u097F]))(?:dopahar|afternoon|दोपहर)(?=$|[^\w\u0900-\u097F])",
    re.IGNORECASE,
)
_SHAAM_RE = re.compile(
    r"(?:^|(?<=[^\w\u0900-\u097F]))(?:shaam|sham|evening|eod|cob|शाम)(?=$|[^\w\u0900-\u097F])",
    re.IGNORECASE,
)
_RAAT_RE = re.compile(
    r"(?:^|(?<=[^\w\u0900-\u097F]))(?:raat|night|tonight|रात)(?=$|[^\w\u0900-\u097F])",
    re.IGNORECASE,
)

_TIME_OF_DAY_RULES: tuple[tuple[re.Pattern[str], time], ...] = (
    (_SUBAH_RE, time(9, 0)),
    (_DOPAHAR_RE, time(14, 0)),
    (_SHAAM_RE, time(18, 0)),
    (_RAAT_RE, time(21, 0)),
)

_TODAY_RE = re.compile(r"(?:^|(?<=[^\w\u0900-\u097F]))(?:aaj|today|tonight|आज)(?=$|[^\w\u0900-\u097F])", re.IGNORECASE)
_TOMORROW_RE = re.compile(r"(?:^|(?<=[^\w\u0900-\u097F]))(?:kal|tomorrow|कल)(?=$|[^\w\u0900-\u097F])", re.IGNORECASE)
_DAY_AFTER_RE = re.compile(r"(?:^|(?<=[^\w\u0900-\u097F]))(?:parso|parson|day after tomorrow|परसों)(?=$|[^\w\u0900-\u097F])", re.IGNORECASE)

_STRIP_MODIFIERS_RE = re.compile(
    r"\b(?:by|before|till|until|on|at|ko|tak|subah|dopahar|shaam|sham|raat|morning|afternoon|evening|night|tonight|eod|cob)\b|सुबह|दोपहर|शाम|रात|तक|को",
    re.IGNORECASE,
)

_SPECIFIC_DATE_RE = re.compile(
    r"(?:"
    r"\b\d{4}-\d{1,2}-\d{1,2}\b|"
    r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b|"
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|january|feb|february|mar|march|apr|april|may|jun|june|jul|july|aug|august|sep|sept|september|oct|october|nov|november|dec|december)\b|"
    r"\b(?:jan|january|feb|february|mar|march|apr|april|may|jun|june|jul|july|aug|august|sep|sept|september|oct|october|nov|november|dec|december)\s+\d{1,2}(?:st|nd|rd|th)?\b"
    r")",
    re.IGNORECASE,
)

def _extract_clock_time(expr: str) -> tuple[time | None, bool]:
    match = _EXPLICIT_TIME_RE.search(expr)
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        meridiem = match.group(3).lower()
        if minute > 59:
            return None, False
        if meridiem in {"am", "pm"}:
            if hour < 1 or hour > 12:
                return None, False
            if meridiem == "pm" and hour < 12:
                hour += 12
            elif meridiem == "am" and hour == 12:
                hour = 0
            return time(hour, minute), True
        if hour > 23:
            return None, False
        if 1 <= hour <= 11:
            if _SHAAM_RE.search(expr) or _RAAT_RE.search(expr) or _DOPAHAR_RE.search(expr):
                hour += 12
        elif hour == 12 and _RAAT_RE.search(expr):
            hour = 0
        return time(hour, minute), True

    match_24 = _24H_TIME_RE.search(expr)
    if match_24:
        hour = int(match_24.group(1))
        minute = int(match_24.group(2))
        if hour > 23 or minute > 59:
            return None, False
        return time(hour, minute), True

    for pattern, default_tod in _TIME_OF_DAY_RULES:
        if pattern.search(expr):
            return default_tod, True

    return None, True


def normalize_deadline(
    due_raw: str | None,
    reference_timestamp: datetime,
) -> tuple[str | None, str | None]:
    if due_raw is None or not due_raw.strip():
        return None, None
    if reference_timestamp.tzinfo is None:
        raise ValueError("reference_timestamp must be timezone-aware.")
    ref_ist = reference_timestamp.astimezone(config.APP_TIMEZONE)
    expr = re.sub(r"\s+", " ", due_raw.strip())
    for amb_pattern in _AMBIGUOUS_PATTERNS:
        if re.search(amb_pattern, expr, re.IGNORECASE):
            return None, None

    hr_match = _DURATION_HOURS_RE.search(expr)
    min_match = _DURATION_MINUTES_RE.search(expr)
    if hr_match or min_match:
        hours = int(hr_match.group(1)) if hr_match else 0
        minutes = int(min_match.group(1)) if min_match else 0
        resolved = ref_ist + timedelta(hours=hours, minutes=minutes)
        return resolved.isoformat(), None

    extracted_time, time_valid = _extract_clock_time(expr)
    if not time_valid:
        return None, None

    target_date = None
    ref_date = ref_ist.date()

    if _DAY_AFTER_RE.search(expr):
        target_date = ref_date + timedelta(days=2)
    elif _TOMORROW_RE.search(expr):
        target_date = ref_date + timedelta(days=1)
    elif _TODAY_RE.search(expr):
        target_date = ref_date
    else:
        next_wd_match = _NEXT_WEEKDAY_RE.search(expr)
        if next_wd_match:
            target_wd = _WEEKDAY_MAP[next_wd_match.group(1).lower()]
            monday_this_week = ref_date - timedelta(days=ref_date.weekday())
            monday_next_week = monday_this_week + timedelta(days=7)
            target_date = monday_next_week + timedelta(days=target_wd)
        else:
            bare_wd_match = _BARE_WEEKDAY_RE.search(expr)
            if bare_wd_match:
                target_wd = _WEEKDAY_MAP[bare_wd_match.group(1).lower()]
                days_ahead = (target_wd - ref_date.weekday()) % 7
                if days_ahead == 0:
                    days_ahead = 7
                target_date = ref_date + timedelta(days=days_ahead)

    if target_date is None and extracted_time is not None:
        only_tod_or_clock = _STRIP_MODIFIERS_RE.sub("", expr)
        only_tod_or_clock = _EXPLICIT_TIME_RE.sub("", only_tod_or_clock)
        only_tod_or_clock = _24H_TIME_RE.sub("", only_tod_or_clock).strip(" ,.-")
        if not only_tod_or_clock:
            target_date = ref_date

    if target_date is None:
        cleaned_for_dp = _STRIP_MODIFIERS_RE.sub(" ", expr)
        cleaned_for_dp = _EXPLICIT_TIME_RE.sub(" ", cleaned_for_dp)
        cleaned_for_dp = _24H_TIME_RE.sub(" ", cleaned_for_dp)
        cleaned_for_dp = re.sub(r"\s+", " ", cleaned_for_dp).strip(" ,.-")
        if cleaned_for_dp and _SPECIFIC_DATE_RE.search(cleaned_for_dp):
            parsed = dateparser.parse(
                cleaned_for_dp,
                settings={"RELATIVE_BASE": ref_ist.replace(tzinfo=None), "PREFER_DATES_FROM": "future",},)
            if parsed is not None:
                target_date = parsed.date()

    if target_date is None:
        return None, None

    final_time = extracted_time if extracted_time is not None else time(18, 0)
    resolved_dt = datetime.combine(target_date, final_time, tzinfo=config.APP_TIMEZONE)

    warning: str | None = None
    if resolved_dt < ref_ist:
        warning = (
            f"Normalized deadline {resolved_dt.isoformat()} is earlier than "
            f"message timestamp {ref_ist.isoformat()}.")

    return resolved_dt.isoformat(), warning