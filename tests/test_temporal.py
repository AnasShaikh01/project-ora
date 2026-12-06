from datetime import datetime
from zoneinfo import ZoneInfo
import pytest
from ora.temporal import normalize_deadline

IST = ZoneInfo("Asia/Kolkata")

def _ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, 0, tzinfo=IST)

def test_missing_deadline_none() -> None:
    due, warn = normalize_deadline(None, _ts(2026, 12, 1, 10, 0))
    assert due is None
    assert warn is None

def test_blank_deadline_none() -> None:
    due, warn = normalize_deadline("   ", _ts(2026, 12, 1, 10, 0))
    assert due is None
    assert warn is None

def test_eod_without_explicit_day() -> None:
    due, warn = normalize_deadline("EOD", _ts(2026, 12, 1, 10, 0))
    assert due == "2026-12-01T18:00:00+05:30"
    assert warn is None

def test_same_day_eod() -> None:
    due, warn = normalize_deadline("aaj EOD", _ts(2026, 12, 1, 10, 0))
    assert due == "2026-12-01T18:00:00+05:30"
    assert warn is None

def test_same_day_shaam_tak() -> None:
    due, warn = normalize_deadline("aaj shaam tak", _ts(2026, 12, 1, 10, 7))
    assert due == "2026-12-01T18:00:00+05:30"
    assert warn is None

def test_following_day_kal_tak_defaults_18() -> None:
    due, warn = normalize_deadline("kal tak", _ts(2026, 12, 1, 10, 0))
    assert due == "2026-12-02T18:00:00+05:30"
    assert warn is None

def test_morning_deadline_kal_subah_tak() -> None:
    due, warn = normalize_deadline("kal subah tak", _ts(2026, 12, 1, 10, 12))
    assert due == "2026-12-02T09:00:00+05:30"
    assert warn is None

def test_afternoon_deadline_kal_dopahar_tak() -> None:
    due, warn = normalize_deadline("kal dopahar tak", _ts(2026, 12, 2, 16, 3))
    assert due == "2026-12-03T14:00:00+05:30"
    assert warn is None

def test_night_deadline_aaj_raat() -> None:
    due, warn = normalize_deadline("aaj raat tak", _ts(2026, 12, 1, 17, 45))
    assert due == "2026-12-01T21:00:00+05:30"
    assert warn is None

def test_hindi_evening_clock_time_kal_shaam_5_baje() -> None:
    due, warn = normalize_deadline("kal shaam 5 baje", _ts(2026, 12, 1, 10, 0))
    assert due == "2026-12-02T17:00:00+05:30"
    assert warn is None

def test_day_after_tomorrow_parso() -> None:
    due, warn = normalize_deadline("parso tak", _ts(2026, 12, 2, 14, 12))
    assert due == "2026-12-04T18:00:00+05:30"
    assert warn is None

def test_relative_hours() -> None:
    due, warn = normalize_deadline("in 2 hours", _ts(2026, 12, 2, 12, 3))
    assert due == "2026-12-02T14:03:00+05:30"
    assert warn is None

def test_relative_minutes_hinglish() -> None:
    due, warn = normalize_deadline("10 min mein", _ts(2026, 12, 4, 15, 3))
    assert due == "2026-12-04T15:13:00+05:30"
    assert warn is None

def test_combined_duration_hours_and_minutes() -> None:
    due, warn = normalize_deadline("in 2 hours 30 minutes", _ts(2026, 12, 2, 12, 0))
    assert due == "2026-12-02T14:30:00+05:30"
    assert warn is None

def test_midnight_rollover_relative_hours() -> None:
    due, warn = normalize_deadline("in 2 hours", _ts(2026, 12, 5, 23, 0))
    assert due == "2026-12-06T01:00:00+05:30"
    assert warn is None

def test_bare_weekday_from_friday_to_monday() -> None:
    due, warn = normalize_deadline("Monday ko", _ts(2026, 12, 4, 14, 25))
    assert due == "2026-12-07T18:00:00+05:30"
    assert warn is None

def test_bare_weekday_same_day_resolves_plus_7_days() -> None:
    due, warn = normalize_deadline("Monday", _ts(2026, 12, 7, 10, 0))
    assert due == "2026-12-14T18:00:00+05:30"
    assert warn is None

def test_next_weekday_following_calendar_week() -> None:
    due, warn = normalize_deadline("by next Monday", _ts(2026, 12, 4, 11, 30))
    assert due == "2026-12-07T18:00:00+05:30"
    assert warn is None

def test_next_weekday_from_monday_skips_to_following_week() -> None:
    due, warn = normalize_deadline("next Wednesday", _ts(2026, 12, 7, 9, 0))
    assert due == "2026-12-16T18:00:00+05:30"
    assert warn is None


def test_month_and_year_rollover_dec_31() -> None:
    due, warn = normalize_deadline("tomorrow morning", _ts(2026, 12, 31, 18, 0))
    assert due == "2027-01-01T09:00:00+05:30"
    assert warn is None


def test_explicit_date_without_year_5_december() -> None:
    due, warn = normalize_deadline("5 December", _ts(2026, 12, 1, 10, 0))
    assert due == "2026-12-05T18:00:00+05:30"
    assert warn is None


def test_explicit_clock_time_overrides_default() -> None:
    due, warn = normalize_deadline("Monday 8 AM", _ts(2026, 12, 4, 12, 0))
    assert due == "2026-12-07T08:00:00+05:30"
    assert warn is None


def test_explicit_24h_clock_time_monday_17_30() -> None:
    due, warn = normalize_deadline("Monday 17:30", _ts(2026, 12, 4, 12, 0))
    assert due == "2026-12-07T17:30:00+05:30"
    assert warn is None


def test_invalid_clock_times_return_none() -> None:
    for invalid_expr in ("15 PM", "Monday 15 PM", "kal 25:00", "0 AM"):
        due, warn = normalize_deadline(invalid_expr, _ts(2026, 12, 4, 12, 0))
        assert due is None
        assert warn is None


def test_devanagari_kal_subah_tak() -> None:
    due, warn = normalize_deadline("कल सुबह तक", _ts(2026, 12, 2, 11, 10))
    assert due == "2026-12-03T09:00:00+05:30"
    assert warn is None


def test_devanagari_weekday_somwar_ko() -> None:
    due, warn = normalize_deadline("सोमवार को", _ts(2026, 12, 5, 17, 55))
    assert due == "2026-12-07T18:00:00+05:30"
    assert warn is None


def test_ambiguous_expression_returns_none() -> None:
    due, warn = normalize_deadline("jab possible ho", _ts(2026, 12, 3, 14, 0))
    assert due is None
    assert warn is None


def test_past_deadline_emits_warning_without_altering_date() -> None:
    due, warn = normalize_deadline("aaj subah", _ts(2026, 12, 3, 16, 0))
    assert due == "2026-12-03T09:00:00+05:30"
    assert warn is not None
    assert "earlier than message timestamp" in warn


def test_naive_timestamp_raises_value_error() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        normalize_deadline("kal tak", datetime(2026, 12, 1, 10, 0))