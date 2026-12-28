"""CFG rules on the synthetic case: the clock of the forcing (CFG-001) and the period (CFG-002)."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta

import numpy as np
import pytest
from conftest import START, STATIONS, forcing_records, make_synthetic_case, write_records

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig
from wader.models.dhsvm.mutate import MutationError, mutate_case
from wader.models.dhsvm.rules.cfg import _on_days
from wader.models.dhsvm.sun import sun

ERROR, WARNING, INFO = Severity.ERROR, Severity.WARNING, Severity.INFO


@pytest.fixture
def work(tmp_path):
    make_synthetic_case(tmp_path)
    return tmp_path


def check(work, rule="CFG-001", **params):
    return dhsvm.check(work / "INPUT.synthetic", work, rules=[rule],
                       params=params or None).results[0]


def edit(work, section, **values):
    path = work / "INPUT.synthetic"
    cfg = DhsvmConfig.read(path)
    for key, value in values.items():
        cfg = cfg.with_value(section, key.replace("_", " "), str(value))
    cfg.write(path)


def only(res):
    assert len(res.findings) == 1, [f.message for f in res.findings]
    f = res.findings[0]
    return f.severity, f.level, f.message


def later(work, hours):
    """Give the records other stamps. The files begin a day before the run."""
    rows = forcing_records(10)
    for row, begin in zip(rows, (START + timedelta(hours=3 * k - 24 + hours) for k in range(80)),
                          strict=True):
        row[0] = f"{begin:%m/%d/%Y-%H}"
    for name in STATIONS:
        write_records(work / "input" / f"{name.lower()}.txt", rows)


# ----------------------------------------------------------------- CFG-001
def test_a_clock_that_agrees_with_the_sun(work):
    res = check(work)
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == ("the light of the forcing lies around 12.0 h solar time; DHSVM's sun "
                           "is down for 0.0% of it")
    m = res.metrics
    assert m["dark_share"] == 0 and abs(m["late_hours"]) < 0.05
    # eight days are too few to compare months, or the weeks before and after a day
    assert m["late_hours_by_month"] == m["jumps"] == {}
    assert m["warmest_at"] == pytest.approx(15, abs=0.1)
    assert len(m["stations_late_hours"]) == 3


@pytest.mark.parametrize(("hours", "words"), [
    (3, "comes 3 hours later than the sun over the basin: it lies around 15.0 h solar time, so "
        "all weather comes at the wrong hours. DHSVM sets 4.2% of the shortwave to 0, because "
        "its sun is down then. They agree to 0 minutes if the stamps mark the end of 3 hours; "
        "DHSVM takes them for the start."),
    # no other reading of these stamps fits, so the message does not offer one
    (-3, "comes 3 hours earlier than the sun over the basin: it lies around 9.0 h solar time, so "
         "all weather comes at the wrong hours. DHSVM sets 14.6% of the shortwave to 0, because "
         "its sun is down then."),
])
def test_stamps_at_the_wrong_hour(work, hours, words):
    later(work, hours)
    severity, level, message = only(check(work))
    assert (severity, level) == (ERROR, "L1") and message.endswith(words)


def test_a_small_shift_is_a_warning(work):
    edit(work, "AREA", Time_Zone_Meridian=-105)  # an hour off
    severity, level, message = only(check(work))
    assert (severity, level) == (WARNING, "L1")
    assert "comes 1 hour earlier than the sun" in message and "sets" not in message
    assert message.endswith("They agree to 0 minutes with Time Zone Meridian = -120.")
    assert not check(work, warn_shift_hours=1.1).findings
    edit(work, "AREA", Time_Zone_Meridian=-115)  # 20 minutes
    assert not check(work).findings


def test_stamps_in_utc_with_a_local_meridian(work):
    def stamps(shift):
        rows = forcing_records(10, 1)
        for k, row in enumerate(rows):
            row[0] = f"{START + timedelta(hours=k - 24 + shift):%m/%d/%Y-%H}"
        for name in STATIONS:
            write_records(work / "input" / f"{name.lower()}.txt", rows)

    edit(work, "TIME", Time_Step=1)
    stamps(8)  # the place keeps a clock 8 hours behind UTC
    severity, _, message = only(check(work))
    assert severity == ERROR and "comes 8 hours 2 minutes later than the sun" in message
    assert message.endswith("They agree to 2 minutes with Time Zone Meridian = 0, if the stamps "
                            "are in UTC.")
    edit(work, "AREA", Time_Zone_Meridian=0)
    assert not check(work).findings
    stamps(9)  # in UTC, and at the end of each hour
    message = only(check(work))[2]
    assert "if the stamps mark the end of 1 hour; DHSVM takes them for the start." in message
    edit(work, "AREA", Time_Zone_Meridian=-120)
    message = only(check(work))[2]
    assert message.endswith("with Time Zone Meridian = 0, if the stamps are in UTC and mark the "
                            "end of 1 hour.")


def hourly(work, end, late):
    """Hourly weather from 10/01/1970 to a day, by so many hours later as ``late`` says of each
    day."""
    rows = forcing_records((end - START).days + 2, 1)
    numbers = [row[1:] for row in rows]
    for k, row in enumerate(rows):
        row[1:] = numbers[max(k - late(START + timedelta(hours=k)), 0)]
    for name in STATIONS:
        write_records(work / "input" / f"{name.lower()}.txt", rows)
    edit(work, "TIME", Time_Step=1, Model_End=f"{end:%m/%d/%Y}-00")


def test_stamps_in_daylight_saving_time(work):
    """An hour late until the end of October 1970, in time after that."""
    hourly(work, datetime(1970, 11, 30), lambda day: day.month == 10)
    res = check(work)
    severity, level, message = only(res)
    assert (severity, level) == (WARNING, "L1")
    assert re.search(r"moves against the sun over the basin during the run: in November it comes "
                     r"\d minutes? (later|earlier), in October 1 hour( \d minutes?)? later\. It "
                     r"moves at once, around Sunday 11/01/1970 \((59 minutes|1 hour|1 hour \d "
                     r"minutes?) earlier\)\. Daylight saving time or data from two sources do "
                     r"that", message), message
    assert res.metrics["late_hours_by_month"][10] == pytest.approx(1, abs=0.05)
    assert list(res.metrics["jumps"]) == ["11/01/1970"]
    # the whole run is 30 minutes late, which alone would pass
    assert res.metrics["late_hours"] == pytest.approx(0.5, abs=0.1)
    assert not check(work, max_drift_hours=1.5, min_jump_hours=1.5).findings
    # ten days of a month say little
    edit(work, "TIME", Model_Start="10/24/1970-00")
    assert set(check(work).metrics["late_hours_by_month"]) == {11}


def test_a_clock_that_changes_in_the_middle_of_a_month(work):
    """The months do not differ by three quarters of an hour then, and the whole run is not that
    late, so only the days before and after show it."""
    hourly(work, datetime(1970, 11, 14), lambda day: day >= datetime(1970, 10, 16))
    res = check(work)
    severity, _, message = only(res)
    october, november = (res.metrics["late_hours_by_month"][k] for k in (10, 11))
    assert severity == WARNING and november - october < 0.75
    assert ("sun over the basin during the run. It moves at once, around Friday 10/16/1970 (1 "
            in message)
    [(day, hours)] = res.metrics["jumps"].items()
    assert day == "10/16/1970" and hours == pytest.approx(1, abs=0.1)
    assert not check(work, min_jump_hours=1.5).findings


def test_clouds_do_not_look_like_another_clock(work):
    """On each day clouds take most of the light of the morning or of the afternoon, which moves
    the light of a day by over an hour. Two weeks at a time they do not matter."""
    rng = np.random.default_rng(5)
    rows = forcing_records(62, 1)
    for day in range(62):
        cloudy = range(24 * day, 24 * day + 12) if rng.random() < 0.5 else range(
            24 * day + 12, 24 * day + 24)
        for k in cloudy:
            rows[k][4] = f"{0.3 * float(rows[k][4]):.2f}"
    for name in STATIONS:
        write_records(work / "input" / f"{name.lower()}.txt", rows)
    edit(work, "TIME", Time_Step=1, Model_End="11/30/1970-00")
    res = check(work)
    assert not res.findings and res.metrics["jumps"] == {}


def test_many_changes_of_the_clock_make_a_short_message():
    days = [(datetime(year, month, 1), hours) for year in (1970, 1971)
            for month, hours in ((4, 1.0), (11, -1.0))]
    assert _on_days(days[:1]) == "around Wednesday 04/01/1970 (1 hour later)"
    assert _on_days(days[:3]) == (
        "around Wednesday 04/01/1970 (1 hour later), around Sunday 11/01/1970 (1 hour earlier) and "
        "around Thursday 04/01/1971 (1 hour later)")
    assert _on_days(days) == ("around Wednesday 04/01/1970 (1 hour later), around Sunday "
                              "11/01/1970 (1 hour earlier) and 2 more times")


@pytest.mark.parametrize("sign", ["120.0", "-240.0"])
def test_a_meridian_that_is_not_that_of_the_place(work, sign):
    edit(work, "AREA", Time_Zone_Meridian=sign)
    severity, _, message = only(check(work))
    assert severity == ERROR and "with Time Zone Meridian = -120." in message


def test_light_that_is_the_same_at_all_hours(work):
    for name in STATIONS:
        rows = forcing_records()
        for row in rows:
            row[4] = "190"
        write_records(work / "input" / f"{name.lower()}.txt", rows)
    severity, level, message = only(check(work))
    assert (severity, level) == (ERROR, "L1")
    assert "is about the same at all hours. DHSVM sets" in message
    assert message.endswith("Daily means need a course over the day")


def test_too_few_days_to_tell(work):
    edit(work, "TIME", Model_End="10/04/1970-21")
    later(work, 3)
    res = check(work)
    assert res.outcome == Outcome.PASS and "4.0 days are too few" in res.summary
    assert only(check(work, min_days=3))[0] == ERROR


def daily(work, step):
    """Weather and an INPUT with a time step of ``step`` hours."""
    n = step // 3
    rows = forcing_records(20)
    out = []
    for k in range(0, len(rows), n):
        part = np.array([[float(v) for v in row[1:]] for row in rows[k:k + n]])
        numbers = [*part[:, :5].mean(axis=0), part[:, 5].sum()]
        out.append([rows[k][0], *(f"{v:.5f}" for v in numbers)])
    for name in STATIONS:
        write_records(work / "input" / f"{name.lower()}.txt", out)
    edit(work, "TIME", Time_Step=step, Model_End="10/15/1970-00")


@pytest.mark.parametrize("step", [12, 24])
def test_a_long_step_that_ends_after_midnight_loses_its_light(work, step):
    daily(work, step)
    res = check(work)
    assert res.outcome == Outcome.PASS
    assert f"a time step of {step} hours does not show at which hour the light comes" in res.summary
    edit(work, "AREA", Time_Zone_Meridian=-127.5)  # a zone further west, still a likely one
    severity, level, message = only(check(work))
    assert (severity, level) == (ERROR, "L1")
    assert message.startswith(f"DHSVM sets {'100.0' if step == 24 else '48.3'}% of the shortwave")
    # the weather rules see light enough: DHSVM loses it, the files do not
    assert check(work, "MET-002").outcome == Outcome.PASS


def test_evening_light_in_the_last_step_of_the_day_is_lost(work):
    """At 60 N in June the sun sets after 21 h. With steps of six hours DHSVM has no sun from 18 h
    where that step ends after midnight by its sun."""
    rows = forcing_records(20, 6)
    start = np.datetime64("1970-06-01") + np.arange(len(rows)) * np.timedelta64(6, "h")
    for row, begin, light in zip(rows, start, sun(start, 6, 60, -123, -120).top, strict=True):
        row[0] = f"{begin.item():%m/%d/%Y-%H}"
        row[4] = f"{0.6 * light:.2f}"
    for name in STATIONS:
        write_records(work / "input" / f"{name.lower()}.txt", rows)
    edit(work, "TIME", Time_Step=6, Model_Start="06/01/1970-00", Model_End="06/20/1970-00")
    edit(work, "AREA", Center_Latitude=60)
    assert not check(work).findings  # 12 minutes before midnight
    edit(work, "AREA", Center_Longitude=-116)
    severity, level, message = only(check(work))
    assert (severity, level) == (ERROR, "L1")
    assert "although the light of the forcing agrees with the sun over the basin to 2" in message
    assert "so evening light in such a step is lost" in message


def test_a_day_without_sunset_has_no_sun_in_dhsvm(work):
    edit(work, "AREA", Center_Latitude=-88)
    severity, level, message = only(check(work))
    assert (severity, level) == (ERROR, "L1")
    assert message.startswith("DHSVM sets 100.0% of the shortwave to 0, because it finds no sun ")
    assert "Center Latitude = -88 has such days in this run" in message


@pytest.mark.parametrize("hours", [3, 24])
def test_light_where_the_sun_does_not_rise(work, hours):
    """At 85 degrees north the sun is down for the winter from the first days of October on."""
    rows = forcing_records(12, hours)
    for k, row in enumerate(rows):
        row[0] = f"{START + timedelta(days=60, hours=hours * k):%m/%d/%Y-%H}"
    for name in STATIONS:
        write_records(work / "input" / f"{name.lower()}.txt", rows)
    edit(work, "TIME", Time_Step=hours, Model_Start="11/30/1970-00", Model_End="12/10/1970-00")
    edit(work, "AREA", Center_Latitude=85)
    severity, level, message = only(check(work))
    assert (severity, level) == (ERROR, "L1")
    assert message == ("the sun does not rise in this run at Center Latitude = 85, but the "
                       "forcing has shortwave. DHSVM sets 100.0% of it to 0")


def test_the_right_clock_passes_everywhere(work):
    """Light that follows the sun, with clouds of its own on every day, in any time zone."""
    rng = np.random.default_rng(5)
    for _ in range(40):
        lat, lon = float(rng.uniform(-60, 60)), float(rng.uniform(-180, 180))
        zone = 15 * round(lon / 15)
        hours = int(rng.choice([1, 2, 3, 6]))
        rows = forcing_records(12, hours)
        start = np.datetime64("1970-10-01") + np.arange(len(rows)) * np.timedelta64(hours, "h")
        light = sun(start, hours, lat, lon, zone).top * np.repeat(
            rng.uniform(0.2, 0.8, 12), 24 // hours)
        for row, value in zip(rows, light, strict=True):
            row[4] = f"{value:.2f}"
        for name in STATIONS:
            write_records(work / "input" / f"{name.lower()}.txt", rows)
        edit(work, "AREA", Center_Latitude=lat, Center_Longitude=lon, Time_Zone_Meridian=zone)
        edit(work, "TIME", Time_Step=hours, Model_End="10/12/1970-00")
        res = check(work)
        assert not res.findings, (lat, lon, zone, hours, res.findings[0].message)
        assert abs(res.metrics["late_hours"]) < 0.2 and res.metrics["dark_share"] < 0.01


def test_without_light_there_is_no_clock(work):
    for name in STATIONS:
        rows = forcing_records()
        for row in rows:
            row[4] = "0"
        write_records(work / "input" / f"{name.lower()}.txt", rows)
    res = check(work)
    assert res.outcome == Outcome.SKIP and "see DHSVM-MET-002" in res.summary
    assert check(work, "MET-002").outcome == Outcome.FAIL


@pytest.mark.parametrize(("values", "level", "words"), [
    ({"Center_Longitude": "123 W"}, "L0", "Center Longitude = '123 W' is not a number; DHSVM"),
    ({"Time_Zone_Meridian": ""}, "L0", "[AREA] Time Zone Meridian is missing or empty; DHSVM"),
    ({"Center_Latitude": "nan"}, "L1", "is not finite. DHSVM takes it, has no sun in any step"),
    ({"Center_Latitude": "95"}, "L1", "Center Latitude = 95 does not lie between -90 and 90 deg"),
    ({"Center_Longitude": "500195"}, "L1", "= 500195 does not lie between -360 and 360 degrees"),
    ({"Time_Zone_Meridian": "1e30"}, "L1", "and its sun may be in another place or never up"),
    ({"Center_Latitude": "-122.998", "Center_Longitude": "45.155"}, "L1",
     "never up. Latitude and longitude look swapped"),
])
def test_a_sun_without_a_place(work, values, level, words):
    edit(work, "AREA", **values)
    severity, got, message = only(check(work))
    assert (severity, got) == (ERROR, level) and words in message
    for rule in ("MET-001", "MET-002", "MET-003", "MET-004"):  # these do without the sun
        assert check(work, rule).outcome == Outcome.PASS


# ----------------------------------------------------------------- CFG-002
def test_a_plausible_period(work):
    res = check(work, "CFG-002")
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == ("57 steps of 3 hours; the first begins 10/01/1970-00, the last "
                           "10/08/1970-00")
    assert res.metrics == {"steps": 57, "step_hours": 3.0}


@pytest.mark.parametrize(("values", "level", "words"), [
    ({"Time_Step": "5"}, "L0", "Time Step = 5 hours does not divide a day; DHSVM stops ('Hourly"),
    ({"Time_Step": "48"}, "L0", "does not divide a day"),
    ({"Time_Step": "inf"}, "L0", "does not divide a day"),
    ({"Time_Step": "0"}, "L1", "Time Step = 0 hours is less than a second; DHSVM makes 0 of it"),
    ({"Time_Step": "-3"}, "L0", "is below 0. DHSVM's clock runs backwards then, and it stops"),
    ({"Time_Step": "3:00"}, "L0", "= '3:00' is not a number; DHSVM stops ('Key not found or in"),
    ({"Time_Step": ""}, "L0", "[TIME] Time Step is missing or empty; DHSVM stops"),
    ({"Model_Start": "10/01/1970-01"}, "L0", "is not a whole number of steps of 3 hours after"),
    ({"Model_Start": "1970-10-01"}, "L0", "Model Start = '1970-10-01' is not a date (MM/DD/YYYY"),
    ({"Model_End": "31/12/1970-00"}, "L0", "Model End = '31/12/1970-00' is not a date"),
    ({"Model_End": ""}, "L0", "[TIME] Model End is missing or empty"),
    ({"Model_End": "09/30/1970-21"}, "L1", "Model End, 09/30/1970-21, lies before Model Start, "),
])
def test_periods_that_do_not_work(work, values, level, words):
    edit(work, "TIME", **values)
    severity, got, message = only(check(work, "CFG-002"))
    assert (severity, got) == (ERROR, level) and words in message
    for rule in ("CFG-001", "MET-002", "MET-004"):  # they leave it to this rule
        res = check(work, rule)
        assert res.outcome == Outcome.SKIP and "see DHSVM-CFG-002" in res.summary, rule
    for rule in ("MET-001", "MET-003"):  # these do not need it
        assert check(work, rule).outcome == Outcome.PASS


def test_every_entry_of_the_period_gets_a_finding(work):
    edit(work, "TIME", Time_Step="x", Model_Start="x", Model_End="x")
    assert [f.where["entry"] for f in check(work, "CFG-002").findings] == [
        "Time Step", "Model Start", "Model End"]


@pytest.mark.parametrize(("values", "summary"), [
    ({"Time_Step": "0.25"}, "673 steps of 0.25 hours"),
    ({"Time_Step": "24"}, "8 steps of 24 hours"),
    ({"Model_End": "10/01/1970-00"}, "1 steps of 3 hours"),
    ({"Model_Start": "10/02/1970-21", "Model_End": "01/01/1971-00"}, "722 steps of 3 hours"),
])
def test_periods_that_work(work, values, summary):
    edit(work, "TIME", **values)
    res = check(work, "CFG-002")
    assert not res.findings and res.summary.startswith(summary)


def test_an_end_between_two_steps(work):
    edit(work, "TIME", Model_End="10/07/1970-23")
    res = check(work, "CFG-002")
    assert res.outcome == Outcome.PASS
    severity, _, message = only(res)
    assert severity == INFO and message.endswith("the last step begins at 10/07/1970-21")


# --------------------------------------------------------------- mutations
@pytest.mark.parametrize(("name", "rule", "words"), [
    ("meridian-of-utc", "CFG-001", "with Time Zone Meridian = -120."),
    ("end-before-start", "CFG-002", "lies before Model Start"),
])
def test_mutations_are_caught(work, tmp_path, name, rule, words):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    mutated, _ = mutate_case(case, name, tmp_path / "mut")
    for r in dhsvm.check(mutated, work).results:
        if r.rule.id == f"DHSVM-{rule}":
            assert only(r)[0] == ERROR and words in only(r)[2]
        else:
            assert r.outcome in (Outcome.PASS, Outcome.SKIP), (r.rule.id, r.summary)
    if name == "meridian-of-utc":
        with pytest.raises(MutationError, match="'0.0' already"):
            mutate_case(DhsvmCase(mutated, work), name, tmp_path / "again")


def test_the_hours_of_a_message():
    from wader.models.dhsvm.rules.cfg import _hours

    assert [_hours(h) for h in (0, 1 / 60, 1, -2.5, 3.283)] == [
        "0 minutes", "1 minute", "1 hour", "2 hours 30 minutes", "3 hours 17 minutes"]
    assert math.isclose(START.timestamp() % 3600, 0)
