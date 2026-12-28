"""Rules on the entries of the INPUT that set the clock and the period (DHSVM-CFG-*).

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/). Percentages are the
change of the flow at the outlet of Chiwawa, over the year from October 1970 without its first
five days; the second number of a pair is that of November to March.
"""

from __future__ import annotations

import math
from calendar import month_name
from datetime import timedelta

import numpy as np

from wader.core.rules import (
    CheckOutput,
    Evidence,
    Finding,
    InputProblem,
    NotApplicable,
    RuleInfo,
    Severity,
    Status,
    register,
)
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import c_float, scan_date
from wader.models.dhsvm.forcing import EXIT_51, FARTHEST, Forcing, Series, show
from wader.models.dhsvm.sun import hours_between, middle, on_clock

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
RUNS = "tests/test_dhsvm_forcing.py::"
BY_HAND = "run by hand, not part of the test suite (2026-12-27)"

# ------------------------------------------------------------------ CFG-001
CFG_001 = RuleInfo(
    id="DHSVM-CFG-001",
    title="The clock of the forcing and the time zone meridian agree with the sun",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM takes the stamp of a record for the start of its time step, and finds the sun of "
        "that step from the stamp, `Center Longitude` and `Time Zone Meridian`. Stamps that mark "
        "the end of an interval, stamps in UTC with a local meridian, a meridian without its "
        "minus sign or data from another time zone shift the light of the forcing against that "
        "sun. DHSVM does not compare the two. It sets the shortwave to 0 in every step in which "
        "its own sun is down, and all weather comes at the wrong hours. The rule compares the "
        "hour around which the shortwave lies with that of the sun over the centre of the "
        "basin: a warning from `warn_shift_hours`, an error from `max_shift_hours` or if DHSVM "
        "loses more than `max_dark_share` of the shortwave. Clouds that come in the same half of "
        "each day, or a ridge beside a gauge, can move the light by half an hour. It compares the "
        "calendar months as well: stamps in daylight saving time, or data from two sources, move "
        "the light during the run, by `max_drift_hours` or more. DHSVM also "
        "loses light with a time step of more than six hours that ends after midnight by the "
        "sun, and on a day on which the sun does not set. It stops if `Center Latitude`, `Center "
        "Longitude` or `Time Zone Meridian` is not a number (L0), but takes any number: with "
        "latitude and longitude the wrong way round, or in metres, it may have no sun at all."
    ),
    evidence=(
        Evidence(
            "InitNewStep asks for the sun at the end of the step that begins at the current "
            "time, and SolarDay turns the clock into solar time with four minutes for each "
            "degree between the meridian and the centre of the basin. GetMetData sets the "
            "shortwave of every station to 0 where the sun of the step has no radiation above "
            "the atmosphere.",
            Status.VERIFIED_SOURCE,
            SRC + "InitNewMonth.c:270-278; CalcSolar.c:52-101, 136-217; GetMetData.c:45-58",
        ),
        Evidence(
            "DHSVM's own SolarDay and SolarHour, compiled from its source and called without "
            "the model, give the sun that this rule computes: the same steps are dark, and the "
            "radiation differs by 0.002 W/m2 at most, at 300 places with time steps from a "
            "quarter of an hour to a day.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_the_sun_is_that_of_dhsvm (2026-12-27)",
        ),
        Evidence(
            "SolarDay subtracts the equation of time where it has to add it, so DHSVM's noon is "
            "up to 33 minutes late in early November and up to 29 minutes early in February. "
            "The rule therefore compares the light with the true sun, and only counts what "
            "DHSVM loses with DHSVM's.",
            Status.VERIFIED_SOURCE,
            SRC + "CalcSolar.c:66-76",
        ),
        Evidence(
            "PNNL's Chiwawa case has its forcing three hours late. Its light lies around 15.3 h "
            "solar time, half of its shortwave is above what reaches the top of the atmosphere, "
            "and DHSVM sets 5.3% of it to 0. Read as the end of three hours the same stamps give "
            "12.3 h and lose nothing. The files were made from daily numbers: wind and rain are "
            "the same in eight records in a row, always from the stamp 03 to the stamp 00 of the "
            "next day. So the stamps mark the end. With stamps three hours earlier the outlet has "
            "+5.2% / -3.5%.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_chiwawa.py::test_the_forcing_of_the_case_is_three_hours_late; the year "
            "by hand (2026-12-27)",
        ),
        Evidence(
            "PNNL's Lawler case has two clocks. Until 02/16/2008 each number stands in two records "
            "in a row, as from hourly data, the light comes 91 minutes later than the sun, and "
            "DHSVM sets 6.4% of the shortwave to 0. After that no two records are the same, the "
            "light comes 13 minutes later, and 0.1% is lost. With the first part an hour and a "
            "half earlier the opening has up to 26 mm less snow water.",
            Status.VERIFIED_EXPERIMENT,
            BY_HAND,
        ),
        Evidence(
            "A shortwave of 500 W/m2 in every record, day and night, reaches the ground only in "
            "the steps in which this rule says that DHSVM's sun is up.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_drops_the_light_of_dark_steps (2026-12-27)",
        ),
        Evidence(
            "With Time Zone Meridian = 0 and local stamps Chiwawa loses 19% of its shortwave, and "
            "its outlet has -4.0% / -6.7%. With +120 instead of -120 it loses 75%, and the outlet "
            "has -27.9% / -28.3%. Exit status 0 and the same warnings.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_runs_the_mutant[meridian-of-utc]; the years by hand (2026-12-27)",
        ),
        Evidence(
            "SolarHour takes 24 hours off a step that ends after midnight by the sun, and then "
            "finds its end before sunrise. With a time step of 24 hours and Time Zone Meridian = "
            "-125, which puts that end a few minutes after midnight, Chiwawa gets no shortwave "
            "at all.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "CalcSolar.c:156-165; " + RUNS
            + "test_a_time_step_of_a_day_can_lose_all_light (2026-12-27)",
        ),
        Evidence(
            "InitConstants stops with error 51 if one of the three entries is not a number. It "
            "takes nan for one, and then no step has light.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitConstants.c:466-477; " + RUNS
            + "test_dhsvm_needs_a_place_for_its_sun (2026-12-27)",
        ),
        Evidence(
            "With Center Latitude = -122.998 and Center Longitude = 45.155, the wrong way round, "
            "or with a longitude in metres of UTM DHSVM runs to its end, and no shortwave "
            "reaches the ground.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_input.py::test_a_place_that_is_not_on_the_earth (2026-12-27)",
        ),
        Evidence(
            "On a day on which the sun does not set SolarDay takes the arc cosine of a number "
            "below -1. Sunrise is then not a number, no step is after it, and all shortwave "
            "becomes 0: with Center Latitude = -88 Chiwawa gets none in October.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "CalcSolar.c:85-97, 164; " + RUNS
            + "test_dhsvm_has_no_sun_on_a_day_without_sunset (2026-12-27)",
        ),
    ),
    mutations=("meridian-of-utc",),
    params={"warn_shift_hours": 0.75, "max_shift_hours": 1.5, "max_dark_share": 0.02,
            "max_drift_hours": 0.75, "min_days": 5, "min_days_of_month": 10},
)


def _hours(value: float) -> str:
    """``3 hours 17 minutes``."""
    minutes = round(abs(value) * 60)
    parts = [f"{n} {unit}{'s' * (n != 1)}" for n, unit in
             ((minutes // 60, "hour"), (minutes % 60, "minute")) if n]
    return " ".join(parts) or "0 minutes"


def _shift(hours: float) -> str:
    return f"{_hours(hours)} {'later' if hours >= 0 else 'earlier'}"


def _evening(f: Forcing, count: int) -> str:
    """Whether DHSVM loses the light in steps that end after midnight."""
    dark = np.where(f.sun.dhsvm[:count] > 0, 0, f.sun.top[:count])
    return (". It takes a step that ends after midnight by its sun for one before sunrise, so "
            "evening light in such a step is lost" if
            dark[f.sun.wrapped[:count]].sum() > 0.5 * dark.sum() else "")


def _by_month(f: Forcing, series: list[Series], count: int, params: dict) -> dict[int, float]:
    """By how many hours the light is late in each calendar month, 1 to 12, that has enough days
    and enough light in the run to tell."""
    light, plain = sum(s.monthly for s in series)
    sun, above = f.in_months(f.sun.top[:count])
    steps = np.bincount(f.months[:count], minlength=12)
    out = {}
    for k in range(12):
        if (steps[k] * f.steps.hours / 24 >= params["min_days_of_month"] and
                above[k].real / steps[k] >= 50 and abs(light[k]) > 0.2 * plain[k].real):
            out[k + 1] = hours_between(on_clock(light[k]), on_clock(sun[k]))
    return out


@register(MODEL, CFG_001)
def check_cfg_001(case: DhsvmCase, params: dict) -> CheckOutput:
    f = case.forcing
    wrong = []
    for key, value in f.place.items():
        text = case.config.get("AREA", key, "") or ""
        if value is None:
            wrong.append(Finding(
                CFG_001.id, Severity.ERROR, f"[AREA] {key} "
                + (f"= {text!r} is not a number" if text else "is missing or empty")
                + f"; {EXIT_51}", where={"entry": key}, level="L0"))
        elif not math.isfinite(value):
            wrong.append(Finding(
                CFG_001.id, Severity.ERROR, f"[AREA] {key} = {text!r} is not finite. DHSVM takes "
                "it, has no sun in any step and sets all shortwave to 0", where={"entry": key},
                level="L1"))
        elif abs(value) > FARTHEST[key]:
            swapped = (key == "Center Latitude" and abs(value) <= 180 and
                       abs(f.place["Center Longitude"] or 0) <= 90)
            wrong.append(Finding(
                CFG_001.id, Severity.ERROR,
                f"[AREA] {key} = {text} does not lie between -{FARTHEST[key]} and "
                f"{FARTHEST[key]} degrees. DHSVM takes it all the same, and its sun may be in "
                "another place or never up" + (". Latitude and longitude look swapped"
                                               if swapped else ""),
                where={"entry": key}, level="L1"))
    if wrong:
        return CheckOutput("DHSVM does not have the place of its sun", wrong)
    series, steps = [s for s in f.require_records() if s.bright > 0], f.steps
    if not series:
        raise NotApplicable("the forcing has no shortwave (see DHSVM-MET-002)")
    days = max(s.used for s in series) * steps.hours / 24
    light = sum(s.light for s in series)
    total = sum(s.bright for s in series)
    dark, endless = (sum(getattr(s, k) for s in series) / total for k in ("dark", "endless"))
    metrics: dict[str, object] = {"dark_share": dark, "endless_share": endless, "days": days}
    if days < params["min_days"]:
        return CheckOutput(f"{days:.1f} days are too few to compare the light of the forcing "
                           "with the sun", metrics=metrics)
    count = max(s.used for s in series)
    if not f.sun.top[:count].any():
        return CheckOutput("the sun is never up in this run, but the forcing has light", [Finding(
            CFG_001.id, Severity.ERROR,
            f"the sun does not rise in this run at Center Latitude = {f.place['Center Latitude']:g}"
            f", but the forcing has shortwave. DHSVM sets {dark:.1%} of it to 0",
            where={"entry": "Center Latitude"}, values={"dark_share": dark}, level="L1")], metrics)
    findings = []
    if endless > params["max_dark_share"]:
        findings.append(Finding(
            CFG_001.id, Severity.ERROR,
            f"DHSVM sets {endless:.1%} of the shortwave to 0, because it finds no sun on a day "
            "on which the sun does not set, and Center Latitude = "
            f"{case.config.get('AREA', 'Center Latitude')} has such days in this run",
            where={"entry": "Center Latitude"}, values={"dark_share": endless}, level="L1"))
    dark -= endless
    if steps.hours > 6:
        if dark > params["max_dark_share"]:
            findings.append(Finding(
                CFG_001.id, Severity.ERROR,
                f"DHSVM sets {dark:.1%} of the shortwave to 0: it takes a step that ends after "
                "midnight by the sun for one of the morning, before sunrise. With a time step of "
                f"{steps.hours:g} hours that is much or all of the light of a day",
                where={"entry": "Time Step"}, values={"dark_share": dark}, level="L1"))
        return CheckOutput(
            f"a time step of {steps.hours:g} hours does not show at which hour the light comes; "
            f"DHSVM's sun is down for {dark + endless:.1%} of it", findings, metrics)
    noon, _ = middle(f.sun.top[:count], f.sun.hour[:count])
    hour = on_clock(light)
    late, spread = hours_between(hour, noon), 1 - abs(light) / total
    metrics |= {"light_at": hour, "late_hours": late, "spread": spread,
                "warmest_at": on_clock(sum(s.heat for s in series)),
                "stations_late_hours": sorted(hours_between(on_clock(s.light), noon)
                                              for s in series)}
    lost = "" if dark < 0.001 else (f" DHSVM sets {dark:.1%} of the shortwave to 0, because its "
                                    "sun is down then.")
    months = _by_month(f, series, count, params)
    metrics["late_hours_by_month"] = months
    first, last = (pick(months, key=months.get) for pick in (min, max)) if months else (1, 1)
    if abs(light) / total < 0.2:
        findings.append(Finding(
            CFG_001.id, Severity.ERROR,
            f"the shortwave of the forcing is about the same at all hours.{lost} Daily means "
            "need a course over the day", values={"dark_share": dark}, level="L1"))
    elif months and months[last] - months[first] >= params["max_drift_hours"]:
        findings.append(Finding(
            CFG_001.id, Severity.ERROR if dark > params["max_dark_share"] else Severity.WARNING,
            "the light of the forcing moves against the sun over the basin during the run: in "
            f"{month_name[first]} it comes {_shift(months[first])}, in {month_name[last]} "
            f"{_shift(months[last])}. Daylight saving time or data from two sources do that, and "
            f"DHSVM has one clock for the whole run.{lost}",
            values={"drift_hours": months[last] - months[first], "dark_share": dark}, level="L1"))
    elif abs(late) < params["warn_shift_hours"]:
        if dark > params["max_dark_share"]:
            findings.append(Finding(
                CFG_001.id, Severity.ERROR,
                f"DHSVM sets {dark:.1%} of the shortwave to 0, because its sun is down then, "
                "although the light of the forcing agrees with the sun over the basin to "
                f"{_hours(late)}{_evening(f, count)}",
                values={"late_hours": late, "dark_share": dark}, level="L1"))
    else:
        grave = abs(late) >= params["max_shift_hours"] or dark > params["max_dark_share"]
        findings.append(Finding(
            CFG_001.id, Severity.ERROR if grave else Severity.WARNING,
            f"the light of the forcing comes {_shift(late)} than the sun over the basin: it lies "
            f"around {hour:.1f} h solar time, so all weather comes at the wrong hours.{lost}"
            f"{_remedy(case, f, late, params)}",
            values={"late_hours": late, "dark_share": dark}, level="L1"))
    return CheckOutput(
        f"the light of the forcing lies around {hour:.1f} h solar time; DHSVM's sun is down for "
        f"{dark + endless:.1%} of it", findings, metrics)


def _remedy(case: DhsvmCase, f: Forcing, late: float, params: dict) -> str:
    """Another reading of the stamps, or another meridian, with which the light fits the sun."""
    longitude, meridian = (case.config.get_float("AREA", key)
                           for key in ("Center Longitude", "Time Zone Meridian"))
    step, zone = f.steps.hours, 15 * round(longitude / 15)
    end = f"the stamps mark the end of {_hours(step)}"
    utc, local = "with Time Zone Meridian = 0", f"with Time Zone Meridian = {zone}"
    readings = [  # hours by which the light moves, and what moves it; the simple ones first
        (-step, f"if {end}; DHSVM takes them for the start"),
        (meridian / 15, f"{utc}, if the stamps are in UTC"),
        ((meridian - zone) / 15, local),
        (meridian / 15 - step, f"{utc}, if the stamps are in UTC and mark the end of "
                               f"{_hours(step)}"),
        ((meridian - zone) / 15 - step, f"{local}, if {end}"),
    ]
    fits = [(k > 2, abs(hours_between(late + change, 0)), text)
            for k, (change, text) in enumerate(readings) if change]
    good = [x for x in fits if x[1] < min(params["warn_shift_hours"], abs(late) / 2)]
    if not good:
        return ""
    _, rest, text = min(good)
    return f" They agree to {_hours(rest)} {text}."


# ------------------------------------------------------------------ CFG-002
CFG_002 = RuleInfo(
    id="DHSVM-CFG-002",
    title="The time step divides the day, and the run begins on a step and before its end",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM counts its time steps from midnight. It stops if `Time Step`, in hours, does not "
        "divide a day, or if `Model Start` is not a whole number of steps after midnight (L0). "
        "A time step of 0 makes it divide by zero. A `Model End` before `Model Start` it does "
        "notice, but nothing looks at the result: it reads all its input, computes no step, "
        "writes 'END OF MODEL RUN' and ends with exit status 0 (L1). `Model End` is the start "
        "of the last step, not the end of the run."
    ),
    evidence=(
        Evidence(
            "InitTime stops with error 7 if the time step in whole seconds does not divide 86400, "
            "and with error 9 if the start is not a multiple of it after midnight. It returns "
            "FALSE before these tests if the start lies after the end, and InitConstants "
            "ignores what it returns.",
            Status.VERIFIED_SOURCE,
            SRC + "InitConstants.c:511-523; Calendar.c:399-418",
        ),
        Evidence(
            "The main loop runs from Model Start while the time is before or at Model End.",
            Status.VERIFIED_SOURCE,
            SRC + "MainDHSVM.c:266-267",
        ),
        Evidence(
            "Chiwawa with Model End a day before Model Start ends with exit status 0, 'END OF "
            "MODEL RUN' and a mass balance error of 0 mm, and has not computed one step.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_runs_the_mutant[end-before-start] (2026-12-27)",
        ),
        Evidence(
            "With a time step of 5 or 48 hours it stops with exit status 7, with a start at "
            "01 h and a step of 3 hours with 9, with an entry that is no number or no date with "
            "51. A time step of 0 crashes it (SIGFPE, on x86-64). With one below 0 it goes back "
            "in time and stops when a file has no such record, or before.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_stops_on_the_time_section, "
                   "::test_a_time_step_below_0_turns_the_clock_back (2026-12-27)",
        ),
    ),
    mutations=("end-before-start",),
)


@register(MODEL, CFG_002)
def check_cfg_002(case: DhsvmCase, params: dict) -> CheckOutput:
    if case.config.entry("TIME", "Time Step") is None and not any(
            name == "TIME" for name, _ in case.config.sections):
        raise InputProblem("the INPUT has no [TIME] section")
    findings: list[Finding] = []

    def stop(entry: str, message: str) -> None:
        findings.append(Finding(CFG_002.id, Severity.ERROR, f"[TIME] {entry} {message}",
                                where={"entry": entry}, level="L0"))

    text = case.config.get("TIME", "Time Step", "") or ""
    hours, seconds = c_float(text), 0
    if hours is None:
        stop("Time Step", (f"= {text!r} is not a number" if text else "is missing or empty")
             + f"; {EXIT_51}")
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            step = float(np.float32(hours) * np.float32(3600))
        seconds = int(step) if math.isfinite(step) else 0
        said = f"= {text} hours"
        if not math.isfinite(step) or seconds > 0 and 86400 % seconds:
            stop("Time Step", f"{said} does not divide a day; DHSVM stops ('Hourly timestep does "
                 "not divide 24', exit 7)")
            seconds = 0
        elif seconds == 0:
            findings.append(Finding(
                CFG_002.id, Severity.ERROR, f"[TIME] Time Step {said} is less than a second; "
                "DHSVM makes 0 of it, divides by that and crashes", where={"entry": "Time Step"},
                level="L1"))
        elif seconds < 0:
            stop("Time Step", f"{said} is below 0. DHSVM's clock runs backwards then, and it stops "
                 "at one of its first steps")
            seconds = 0
    dates = {}
    for key in ("Model Start", "Model End"):
        text = case.config.get("TIME", key, "") or ""
        dates[key] = scan_date(text)
        if dates[key] is None:
            stop(key, (f"= {text!r} is not a date (MM/DD/YYYY-HH)" if text else
                       "is missing or empty") + f"; {EXIT_51}")
    start, end = dates["Model Start"], dates["Model End"]
    if start and end and end < start:
        findings.append(Finding(
            CFG_002.id, Severity.ERROR,
            f"Model End, {show(end)}, lies before Model Start, {show(start)}. DHSVM computes no "
            "step and ends as after a run, with exit status 0",
            where={"entry": "Model End"}, level="L1"))
    elif start and seconds:
        since = (start - start.replace(hour=0, minute=0, second=0)).seconds
        if since % seconds:
            stop("Model Start", f"= {show(start)} is not a whole number of steps of "
                 f"{seconds / 3600:g} hours after midnight; DHSVM stops ('Invalid starting time "
                 "and timestep combination', exit 9)")
    if findings or not (start and end and seconds):
        return CheckOutput("DHSVM cannot run this period", findings)
    count = int((end - start).total_seconds()) // seconds + 1
    last = start + timedelta(seconds=(count - 1) * seconds)
    if last != end:
        findings.append(Finding(
            CFG_002.id, Severity.INFO,
            f"Model End, {show(end)}, is not the start of a step; the last step begins at "
            f"{show(last)}", where={"entry": "Model End"}, level="L1"))
    return CheckOutput(
        f"{count} steps of {seconds / 3600:g} hours; the first begins {show(start)}, the last "
        f"{show(last)}", findings,
        {"steps": count, "step_hours": seconds / 3600})
