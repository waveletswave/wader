"""Which file of rain, evapotranspiration and temperature EF5 opens for each time step.

``Simulator::LoadForcings`` (Simulator.cpp:833-927) keeps a clock for each forcing. It starts at
``TIME_BEGIN`` and goes on by one ``FREQ`` as soon as the time step has passed it. The name of a
file is made of that clock, so it holds the end of the interval that the file is for: a run that
begins at 05:00 opens the file of 06:00 first, and with ``FREQ=1m`` a run that begins in June
opens the file of July.

Source references are to chrimerss/EF5@ac5b513 (src/).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from wader.core.rules import InputProblem
from wader.models.ef5.control import Forcing, Task

KINDS = {  # the entries of a task: what each names, and the forecast that takes its place
    "precip": ("precipitation", "precipforecast"),
    "pet": ("evapotranspiration", None),
    "temp": ("temperature", "tempforecast"),
}
MOST_STEPS = 5_000_000  # 9 years of minutes; EF5 would need days for more


def steps(task: Task) -> Iterator[int]:
    """The time of each step, which is its end (Simulator.cpp:1357-1358, 1637-1639)."""
    if task.begin is None or task.end is None:
        raise InputProblem(f"task {task.name} has a TIME_BEGIN or TIME_END without a time; EF5 "
                           "takes it from memory that it never set")
    step, long = task.step, task.step_long if task.begin_long is not None else None
    for s in (step, long):
        if s is not None and s.seconds < 1:
            raise InputProblem(f"task {task.name} has a time step of {s}, and EF5 never ends")
    now = step.after(task.begin)
    for _ in range(MOST_STEPS):
        if now > task.end:
            return
        yield now
        if long is not None and task.begin_long <= now:
            step, long = long, None
        now = step.after(now)
    raise InputProblem(f"task {task.name} has more than {MOST_STEPS:,} time steps")


class Clock:
    """The time of the file that is open (Simulator.cpp:840-864). It goes on by one interval at a
    time step, not by more."""

    def __init__(self, forcing: Forcing, begin: int) -> None:
        self.forcing, self.now = forcing, begin
        self.name = forcing.file.text

    def at(self, step: int) -> str:
        if self.now < step:
            self.now = self.forcing.every.after(self.now)
            self.name = self.forcing.file.at(self.now)
        return f"{self.forcing.folder}/{self.name}"


@dataclass
class Use:
    """A file that EF5 opens, and the time steps for which it does."""

    steps: list[int] = field(default_factory=list)
    until: int = 0  # the time in its name


def files(task: Task, key: str) -> dict[str, Use]:
    """The files of ``PRECIP``, ``PET``, ... of a task by the name with which EF5 opens them, in
    the order of the time steps."""
    forcing = task.forcing[key]
    clock, out = Clock(forcing, task.begin), {}
    for step in steps(task):
        use = out.setdefault(clock.at(step), Use())
        use.steps.append(step)
        use.until = clock.now
    return out


def too_fine(task: Task) -> list[str]:
    """The forcings that come more often than there are time steps. EF5 refuses rain and
    evapotranspiration of that kind (Simulator.cpp:84-92)."""
    return [key for key in ("precip", "pet")
            if task.forcing[key].every.seconds < task.step.seconds]
