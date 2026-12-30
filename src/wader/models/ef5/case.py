"""An EF5 setup as EF5 sees it: the control file plus the files that it names.

EF5 opens a path as it stands in the control file (``fopen``, ``XTIFFOpen``), so a relative one
counts from the directory in which EF5 is started, not from the control file. ``Ef5Case``
therefore takes a working directory; it defaults to the current directory, like EF5.

Source references are to chrimerss/EF5@ac5b513 (src/).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from wader.core.rules import InputProblem
from wader.models.ef5.control import Basic, Basin, Control, Rejected, Task, file_name, say_time
from wader.models.ef5.grids import Grid, Unreadable, read_grid
from wader.models.ef5.network import Carved, Terrain, carve, load

SIMULATIONS = ("simu", "simu_rp")


@dataclass
class BasicGrids:
    dem: Grid
    ddm: Grid
    fam: Grid


class Ef5Case:
    def __init__(self, control_path: str | Path, workdir: str | Path | None = None) -> None:
        self.control_path = Path(control_path)
        self.workdir = Path(workdir) if workdir is not None else Path.cwd()
        if not self.workdir.is_dir():
            raise InputProblem(f"working directory {self.workdir} does not exist")
        try:
            text = self.control_path.read_bytes().decode("latin-1")
        except OSError as exc:
            raise InputProblem(f"cannot read EF5 control file {control_path}: {exc}") from exc
        try:
            self.control = Control.read(text)
        except Rejected as exc:
            raise InputProblem(f"EF5 refuses {control_path} and ends with exit status 1; "
                               f"{exc}") from exc
        if not self.control.runs:  # ExecutionController.cpp:33-36
            raise InputProblem(f"{control_path} has no section [Execute]: EF5 computes nothing "
                               "and ends with exit status 0")
        if self.control.basic is None:  # BasicGrids.cpp:65
            raise InputProblem(f"{control_path} has no section [Basic]: EF5 crashes")
        self._grids: dict[tuple[str, str], Grid] = {}
        self._carved: dict[tuple, Carved] = {}

    @property
    def basic(self) -> Basic:
        return self.control.basic

    @cached_property
    def tasks(self) -> list[Task]:
        """The tasks that EF5 runs, each one once."""
        return list({task.name: task for task in self.control.runs}.values())

    @property
    def simulations(self) -> list[Task]:
        return [task for task in self.tasks if task.style in SIMULATIONS]

    def path(self, text: str) -> Path:
        """The file that EF5 opens for a path of the control file."""
        return self.workdir / file_name(text)

    def grid(self, text: str, kind: str) -> Grid:
        """A grid that EF5 cannot do without. ``kind`` is ``tif``, or ``any`` for the DEM, the
        directions and the flow accumulation, which EF5 tells apart by the ending of the name
        (BasicGrids.cpp:65-107)."""
        key = (text, kind)
        if key not in self._grids:
            if kind == "any":
                if "." not in text:
                    raise InputProblem(f"EF5 crashes: there is no dot in the name {text!r}")
                kind = "asc" if text[text.rindex("."):].lower() == ".asc" else "tif"
            try:
                self._grids[key] = read_grid(self.path(text), kind)
            except Unreadable as exc:
                raise InputProblem(f"EF5 computes nothing and ends with exit status 0: {text} "
                                   f"{exc}") from exc
        return self._grids[key]

    @cached_property
    def basic_grids(self) -> BasicGrids:
        return BasicGrids(*(self.grid(t, "any") for t in (self.basic.dem, self.basic.ddm,
                                                          self.basic.fam)))

    @cached_property
    def terrain(self) -> Terrain:
        g = self.basic_grids
        return load(g.dem, g.ddm, g.fam, self.basic.esri)

    def carved(self, task: Task) -> Carved:
        """The cells that EF5 computes in a task."""
        sets = list(task.sets.values())
        key = (task.basin.name, *(s.name for s in sets), task.default and task.default.name)
        if key not in self._carved:
            self._carved[key] = carve(
                self.terrain, self.basic, task.basin.gauges,
                lambda gauge: all(gauge in s.numbers or task.default in s.numbers for s in sets))
        return self._carved[key]

    def summary(self) -> dict[str, str]:
        out = {}
        for task in self.tasks:
            models = ", ".join(m.upper() for m in (task.water, task.routing, task.snow) if m)
            period = "" if None in (task.begin, task.end) else (
                f", {say_time(task.begin)} to {say_time(task.end)}")
            out[f"task {task.name}"] = (f"{task.style.upper()}, {models}, steps of {task.step}"
                                        f"{period}")
        return out


__all__ = ["BasicGrids", "Basin", "Ef5Case", "SIMULATIONS"]
