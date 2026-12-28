"""What DHSVM can be asked to write: the variables of its maps, and the times at which it writes.

``VARIABLES`` is the table of ``VarID.c`` (varinfo, :37-281). DHSVM accepts all of its numbers as
``Map Variable`` and ``Image Variable``, but ``DumpMap`` (ExecDump.c:113-1163) has code for 38 of
the 74 only, and says nothing about the others: DHSVM creates their files and never writes into
them. The numbers below 100 are written in the table with a 0 in front, so they are octal:
``010`` is 8. ``tests/test_dhsvm_input.py`` compares this list with the source and with DHSVM.

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from wader.models.dhsvm.forcing import Steps


@dataclass(frozen=True)
class Variable:
    name: str  # in the name of its file: Map.<name>.bin
    meaning: str
    layers: str = ""  # "vegetation" or "soil", if it has layers
    more: int = 0  # layers besides those: the soil below the canopy
    written: bool = True


def _no(name: str, meaning: str, layers: str = "") -> Variable:
    return Variable(name, meaning, layers, written=False)


VARIABLES = {
    1: _no("Basin.DEM", "elevation"),
    2: _no("Basin.Mask", "basin mask"),
    3: _no("Soil.Type", "soil type"),
    4: _no("Soil.Depth", "soil depth"),
    5: _no("Veg.Type", "vegetation type"),
    6: _no("Travel.Time", "travel time"),
    7: _no("Veg.CanopyGap", "canopy gap"),
    8: _no("Veg.Fract", "fractional coverage of the overstory"),
    9: _no("Veg.LAI", "leaf area index of the overstory"),
    10: _no("Soil.KsLat", "lateral conductivity"),
    11: _no("Soil.Porosity", "porosity", "one"),
    12: _no("Soil.FCap", "field capacity", "one"),
    16: _no("Basin.Slope", "slope"),
    17: _no("Basin.Aspect", "aspect"),
    18: _no("Basin.FlowDir", "flow direction"),
    100: _no("Met.PrecipMultiplier", "precipitation multiplier"),
    101: Variable("Evap.ETot", "evapotranspiration"),
    102: Variable("Evap.EPot", "potential evapotranspiration", "vegetation", 1),
    103: Variable("Evap.EInt", "evaporation of intercepted water", "vegetation", 1),
    104: Variable("Evap.ESoil", "transpiration from each soil layer", "vegetation"),
    105: Variable("Evap.EAct", "actual evaporation and transpiration", "vegetation", 1),
    201: Variable("Precip", "precipitation"),
    202: Variable("Precip.IntRain", "intercepted rain", "vegetation"),
    203: Variable("Precip.IntSnow", "intercepted snow", "vegetation"),
    204: _no("Temp.Instor", "temporary interception storage"),
    205: _no("PRISM.Precip", "PRISM precipitation"),
    206: Variable("SumPrecip", "accumulated precipitation"),
    301: Variable("Rad.ISW", "incoming shortwave radiation"),
    302: Variable("Rad.NSW", "net shortwave radiation"),
    303: Variable("Rad.Beam", "net beam radiation"),
    304: _no("Shade.Factor", "shade factor"),
    305: _no("SkyView.Factor", "sky view factor"),
    401: Variable("Snow.HasSnow", "whether there is snow"),
    402: Variable("Snow.SnowCoverOver", "whether snow can cover the overstory"),
    403: Variable("Snow.LastSnow", "time since the last snowfall"),
    404: Variable("Snow.Swq", "snow water equivalent"),
    405: Variable("Snow.Melt", "snow melt"),
    406: Variable("Snow.PackWater", "liquid water in the snow pack"),
    407: Variable("Snow.TPack", "temperature of the snow pack"),
    408: Variable("Snow.SurfWater", "liquid water in the surface layer of the snow"),
    409: Variable("Snow.TSurf", "temperature of the snow surface"),
    410: Variable("Snow.ColdContent", "cold content of the snow"),
    411: Variable("Snow.Albedo", "snow albedo"),
    412: Variable("Snow.MaxSwe", "highest snow water equivalent of the water year"),
    413: Variable("Snow.MaxSweDate", "date of the highest snow water equivalent"),
    414: Variable("Snow.MeltOutDate", "date on which the snow is gone"),
    501: Variable("Soil.Moist", "soil moisture", "soil"),
    502: Variable("Soil.Perc", "percolation", "soil"),
    503: Variable("Soil.TableDepth", "depth of the water table"),
    504: Variable("Soil.NetFlux", "net flux of water"),
    505: Variable("Soil.TSurf", "surface temperature of the soil"),
    506: Variable("Soil.Qnet", "net radiation"),
    507: Variable("Soil.Qs", "sensible heat flux"),
    508: Variable("Soil.Qe", "latent heat flux"),
    509: Variable("Soil.Qg", "ground heat flux"),
    510: Variable("Soil.Qst", "ground heat storage"),
    511: _no("Soil.Temp", "soil temperature", "soil"),
    512: _no("Soil.Runoff", "water on the ground"),
    513: Variable("SoilMap.IExcess", "surface runoff"),
    514: Variable("SoilMap.InfiltAcc", "accumulated infiltration"),  # with Infiltration = DYNAMIC
    601: _no("WindModel", "wind direction multiplier"),
    602: _no("Precip.Lapse", "precipitation lapse rate"),
    605: _no("RadarMap.Precip", "radar precipitation"),
    701: _no("MetMap.accum_precip", "accumulated precipitation"),
    702: _no("MetMap.air_temp", "air temperature"),
    703: _no("MetMap.windspeed", "wind speed"),
    704: _no("MetMap.humidity", "humidity"),
    800: _no("Ts", "snow threshold"),
    801: _no("Tr", "rain threshold"),
    802: _no("Snow.amax", "albedo of fresh snow"),
    803: _no("Snow.LamdaAcc", "decay of the albedo of cold snow"),
    804: _no("Snow.LamdaMelt", "decay of the albedo of melting snow"),
    805: _no("Snow.MinAlbedoAcc", "least albedo of cold snow"),
    806: _no("Snow.MinAlbedoMelt", "least albedo of melting snow"),
}
INFILTRATION = 514
POTENTIAL = 102


def when_written(steps: Steps, date: datetime) -> str:
    """Why DHSVM never writes a state or a map of this date, or "" if it does. ``ExecDump`` looks
    for the date at the end of each step, when the clock still shows its beginning, and once more
    after the last step, with the clock one step on (MainDHSVM.c:266-407; ExecDump.c:62-108)."""
    since = (date - steps.start).total_seconds()
    if since < 0:
        return "before Model Start"
    if since > steps.count * steps.seconds:
        return "after the end of the run"
    if since % steps.seconds:
        return (f"not at the start of a time step of {steps.hours:g} "
                f"hour{'s' * (steps.hours != 1)}")
    return ""


# ------------------------------------------------------------------ the times of images
def _julian(t: datetime) -> float:
    """``GregorianToJulianDay`` (Calendar.c:432-460): days, which begin at noon."""
    seconds = t.hour * 3600.0 + t.minute * 60 + t.second
    day = t.toordinal() + 1721425
    if seconds < 43200.0:
        return (day - 1) + (seconds + 43200.0) / 3600.0 / 24.0
    return day + (seconds - 43200.0) / 3600.0 / 24.0


def _image_times(first: datetime, last: datetime, seconds: int) -> np.ndarray:
    """The times for which ``InitImageDump`` makes images (InitDump.c:361-381). It counts them as
    days times the whole number of images in a day (``NumberOfSteps``, Calendar.c:172-182), which
    is 0 for an interval above a day, and one more. It adds the interval to the time before."""
    count = int((_julian(last) - _julian(first)) * (86400 // seconds)) + 1
    step = np.full(count, seconds / 86400)
    step[0] = _julian(first)
    return np.cumsum(step)  # one after the other, as in the C code


def images(steps: Steps, first: datetime, last: datetime, seconds: int) -> tuple[int, int]:
    """How many images the INPUT asks for at times at which DHSVM can write, and how many DHSVM
    writes. The clock of a run is its start plus a number of steps, and DHSVM writes an image if
    its time is that of the clock but for the last digit of a double (equal.c:63-77)."""
    asked = sum(not when_written(steps, first + timedelta(seconds=k * seconds))
                for k in range(_within(steps, first, last, seconds)))
    times = _image_times(first, last, seconds)
    begin, step = _julian(steps.start), steps.seconds / 86400
    k = np.rint((times - begin) / step)
    clock = begin + k * step
    met = np.abs(clock - times) <= np.finfo(float).eps * np.abs(times)
    return asked, int((met & (k >= 0) & (k <= steps.count)).sum())


def _within(steps: Steps, first: datetime, last: datetime, seconds: int) -> int:
    """How many of the times come before both the end of the run and ``last``."""
    end = min(last, steps.time(steps.count))
    return int((end - first).total_seconds()) // seconds + 1 if end >= first else 0
