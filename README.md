# wader

*Don't judge a river from the bridge.*

wader checks whether a distributed hydrologic model setup is correct, whichever
tool generated it: a preprocessing package, a lab script, or code an AI agent
wrote an hour ago. It does not build setups. It is the referee.

A setup that runs, closes its water balance, and matches the outlet hydrograph
can still be wrong inside the basin. On the PNNL Chiwawa test case, a stream
network with reversed links reproduced the outlet hydrograph (NSE >= 0.98)
while interior reaches carried 85-99.7% too little water. DHSVM ran it without
a complaint. wader wades in and checks the inside.

wader knows two models, DHSVM and EF5 with CREST. Every rule records the
behaviour of the model that it relies on, with a source location in
[pnnl/DHSVM-PNNL](https://github.com/pnnl/DHSVM-PNNL) `e6f333d` or
[chrimerss/EF5](https://github.com/chrimerss/EF5) `ac5b513`, and whether that
behaviour was verified in the source, verified by running the model, reported by
others, or not yet verified.

Status: pre-alpha. There are forty rules for DHSVM: the entries, options and constants of the INPUT
file, the stream network files, the binary maps, the soil, the vegetation, the weather, the clock
and the period, the model state and the output. EF5 has its first three, for the flow directions,
the files of weather and the parameters. See below.

## Install

```bash
pip install -e '.[dev]'      # Python >= 3.11; numpy is the only runtime dependency
```

## Use

```bash
# Run the rules. Relative paths in the INPUT file are resolved against the
# directory DHSVM would be started from (default: the current directory).
wader check dhsvm path/to/INPUT --workdir path/to/run/dir
wader check dhsvm path/to/INPUT --json          # machine-readable report
wader check dhsvm path/to/INPUT --param max_ground_water_mm=25   # another limit

wader rules                                     # rules, evidence, limits and the reasons for them
wader mutations                                 # error-injection operators, and what DHSVM does with each
wader mutate dhsvm path/to/INPUT reverse-network -o mutated/

# The same for EF5, with its control file
wader check ef5 path/to/control.txt --workdir path/to/run/dir
wader rules ef5
wader mutations ef5
wader mutate ef5 path/to/control.txt missing-rain-file -o mutated/
```

Exit codes: 0 no error findings, 1 error findings (`--strict`: warnings too),
2 a rule could not be evaluated.

## Rules for DHSVM

| ID | What it checks | Level | Caught mutations |
|---|---|---|---|
| DHSVM-CFG-001 | The clock of the forcing and `Time Zone Meridian` agree with the sun: the shortwave lies around noon at the centre of the basin, in every month, and does not jump from one day to the next. DHSVM takes a stamp for the start of its time step and sets the shortwave to 0 where its own sun is down | L0/L1 | `meridian-of-utc` |
| DHSVM-CFG-002 | The time step divides the day, `Model Start` is the start of a step, and `Model End` does not lie before it: then DHSVM computes no step and ends as after a run | L0/L1 | `end-before-start` |
| DHSVM-CFG-003 | DHSVM reads every entry of the INPUT. It asks for its entries by section and name and never looks at the others, so an entry that is misspelt, stands in another section, or belongs to an older DHSVM has no effect. For some, such as `Routing Neighbors`, DHSVM then takes a value of its own and does not say so | L0/L1 | `misspelt-entry`, `entry-in-wrong-section` |
| DHSVM-CFG-004 | DHSVM knows the value of every option, and the options go together and have the entries and files that they need. Maps with swapped bytes, a road network and `Snotel` do not work in this version of DHSVM at all | L0/L1 | `option-in-lower-case`, `gaps-without-light` |
| DHSVM-CFG-005 | The numbers of `[AREA]` and `[CONSTANTS]` are there, possible, and in DHSVM's units: shares of 1 and metres, not percent and millimetres. The centre of the basin lies on the grid, and the basin mask holds the `Outside Basin Value` and another one | L0/L1/L2 | `albedo-in-percent`, `outside-value-not-in-mask` |
| DHSVM-MAP-001 | Every binary map DHSVM reads exists and holds exactly rows x columns x data sets values of its number type. A short file stops DHSVM; a long one is read without a message, as different numbers | L0/L1 | `truncate-map`, `float64-dem` |
| DHSVM-MAP-002 | Every cell of the grid has a class of the vegetation table and one of the soil table. In the basin any other number stops DHSVM. It also looks up the cells outside the basin: a map that holds 0 there makes it read memory outside the table | L0/L1 | `nodata-veg`, `nodata-soil`, `unknown-veg-class`, `unknown-soil-class` |
| DHSVM-MAP-003 | In every basin cell the soil is deeper than the total root depth of the cell's vegetation class; otherwise DHSVM stops before it reads the network | L0 | `shallow-soil` |
| DHSVM-MET-001 | DHSVM finds its weather stations, or the files of its gridded forcing, and uses all of them. It leaves out stations beside the grid without a warning, and runs without any weather if none is left | L0/L1/L2 | `stations-beside-the-grid`, `stray-forcing-file` |
| DHSVM-MET-002 | The numbers of the forcing are in DHSVM's units (degC, m/s, %, W/m2, metres per time step), and none is a mark for missing data. DHSVM tests almost none of them | L0/L1/L2 | `rain-in-mm`, `temperature-in-kelvin` |
| DHSVM-MET-003 | Elevation turns the forcing into plausible weather in every basin cell: the DEM, which has to have an elevation there, the station elevations, both lapse rates, and, as numbers or as maps, the precipitation multiplier and the temperatures that divide snow from rain | L0/L1/L2 | `lapse-rate-sign`, `nodata-in-dem` |
| DHSVM-MET-004 | Every time step finds its record in every station file, otherwise DHSVM stops; and no record is passed over, which it does without a message | L0/L1 | `gap-in-forcing`, `finer-forcing` |
| DHSVM-NET-001 | DHSVM accepts every stream network record: readable fields; ID and order of at least 1; slope and length above 0; IDs unique and at most 65535 | L0/L1 | `zero-slope` |
| DHSVM-NET-003 | Every positive outlet ID names a segment; the links form no cycle; some segment leaves the network | L0/L1 | `dangling-outlet`, `cycle` |
| DHSVM-NET-004 | No link runs uphill: a segment's outlet segment is not higher (lowest DEM cell, tolerance 1 m) | L1 | `reverse-network` |
| DHSVM-NET-005 | Linked segments touch in `stream.map.dat` (gap <= 1.5 cells) | L1 | `jump` |
| DHSVM-NET-006 | The outlet that drains most of the channel network lies at the lowest place of the basin's edge (within 3 cells or 300 m); other outlets drain at most 1% of the channel length; no outlet receives more than 7 segments directly | L1 | `reverse-network`, `cut-main-stem`, `force-wire` |
| DHSVM-NET-007 | DHSVM accepts every stream map record (inside the grid, known segment, no negative value, no negative soil depth in its cell) and uses it (inside the basin mask); no in-basin cell has a channel length of 0; every segment has a record | L0/L1 | `map-swap-row-col`, `zero-length-record` |
| DHSVM-NET-008 | No channel is cut deeper than the soil of its cell. DHSVM replaces such a cut height by 0.95 x soil depth and does not say where | L1 | `deep-cut` |
| DHSVM-NET-010 | Every class a segment uses is defined, with width, bank height and Manning's n above 0; bank height and Manning's n are plausible for the size of the streams that use the class, and the class file is not PNNL's template with its placeholders | L0/L1/L2 | `missing-class`, `placeholder-classes` |
| DHSVM-NET-012 | In every cell the channel (cut width x length, added up over the records) is smaller than the cell. Otherwise the soil beside it gets an area of zero or less | L1 | `wide-channel` |
| DHSVM-NET-013 | The outlet ID is written so DHSVM reads it as an outlet (DHSVM reads `-1` as segment `1`) | L1 | `negative-outlet` |
| DHSVM-NET-014 | On DHSVM's own flow directions, which it takes from the DEM, the water of every basin cell reaches a cell with a channel. Where it does not, it stays on the ground for good. An error above 1% of the basin's water, a warning below | L1 | `pit-in-dem` |
| DHSVM-RUN-001 | `Output Directory` has at most 78 characters, and `Initial State Directory` 85. DHSVM writes a longer path beyond the memory that it has for it | L1 | `long-output-path` |
| DHSVM-RUN-002 | The output directory exists before the run (DHSVM does not create it and stops after reading all its input), and `Output Directory` ends with `/` (otherwise the output lands next to the directory) | L0/L1 | `missing-output-dir`, `output-no-slash` |
| DHSVM-RUN-003 | The output directory does not hold the `saturation_extent.txt` of an earlier run: DHSVM writes all its other files anew, but adds to that one. If it cannot write it, it stops with exit status 0 | L0/L1 | `used-output-directory` |
| DHSVM-RUN-004 | DHSVM writes every state, map, image and pixel that `[OUTPUT]` asks for. It writes states and maps only for the start of a time step or one step after the last. It accepts 74 variables, and can write 38. And at some intervals it writes only the first few images | L0/L1 | `state-off-the-steps`, `map-that-stays-empty` |
| DHSVM-SOIL-001 | DHSVM accepts the soil table: every entry is there, with one number per layer, and porosity >= field capacity >= wilting point. The porosity is not equal to the field capacity, no value is impossible, and the values are plausible in the units DHSVM wants (m/s, m, kg/m3, Brooks-Corey lambda) | L0/L1/L2 | `field-capacity-above-porosity`, `porosity-at-field-capacity`, `soil-table-units` |
| DHSVM-SOIL-002 | Every cell's soil class has as many layers as its vegetation class has root zones. DHSVM does not compare the two | L1 | `extra-soil-layer`, `missing-soil-layer` |
| DHSVM-SOIL-003 | Every basin cell has a soil depth (no NaN, which DHSVM accepts), and it is a plausible number of metres | L1/L2 | `nan-soil-depth`, `soil-depth-cm` |
| DHSVM-STA-001 | The interception, snow and soil state files that DHSVM restores at start-up exist under the names it builds and hold exactly the data sets it reads for the setup's canopy and soil layers. A short file stops DHSVM; a long one is read without a message, with variables taken from the wrong data sets (a warning if these hold the same numbers) | L0/L1 | `truncate-state`, `state-extra-layer` |
| DHSVM-STA-003 | The soil state holds water that the soil of each basin cell can hold, by the soil tables and maps of the setup. No number is missing or below 0, none is above the porosity, the soil below the roots has at least its field capacity, and at most 10 mm on the ground can run off. DHSVM starts from any state, and ends with exit status 0 | L1/L2 | `nan-in-soil-state`, `nodata-in-soil-state`, `soil-state-in-percent` |
| DHSVM-STA-004 | The snow and canopy states hold snow and water that can be: no number is missing, no snow is above 0 degC or holds more liquid water than it can, and there is no more on the canopy than leaves can hold. DHSVM takes the numbers as they are | L0/L1/L2 | `nan-in-snow-state`, `snow-state-in-kelvin`, `canopy-state-in-mm` |
| DHSVM-VEG-001 | DHSVM accepts the vegetation table: every entry that it reads for the class's canopy layers and the radiation scheme is there, with one number per canopy layer, root zone or month. No fraction is above 1, nothing that DHSVM divides by is 0, no minimum resistance is above the maximum, and the values are plausible in the units DHSVM wants (Pa, m) | L0/L1/L2 | `cover-in-percent`, `vpd-in-kpa` |
| DHSVM-VEG-002 | The overstory has leaf area in every month, otherwise DHSVM stops; the leaf areas are plausible, and highest in the growing season: DHSVM reads January first | L0/L1/L2 | `leafless-overstory`, `lai-from-october` |
| DHSVM-VEG-003 | The root fractions of every canopy layer add up to 1. DHSVM does not test that, and multiplies the transpiration by the sum | L1 | `cumulative-root-fractions` |
| DHSVM-VEG-004 | No basin cell has a vegetation class whose name begins with "Glacier", unless the basin has glaciers: DHSVM puts 5 m of snow water into such cells | L1 | `glacier-class` |
| DHSVM-VEG-005 | If a vegetation class has impervious area, the routing file exists, lists every basin cell row by row, and sends the runoff to cells with a channel | L0/L1 | `impervious-without-file` |
| DHSVM-VEG-006 | The canopy fits the wind profile: the trunk space ends above the understory, otherwise DHSVM stops; every height is above 0; and the wind reference height is above the canopy | L0/L1/L2 | `canopy-height-cm` |
| DHSVM-VEG-007 | With `Canopy Gapping`, every gap fits into its cell, and the gap map holds diameters in metres. DHSVM crashes on a larger one. A map of ones and zeros gives gaps of 1 m, which do next to nothing | L1/L2 | `gap-wider-than-its-cell` |

Levels: L0 = the model stops with an error; L1 = the model accepts the input but
results are wrong, the input is silently changed, or the run crashes; L2 =
physical plausibility. A rule that spans levels marks each finding with its own
level (`level` in the JSON report). Run `wader rules` for the evidence behind each
rule.

What wader adds lies mostly in L1. Each line below was reproduced by running
DHSVM `e6f333d` on the Chiwawa case with one thing changed
(`tests/test_dhsvm_runs.py`, `tests/test_dhsvm_forcing.py`,
`tests/test_dhsvm_input.py` and `tests/test_dhsvm_states.py`; the last two run
DHSVM on the small synthetic case of the unit tests as well, and
`tests/test_lawler.py` on PNNL's Lawler case):

| Input | DHSVM | wader |
|---|---|---|
| A segment drains into its own tributary (a cycle) | exit 0, same warnings and mass balance error; the outlet loses over 99% of its flow | NET-003 |
| The main stem ends 0.9 km above the outlet, so the network has two outlets | exit 0, same warnings and mass balance error, same total outflow; the outlet hydrograph loses over 95% of its flow | NET-006 |
| One stream map record has length 0 | exit 0; the outlet hydrograph is NaN | NET-007 |
| The channel of the main stem is 1.5 times as large as its cells | exit 0, same warnings; DHSVM creates water: 32 mm of mass balance error in two days, and 67% more outlet flow | NET-012 |
| One cell of the DEM lies 10 m too low, where the first floods pass | exit 0, same warnings, small mass balance error; the water stays in the hole and the cell beside it, up to 888 m deep after five days, and the outlet loses 36% of its flow | NET-014 |
| `Routing Neighbors` is 4, the default, and not 8 | exit 0, same warnings. The water ends in other places: 57.8 mm stay on the ground that run off with 8, and the outlet has 1.3 instead of 55.9 m3/s in the first five days | NET-014 |
| The DEM is written as 8-byte floats | no read error; stops at the first time step with an unrelated error 47 | MAP-001 |
| The vegetation map holds 0 outside the basin | stops with "Cannot allocate enough memory in function: InitVegMap", or first uses up the memory of the machine; nothing points to the map | MAP-002 |
| Class bank heights are PNNL's template placeholders (0.03-0.10 m) | exit 0; the hydrograph changes. Class widths, in contrast, are never used | NET-010 |
| An outlet ID is written as 65539 | exit 0; read as segment 3 | NET-003 |
| The soil state file is written for one more soil layer (two data sets too many) | exit 0, no message; soil temperatures are read as surface water, and the first outlet flows are over 100 times larger | STA-001 |
| Nine basin cells of the soil state have no number (nan) for the water below the roots | exit 0, same warnings; the mass balance error is NaN, and the hydrograph does not show it | STA-003 |
| Every water content of the soil state is -9999, a mark for missing data | exit 0, one warning less; DHSVM starts with dry soil. In a run over one year, made by hand, the outlet loses 18% of its flow, and 99.6% from November to March | STA-003 |
| The soil state is in percent | exit 0, same warnings; DHSVM starts with every pore full. In a run over one year, made by hand, the outlet has 25% more flow, and four times as much from November to March | STA-003 |
| The temperatures of the snow state are in kelvin | exit 0, same warnings; DHSVM melts more snow in the first time step than there is, and 77 mm of snow water become -52 mm | STA-004 |
| The rain and snow on the canopy are in millimetres | exit 0, same warnings; 240 mm of water fall from the trees in the first time step | STA-004 |
| The field capacity of the soil equals its porosity | exit 0, same warnings; the water table depth is NaN and lateral flow stops. In a run over one year, made by hand, the outlet loses 18% of its flow, and 99% from November to March | SOIL-001 |
| The soil has four layers, the vegetation three root zones | exit 0; the mass balance error is NaN | SOIL-002 |
| The soil has two layers, the vegetation three root zones | exit 0, same warnings, small mass balance error. In a run over one year, made by hand, the outlet loses 13% of its flow, and 97% from November to March | SOIL-002 |
| Nine basin cells have a soil depth of NaN | exit 0, same warnings; the mass balance error is NaN. The hydrograph does not show it: in a run over one year, made by hand, the outlet flow is 0.02% lower | SOIL-003 |
| The soil depth is in centimetres | exit 0, same warnings, small mass balance error. In a run over one year, made by hand, the outlet loses 92% of its flow | SOIL-003 |
| The cut heights of the main stem are twice the soil depth | exit 0; the output is the same, byte for byte, as with 0.95 x soil depth in the file | NET-008 |
| The vapour pressure deficit in the vegetation table is in kPa, 4 for 4000 Pa | exit 0, same warnings, small mass balance error; nothing transpires. In a run over one year, made by hand, the outlet has 8% more flow, and 19% more from November to March | VEG-001 |
| The fractional coverage of the overstory is in percent | exit 0 after two days, while the trees transpire over 50 times as much. In a run over one year, made by hand, DHSVM stops after 24 days with an unrelated error 47 | VEG-001 |
| The understory has a leaf area of 0 in every month | exit 0, same warnings; neither the understory nor the soil below it loses water to the air. In a run over one year, made by hand, the outlet has 8% more flow, and 23% more from November to March | VEG-002 |
| The root fractions are cumulative (0.2 0.6 1.0) | exit 0, same warnings; over twice the transpiration in two days. In a run over one year, made by hand, the outlet has 9% less flow, and 13% less from November to March | VEG-003 |
| The vegetation class is called "Glacier" | exit 0, same warnings; DHSVM puts 5 m of snow water into 98% of the basin, 4,899 mm of mass balance error. In a run over one year, made by hand, the outlet has 4.2 times the flow | VEG-004 |
| The routing file of impervious area sends the runoff to a cell outside the basin | exit 0; the water is lost, 11 mm of mass balance error in two days for 5% impervious area | VEG-005 |
| The trees are 20 m high, and the wind reference height is 10 m | exit 0 with a water balance of NaN, or a stop with an unrelated error 47 | VEG-006 |
| The north and east coordinates of the weather stations are swapped | exit 0, same warnings; every station lies beside the grid and is left out, so there is no rain, no radiation and 0 degC in every step | MET-001 |
| An editor left a copy of one forcing file, with `~` at the end of its name, in the folder of the gridded forcing | exit 0, same warnings; that station counts twice | MET-001 |
| The precipitation is in millimetres | exit 0, same warnings; 1,000 times the rain | MET-002 |
| The relative humidity is a share from 0 to 1 | exit 0, same warnings. In a run over one year, made by hand, the outlet has 5% less flow, and 13% less from November to March | MET-002 |
| `Precipitation Multiplier Map` is 1, for no change | exit 0, same warnings; DHSVM multiplies by 1 plus this number for each metre above the lowest cell, so 1.4 mm of rain become over a metre | MET-003 |
| The Lawler case has its `Snow Threshold` as a map, and the map holds -9999, a mark for missing data | exit 0, same warnings; a winter without snow, where 142 mm of snow water were | MET-003 |
| One basin cell of the DEM holds -9999, a mark for missing data | exit 0, same warnings; the air over that cell is 72 degC warmer, and the outlet of the first five days does not show it. With nan DHSVM stops at the first time step with an unrelated error 47 | MET-003 |
| The elevations of the weather stations are 0 | exit 0, same warnings. In a run over one year, made by hand, the outlet has 22% less flow, and 31% less from November to March | MET-003 |
| The forcing has a record for each hour, and the time step is three hours | exit 0, same warnings; DHSVM uses every third record, so a third of the rain is left. In a run over one year, made by hand, the outlet loses 72% of its flow | MET-004 |
| `Time Zone Meridian` is 0, and the stamps of the forcing are in local time | exit 0, same warnings; DHSVM sets 19% of the shortwave to 0, because its sun is down then. In a run over one year, made by hand, the outlet has 4% less flow, and 7% less from November to March | CFG-001 |
| The time step is a day, and it ends a few minutes after midnight by DHSVM's sun | exit 0; DHSVM takes the end for one before sunrise and sets all shortwave to 0 | CFG-001 |
| `Model End` is a day before `Model Start` | exit 0, "END OF MODEL RUN", a mass balance error of 0 mm; DHSVM has not computed one time step | CFG-002 |
| `Routing Neighbors = 8` is misspelt, or stands in another section | exit 0, same warnings; DHSVM takes 4. In a run over one year, made by hand, the outlet has 7% less flow, and 22% less from November to March | CFG-003 |
| `Canopy Gapping` is TRUE, without the radiation scheme that it needs | stops with "(null) CANOPY GAPPING", because DHSVM has no text for that error | CFG-004 |
| The time steps of the unit hydrograph are hours | a crash without a message: DHSVM takes them for seconds, and leaves its memory | CFG-004 |
| The least albedo of melting snow is in percent, 30 for 0.3 | exit 0, same warnings. In a run over one year, made by hand, the snow hardly melts: 1,437 mm of snow water are left at the end instead of 138 mm, and the outlet loses 96% of its flow | CFG-005 |
| `Rain LAI Multiplier` is in millimetres, 0.1 for 0.0001 m | exit 0, same warnings. In a run over one year, made by hand, the outlet has 1% less flow, and 17% less from November to March | CFG-005 |
| `Center Latitude` and `Center Longitude` are the wrong way round | exit 0; DHSVM has no sun, and no shortwave reaches the ground | CFG-001 |
| Every cell of the basin mask holds the `Outside Basin Value` | exit 0, "END OF MODEL RUN", and a water balance of NaN | CFG-005 |
| A gap in the canopy of the Lawler case is larger than its cell, as with a diameter in feet | a crash without a message: DHSVM has no text for its error 72 | VEG-007 |
| `Output Directory` has 79 characters or more | a crash ("buffer overflow detected") that names no path. Built without guards, DHSVM goes on with damaged memory | RUN-001 |
| `Output Directory` lacks its final `/` | exit 0; the output is written next to the directory, as `outputStreamflow.Only` and so on | RUN-002 |
| `Output Directory` holds an earlier run | exit 0; every file is written anew, but `saturation_extent.txt` holds both runs | RUN-003 |
| The model state is asked for at 01 h, and the time step is three hours | exit 0, same warnings; no state is written, and nothing says so | RUN-004 |
| `Map Variable 1` is 512, the water on the ground | exit 0, "Dumping Maps at" the right date; `Map.Soil.Runoff.bin` stays empty | RUN-004 |
| Hourly images for a week, with a time step of an hour | exit 0; 5 of 169 images are written | RUN-004 |

wader also reports six things in the Chiwawa test case as distributed. Its
outlet is written as `-1`, which DHSVM reads as segment 1 (NET-013). The water
of 147 of its 55,046 basin cells reaches no channel (NET-014). Its forcing comes
three hours late (CFG-001). Its INPUT sets a `Precipitation Multiplier`, which
DHSVM has not looked up since October 2018 (CFG-003). Its soil state has negative
water contents, down to -548 m3/m3 (STA-003). And its INPUT names an output
directory that the repository does not contain, so DHSVM reads all the input and
then stops until someone creates it (RUN-002).

The stamps of that forcing mark the end of three hours: wind and rain are the
same in eight records in a row, always from the stamp 03 to the stamp 00 of the
next day. DHSVM takes a stamp for the start. The light then lies around 15.3 h
by the sun, half of the shortwave is above what the sun gives at the top of the
atmosphere, and DHSVM sets 5.3% of it to 0. With stamps three hours earlier the
outlet has 5.2% more flow over a year, and 3.5% less from November to March.

That multiplier is 0.00015 for each metre above the lowest cell. DHSVM made a map
of it, under the name `Precipitation Multiplier Map`, and takes 0 without one.
Whoever takes the INPUT as a template has a multiplier that does nothing. Under
its new name it gives the outlet 11.1% more flow over a year.

The soil state that comes with the case shows what NET-014 is about. It holds
57.9 mm of water on the ground, up to 433 m deep, and all but a thousandth of it
stands in 34 cells. These are, cell for cell, the ones in which water ends with
four routing neighbours, so the state was most likely made with four. The INPUT
asks for eight. Most of this water then runs off in the first five days, and it
is most of the outlet flow of the first month. STA-003 says how much: 53 mm.

The negative water contents of that state are those of the soil below the roots,
in 3,130 cells. DHSVM takes 0 for them. Its source means to fill this soil up to
the field capacity at the start (InitModelState.c:328-332), but reads the field
capacity of a layer that has none. In 12,110 cells there is less than that, 19.6
mm over the basin, and it is missing from the flow. With this water the outlet
has 1.6% more flow over a year, and 6.0% more from November to March.

The Lawler test case is one basin cell in Idaho over a winter: a forest, a gap
in it, and an opening. DHSVM `e6f333d` gives the output that PNNL ships with it,
number for number, but for one column that an older DHSVM wrote in another unit
(`cases/lawler/run.py`). wader reports three things in it:

- Its forcing has three clocks (CFG-001). Until 02/16/2008 its numbers come in
  pairs, as from hourly data, and the light comes 73 to 102 minutes later than
  the sun. The measurements after that go by the clock on the wall. The light
  comes 35 minutes early until 03/09/2008, when daylight saving time began, and
  22 to 27 minutes late from then on. With one clock for all three parts the
  opening has up to 26 mm less snow water.
- Its interception states are written for two canopy layers, and it has one or
  none (STA-001). This is a warning, because all numbers in them are 0: DHSVM
  gives the same output with states of the right size.
- Its INPUT files name output directories that the repository does not contain
  (RUN-002).

The output that comes with it shows what RUN-003 is about: its three
`saturation_extent.txt` hold 10, 8 and 9 runs, one after the other.

## Rules for EF5

| ID | What it checks | Level | Caught mutations |
|---|---|---|---|
| EF5-MET-001 | EF5 finds a file of rain and one of evapotranspiration for every time step, and one of temperature if it has a snow model. For a file that is missing, or that it cannot read, it takes 0 and goes on. The time in a name is the end of the interval | L0/L1 | `missing-rain-file`, `missing-pet-file`, `rain-named-after-the-beginning` |
| EF5-NET-001 | EF5 reads the flow directions in the coding in which they are written, and every cell that the flow accumulation has above a gauge leads to it. EF5 computes no other cells. The gauges are on cells with a value, and the flow accumulation makes room for all cells, otherwise EF5 crashes | L0/L1 | `grass-directions`, `whitebox-directions`, `hole-in-the-directions` |
| EF5-PAR-001 | The parameters are in EF5's units (`IM` in percent as a number alone, and a share of 1 as its product with a grid; `ISU` in mm per second), none has an impossible value, and each one has an effect. EF5 replaces some impossible values without saying so, and uses no grid for `IWU`, `IGW` and `ISU` | L0/L1/L2 | `impervious-grid-in-percent`, `impervious-share-as-number`, `soil-water-as-grid`, `interflow-in-mm`, `soil-capacity-in-m`, `conductivity-in-m-per-s`, `whole-capacity-beside-a-grid` |

EF5 ends with exit status 1 only if it refuses its control file. Whatever goes
wrong after that, the exit status is 0, unless it crashes. Each line below was
reproduced by running EF5 `ac5b513` on ten days of Camp Branch, a basin of 3.4
km², with one thing changed (`tests/test_ef5_runs.py`). As it is, the outlet has
3.91 mm of flow in these days.

| Input | EF5 | wader |
|---|---|---|
| The flow directions are in the codes of GRASS (1 for north-east), with `ESRIDDM=false`, for EF5's own codes (1 for east) | exit 0, no flow: it finds 1 of 4,276 cells | NET-001 |
| The flow directions are in the codes of WhiteboxTools, with `ESRIDDM=true` | exit 0, no flow; both codings have the powers of 2 from 1 to 128 | NET-001 |
| One cell of the main stem has no direction | exit 0, 1.08 mm; the 3,194 cells that drain through it are left out | NET-001 |
| The flow accumulation is in km², or does not count the cell itself while `SELFFAM=true` | a crash without a message | NET-001 |
| The rain file of the wettest hour is missing | exit 0, 3.05 mm; `missingQPE` in `results.json` is 1 | MET-001 |
| One file of evapotranspiration is missing | exit 0, 3.92 mm; `missingQPE` is 0, and only a line of the log names the file | MET-001 |
| The rain files are named after the beginning of their hours | exit 0, 3.94 mm; all rain comes an hour early, and the last file is missing | MET-001 |
| `IM=1` with a grid of 10 for 10% of impervious area | exit 0, 45.1 mm, as if all of the basin were impervious; with the 10% that are meant 7.97 mm | PAR-001 |
| `IWU=1` with a grid of 50 for 50% of soil water at the start | exit 0, 1.04 mm, as with dry soil: EF5 uses neither the grid nor the number | PAR-001 |
| `ISU=1` for 1 mm of interflow at the start | exit 0, 635 mm: EF5 takes it for mm per second | PAR-001 |
| `WM` is in metres | exit 0, 7.92 mm | PAR-001 |
| `FC` is in metres per second | exit 0, 22.2 mm; the peak is over 14 times as high | PAR-001 |
| `KE=0,8`, with a comma | exit 0, 4.34 mm: EF5 reads 0, so there is no evapotranspiration | PAR-001 |
| `TH` is larger than any flow accumulation | exit 0, no flow: without a channel EF5 loses all interflow | PAR-001 |

wader reads the control file, the grids and the flow directions with its own
port of EF5's code, and the tests compare it with EF5: with its own parser on
damaged control files, with its readers on GeoTIFFs of every kind, and with its
search for cells and its choice of files on random terrains and clocks. Rules on
the flow accumulation, the weather grids themselves, the parameter grids, the
states and the options are still to come. The parameters of the Sacramento,
HyMOD and HP models and of the snow model are not looked at yet.

## Reference cases and data

Reference data are not redistributed: DHSVM-PNNL has no license file at the
commit used here, and the license that upstream added on 2026-12-19 does not
mention the test cases. The one exception is the case for EF5,
[cases/camp_branch](cases/camp_branch/README.md): it was made for these tests
from public data, there is no place to fetch it from, and it is small. Scripts
fetch what is needed from upstream into a local cache
(`${WADER_CACHE:-~/.cache/wader}`):

```bash
scripts/build_dhsvm.sh                 # serial DHSVM at e6f333d -> ~/.cache/wader/dhsvm/e6f333d/bin/DHSVM
python cases/chiwawa/fetch.py          # TestCase/Chiwawa, only the forcing files DHSVM uses
python cases/chiwawa/run.py            # run DHSVM on Chiwawa for one month
python cases/lawler/fetch.py           # TestCase/Lawler, 6 MB
python cases/lawler/run.py             # run DHSVM on Lawler and compare with PNNL's output

bash scripts/build_ef5.sh              # EF5 at ac5b513 -> ~/.cache/wader/ef5/ac5b513/bin/ef5
python cases/camp_branch/make.py DIR   # the case for EF5, from this repository
```

## Demo: a reversed network that DHSVM runs and wader catches

```bash
scripts/demo_reverse_network.sh        # about 1 minute; builds and fetches on first use
```

The demo checks the PNNL Chiwawa network (it passes NET-004/005/006), reverses
its main stem with `wader mutate ... reverse-network` (64 links, 49.9 km of
channel), checks it again, and runs DHSVM on both networks for October 1970:

```
                     DHSVM exit  warnings  mass error  outlet flow (seg 494)
PNNL network                  0         1   -0.052 mm             10.19 m3/s
main stem reversed            0         1   -0.052 mm              0.01 m3/s
```

DHSVM gives no sign that anything changed: same exit status, same warnings,
same mass balance error, and the network's total outflow differs by 0.2%.
wader reports 47 links that climb (up to 168 m) and an outlet 40 km from the
lowest place of the basin's edge.

The full rule set also flags the original PNNL network (DHSVM-NET-013): its
outlet ID is written as `-1`, which DHSVM's table scanner reads as segment `1`,
so the network's "Totals" outflow is 0 at every step. The saved outlet
hydrograph is unaffected. Two one-month runs that differ only in that field
(`-1` vs `0`) confirm it.

## Development

```bash
pytest                                  # unit tests (synthetic cases)
WADER_REQUIRE_CASES=1 pytest            # also require the reference cases, DHSVM and EF5
ruff check .
```

See [CLAUDE.md](CLAUDE.md) for the working rules that apply to every change,
whether made by a person or an AI agent.

## License

MIT. See [LICENSE](LICENSE).
