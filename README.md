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

DHSVM is the first supported model. Every rule records the DHSVM behaviour it
relies on, with a source location in
[pnnl/DHSVM-PNNL](https://github.com/pnnl/DHSVM-PNNL) `e6f333d` and whether
that behaviour was verified in the source, verified by running DHSVM, reported
by others, or not yet verified.

Status: pre-alpha. Twenty-five rules so far, for the stream network files, the binary maps,
the soil, the vegetation, the model state and the output directory; see below.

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

wader rules                                     # rules, parameters, evidence
wader mutations                                 # error-injection operators, and what DHSVM does with each
wader mutate dhsvm path/to/INPUT reverse-network -o mutated/
```

Exit codes: 0 no error findings, 1 error findings (`--strict`: warnings too),
2 a rule could not be evaluated.

## Rules

| ID | What it checks | Level | Caught mutations |
|---|---|---|---|
| DHSVM-MAP-001 | Every binary map DHSVM reads exists and holds exactly rows x columns x data sets values of its number type. A short file stops DHSVM; a long one is read without a message, as different numbers | L0/L1 | `truncate-map`, `float64-dem` |
| DHSVM-MAP-002 | Every cell of the grid has a class of the vegetation table and one of the soil table. In the basin any other number stops DHSVM. It also looks up the cells outside the basin: a map that holds 0 there makes it read memory outside the table | L0/L1 | `nodata-veg`, `nodata-soil`, `unknown-veg-class`, `unknown-soil-class` |
| DHSVM-MAP-003 | In every basin cell the soil is deeper than the total root depth of the cell's vegetation class; otherwise DHSVM stops before it reads the network | L0 | `shallow-soil` |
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
| DHSVM-RUN-002 | The output directory exists before the run (DHSVM does not create it and stops after reading all its input), and `Output Directory` ends with `/` (otherwise the output lands next to the directory) | L0/L1 | `missing-output-dir`, `output-no-slash` |
| DHSVM-SOIL-001 | DHSVM accepts the soil table: every entry is there, with one number per layer, and porosity >= field capacity >= wilting point. The porosity is not equal to the field capacity, no value is impossible, and the values are plausible in the units DHSVM wants (m/s, m, kg/m3, Brooks-Corey lambda) | L0/L1/L2 | `field-capacity-above-porosity`, `porosity-at-field-capacity`, `soil-table-units` |
| DHSVM-SOIL-002 | Every cell's soil class has as many layers as its vegetation class has root zones. DHSVM does not compare the two | L1 | `extra-soil-layer`, `missing-soil-layer` |
| DHSVM-SOIL-003 | Every basin cell has a soil depth (no NaN, which DHSVM accepts), and it is a plausible number of metres | L1/L2 | `nan-soil-depth`, `soil-depth-cm` |
| DHSVM-STA-001 | The interception, snow and soil state files that DHSVM restores at start-up exist under the names it builds and hold exactly the data sets it reads for the setup's canopy and soil layers. A short file stops DHSVM; a long one is read without a message, with variables taken from the wrong data sets | L0/L1 | `truncate-state`, `state-extra-layer` |
| DHSVM-VEG-001 | DHSVM accepts the vegetation table: every entry that it reads for the class's canopy layers and the radiation scheme is there, with one number per canopy layer, root zone or month. No fraction is above 1, nothing that DHSVM divides by is 0, no minimum resistance is above the maximum, and the values are plausible in the units DHSVM wants (Pa, m) | L0/L1/L2 | `cover-in-percent`, `vpd-in-kpa` |
| DHSVM-VEG-002 | The overstory has leaf area in every month, otherwise DHSVM stops; the leaf areas are plausible, and highest in the growing season: DHSVM reads January first | L0/L1/L2 | `leafless-overstory`, `lai-from-october` |
| DHSVM-VEG-003 | The root fractions of every canopy layer add up to 1. DHSVM does not test that, and multiplies the transpiration by the sum | L1 | `cumulative-root-fractions` |
| DHSVM-VEG-004 | No basin cell has a vegetation class whose name begins with "Glacier", unless the basin has glaciers: DHSVM puts 5 m of snow water into such cells | L1 | `glacier-class` |
| DHSVM-VEG-005 | If a vegetation class has impervious area, the routing file exists, lists every basin cell row by row, and sends the runoff to cells with a channel | L0/L1 | `impervious-without-file` |
| DHSVM-VEG-006 | The canopy fits the wind profile: the trunk space ends above the understory, otherwise DHSVM stops; every height is above 0; and the wind reference height is above the canopy | L0/L1/L2 | `canopy-height-cm` |

Levels: L0 = DHSVM stops with an error; L1 = DHSVM accepts the input but results
are wrong, the input is silently changed, or the run crashes; L2 = physical
plausibility. A rule that spans levels marks each finding with its own level
(`level` in the JSON report). Run `wader rules` for the evidence behind each rule.

What wader adds lies mostly in L1. Each line below was reproduced by running
DHSVM `e6f333d` on the Chiwawa case with one thing changed
(`tests/test_dhsvm_runs.py`):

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
| `Output Directory` lacks its final `/` | exit 0; the output is written next to the directory, as `outputStreamflow.Only` and so on | RUN-002 |

wader also reports three things in the Chiwawa test case as distributed. Its
outlet is written as `-1`, which DHSVM reads as segment 1 (NET-013). The water
of 147 of its 55,046 basin cells reaches no channel (NET-014). And its INPUT
names an output directory that the repository does not contain, so DHSVM reads
all the input and then stops until someone creates it (RUN-002).

The soil state that comes with the case shows what NET-014 is about. It holds
57.9 mm of water on the ground, up to 433 m deep, and all but a thousandth of it
stands in 34 cells. These are, cell for cell, the ones in which water ends with
four routing neighbours, so the state was most likely made with four. The INPUT
asks for eight. Most of this water then runs off in the first five days, and it
is most of the outlet flow of the first month.

## Reference cases and data

Reference data are not redistributed: DHSVM-PNNL has no license file at the
commit used here, and the license that upstream added on 2026-12-19 does not
mention the test cases. Scripts fetch what is needed from upstream into a local
cache (`${WADER_CACHE:-~/.cache/wader}`):

```bash
scripts/build_dhsvm.sh                 # serial DHSVM at e6f333d -> ~/.cache/wader/dhsvm/e6f333d/bin/DHSVM
python cases/chiwawa/fetch.py          # TestCase/Chiwawa, only the forcing files DHSVM uses
python cases/chiwawa/run.py            # run DHSVM on Chiwawa for one month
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
WADER_REQUIRE_CASES=1 pytest            # also require the Chiwawa case and DHSVM
ruff check .
```

See [CLAUDE.md](CLAUDE.md) for the working rules that apply to every change,
whether made by a person or an AI agent.

## License

MIT. See [LICENSE](LICENSE).
