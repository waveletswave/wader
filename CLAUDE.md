# CLAUDE.md: working rules for wader

These rules apply to every change, whether a person or an AI agent makes it.
They come from section 0 of the project brief.

## What wader is

wader is a referee, not another preprocessor. It checks model setups produced
by any generator: WW-DHSVM, DHSVM_Stream_Toolkit, PNNL scripts, or a script an
AI agent wrote. Do not add setup-generation features, and keep wader
independent of every generator, so that its verdicts can be trusted.

## Rules

1. **Cite every claim about what a model does.** Give the source location
   (`file:line` in pnnl/DHSVM-PNNL master `e6f333d`, under
   `DHSVM/sourcecode/`, or in chrimerss/EF5 `ac5b513`, under `src/`) and one of
   these statuses:
   - `verified-source`: read in the source of the model;
   - `verified-experiment`: reproduced by running the model;
   - `reported`: taken from WW-DHSVM documentation or other people, not re-checked;
   - `unverified`: believed but not yet checked.

   In code, this is the `evidence` of each `RuleInfo`. In docstrings and
   comments, cite `file:line`.
2. **Every rule needs two tests:** a mutation test showing that the rule catches
   its error, and a test on a clean reference case showing that it raises no
   false alarm. Add the mutation operator to
   `src/wader/models/dhsvm/mutate.py` (or `mutate_vegetation.py`,
   `mutate_forcing.py`, `mutate_input.py`, `mutate_state.py`), or for EF5 to
   `src/wader/models/ef5/mutate.py`, and list it in the rule's `mutations`.
3. **Never commit reference data.** Fetch data from upstream at test time and
   cache it locally (`${WADER_CACHE:-~/.cache/wader}`). The pinned commit of
   DHSVM-PNNL has no license file. Upstream added one on 2026-12-19
   (`LICENSE.txt`, commit `d9a7d10`); it covers DHSVM and does not mention the
   data of the test cases. The one exception is `cases/camp_branch`, the case for
   EF5, which the maintainer allowed on 2026-12-28: it was made for wader and
   can be fetched from nowhere, all of its data are public, and it is small. Its
   README has the reasons and the sources. Do not add another one without asking.
4. **Do not open pull requests against WW-DHSVM directly.** Write problems up as
   issues first; its maintainer asked for issue-first.
5. **Keep DHSVM output directory paths short** (78 characters at most). DHSVM
   builds output file names in fixed 100-character buffers
   (RouteSubSurface.c:125, 342; InitDump.c:70, 97; rule RUN-001). Prefer
   relative output paths.
6. **Write repository documents in English:** README, CLAUDE.md and code comments.

## Conventions

- **Pinned upstream:** DHSVM-PNNL `e6f333d0e70ed72345d52f1ab83e35317fa92458`
  and EF5 `ac5b5132d1997829ff1f097731219da8991e83af` (chrimerss/EF5). If a pin
  changes, every citation must be re-checked.
- **Read inputs the way DHSVM reads them, quirks included:** first match wins
  for sections and keys, `#` starts a comment, integers go through
  `strtol(..., 0)`, and table integers carry no sign. See
  `models/dhsvm/config.py` and `models/dhsvm/io.py`. When DHSVM's reading
  differs from what the file's author meant, report it as a finding. Do not
  silently pick one reading.
- **EF5 is ported, not guessed.** `models/ef5/` reads the control file, the
  grids, the way over the flow directions and the names of the weather files
  like EF5, in single precision where EF5 has it. The tests compare each of these
  with EF5 on random setups, most of them broken (`tests/ef5_reads.cpp` calls
  EF5's own readers). After a change to the port, run many more of them than the
  tests do. Write these modules from EF5's source, not from what a preprocessor
  checks, so that the two can be held against each other.
- **Relative paths:** paths in a DHSVM INPUT file, and in a control file of EF5,
  resolve against the directory the model is started from, not against the
  directory of that file.
- **Rule IDs:** `DHSVM-<GROUP>-<NNN>`, where GROUP is one of CFG, MAP, NET,
  SOIL, VEG, STA, MET or RUN. Keep the numbering of the brief's rule table. For
  EF5 `EF5-<GROUP>-<NNN>`, with NET, MET, PAR, STA or CFG.
- **Levels and severities:**
  - L0: the model stops with an error. EF5 has exit status 0 then as well, unless
    it refuses its control file.
  - L1: the model accepts the input, but the results are wrong, the input is
    silently changed, or the run crashes.
  - L2: physical plausibility.

  Severities are error, warning and info. A rule may span levels (`L0/L1`);
  then every finding states its own level (`Finding.level`).
- **Say why a limit is what it is.** A number that decides between a finding and
  none is a parameter (`RuleInfo.params`), so that a user can change it, and
  `RuleInfo.reasons` says why it has its value. Take it from what DHSVM itself
  writes or from an experiment, and say when the limit does not fit.
- **One rule owns one defect.** NET-001, NET-007 and NET-010 each cover one
  channel file (network, map, classes) and report everything that makes DHSVM
  reject that file, table errors included; NET-003 covers the links. SOIL-001
  and VEG-001 do the same for the soil table and the vegetation table. CFG-002
  owns the period, CFG-001 the place of the sun, MET-001 the stations and
  whether their files exist, MET-003 the elevations, those of the DEM included,
  and MET-004 what DHSVM cannot read in the station files. CFG-004 owns the
  options and what they need, CFG-005 the grid and the constants, RUN-002
  whether the output directory is there, and RUN-004 the rest of [OUTPUT].
  STA-001 owns whether DHSVM can read the state files, STA-003 and STA-004 what
  they hold. STA-003 leaves out cells whose soil the MAP and SOIL rules report.
  CFG-003 says which lines DHSVM does not read as they stand;
  an entry that is missing for that reason belongs to its own rule, unless
  DHSVM takes a value of its own and goes on. Do not report the same defect
  from two rules; raise `NotApplicable` and name the rule that owns it.
  For EF5, NET-001 owns the directions, the places of the gauges and, until there
  is a rule on the flow accumulation, whether that makes room for the cells.
  MET-001 owns whether the weather files are there and can be read, and PAR-001
  the parameters as numbers and as products with their grids. Cells where a
  parameter grid has no value belong to a rule that is still to come.
- **Say what DHSVM does, and show it.** A finding says what DHSVM does with
  the input ("DHSVM rejects the network (exit 5)", "DHSVM never uses this
  record"). Every mutation states what DHSVM does with the mutant
  (`MutationInfo.dhsvm`), and `tests/test_dhsvm_runs.py`,
  `tests/test_dhsvm_forcing.py`, `tests/test_dhsvm_input.py`,
  `tests/test_dhsvm_states.py` or `tests/test_lawler.py` must run DHSVM on it;
  `test_every_mutation_has_a_dhsvm_experiment` fails otherwise. Reading the
  source is not enough: an experiment corrected the first reading of what
  DHSVM does with map records outside the basin mask. For EF5 the statement is
  `MutationInfo.ef5`, and `tests/test_ef5_runs.py` runs each mutation on both of
  its cases and compares the flow, the cells and `missingQPE` with numbers.
- **Tests that need data:** mark them `case_data` (a fetched reference case)
  or `dhsvm` (a DHSVM executable). They skip when the data are missing, unless
  `WADER_REQUIRE_CASES=1` is set. CI sets it, so these tests can never be
  skipped silently there. The `lawler` fixture then fetches its case itself, and
  the `ef5_bin` fixture builds EF5. Every test that uses EF5 gets the markers
  `ef5` and `case_data` by itself, so CI runs it with the reference cases.
- **Two reference cases.** Chiwawa is a real basin; a year of it takes DHSVM
  minutes. Lawler is a single basin cell with half-hour steps, a network of one
  segment and maps for the snow parameters, and DHSVM computes its winter in a
  fraction of a second. A new rule must hold in both, and a new mutation must
  be caught in both or say why it does not fit (`tests/test_lawler.py` runs all
  of them). What is true of Chiwawa alone is not yet true of DHSVM setups.
- **Two cases for EF5**: Camp Branch, a real basin with 39 gauges and a grid for
  most parameters, and the small case of `tests/ef5_setups.py` with 117 cells,
  which EF5 computes in a hundredth of a second. Both pass every rule, and every
  mutation is run on both. The setups of EF5's own tests, on a geographic grid and
  with CRESTPHYS, have to pass as well (`tests/test_ef5_runs.py`).
- **DHSVM computes the synthetic case** of `tests/conftest.py` in a few
  hundredths of a second, so experiments that need no real basin use it
  (`quick` in `tests/conftest.py`). Keep it a case that DHSVM runs and that
  passes every rule. A winter of Lawler can begin on any day, from the state that
  DHSVM writes of it (`winter` in `tests/test_dhsvm_states.py`).
- **Findings in the reference cases are tested as findings.** Chiwawa as
  distributed fails DHSVM-NET-013 (its outlet is written as -1), DHSVM-NET-014
  (the water of 147 cells reaches no channel), DHSVM-CFG-001 (its forcing comes
  three hours late), DHSVM-CFG-003 (its INPUT sets a multiplier under a name
  that DHSVM no longer looks up), DHSVM-STA-003 (its soil state has negative
  water contents) and DHSVM-RUN-002 (its INPUT names an output directory the
  repository does not contain). `tests/test_chiwawa.py` asserts all six, and
  tests the clean case of those rules on a copy of the INPUT with these things
  put right. Lawler as distributed fails DHSVM-CFG-001 (its forcing
  has three clocks), DHSVM-RUN-002 (again no output directory) and DHSVM-STA-001
  (states for two canopy layers, all 0: a warning), and `tests/test_lawler.py`
  does the same. Never create files inside a cached case to make a test pass,
  other than run directories below its `run/`.
- **State and output directories need short paths.** DHSVM builds state file
  names in a 128-character buffer (InitModelState.c:57), which leaves 85
  characters for the directory, and 78 are left for the output directory.
  `mutate_case` refuses a longer state directory, and tests that write one of
  the two use the `short_tmp` fixture, because pytest's own temporary paths can
  be longer than that.

## Commands

```bash
pip install -e '.[dev]'
ruff check .
pytest                                   # synthetic unit tests
scripts/build_dhsvm.sh                   # serial DHSVM, cached
python cases/chiwawa/fetch.py            # Chiwawa reference case, cached
python cases/chiwawa/run.py              # one-month DHSVM run
python cases/lawler/fetch.py             # Lawler reference case, cached
python cases/lawler/run.py               # DHSVM on it, compared with PNNL's output
bash scripts/build_ef5.sh                # EF5, cached
python cases/camp_branch/make.py DIR     # the case for EF5
WADER_REQUIRE_CASES=1 pytest             # everything, as in CI
scripts/demo_reverse_network.sh          # the reversed-network demo
```

## Layout

```
src/wader/core/              rules, findings, registry, reports (model-independent)
src/wader/models/dhsvm/      config.py  INPUT parser (DHSVM semantics), dates
                             entries.py every entry that DHSVM looks up, what it takes without
                                        it, and entries of other versions
                             io.py      binary maps, stream network/map/class tables
                             case.py    a setup as DHSVM sees it (paths, grid, maps, tables, period)
                             maps.py    which binary maps and state files DHSVM reads, and how many bytes
                             met.py     gridded-met file selection (InitGridMet port)
                             forcing.py the weather stations, what DHSVM reads from their
                                        files, and which record each time step gets
                             sun.py     DHSVM's own sun (CalcSolar.c) beside the true one
                             flow.py    DHSVM's own flow directions (SlopeAspect.c), and
                                        where the water ends that follows them
                             states.py  what the state files hold, and what DHSVM makes of the
                                        water in the soil (InitModelState.c, WaterTableDepth.c)
                             outputs.py the variables that DHSVM can be asked for (VarID.c), and
                                        the times at which it writes
                             rules/     cfg.py (CFG-001, CFG-002), reading.py (CFG-003),
                                        options.py (CFG-004), constants.py (CFG-005),
                                        met.py (MET-*),
                                        net.py (NET-*), channel.py (NET-008, NET-012),
                                        drainage.py (NET-014),
                                        map.py (MAP-*), soil.py (SOIL-*),
                                        vegetation.py (VEG-*), sta.py (STA-001),
                                        stored.py (STA-003, STA-004),
                                        run.py (RUN-002), output.py (RUN-001, -003, -004);
                                        table.py reads and judges the numbers of the soil
                                        and vegetation tables
                             mutate.py  error-injection operators; mutate_vegetation.py has
                                        those of the vegetation table, mutate_forcing.py
                                        those of the weather, the clock and the period,
                                        mutate_input.py those of the INPUT and its output, and
                                        mutate_state.py those of what the state files hold
src/wader/models/ef5/        control.py the control file as EF5 parses it, with its dates
                             grids.py   ASCII grids, GeoTIFFs and BIF as EF5 reads them, and where a
                                        place lies in them
                             network.py the codings of flow directions, and EF5's search for the
                                        cells above its gauges (CarveBasin)
                             forcing.py which file of weather each time step opens
                             parameters.py  units and limits of the parameters, and what each cell
                                        gets of numbers and grids
                             case.py    a setup as EF5 sees it (paths, grids, tasks, cells)
                             rules/     net.py (NET-001), met.py (MET-001), par.py (PAR-001)
                             mutate.py  error-injection operators
src/wader/cli.py             wader check | rules | mutate | mutations, for both models
cases/chiwawa/               fetch.py (sparse checkout), run.py (DHSVM run)
cases/lawler/                the same; run.py compares with the output that PNNL ships
cases/camp_branch/           the case for EF5, as tables of numbers; make.py
scripts/                     build_dhsvm.sh, build_ef5.sh, demo_reverse_network.sh
tests/                       unit tests and conformance tests (Chiwawa, Lawler and mutations);
                             dhsvm_directions.c, dhsvm_sun.c, dhsvm_records.c and
                             dhsvm_entries.c call DHSVM's flow directions, its sun and its
                             readers of station files and of the INPUT without the model;
                             ef5_setups.py makes the setups for EF5 and runs it, and
                             ef5_reads.cpp calls EF5's readers without the model
```
