# CLAUDE.md: working rules for wader

These rules apply to every change, whether a person or an AI agent makes it.
They come from section 0 of the project brief.

## What wader is

wader is a referee, not another preprocessor. It checks model setups produced
by any generator: WW-DHSVM, DHSVM_Stream_Toolkit, PNNL scripts, or a script an
AI agent wrote. Do not add setup-generation features, and keep wader
independent of every generator, so that its verdicts can be trusted.

## Rules

1. **Cite every claim about DHSVM behaviour.** Give the source location
   (`file:line` in pnnl/DHSVM-PNNL master `e6f333d`, under
   `DHSVM/sourcecode/`) and one of these statuses:
   - `verified-source`: read in the DHSVM source;
   - `verified-experiment`: reproduced by running DHSVM;
   - `reported`: taken from WW-DHSVM documentation or other people, not re-checked;
   - `unverified`: believed but not yet checked.

   In code, this is the `evidence` of each `RuleInfo`. In docstrings and
   comments, cite `file:line`.
2. **Every rule needs two tests:** a mutation test showing that the rule catches
   its error, and a test on a clean reference case showing that it raises no
   false alarm. Add the mutation operator to
   `src/wader/models/dhsvm/mutate.py` (or `mutate_vegetation.py`,
   `mutate_forcing.py`) and list it in the rule's `mutations`.
3. **Never commit reference data.** Fetch data from upstream at test time and
   cache it locally (`${WADER_CACHE:-~/.cache/wader}`). The pinned commit of
   DHSVM-PNNL has no license file. Upstream added one on 2026-12-19
   (`LICENSE.txt`, commit `d9a7d10`); it covers DHSVM and does not mention the
   data of the test cases.
4. **Do not open pull requests against WW-DHSVM directly.** Write problems up as
   issues first; its maintainer asked for issue-first.
5. **Keep DHSVM output directory paths short** (about 80 characters at most).
   DHSVM builds output file names in fixed 100-character buffers
   (InitDump.c:70, 97; rule RUN-001). Prefer relative output paths.
6. **Write repository documents in English:** README, CLAUDE.md and code comments.

## Conventions

- **Pinned upstream:** DHSVM-PNNL `e6f333d0e70ed72345d52f1ab83e35317fa92458`.
  If the pin changes, every citation must be re-checked.
- **Read inputs the way DHSVM reads them, quirks included:** first match wins
  for sections and keys, `#` starts a comment, integers go through
  `strtol(..., 0)`, and table integers carry no sign. See
  `models/dhsvm/config.py` and `models/dhsvm/io.py`. When DHSVM's reading
  differs from what the file's author meant, report it as a finding. Do not
  silently pick one reading.
- **Relative paths:** paths in a DHSVM INPUT file resolve against the directory
  DHSVM is started from, not against the INPUT file's directory.
- **Rule IDs:** `DHSVM-<GROUP>-<NNN>`, where GROUP is one of CFG, MAP, NET,
  SOIL, VEG, STA, MET or RUN. Keep the numbering of the brief's rule table.
- **Levels and severities:**
  - L0: DHSVM stops with an error.
  - L1: DHSVM accepts the input, but the results are wrong, the input is
    silently changed, or the run crashes.
  - L2: physical plausibility.

  Severities are error, warning and info. A rule may span levels (`L0/L1`);
  then every finding states its own level (`Finding.level`).
- **One rule owns one defect.** NET-001, NET-007 and NET-010 each cover one
  channel file (network, map, classes) and report everything that makes DHSVM
  reject that file, table errors included; NET-003 covers the links. SOIL-001
  and VEG-001 do the same for the soil table and the vegetation table. CFG-002
  owns the period, CFG-001 the place of the sun, MET-001 the stations and
  whether their files exist, and MET-004 what DHSVM cannot read in them. Do not
  report the same defect from two rules; raise `NotApplicable` and name the
  rule that owns it.
- **Say what DHSVM does, and show it.** A finding says what DHSVM does with
  the input ("DHSVM rejects the network (exit 5)", "DHSVM never uses this
  record"). Every mutation states what DHSVM does with the mutant
  (`MutationInfo.dhsvm`), and `tests/test_dhsvm_runs.py` or
  `tests/test_dhsvm_forcing.py` must run DHSVM on it;
  `test_every_mutation_has_a_dhsvm_experiment` fails otherwise. Reading the
  source is not enough: an experiment corrected the first reading of what
  DHSVM does with map records outside the basin mask.
- **Tests that need data:** mark them `case_data` (a fetched reference case)
  or `dhsvm` (a DHSVM executable). They skip when the data are missing, unless
  `WADER_REQUIRE_CASES=1` is set. CI sets it, so these tests can never be
  skipped silently there.
- **Findings in the reference case are tested as findings.** Chiwawa as
  distributed fails DHSVM-NET-013 (its outlet is written as -1), DHSVM-NET-014
  (the water of 147 cells reaches no channel), DHSVM-CFG-001 (its forcing comes
  three hours late) and DHSVM-RUN-002 (its INPUT names an output directory the
  repository does not contain). `tests/test_chiwawa.py` asserts all four, and
  tests the clean case of those rules on a copy of the INPUT with these things
  put right. Never create files inside the cached case to make a test pass.
- **State directories need short paths.** DHSVM builds state file names in a
  128-character buffer (InitModelState.c:57), which leaves 85 characters for
  the directory. `mutate_case` refuses a longer one, and tests that write a
  state directory use the `short_tmp` fixture, because pytest's own temporary
  paths can be longer than that.

## Commands

```bash
pip install -e '.[dev]'
ruff check .
pytest                                   # synthetic unit tests
scripts/build_dhsvm.sh                   # serial DHSVM, cached
python cases/chiwawa/fetch.py            # Chiwawa reference case, cached
python cases/chiwawa/run.py              # one-month DHSVM run
WADER_REQUIRE_CASES=1 pytest             # everything, as in CI
scripts/demo_reverse_network.sh          # the reversed-network demo
```

## Layout

```
src/wader/core/              rules, findings, registry, reports (model-independent)
src/wader/models/dhsvm/      config.py  INPUT parser (DHSVM semantics), dates
                             io.py      binary maps, stream network/map/class tables
                             case.py    a setup as DHSVM sees it (paths, grid, maps, tables, period)
                             maps.py    which binary maps and state files DHSVM reads, and how many bytes
                             met.py     gridded-met file selection (InitGridMet port)
                             forcing.py the weather stations, what DHSVM reads from their
                                        files, and which record each time step gets
                             sun.py     DHSVM's own sun (CalcSolar.c) beside the true one
                             flow.py    DHSVM's own flow directions (SlopeAspect.c), and
                                        where the water ends that follows them
                             rules/     cfg.py (CFG-*), met.py (MET-*),
                                        net.py (NET-*), channel.py (NET-008, NET-012),
                                        drainage.py (NET-014),
                                        map.py (MAP-*), soil.py (SOIL-*),
                                        vegetation.py (VEG-*), sta.py (STA-*), run.py (RUN-*);
                                        table.py reads and judges the numbers of the soil
                                        and vegetation tables
                             mutate.py  error-injection operators; mutate_vegetation.py has
                                        those of the vegetation table, mutate_forcing.py
                                        those of the weather, the clock and the period
src/wader/cli.py             wader check | rules | mutate | mutations
cases/chiwawa/               fetch.py (sparse checkout), run.py (DHSVM run)
scripts/                     build_dhsvm.sh, demo_reverse_network.sh
tests/                       unit tests and conformance tests (Chiwawa and mutations);
                             dhsvm_directions.c, dhsvm_sun.c and dhsvm_records.c call DHSVM's
                             flow directions, its sun and its reader of station files without
                             the model
```
