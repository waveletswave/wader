# Reference cases

Reference data are fetched from upstream into a local cache and never committed
(`${WADER_CACHE:-~/.cache/wader}/cases/`). The pinned commit of DHSVM-PNNL has
no license file, and the license that upstream added on 2026-12-19 does not
mention the data of the test cases, so their redistribution terms are unclear.

`camp_branch`, the case for EF5, is the one exception. It is in this directory,
with the reasons for that and the sources of its data in its own
[README](camp_branch/README.md).

## chiwawa

PNNL's Chiwawa test case (`TestCase/Chiwawa` of pnnl/DHSVM-PNNL `e6f333d`):
446 km², 425 x 300 cells of 90 m, 494 stream segments, Livneh gridded forcing.

| Script | What it does |
|---|---|
| `fetch.py` | Partial clone and sparse checkout of the case. Of the 320 forcing files (3.4 GB), it takes the 13 that DHSVM uses for this basin and trims them to the simulation period. Total download is about 68 MB, in about 10 s. `--verify-selection DHSVM` lets DHSVM choose among empty placeholders for all 320 files and checks that it picks exactly the fetched ones. |
| `run.py` | Runs DHSVM from `<case>/run/<name>/` (default: one month, October 1970). It checks the exit status, the number of time steps (249), NaN values, and the mass balance error, and writes `summary.json`. `--input` runs a mutated setup. |

Layout of the cache:

```
chiwawa-e6f333d/
  MANIFEST.json            commit, files with sha256, forcing selection and its DHSVM check
  TestCase/Chiwawa/        as upstream (INPUT.Chiwawa.Baseline, input/, modelstate/, LivnehForcing/)
  run/<name>/              DHSVM working directories (the INPUT uses ../../TestCase/... paths)
```

## lawler

PNNL's Lawler test case (`TestCase/Lawler` of pnnl/DHSVM-PNNL `e6f333d`): one
basin cell of 90 m in a grid of 3 x 3, in northern Idaho, from 10/01/2007 to
05/15/2008 in steps of half an hour, with weather from one station. Three INPUT
files differ in the canopy: a forest, a gap of 60 m in the forest, and an
opening. PNNL ships the output of its own runs with it.

| Script | What it does |
|---|---|
| `fetch.py` | Partial clone and sparse checkout of the INPUT files, the maps and states, the two station files that the INPUT files name, and PNNL's output. 74 files; the download is about 6 MB and takes about 2 s. Left out are the other station files, the measurements and a program without source. |
| `run.py` | Runs DHSVM on the three setups from `<case>/run/<setup>/`, each over the whole period in less than a second, and compares the output with PNNL's. |

DHSVM `e6f333d`, as `scripts/build_dhsvm.sh` builds it, gives PNNL's numbers:
`Mass.Balance`, `Stream.Flow` and `Streamflow.Only` are the same byte for byte in
all three setups, and so are all columns of `Aggregated.Values` but one. That is
`PotTransp.Story0`, which in PNNL's files is smaller by 1800 x 1800, the square of
the time step in seconds: from commit `9bd7e96` (2019-06-27) to `902bb2a`
(2021-06-10) DHSVM divided it by the time step where it multiplies now. So the
output is from a DHSVM between these two. `Pixel.CENTER` is not compared, because
its columns have changed as well.

Why a second case: Chiwawa has steps of three hours, gridded forcing, a network
of 494 segments and numbers for all its constants. Lawler has none of these, so
it shows where a rule holds only for setups like Chiwawa.

## camp_branch

Ten wet days of Camp Branch, a forested basin of 3.4 km² in western North
Carolina, as input for EF5 with CREST and kinematic wave routing: 4,276 cells of
28 m, 240 steps of an hour, 39 gauges. A preprocessor wrote it from public data,
without a mistake that anyone knows of.

| Script | What it does |
|---|---|
| `make.py` | Writes the 488 GeoTIFFs of the case from tables of numbers, compares their checksum, and puts them beside the control file and the terrain. |

EF5 `ac5b513`, as `scripts/build_ef5.sh` builds it, computes the case in a
quarter of a second and gives the flow that came with it at all 39 gauges.
