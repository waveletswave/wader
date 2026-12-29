# Camp Branch, a case for EF5

Ten wet days of a forested basin of 3.4 km² in the mountains of western North
Carolina (35.17 N, 83.55 W), as input for EF5 with CREST and kinematic wave
routing. As far as anyone knows, it has no mistake in it: wader has to pass it,
and the tests put mistakes into copies of it.

| | |
|---|---|
| Grid | 76 x 84 cells of 28.16 m, EPSG:32617; 4,276 of them in the basin |
| Period | 2017-04-01 05:00 to 2017-04-11 05:00 UTC, 240 steps of an hour |
| Gauges | the outlet and 38 river reaches |
| Written by | casewright 0.1.0.dev0 on 2026-12-28, the preprocessor in [DHSVM_Stream_Toolkit_ThatWorks](https://github.com/waveletswave/DHSVM_Stream_Toolkit_ThatWorks) (pull request 75) |
| Flow at the outlet | 3.91 mm in the ten days, by EF5 `ac5b513` |

## Why it is in the repository

wader does not commit reference data (rule 3 of `CLAUDE.md`). This case is an
exception, which the maintainer allowed on 2026-12-28, for these reasons:

- **There is no place to fetch it from.** The cases of DHSVM come from PNNL's
  repository. EF5's own has no case of a real basin: its tests make up their
  terrain and their weather. This one was made for the tests of wader.
- **All of it may be passed on.** Its numbers are public data and what the
  preprocessor computes from them; the terms are below. No measurements of the
  basin are in it, and nothing from a model that others have set up.
- **It is small:** 0.43 MB of text, which git packs into 0.12 MB.

Whoever adds another case needs all three, and has to ask first.

## Where the numbers come from

| What | Source | Terms |
|---|---|---|
| Elevations, and from them the directions, the flow accumulation, the slopes and the soil depth | U.S. Geological Survey, 3D Elevation Program, 1 arc-second, tile `USGS_1_n36w084_20220725` | [public domain](https://catalog.data.gov/dataset/1-arc-second-digital-elevation-models-dems-usgs-national-map-3dep-downloadable-data-collec) |
| Soil texture (all of it sandy loam) | USDA-NRCS, Soil Landscapes of the United States, SOLUS100; Nauman et al. (2024), [doi:10.1002/saj2.20769](https://doi.org/10.1002/saj2.20769) | [public domain](https://catalog.data.gov/dataset/soil-landscapes-of-the-united-states-100-meter-solus100-soil-property-maps) |
| Land cover of 2016 | U.S. Geological Survey, Annual National Land Cover Database, Collection 1, [doi:10.5066/P94UXNTS](https://doi.org/10.5066/P94UXNTS) | [CC0 1.0](https://www.usgs.gov/data/annual-national-land-cover-database-nlcd-collection-1-products-ver-11-june-2025) |
| Precipitation, and the weather behind the evapotranspiration | NOAA, Analysis of Record for Calibration (AORC) v1.1, read on 2026-12-28 from [registry.opendata.aws/noaa-nws-aorc](https://registry.opendata.aws/noaa-nws-aorc/) | open to the public for any use; NOAA asks to be named, and does not endorse what is made of its data |
| Outline of the basin | the maintainer of both repositories | as this repository |
| Width and depth of the channels, for ALPHA | regression for the Appalachian Highlands of Bieger et al. (2015), [doi:10.1111/jawr.12282](https://doi.org/10.1111/jawr.12282), Table 3 | published numbers |
| Roughness of the ground, for ALPHA0 | Flamig et al. (2020), [doi:10.5194/gmd-13-4943-2020](https://doi.org/10.5194/gmd-13-4943-2020), Table 5 | published numbers |

The parameters are derived from these maps and not calibrated. `build.txt` names
each of them with its origin, and says what else the preprocessor found.

## What it holds

| File | Numbers |
|---|---|
| `control.txt` | the control file, as the preprocessor wrote it |
| `terrain/` | elevation (m), directions in the codes of ESRI, and flow accumulation (cells), as the preprocessor wrote them |
| `parameters/` | ALPHA, ALPHA0, LEAKI, TH and UNDER of each cell; 0 is outside the basin. WM, B and FC have one number for all cells, which is in `make.py` |
| `weather/` | `precip.csv` and `pet.csv` have mm/h of rain and of reference evapotranspiration for the ten cells of AORC over the basin, by the end of each hour (UTC); `cells.asc` says which of them each cell lies in |
| `flow.csv` | the flow at the 39 gauges in l/s, as EF5 gave it to the preprocessor |
| `case.yaml`, `build.txt` | the configuration of the preprocessor, and what it said |

EF5 reads none of this but the control file and the terrain. `make.py` writes the
rest as the 488 GeoTIFFs that the control file names:

```bash
python cases/camp_branch/make.py DIR
cd DIR/ef5 && ef5 control.txt          # less than a second
wader check ef5 control.txt
```

The preprocessor had written GeoTIFFs of its own. Here they are text, which can be
read and compared in a pull request. Nothing is rounded: `make.py` compares the
checksum of all numbers with that of the preprocessor's files, and with both of
them EF5 writes the same flow and the same states, byte for byte.

EF5 adds to `output/discharge.csv`. Remove it before you run EF5 again.
