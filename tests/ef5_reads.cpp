// What EF5's own readers make of control files and grids, without the model.
//
//   ef5_reads control FILE...   what ParseConfig takes from each control file, or that it refuses it
//   ef5_reads grid FILE...      the grid in each file, by the ending of its name: asc, bif or tif
//   ef5_reads place FILE X Y    column and row of each place (more X Y can follow)
//   ef5_reads project LON LAT   the place in EF5's Lambert azimuthal projection
//   ef5_reads tiffs DIR         writes one grid as GeoTIFFs of every kind that libtiff knows
//
// The lines of this program begin with "@"; all others are EF5's own messages. Compile it with the
// objects of EF5, all but EF5.o: see tests/ef5_setups.py.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <zlib.h>

#define private public  // the sections keep what they have read to themselves
#include "AscGrid.h"
#include "BasicConfigSection.h"
#include "BasinConfigSection.h"
#include "BifGrid.h"
#include "Config.h"
#include "EnsTaskConfigSection.h"
#include "ExecuteConfigSection.h"
#include "GaugeConfigSection.h"
#include "LAEAProjection.h"
#include "Model.h"
#include "PETConfigSection.h"
#include "ParamSetConfigSection.h"
#include "PrecipConfigSection.h"
#include "TaskConfigSection.h"
#include "TempConfigSection.h"
#include "TifGrid.h"
#include "xtiffio.h"
#undef private

static const char UNITS[] = "ymdhus?";

template <class T> static std::string name_of(std::map<std::string, T *> &all, T *one) {
  for (auto &p : all)
    if (p.second == one)
      return p.first;
  return "?";
}

static void step(const char *what, TimeUnit *u) {
  printf(" %s=%d%c", what, u->timeModifier, UNITS[u->timeUnit]);
}

static void dated(DatedName *n) {
  printf(" file=%s", n->inUseName);
  for (int i = 0; i < TIME_UNIT_QTY; i++)
    printf(",%d", n->inUseTimeParts[i] ? (int)(n->timeParts[i] - n->inUseName) : -1);
}

template <class T> static void forcing(const char *kind, std::map<std::string, T *> &all,
                                       const char *const *types) {
  for (auto &p : all) {
    printf("@%s [%s] type=%s loc=%s", kind, p.first.c_str(), types[p.second->type.type],
           p.second->loc);
    step("freq", &p.second->freq);
    dated(&p.second->fileName);
    printf("\n");
  }
}

template <class T> static void sets(const char *const *models, std::map<std::string, T *> *all,
                                    int count, const int *sizes, const char ***names) {
  for (int m = 0; m < count; m++)
    for (auto &p : all[m]) {
      printf("@set %s [%s]", models[m], p.first.c_str());
      for (int i = 0; i < sizes[m]; i++)
        printf(" %s_grid=%s", names[m][i], p.second->paramGrids[i].c_str());
      printf("\n");
      std::map<std::string, float *> sorted;
      for (auto &q : p.second->paramSettings)
        sorted[q.first->GetName()] = q.second;
      for (auto &q : sorted) {
        printf("@numbers %s [%s] %s", models[m], p.first.c_str(), q.first.c_str());
        for (int i = 0; i < sizes[m]; i++)
          printf(" %.9g", q.second[i]);
        printf("\n");
      }
    }
}

static const char *pick(const char *const *names, int i, int count) {
  return i < count ? names[i] : "";
}

static void control(const char *file) {
  Config config(file);
  if (config.ParseConfig() != CONFIG_SUCCESS) {
    printf("\n@refused\n");
    return;
  }
  printf("\n@accepted\n");
  if (g_basicConfig)
    printf("@basic dem=%s ddm=%s fam=%s proj=%d esri=%d self=%d\n", g_basicConfig->DEM,
           g_basicConfig->DDM, g_basicConfig->FAM, g_basicConfig->projection,
           g_basicConfig->esriDDM, g_basicConfig->selfFAM);
  extern const char *precipTypeStrings[], *petTypeStrings[], *tempTypeStrings[];
  forcing("precip", g_precipConfigs, precipTypeStrings);
  forcing("pet", g_petConfigs, petTypeStrings);
  forcing("temp", g_tempConfigs, tempTypeStrings);
  for (auto &p : g_precipConfigs)
    printf("@per %s %lu\n", p.first.c_str(), p.second->GetUnitTime()->GetTimeInSec());
  for (auto &p : g_petConfigs)
    printf("@per %s %lu\n", p.first.c_str(),
           p.second->isTemp ? 0 : p.second->GetUnitTime()->GetTimeInSec());
  for (auto &p : g_gaugeConfigs) {
    GaugeConfigSection *g = p.second;
    printf("@gauge [%s]", p.first.c_str());
    if (g->latSet) printf(" lat=%.9g", g->lat);
    if (g->lonSet) printf(" lon=%.9g", g->lon);
    if (g->xSet) printf(" x=%ld", g->gridLoc.x);
    if (g->ySet) printf(" y=%ld", g->gridLoc.y);
    if (g->obsFlowAccumSet) printf(" area=%.9g", g->obsFlowAccum);
    printf(" up=%d\n", g->continueUpstream);
  }
  for (auto &p : g_basinConfigs) {
    printf("@basin [%s]", p.first.c_str());
    for (auto *g : *p.second->GetGauges())
      printf(" %s", g->GetName());
    printf("\n");
  }
  sets(modelStrings, g_paramSetConfigs, MODEL_QTY, numModelParams, modelParamStrings);
  sets(routeStrings, g_routingParamSetConfigs, ROUTE_QTY, numRouteParams, routeParamStrings);
  sets(snowStrings, g_snowParamSetConfigs, SNOW_QTY, numSnowParams, snowParamStrings);
  sets(inundationStrings, g_inundationParamSetConfigs, INUNDATION_QTY, numInundationParams,
       inundationParamStrings);
  for (auto &p : g_taskConfigs) {
    TaskConfigSection *t = p.second;
    printf("@task [%s] %s %s %s %s %s basin=%s", p.first.c_str(), runStyleStrings[t->style],
           modelStrings[t->model], pick(routeStrings, t->routing, ROUTE_QTY),
           pick(snowStrings, t->snow, SNOW_QTY),
           pick(inundationStrings, t->inundation, INUNDATION_QTY),
           name_of(g_basinConfigs, t->basin).c_str());
    if (t->defaultGauge) printf(" default=%s", t->defaultGauge->GetName());
    printf(" precip=%s pet=%s", name_of(g_precipConfigs, t->precip).c_str(),
           name_of(g_petConfigs, t->pet).c_str());
    if (t->qpfSet) printf(" precipforecast=%s", name_of(g_precipConfigs, t->qpf).c_str());
    if (t->tempSet) printf(" temp=%s", name_of(g_tempConfigs, t->temp).c_str());
    if (t->tempFSet) printf(" tempforecast=%s", name_of(g_tempConfigs, t->tempf).c_str());
    printf(" water=%s", t->params->GetName());
    if (t->routingParamsSet) printf(" routing=%s", t->paramsRouting->GetName());
    if (t->snowParamsSet) printf(" snow=%s", t->paramsSnow->GetName());
    step("step", &t->timeStep);
    if (t->timestepLRSet) step("long", &t->timeStepLR);
    // a period without a time leaves what stood in the memory
    if (!t->timeBegins.empty()) printf(" begin=%ld", (long)t->timeBegin.currentTimeSec);
    if (!t->timeEnds.empty()) printf(" end=%ld", (long)t->timeEnd.currentTimeSec);
    if (t->timeBeginLRSet) printf(" from=%ld", (long)t->timeBeginLR.currentTimeSec);
    if (t->timeWarmEndSet) printf(" warm=%ld", (long)t->timeWarmEnd.currentTimeSec);
    if (t->timeStateSet) printf(" state=%ld", (long)t->timeState.currentTimeSec);
    printf(" output=%s", t->output);
    if (t->stateSet) printf(" states=%s", t->state);
    printf(" preload=%s\n", t->preloadFile);
  }
  if (g_executeConfig) {
    printf("@execute");
    for (auto *t : *g_executeConfig->GetTasks())
      printf(" %s", t->GetName());
    printf("\n");
  }
}

static FloatGrid *load(const char *file) {
  const char *dot = strrchr(file, '.');
  if (dot && !strcmp(dot, ".asc")) return ReadFloatAscGrid((char *)file);
  if (dot && !strcmp(dot, ".bif")) return ReadFloatBifGrid((char *)file);
  return ReadFloatTifGrid(file);
}

static void grid(const char *file) {
  FloatGrid *g = load(file);
  if (!g) {
    printf("\n@none\n");
    return;
  }
  unsigned long crc = crc32(0L, Z_NULL, 0);
  for (long row = 0; row < g->numRows; row++)
    crc = crc32(crc, (const Bytef *)g->data[row], (uInt)(g->numCols * sizeof(float)));
  printf("\n@grid %ld %ld cell=%.17g left=%.17g top=%.17g bottom=%.17g right=%.17g nodata=%.9g "
         "crc=%08lx\n", g->numRows, g->numCols, g->cellSize, g->extent.left, g->extent.top,
         g->extent.bottom, g->extent.right, g->noData, crc);
}

// Rows of runs, of slopes and of noise, with some cells without data.
static float cell_of(int row, int col) {
  if (row < 3 && col < 5) return -9999;
  if (row % 6 == 0) return 7;
  if (row % 3 == 0) return (float)(col / 6);
  if (row % 3 == 1) return 0.125f * row * col - 40;
  return (float)((row * 7919 + col * 104729) % 10007) / 97.0f;
}

static void tiffs(const std::string &dir) {
  const int ROWS = 90, COLUMNS = 83;  // enough for the table of LZW to begin anew
  TIFFSetWarningHandler(NULL);
  ReadFloatTifGrid("/dev/null");  // makes the tag of the missing value known to libtiff
  for (int compression : {COMPRESSION_NONE, COMPRESSION_LZW, COMPRESSION_ADOBE_DEFLATE,
                          COMPRESSION_DEFLATE, COMPRESSION_PACKBITS})
    for (int predictor = 1; predictor <= 3; predictor++)
      for (const char *mode : {"wl", "wb", "wl8", "wb8"})
        for (int strip : {1, 7, ROWS, 1000}) {
          bool simple = compression == COMPRESSION_NONE || compression == COMPRESSION_PACKBITS;
          if (simple && predictor > 1) continue;
          char name[64];
          snprintf(name, sizeof(name), "/%d_%d_%s_%d.tif", compression, predictor, mode, strip);
          TIFF *t = XTIFFOpen((dir + name).c_str(), mode);
          double scale[3] = {28.15774, 28.15774, 0}, tie[6] = {0, 0, 0, 266563.3, 3896450.5, 0};
          TIFFSetField(t, TIFFTAG_IMAGEWIDTH, COLUMNS);
          TIFFSetField(t, TIFFTAG_IMAGELENGTH, ROWS);
          TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 32);
          TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1);
          TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
          TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
          TIFFSetField(t, TIFFTAG_COMPRESSION, compression);
          if (!simple) TIFFSetField(t, TIFFTAG_PREDICTOR, predictor);
          TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, strip);
          TIFFSetField(t, TIFFTAG_GEOPIXELSCALE, 3, scale);
          TIFFSetField(t, TIFFTAG_GEOTIEPOINTS, 6, tie);
          if (strip != 7) TIFFSetField(t, 42113, "-9999");
          for (int row = 0; row < ROWS; row++) {
            std::vector<float> line(COLUMNS);
            for (int col = 0; col < COLUMNS; col++)
              line[col] = cell_of(row, col);
            TIFFWriteScanline(t, line.data(), row, 0);
          }
          XTIFFClose(t);
        }
}

int main(int argc, char *argv[]) {
  std::string what = argc > 1 ? argv[1] : "";
  if (what == "project" && argc == 4) {
    LAEAProjection p;
    float x, y;
    p.ReprojectPoint((float)atof(argv[2]), (float)atof(argv[3]), &x, &y);
    printf("@at %.9g %.9g\n", x, y);
  } else if (what == "place" && argc > 2) {
    FloatGrid *g = load(argv[2]);
    for (int i = 3; g && i + 1 < argc; i += 2) {
      GridLoc at;
      bool inside = g->GetGridLoc((float)atof(argv[i]), (float)atof(argv[i + 1]), &at);
      printf("@at %ld %ld %d\n", at.x, at.y, inside);
    }
  } else if (what == "tiffs" && argc == 3) {
    tiffs(argv[2]);
  } else if (what == "control" || what == "grid") {
    for (int i = 2; i < argc; i++) {  // each file in a process of its own: EF5 keeps what it reads
      printf("@file %s\n", argv[i]);
      fflush(stdout);
      pid_t child = fork();
      if (child == 0) {
        (what == "control" ? control : grid)(argv[i]);
        fflush(stdout);
        _exit(0);
      }
      int status;
      waitpid(child, &status, 0);
      if (!WIFEXITED(status))
        printf("\n@crashed\n");
    }
  } else {
    fprintf(stderr, "ef5_reads control|grid|place|project|tiffs ...\n");
    return 2;
  }
  return 0;
}
