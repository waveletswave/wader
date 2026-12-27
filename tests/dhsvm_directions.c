/* Calls DHSVM's own ElevationSlopeAspect (SlopeAspect.c) without the model.

   usage: directions DEM MASK ROWS COLUMNS CELLSIZE NEIGHBOURS OUTSIDE OUT

   DEM holds 4-byte floats and MASK bytes, as DHSVM reads them. OUT gets nine 4-byte
   integers for each cell of the grid: TopoMap.Dir, eight numbers, and TopoMap.TotalDir.
   tests/test_dhsvm_runs.py compiles this file together with four files of DHSVM's source. */
#include <stdio.h>
#include <stdlib.h>
#include "settings.h"
#include "data.h"
#include "slopeaspect.h"
#include "constants.h"

extern int xdirection4[], ydirection4[], xdirection8[], ydirection8[];

static void read_all(const char *path, void *to, size_t size, size_t count) {
  FILE *file = fopen(path, "rb");
  if (!file || fread(to, size, count, file) != count) {
    fprintf(stderr, "cannot read %s\n", path);
    exit(2);
  }
  fclose(file);
}

int main(int argc, char **argv) {
  if (argc != 9) return 2;
  int rows = atoi(argv[3]), columns = atoi(argv[4]);
  size_t cells = (size_t) rows * columns;
  float *dem = malloc(cells * sizeof(float));
  unsigned char *mask = malloc(cells);
  read_all(argv[1], dem, sizeof(float), cells);
  read_all(argv[2], mask, 1, cells);

  NDIRS = atoi(argv[6]); /* as InitConstants.c:163-177 */
  xdirection = NDIRS == 8 ? xdirection8 : xdirection4;
  ydirection = NDIRS == 8 ? ydirection8 : ydirection4;
  OUTSIDEBASIN = atoi(argv[7]);

  MAPSIZE map = {0};
  map.NX = columns;
  map.NY = rows;
  map.DX = map.DY = atof(argv[5]);
  TOPOPIX **topo = malloc(rows * sizeof(TOPOPIX *));
  for (int y = 0; y < rows; y++) {
    topo[y] = calloc(columns, sizeof(TOPOPIX));
    for (int x = 0; x < columns; x++) {
      topo[y][x].Dem = dem[(size_t) y * columns + x];
      topo[y][x].Mask = mask[(size_t) y * columns + x];
    }
  }
  ElevationSlopeAspect(&map, topo);

  FILE *out = fopen(argv[8], "wb");
  if (!out) return 2;
  for (int y = 0; y < rows; y++)
    for (int x = 0; x < columns; x++) {
      int numbers[9];
      for (int n = 0; n < 8; n++) numbers[n] = n < NDIRS ? topo[y][x].Dir[n] : 0;
      numbers[8] = (int) topo[y][x].TotalDir;
      fwrite(numbers, sizeof(int), 9, out);
    }
  return fclose(out) != 0;
}
