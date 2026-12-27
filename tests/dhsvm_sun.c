/* Calls DHSVM's own SolarDay and SolarHour (CalcSolar.c) without the model.

   usage: sun LATITUDE LONGITUDE MERIDIAN STEP OUT

   Angles are in degrees and STEP is in hours. OUT gets one 4-byte float for each step of the
   days 1 to 366 of a year: SunMax, in W/m2. The angles become radians as in
   InitConstants.c:466-476, and the calls are those of InitNewDay and InitNewStep
   (InitNewMonth.c:178-185, 270-278). tests/test_dhsvm_forcing.py compiles this file together
   with files of DHSVM's source. */
#include <stdio.h>
#include <stdlib.h>
#include "settings.h"
#include "constants.h"
#include "Calendar.h"
#include "rad.h"

int main(int argc, char **argv) {
  if (argc != 6) return 2;
  float latitude = atof(argv[1]), longitude = atof(argv[2]), meridian = atof(argv[3]);
  latitude *= (float) RADPDEG;
  longitude *= (float) RADPDEG;
  meridian *= (float) RADPDEG;
  int dt = (int) (atof(argv[4]) * SECPHOUR);
  FILE *out = fopen(argv[5], "wb");
  if (!out) return 2;
  for (int day = 1; day <= 366; day++) {
    float noon, declination, half, rise, set, adjustment, distance;
    SolarDay(day, longitude, latitude, meridian, &noon, &declination, &half, &rise, &set,
             &adjustment, &distance);
    for (int step = 0; step < SECPDAY / dt; step++) {
      float height, part, top, azimuth;
      int light;
      SolarHour(latitude, (step + 1) * ((float) dt) / SECPHOUR, ((float) dt) / SECPHOUR, noon,
                declination, rise, set, adjustment, distance, &height, &light, &part, &top,
                &azimuth);
      fwrite(&top, sizeof top, 1, out);
    }
  }
  return fclose(out);
}
