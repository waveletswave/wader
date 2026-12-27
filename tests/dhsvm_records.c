/* Reads station files with DHSVM's own ReadMetRecord, without the model.

   usage: records YEAR MONTH DAY HOUR STEP COUNT FLAGS LAYERS FILES OUT

   The run begins at the date and has COUNT steps of STEP seconds. FLAGS is a sum: 1 for Sensible
   Heat Flux = TRUE with LAYERS soil layers, 2 for precipitation that does not come from the
   stations, 4 for Precipitation Separation = TRUE, and 8 and 16 for a VARIABLE precipitation and
   temperature lapse rate. FILES has the path of a station file in each line. For each of them OUT
   gets the exit status of DHSVM as a 4-byte integer (0 if it reads a record in every step), the
   number of steps that got one, and the numbers of these as 4-byte floats, 5 + 1 + 2 + 2 a record.
   A child process reads each file, because DHSVM ends the process at an error.
   tests/test_dhsvm_forcing.py compiles this file together with files of DHSVM's source. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "settings.h"
#include "data.h"
#include "constants.h"
#include "functions.h"

int main(int argc, char **argv) {
  if (argc != 11) return 2;
  int dt = atoi(argv[5]), count = atoi(argv[6]), flags = atoi(argv[7]), layers = atoi(argv[8]);
  char path[BUFSIZE + 1];
  FILE *list = fopen(argv[9], "r"), *out = fopen(argv[10], "wb");
  if (!list || !out) return 2;
  char **paths = NULL;
  int n_paths = 0;
  while (fgets(path, sizeof path, list)) {  /* all at once: no file is open in both processes */
    path[strcspn(path, "\n")] = 0;
    paths = realloc(paths, (n_paths + 1) * sizeof *paths);
    paths[n_paths++] = strdup(path);
  }
  fclose(list);
  for (int f = 0; f < n_paths; f++) {
    int pipes[2], status, steps = 0;
    if (pipe(pipes) || fflush(out)) return 2;
    pid_t child = fork();
    if (child == 0) {
      OPTIONSTRUCT options;
      TIMESTRUCT time;
      FILES file;
      DATE start, end;
      memset(&options, 0, sizeof options);
      memset(&time, 0, sizeof time);
      memset(&file, 0, sizeof file);
      close(pipes[0]);
      if (!freopen("/dev/null", "w", stdout) || !freopen("/dev/null", "w", stderr)) _exit(120);
      options.HeatFlux = flags & 1 ? TRUE : FALSE;
      options.PrecipType = flags & 2 ? RADAR : STATION;
      options.PrecipSepr = flags & 4 ? TRUE : FALSE;
      options.PrecipLapse = flags & 8 ? VARIABLE : CONSTANT;
      options.TempLapse = flags & 16 ? VARIABLE : CONSTANT;
      memset(&start, 0, sizeof start);
      start.Year = atoi(argv[1]); start.Month = atoi(argv[2]);
      start.Day = atoi(argv[3]); start.Hour = atoi(argv[4]);
      end = start;
      end.Year += 100;
      InitTime(&time, &start, &end, NULL, NULL, dt);
      strcpy(file.FileName, paths[f]);
      if (!(file.FilePtr = fopen(paths[f], "r"))) _exit(121);
      for (int k = 0; k < count; k++) {
        MET met;
        memset(&met, 0, sizeof met);
        ReadMetRecord(&options, &time.Current, layers, &file, FALSE, &met);
        float numbers[10] = {met.Tair, met.Wind, met.Rh, met.Sin, met.Lin,
                             met.Precip, met.Rain, met.Snow, met.PrecipLapse, met.TempLapse};
        if (write(pipes[1], numbers, sizeof numbers) != sizeof numbers) _exit(122);
        IncreaseTime(&time);
      }
      _exit(0);
    }
    close(pipes[1]);
    size_t got = 0, room = (size_t) count * 10 * sizeof(float);
    char *numbers = malloc(room + 1);
    ssize_t n;
    while ((n = read(pipes[0], numbers + got, room + 1 - got)) > 0) got += n;
    close(pipes[0]);
    waitpid(child, &status, 0);
    status = WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status);
    steps = (int) (got / (10 * sizeof(float)));
    fwrite(&status, sizeof status, 1, out);
    fwrite(&steps, sizeof steps, 1, out);
    fwrite(numbers, sizeof(float), 10 * steps, out);
    free(numbers);
  }
  return fclose(out);
}
