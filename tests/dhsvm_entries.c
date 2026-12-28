/* Calls DHSVM's own reader of the INPUT (GetInit.c) without the model.

   usage: entries INPUT < NAMES > VALUES

   NAMES has one entry for each line, its section and its name with a tab between them. VALUES
   gets one line for each: a '=' and the value that DHSVM finds, or a '-' if it does not find the
   entry and would take its default. tests/test_dhsvm_input.py compiles this file together with
   files of DHSVM's source. */
#include <stdio.h>
#include <string.h>
#include "settings.h"
#include "data.h"
#include "getinit.h"

#define MISSING "\001"

int main(int argc, char **argv) {
  LISTPTR input = NULL;
  char name[600], value[BUFSIZE + 1];
  if (argc != 2) return 2;
  ReadInitFile(argv[1], &input);
  while (fgets(name, sizeof name, stdin)) {
    name[strcspn(name, "\n")] = '\0';
    char *key = strchr(name, '\t');
    if (!key) return 2;
    *key++ = '\0';
    memset(value, 0, sizeof value);
    GetInitString(name, key, MISSING, value, (unsigned long) BUFSIZE, input);
    if (strcmp(value, MISSING) == 0) puts("-");
    else printf("=%s\n", value);
  }
  return 0;
}
