#include "gecko/gecko.h"

#include <stdio.h>

int main(void) {
  if (gecko_init() != GECKO_OK) {
    fprintf(stderr, "Failed to initialize Gecko\n");
    return 1;
  }

  gecko_hardware_report_t hw;
  if (gecko_detect_hardware(&hw) == GECKO_OK) {
    printf("Gecko CPU: %s (%s, %u cores)\n", hw.cpu_brand, hw.cpu_arch, hw.logical_cores);
    printf("Gecko Metal: available=%d (%s)\n", hw.metal_available, hw.metal_name);
    printf("Recommended backend: %s\n", hw.recommended_backend);
  }

  gecko_shutdown();
  return 0;
}
