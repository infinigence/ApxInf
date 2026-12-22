#ifndef APX_PLATFORM_H
#define APX_PLATFORM_H
#include <stddef.h>

// Session-scoped cDSP platform setup: one 8 MiB VTCM region and the
// performance burst profile (cDSP v79 only).
int apx_platform_init(void);
void apx_platform_shutdown(void);
void *apx_platform_vtcm(size_t *bytes);
__attribute__((visibility("hidden")))
unsigned apx_platform_compute_ctx(void);
#endif
