// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

#define APXINF_ULTRAFAST_SPEC_VERSION 1u
#define APXINF_ULTRAFAST_IMPLEMENTATION_VERSION 1u

// No pointer, stream, or table position is part of the structural identity.
// Increment spec_version for any layout or semantic change. A change in the
// implementation set or its algorithm revision bumps implementation_version.
typedef struct apxinf_ultrafast_spec {
  uint32_t spec_version;
  uint32_t size;
  uint32_t rows;
  uint32_t implementation_version;
  uint64_t implementation;
  uint64_t build_id[2];
} apxinf_ultrafast_spec_t;

typedef struct apxinf_ultrafast_execution* apxinf_ultrafast_t;
