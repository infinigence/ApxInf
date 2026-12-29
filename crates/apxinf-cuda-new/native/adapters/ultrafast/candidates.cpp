// SPDX-License-Identifier: Apache-2.0
#include "internal.h"
#include "../../framework/runtime_internal.h"
#include "ultrafast_build.h"

namespace apxinf::ultrafast {
namespace {
#include "ultrafast.inc"
static_assert(sizeof(Spec) == 40);
}  // namespace

// One immutable baseline per (implementation, rows). Only prepare reads the
// registry. There is no best-effort substitution across numerical contracts.
const Implementation& select(const Spec& spec, uint64_t workspace_limit) {
  using framework::Failure;
  if (spec.spec_version != APXINF_ULTRAFAST_SPEC_VERSION || spec.size != sizeof(Spec) ||
      spec.implementation_version != APXINF_ULTRAFAST_IMPLEMENTATION_VERSION ||
      spec.build_id[0] != kBuildId[0] || spec.build_id[1] != kBuildId[1])
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "UltraFast ABI or build mismatch");
  for (const auto& entry : registry) {
    if (entry.id != spec.implementation || entry.rows != spec.rows) continue;
    if (entry.workspace > workspace_limit)
      throw Failure(APXINF_STATUS_UNSUPPORTED, "insufficient UltraFast workspace");
    return entry;
  }
  throw Failure(APXINF_STATUS_UNSUPPORTED, "unknown UltraFast implementation or shape");
}

}  // namespace apxinf::ultrafast
