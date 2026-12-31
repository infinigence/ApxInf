#pragma once

#include <stdint.h>

namespace PrefixGateUpLayout {
constexpr uint32_t Hidden = 2048;
constexpr uint32_t Width = 16384;
constexpr uint32_t TileRows = 160;
constexpr uint32_t HalfCols = 96;
constexpr uint32_t TileCols = 2 * HalfCols;
constexpr uint32_t TailHalfCols = Width % HalfCols;
}
