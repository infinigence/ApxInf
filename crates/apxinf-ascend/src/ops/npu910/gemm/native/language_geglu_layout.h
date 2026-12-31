#pragma once

// One FP32 partial maximum per output row and 64-column GeGLU tile.
// Group consecutive rows by quantizer block, then by column tile.
namespace LanguageGegluLayout {
constexpr int PartialColumns = 64;
constexpr int RowsPerQuantBlock = 24;
}
