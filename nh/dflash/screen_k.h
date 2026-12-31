// screen_k.h - the drafter's candidates without reading the whole head (built for the N1X only: calls stand behind
// kDScreen). Seen from the head, the drafter's final hidden states lie almost in a space of 512 dimensions: the head on
// those (the screen, 38 MB instead of 198) finds a few hundred ids worth a look, and only their rows of the head itself
// are read. The walk gets the 16 best of the head as before; the drafts kept stay the same. It was
// 40 % of a pass.
//
// The directions are a matrix of the repository (head_directions.bin, tests/train/head_directions.py): what the
// drafters' hidden states vary in. The screen is made from the head when the drafter is bound.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "nh/dflash/dflash_k.h"

namespace fp4::nh::df {

inline constexpr bool kDScreen = kRowSteps;
inline constexpr int kDDims = 512;             // of the space
inline constexpr int kDSplitsDims = 4;         // blocks per 64 outputs of the product with the directions
// The screen's rows are the ids in 32 turns: a chunk holds every 32nd id. The first ids are the common ones, and in a chunk
// of neighbours they would crowd each other out: the 4 best of each chunk have 96 % of the head's 16 best among them, where
// 8 each of chunks of neighbours had 72 %.
inline constexpr int kDTurns = kVocab / kDChunk, kDEach = 4, kDTried = kDTurns * kDEach;
// Its R8 blocks lie in tiles of 64 rows, each one step of a warp after the other: the blocks of the tile's 8 groups for
// inputs 0 to 15, then for 16 to 31, ...; the scales in the same order.
inline constexpr int kDTile = 8, kDSteps = kDDims / 16;
constexpr int screen_row(int id) { return id % kDTurns * kDChunk + id / kDTurns; }

// The directions, one a row: an R8 matrix [kDDims][kHidden], its codes, its scales and the matrix scale (made from
// head_directions.bin by nh/CMakeLists.txt).
extern const uint64_t kHeadDirections[];

// Everything for 8 * blocks rows (a block's first row, which drafts nothing, is computed or left out as it comes).
// The product with the directions, its splits added up: x [rows][kDDims] fp16.
void screen_inputs(const float* y, uint16_t* x, int blocks, cudaStream_t s);
// y [rows][kVocab] by screen row, without the matrix scale: only the order counts.
void screen(const uint8_t* nib, const uint8_t* scl, const uint16_t* x, float* y, int blocks, cudaStream_t s);
// The kDEach best of every chunk with their logits from the head: [rows][kDTried]. h: the final hidden states.
void screen_try(const float* y, const Prod& head, const uint16_t* h, float* cv, int* ci, int blocks, cudaStream_t s);
// The 16 best of those: [rows][kDTop].
void screen_top(const float* cv, const int* ci, float* val, int* id, int blocks, cudaStream_t s);

}  // namespace fp4::nh::df
