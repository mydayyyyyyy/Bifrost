#pragma once

#include "bifrost/board.hpp"
#include <vector>

namespace bifrost {

constexpr int CERES_NUM_SQUARES     = 64;
constexpr int CERES_SQUARE_FEATURES = 137;
constexpr int CERES_TOTAL_FLOATS    = CERES_NUM_SQUARES * CERES_SQUARE_FEATURES; // 8768

constexpr int LC0_INPUT_PLANES = 112;
constexpr int LC0_PLANE_FLOATS = LC0_INPUT_PLANES * 64; // 7168
constexpr int POLICY_SIZE      = 1858;

enum class Lc0InputMode : uint8_t {
    CANONICAL_V2 = 0,         // LCZero BT3 / BT4 (V2 960 castling rook squares + king-captures-rook policy + X-FEN EP + hectoplies)
    CANONICAL_HECTOPLIES = 1, // Canonical hectoplies without 960 castling (full planes 104..107 + e1g1/e1c1 policy)
    CLASSICAL = 2             // Legacy LCZero classical 112 planes
};

void init_policy_tables();

// Returns true if the side to move has at least one legal en-passant capture (X-FEN canonical EP condition)
bool has_legal_ep_capture(const Board& cur);

// Returns true if canonical LCZero modes require horizontal mirroring (no castling rights & own king on e..h)
bool should_mirror_lc0_canonical(const Board& cur);

// Maps a legal move (from current side_to_move perspective) to [0..1857] policy index
int move_to_policy_index(Move m, Color stm, bool mirror_horizontal = false, bool king_captures_rook_castling = false);

// Encodes up to 8 history plies into Ceres TPGSquareRecord [64, 137] float buffer
void encode_ceres_tpg_64x137(const std::vector<Board>& history, float* out_squares);

// Encodes up to 8 history plies into LCZero [112, 8, 8] float buffer
void encode_lc0_112_planes(const std::vector<Board>& history, float* out_planes, Lc0InputMode mode);

} // namespace bifrost
