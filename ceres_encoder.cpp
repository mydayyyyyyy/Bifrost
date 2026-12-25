#include "bifrost/ceres_encoder.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace bifrost {

namespace {

int16_t g_base_policy_map[64][64];
int16_t g_promo_policy_map[8][8][3];
bool g_policy_initialized = false;

bool is_queen_or_knight_delta(int from, int to) {
    if (from == to) return false;
    int df = std::abs(sq_file(to) - sq_file(from));
    int dr = std::abs(sq_rank(to) - sq_rank(from));
    if (df == 0 || dr == 0 || df == dr) return true;
    if ((df == 1 && dr == 2) || (df == 2 && dr == 1)) return true;
    return false;
}

inline void fill_plane(float* plane, float val) {
    for (int i = 0; i < 64; ++i) plane[i] = val;
}

inline void set_bitboard_plane(float* plane, Bitboard bb, bool flip_vertical, bool mirror_horiz) {
    while (bb) {
        int sq = std::countr_zero(bb);
        bb &= bb - 1;
        int target_sq = flip_vertical ? flip_sq(sq) : sq;
        if (mirror_horiz) target_sq = mirror_sq_h(target_sq);
        plane[target_sq] = 1.0f;
    }
}

bool has_repetition_at(const std::vector<Board>& history, int hist_idx) {
    if (hist_idx < 2 || hist_idx >= static_cast<int>(history.size())) return false;
    const uint64_t target = history[static_cast<size_t>(hist_idx)].hash();
    const int max_back = history[static_cast<size_t>(hist_idx)].halfmove_clock();
    int steps = 0;
    for (int j = hist_idx - 2; j >= 0 && steps + 2 <= max_back; j -= 2) {
        steps += 2;
        if (history[static_cast<size_t>(j)].hash() == target) return true;
    }
    return false;
}

} // namespace

void init_policy_tables() {
    if (g_policy_initialized) return;

    for (int f = 0; f < 64; ++f)
        for (int t = 0; t < 64; ++t)
            g_base_policy_map[f][t] = -1;

    for (int ff = 0; ff < 8; ++ff)
        for (int tf = 0; tf < 8; ++tf)
            for (int p = 0; p < 3; ++p)
                g_promo_policy_map[ff][tf][p] = -1;

    int idx = 0;
    for (int from = 0; from < 64; ++from) {
        for (int to = 0; to < 64; ++to) {
            if (is_queen_or_knight_delta(from, to)) {
                g_base_policy_map[from][to] = static_cast<int16_t>(idx++);
            }
        }
    }

    for (int ff = 0; ff < 8; ++ff) {
        for (int tf = std::max(0, ff - 1); tf <= std::min(7, ff + 1); ++tf) {
            g_promo_policy_map[ff][tf][0] = static_cast<int16_t>(idx++); // Queen
            g_promo_policy_map[ff][tf][1] = static_cast<int16_t>(idx++); // Rook
            g_promo_policy_map[ff][tf][2] = static_cast<int16_t>(idx++); // Bishop
        }
    }

    g_policy_initialized = true;
}

bool has_legal_ep_capture(const Board& cur) {
    int ep = cur.ep_square();
    if (ep == NO_SQ) return false;
    Color us = cur.side_to_move();
    Bitboard attackers = pawn_attacks(~us, ep) & cur.pieces(us, PAWN);
    while (attackers) {
        int from = std::countr_zero(attackers);
        attackers &= attackers - 1;
        Board copy = cur;
        if (copy.make_move(Move(from, ep, EP_CAPTURE))) {
            return true;
        }
    }
    return false;
}

bool should_mirror_lc0_canonical(const Board& cur) {
    if (cur.castling_rights() != NO_CASTLING) return false;
    int ksq = cur.king_sq(cur.side_to_move());
    return sq_file(ksq) >= 4; // King on files e..h -> mirror onto a..d
}

int move_to_policy_index(Move m, Color stm, bool mirror_horizontal, bool king_captures_rook_castling) {
    init_policy_tables();
    int from = m.from();
    int to = m.to();

    if (king_captures_rook_castling) {
        if (m.flag() == KING_CASTLE) {
            to = make_sq(7, sq_rank(from));
        } else if (m.flag() == QUEEN_CASTLE) {
            to = make_sq(0, sq_rank(from));
        }
    }

    if (stm == BLACK) {
        from = flip_sq(from);
        to = flip_sq(to);
    }
    if (mirror_horizontal) {
        from = mirror_sq_h(from);
        to = mirror_sq_h(to);
    }

    if (m.is_promotion()) {
        PieceType pt = m.promo_piece();
        if (pt == KNIGHT) {
            return g_base_policy_map[from][to];
        }
        int p_slot = (pt == QUEEN) ? 0 : ((pt == ROOK) ? 1 : 2);
        return g_promo_policy_map[sq_file(from)][sq_file(to)][p_slot];
    }

    return g_base_policy_map[from][to];
}

void encode_ceres_tpg_64x137(const std::vector<Board>& history, float* out_squares) {
    std::memset(out_squares, 0, sizeof(float) * CERES_TOTAL_FLOATS);
    if (history.empty()) return;

    const Board& cur = history.back();
    const Color us = cur.side_to_move();
    const Color them = ~us;
    const bool flip = (us == BLACK);
    const int n_hist = static_cast<int>(history.size());

    const Board* hist_boards[8];
    float hist_reps[8];
    for (int h = 0; h < 8; ++h) {
        int hi = n_hist - 1 - h;
        if (hi < 0) hi = 0;
        hist_boards[h] = &history[static_cast<size_t>(hi)];
        hist_reps[h] = has_repetition_at(history, hi) ? 1.0f : 0.0f;
    }

    const uint8_t cr = cur.castling_rights();
    const float can_oo      = (us == WHITE) ? ((cr & WHITE_OO)  ? 1.0f : 0.0f) : ((cr & BLACK_OO)  ? 1.0f : 0.0f);
    const float can_ooo     = (us == WHITE) ? ((cr & WHITE_OOO) ? 1.0f : 0.0f) : ((cr & BLACK_OOO) ? 1.0f : 0.0f);
    const float opp_can_oo  = (us == WHITE) ? ((cr & BLACK_OO)  ? 1.0f : 0.0f) : ((cr & WHITE_OO)  ? 1.0f : 0.0f);
    const float opp_can_ooo = (us == WHITE) ? ((cr & BLACK_OOO) ? 1.0f : 0.0f) : ((cr & WHITE_OOO) ? 1.0f : 0.0f);
    const float move50_enc  = static_cast<float>(std::min<uint16_t>(cur.halfmove_clock(), 100)) / 50.0f;

    int ep_pawn_board_sq = NO_SQ;
    if (has_legal_ep_capture(cur)) {
        int cand = (us == WHITE) ? (cur.ep_square() - 8) : (cur.ep_square() + 8);
        if (cand >= 0 && cand < 64 &&
            cur.piece_type_at(cand) == PAWN &&
            cur.color_at(cand) == them) {
            ep_pawn_board_sq = cand;
        }
    }

    for (int sq_tpg = 0; sq_tpg < 64; ++sq_tpg) {
        const int sq_board = flip ? flip_sq(sq_tpg) : sq_tpg;
        float* f = out_squares + sq_tpg * CERES_SQUARE_FEATURES;

        for (int h = 0; h < 8; ++h) {
            const Board& hb = *hist_boards[h];
            PieceType pt = hb.piece_type_at(sq_board);
            int slot = 0;
            if (pt != NO_PIECE_TYPE) {
                bool is_ours = (hb.color_at(sq_board) == us);
                slot = is_ours ? (1 + static_cast<int>(pt)) : (7 + static_cast<int>(pt));
            }
            f[h * 13 + slot] = 1.0f;
        }

        for (int h = 0; h < 8; ++h) f[104 + h] = hist_reps[h];

        f[112] = can_oo;
        f[113] = can_ooo;
        f[114] = opp_can_oo;
        f[115] = opp_can_ooo;
        f[116] = move50_enc;
        f[117] = 0.0f;
        f[118] = (sq_board == ep_pawn_board_sq) ? 1.0f : 0.0f;
        f[119] = 0.0f;
        f[120] = 0.0f;
        f[121 + sq_rank(sq_tpg)] = 1.0f;
        f[129 + sq_file(sq_tpg)] = 1.0f;
    }
}

void encode_lc0_112_planes(const std::vector<Board>& history, float* out_planes, Lc0InputMode mode) {
    std::memset(out_planes, 0, sizeof(float) * LC0_PLANE_FLOATS);
    if (history.empty()) return;

    const Board& cur = history.back();
    const Color us = cur.side_to_move();
    const Color them = ~us;
    const bool flip = (us == BLACK);
    const bool is_canonical = (mode == Lc0InputMode::CANONICAL_V2 || mode == Lc0InputMode::CANONICAL_HECTOPLIES);
    const bool is_v2_960    = (mode == Lc0InputMode::CANONICAL_V2);
    const bool mirror_h     = is_canonical && should_mirror_lc0_canonical(cur);
    const int n_hist = static_cast<int>(history.size());

    for (int t = 0; t < 8; ++t) {
        int hist_idx = n_hist - 1 - t;
        if (hist_idx < 0) hist_idx = 0;
        const Board& b = history[static_cast<size_t>(hist_idx)];
        float* base = out_planes + (t * 13) * 64;

        for (int pt = 0; pt < 6; ++pt) {
            set_bitboard_plane(base + pt * 64, b.pieces(us, static_cast<PieceType>(pt)), flip, mirror_h);
            set_bitboard_plane(base + (6 + pt) * 64, b.pieces(them, static_cast<PieceType>(pt)), flip, mirror_h);
        }
        if (has_repetition_at(history, hist_idx)) {
            fill_plane(base + 12 * 64, 1.0f);
        }
    }

    const uint8_t cr = cur.castling_rights();
    const bool us_ooo   = (us == WHITE) ? ((cr & WHITE_OOO) != 0) : ((cr & BLACK_OOO) != 0);
    const bool us_oo    = (us == WHITE) ? ((cr & WHITE_OO)  != 0) : ((cr & BLACK_OO)  != 0);
    const bool them_ooo = (us == WHITE) ? ((cr & BLACK_OOO) != 0) : ((cr & WHITE_OOO) != 0);
    const bool them_oo  = (us == WHITE) ? ((cr & BLACK_OO)  != 0) : ((cr & WHITE_OO)  != 0);

    if (is_v2_960) {
        int q_file = mirror_h ? 7 : 0;
        int k_file = mirror_h ? 0 : 7;
        if (us_ooo)   out_planes[104 * 64 + make_sq(q_file, 0)] = 1.0f;
        if (them_ooo) out_planes[104 * 64 + make_sq(q_file, 7)] = 1.0f;
        if (us_oo)    out_planes[105 * 64 + make_sq(k_file, 0)] = 1.0f;
        if (them_oo)  out_planes[105 * 64 + make_sq(k_file, 7)] = 1.0f;
    } else {
        if (us_ooo)   fill_plane(out_planes + 104 * 64, 1.0f);
        if (us_oo)    fill_plane(out_planes + 105 * 64, 1.0f);
        if (them_ooo) fill_plane(out_planes + 106 * 64, 1.0f);
        if (them_oo)  fill_plane(out_planes + 107 * 64, 1.0f);
    }

    if (is_canonical) {
        // Plane 108: X-FEN canonical en-passant target square on rank 8 ONLY when an EP capture is actually legal
        if (has_legal_ep_capture(cur)) {
            int ep_file = sq_file(cur.ep_square());
            if (mirror_h) ep_file = 7 - ep_file;
            out_planes[108 * 64 + make_sq(ep_file, 7)] = 1.0f;
        }
        // Plane 109: Hectoplies (rule50 / 100.0f)
        fill_plane(out_planes + 109 * 64, static_cast<float>(std::min<uint16_t>(cur.halfmove_clock(), 100)) / 100.0f);
    } else {
        if (us == BLACK) fill_plane(out_planes + 108 * 64, 1.0f);
        fill_plane(out_planes + 109 * 64, static_cast<float>(cur.halfmove_clock()));
    }

    // Plane 110: all zeros
    // Plane 111: all ones
    fill_plane(out_planes + 111 * 64, 1.0f);
}

} // namespace bifrost
