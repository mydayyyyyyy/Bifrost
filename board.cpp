#include "bifrost/board.hpp"
#include <bit>
#include <cctype>
#include <sstream>

namespace bifrost {

namespace {

enum RayDir : int {
    NORTH = 0, EAST = 1, NORTH_EAST = 2, NORTH_WEST = 3,
    SOUTH = 4, WEST = 5, SOUTH_EAST = 6, SOUTH_WEST = 7
};

Bitboard g_rays[8][65]{};
Bitboard g_knight_attacks[64]{};
Bitboard g_king_attacks[64]{};
Bitboard g_pawn_attacks[2][64]{};

uint64_t g_zobrist_piece[2][6][64]{};
uint64_t g_zobrist_castle[16]{};
uint64_t g_zobrist_ep[9]{};
uint64_t g_zobrist_side = 0;
bool g_initialized = false;

constexpr uint8_t kCastleMask[64] = {
    13, 15, 15, 15, 12, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
     7, 15, 15, 15,  3, 15, 15, 11
};

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline Bitboard positive_ray(RayDir dir, int sq, Bitboard occ) {
    Bitboard blockers = occ & g_rays[dir][sq];
    int b = blockers ? std::countr_zero(blockers) : 64;
    return g_rays[dir][sq] ^ g_rays[dir][b];
}

inline Bitboard negative_ray(RayDir dir, int sq, Bitboard occ) {
    Bitboard blockers = occ & g_rays[dir][sq];
    int b = blockers ? (63 - std::countl_zero(blockers)) : 64;
    return g_rays[dir][sq] ^ g_rays[dir][b];
}

} // namespace

void init_attack_tables() {
    if (g_initialized) return;

    const int df[8] = {0, 1, 1, -1, 0, -1, 1, -1};
    const int dr[8] = {1, 0, 1,  1, -1, 0, -1, -1};

    for (int d = 0; d < 8; ++d) {
        g_rays[d][64] = 0ULL;
        for (int sq = 0; sq < 64; ++sq) {
            Bitboard mask = 0ULL;
            int f = sq_file(sq) + df[d];
            int r = sq_rank(sq) + dr[d];
            while (f >= 0 && f < 8 && r >= 0 && r < 8) {
                mask |= (1ULL << make_sq(f, r));
                f += df[d];
                r += dr[d];
            }
            g_rays[d][sq] = mask;
        }
    }

    const int kdf[8] = {-2, -1, 1, 2, 2, 1, -1, -2};
    const int kdr[8] = {1, 2, 2, 1, -1, -2, -2, -1};
    for (int sq = 0; sq < 64; ++sq) {
        int f = sq_file(sq), r = sq_rank(sq);
        Bitboard nmask = 0ULL, kmask = 0ULL;
        for (int i = 0; i < 8; ++i) {
            int nf = f + kdf[i], nr = r + kdr[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) nmask |= (1ULL << make_sq(nf, nr));
            int kf = f + df[i], kr = r + dr[i];
            if (kf >= 0 && kf < 8 && kr >= 0 && kr < 8) kmask |= (1ULL << make_sq(kf, kr));
        }
        g_knight_attacks[sq] = nmask;
        g_king_attacks[sq] = kmask;

        Bitboard wp = 0ULL, bp = 0ULL;
        if (r < 7) {
            if (f > 0) wp |= (1ULL << make_sq(f - 1, r + 1));
            if (f < 7) wp |= (1ULL << make_sq(f + 1, r + 1));
        }
        if (r > 0) {
            if (f > 0) bp |= (1ULL << make_sq(f - 1, r - 1));
            if (f < 7) bp |= (1ULL << make_sq(f + 1, r - 1));
        }
        g_pawn_attacks[WHITE][sq] = wp;
        g_pawn_attacks[BLACK][sq] = bp;
    }

    uint64_t seed = 0xB1F2057C0FFEE003ULL;
    for (int c = 0; c < 2; ++c)
        for (int pt = 0; pt < 6; ++pt)
            for (int sq = 0; sq < 64; ++sq)
                g_zobrist_piece[c][pt][sq] = splitmix64(seed);
    for (int i = 0; i < 16; ++i) g_zobrist_castle[i] = splitmix64(seed);
    for (int i = 0; i < 8; ++i) g_zobrist_ep[i] = splitmix64(seed);
    g_zobrist_ep[8] = 0ULL;
    g_zobrist_side = splitmix64(seed);

    g_initialized = true;
}

Bitboard knight_attacks(int sq) { return g_knight_attacks[sq]; }
Bitboard king_attacks(int sq) { return g_king_attacks[sq]; }
Bitboard pawn_attacks(Color c, int sq) { return g_pawn_attacks[c][sq]; }

Bitboard bishop_attacks(int sq, Bitboard occ) {
    return positive_ray(NORTH_EAST, sq, occ) |
           positive_ray(NORTH_WEST, sq, occ) |
           negative_ray(SOUTH_EAST, sq, occ) |
           negative_ray(SOUTH_WEST, sq, occ);
}

Bitboard rook_attacks(int sq, Bitboard occ) {
    return positive_ray(NORTH, sq, occ) |
           positive_ray(EAST, sq, occ) |
           negative_ray(SOUTH, sq, occ) |
           negative_ray(WEST, sq, occ);
}

Bitboard queen_attacks(int sq, Bitboard occ) {
    return bishop_attacks(sq, occ) | rook_attacks(sq, occ);
}

Board::Board() {
    init_attack_tables();
    clear();
}

void Board::clear() {
    for (int c = 0; c < 2; ++c) {
        occ_[c] = 0ULL;
        for (int pt = 0; pt < 6; ++pt) piece_bb_[c][pt] = 0ULL;
    }
    board_pt_.fill(NO_PIECE_TYPE);
    board_col_.fill(NO_COLOR);
    stm_ = WHITE;
    castling_ = NO_CASTLING;
    ep_sq_ = NO_SQ;
    halfmove_ = 0;
    fullmove_ = 1;
    hash_ = 0ULL;
}

void Board::put_piece(Color c, PieceType pt, int sq) {
    Bitboard mask = 1ULL << sq;
    piece_bb_[c][pt] |= mask;
    occ_[c] |= mask;
    board_pt_[sq] = pt;
    board_col_[sq] = c;
    hash_ ^= g_zobrist_piece[c][pt][sq];
}

void Board::remove_piece(Color c, PieceType pt, int sq) {
    Bitboard mask = ~(1ULL << sq);
    piece_bb_[c][pt] &= mask;
    occ_[c] &= mask;
    board_pt_[sq] = NO_PIECE_TYPE;
    board_col_[sq] = NO_COLOR;
    hash_ ^= g_zobrist_piece[c][pt][sq];
}

Board Board::startpos() {
    Board b;
    b.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    return b;
}

uint64_t Board::compute_hash() const {
    uint64_t h = 0ULL;
    for (int sq = 0; sq < 64; ++sq) {
        if (board_pt_[sq] != NO_PIECE_TYPE) {
            h ^= g_zobrist_piece[board_col_[sq]][board_pt_[sq]][sq];
        }
    }
    h ^= g_zobrist_castle[castling_ & 0x0F];
    if (ep_sq_ != NO_SQ) h ^= g_zobrist_ep[sq_file(ep_sq_)];
    if (stm_ == BLACK) h ^= g_zobrist_side;
    return h;
}

bool Board::set_fen(const std::string& fen) {
    init_attack_tables();
    clear();
    std::istringstream iss(fen);
    std::string board_str, stm_str, castle_str, ep_str;
    if (!(iss >> board_str >> stm_str >> castle_str >> ep_str)) return false;

    int r = 7, f = 0;
    for (char ch : board_str) {
        if (ch == '/') {
            --r;
            f = 0;
            if (r < 0) return false;
        } else if (ch >= '1' && ch <= '8') {
            f += (ch - '0');
        } else {
            if (f >= 8 || r < 0) return false;
            Color c = (ch >= 'A' && ch <= 'Z') ? WHITE : BLACK;
            char lc = static_cast<char>(ch | 32);
            PieceType pt = NO_PIECE_TYPE;
            switch (lc) {
                case 'p': pt = PAWN; break;
                case 'n': pt = KNIGHT; break;
                case 'b': pt = BISHOP; break;
                case 'r': pt = ROOK; break;
                case 'q': pt = QUEEN; break;
                case 'k': pt = KING; break;
                default: return false;
            }
            put_piece(c, pt, make_sq(f, r));
            ++f;
        }
    }
    if (piece_bb_[WHITE][KING] == 0ULL || piece_bb_[BLACK][KING] == 0ULL) return false;

    stm_ = (stm_str == "b" || stm_str == "B") ? BLACK : WHITE;
    castling_ = NO_CASTLING;
    if (castle_str != "-") {
        for (char c : castle_str) {
            if (c == 'K') castling_ |= WHITE_OO;
            else if (c == 'Q') castling_ |= WHITE_OOO;
            else if (c == 'k') castling_ |= BLACK_OO;
            else if (c == 'q') castling_ |= BLACK_OOO;
        }
    }

    ep_sq_ = NO_SQ;
    if (ep_str.size() == 2 && ep_str[0] >= 'a' && ep_str[0] <= 'h' && ep_str[1] >= '1' && ep_str[1] <= '8') {
        ep_sq_ = make_sq(ep_str[0] - 'a', ep_str[1] - '1');
    }

    halfmove_ = 0;
    fullmove_ = 1;
    iss >> halfmove_ >> fullmove_;
    if (fullmove_ == 0) fullmove_ = 1;

    hash_ = compute_hash();
    return true;
}

std::string Board::to_fen() const {
    std::string out;
    out.reserve(90);
    constexpr char pchars[2][6] = {
        {'P', 'N', 'B', 'R', 'Q', 'K'},
        {'p', 'n', 'b', 'r', 'q', 'k'}
    };

    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int sq = make_sq(f, r);
            if (board_pt_[sq] == NO_PIECE_TYPE) {
                ++empty;
            } else {
                if (empty > 0) {
                    out.push_back(static_cast<char>('0' + empty));
                    empty = 0;
                }
                out.push_back(pchars[board_col_[sq]][board_pt_[sq]]);
            }
        }
        if (empty > 0) out.push_back(static_cast<char>('0' + empty));
        if (r > 0) out.push_back('/');
    }

    out += (stm_ == WHITE) ? " w " : " b ";
    if (castling_ == NO_CASTLING) {
        out.push_back('-');
    } else {
        if (castling_ & WHITE_OO) out.push_back('K');
        if (castling_ & WHITE_OOO) out.push_back('Q');
        if (castling_ & BLACK_OO) out.push_back('k');
        if (castling_ & BLACK_OOO) out.push_back('q');
    }

    out.push_back(' ');
    if (ep_sq_ == NO_SQ) {
        out.push_back('-');
    } else {
        out.push_back(static_cast<char>('a' + sq_file(ep_sq_)));
        out.push_back(static_cast<char>('1' + sq_rank(ep_sq_)));
    }

    out.push_back(' ');
    out += std::to_string(halfmove_);
    out.push_back(' ');
    out += std::to_string(fullmove_);
    return out;
}

int Board::king_sq(Color c) const {
    Bitboard k = piece_bb_[c][KING];
    return k ? std::countr_zero(k) : 0;
}

bool Board::is_square_attacked(int sq, Color by_side) const {
    if (pawn_attacks(~by_side, sq) & piece_bb_[by_side][PAWN]) return true;
    if (knight_attacks(sq) & piece_bb_[by_side][KNIGHT]) return true;
    if (king_attacks(sq) & piece_bb_[by_side][KING]) return true;

    Bitboard occ = occupancy();
    Bitboard bq = piece_bb_[by_side][BISHOP] | piece_bb_[by_side][QUEEN];
    if (bq && (bishop_attacks(sq, occ) & bq)) return true;

    Bitboard rq = piece_bb_[by_side][ROOK] | piece_bb_[by_side][QUEEN];
    if (rq && (rook_attacks(sq, occ) & rq)) return true;

    return false;
}

bool Board::is_insufficient_material() const {
    if (piece_bb_[WHITE][PAWN] | piece_bb_[BLACK][PAWN] |
        piece_bb_[WHITE][ROOK] | piece_bb_[BLACK][ROOK] |
        piece_bb_[WHITE][QUEEN] | piece_bb_[BLACK][QUEEN]) {
        return false;
    }
    int total = std::popcount(occupancy());
    if (total <= 2) return true;
    if (total == 3) {
        Bitboard minors = piece_bb_[WHITE][KNIGHT] | piece_bb_[BLACK][KNIGHT] |
                          piece_bb_[WHITE][BISHOP] | piece_bb_[BLACK][BISHOP];
        if (std::popcount(minors) == 1) return true;
    }
    return false;
}

void Board::generate_pseudo_moves(MoveList& list, bool captures_only) const {
    list.count = 0;
    const Color us = stm_;
    const Color them = ~us;
    const Bitboard own_occ = occ_[us];
    const Bitboard opp_occ = occ_[them];
    const Bitboard all_occ = own_occ | opp_occ;
    const Bitboard empty = ~all_occ;

    Bitboard pawns = piece_bb_[us][PAWN];
    if (us == WHITE) {
        Bitboard single_push = (pawns << 8) & empty;
        Bitboard promo_push = single_push & 0xFF00000000000000ULL;
        Bitboard quiet_push = single_push & ~0xFF00000000000000ULL;

        while (promo_push) {
            int to = std::countr_zero(promo_push);
            promo_push &= promo_push - 1;
            int from = to - 8;
            list.push(Move(from, to, PROMO_QUEEN));
            list.push(Move(from, to, PROMO_ROOK));
            list.push(Move(from, to, PROMO_BISHOP));
            list.push(Move(from, to, PROMO_KNIGHT));
        }

        if (!captures_only) {
            Bitboard dbl_push = ((quiet_push & 0x0000000000FF0000ULL) << 8) & empty;
            while (quiet_push) {
                int to = std::countr_zero(quiet_push);
                quiet_push &= quiet_push - 1;
                list.push(Move(to - 8, to, QUIET));
            }
            while (dbl_push) {
                int to = std::countr_zero(dbl_push);
                dbl_push &= dbl_push - 1;
                list.push(Move(to - 16, to, DOUBLE_PUSH));
            }
        }

        Bitboard cap_l = ((pawns & ~0x0101010101010101ULL) << 7) & opp_occ;
        Bitboard cap_r = ((pawns & ~0x8080808080808080ULL) << 9) & opp_occ;

        while (cap_l) {
            int to = std::countr_zero(cap_l);
            cap_l &= cap_l - 1;
            int from = to - 7;
            if (to >= 56) {
                list.push(Move(from, to, PROMO_CAPTURE_QUEEN));
                list.push(Move(from, to, PROMO_CAPTURE_ROOK));
                list.push(Move(from, to, PROMO_CAPTURE_BISHOP));
                list.push(Move(from, to, PROMO_CAPTURE_KNIGHT));
            } else {
                list.push(Move(from, to, CAPTURE));
            }
        }
        while (cap_r) {
            int to = std::countr_zero(cap_r);
            cap_r &= cap_r - 1;
            int from = to - 9;
            if (to >= 56) {
                list.push(Move(from, to, PROMO_CAPTURE_QUEEN));
                list.push(Move(from, to, PROMO_CAPTURE_ROOK));
                list.push(Move(from, to, PROMO_CAPTURE_BISHOP));
                list.push(Move(from, to, PROMO_CAPTURE_KNIGHT));
            } else {
                list.push(Move(from, to, CAPTURE));
            }
        }
    } else {
        Bitboard single_push = (pawns >> 8) & empty;
        Bitboard promo_push = single_push & 0x00000000000000FFULL;
        Bitboard quiet_push = single_push & ~0x00000000000000FFULL;

        while (promo_push) {
            int to = std::countr_zero(promo_push);
            promo_push &= promo_push - 1;
            int from = to + 8;
            list.push(Move(from, to, PROMO_QUEEN));
            list.push(Move(from, to, PROMO_ROOK));
            list.push(Move(from, to, PROMO_BISHOP));
            list.push(Move(from, to, PROMO_KNIGHT));
        }

        if (!captures_only) {
            Bitboard dbl_push = ((quiet_push & 0x0000FF0000000000ULL) >> 8) & empty;
            while (quiet_push) {
                int to = std::countr_zero(quiet_push);
                quiet_push &= quiet_push - 1;
                list.push(Move(to + 8, to, QUIET));
            }
            while (dbl_push) {
                int to = std::countr_zero(dbl_push);
                dbl_push &= dbl_push - 1;
                list.push(Move(to + 16, to, DOUBLE_PUSH));
            }
        }

        Bitboard cap_l = ((pawns & ~0x0101010101010101ULL) >> 9) & opp_occ;
        Bitboard cap_r = ((pawns & ~0x8080808080808080ULL) >> 7) & opp_occ;

        while (cap_l) {
            int to = std::countr_zero(cap_l);
            cap_l &= cap_l - 1;
            int from = to + 9;
            if (to < 8) {
                list.push(Move(from, to, PROMO_CAPTURE_QUEEN));
                list.push(Move(from, to, PROMO_CAPTURE_ROOK));
                list.push(Move(from, to, PROMO_CAPTURE_BISHOP));
                list.push(Move(from, to, PROMO_CAPTURE_KNIGHT));
            } else {
                list.push(Move(from, to, CAPTURE));
            }
        }
        while (cap_r) {
            int to = std::countr_zero(cap_r);
            cap_r &= cap_r - 1;
            int from = to + 7;
            if (to < 8) {
                list.push(Move(from, to, PROMO_CAPTURE_QUEEN));
                list.push(Move(from, to, PROMO_CAPTURE_ROOK));
                list.push(Move(from, to, PROMO_CAPTURE_BISHOP));
                list.push(Move(from, to, PROMO_CAPTURE_KNIGHT));
            } else {
                list.push(Move(from, to, CAPTURE));
            }
        }
    }

    if (ep_sq_ != NO_SQ) {
        Bitboard ep_pawns = pawn_attacks(them, ep_sq_) & pawns;
        while (ep_pawns) {
            int from = std::countr_zero(ep_pawns);
            ep_pawns &= ep_pawns - 1;
            list.push(Move(from, ep_sq_, EP_CAPTURE));
        }
    }

    const Bitboard target_mask = captures_only ? opp_occ : ~own_occ;
    auto emit_moves = [&](Bitboard pieces_bb, auto attack_fn) {
        while (pieces_bb) {
            int from = std::countr_zero(pieces_bb);
            pieces_bb &= pieces_bb - 1;
            Bitboard targets = attack_fn(from) & target_mask;
            while (targets) {
                int to = std::countr_zero(targets);
                targets &= targets - 1;
                MoveFlag fl = (opp_occ & (1ULL << to)) ? CAPTURE : QUIET;
                list.push(Move(from, to, fl));
            }
        }
    };

    emit_moves(piece_bb_[us][KNIGHT], [&](int sq) { return knight_attacks(sq); });
    emit_moves(piece_bb_[us][BISHOP], [&](int sq) { return bishop_attacks(sq, all_occ); });
    emit_moves(piece_bb_[us][ROOK],   [&](int sq) { return rook_attacks(sq, all_occ); });
    emit_moves(piece_bb_[us][QUEEN],  [&](int sq) { return queen_attacks(sq, all_occ); });
    emit_moves(piece_bb_[us][KING],   [&](int sq) { return king_attacks(sq); });

    if (!captures_only && castling_ != NO_CASTLING) {
        if (us == WHITE) {
            if ((castling_ & WHITE_OO) && !(all_occ & 0x60ULL)) {
                if (!is_square_attacked(4, BLACK) && !is_square_attacked(5, BLACK) && !is_square_attacked(6, BLACK)) {
                    list.push(Move(4, 6, KING_CASTLE));
                }
            }
            if ((castling_ & WHITE_OOO) && !(all_occ & 0x0EULL)) {
                if (!is_square_attacked(4, BLACK) && !is_square_attacked(3, BLACK) && !is_square_attacked(2, BLACK)) {
                    list.push(Move(4, 2, QUEEN_CASTLE));
                }
            }
        } else {
            if ((castling_ & BLACK_OO) && !(all_occ & (0x60ULL << 56))) {
                if (!is_square_attacked(60, WHITE) && !is_square_attacked(61, WHITE) && !is_square_attacked(62, WHITE)) {
                    list.push(Move(60, 62, KING_CASTLE));
                }
            }
            if ((castling_ & BLACK_OOO) && !(all_occ & (0x0EULL << 56))) {
                if (!is_square_attacked(60, WHITE) && !is_square_attacked(59, WHITE) && !is_square_attacked(58, WHITE)) {
                    list.push(Move(60, 58, QUEEN_CASTLE));
                }
            }
        }
    }
}

void Board::generate_legal_moves(MoveList& list, bool captures_only) const {
    MoveList pseudo;
    generate_pseudo_moves(pseudo, captures_only);
    list.count = 0;
    for (int i = 0; i < pseudo.count; ++i) {
        Board copy = *this;
        if (copy.make_move(pseudo[i])) {
            list.push(pseudo[i]);
        }
    }
}

bool Board::make_move(Move m) {
    const Color us = stm_;
    const Color them = ~us;
    const int from = m.from();
    const int to = m.to();
    const MoveFlag fl = m.flag();
    const PieceType pt = board_pt_[from];

    hash_ ^= g_zobrist_castle[castling_ & 0x0F];
    if (ep_sq_ != NO_SQ) hash_ ^= g_zobrist_ep[sq_file(ep_sq_)];

    ep_sq_ = NO_SQ;
    ++halfmove_;

    remove_piece(us, pt, from);

    if (m.is_capture()) {
        halfmove_ = 0;
        if (fl == EP_CAPTURE) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            remove_piece(them, PAWN, cap_sq);
        } else {
            PieceType cap_pt = board_pt_[to];
            remove_piece(them, cap_pt, to);
        }
    }

    if (pt == PAWN) {
        halfmove_ = 0;
        if (fl == DOUBLE_PUSH) {
            ep_sq_ = (us == WHITE) ? (from + 8) : (from - 8);
        }
    }

    if (m.is_promotion()) {
        put_piece(us, m.promo_piece(), to);
    } else {
        put_piece(us, pt, to);
    }

    if (fl == KING_CASTLE) {
        if (us == WHITE) {
            remove_piece(WHITE, ROOK, 7);
            put_piece(WHITE, ROOK, 5);
        } else {
            remove_piece(BLACK, ROOK, 63);
            put_piece(BLACK, ROOK, 61);
        }
    } else if (fl == QUEEN_CASTLE) {
        if (us == WHITE) {
            remove_piece(WHITE, ROOK, 0);
            put_piece(WHITE, ROOK, 3);
        } else {
            remove_piece(BLACK, ROOK, 56);
            put_piece(BLACK, ROOK, 59);
        }
    }

    castling_ &= kCastleMask[from];
    castling_ &= kCastleMask[to];

    hash_ ^= g_zobrist_castle[castling_ & 0x0F];
    if (ep_sq_ != NO_SQ) hash_ ^= g_zobrist_ep[sq_file(ep_sq_)];

    if (us == BLACK) ++fullmove_;
    stm_ = them;
    hash_ ^= g_zobrist_side;

    return !in_check(us);
}

void Board::make_null_move() {
    if (ep_sq_ != NO_SQ) {
        hash_ ^= g_zobrist_ep[sq_file(ep_sq_)];
        ep_sq_ = NO_SQ;
    }
    ++halfmove_;
    if (stm_ == BLACK) ++fullmove_;
    stm_ = ~stm_;
    hash_ ^= g_zobrist_side;
}


Move Board::parse_uci_move(const std::string& uci) const {
    MoveList legal;
    generate_legal_moves(legal);
    for (int i = 0; i < legal.count; ++i) {
        if (legal[i].to_uci() == uci) return legal[i];
    }
    return Move();
}

Move Board::parse_san_move(const std::string& raw_san) const {
    std::string s;
    s.reserve(raw_san.size());
    for (char c : raw_san) {
        if (c == '+' || c == '#' || c == '!' || c == '?' || c == ' ') continue;
        s.push_back(c);
    }
    if (s.empty()) return Move();

    MoveList legal;
    generate_legal_moves(legal);

    // Castling (O-O / 0-0 / O-O-O / 0-0-0)
    if (s == "O-O" || s == "0-0" || s == "o-o") {
        for (int i = 0; i < legal.count; ++i) {
            if (legal[i].flag() == KING_CASTLE) return legal[i];
        }
        return Move();
    }
    if (s == "O-O-O" || s == "0-0-0" || s == "o-o-o") {
        for (int i = 0; i < legal.count; ++i) {
            if (legal[i].flag() == QUEEN_CASTLE) return legal[i];
        }
        return Move();
    }

    // Also allow UCI format fallback inside PGN
    Move uci_try = parse_uci_move(s);
    if (!uci_try.is_none()) return uci_try;

    // Promotion suffix (=Q or trailing Q/R/B/N)
    PieceType promo = NO_PIECE_TYPE;
    size_t eq_pos = s.find('=');
    if (eq_pos != std::string::npos && eq_pos + 1 < s.size()) {
        char pc = static_cast<char>(std::toupper(static_cast<unsigned char>(s[eq_pos + 1])));
        if (pc == 'Q') promo = QUEEN;
        else if (pc == 'R') promo = ROOK;
        else if (pc == 'B') promo = BISHOP;
        else if (pc == 'N') promo = KNIGHT;
        s = s.substr(0, eq_pos);
    } else if (s.size() >= 3) {
        char last = static_cast<char>(std::toupper(static_cast<unsigned char>(s.back())));
        if (last == 'Q' || last == 'R' || last == 'B' || last == 'N') {
            char prev = s[s.size() - 2];
            if (prev == '1' || prev == '8') {
                if (last == 'Q') promo = QUEEN;
                else if (last == 'R') promo = ROOK;
                else if (last == 'B') promo = BISHOP;
                else if (last == 'N') promo = KNIGHT;
                s.pop_back();
            }
        }
    }

    // Remove capture marker 'x' or ':'
    std::string clean;
    for (char c : s) {
        if (c != 'x' && c != 'X' && c != ':') clean.push_back(c);
    }
    if (clean.size() < 2) return Move();

    // Destination square is always the last 2 characters
    char dst_f_ch = clean[clean.size() - 2];
    char dst_r_ch = clean[clean.size() - 1];
    if (dst_f_ch < 'a' || dst_f_ch > 'h' || dst_r_ch < '1' || dst_r_ch > '8') return Move();
    int dst_sq = make_sq(dst_f_ch - 'a', dst_r_ch - '1');

    std::string prefix = clean.substr(0, clean.size() - 2);
    PieceType pt = PAWN;
    size_t pos = 0;
    if (!prefix.empty()) {
        char p0 = prefix[0];
        if (p0 == 'N' || p0 == 'S') { pt = KNIGHT; pos = 1; }      // supports English 'N' and German 'S'
        else if (p0 == 'B' || p0 == 'L') { pt = BISHOP; pos = 1; } // 'B' / 'L'
        else if (p0 == 'R' || p0 == 'T') { pt = ROOK; pos = 1; }   // 'R' / 'T'
        else if (p0 == 'Q' || p0 == 'D') { pt = QUEEN; pos = 1; }  // 'Q' / 'D'
        else if (p0 == 'K') { pt = KING; pos = 1; }
    }

    int req_file = -1;
    int req_rank = -1;
    for (; pos < prefix.size(); ++pos) {
        char c = prefix[pos];
        if (c >= 'a' && c <= 'h') req_file = c - 'a';
        else if (c >= '1' && c <= '8') req_rank = c - '1';
    }

    for (int i = 0; i < legal.count; ++i) {
        Move m = legal[i];
        if (m.to() != dst_sq) continue;
        if (board_pt_[m.from()] != pt) continue;
        if (req_file >= 0 && sq_file(m.from()) != req_file) continue;
        if (req_rank >= 0 && sq_rank(m.from()) != req_rank) continue;
        if (promo != NO_PIECE_TYPE) {
            if (!m.is_promotion() || m.promo_piece() != promo) continue;
        } else if (m.is_promotion()) {
            continue;
        }
        return m;
    }
    return Move();
}

uint64_t perft(const Board& b, int depth) {
    if (depth <= 0) return 1ULL;
    MoveList pseudo;
    b.generate_pseudo_moves(pseudo);
    uint64_t nodes = 0ULL;
    for (int i = 0; i < pseudo.count; ++i) {
        Board next = b;
        if (next.make_move(pseudo[i])) {
            nodes += (depth == 1) ? 1ULL : perft(next, depth - 1);
        }
    }
    return nodes;
}

} // namespace bifrost
