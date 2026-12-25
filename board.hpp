#pragma once

#include "bifrost/types.hpp"
#include <array>
#include <bit>
#include <string>
#include <vector>

namespace bifrost {

void init_attack_tables();

Bitboard knight_attacks(int sq);
Bitboard king_attacks(int sq);
Bitboard pawn_attacks(Color c, int sq);
Bitboard bishop_attacks(int sq, Bitboard occ);
Bitboard rook_attacks(int sq, Bitboard occ);
Bitboard queen_attacks(int sq, Bitboard occ);

class Board {
public:
    Board();

    static Board startpos();
    bool set_fen(const std::string& fen);
    std::string to_fen() const;

    Color side_to_move() const { return stm_; }
    uint8_t castling_rights() const { return castling_; }
    int ep_square() const { return ep_sq_; }
    uint16_t halfmove_clock() const { return halfmove_; }
    uint16_t fullmove_number() const { return fullmove_; }
    uint64_t hash() const { return hash_; }

    Bitboard pieces(Color c, PieceType pt) const { return piece_bb_[c][pt]; }
    Bitboard pieces(Color c) const { return occ_[c]; }
    Bitboard occupancy() const { return occ_[WHITE] | occ_[BLACK]; }
    int piece_count() const { return std::popcount(occupancy()); }

    PieceType piece_type_at(int sq) const { return board_pt_[sq]; }
    Color color_at(int sq) const { return board_col_[sq]; }

    int king_sq(Color c) const;
    bool is_square_attacked(int sq, Color by_side) const;
    bool in_check(Color c) const { return is_square_attacked(king_sq(c), ~c); }
    bool in_check() const { return in_check(stm_); }
    bool is_insufficient_material() const;

    void generate_pseudo_moves(MoveList& list, bool captures_only = false) const;
    void generate_legal_moves(MoveList& list, bool captures_only = false) const;
    bool make_move(Move m);
    void make_null_move();
    Move parse_uci_move(const std::string& uci) const;
    Move parse_san_move(const std::string& san) const;

    uint64_t compute_hash() const;

private:
    void clear();
    void put_piece(Color c, PieceType pt, int sq);
    void remove_piece(Color c, PieceType pt, int sq);

    Bitboard piece_bb_[2][6]{};
    Bitboard occ_[2]{};
    std::array<PieceType, 64> board_pt_{};
    std::array<Color, 64> board_col_{};

    Color stm_ = WHITE;
    uint8_t castling_ = NO_CASTLING;
    int ep_sq_ = NO_SQ;
    uint16_t halfmove_ = 0;
    uint16_t fullmove_ = 1;
    uint64_t hash_ = 0;
};

struct PositionHistory {
    std::vector<Board> states;

    void reset_startpos() {
        states.clear();
        states.push_back(Board::startpos());
    }

    bool reset_fen(const std::string& fen) {
        Board b;
        if (!b.set_fen(fen)) return false;
        states.clear();
        states.push_back(b);
        return true;
    }

    const Board& current() const { return states.back(); }

    void push_move(Move m) {
        Board next = states.back();
        next.make_move(m);
        states.push_back(next);
    }
};

uint64_t perft(const Board& b, int depth);

} // namespace bifrost
