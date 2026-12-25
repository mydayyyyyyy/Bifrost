#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace bifrost {

using Bitboard = uint64_t;

enum Color : uint8_t {
    WHITE = 0,
    BLACK = 1,
    NO_COLOR = 2
};

constexpr Color operator~(Color c) {
    return static_cast<Color>(c ^ 1);
}

enum PieceType : uint8_t {
    PAWN = 0,
    KNIGHT = 1,
    BISHOP = 2,
    ROOK = 3,
    QUEEN = 4,
    KING = 5,
    NO_PIECE_TYPE = 6
};

enum MoveFlag : uint8_t {
    QUIET = 0,
    DOUBLE_PUSH = 1,
    KING_CASTLE = 2,
    QUEEN_CASTLE = 3,
    CAPTURE = 4,
    EP_CAPTURE = 5,
    PROMO_KNIGHT = 8,
    PROMO_BISHOP = 9,
    PROMO_ROOK = 10,
    PROMO_QUEEN = 11,
    PROMO_CAPTURE_KNIGHT = 12,
    PROMO_CAPTURE_BISHOP = 13,
    PROMO_CAPTURE_ROOK = 14,
    PROMO_CAPTURE_QUEEN = 15
};

enum CastlingRights : uint8_t {
    NO_CASTLING = 0,
    WHITE_OO  = 1 << 0,
    WHITE_OOO = 1 << 1,
    BLACK_OO  = 1 << 2,
    BLACK_OOO = 1 << 3,
    ALL_CASTLING = WHITE_OO | WHITE_OOO | BLACK_OO | BLACK_OOO
};

enum BoundType : uint8_t {
    BOUND_NONE = 0,
    BOUND_REFUTED = 1,
    BOUND_SOLVED_WIN = 2,
    BOUND_SOLVED_LOSS = 3,
    BOUND_SOLVED_DRAW = 4
};

inline const char* bound_to_str(BoundType b) {
    switch (b) {
        case BOUND_REFUTED:     return "REFUTED";
        case BOUND_SOLVED_WIN:  return "SOLVED_WIN";
        case BOUND_SOLVED_LOSS: return "SOLVED_LOSS";
        case BOUND_SOLVED_DRAW: return "SOLVED_DRAW";
        default:                return "NONE";
    }
}

constexpr int NO_SQ = 64;
constexpr int MATE_SCORE = 30000;
constexpr int MATE_THRESHOLD = 29000;
constexpr int TB_WIN_SCORE = 28000;
constexpr int TB_WIN_THRESHOLD = 27000;

struct Move {
    uint16_t data = 0;

    constexpr Move() = default;
    constexpr explicit Move(uint16_t d) : data(d) {}
    constexpr Move(int from, int to, MoveFlag flag = QUIET)
        : data(static_cast<uint16_t>((from & 0x3F) | ((to & 0x3F) << 6) | ((flag & 0x0F) << 12))) {}

    constexpr int from() const { return data & 0x3F; }
    constexpr int to() const { return (data >> 6) & 0x3F; }
    constexpr MoveFlag flag() const { return static_cast<MoveFlag>((data >> 12) & 0x0F); }
    constexpr bool is_none() const { return data == 0; }
    constexpr bool is_capture() const { return (data >> 12) & 0x04; }
    constexpr bool is_promotion() const { return (data >> 12) & 0x08; }
    constexpr bool is_ep() const { return flag() == EP_CAPTURE; }
    constexpr bool is_castle() const {
        MoveFlag f = flag();
        return f == KING_CASTLE || f == QUEEN_CASTLE;
    }

    constexpr PieceType promo_piece() const {
        if (!is_promotion()) return NO_PIECE_TYPE;
        switch (flag() & 0x03) {
            case 0: return KNIGHT;
            case 1: return BISHOP;
            case 2: return ROOK;
            default: return QUEEN;
        }
    }

    constexpr bool operator==(const Move& o) const { return data == o.data; }
    constexpr bool operator!=(const Move& o) const { return data != o.data; }

    std::string to_uci() const {
        if (is_none()) return "0000";
        std::string s;
        s.reserve(5);
        s.push_back(static_cast<char>('a' + (from() & 7)));
        s.push_back(static_cast<char>('1' + (from() >> 3)));
        s.push_back(static_cast<char>('a' + (to() & 7)));
        s.push_back(static_cast<char>('1' + (to() >> 3)));
        if (is_promotion()) {
            constexpr char pchars[4] = {'n', 'b', 'r', 'q'};
            s.push_back(pchars[flag() & 0x03]);
        }
        return s;
    }
};

struct MoveList {
    Move moves[256];
    int count = 0;

    void push(Move m) { moves[count++] = m; }
    int size() const { return count; }
    bool empty() const { return count == 0; }
    const Move* begin() const { return moves; }
    const Move* end() const { return moves + count; }
    Move* begin() { return moves; }
    Move* end() { return moves + count; }
    Move operator[](int i) const { return moves[i]; }
    Move& operator[](int i) { return moves[i]; }
};

inline int make_sq(int file, int rank) { return (rank << 3) | file; }
inline int sq_file(int sq) { return sq & 7; }
inline int sq_rank(int sq) { return sq >> 3; }
inline int flip_sq(int sq) { return sq ^ 56; }
inline int mirror_sq_h(int sq) { return sq ^ 7; }

} // namespace bifrost
