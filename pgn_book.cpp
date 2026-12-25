#include "bifrost/pgn_book.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <sstream>

namespace bifrost {

namespace {

// Extracts optional percentage/weight from a PGN brace comment, e.g. "{60%}", "{ 40 % }", "{weight=25}"
int parse_weight_from_comment(const std::string& comment) {
    // 1. Prefer explicit percentage like "60%" or "60 %"
    for (size_t i = 0; i < comment.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(comment[i]))) {
            size_t j = i;
            int val = 0;
            while (j < comment.size() && std::isdigit(static_cast<unsigned char>(comment[j]))) {
                val = val * 10 + (comment[j] - '0');
                ++j;
            }
            size_t k = j;
            while (k < comment.size() && comment[k] == ' ') ++k;
            if (k < comment.size() && comment[k] == '%' && val > 0 && val <= 1000) {
                return val;
            }
            i = j;
        }
    }
    // 2. Check for standalone integer token if comment is short (e.g. "{60}")
    std::string trimmed;
    for (char c : comment) {
        if (!std::isspace(static_cast<unsigned char>(c))) trimmed.push_back(c);
    }
    if (!trimmed.empty() && trimmed.size() <= 3 &&
        std::all_of(trimmed.begin(), trimmed.end(), [](unsigned char c) { return std::isdigit(c); })) {
        int val = std::stoi(trimmed);
        if (val > 0 && val <= 100) return val;
    }
    return 0; // no explicit weight -> default equal weight
}

bool is_result_token(const std::string& t) {
    return t == "1-0" || t == "0-1" || t == "1/2-1/2" || t == "*";
}

} // namespace

PgnRepertoireBook::PgnRepertoireBook() {
    uint64_t seed = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    rng_.seed(seed ^ 0x9E3779B97F4A7C15ULL);
}

void PgnRepertoireBook::clear(Color repertoire_color) {
    tables_[repertoire_color].clear();
}

void PgnRepertoireBook::clear_all() {
    tables_[WHITE].clear();
    tables_[BLACK].clear();
}

void PgnRepertoireBook::add_entry(Color c, uint64_t hash, Move m, int weight) {
    auto& vec = tables_[c][hash];
    for (auto& e : vec) {
        if (e.move == m) {
            if (weight > 0) e.weight = weight;
            return;
        }
    }
    vec.push_back(BookEntry{m, (weight > 0) ? weight : 100});
}

bool PgnRepertoireBook::load_file(const std::string& path, Color repertoire_color, std::string& status_msg) {
    clear(repertoire_color);
    if (path.empty()) {
        status_msg = std::string("No ") + (repertoire_color == WHITE ? "White" : "Black") + " PGN repertoire file found.";
        return false;
    }

    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        status_msg = "Could not open PGN repertoire: " + path;
        return false;
    }

    std::stringstream buffer;
    buffer << ifs.rdbuf();
    std::string text = buffer.str();

    // Strip UTF-8 BOM if present
    if (text.size() >= 3 &&
        static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }

    struct BranchState {
        Board board_before_last;
        Board board_current;
        bool has_last_move = false;
        uint64_t last_hash = 0;
        Move last_move{};
        Color last_mover = WHITE;
    };

    std::vector<BranchState> stack;
    auto reset_game = [&](const std::string& custom_fen = "") {
        stack.clear();
        BranchState root;
        if (!custom_fen.empty()) {
            if (!root.board_current.set_fen(custom_fen)) root.board_current = Board::startpos();
        } else {
            root.board_current = Board::startpos();
        }
        root.board_before_last = root.board_current;
        stack.push_back(root);
    };

    reset_game();
    size_t i = 0;
    const size_t n = text.size();
    bool in_movetext = false;
    size_t games_parsed = 0;
    size_t moves_added = 0;

    while (i < n) {
        unsigned char ch = static_cast<unsigned char>(text[i]);
        if (std::isspace(ch)) {
            ++i;
            continue;
        }

        // PGN header tag [...]
        if (ch == '[') {
            if (in_movetext) {
                ++games_parsed;
                reset_game();
                in_movetext = false;
            }
            size_t end = text.find(']', i + 1);
            if (end == std::string::npos) break;
            std::string tag = text.substr(i + 1, end - i - 1);
            // Check for [FEN "..."]
            if (tag.rfind("FEN ", 0) == 0) {
                size_t q1 = tag.find('"');
                size_t q2 = (q1 != std::string::npos) ? tag.find('"', q1 + 1) : std::string::npos;
                if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1) {
                    reset_game(tag.substr(q1 + 1, q2 - q1 - 1));
                }
            }
            i = end + 1;
            continue;
        }

        // Line comment ;...
        if (ch == ';') {
            size_t nl = text.find('\n', i + 1);
            i = (nl == std::string::npos) ? n : (nl + 1);
            continue;
        }

        // Brace comment {...} — may contain percentage weight for the immediately preceding move!
        if (ch == '{') {
            size_t end = text.find('}', i + 1);
            if (end == std::string::npos) break;
            std::string comment = text.substr(i + 1, end - i - 1);
            int w = parse_weight_from_comment(comment);
            if (w > 0 && !stack.empty() && stack.back().has_last_move &&
                stack.back().last_mover == repertoire_color) {
                add_entry(repertoire_color, stack.back().last_hash, stack.back().last_move, w);
            }
            i = end + 1;
            continue;
        }

        // Start of recursive variation '(' -> branch from board_before_last
        if (ch == '(') {
            if (!stack.empty()) {
                BranchState var_state;
                var_state.board_current = stack.back().board_before_last;
                var_state.board_before_last = var_state.board_current;
                stack.push_back(var_state);
            }
            ++i;
            continue;
        }

        // End of variation ')'
        if (ch == ')') {
            if (stack.size() > 1) stack.pop_back();
            ++i;
            continue;
        }

        // NAG $123
        if (ch == '$') {
            ++i;
            while (i < n && std::isdigit(static_cast<unsigned char>(text[i]))) ++i;
            continue;
        }

        // Read normal token
        size_t start = i;
        while (i < n) {
            unsigned char c2 = static_cast<unsigned char>(text[i]);
            if (std::isspace(c2) || c2 == '(' || c2 == ')' || c2 == '{' || c2 == '}' || c2 == '[' || c2 == ';') {
                break;
            }
            ++i;
        }
        std::string tok = text.substr(start, i - start);
        if (tok.empty()) continue;

        if (is_result_token(tok)) {
            if (in_movetext) {
                ++games_parsed;
                reset_game();
                in_movetext = false;
            }
            continue;
        }

        // Strip leading move number like "12." or "12..."
        size_t dot_pos = tok.rfind('.');
        if (dot_pos != std::string::npos) {
            tok = tok.substr(dot_pos + 1);
        }
        if (tok.empty()) continue;

        // Ignore pure numbers (e.g. standalone move numbers or percentages outside braces)
        if (std::all_of(tok.begin(), tok.end(), [](unsigned char c) { return std::isdigit(c) || c == '%'; })) {
            if (!tok.empty() && tok.back() == '%' && !stack.empty() &&
                stack.back().has_last_move && stack.back().last_mover == repertoire_color) {
                int w = parse_weight_from_comment(tok);
                if (w > 0) add_entry(repertoire_color, stack.back().last_hash, stack.back().last_move, w);
            }
            continue;
        }

        in_movetext = true;
        if (stack.empty()) reset_game();
        BranchState& st = stack.back();

        Move m = st.board_current.parse_san_move(tok);
        if (!m.is_none()) {
            const Color mover = st.board_current.side_to_move();
            const uint64_t pre_hash = st.board_current.hash();

            st.board_before_last = st.board_current;
            st.board_current.make_move(m);
            st.has_last_move = true;
            st.last_hash = pre_hash;
            st.last_move = m;
            st.last_mover = mover;

            if (mover == repertoire_color) {
                add_entry(repertoire_color, pre_hash, m, 0);
                ++moves_added;
            }
        }
    }

    if (in_movetext) ++games_parsed;

    status_msg = std::string("Loaded ") + (repertoire_color == WHITE ? "White" : "Black") +
                 " PGN repertoire '" + path + "' (" + std::to_string(games_parsed) + " games, " +
                 std::to_string(tables_[repertoire_color].size()) + " positions, " +
                 std::to_string(moves_added) + " move entries).";
    return !tables_[repertoire_color].empty();
}

bool PgnRepertoireBook::is_white_gambit_move(const Board& b, Move m) {
    if (b.side_to_move() != WHITE || m.is_none()) return false;
    const int fm = b.fullmove_number();
    const std::string u = m.to_uci();

    auto black_pawn_at = [&](int file, int rank) -> bool {
        int sq = make_sq(file, rank);
        return b.piece_type_at(sq) == PAWN && b.color_at(sq) == BLACK;
    };
    auto black_piece_at = [&](int file, int rank, PieceType pt) -> bool {
        int sq = make_sq(file, rank);
        return b.piece_type_at(sq) == pt && b.color_at(sq) == BLACK;
    };

    if (fm == 2) {
        if (u == "f2f3" || u == "b1c3") {
            return true;
        }
        if (u == "e2e4") {
            if (black_pawn_at(3, 4) || black_pawn_at(4, 5) || black_pawn_at(2, 5) ||
                black_pawn_at(5, 4) || black_pawn_at(2, 4) || black_piece_at(5, 5, KNIGHT)) {
                return true;
            }
        }
    } else if (fm == 3 || fm == 4) {
        if (u == "f2f3" && (black_pawn_at(3, 4) || black_pawn_at(4, 3))) {
            return true;
        }
    }
    return false;
}

bool PgnRepertoireBook::probe(const Board& b, Move& out_move, int& out_weight, int& out_total_weight,
                              bool solid_white_only) const {
    const Color stm = b.side_to_move();
    const auto& tbl = tables_[stm];
    auto it = tbl.find(b.hash());
    if (it == tbl.end() || it->second.empty()) return false;

    MoveList legals;
    b.generate_legal_moves(legals);

    std::vector<BookEntry> valid;
    int total_w = 0;
    bool filtered_any_gambit = false;
    for (const auto& entry : it->second) {
        if (solid_white_only && stm == WHITE && is_white_gambit_move(b, entry.move)) {
            filtered_any_gambit = true;
            continue;
        }
        for (int i = 0; i < legals.count; ++i) {
            if (legals[i] == entry.move) {
                valid.push_back(entry);
                total_w += std::max(1, entry.weight);
                break;
            }
        }
    }

    if (valid.empty() && filtered_any_gambit && solid_white_only && stm == WHITE && b.fullmove_number() == 2) {
        const int sq_d4 = make_sq(3, 3);
        if (b.piece_type_at(sq_d4) == PAWN && b.color_at(sq_d4) == WHITE) {
            Move c4_mv = b.parse_uci_move("c2c4");
            if (!c4_mv.is_none()) {
                out_move = c4_mv;
                out_weight = 100;
                out_total_weight = 100;
                return true;
            }
        }
    }

    if (valid.empty() || total_w <= 0) return false;

    std::uniform_int_distribution<int> dist(0, total_w - 1);
    int r = dist(rng_);
    int acc = 0;
    for (const auto& entry : valid) {
        acc += std::max(1, entry.weight);
        if (r < acc) {
            out_move = entry.move;
            out_weight = std::max(1, entry.weight);
            out_total_weight = total_w;
            return true;
        }
    }

    out_move = valid.front().move;
    out_weight = std::max(1, valid.front().weight);
    out_total_weight = total_w;
    return true;
}

} // namespace bifrost
