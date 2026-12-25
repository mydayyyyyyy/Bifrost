#pragma once

#include "bifrost/board.hpp"
#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace bifrost {

struct BookEntry {
    Move move{};
    int weight = 100; // percentage or relative weight (default equal = 100)
};

class PgnRepertoireBook {
public:
    PgnRepertoireBook();

    bool load_file(const std::string& path, Color repertoire_color, std::string& status_msg);
    void clear(Color repertoire_color);
    void clear_all();

    bool probe(const Board& b, Move& out_move, int& out_weight, int& out_total_weight,
               bool solid_white_only = false) const;

    static bool is_white_gambit_move(const Board& b, Move m);

    size_t position_count(Color c) const { return tables_[c].size(); }

private:
    void add_entry(Color c, uint64_t hash, Move m, int weight);

    std::unordered_map<uint64_t, std::vector<BookEntry>> tables_[2];
    mutable std::mt19937_64 rng_;
};

} // namespace bifrost
