#pragma once

#include "bifrost/board.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace bifrost {

struct SyzygyRootChoice {
    Move move{};
    int wdl = 0;   // +2 win, +1 cursed win, 0 draw, -1 blessed loss, -2 loss
    int dtz = 0;   // plies to zeroing move / mate
    int rank = 0;  // sorting score (higher is better)
};

class SfNnueBridge {
public:
    SfNnueBridge();
    ~SfNnueBridge();

    bool load_network(const std::string& nnue_path, std::string& status_msg);
    bool is_loaded() const;
    std::string active_name() const;

    int evaluate_cp(const Board& b) const;

    bool init_syzygy(const std::string& syzygy_path, std::string& status_msg);
    int syzygy_max_pieces() const;
    bool probe_syzygy_wdl(const Board& b, int& out_wdl) const;
    bool probe_syzygy_root(const Board& b, bool use_rule50, std::vector<SyzygyRootChoice>& out_choices) const;

    uint64_t tb_hits() const;
    void reset_tb_hits() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace bifrost
