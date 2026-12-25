#pragma once

#include "bifrost/types.hpp"
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace bifrost {

struct CandidateLogEntry {
    Move move{};
    float prior = 0.0f;
    uint32_t visits = 0;
    float mean_q = 0.0f;
    float lcb_q = 0.0f;
    int score_cp = 0;
    float child_mlh = 0.0f;
    BoundType bound = BOUND_NONE;
    int scout_cp = 0;
    uint32_t subtree_cycles = 0;
    bool has_scout_eval = false;
};

struct MoveDecisionLog {
    int move_number = 1;
    Color stm = WHITE;
    std::string fen;
    int64_t target_ms = 0;
    int64_t max_ms = 0;
    int64_t elapsed_ms = 0;
    uint64_t reused_nodes = 0;
    int depth = 1;
    int seldepth = 1;
    bool book_hit = false;
    int book_weight = 0;
    int book_total_weight = 0;
    std::string book_profile_note;

    float root_w = 0.0f;
    float root_d = 0.0f;
    float root_l = 0.0f;
    float root_gpu_q = 0.0f;
    float root_mlh = 0.0f;
    float root_unc = 0.0f;
    int root_sf_cp = 0;

    std::vector<CandidateLogEntry> top_candidates;

    std::string gpu_backend;
    std::string scout_backend;
    uint64_t batches = 0;
    uint64_t evals = 0;
    double avg_gpu_ms = 0.0;
    uint64_t nn_cache_hits = 0;
    uint64_t tb_hits = 0;
    uint64_t total_sims = 0;
    uint64_t collisions = 0;
    uint64_t transpositions = 0;
    uint64_t tr_q_shares = 0;
    uint64_t cycles_avoided = 0;
    uint64_t scout_jobs = 0;
    uint64_t scout_bounds = 0;
    uint64_t solver_bounds = 0;
    std::string stop_reason;
    Move chosen_move{};
    int chosen_cp = 0;
    int chosen_mate = 0;
};

class DecisionLogger {
public:
    void configure(bool enabled, const std::string& filepath);
    void log_game_header(const std::string& gpu_name, const std::string& scout_name);
    void log_move(const MoveDecisionLog& entry);

private:
    std::mutex mtx_;
    bool enabled_ = true;
    std::string filepath_ = "bifrost_v0.5.7.log";
};

} // namespace bifrost
