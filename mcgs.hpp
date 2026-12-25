#pragma once

#include "bifrost/board.hpp"
#include "bifrost/cpu_scout.hpp"
#include "bifrost/evaluator.hpp"
#include "bifrost/logger.hpp"
#include "bifrost/sf_nnue_bridge.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace bifrost {

struct SearchConfig {
    int search_threads = 1;
    int scout_threads = 10;
    int batch_size = 32;
    bool adaptive_batch = true;
    int multi_pv = 1;
    int contempt_cp = 12;
    bool analyze_contempt = false;
    bool enable_cpu_scout = true;
    bool subgraph_reuse = true;
    bool use_syzygy = true;
    bool syzygy_50_move_rule = true;
    int scout_depth = 9;
    int refutation_margin_cp = 250;
    float uncertainty_trigger = 0.15f;
    float mlh_weight = 0.025f;
    float fpu_reduction = 0.28f;
    float root_fpu_reduction = 0.08f;
    float root_cpuct_mult = 1.18f;
    float root_policy_temp = 1.10f;
    float lcb_stdevs = 2.40f;
    uint32_t lcb_min_visits = 8;
    float lcb_min_visit_ratio = 0.34f;
    int move_overhead_ms = 30;
    float cpuct = 1.75f;
    bool alekhine_g6_bias = true;
    bool soft_book = false;
    int style_tolerance_cp = 30;
    size_t max_arena_nodes = 1000000;
};

struct SearchLimits {
    int movetime_ms = 0;
    int wtime_ms = 0;
    int btime_ms = 0;
    int winc_ms = 0;
    int binc_ms = 0;
    int movestogo = 0;
    uint64_t max_nodes = 0;
    int max_depth = 0;
    bool infinite = false;
    bool ponder = false;
    std::vector<Move> preferred_moves;
};

enum NodeState : uint8_t {
    NODE_UNEXPANDED = 0,
    NODE_EVALUATING = 1,
    NODE_EXPANDED = 2,
    NODE_TERMINAL = 3
};

struct GraphEdge {
    Move move{};
    uint32_t child_node = UINT32_MAX;
    float prior = 0.0f;
    uint32_t visits = 0;
    uint32_t virtual_loss = 0;
    uint32_t cycle_visits = 0;
    uint32_t subtree_cycles = 0;
    double total_q = 0.0;
    double total_sq_q = 0.0;
    BoundType bound = BOUND_NONE;
    float bound_q = 0.0f;
    int16_t scout_cp = 0;
    int16_t scout_delta_cp = 0;
    int16_t mate_plies = 0;
    uint8_t scout_depth = 0;
    uint16_t cycle_blocks = 0;
    bool has_scout_eval = false;
    bool scout_queued = false;
    bool is_2fold_rep = false;
    bool allows_opp_3fold = false;

    float mean_q(float default_q = 0.0f) const {
        if (visits == 0) {
            if (virtual_loss == 0) return default_q;
            return std::clamp(default_q - 0.45f * static_cast<float>(virtual_loss), -1.0f, 1.0f);
        }
        double mq = total_q / static_cast<double>(visits);
        if (virtual_loss == 0) return static_cast<float>(mq);
        return static_cast<float>((total_q - static_cast<double>(virtual_loss)) /
                                  static_cast<double>(visits + virtual_loss));
    }

    float raw_mean_q(float default_q = 0.0f) const {
        if (visits == 0) return default_q;
        return static_cast<float>(total_q / static_cast<double>(visits));
    }

    float lcb_q(float stdevs, float default_q = 0.0f) const {
        if (visits == 0) return default_q;
        double n = static_cast<double>(visits);
        double mq = total_q / n;
        if (stdevs <= 0.0f) return static_cast<float>(mq);
        double emp_var = (visits >= 2) ? std::max(0.0, (total_sq_q / n) - (mq * mq)) : 0.1225;
        double eff_var = (emp_var * n + 4.0 * 0.1225) / (n + 4.0);
        double stderr_q = std::sqrt(std::max(0.0081, eff_var) / n);
        return static_cast<float>(mq - static_cast<double>(stdevs) * stderr_q);
    }
};

struct GraphNode {
    uint64_t zobrist = 0;
    float eval_q = 0.0f;
    float win_prob = 0.0f;
    float draw_prob = 0.0f;
    float loss_prob = 0.0f;
    float moves_left = 30.0f;
    float uncertainty = 0.5f;
    bool has_native_unc = false;
    uint32_t visits = 0;
    double total_q = 0.0;
    uint32_t first_edge = 0;
    uint16_t num_edges = 0;
    NodeState state = NODE_UNEXPANDED;
    uint32_t virtual_loss = 0;

    float node_mean_q(float fallback_q = 0.0f) const {
        if (visits == 0) return fallback_q;
        return static_cast<float>(total_q / static_cast<double>(visits));
    }
};

struct SearchTelemetry {
    uint64_t batches = 0;
    uint64_t gpu_evals = 0;
    double avg_gpu_ms = 0.0;
    uint64_t nn_cache_hits = 0;
    uint64_t tb_hits = 0;
    uint64_t collisions = 0;
    uint64_t transpositions = 0;
    uint64_t tr_q_shares = 0;
    uint64_t cycles_avoided = 0;
    uint64_t reused_nodes = 0;
    uint64_t scout_jobs = 0;
    uint64_t scout_bounds = 0;
    uint64_t solver_bounds = 0;
    uint32_t best_visits = 0;
    int depth = 1;
    int seldepth = 1;
    Move best_move{};
    Move ponder_move{};
    int score_cp = 0;
    int mate_score = 0;
};

class McgsEngine {
public:
    McgsEngine(Evaluator& evaluator, const SfNnueBridge& nnue, DecisionLogger& logger);
    ~McgsEngine();

    void update_config(const SearchConfig& cfg);
    void clear_graph();
    void reset_stop() { stop_flag_.store(false, std::memory_order_release); }
    void request_stop() { stop_flag_.store(true, std::memory_order_release); }
    void set_ponder(bool p) { ponder_flag_.store(p, std::memory_order_release); }
    void notify_ponderhit() { ponder_flag_.store(false, std::memory_order_release); }
    bool is_pondering() const { return ponder_flag_.load(std::memory_order_acquire); }

    SearchTelemetry search(const PositionHistory& root_history, const SearchLimits& limits, bool emit_uci = true);
    static Move detect_alekhine_style_move(const PositionHistory& history);

private:
    struct RolloutTicket {
        std::vector<uint32_t> node_path;
        std::vector<uint32_t> edge_path;
        uint32_t leaf_node = 0;
        MoveList leaf_legal_moves;
    };

    struct GpuSlot {
        std::vector<RolloutTicket> tickets;
        std::vector<EvalBatchItem> items;
        PreparedEvalBatch prepared;
        std::vector<EvalOutput> outputs;
        std::chrono::steady_clock::time_point t_submit{};
    };

    struct RankedRootEdge {
        uint32_t edge_idx = 0;
        double rank_score = -1e18;
        float display_q = 0.0f;
        float lcb_q = 0.0f;
        int mate_moves = 0;
    };

    void gpu_worker_loop();
    void submit_gpu_slot(GpuSlot* slot);
    void wait_gpu_slot();

    uint32_t get_or_create_node_locked(const Board& b, bool& was_transposition);
    uint64_t try_reuse_subgraph_locked(const Board& new_root, uint32_t& out_root_idx);
    void scan_immediate_root_terminals_locked(uint32_t root_idx, const PositionHistory& root_history);
    float anchor_best_reply_q_locked(const GraphEdge& e, float base_q) const;
    float anchor_root_edge_q_locked(const GraphEdge& e, float base_q) const;
    void apply_scout_result(const ScoutResult& res);
    void backpropagate_locked(const std::vector<uint32_t>& edge_path,
                              const std::vector<uint32_t>& node_path,
                              float leaf_value_for_leaf_stm,
                              bool undo_virtual_loss);
    void maybe_schedule_scout_locked(uint32_t node_idx, const Board& board, bool is_root,
                                     int known_sf_cp = 0, bool have_sf_cp = false);
    void verify_top_root_candidates(uint32_t root_idx, const Board& root_board, int root_sf_cp, int64_t rem_ms);

    std::vector<RankedRootEdge> rank_root_edges_locked(uint32_t root_idx) const;
    std::vector<Move> extract_pv_from_edge_locked(uint32_t root_idx, uint32_t first_edge_idx, int max_len = 20) const;
    void emit_multipv_info_locked(uint32_t root_idx, uint64_t total_sims, int64_t elapsed_ms, int seldepth) const;

    Evaluator& evaluator_;
    const SfNnueBridge& nnue_;
    DecisionLogger& logger_;
    SearchConfig cfg_{};
    CpuScoutPool scout_pool_;

    mutable std::mutex graph_mtx_;
    std::vector<GraphNode> nodes_;
    std::vector<GraphEdge> edges_;
    std::unordered_map<uint64_t, uint32_t> trans_table_;
    uint32_t active_root_idx_ = UINT32_MAX;
    Board active_root_board_{};
    std::vector<Move> active_preferred_moves_;
    uint64_t solver_bounds_count_ = 0;
    float last_own_score_q_[2]{0.0f, 0.0f};
    bool has_last_own_score_[2]{false, false};
    bool last_search_saturated_ = false;

    std::thread gpu_worker_;
    std::mutex gpu_mtx_;
    std::condition_variable gpu_cv_;
    GpuSlot* gpu_pending_slot_ = nullptr;
    bool gpu_busy_ = false;
    bool gpu_exit_ = false;

    std::atomic<uint64_t> generation_{1};
    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> ponder_flag_{false};
    double est_batch_ms_ = 45.0;
};

} // namespace bifrost
