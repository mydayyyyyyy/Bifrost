#pragma once

#include "bifrost/board.hpp"
#include "bifrost/sf_nnue_bridge.hpp"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace bifrost {

struct ScoutJob {
    uint64_t generation = 0;
    uint32_t edge_idx = 0;
    Board board_before_move;
    Board board_after_move;
    float parent_gpu_q = 0.0f;
    float edge_prior = 0.0f;
    int parent_sf_cp = 0;
    bool has_parent_sf = false;
    bool has_before_board = false;
    bool is_root_edge = false;
    float priority = 0.0f;

    bool operator<(const ScoutJob& o) const {
        return priority < o.priority;
    }
};

struct ScoutResult {
    uint64_t generation = 0;
    uint32_t edge_idx = 0;
    BoundType bound = BOUND_NONE;
    float bound_q = 0.0f;
    int score_cp = 0;
    int delta_cp = 0;
    int completed_depth = 0;
    int mate_plies = 0;
};

struct ScoutContext;

struct VerifyBatchItem {
    Board after_move;
    int out_cp = 0;
    int out_completed_depth = 0;
    bool ok = false;
};

class CpuScoutPool {
public:
    using ResultCallback = std::function<void(const ScoutResult&)>;

    explicit CpuScoutPool(const SfNnueBridge& nnue);
    ~CpuScoutPool();

    void start(int num_threads, ResultCallback cb);
    void stop();

    int num_workers() const { return static_cast<int>(workers_.size()); }
    bool is_running() const { return !stopping_.load(std::memory_order_acquire) && !workers_.empty(); }

    void configure(int depth, int refutation_margin_cp);
    void new_generation(uint64_t gen);
    void clear_queue();
    void enqueue(const ScoutJob& job);

    uint64_t jobs_completed() const { return jobs_done_.load(std::memory_order_relaxed); }
    uint64_t bounds_found() const { return bounds_found_.load(std::memory_order_relaxed); }
    void add_verification_stats(uint64_t jobs, uint64_t bounds);
    void reset_counters();

    bool verify_tactical_cp(const Board& root_after_move, int max_depth, uint64_t max_nodes,
                            int64_t max_time_ms, int& out_cp, int& out_completed_depth,
                            const std::atomic<bool>* ext_stop = nullptr) const;
    bool verify_batch_tactical_cp(std::vector<VerifyBatchItem>& items, int max_depth,
                                  uint64_t per_cand_max_nodes, int64_t wall_time_ms,
                                  const std::atomic<bool>* ext_stop = nullptr);
    int eval_qsearch_baseline(const Board& b, uint64_t max_qnodes = 256ULL) const;

private:
    void worker_loop();

    const SfNnueBridge& nnue_;
    std::vector<std::thread> workers_;
    std::priority_queue<ScoutJob> queue_;
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::atomic<bool> stopping_{false};

    mutable std::mutex verify_mtx_;
    mutable std::unique_ptr<ScoutContext> verify_ctx_;
    struct ActiveVerifyBatch {
        std::vector<VerifyBatchItem>* items = nullptr;
        int max_depth = 4;
        uint64_t max_nodes = 16000;
        int64_t max_time_ms = 30;
        const std::atomic<bool>* ext_stop = nullptr;
        std::atomic<size_t> next_idx{0};
        std::atomic<size_t> done_cnt{0};
    };
    ActiveVerifyBatch* active_verify_ = nullptr;
    std::condition_variable verify_done_cv_;

    std::atomic<uint64_t> active_gen_{1};
    std::atomic<int> scout_depth_{9};
    std::atomic<int> refutation_margin_cp_{250};
    std::atomic<uint64_t> jobs_done_{0};
    std::atomic<uint64_t> bounds_found_{0};

    ResultCallback callback_;
};

} // namespace bifrost
