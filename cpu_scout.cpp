#include "bifrost/cpu_scout.hpp"
#include "bifrost/evaluator.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace bifrost {

namespace {

constexpr int kMvvLvaVal[7] = {100, 320, 330, 500, 950, 10000, 0};

enum TTFlag : uint8_t { TT_EXACT = 0, TT_ALPHA = 1, TT_BETA = 2 };

struct ScoutTTEntry {
    uint64_t key = 0;
    int16_t score = 0;
    int8_t depth = -1;
    uint8_t flag = TT_EXACT;
    Move best_move{};
};

constexpr size_t SCOUT_TT_SIZE = 1u << 16;

inline bool has_non_pawn_material(const Board& b, Color c) {
    return (b.pieces(c, KNIGHT) | b.pieces(c, BISHOP) | b.pieces(c, ROOK) | b.pieces(c, QUEEN)) != 0ULL;
}

} // namespace

struct ScoutContext {
    std::vector<ScoutTTEntry> tt{SCOUT_TT_SIZE};
    Move killers[32][2]{};
    int history[2][64][64]{};
    uint64_t nodes = 0;
    uint64_t max_nodes = 0;
    bool check_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    const std::atomic<bool>* stopping_ptr = nullptr;
    const std::atomic<bool>* ext_stop_ptr = nullptr;
    const std::atomic<uint64_t>* active_gen_ptr = nullptr;
    uint64_t expected_gen = 0;
    bool aborted = false;

    bool should_abort() {
        if (aborted) return true;
        if (max_nodes > 0 && nodes >= max_nodes) {
            aborted = true;
            return true;
        }
        if ((nodes & 127ULL) == 0ULL) {
            if (stopping_ptr && stopping_ptr->load(std::memory_order_acquire)) {
                aborted = true;
                return true;
            }
            if (ext_stop_ptr && ext_stop_ptr->load(std::memory_order_acquire)) {
                aborted = true;
                return true;
            }
            if (active_gen_ptr && active_gen_ptr->load(std::memory_order_acquire) != expected_gen) {
                aborted = true;
                return true;
            }
            if (check_deadline && std::chrono::steady_clock::now() >= deadline) {
                aborted = true;
                return true;
            }
        }
        return false;
    }

    void decay_history_if_needed(int c, int from, int to, int bonus) {
        int& h = history[c][from][to];
        h += bonus;
        if (h > 7000) {
            for (int side = 0; side < 2; ++side) {
                for (int f = 0; f < 64; ++f) {
                    for (int t = 0; t < 64; ++t) {
                        history[side][f][t] >>= 1;
                    }
                }
            }
        }
    }
};

namespace {

inline int score_qmove(const Board& b, Move m) {
    int sc = 0;
    if (m.is_capture()) {
        PieceType vic = m.is_ep() ? PAWN : b.piece_type_at(m.to());
        PieceType att = b.piece_type_at(m.from());
        sc += 20000 + 10 * kMvvLvaVal[vic] - kMvvLvaVal[att];
    }
    if (m.is_promotion()) {
        sc += 15000 + kMvvLvaVal[m.promo_piece()];
    }
    return sc;
}

inline int score_move_order(const Board& b, Move m, Move tt_move, const ScoutContext& ctx, int ply) {
    if (!tt_move.is_none() && m == tt_move) return 100000;
    int sc = score_qmove(b, m);
    if (sc == 0) {
        if (ply < 32) {
            if (m == ctx.killers[ply][0]) return 9000;
            if (m == ctx.killers[ply][1]) return 8000;
        }
        sc = ctx.history[b.side_to_move()][m.from()][m.to()];
    }
    return sc;
}

int quiesce(const Board& b, int alpha, int beta, int ply, ScoutContext& ctx, const SfNnueBridge& nnue) {
    if (b.halfmove_clock() >= 100 || b.is_insufficient_material()) return 0;
    ++ctx.nodes;
    if (ctx.should_abort()) return 0;

    const bool in_chk = b.in_check();
    if (ply >= 24) return nnue.evaluate_cp(b);

    int stand_pat = -MATE_SCORE;
    if (!in_chk) {
        stand_pat = nnue.evaluate_cp(b);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
    }

    MoveList pseudo;
    b.generate_pseudo_moves(pseudo, !in_chk);

    int scores[256];
    for (int i = 0; i < pseudo.count; ++i) {
        scores[i] = score_qmove(b, pseudo[i]);
    }

    int legal_moves = 0;
    for (int i = 0; i < pseudo.count; ++i) {
        int best_j = i;
        for (int j = i + 1; j < pseudo.count; ++j) {
            if (scores[j] > scores[best_j]) best_j = j;
        }
        std::swap(pseudo.moves[i], pseudo.moves[best_j]);
        std::swap(scores[i], scores[best_j]);

        Move m = pseudo[i];
        if (!in_chk && !m.is_capture() && !m.is_promotion()) continue;

        if (!in_chk && !m.is_promotion() && m.is_capture()) {
            PieceType vic = m.is_ep() ? PAWN : b.piece_type_at(m.to());
            if (stand_pat + kMvvLvaVal[vic] + 220 < alpha) continue;
        }

        Board next = b;
        if (!next.make_move(m)) continue;
        ++legal_moves;

        int score = -quiesce(next, -beta, -alpha, ply + 1, ctx, nnue);
        if (ctx.aborted) return 0;
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }

    if (in_chk && legal_moves == 0) {
        return -MATE_SCORE + ply;
    }
    return alpha;
}

int pvs(const Board& b, int depth, int alpha, int beta, int ply, bool allow_null,
        ScoutContext& ctx, const SfNnueBridge& nnue) {
    if (b.halfmove_clock() >= 100 || b.is_insufficient_material()) return 0;

    ++ctx.nodes;
    if (ctx.should_abort()) return 0;

    if (b.castling_rights() == NO_CASTLING && b.halfmove_clock() == 0) {
        int tb_wdl = 0;
        if (nnue.probe_syzygy_wdl(b, tb_wdl)) {
            if (tb_wdl >= 2) return TB_WIN_SCORE - ply;
            if (tb_wdl <= -2) return -TB_WIN_SCORE + ply;
            return 0;
        }
    }

    alpha = std::max(alpha, -MATE_SCORE + ply);
    beta  = std::min(beta,   MATE_SCORE - ply - 1);
    if (alpha >= beta) return alpha;

    const bool pv_node = (beta - alpha > 1);
    const bool in_chk = b.in_check();
    if (in_chk && ply < 18) ++depth;

    if (depth <= 0 || ply >= 28) {
        return quiesce(b, alpha, beta, ply, ctx, nnue);
    }

    const int alpha_orig = alpha;
    ScoutTTEntry& tte = ctx.tt[b.hash() & (SCOUT_TT_SIZE - 1)];
    Move tt_move{};
    if (tte.key == b.hash()) {
        tt_move = tte.best_move;
        if (!pv_node && tte.depth >= depth) {
            int tt_sc = tte.score;
            if (tt_sc >= TB_WIN_THRESHOLD) tt_sc -= ply;
            else if (tt_sc <= -TB_WIN_THRESHOLD) tt_sc += ply;

            if (tte.flag == TT_EXACT) return tt_sc;
            if (tte.flag == TT_ALPHA && tt_sc <= alpha) return alpha;
            if (tte.flag == TT_BETA && tt_sc >= beta) return beta;
        }
    }

    int static_eval = 0;
    bool have_static = false;
    if (!pv_node && !in_chk) {
        static_eval = nnue.evaluate_cp(b);
        have_static = true;

        if (depth <= 3 && static_eval - 95 * depth >= beta && std::abs(beta) < MATE_THRESHOLD) {
            return static_eval;
        }

        if (allow_null && depth >= 3 && static_eval >= beta &&
            std::abs(beta) < MATE_THRESHOLD && has_non_pawn_material(b, b.side_to_move())) {
            Board null_b = b;
            null_b.make_null_move();
            const int R = 2 + depth / 4;
            int nmp_score = -pvs(null_b, depth - 1 - R, -beta, -beta + 1, ply + 1, false, ctx, nnue);
            if (ctx.aborted) return 0;
            if (nmp_score >= beta) {
                return (nmp_score >= MATE_THRESHOLD) ? beta : nmp_score;
            }
        }
    }

    MoveList pseudo;
    b.generate_pseudo_moves(pseudo, false);
    int scores[256];
    for (int i = 0; i < pseudo.count; ++i) {
        scores[i] = score_move_order(b, pseudo[i], tt_move, ctx, ply);
    }

    int legal_count = 0;
    int best_score = -MATE_SCORE - 100;
    Move best_move{};

    for (int i = 0; i < pseudo.count; ++i) {
        int best_j = i;
        for (int j = i + 1; j < pseudo.count; ++j) {
            if (scores[j] > scores[best_j]) best_j = j;
        }
        std::swap(pseudo.moves[i], pseudo.moves[best_j]);
        std::swap(scores[i], scores[best_j]);

        Move m = pseudo[i];
        Board next = b;
        if (!next.make_move(m)) continue;
        ++legal_count;

        const bool is_quiet = !m.is_capture() && !m.is_promotion();
        const bool gives_check = next.in_check();

        if (!pv_node && !in_chk && !gives_check && is_quiet && depth <= 2 &&
            legal_count >= 5 && have_static && std::abs(alpha) < MATE_THRESHOLD &&
            static_eval + 120 * depth <= alpha) {
            continue;
        }

        int score = 0;
        if (legal_count == 1) {
            score = -pvs(next, depth - 1, -beta, -alpha, ply + 1, true, ctx, nnue);
        } else {
            int red = 0;
            if (depth >= 3 && legal_count >= 4 && is_quiet && !in_chk && !gives_check) {
                red = 1 + ((depth >= 6 && legal_count >= 10) ? 1 : 0);
                red = std::min(red, depth - 2);
            }
            score = -pvs(next, depth - 1 - red, -alpha - 1, -alpha, ply + 1, true, ctx, nnue);
            if (!ctx.aborted && red > 0 && score > alpha) {
                score = -pvs(next, depth - 1, -alpha - 1, -alpha, ply + 1, true, ctx, nnue);
            }
            if (!ctx.aborted && score > alpha && score < beta) {
                score = -pvs(next, depth - 1, -beta, -alpha, ply + 1, true, ctx, nnue);
            }
        }

        if (ctx.aborted) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
        }
        if (score > alpha) {
            alpha = score;
            if (alpha >= beta) {
                if (is_quiet) {
                    if (ply < 32) {
                        ctx.killers[ply][1] = ctx.killers[ply][0];
                        ctx.killers[ply][0] = m;
                    }
                    ctx.decay_history_if_needed(b.side_to_move(), m.from(), m.to(), depth * depth);
                }
                break;
            }
        }
    }

    if (legal_count == 0) {
        return in_chk ? (-MATE_SCORE + ply) : 0;
    }

    int store_sc = best_score;
    if (store_sc >= TB_WIN_THRESHOLD) store_sc += ply;
    else if (store_sc <= -TB_WIN_THRESHOLD) store_sc -= ply;

    tte.key = b.hash();
    tte.score = static_cast<int16_t>(std::clamp(store_sc, -32000, 32000));
    tte.depth = static_cast<int8_t>(depth);
    tte.best_move = best_move;
    tte.flag = (best_score <= alpha_orig) ? TT_ALPHA : ((best_score >= beta) ? TT_BETA : TT_EXACT);

    return best_score;
}

bool run_iterative_pvs(const Board& root_after_move, int max_depth, uint64_t max_nodes,
                       int64_t max_time_ms, ScoutContext& ctx, const SfNnueBridge& nnue,
                       int& out_cp, int& out_completed_depth) {
    ctx.nodes = 0;
    ctx.max_nodes = 0;
    ctx.check_deadline = false;
    ctx.aborted = false;

    const auto start = std::chrono::steady_clock::now();
    const auto dl = start + std::chrono::milliseconds(std::max<int64_t>(4, max_time_ms));

    out_completed_depth = 0;
    out_cp = 0;

    int last_cp = pvs(root_after_move, 1, -MATE_SCORE, MATE_SCORE, 0, true, ctx, nnue);
    out_cp = last_cp;
    out_completed_depth = 1;
    if (std::abs(last_cp) >= MATE_THRESHOLD) return true;

    ctx.max_nodes = max_nodes;
    ctx.check_deadline = (max_time_ms > 0);
    ctx.deadline = dl;

    const int capped_depth = std::clamp(max_depth, 1, 14);
    for (int d = 2; d <= capped_depth; ++d) {
        if (ctx.should_abort()) break;

        int sc = 0;
        if (d >= 4 && std::abs(last_cp) < TB_WIN_THRESHOLD - 100) {
            int delta = 45;
            int a = std::max(-MATE_SCORE, last_cp - delta);
            int b = std::min( MATE_SCORE, last_cp + delta);
            sc = pvs(root_after_move, d, a, b, 0, true, ctx, nnue);
            if (!ctx.aborted && (sc <= a || sc >= b)) {
                sc = pvs(root_after_move, d, -MATE_SCORE, MATE_SCORE, 0, true, ctx, nnue);
            }
        } else {
            sc = pvs(root_after_move, d, -MATE_SCORE, MATE_SCORE, 0, true, ctx, nnue);
        }

        if (ctx.aborted) break;
        last_cp = sc;
        out_cp = last_cp;
        out_completed_depth = d;
        if (std::abs(last_cp) >= MATE_THRESHOLD) break;
    }

    return out_completed_depth >= 1;
}

} // namespace

CpuScoutPool::CpuScoutPool(const SfNnueBridge& nnue)
    : nnue_(nnue), verify_ctx_(std::make_unique<ScoutContext>()) {}

CpuScoutPool::~CpuScoutPool() {
    stop();
}

void CpuScoutPool::start(int num_threads, ResultCallback cb) {
    stop();
    callback_ = std::move(cb);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stopping_.store(false, std::memory_order_release);
        while (!queue_.empty()) queue_.pop();
    }
    int n = std::max(1, num_threads);
    workers_.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        workers_.emplace_back(&CpuScoutPool::worker_loop, this);
    }
}

void CpuScoutPool::stop() {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stopping_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
}

void CpuScoutPool::configure(int depth, int refutation_margin_cp) {
    scout_depth_.store(std::clamp(depth, 2, 14), std::memory_order_relaxed);
    refutation_margin_cp_.store(std::clamp(refutation_margin_cp, 50, 1000), std::memory_order_relaxed);
}

void CpuScoutPool::new_generation(uint64_t gen) {
    active_gen_.store(gen, std::memory_order_release);
    clear_queue();
}

void CpuScoutPool::clear_queue() {
    std::lock_guard<std::mutex> lk(mtx_);
    while (!queue_.empty()) queue_.pop();
}

void CpuScoutPool::add_verification_stats(uint64_t jobs, uint64_t bounds) {
    if (jobs > 0) jobs_done_.fetch_add(jobs, std::memory_order_relaxed);
    if (bounds > 0) bounds_found_.fetch_add(bounds, std::memory_order_relaxed);
}

void CpuScoutPool::reset_counters() {
    jobs_done_.store(0, std::memory_order_relaxed);
    bounds_found_.store(0, std::memory_order_relaxed);
}

void CpuScoutPool::enqueue(const ScoutJob& job) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (stopping_.load(std::memory_order_relaxed) || queue_.size() >= 2048) return;
        queue_.push(job);
    }
    cv_.notify_one();
}

bool CpuScoutPool::verify_tactical_cp(const Board& root_after_move, int max_depth, uint64_t max_nodes,
                                      int64_t max_time_ms, int& out_cp, int& out_completed_depth,
                                      const std::atomic<bool>* ext_stop) const {
    std::lock_guard<std::mutex> lk(verify_mtx_);
    verify_ctx_->stopping_ptr = &stopping_;
    verify_ctx_->ext_stop_ptr = ext_stop;
    verify_ctx_->active_gen_ptr = nullptr;
    return run_iterative_pvs(root_after_move, max_depth, max_nodes, max_time_ms,
                             *verify_ctx_, nnue_, out_cp, out_completed_depth);
}

bool CpuScoutPool::verify_batch_tactical_cp(std::vector<VerifyBatchItem>& items, int max_depth,
                                            uint64_t per_cand_max_nodes, int64_t wall_time_ms,
                                            const std::atomic<bool>* ext_stop) {
    if (items.empty()) return false;
    std::lock_guard<std::mutex> vlk(verify_mtx_);

    if (items.size() == 1 || !is_running()) {
        const int64_t per_ms = std::max<int64_t>(8, wall_time_ms / static_cast<int64_t>(items.size()));
        for (auto& it : items) {
            if (ext_stop && ext_stop->load(std::memory_order_acquire)) break;
            verify_ctx_->stopping_ptr = &stopping_;
            verify_ctx_->ext_stop_ptr = ext_stop;
            verify_ctx_->active_gen_ptr = nullptr;
            it.ok = run_iterative_pvs(it.after_move, max_depth, per_cand_max_nodes, per_ms,
                                      *verify_ctx_, nnue_, it.out_cp, it.out_completed_depth);
        }
        for (const auto& it : items) {
            if (!it.ok || it.out_completed_depth < 2) return false;
        }
        return true;
    }

    ActiveVerifyBatch batch;
    batch.items = &items;
    batch.max_depth = max_depth;
    batch.max_nodes = per_cand_max_nodes;
    batch.max_time_ms = std::max<int64_t>(10, wall_time_ms);
    batch.ext_stop = ext_stop;

    {
        std::lock_guard<std::mutex> qlk(mtx_);
        while (!queue_.empty()) queue_.pop();
        active_verify_ = &batch;
    }
    cv_.notify_all();

    while (true) {
        size_t idx = batch.next_idx.fetch_add(1, std::memory_order_acq_rel);
        if (idx >= items.size()) break;
        auto& it = items[idx];
        if (!(ext_stop && ext_stop->load(std::memory_order_acquire)) && !stopping_.load(std::memory_order_acquire)) {
            verify_ctx_->stopping_ptr = &stopping_;
            verify_ctx_->ext_stop_ptr = ext_stop;
            verify_ctx_->active_gen_ptr = nullptr;
            it.ok = run_iterative_pvs(it.after_move, batch.max_depth, batch.max_nodes, batch.max_time_ms,
                                      *verify_ctx_, nnue_, it.out_cp, it.out_completed_depth);
        }
        if (batch.done_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == items.size()) {
            std::lock_guard<std::mutex> qlk(mtx_);
            verify_done_cv_.notify_all();
        }
    }

    {
        std::unique_lock<std::mutex> qlk(mtx_);
        verify_done_cv_.wait(qlk, [&]() {
            return batch.done_cnt.load(std::memory_order_acquire) >= items.size() ||
                   stopping_.load(std::memory_order_acquire);
        });
        active_verify_ = nullptr;
    }

    for (const auto& it : items) {
        if (!it.ok || it.out_completed_depth < 2) return false;
    }
    return true;
}

int CpuScoutPool::eval_qsearch_baseline(const Board& b, uint64_t max_qnodes) const {
    std::lock_guard<std::mutex> lk(verify_mtx_);
    verify_ctx_->stopping_ptr = nullptr;
    verify_ctx_->ext_stop_ptr = nullptr;
    verify_ctx_->active_gen_ptr = nullptr;
    verify_ctx_->nodes = 0;
    verify_ctx_->max_nodes = max_qnodes;
    verify_ctx_->check_deadline = false;
    verify_ctx_->aborted = false;
    int q_cp = quiesce(b, -MATE_SCORE, MATE_SCORE, 0, *verify_ctx_, nnue_);
    if (verify_ctx_->aborted) {
        return nnue_.evaluate_cp(b);
    }
    return q_cp;
}

void CpuScoutPool::worker_loop() {
    auto ctx = std::make_unique<ScoutContext>();
    while (true) {
        ScoutJob job;
        ActiveVerifyBatch* vbatch = nullptr;
        size_t v_idx = 0;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [&]() {
                return stopping_.load(std::memory_order_acquire) ||
                       (active_verify_ != nullptr && active_verify_->next_idx.load(std::memory_order_acquire) < active_verify_->items->size()) ||
                       !queue_.empty();
            });
            if (stopping_.load(std::memory_order_acquire)) return;
            if (active_verify_ != nullptr) {
                size_t cand_i = active_verify_->next_idx.fetch_add(1, std::memory_order_acq_rel);
                if (cand_i < active_verify_->items->size()) {
                    vbatch = active_verify_;
                    v_idx = cand_i;
                }
            }
            if (vbatch == nullptr) {
                if (queue_.empty()) continue;
                job = queue_.top();
                queue_.pop();
            }
        }

        if (vbatch != nullptr) {
            auto& it = (*vbatch->items)[v_idx];
            if (!(vbatch->ext_stop && vbatch->ext_stop->load(std::memory_order_acquire)) &&
                !stopping_.load(std::memory_order_acquire)) {
                ctx->stopping_ptr = &stopping_;
                ctx->ext_stop_ptr = vbatch->ext_stop;
                ctx->active_gen_ptr = nullptr;
                it.ok = run_iterative_pvs(it.after_move, vbatch->max_depth, vbatch->max_nodes,
                                          vbatch->max_time_ms, *ctx, nnue_, it.out_cp, it.out_completed_depth);
            }
            if (vbatch->done_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == vbatch->items->size()) {
                std::lock_guard<std::mutex> lk(mtx_);
                verify_done_cv_.notify_all();
            }
            continue;
        }

        if (job.generation != active_gen_.load(std::memory_order_acquire)) {
            continue;
        }

        ctx->stopping_ptr = &stopping_;
        ctx->ext_stop_ptr = nullptr;
        ctx->active_gen_ptr = &active_gen_;
        ctx->expected_gen = job.generation;

        const int target_depth = scout_depth_.load(std::memory_order_relaxed);
        const int margin = refutation_margin_cp_.load(std::memory_order_relaxed);

        int parent_q_cp = job.parent_sf_cp;
        if (job.has_before_board) {
            ctx->nodes = 0;
            ctx->max_nodes = 256ULL;
            ctx->check_deadline = false;
            ctx->aborted = false;
            int qs = quiesce(job.board_before_move, -MATE_SCORE, MATE_SCORE, 0, *ctx, nnue_);
            parent_q_cp = ctx->aborted
                          ? (job.has_parent_sf ? job.parent_sf_cp : nnue_.evaluate_cp(job.board_before_move))
                          : qs;
        } else if (!job.has_parent_sf) {
            parent_q_cp = q_to_cp(job.parent_gpu_q);
        }

        if (stopping_.load(std::memory_order_acquire) ||
            job.generation != active_gen_.load(std::memory_order_acquire)) {
            continue;
        }

        const int pcs = job.board_after_move.piece_count();
        const int eg_bonus = (pcs <= 8) ? 3 : ((pcs <= 12) ? 2 : ((pcs <= 16) ? 1 : 0));
        const int max_d = job.is_root_edge
                          ? std::clamp(target_depth + eg_bonus, 4, 14)
                          : std::clamp(target_depth - 2 + eg_bonus, 3, 11);
        const uint64_t node_cap = job.is_root_edge
                                  ? ((eg_bonus >= 2) ? 16000ULL : 10000ULL)
                                  : ((eg_bonus >= 2) ? 6500ULL  : 4000ULL);
        const int64_t time_cap_ms = job.is_root_edge ? 35 : 14;

        int opp_cp = 0;
        int comp_depth = 0;
        run_iterative_pvs(job.board_after_move, max_d, node_cap, time_cap_ms, *ctx, nnue_, opp_cp, comp_depth);
        if (stopping_.load(std::memory_order_acquire) ||
            job.generation != active_gen_.load(std::memory_order_acquire) ||
            comp_depth < 2) {
            continue;
        }
        const int my_cp = -opp_cp;
        jobs_done_.fetch_add(1, std::memory_order_relaxed);

        const int gpu_cp = q_to_cp(job.parent_gpu_q);
        const int baseline_cp = std::min(gpu_cp + 60, parent_q_cp);
        const int sf_delta_cp = my_cp - parent_q_cp;

        const bool comp_context = (job.edge_prior >= 0.10f) &&
                                  ((gpu_cp - parent_q_cp >= 75) || (job.edge_prior >= 0.14f && gpu_cp >= -45));
        const int eff_margin = comp_context ? (margin + 75) : margin;
        const int floor_cp = comp_context ? -std::max(190, (margin * 3) / 4) : -std::max(120, margin / 2);

        ScoutResult res;
        res.generation = job.generation;
        res.edge_idx = job.edge_idx;
        res.score_cp = my_cp;
        res.delta_cp = sf_delta_cp;
        res.completed_depth = comp_depth;

        if (my_cp >= MATE_THRESHOLD) {
            res.bound = BOUND_SOLVED_WIN;
            res.mate_plies = (MATE_SCORE - my_cp) + 1;
            res.bound_q = 1.0f;
        } else if (my_cp <= -MATE_THRESHOLD) {
            res.bound = BOUND_SOLVED_LOSS;
            res.mate_plies = (MATE_SCORE + my_cp) + 1;
            res.bound_q = -1.0f;
        } else if (my_cp >= TB_WIN_THRESHOLD) {
            res.bound = BOUND_SOLVED_WIN;
            res.mate_plies = 400 + std::clamp((TB_WIN_SCORE - my_cp) + 1, 1, 250);
            res.bound_q = 1.0f;
        } else if (my_cp <= -TB_WIN_THRESHOLD) {
            res.bound = BOUND_SOLVED_LOSS;
            res.mate_plies = 400 + std::clamp((TB_WIN_SCORE + my_cp) + 1, 1, 250);
            res.bound_q = -1.0f;
        } else if ((baseline_cp - my_cp) >= eff_margin && my_cp <= floor_cp) {
            res.bound = BOUND_REFUTED;
            res.bound_q = cp_to_q(my_cp);
        }

        if (res.bound != BOUND_NONE) {
            bounds_found_.fetch_add(1, std::memory_order_relaxed);
            if (callback_) callback_(res);
        } else if (comp_depth >= 4 && (job.is_root_edge || std::abs(sf_delta_cp) >= 65 || std::abs(my_cp) >= 170)) {
            if (callback_) callback_(res);
        }
    }
}

} // namespace bifrost
