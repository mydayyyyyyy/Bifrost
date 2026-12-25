#include "bifrost/mcgs.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <queue>

namespace bifrost {

namespace {

void compute_time_budget(const Board& root, const SearchLimits& lim, int overhead_ms,
                         int64_t& target_ms, int64_t& max_ms) {
    if (lim.infinite) {
        target_ms = 86400000LL;
        max_ms = 86400000LL;
        return;
    }
    if (lim.movetime_ms > 0) {
        max_ms = std::max<int64_t>(5, lim.movetime_ms - overhead_ms);
        target_ms = max_ms;
        return;
    }
    int rem = (root.side_to_move() == WHITE) ? lim.wtime_ms : lim.btime_ms;
    int inc = (root.side_to_move() == WHITE) ? lim.winc_ms  : lim.binc_ms;
    if (rem > 0) {
        int default_mtg = (rem < 8000) ? 45 : ((rem < 20000) ? 38 : 30);
        int mtg = (lim.movestogo > 0) ? std::min(lim.movestogo, 40) : default_mtg;
        const int64_t eff_overhead = std::max<int64_t>(overhead_ms, 40);
        int64_t safe_rem = std::max<int64_t>(10, static_cast<int64_t>(rem) - eff_overhead);
        int64_t inc_share = (inc * 2) / 3;
        target_ms = std::max<int64_t>(5, safe_rem / mtg + inc_share);
        int64_t hard_cap = (rem < 3000) ? (safe_rem * 40) / 100 : (safe_rem * 55) / 100;
        hard_cap = std::max<int64_t>(10, hard_cap);
        if (target_ms > hard_cap) target_ms = hard_cap;
        max_ms = std::max<int64_t>(target_ms, std::min<int64_t>(hard_cap, (target_ms * 22) / 10));
        if (target_ms > max_ms) target_ms = max_ms;
        return;
    }
    target_ms = 86400000LL;
    max_ms = 86400000LL;
}

inline float compute_mlh_bonus(float q, float parent_mlh, float child_mlh, float mlh_weight) {
    if (mlh_weight <= 0.0f) return 0.0f;
    float abs_q = std::abs(q);
    if (abs_q < 0.15f) return 0.0f;
    float diff = std::clamp((parent_mlh - (child_mlh + 1.0f)) / 20.0f, -1.0f, 1.0f);
    float strength = std::clamp((abs_q - 0.15f) / 0.70f, 0.0f, 1.0f);
    float plateau_mult = 1.0f;
    if (abs_q > 0.85f) {
        plateau_mult += 2.0f * std::clamp((abs_q - 0.85f) / 0.12f, 0.0f, 1.0f);
    }
    return (q > 0.0f ? 1.0f : -1.0f) * (mlh_weight * plateau_mult) * strength * diff;
}

inline float apply_rule50_decay(float q, int hmc) {
    if (hmc >= 100) return 0.0f;
    if (hmc < 40) return q;
    float t = static_cast<float>(hmc - 40) / 60.0f;
    float scale = 1.0f - 0.78f * (t * t);
    return q * scale;
}

inline float compute_cycle_leaf_q(float root_q, size_t edge_path_len, float contempt_q = 0.0f) {
    float root_draw_val = 0.0f;
    if (root_q > 0.08f) {
        root_draw_val = -std::clamp(0.28f * (root_q - 0.08f), 0.0f, 0.055f);
    } else if (root_q < -0.22f) {
        root_draw_val = std::clamp(0.18f * (-root_q - 0.22f), 0.0f, 0.035f);
    }
    if (contempt_q != 0.0f && root_q > -0.18f) {
        root_draw_val -= 0.50f * contempt_q;
    }
    return ((edge_path_len & 1u) == 0u) ? root_draw_val : -root_draw_val;
}

inline bool is_refuted_or_lost(BoundType b) {
    return b == BOUND_REFUTED || b == BOUND_SOLVED_LOSS;
}

} // namespace

McgsEngine::McgsEngine(Evaluator& evaluator, const SfNnueBridge& nnue, DecisionLogger& logger)
    : evaluator_(evaluator), nnue_(nnue), logger_(logger), scout_pool_(nnue) {
    gpu_worker_ = std::thread(&McgsEngine::gpu_worker_loop, this);
    update_config(cfg_);
}

McgsEngine::~McgsEngine() {
    scout_pool_.stop();
    {
        std::lock_guard<std::mutex> lk(gpu_mtx_);
        gpu_exit_ = true;
    }
    gpu_cv_.notify_all();
    if (gpu_worker_.joinable()) gpu_worker_.join();
}

void McgsEngine::gpu_worker_loop() {
    while (true) {
        GpuSlot* slot = nullptr;
        {
            std::unique_lock<std::mutex> lk(gpu_mtx_);
            gpu_cv_.wait(lk, [&]() { return gpu_exit_ || gpu_pending_slot_ != nullptr; });
            if (gpu_exit_) return;
            slot = gpu_pending_slot_;
            gpu_pending_slot_ = nullptr;
            gpu_busy_ = true;
        }

        if (slot && !slot->items.empty()) {
            evaluator_.run_prepared_batch(slot->items, slot->prepared, slot->outputs);
        }

        {
            std::lock_guard<std::mutex> lk(gpu_mtx_);
            gpu_busy_ = false;
        }
        gpu_cv_.notify_all();
    }
}

void McgsEngine::submit_gpu_slot(GpuSlot* slot) {
    slot->t_submit = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(gpu_mtx_);
        gpu_pending_slot_ = slot;
    }
    gpu_cv_.notify_one();
}

void McgsEngine::wait_gpu_slot() {
    std::unique_lock<std::mutex> lk(gpu_mtx_);
    gpu_cv_.wait(lk, [&]() { return !gpu_busy_ && gpu_pending_slot_ == nullptr; });
}

void McgsEngine::update_config(const SearchConfig& cfg) {
    cfg_ = cfg;
    scout_pool_.configure(cfg_.scout_depth, cfg_.refutation_margin_cp);
    if (cfg_.enable_cpu_scout) {
        const int desired = std::max(1, cfg_.scout_threads);
        if (!scout_pool_.is_running() || scout_pool_.num_workers() != desired) {
            scout_pool_.start(desired, [this](const ScoutResult& r) {
                this->apply_scout_result(r);
            });
        }
    } else if (scout_pool_.is_running()) {
        scout_pool_.stop();
    }
}

void McgsEngine::clear_graph() {
    uint64_t next_gen = generation_.fetch_add(1, std::memory_order_acq_rel) + 1;
    scout_pool_.new_generation(next_gen);
    std::lock_guard<std::mutex> lk(graph_mtx_);
    nodes_.clear();
    edges_.clear();
    trans_table_.clear();
    active_root_idx_ = UINT32_MAX;
    active_preferred_moves_.clear();
    has_last_own_score_[0] = false;
    has_last_own_score_[1] = false;
    last_search_saturated_ = false;
}

uint32_t McgsEngine::get_or_create_node_locked(const Board& b, bool& was_transposition) {
    auto it = trans_table_.find(b.hash());
    if (it != trans_table_.end()) {
        was_transposition = true;
        return it->second;
    }
    was_transposition = false;
    uint32_t idx = static_cast<uint32_t>(nodes_.size());
    GraphNode node;
    node.zobrist = b.hash();
    if (b.halfmove_clock() >= 100 || b.is_insufficient_material()) {
        node.state = NODE_TERMINAL;
        node.eval_q = 0.0f;
        node.draw_prob = 1.0f;
        node.moves_left = 0.0f;
    } else if (cfg_.use_syzygy && b.castling_rights() == NO_CASTLING) {
        int tb_wdl = 0;
        if (nnue_.probe_syzygy_wdl(b, tb_wdl)) {
            if (tb_wdl == 0 || (cfg_.syzygy_50_move_rule && (tb_wdl == 1 || tb_wdl == -1))) {
                node.state = NODE_TERMINAL;
                node.eval_q = 0.0f;
                node.draw_prob = 1.0f;
                node.moves_left = 0.0f;
            } else if (b.halfmove_clock() == 0 && (tb_wdl >= 2 || tb_wdl <= -2)) {
                node.state = NODE_TERMINAL;
                node.eval_q = (tb_wdl > 0) ? 0.992f : -0.992f;
                node.win_prob = (tb_wdl > 0) ? 1.0f : 0.0f;
                node.loss_prob = (tb_wdl < 0) ? 1.0f : 0.0f;
                node.moves_left = 10.0f;
            }
        }
    }
    nodes_.push_back(node);
    trans_table_.emplace(b.hash(), idx);
    return idx;
}

uint64_t McgsEngine::try_reuse_subgraph_locked(const Board& new_root, uint32_t& out_root_idx) {
    const bool drop_saturated = last_search_saturated_;
    last_search_saturated_ = false;
    if (!cfg_.subgraph_reuse || drop_saturated || nodes_.empty()) {
        nodes_.clear();
        edges_.clear();
        trans_table_.clear();
        return 0;
    }

    auto it = trans_table_.find(new_root.hash());
    if (it == trans_table_.end()) {
        nodes_.clear();
        edges_.clear();
        trans_table_.clear();
        return 0;
    }

    const uint32_t old_root = it->second;
    if (old_root >= nodes_.size() || nodes_[old_root].state != NODE_EXPANDED || nodes_[old_root].num_edges == 0) {
        nodes_.clear();
        edges_.clear();
        trans_table_.clear();
        return 0;
    }

    std::vector<uint32_t> remap(nodes_.size(), UINT32_MAX);
    std::vector<uint32_t> order;
    order.reserve(std::min<size_t>(nodes_.size(), 16384));

    std::queue<uint32_t> q;
    remap[old_root] = 0;
    order.push_back(old_root);
    q.push(old_root);

    while (!q.empty()) {
        uint32_t u = q.front();
        q.pop();
        const GraphNode& nu = nodes_[u];
        for (uint16_t k = 0; k < nu.num_edges; ++k) {
            uint32_t c = edges_[nu.first_edge + k].child_node;
            if (c != UINT32_MAX && c < nodes_.size() && remap[c] == UINT32_MAX) {
                remap[c] = static_cast<uint32_t>(order.size());
                order.push_back(c);
                q.push(c);
            }
        }
    }

    std::vector<GraphNode> new_nodes;
    std::vector<GraphEdge> new_edges;
    std::unordered_map<uint64_t, uint32_t> new_tt;
    new_nodes.reserve(order.size() + 4096);
    new_edges.reserve(order.size() * 24 + 16384);
    new_tt.reserve(order.size() * 2);

    for (uint32_t new_id = 0; new_id < order.size(); ++new_id) {
        const GraphNode& old_n = nodes_[order[new_id]];
        GraphNode nn = old_n;
        nn.virtual_loss = 0;
        if (nn.state == NODE_EVALUATING) nn.state = NODE_UNEXPANDED;
        nn.first_edge = static_cast<uint32_t>(new_edges.size());
        nn.num_edges = (nn.state == NODE_EXPANDED) ? old_n.num_edges : 0;

        for (uint16_t k = 0; k < nn.num_edges; ++k) {
            GraphEdge ne = edges_[old_n.first_edge + k];
            ne.virtual_loss = 0;
            ne.cycle_blocks = 0;
            ne.is_2fold_rep = false;
            ne.allows_opp_3fold = false;
            const uint32_t cyc_v = std::max(ne.cycle_visits, ne.subtree_cycles);
            if (cyc_v > 0) {
                uint32_t real_v = (ne.visits > cyc_v) ? (ne.visits - cyc_v) : 0u;
                if (real_v == 0u || ne.visits == 0u) {
                    ne.visits = 0;
                    ne.total_q = 0.0;
                    ne.total_sq_q = 0.0;
                } else {
                    double keep = static_cast<double>(real_v) / static_cast<double>(ne.visits);
                    ne.visits = real_v;
                    ne.total_q *= keep;
                    ne.total_sq_q *= keep;
                }
                ne.cycle_visits = 0;
                ne.subtree_cycles = 0;
            }
            if (ne.bound == BOUND_SOLVED_DRAW && ne.mate_plies < 400) {
                ne.bound = BOUND_NONE;
                ne.bound_q = 0.0f;
            }
            ne.scout_queued = (ne.bound != BOUND_NONE);
            if (ne.child_node != UINT32_MAX && ne.child_node < remap.size()) {
                ne.child_node = remap[ne.child_node];
            } else {
                ne.child_node = UINT32_MAX;
            }
            new_edges.push_back(ne);
        }

        new_nodes.push_back(nn);
        new_tt.emplace(nn.zobrist, new_id);
    }

    nodes_.swap(new_nodes);
    edges_.swap(new_edges);
    trans_table_.swap(new_tt);
    out_root_idx = 0;
    return static_cast<uint64_t>(nodes_.size());
}

float McgsEngine::anchor_best_reply_q_locked(const GraphEdge& e, float base_q) const {
    if (e.visits < 2u || e.child_node == UINT32_MAX || e.child_node >= nodes_.size()) {
        return base_q;
    }
    const GraphNode& child = nodes_[e.child_node];
    if (child.state != NODE_EXPANDED || child.num_edges == 0) {
        return base_q;
    }

    uint32_t max_opp_v = 0;
    uint32_t max_non_cyc_v = 0;
    for (uint16_t j = 0; j < child.num_edges; ++j) {
        const GraphEdge& ce = edges_[child.first_edge + j];
        if (ce.bound == BOUND_SOLVED_WIN) {
            return std::min(base_q, -0.99f);
        }
        if (is_refuted_or_lost(ce.bound)) continue;
        max_opp_v = std::max(max_opp_v, ce.visits);
        const uint32_t ncv = (ce.visits > ce.subtree_cycles)
                             ? (ce.visits - ce.subtree_cycles)
                             : std::min<uint32_t>(ce.visits, 12u);
        max_non_cyc_v = std::max(max_non_cyc_v, ncv);
    }

    float opp_best_q = -2.0f;
    if (max_opp_v >= 2u) {
        const uint32_t gate_ref = (max_non_cyc_v >= 4u) ? max_non_cyc_v : max_opp_v;
        const uint32_t opp_gate = std::max<uint32_t>(2u, gate_ref / 4u);
        for (uint16_t j = 0; j < child.num_edges; ++j) {
            const GraphEdge& ce = edges_[child.first_edge + j];
            if (is_refuted_or_lost(ce.bound)) continue;
            if (ce.bound == BOUND_SOLVED_DRAW && ce.visits >= 2u) {
                opp_best_q = std::max(opp_best_q, 0.0f);
                continue;
            }
            const bool scout_shot = (ce.has_scout_eval && ce.scout_depth >= 6 && ce.visits >= 4u &&
                                     ce.scout_cp >= 240 && ce.scout_delta_cp >= 150);
            if (ce.visits >= opp_gate || scout_shot) {
                float cq = (ce.bound == BOUND_SOLVED_DRAW) ? 0.0f : ce.raw_mean_q(0.0f);
                if (scout_shot) {
                    const float sq = cp_to_q(ce.scout_cp);
                    if (sq > cq) cq = 0.50f * cq + 0.50f * sq;
                }
                opp_best_q = std::max(opp_best_q, cq);
            }
        }
    } else if (max_opp_v == 1u) {
        for (uint16_t j = 0; j < child.num_edges; ++j) {
            const GraphEdge& ce = edges_[child.first_edge + j];
            if (is_refuted_or_lost(ce.bound) || ce.visits == 0u) continue;
            if (ce.prior >= 0.15f) {
                float cq = (ce.bound == BOUND_SOLVED_DRAW) ? 0.0f : ce.raw_mean_q(0.0f);
                opp_best_q = std::max(opp_best_q, std::min(cq, child.eval_q + 0.10f));
            }
        }
    }

    if (e.visits <= 24u && (-child.eval_q) < base_q - 0.22f) {
        opp_best_q = std::max(opp_best_q, child.eval_q - 0.08f);
    }

    if (opp_best_q > -1.5f) {
        float minimax_q = -opp_best_q;
        if (minimax_q < base_q) {
            const float w_mm = (max_opp_v >= 4u) ? 0.85f : 0.75f;
            return std::min(base_q, (1.0f - w_mm) * base_q + w_mm * minimax_q);
        }
    }
    return base_q;
}

float McgsEngine::anchor_root_edge_q_locked(const GraphEdge& e, float base_q) const {
    float q1 = anchor_best_reply_q_locked(e, base_q);
    if (e.visits < 12u || e.child_node == UINT32_MAX || e.child_node >= nodes_.size()) {
        return q1;
    }
    const GraphNode& child = nodes_[e.child_node];
    if (child.state != NODE_EXPANDED || child.num_edges == 0) {
        return q1;
    }

    uint32_t max_non_cyc_v = 0;
    for (uint16_t j = 0; j < child.num_edges; ++j) {
        const GraphEdge& ce = edges_[child.first_edge + j];
        if (is_refuted_or_lost(ce.bound)) continue;
        const uint32_t ncv = (ce.visits > ce.subtree_cycles)
                             ? (ce.visits - ce.subtree_cycles)
                             : std::min<uint32_t>(ce.visits, 12u);
        max_non_cyc_v = std::max(max_non_cyc_v, ncv);
    }
    if (max_non_cyc_v < 8u) return q1;

    const uint32_t opp_gate = std::max<uint32_t>(4u, max_non_cyc_v / 4u);
    float opp_best_deep_q = -2.0f;

    for (uint16_t j = 0; j < child.num_edges; ++j) {
        const GraphEdge& ce = edges_[child.first_edge + j];
        if (is_refuted_or_lost(ce.bound)) continue;
        const bool scout_shot = (ce.has_scout_eval && ce.scout_depth >= 6 && ce.visits >= 4u &&
                                 ce.scout_cp >= 240 && ce.scout_delta_cp >= 150);
        if (ce.visits < opp_gate && !scout_shot) continue;

        float ce_q = (ce.bound == BOUND_SOLVED_DRAW) ? 0.0f : ce.raw_mean_q(0.0f);
        if (scout_shot) {
            const float sq = cp_to_q(ce.scout_cp);
            if (sq > ce_q) ce_q = 0.50f * ce_q + 0.50f * sq;
        }

        if (ce.bound == BOUND_NONE && ce.visits >= 12u &&
            ce.child_node != UINT32_MAX && ce.child_node < nodes_.size()) {
            const GraphNode& gchild = nodes_[ce.child_node];
            if (gchild.state == NODE_EXPANDED && gchild.num_edges > 0 && gchild.visits >= 12u) {
                uint32_t max_gv = 0;
                float visited_gp = 0.0f;
                bool our_solved_win = false;
                for (uint16_t g = 0; g < gchild.num_edges; ++g) {
                    const GraphEdge& ge = edges_[gchild.first_edge + g];
                    if (ge.bound == BOUND_SOLVED_WIN) { our_solved_win = true; break; }
                    if (ge.visits > 0 || is_refuted_or_lost(ge.bound)) visited_gp += ge.prior;
                    if (!is_refuted_or_lost(ge.bound)) max_gv = std::max(max_gv, ge.visits);
                }
                if (!our_solved_win && max_gv >= 6u && visited_gp >= 0.78f) {
                    const uint32_t g_gate = std::max<uint32_t>(2u, max_gv / 5u);
                    float our_best_ply3_q = -2.0f;
                    for (uint16_t g = 0; g < gchild.num_edges; ++g) {
                        const GraphEdge& ge = edges_[gchild.first_edge + g];
                        if (is_refuted_or_lost(ge.bound)) continue;
                        if (ge.bound == BOUND_SOLVED_DRAW && ge.visits >= 2u) {
                            our_best_ply3_q = std::max(our_best_ply3_q, 0.0f);
                            continue;
                        }
                        if (ge.visits >= g_gate) {
                            float gq = anchor_best_reply_q_locked(ge, ge.raw_mean_q(0.0f));
                            our_best_ply3_q = std::max(our_best_ply3_q, gq);
                        } else if (ge.prior >= 0.14f) {
                            our_best_ply3_q = std::max(our_best_ply3_q,
                                                       ge.raw_mean_q(gchild.eval_q - 0.12f));
                        }
                    }
                    if (our_best_ply3_q > -1.5f) {
                        const float opp_minimax_q = -our_best_ply3_q;
                        if (opp_minimax_q > ce_q) {
                            ce_q = 0.25f * ce_q + 0.75f * opp_minimax_q;
                        }
                    }
                }
            }
        }

        opp_best_deep_q = std::max(opp_best_deep_q, ce_q);
    }

    if (opp_best_deep_q > -1.5f) {
        const float deep_mm_q = -opp_best_deep_q;
        if (deep_mm_q < q1) {
            return std::min(q1, 0.15f * q1 + 0.85f * deep_mm_q);
        }
    }
    return q1;
}

void McgsEngine::apply_scout_result(const ScoutResult& res) {
    uint64_t sib_new_bounds = 0;
    {
        std::lock_guard<std::mutex> lk(graph_mtx_);
        if (res.generation != generation_.load(std::memory_order_acquire)) return;
        if (res.edge_idx >= edges_.size()) return;

        GraphEdge& e = edges_[res.edge_idx];

        if (res.completed_depth >= static_cast<int>(e.scout_depth)) {
            e.scout_cp = static_cast<int16_t>(std::clamp(res.score_cp, -32000, 32000));
            e.scout_delta_cp = static_cast<int16_t>(std::clamp(res.delta_cp, -32000, 32000));
            e.scout_depth = static_cast<uint8_t>(std::clamp(res.completed_depth, 0, 255));
            e.has_scout_eval = true;
        }

        if (res.bound != BOUND_NONE) {
            bool skip_bound = false;
            if (res.bound == BOUND_SOLVED_WIN && e.allows_opp_3fold) {
                skip_bound = true;
            } else if (e.bound == BOUND_SOLVED_WIN && res.bound == BOUND_SOLVED_WIN) {
                if (res.mate_plies < e.mate_plies) e.mate_plies = static_cast<int16_t>(res.mate_plies);
                skip_bound = true;
            } else if ((e.bound == BOUND_SOLVED_WIN || e.bound == BOUND_SOLVED_LOSS || e.bound == BOUND_SOLVED_DRAW) &&
                       res.bound == BOUND_REFUTED) {
                skip_bound = true;
            }
            if (!skip_bound) {
                e.bound = res.bound;
                e.bound_q = res.bound_q;
                e.scout_cp = static_cast<int16_t>(std::clamp(res.score_cp, -32000, 32000));
                e.mate_plies = static_cast<int16_t>(res.mate_plies);
            }
        }

        if (active_root_idx_ < nodes_.size()) {
            const GraphNode& rn = nodes_[active_root_idx_];
            if (rn.state == NODE_EXPANDED && rn.num_edges >= 2 &&
                res.edge_idx >= rn.first_edge &&
                res.edge_idx < rn.first_edge + static_cast<uint32_t>(rn.num_edges)) {
                int best_root_cp = -MATE_SCORE;
                for (uint16_t k = 0; k < rn.num_edges; ++k) {
                    const GraphEdge& se = edges_[rn.first_edge + k];
                    if (!se.has_scout_eval || se.scout_depth < 6) continue;
                    if (is_refuted_or_lost(se.bound)) continue;
                    if (se.prior >= 0.04f || se.visits >= 4) {
                        best_root_cp = std::max(best_root_cp, static_cast<int>(se.scout_cp));
                    }
                }
                if (best_root_cp > -MATE_SCORE) {
                    const int margin = cfg_.refutation_margin_cp;
                    const int sibling_margin = std::max(195, (margin * 4) / 5);
                    for (uint16_t k = 0; k < rn.num_edges; ++k) {
                        GraphEdge& re = edges_[rn.first_edge + k];
                        if (re.bound != BOUND_NONE || !re.has_scout_eval || re.scout_depth < 6) continue;
                        const float anchored_mq = anchor_root_edge_q_locked(re, re.raw_mean_q(rn.eval_q));
                        const bool gpu_comp = (re.prior >= 0.10f &&
                                               (re.visits < 6 || anchored_mq >= std::max(-0.22f, rn.eval_q - 0.10f)));
                        const int eff_sib_margin = gpu_comp ? (sibling_margin + 85) : sibling_margin;
                        const int floor_sib = (best_root_cp >= 180) ? 15 : (gpu_comp ? -205 : -125);
                        const int req_drop = (best_root_cp >= 180) ? (eff_sib_margin + 35) : eff_sib_margin;
                        const int r_cp = static_cast<int>(re.scout_cp);
                        if ((best_root_cp - r_cp) >= req_drop && r_cp <= floor_sib) {
                            re.bound = BOUND_REFUTED;
                            re.bound_q = cp_to_q(r_cp);
                            ++sib_new_bounds;
                        }
                    }
                }
            }
        }
    }
    if (sib_new_bounds > 0) {
        scout_pool_.add_verification_stats(0, sib_new_bounds);
    }
}

void McgsEngine::backpropagate_locked(const std::vector<uint32_t>& edge_path,
                                      const std::vector<uint32_t>& node_path,
                                      float leaf_value_for_leaf_stm,
                                      bool undo_virtual_loss) {
    if (undo_virtual_loss) {
        for (uint32_t n_idx : node_path) {
            if (nodes_[n_idx].virtual_loss > 0) --nodes_[n_idx].virtual_loss;
        }
        for (uint32_t e_idx : edge_path) {
            if (edges_[e_idx].virtual_loss > 0) --edges_[e_idx].virtual_loss;
        }
    }

    if (edge_path.empty()) return;

    // Quarantine rollouts that went through a refuted/lost interior move when its parent
    // still has at least one healthy reply, preventing opponent blunders from inflating parent Q.
    int quarantine_cut = -1;
    for (size_t i = 1; i < edge_path.size(); ++i) {
        const GraphEdge& e = edges_[edge_path[i]];
        if (is_refuted_or_lost(e.bound)) {
            bool parent_has_healthy = false;
            if (i < node_path.size() && node_path[i] < nodes_.size()) {
                const GraphNode& pn = nodes_[node_path[i]];
                for (uint16_t k = 0; k < pn.num_edges; ++k) {
                    if (!is_refuted_or_lost(edges_[pn.first_edge + k].bound)) {
                        parent_has_healthy = true;
                        break;
                    }
                }
            }
            if (parent_has_healthy) {
                quarantine_cut = static_cast<int>(i);
                break;
            }
        }
    }

    if (!node_path.empty() && node_path.back() < nodes_.size()) {
        GraphNode& leaf_n = nodes_[node_path.back()];
        leaf_n.visits += 1;
        leaf_n.total_q += static_cast<double>(std::clamp(leaf_value_for_leaf_stm, -1.0f, 1.0f));
    }

    float v = -leaf_value_for_leaf_stm;
    const int stop_i = (quarantine_cut >= 1) ? quarantine_cut : 0;
    for (int i = static_cast<int>(edge_path.size()) - 1; i >= stop_i; --i) {
        GraphEdge& e = edges_[edge_path[static_cast<size_t>(i)]];

        if (e.child_node != UINT32_MAX && e.child_node < nodes_.size()) {
            const GraphNode& child = nodes_[e.child_node];
            if (child.state == NODE_EXPANDED && child.num_edges > 0) {
                bool opp_has_win = false;
                int16_t min_opp_win_plies = 30000;
                bool all_opp_lost = true;
                int16_t max_opp_loss_plies = 0;

                for (uint16_t k = 0; k < child.num_edges; ++k) {
                    const GraphEdge& ce = edges_[child.first_edge + k];
                    if (ce.bound == BOUND_SOLVED_WIN && ce.mate_plies > 0 && ce.mate_plies < 400) {
                        opp_has_win = true;
                        min_opp_win_plies = std::min(min_opp_win_plies, ce.mate_plies);
                    }
                    if (ce.bound == BOUND_SOLVED_LOSS && ce.mate_plies > 0 && ce.mate_plies < 400) {
                        max_opp_loss_plies = std::max(max_opp_loss_plies, ce.mate_plies);
                    } else {
                        all_opp_lost = false;
                    }
                }

                if (opp_has_win) {
                    int16_t new_plies = static_cast<int16_t>(min_opp_win_plies + 1);
                    if (e.bound != BOUND_SOLVED_LOSS || e.mate_plies <= 0 || e.mate_plies >= 400 || new_plies < e.mate_plies) {
                        if (e.bound != BOUND_SOLVED_LOSS) ++solver_bounds_count_;
                        e.bound = BOUND_SOLVED_LOSS;
                        e.bound_q = -1.0f;
                        e.mate_plies = new_plies;
                    }
                } else if (all_opp_lost && max_opp_loss_plies > 0) {
                    int16_t new_plies = static_cast<int16_t>(max_opp_loss_plies + 1);
                    if (e.bound != BOUND_SOLVED_WIN || e.mate_plies <= 0 || e.mate_plies >= 400 || new_plies < e.mate_plies) {
                        if (e.bound != BOUND_SOLVED_WIN) ++solver_bounds_count_;
                        e.bound = BOUND_SOLVED_WIN;
                        e.bound_q = 1.0f;
                        e.mate_plies = new_plies;
                    }
                }
            }
        }

        if (e.bound == BOUND_SOLVED_WIN) {
            v = 1.0f;
        } else if (e.bound == BOUND_SOLVED_LOSS) {
            v = -1.0f;
        } else if (e.bound == BOUND_SOLVED_DRAW) {
            v = 0.0f;
        } else if (e.bound == BOUND_REFUTED) {
            v = std::min(v, e.bound_q);
        }
        e.visits += 1;
        double dv = static_cast<double>(v);
        e.total_q += dv;
        e.total_sq_q += dv * dv;
        if (static_cast<size_t>(i) < node_path.size() && node_path[static_cast<size_t>(i)] < nodes_.size()) {
            GraphNode& pn = nodes_[node_path[static_cast<size_t>(i)]];
            pn.visits += 1;
            pn.total_q += dv;
        }
        v = -v;
    }
}

void McgsEngine::maybe_schedule_scout_locked(uint32_t node_idx, const Board& board, bool is_root,
                                             int known_sf_cp, bool have_sf_cp) {
    if (!cfg_.enable_cpu_scout) return;
    GraphNode& node = nodes_[node_idx];
    if (node.num_edges == 0) return;

    const float unc_thresh = node.has_native_unc ? cfg_.uncertainty_trigger : 0.52f;
    const bool high_uncertainty = (node.uncertainty >= unc_thresh);
    const bool parent_in_check = board.in_check();
    const uint64_t gen = generation_.load(std::memory_order_relaxed);
    int parent_sf = known_sf_cp;
    bool sf_ready = have_sf_cp;

    for (uint16_t k = 0; k < node.num_edges; ++k) {
        uint32_t e_idx = node.first_edge + k;
        GraphEdge& e = edges_[e_idx];
        if (e.scout_queued || e.bound != BOUND_NONE) continue;

        Board next = board;
        if (!next.make_move(e.move)) continue;

        bool gives_check = next.in_check();
        bool tactical_move = gives_check || e.move.is_capture() || e.move.is_promotion() || parent_in_check;
        bool top_candidate = (e.prior >= 0.14f) || (e.visits >= 12);

        if (is_root || (tactical_move && (top_candidate || high_uncertainty)) || (high_uncertainty && e.prior >= 0.25f)) {
            e.scout_queued = true;
            ScoutJob job;
            job.generation = gen;
            job.edge_idx = e_idx;
            job.board_before_move = board;
            job.board_after_move = next;
            job.parent_gpu_q = node.eval_q;
            job.edge_prior = e.prior;
            job.parent_sf_cp = parent_sf;
            job.has_parent_sf = sf_ready;
            job.has_before_board = true;
            job.is_root_edge = is_root;
            job.priority = (is_root ? 100.0f : 10.0f) +
                           (gives_check ? 25.0f : 0.0f) +
                           (e.move.is_capture() ? 15.0f : 0.0f) +
                           20.0f * e.prior +
                           35.0f * node.uncertainty;
            scout_pool_.enqueue(job);
        }
    }
}

void McgsEngine::verify_top_root_candidates(uint32_t root_idx, const Board& root_board,
                                            int root_sf_cp, int64_t rem_ms) {
    if (!cfg_.enable_cpu_scout || rem_ms < 40) return;

    struct CandItem {
        uint32_t edge_idx = 0;
        uint32_t visits = 0;
        Move move{};
        Board after_move;
        BoundType prev_bound = BOUND_NONE;
        int my_cp = 0;
        int comp_depth = 0;
    };

    std::vector<CandItem> cands;
    float root_gpu_q = 0.0f;

    {
        std::lock_guard<std::mutex> lk(graph_mtx_);
        if (root_idx >= nodes_.size()) return;
        const GraphNode& rn = nodes_[root_idx];
        if (rn.state != NODE_EXPANDED || rn.num_edges <= 1) return;
        root_gpu_q = rn.eval_q;

        auto ranked = rank_root_edges_locked(root_idx);
        const size_t max_cands = (scout_pool_.num_workers() >= 3) ? 4u : 3u;
        cands.reserve(max_cands);
        for (const auto& re : ranked) {
            if (cands.size() >= max_cands) break;
            const GraphEdge& e = edges_[re.edge_idx];
            if (e.visits == 0) continue;
            if (e.bound == BOUND_SOLVED_WIN || e.bound == BOUND_SOLVED_LOSS || e.bound == BOUND_SOLVED_DRAW) continue;
            if (!cands.empty() && e.visits < 6) continue;
            Board next = root_board;
            if (!next.make_move(e.move)) continue;
            CandItem ci;
            ci.edge_idx = re.edge_idx;
            ci.visits = e.visits;
            ci.move = e.move;
            ci.after_move = next;
            ci.prev_bound = e.bound;
            cands.push_back(ci);
        }
    }

    if (cands.empty()) return;

    const int eg_ver_bonus = (root_board.piece_count() <= 10) ? 2 : ((root_board.piece_count() <= 15) ? 1 : 0);
    const int verify_depth = std::clamp(cfg_.scout_depth + eg_ver_bonus + ((rem_ms >= 180) ? 2 : 1), 4, 14);
    const bool parallel_ver = (scout_pool_.is_running() && scout_pool_.num_workers() >= 2 && cands.size() >= 2);
    const uint64_t node_cap = parallel_ver
                              ? ((rem_ms >= 180) ? 54000ULL : 28000ULL)
                              : ((rem_ms >= 220) ? 36000ULL : 16000ULL);
    const int64_t total_ver_budget_ms = std::clamp<int64_t>(rem_ms, 20, 110);

    std::vector<VerifyBatchItem> vitems(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        vitems[i].after_move = cands[i].after_move;
    }
    if (!scout_pool_.verify_batch_tactical_cp(vitems, verify_depth, node_cap, total_ver_budget_ms, &stop_flag_)) {
        return;
    }
    uint64_t jobs_run = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        cands[i].my_cp = -vitems[i].out_cp;
        cands[i].comp_depth = vitems[i].out_completed_depth;
        ++jobs_run;
    }

    int best_ver_cp = -MATE_SCORE;
    for (const auto& ci : cands) {
        best_ver_cp = std::max(best_ver_cp, ci.my_cp);
    }

    (void)root_sf_cp;
    const int gpu_cp = q_to_cp(root_gpu_q);
    const int root_q_cp = scout_pool_.eval_qsearch_baseline(root_board, 256ULL);
    const int parent_baseline = std::min(gpu_cp + 60, root_q_cp);
    const int margin = cfg_.refutation_margin_cp;
    const int sibling_margin = std::max(185, (margin * 4) / 5);

    uint64_t new_bounds = 0;
    {
        std::lock_guard<std::mutex> lk(graph_mtx_);
        for (const auto& ci : cands) {
            if (ci.edge_idx >= edges_.size()) continue;
            GraphEdge& e = edges_[ci.edge_idx];
            if (ci.comp_depth >= static_cast<int>(e.scout_depth)) {
                e.scout_cp = static_cast<int16_t>(std::clamp(ci.my_cp, -32000, 32000));
                e.scout_delta_cp = static_cast<int16_t>(std::clamp(ci.my_cp - root_q_cp, -32000, 32000));
                e.scout_depth = static_cast<uint8_t>(std::clamp(ci.comp_depth, 0, 255));
                e.has_scout_eval = true;
            }
            if (e.bound == BOUND_SOLVED_WIN || e.bound == BOUND_SOLVED_LOSS || e.bound == BOUND_SOLVED_DRAW) {
                continue;
            }
            if (ci.my_cp >= MATE_THRESHOLD && !e.allows_opp_3fold) {
                e.bound = BOUND_SOLVED_WIN;
                e.mate_plies = static_cast<int16_t>((MATE_SCORE - ci.my_cp) + 1);
                e.bound_q = 1.0f;
                e.scout_cp = static_cast<int16_t>(std::clamp(ci.my_cp, -32000, 32000));
                if (ci.prev_bound == BOUND_NONE) ++new_bounds;
            } else if (ci.my_cp <= -MATE_THRESHOLD) {
                e.bound = BOUND_SOLVED_LOSS;
                e.mate_plies = static_cast<int16_t>((MATE_SCORE + ci.my_cp) + 1);
                e.bound_q = -1.0f;
                e.scout_cp = static_cast<int16_t>(std::clamp(ci.my_cp, -32000, 32000));
                if (ci.prev_bound == BOUND_NONE) ++new_bounds;
            } else if (ci.my_cp >= TB_WIN_THRESHOLD && !e.allows_opp_3fold) {
                e.bound = BOUND_SOLVED_WIN;
                e.mate_plies = static_cast<int16_t>(400 + std::clamp((TB_WIN_SCORE - ci.my_cp) + 1, 1, 250));
                e.bound_q = 1.0f;
                e.scout_cp = static_cast<int16_t>(std::clamp(ci.my_cp, -32000, 32000));
                if (ci.prev_bound == BOUND_NONE) ++new_bounds;
            } else if (ci.my_cp <= -TB_WIN_THRESHOLD) {
                e.bound = BOUND_SOLVED_LOSS;
                e.mate_plies = static_cast<int16_t>(400 + std::clamp((TB_WIN_SCORE + ci.my_cp) + 1, 1, 250));
                e.bound_q = -1.0f;
                e.scout_cp = static_cast<int16_t>(std::clamp(ci.my_cp, -32000, 32000));
                if (ci.prev_bound == BOUND_NONE) ++new_bounds;
            } else {
                const float anchored_mq = anchor_root_edge_q_locked(e, e.raw_mean_q(root_gpu_q - 0.15f));
                const bool gpu_comp = (e.visits >= 10 && e.prior >= 0.10f &&
                                       anchored_mq >= std::max(-0.22f, root_gpu_q - 0.10f));
                const int eff_margin = gpu_comp ? (margin + 85) : margin;
                const int eff_sib_margin = gpu_comp ? (sibling_margin + 85) : sibling_margin;
                const int floor_parent = gpu_comp ? -205 : -std::max(120, margin / 2);
                const int floor_sib = (best_ver_cp >= 180) ? 15 : (gpu_comp ? -205 : -115);
                const int req_sib_drop = (best_ver_cp >= 180) ? (eff_sib_margin + 35) : eff_sib_margin;

                const bool drop_vs_parent = ((parent_baseline - ci.my_cp) >= eff_margin &&
                                             ci.my_cp <= floor_parent);
                const bool drop_vs_sibling = (cands.size() >= 2 &&
                                              (best_ver_cp - ci.my_cp) >= req_sib_drop &&
                                              ci.my_cp <= floor_sib);
                if (drop_vs_parent || drop_vs_sibling) {
                    e.bound = BOUND_REFUTED;
                    e.bound_q = cp_to_q(ci.my_cp);
                    e.scout_cp = static_cast<int16_t>(std::clamp(ci.my_cp, -32000, 32000));
                    if (ci.prev_bound == BOUND_NONE) ++new_bounds;
                } else if (e.bound == BOUND_REFUTED &&
                           ((gpu_comp && ci.my_cp > -195 && (best_ver_cp - ci.my_cp) < (req_sib_drop - 30)) ||
                            ((parent_baseline - ci.my_cp) < (margin - 45) &&
                             (best_ver_cp - ci.my_cp) < 135 && ci.my_cp > -120))) {
                    e.bound = BOUND_NONE;
                    e.bound_q = 0.0f;
                    e.scout_cp = 0;
                }
            }
        }
    }
    scout_pool_.add_verification_stats(jobs_run, new_bounds);
}

Move McgsEngine::detect_alekhine_style_move(const PositionHistory& history) {
    if (history.states.empty()) return Move{};
    const Board& b = history.current();
    if (b.side_to_move() != BLACK || b.fullmove_number() > 10 || b.in_check()) return Move{};
    if (b.king_sq(BLACK) != make_sq(4, 7) || !(b.castling_rights() & BLACK_OO)) return Move{};

    const int sq_f8 = make_sq(5, 7);
    if (b.piece_type_at(sq_f8) != BISHOP || b.color_at(sq_f8) != BLACK) return Move{};

    if ((b.piece_type_at(make_sq(4, 5)) == PAWN && b.color_at(make_sq(4, 5)) == BLACK) ||
        (b.piece_type_at(make_sq(4, 4)) == PAWN && b.color_at(make_sq(4, 4)) == BLACK)) {
        return Move{};
    }

    bool is_alekhine = false;
    if (history.states.size() >= 3) {
        const Board& s0 = history.states[0];
        const Board& s1 = history.states[1];
        const Board& s2 = history.states[2];
        if (s0.fullmove_number() == 1 && s0.side_to_move() == WHITE &&
            s1.piece_type_at(make_sq(4, 3)) == PAWN && s1.color_at(make_sq(4, 3)) == WHITE &&
            s1.piece_type_at(make_sq(4, 1)) == NO_PIECE_TYPE &&
            s2.piece_type_at(make_sq(5, 5)) == KNIGHT && s2.color_at(make_sq(5, 5)) == BLACK &&
            s2.piece_type_at(make_sq(6, 7)) == NO_PIECE_TYPE) {
            is_alekhine = true;
        }
    }
    const bool w_e5 = (b.piece_type_at(make_sq(4, 4)) == PAWN && b.color_at(make_sq(4, 4)) == WHITE);
    if (!is_alekhine) {
        const bool b_c5 = (b.piece_type_at(make_sq(2, 4)) == PAWN && b.color_at(make_sq(2, 4)) == BLACK);
        const bool b_ng8 = (b.piece_type_at(make_sq(6, 7)) == KNIGHT && b.color_at(make_sq(6, 7)) == BLACK);
        if (w_e5 && !b_c5 && !b_ng8 && b.fullmove_number() >= 3) {
            is_alekhine = true;
        }
    }
    if (!is_alekhine) return Move{};

    if (b.piece_type_at(make_sq(5, 5)) == KNIGHT && b.color_at(make_sq(5, 5)) == BLACK && w_e5) {
        return Move{};
    }
    if (b.piece_type_at(make_sq(3, 4)) == KNIGHT && b.color_at(make_sq(3, 4)) == BLACK) {
        const bool w_c4 = (b.piece_type_at(make_sq(2, 3)) == PAWN && b.color_at(make_sq(2, 3)) == WHITE);
        const bool w_e4 = (b.piece_type_at(make_sq(4, 3)) == PAWN && b.color_at(make_sq(4, 3)) == WHITE);
        if (w_c4 || w_e4) return Move{};
    }

    const int sq_g7 = make_sq(6, 6);
    const int sq_g6 = make_sq(6, 5);
    const bool b_d7 = (b.piece_type_at(make_sq(3, 6)) == PAWN && b.color_at(make_sq(3, 6)) == BLACK);

    if (b.piece_type_at(sq_g7) == PAWN && b.color_at(sq_g7) == BLACK &&
        b.piece_type_at(sq_g6) == NO_PIECE_TYPE && (!b_d7 || b.fullmove_number() >= 4)) {
        Move m = b.parse_uci_move("g7g6");
        if (!m.is_none()) return m;
    }
    if (b.piece_type_at(sq_g6) == PAWN && b.color_at(sq_g6) == BLACK &&
        b.piece_type_at(sq_g7) == NO_PIECE_TYPE) {
        Move m = b.parse_uci_move("f8g7");
        if (!m.is_none()) return m;
    }
    return Move{};
}

std::vector<McgsEngine::RankedRootEdge> McgsEngine::rank_root_edges_locked(uint32_t root_idx) const {
    std::vector<RankedRootEdge> out;
    if (root_idx >= nodes_.size()) return out;
    const GraphNode& rn = nodes_[root_idx];
    if (rn.num_edges == 0) return out;

    uint32_t max_visits = 0;
    uint32_t max_healthy_visits = 0;
    bool has_healthy_move = false;
    auto is_non_saving_cycle_heavy = [&](const GraphEdge& e, float mq_est) -> bool {
        const uint32_t cyc_v = std::max(e.cycle_visits, e.subtree_cycles);
        if (cyc_v == 0 || cyc_v * 2 < e.visits) return false;
        if (rn.eval_q <= -0.25f && mq_est >= -0.06f && mq_est > rn.eval_q + 0.15f) return false;
        return true;
    };
    auto eff_edge_visits = [&](const GraphEdge& e) -> uint32_t {
        const uint32_t cyc_v = std::max(e.cycle_visits, e.subtree_cycles);
        if (cyc_v == 0) return e.visits;
        float raw_mq = e.raw_mean_q(rn.eval_q - 0.15f);
        if (rn.eval_q <= -0.25f && raw_mq >= -0.06f && raw_mq > rn.eval_q + 0.15f) {
            return e.visits;
        }
        return (e.visits > cyc_v) ? (e.visits - cyc_v) : 0u;
    };

    auto compute_edge_metrics = [&](const GraphEdge& e, float& out_mq, float& out_lcb) -> double {
        float raw_mq = e.raw_mean_q(rn.eval_q - 0.15f);
        out_mq = anchor_root_edge_q_locked(e, raw_mq);
        float raw_lcb = e.lcb_q(cfg_.lcb_stdevs, out_mq - 0.35f);
        out_lcb = raw_lcb - std::max(0.0f, raw_mq - out_mq);
        float c_mlh = (e.child_node != UINT32_MAX && e.child_node < nodes_.size())
                      ? nodes_[e.child_node].moves_left : rn.moves_left;
        float mlh_b = compute_mlh_bonus(out_mq, rn.moves_left, c_mlh, cfg_.mlh_weight);
        const bool gpu_comp = (e.visits >= 10 && e.prior >= 0.10f &&
                               out_mq >= std::max(-0.22f, rn.eval_q - 0.10f));
        const int soft_thresh = gpu_comp ? -195 : -140;
        double soft_scout_adj = 0.0;
        if (rn.eval_q > -0.80f && e.has_scout_eval && e.scout_depth >= 5 && e.scout_delta_cp <= soft_thresh) {
            double raw_adj = std::clamp(static_cast<double>(-e.scout_delta_cp + soft_thresh - 20) / 1800.0, 0.0, 0.10);
            soft_scout_adj = -(gpu_comp ? 0.30 * raw_adj : raw_adj);
        }
        double progress_adj = 0.0;
        if (rn.eval_q >= 0.88f && out_lcb >= 0.78f && (!e.has_scout_eval || e.scout_delta_cp > -75)) {
            const bool resets_50m = e.move.is_capture() ||
                                    (active_root_board_.piece_type_at(e.move.from()) == PAWN);
            if (resets_50m && out_lcb >= 0.80f) {
                const double hmc_f = std::clamp(static_cast<double>(active_root_board_.halfmove_clock()) / 60.0, 0.0, 1.0);
                progress_adj += 0.014 + 0.040 * hmc_f;
            }
            if (e.has_scout_eval && e.scout_depth >= 5 && e.scout_cp >= 150) {
                progress_adj += std::clamp(static_cast<double>(e.scout_cp - 150) / 15000.0, 0.0, 0.024);
            }
        }
        double rep_adj = 0.0;
        if (e.allows_opp_3fold && out_mq > 0.05f) {
            rep_adj -= static_cast<double>(out_mq) + 0.08;
        } else if (e.is_2fold_rep && out_mq > 0.30f) {
            rep_adj -= 0.12;
        }
        return static_cast<double>(out_lcb + mlh_b) + soft_scout_adj + progress_adj + rep_adj;
    };

    uint32_t raw_max_healthy_ev = 0;
    for (uint16_t k = 0; k < rn.num_edges; ++k) {
        const GraphEdge& e = edges_[rn.first_edge + k];
        const bool is_healthy = (e.bound == BOUND_NONE || e.bound == BOUND_SOLVED_WIN || e.bound == BOUND_SOLVED_DRAW);
        if (is_healthy) {
            raw_max_healthy_ev = std::max(raw_max_healthy_ev, eff_edge_visits(e));
        }
    }
    const uint32_t anchor_ref_min_v = std::max<uint32_t>(24u, (raw_max_healthy_ev * 35u) / 100u);

    float best_healthy_mq = -2.0f;
    for (uint16_t k = 0; k < rn.num_edges; ++k) {
        const GraphEdge& e = edges_[rn.first_edge + k];
        const bool is_healthy = (e.bound == BOUND_NONE || e.bound == BOUND_SOLVED_WIN || e.bound == BOUND_SOLVED_DRAW);
        if (!is_healthy) continue;
        if (e.bound == BOUND_SOLVED_WIN) {
            best_healthy_mq = std::max(best_healthy_mq, 1.0f);
        } else if (e.bound == BOUND_SOLVED_DRAW && eff_edge_visits(e) >= anchor_ref_min_v) {
            best_healthy_mq = std::max(best_healthy_mq, 0.0f);
        } else if (e.bound == BOUND_NONE && eff_edge_visits(e) >= anchor_ref_min_v) {
            float mq_tmp = 0.0f, lcb_tmp = 0.0f;
            (void)compute_edge_metrics(e, mq_tmp, lcb_tmp);
            best_healthy_mq = std::max(best_healthy_mq, mq_tmp);
        }
    }

    for (uint16_t k = 0; k < rn.num_edges; ++k) {
        const GraphEdge& e = edges_[rn.first_edge + k];
        uint32_t ev = eff_edge_visits(e);
        max_visits = std::max(max_visits, ev);
        const bool is_healthy = (e.bound == BOUND_NONE || e.bound == BOUND_SOLVED_WIN || e.bound == BOUND_SOLVED_DRAW);
        if (is_healthy && (e.visits > 0 || e.bound != BOUND_NONE)) {
            has_healthy_move = true;
            bool allow_gate_anchor = true;
            if (e.bound == BOUND_NONE && best_healthy_mq > -1.5f) {
                float mq_tmp = 0.0f, lcb_tmp = 0.0f;
                (void)compute_edge_metrics(e, mq_tmp, lcb_tmp);
                if (mq_tmp < best_healthy_mq - 0.45f) {
                    allow_gate_anchor = false;
                }
            }
            if (allow_gate_anchor) {
                max_healthy_visits = std::max(max_healthy_visits, ev);
            }
        }
    }
    if (max_healthy_visits == 0) {
        for (uint16_t k = 0; k < rn.num_edges; ++k) {
            const GraphEdge& e = edges_[rn.first_edge + k];
            const bool is_healthy = (e.bound == BOUND_NONE || e.bound == BOUND_SOLVED_WIN || e.bound == BOUND_SOLVED_DRAW);
            if (is_healthy) max_healthy_visits = std::max(max_healthy_visits, e.visits);
        }
    }
    if (max_visits == 0) {
        for (uint16_t k = 0; k < rn.num_edges; ++k) {
            max_visits = std::max(max_visits, edges_[rn.first_edge + k].visits);
        }
    }

    const float base_ratio = std::clamp(cfg_.lcb_min_visit_ratio, 0.05f, 0.95f);
    const float ratio = (cfg_.multi_pv > 1)
                        ? std::max(0.03f, base_ratio / static_cast<float>(std::min(6, cfg_.multi_pv)))
                        : base_ratio;
    const uint32_t dyn_min_cap = (max_healthy_visits <= 2u)
                                 ? max_healthy_visits
                                 : std::max<uint32_t>(2u, static_cast<uint32_t>(std::ceil(0.45f * static_cast<float>(max_healthy_visits))));
    const uint32_t capped_min_v = std::min<uint32_t>(cfg_.lcb_min_visits, dyn_min_cap);
    const uint32_t visit_gate = std::max<uint32_t>(
        capped_min_v,
        static_cast<uint32_t>(std::ceil(ratio * static_cast<float>(max_healthy_visits))));

    double best_gated_lcb = -1e9;
    for (uint16_t k = 0; k < rn.num_edges; ++k) {
        const GraphEdge& e = edges_[rn.first_edge + k];
        if (e.bound == BOUND_SOLVED_DRAW) {
            best_gated_lcb = std::max(best_gated_lcb, 0.0);
        } else if (e.bound == BOUND_NONE && e.visits > 0) {
            uint32_t ev = eff_edge_visits(e);
            uint32_t gate_v = (ev > 0) ? ev : e.visits;
            float mq_tmp = 0.0f, lcb_tmp = 0.0f;
            double eff_lcb_tmp = compute_edge_metrics(e, mq_tmp, lcb_tmp);
            if (gate_v >= visit_gate || gate_v == max_healthy_visits) {
                const double gated_val = is_non_saving_cycle_heavy(e, mq_tmp) ? std::min(0.0, eff_lcb_tmp) : eff_lcb_tmp;
                best_gated_lcb = std::max(best_gated_lcb, gated_val);
            }
        }
    }

    const uint32_t lcb_breakthrough_min = std::max<uint32_t>(16u, capped_min_v * 2u);

    out.reserve(rn.num_edges);
    for (uint16_t k = 0; k < rn.num_edges; ++k) {
        uint32_t e_idx = rn.first_edge + k;
        const GraphEdge& e = edges_[e_idx];
        float mq = 0.0f;
        float lcb = 0.0f;
        double eff_lcb = compute_edge_metrics(e, mq, lcb);

        RankedRootEdge re;
        re.edge_idx = e_idx;
        re.display_q = mq;
        re.lcb_q = lcb;

        if (e.bound == BOUND_SOLVED_WIN && !e.allows_opp_3fold) {
            re.display_q = 1.0f;
            re.lcb_q = 1.0f;
            const bool is_exact_mate = (e.mate_plies > 0 && e.mate_plies < 400);
            re.mate_moves = is_exact_mate ? ((e.mate_plies + 1) / 2) : 0;

            float c_mlh = (e.child_node != UINT32_MAX && e.child_node < nodes_.size())
                          ? nodes_[e.child_node].moves_left : rn.moves_left;
            const bool resets_50m = e.move.is_capture() ||
                                    (active_root_board_.piece_type_at(e.move.from()) == PAWN);
            double promo_pref = 0.0;
            if (e.move.is_promotion()) {
                promo_pref = (e.move.promo_piece() == QUEEN) ? 15.0 : -15.0;
            }
            const double rep_pen = e.is_2fold_rep ? -1e7 : 0.0;

            if (is_exact_mate) {
                re.rank_score = 1e13 - 1000.0 * static_cast<double>(e.mate_plies)
                                + promo_pref + 1e-4 * static_cast<double>(e.visits);
            } else {
                const int eff_plies = (e.mate_plies > 0) ? static_cast<int>(e.mate_plies) : 600;
                re.rank_score = 1e11 + rep_pen
                                + (resets_50m ? 50000.0 : 0.0)
                                - 100.0 * static_cast<double>(eff_plies)
                                - 10.0 * static_cast<double>(c_mlh)
                                + promo_pref
                                + 1e-4 * static_cast<double>(e.visits);
            }
        } else if (e.bound == BOUND_SOLVED_WIN && e.allows_opp_3fold) {
            re.display_q = 0.0f;
            re.lcb_q = 0.0f;
            double visit_share = static_cast<double>(e.visits) / static_cast<double>(std::max<uint32_t>(1, max_healthy_visits));
            re.rank_score = 1000.0 + 1.0 * visit_share + 0.1 * e.prior;
        } else if (e.bound == BOUND_SOLVED_LOSS) {
            re.display_q = -1.0f;
            re.lcb_q = -1.0f;
            re.mate_moves = (e.mate_plies > 0 && e.mate_plies < 400) ? -((e.mate_plies + 1) / 2) : 0;
            re.rank_score = -1e12 + static_cast<double>(e.mate_plies) + 0.01 * e.visits;
        } else if (e.bound == BOUND_SOLVED_DRAW) {
            re.display_q = 0.0f;
            re.lcb_q = 0.0f;
            double visit_share = static_cast<double>(e.visits) / static_cast<double>(std::max<uint32_t>(1, max_healthy_visits));
            re.rank_score = 1000.0 + 1.5 * visit_share + 0.2 * e.prior;
        } else if (e.bound == BOUND_REFUTED) {
            float clamped_q = std::min(mq, e.bound_q);
            float clamped_lcb = std::min(lcb, e.bound_q);
            re.display_q = clamped_q;
            re.lcb_q = clamped_lcb;
            double visit_share = static_cast<double>(e.visits) / static_cast<double>(std::max<uint32_t>(1, max_visits));
            if (has_healthy_move) {
                re.rank_score = -10000.0 + 100.0 * static_cast<double>(clamped_lcb) + 2.0 * visit_share + 0.2 * e.prior;
            } else if (e.visits > 0) {
                float blended_q = 0.50f * std::min(lcb, mq) + 0.50f * e.bound_q;
                re.rank_score = 100.0 + 100.0 * static_cast<double>(blended_q) + 2.0 * visit_share + 0.2 * e.prior;
            } else {
                re.rank_score = -1e6 + static_cast<double>(e.prior);
            }
        } else if (e.visits > 0) {
            uint32_t ev = eff_edge_visits(e);
            uint32_t gate_v = (ev > 0) ? ev : e.visits;
            double visit_share = static_cast<double>(gate_v) / static_cast<double>(std::max<uint32_t>(1, max_healthy_visits));
            const uint32_t req_bt_v = std::max<uint32_t>(lcb_breakthrough_min, (max_healthy_visits * 45u) / 100u);
            const bool scout_ok = (!e.has_scout_eval || e.scout_delta_cp > -85);
            const bool cyc_heavy = is_non_saving_cycle_heavy(e, mq);
            const bool lcb_breakthrough = !cyc_heavy && scout_ok && best_gated_lcb > -1e8 &&
                                          ((gate_v >= req_bt_v && eff_lcb >= best_gated_lcb + 0.065) ||
                                           (gate_v >= std::max<uint32_t>(36u, max_healthy_visits / 4u) &&
                                            eff_lcb >= best_gated_lcb + 0.14));

            double style_boost = 0.0;
            if (cfg_.style_tolerance_cp > 0 && !active_preferred_moves_.empty() &&
                best_gated_lcb > -1e8 && (gate_v >= visit_gate || gate_v == max_healthy_visits) &&
                scout_ok && !cyc_heavy) {
                if (std::find(active_preferred_moves_.begin(), active_preferred_moves_.end(), e.move) != active_preferred_moves_.end()) {
                    const int best_cp = q_to_cp(static_cast<float>(best_gated_lcb));
                    const int edge_cp = q_to_cp(static_cast<float>(eff_lcb));
                    if (edge_cp >= best_cp - cfg_.style_tolerance_cp) {
                        style_boost = 100.0 * static_cast<double>(cp_to_q(cfg_.style_tolerance_cp)) + 4.0;
                    }
                }
            }

            if (gate_v >= visit_gate || gate_v == max_healthy_visits || lcb_breakthrough) {
                const double scored_lcb = cyc_heavy ? std::min(0.0, eff_lcb) : eff_lcb;
                re.rank_score = 1000.0 + 100.0 * scored_lcb + 3.5 * visit_share + 0.4 * e.prior + style_boost;
            } else {
                const double scored_lcb = cyc_heavy ? std::min(0.0, eff_lcb) : eff_lcb;
                re.rank_score = 500.0 + 100.0 * visit_share + 25.0 * scored_lcb + 0.3 * e.prior;
            }
        } else {
            re.display_q = 0.0f;
            re.lcb_q = -1.0f;
            re.rank_score = -1e6 + static_cast<double>(e.prior);
        }

        out.push_back(re);
    }

    std::stable_sort(out.begin(), out.end(), [](const RankedRootEdge& a, const RankedRootEdge& b) {
        return a.rank_score > b.rank_score;
    });
    return out;
}

std::vector<Move> McgsEngine::extract_pv_from_edge_locked(uint32_t root_idx, uint32_t first_edge_idx, int max_len) const {
    std::vector<Move> pv;
    if (root_idx >= nodes_.size() || first_edge_idx >= edges_.size()) return pv;

    std::vector<uint32_t> seen;
    seen.push_back(root_idx);

    const GraphEdge& first_e = edges_[first_edge_idx];
    pv.push_back(first_e.move);
    uint32_t cur = first_e.child_node;

    for (int d = 1; d < max_len; ++d) {
        if (cur == UINT32_MAX || cur >= nodes_.size()) break;
        if (std::find(seen.begin(), seen.end(), cur) != seen.end()) break;
        seen.push_back(cur);

        const GraphNode& n = nodes_[cur];
        if (n.num_edges == 0) break;

        int best_k = -1;
        double best_score = -1e18;
        for (uint16_t k = 0; k < n.num_edges; ++k) {
            const GraphEdge& e = edges_[n.first_edge + k];
            if (e.visits == 0 && e.bound != BOUND_SOLVED_WIN) continue;
            float eq = anchor_best_reply_q_locked(e, e.raw_mean_q(0.0f));
            double sc = static_cast<double>(e.visits) + 2.0 * static_cast<double>(eq);
            if (e.bound == BOUND_SOLVED_WIN) sc = 1e12 - e.mate_plies;
            else if (e.bound == BOUND_SOLVED_LOSS) sc = -1e12 + e.mate_plies;
            else if (e.bound == BOUND_REFUTED) sc = -1e9 + 100.0 * static_cast<double>(e.bound_q) + 0.01 * e.visits;
            if (sc > best_score) {
                best_score = sc;
                best_k = k;
            }
        }
        if (best_k < 0) break;
        const GraphEdge& best_e = edges_[n.first_edge + static_cast<uint32_t>(best_k)];
        pv.push_back(best_e.move);
        cur = best_e.child_node;
    }
    return pv;
}

void McgsEngine::scan_immediate_root_terminals_locked(uint32_t root_idx, const PositionHistory& root_history) {
    if (root_idx >= nodes_.size()) return;
    const GraphNode& rn = nodes_[root_idx];
    if (rn.state != NODE_EXPANDED || rn.num_edges == 0) return;
    const Board& root_board = root_history.current();
    const auto& states = root_history.states;

    for (uint16_t k = 0; k < rn.num_edges; ++k) {
        GraphEdge& e = edges_[rn.first_edge + k];
        Board next = root_board;
        if (!next.make_move(e.move)) continue;

        MoveList opp_legals;
        next.generate_legal_moves(opp_legals);
        if (opp_legals.empty()) {
            if (next.in_check()) {
                e.bound = BOUND_SOLVED_WIN;
                e.bound_q = 1.0f;
                e.mate_plies = 1;
            } else {
                e.bound = BOUND_SOLVED_DRAW;
                e.bound_q = 0.0f;
                e.mate_plies = 0;
            }
            continue;
        }

        if (next.halfmove_clock() >= 100 || next.is_insufficient_material()) {
            e.bound = BOUND_SOLVED_DRAW;
            e.bound_q = 0.0f;
            e.mate_plies = 0;
            continue;
        }

        e.is_2fold_rep = false;
        e.allows_opp_3fold = false;

        int reps = 0;
        int max_back = next.halfmove_clock();
        int steps = 0;
        for (int j = static_cast<int>(states.size()) - 2; j >= 0 && steps + 2 <= max_back; j -= 2) {
            steps += 2;
            if (states[static_cast<size_t>(j)].hash() == next.hash()) ++reps;
        }
        if (reps >= 2) {
            e.bound = BOUND_SOLVED_DRAW;
            e.bound_q = 0.0f;
            e.mate_plies = 0;
            continue;
        }
        e.is_2fold_rep = (reps == 1);

        if (next.halfmove_clock() >= 3) {
            for (int m_i = 0; m_i < opp_legals.count; ++m_i) {
                Board opp_next = next;
                if (!opp_next.make_move(opp_legals[m_i])) continue;
                if (opp_next.halfmove_clock() == 0) continue;
                int opp_reps = 0;
                int opp_max_back = opp_next.halfmove_clock();
                int opp_steps = 0;
                if (root_board.hash() == opp_next.hash() && opp_max_back >= 2) {
                    ++opp_reps;
                }
                for (int j = static_cast<int>(states.size()) - 3; j >= 0 && opp_steps + 3 <= opp_max_back; j -= 2) {
                    opp_steps += 2;
                    if (states[static_cast<size_t>(j)].hash() == opp_next.hash()) ++opp_reps;
                }
                if (opp_reps >= 2) {
                    e.allows_opp_3fold = true;
                    if (e.bound == BOUND_SOLVED_WIN) {
                        e.bound = BOUND_NONE;
                        e.bound_q = 0.0f;
                        e.mate_plies = 0;
                    }
                    break;
                }
            }
        }
    }
}

void McgsEngine::emit_multipv_info_locked(uint32_t root_idx, uint64_t total_sims,
                                          int64_t elapsed_ms, int seldepth) const {
    auto ranked = rank_root_edges_locked(root_idx);
    if (ranked.empty()) return;

    const int mpv = std::clamp(cfg_.multi_pv, 1, static_cast<int>(ranked.size()));
    const int64_t safe_ms = std::max<int64_t>(1, elapsed_ms);
    const uint64_t nps = (total_sims * 1000ULL) / static_cast<uint64_t>(safe_ms);
    const uint64_t tbh = nnue_.tb_hits();

    std::vector<std::vector<Move>> pvs;
    pvs.reserve(static_cast<size_t>(mpv));
    int common_depth = 1;
    for (int idx = 0; idx < mpv; ++idx) {
        auto pv = extract_pv_from_edge_locked(root_idx, ranked[static_cast<size_t>(idx)].edge_idx, 20);
        common_depth = std::max(common_depth, static_cast<int>(pv.size()));
        pvs.push_back(std::move(pv));
    }
    const int sd = std::max(common_depth, seldepth);

    for (int idx = 0; idx < mpv; ++idx) {
        const RankedRootEdge& re = ranked[static_cast<size_t>(idx)];
        const auto& pv = pvs[static_cast<size_t>(idx)];

        std::cout << "info depth " << common_depth
                  << " seldepth " << sd
                  << " multipv " << (idx + 1);
        if (re.mate_moves != 0) {
            std::cout << " score mate " << re.mate_moves;
        } else {
            std::cout << " score cp " << q_to_cp(re.display_q);
        }
        std::cout << " nodes " << total_sims
                  << " nps " << nps
                  << " tbhits " << tbh
                  << " time " << safe_ms;
        if (!pv.empty()) {
            std::cout << " pv";
            for (Move m : pv) std::cout << " " << m.to_uci();
        }
        std::cout << "\n";
    }
    std::cout << std::flush;
}

SearchTelemetry McgsEngine::search(const PositionHistory& root_history, const SearchLimits& limits, bool emit_uci) {
    auto t_start = std::chrono::steady_clock::now();

    uint64_t gen = generation_.fetch_add(1, std::memory_order_acq_rel) + 1;
    scout_pool_.new_generation(gen);
    scout_pool_.reset_counters();
    evaluator_.reset_cache_stats();
    nnue_.reset_tb_hits();

    SearchTelemetry tel{};
    const Board& root_board = root_history.current();
    MoveList root_legal;
    root_board.generate_legal_moves(root_legal);

    if (root_legal.empty()) {
        while (is_pondering() && !stop_flag_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (emit_uci) std::cout << "bestmove 0000" << std::endl;
        return tel;
    }

    bool was_pondering = limits.ponder;
    auto sync_ponder_clock = [&]() {
        if (was_pondering && !is_pondering()) {
            t_start = std::chrono::steady_clock::now();
            was_pondering = false;
        }
    };

    int64_t base_target_ms = 0, max_ms = 0;
    compute_time_budget(root_board, limits, cfg_.move_overhead_ms, base_target_ms, max_ms);
    int64_t target_ms = base_target_ms;

    const int root_sf_cp = nnue_.evaluate_cp(root_board);

    // Immediate fast-path when there is only one legal move: evaluate post-move state and save clock
    if (root_legal.size() == 1 && !limits.infinite && limits.max_nodes == 0 && limits.max_depth == 0) {
        while (is_pondering() && !stop_flag_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        sync_ponder_clock();
        const Move only_mv = root_legal[0];
        Board after_only = root_board;
        after_only.make_move(only_mv);

        int forced_cp = 0;
        int forced_mate = 0;
        MoveList opp_legals;
        after_only.generate_legal_moves(opp_legals);
        if (opp_legals.empty()) {
            if (after_only.in_check()) {
                forced_mate = 1;
                forced_cp = 10000;
            }
        } else {
            bool used_graph_q = false;
            {
                std::lock_guard<std::mutex> lk(graph_mtx_);
                auto it = trans_table_.find(after_only.hash());
                if (it != trans_table_.end() && it->second < nodes_.size() &&
                    nodes_[it->second].state == NODE_EXPANDED) {
                    forced_cp = q_to_cp(-nodes_[it->second].eval_q);
                    used_graph_q = true;
                }
            }
            if (!used_graph_q) {
                forced_cp = -nnue_.evaluate_cp(after_only);
            }
        }

        auto t_now = std::chrono::steady_clock::now();
        int64_t ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(t_now - t_start).count());
        tel.best_move = only_mv;
        tel.score_cp = forced_cp;
        tel.mate_score = forced_mate;
        tel.best_visits = 1;
        tel.depth = 1;
        tel.seldepth = 1;

        MoveDecisionLog log_entry;
        log_entry.move_number = root_board.fullmove_number();
        log_entry.stm = root_board.side_to_move();
        log_entry.fen = root_board.to_fen();
        log_entry.target_ms = target_ms;
        log_entry.max_ms = max_ms;
        log_entry.elapsed_ms = ms;
        log_entry.stop_reason = (limits.ponder && stop_flag_.load(std::memory_order_acquire)) ? "gui_stop" : "only_legal_move";
        log_entry.root_sf_cp = root_sf_cp;
        log_entry.root_gpu_q = cp_to_q(forced_cp);
        log_entry.total_sims = 1;
        log_entry.chosen_move = only_mv;
        log_entry.chosen_cp = forced_cp;
        log_entry.chosen_mate = forced_mate;
        logger_.log_move(log_entry);

        if (emit_uci) {
            std::cout << "info depth 1 seldepth 1 multipv 1 ";
            if (forced_mate != 0) std::cout << "score mate " << forced_mate;
            else std::cout << "score cp " << forced_cp;
            std::cout << " nodes 1 nps " << (1000ULL / static_cast<uint64_t>(ms))
                      << " tbhits 0 time " << ms
                      << " pv " << only_mv.to_uci()
                      << "\nbestmove " << only_mv.to_uci() << std::endl;
        }
        return tel;
    }

    std::vector<SyzygyRootChoice> tb_root_choices;
    bool have_tb_root = false;
    if (cfg_.use_syzygy && root_board.castling_rights() == NO_CASTLING) {
        have_tb_root = nnue_.probe_syzygy_root(root_board, cfg_.syzygy_50_move_rule, tb_root_choices);
    }

    if (have_tb_root && !tb_root_choices.empty() && cfg_.multi_pv <= 1 && !limits.infinite && limits.max_nodes == 0) {
        while (is_pondering() && !stop_flag_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        sync_ponder_clock();
        const SyzygyRootChoice& best_tb = tb_root_choices.front();
        auto t_now = std::chrono::steady_clock::now();
        int64_t ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(t_now - t_start).count());
        int tb_cp = (best_tb.wdl >= 2) ? 4000 : ((best_tb.wdl == 1) ? 35 : ((best_tb.wdl == 0) ? 0 : ((best_tb.wdl == -1) ? -35 : -4000)));
        tel.best_move = best_tb.move;
        tel.score_cp = tb_cp;
        tel.tb_hits = nnue_.tb_hits();
        tel.depth = 1;
        tel.seldepth = 1;

        MoveDecisionLog log_entry;
        log_entry.move_number = root_board.fullmove_number();
        log_entry.stm = root_board.side_to_move();
        log_entry.fen = root_board.to_fen();
        log_entry.target_ms = target_ms;
        log_entry.max_ms = max_ms;
        log_entry.elapsed_ms = ms;
        log_entry.stop_reason = (limits.ponder && stop_flag_.load(std::memory_order_acquire)) ? "gui_stop" : "syzygy_root";
        log_entry.root_sf_cp = root_sf_cp;
        log_entry.tb_hits = tel.tb_hits;
        log_entry.chosen_move = best_tb.move;
        log_entry.chosen_cp = tb_cp;
        logger_.log_move(log_entry);

        if (emit_uci) {
            std::cout << "info depth 1 seldepth 1 multipv 1 score cp " << tb_cp
                      << " nodes 1 nps " << (1000ULL / static_cast<uint64_t>(ms))
                      << " tbhits " << tel.tb_hits
                      << " time " << ms
                      << " pv " << best_tb.move.to_uci()
                      << "\ninfo string [Bifrost Syzygy] Root DTZ choice: " << best_tb.move.to_uci()
                      << " (wdl=" << best_tb.wdl << ", dtz=" << best_tb.dtz << ")"
                      << "\nbestmove " << best_tb.move.to_uci() << std::endl;
        }
        return tel;
    }

    auto apply_tb_bounds_to_root_locked = [&](uint32_t r_idx) {
        if (!have_tb_root || tb_root_choices.empty() || r_idx >= nodes_.size()) return;
        const GraphNode& rn = nodes_[r_idx];
        const int best_wdl = tb_root_choices.front().wdl;
        for (uint16_t k = 0; k < rn.num_edges; ++k) {
            GraphEdge& e = edges_[rn.first_edge + k];
            for (const auto& ch : tb_root_choices) {
                if (ch.move == e.move) {
                    if (best_wdl >= 2) {
                        if (ch.wdl < 2) {
                            e.bound = (ch.wdl == 0 || ch.wdl == 1) ? BOUND_SOLVED_DRAW : BOUND_SOLVED_LOSS;
                            e.bound_q = (ch.wdl >= 0) ? 0.0f : -1.0f;
                            e.mate_plies = static_cast<int16_t>(400 + ch.dtz);
                        }
                    } else if (best_wdl >= 0 && ch.wdl < best_wdl) {
                        e.bound = BOUND_SOLVED_LOSS;
                        e.bound_q = -1.0f;
                        e.mate_plies = static_cast<int16_t>(400 + ch.dtz);
                    }
                    break;
                }
            }
        }
    };

    const Color root_stm = root_board.side_to_move();
    const bool use_contempt = (cfg_.contempt_cp != 0) &&
                              ((!limits.infinite && cfg_.multi_pv <= 1) || cfg_.analyze_contempt);
    const float base_contempt_q = use_contempt
                                  ? std::clamp(static_cast<float>(cfg_.contempt_cp) / 350.0f, -0.25f, 0.25f)
                                  : 0.0f;

    bool tactical_alert = false;
    bool alert_checked = false;
    bool instability_extended = false;
    const int rem_clock_ms = (root_stm == WHITE) ? limits.wtime_ms : limits.btime_ms;
    auto update_tactical_alert_locked = [&](uint32_t r_idx) {
        if (alert_checked || r_idx >= nodes_.size()) return;
        const GraphNode& rn = nodes_[r_idx];
        if (rn.state != NODE_EXPANDED) return;
        alert_checked = true;
        int root_gpu_cp = q_to_cp(rn.eval_q);
        int div_cp = std::abs(root_gpu_cp - root_sf_cp);
        if (!limits.infinite && limits.movetime_ms == 0 &&
            rn.eval_q >= 0.992f && root_sf_cp >= 700 && rn.uncertainty < 0.45f) {
            target_ms = std::min<int64_t>(base_target_ms, std::max<int64_t>(450, (base_target_ms * 68) / 100));
            return;
        }
        float unc_lim = rn.has_native_unc
                        ? std::max(0.24f, cfg_.uncertainty_trigger * 1.55f)
                        : ((std::abs(rn.eval_q) < 0.75f) ? 0.61f : 0.74f);
        if (div_cp >= 150 || rn.uncertainty >= unc_lim) {
            tactical_alert = true;
            if (!limits.infinite && limits.movetime_ms == 0 && rem_clock_ms >= 3500 && max_ms > base_target_ms) {
                target_ms = std::min<int64_t>(max_ms, (base_target_ms * 122) / 100);
            }
        }
        const int stm_i = static_cast<int>(root_stm);
        if (!limits.infinite && limits.movetime_ms == 0 && has_last_own_score_[stm_i]) {
            if ((last_own_score_q_[stm_i] - rn.eval_q) >= 0.14f && rem_clock_ms >= 3000 && max_ms > target_ms) {
                tactical_alert = true;
                target_ms = std::min<int64_t>(max_ms, std::max<int64_t>(target_ms, (base_target_ms * 160) / 100));
            }
        }
    };

    auto check_root_instability_locked = [&](uint32_t r_idx) -> bool {
        if (r_idx >= nodes_.size()) return false;
        const GraphNode& rn = nodes_[r_idx];
        if (rn.state != NODE_EXPANDED || rn.num_edges <= 1) return false;

        uint32_t v1 = 0;
        int best_k = -1;
        int healthy_cnt = 0;
        for (uint16_t k = 0; k < rn.num_edges; ++k) {
            const GraphEdge& e = edges_[rn.first_edge + k];
            if (!is_refuted_or_lost(e.bound)) ++healthy_cnt;
            if (e.visits > v1) {
                v1 = e.visits;
                best_k = static_cast<int>(k);
            }
        }
        if (best_k < 0 || v1 < 16 || healthy_cnt <= 1) return false;

        const GraphEdge& leader = edges_[rn.first_edge + static_cast<uint32_t>(best_k)];
        if (is_refuted_or_lost(leader.bound)) return true;

        const float raw_q1 = leader.raw_mean_q(rn.eval_q - 0.15f);
        const float q1 = anchor_root_edge_q_locked(leader, raw_q1);
        const float lcb1 = leader.lcb_q(cfg_.lcb_stdevs, q1 - 0.35f) - std::max(0.0f, raw_q1 - q1);

        if (q1 < rn.eval_q - 0.15f) return true;

        const uint32_t alt_gate = std::max<uint32_t>(4, v1 / 20);
        for (uint16_t k = 0; k < rn.num_edges; ++k) {
            if (static_cast<int>(k) == best_k) continue;
            const GraphEdge& e = edges_[rn.first_edge + k];
            if (is_refuted_or_lost(e.bound)) continue;
            if (e.bound == BOUND_SOLVED_WIN) return true;
            if (e.visits < 8 && e.visits < alt_gate) continue;

            float raw_qe = e.raw_mean_q(rn.eval_q - 0.15f);
            float qe = anchor_root_edge_q_locked(e, raw_qe);
            float lcbe = e.lcb_q(cfg_.lcb_stdevs, qe - 0.35f) - std::max(0.0f, raw_qe - qe);
            if (e.visits >= 8 && qe > q1 + 0.12f) {
                return true;
            }
            if (e.visits >= alt_gate && (qe > q1 + 0.015f || lcbe > lcb1 + 0.005f)) {
                return true;
            }
        }
        return false;
    };

    std::vector<Move> pref_moves;
    if (!limits.infinite && cfg_.multi_pv <= 1) {
        pref_moves = limits.preferred_moves;
        if (cfg_.alekhine_g6_bias) {
            Move alekhine_mv = detect_alekhine_style_move(root_history);
            if (!alekhine_mv.is_none() &&
                std::find(pref_moves.begin(), pref_moves.end(), alekhine_mv) == pref_moves.end()) {
                pref_moves.push_back(alekhine_mv);
                if (emit_uci) {
                    std::cout << "info string [Bifrost Style] Alekhine g6/Bg7 preference active: "
                              << alekhine_mv.to_uci() << " (tol=" << cfg_.style_tolerance_cp << "cp)" << std::endl;
                }
            }
        }
    }

    auto apply_root_style_prior_locked = [&](uint32_t r_idx) {
        if (active_preferred_moves_.empty() || r_idx >= nodes_.size()) return;
        const GraphNode& rn = nodes_[r_idx];
        if (rn.state != NODE_EXPANDED || rn.num_edges <= 1) return;
        bool boosted = false;
        for (uint16_t k = 0; k < rn.num_edges; ++k) {
            GraphEdge& re = edges_[rn.first_edge + k];
            if (std::find(active_preferred_moves_.begin(), active_preferred_moves_.end(), re.move) != active_preferred_moves_.end()) {
                re.prior = std::max(re.prior, 0.32f) * 1.38f;
                boosted = true;
            }
        }
        if (boosted) {
            float p_sum = 0.0f;
            for (uint16_t k = 0; k < rn.num_edges; ++k) p_sum += edges_[rn.first_edge + k].prior;
            if (p_sum > 0.0f) {
                const float inv_s = 1.0f / p_sum;
                for (uint16_t k = 0; k < rn.num_edges; ++k) edges_[rn.first_edge + k].prior *= inv_s;
            }
        }
    };

    uint32_t root_idx = 0;
    {
        std::lock_guard<std::mutex> lk(graph_mtx_);
        active_preferred_moves_ = pref_moves;
        solver_bounds_count_ = 0;
        tel.reused_nodes = try_reuse_subgraph_locked(root_board, root_idx);
        if (tel.reused_nodes == 0) {
            nodes_.reserve(std::min<size_t>(cfg_.max_arena_nodes, 65536));
            edges_.reserve(std::min<size_t>(cfg_.max_arena_nodes * 16, 262144));
            bool dummy_tr = false;
            root_idx = get_or_create_node_locked(root_board, dummy_tr);
            nodes_[root_idx].state = NODE_UNEXPANDED;
        } else {
            if (nodes_[root_idx].state == NODE_EXPANDED) {
                apply_root_style_prior_locked(root_idx);
                scan_immediate_root_terminals_locked(root_idx, root_history);
                apply_tb_bounds_to_root_locked(root_idx);
                update_tactical_alert_locked(root_idx);
                maybe_schedule_scout_locked(root_idx, root_board, true, root_sf_cp, true);
            }
        }
        active_root_idx_ = root_idx;
        active_root_board_ = root_board;
    }

    uint64_t total_simulations = 0;
    int64_t last_info_ms = 0;
    int saturated_batches = 0;
    int max_seldepth = 1;
    std::string stop_reason = "gui_stop";

    GpuSlot slots[2];
    std::vector<uint32_t> batch_cycle_edges;

    auto expand_leaf_locked = [&](uint32_t leaf_idx, const Board& leaf_board, const EvalOutput& ev) {
        GraphNode& leaf = nodes_[leaf_idx];
        float adj_q = ev.q_value;
        if (base_contempt_q != 0.0f) {
            const float ref_rq = (leaf_idx == root_idx) ? ev.q_value : nodes_[root_idx].eval_q;
            if (ref_rq > -0.18f) {
                float fade = std::clamp((ref_rq + 0.18f) / 0.22f, 0.0f, 1.0f);
                float cq = base_contempt_q * fade * ev.draw_prob;
                adj_q = std::clamp(adj_q + ((leaf_board.side_to_move() == root_stm) ? -cq : cq), -1.0f, 1.0f);
            }
        }
        leaf.eval_q = adj_q;
        leaf.win_prob = ev.win_prob;
        leaf.draw_prob = ev.draw_prob;
        leaf.loss_prob = ev.loss_prob;
        leaf.moves_left = ev.moves_left;
        leaf.uncertainty = ev.uncertainty;
        leaf.has_native_unc = ev.has_native_unc;

        leaf.first_edge = static_cast<uint32_t>(edges_.size());
        leaf.num_edges = static_cast<uint16_t>(ev.move_priors.size());
        for (const auto& mp : ev.move_priors) {
            GraphEdge ge;
            ge.move = mp.first;
            ge.prior = mp.second;
            edges_.push_back(ge);
        }
        if (leaf_idx == root_idx && std::abs(cfg_.root_policy_temp - 1.0f) > 1e-3f && leaf.num_edges > 1) {
            const float inv_rt = 1.0f / std::clamp(cfg_.root_policy_temp, 0.50f, 2.00f);
            float p_sum = 0.0f;
            for (uint16_t k = 0; k < leaf.num_edges; ++k) {
                GraphEdge& re = edges_[leaf.first_edge + k];
                re.prior = std::pow(std::max(1e-6f, re.prior), inv_rt);
                p_sum += re.prior;
            }
            if (p_sum > 0.0f) {
                const float inv_s = 1.0f / p_sum;
                for (uint16_t k = 0; k < leaf.num_edges; ++k) {
                    edges_[leaf.first_edge + k].prior *= inv_s;
                }
            }
        }
        leaf.state = NODE_EXPANDED;

        if (leaf_idx == root_idx) {
            apply_root_style_prior_locked(root_idx);
            scan_immediate_root_terminals_locked(root_idx, root_history);
            apply_tb_bounds_to_root_locked(root_idx);
            update_tactical_alert_locked(root_idx);
            maybe_schedule_scout_locked(leaf_idx, leaf_board, true, root_sf_cp, true);
        } else {
            maybe_schedule_scout_locked(leaf_idx, leaf_board, false, 0, false);
        }
    };

    auto collect_batch = [&](GpuSlot& slot, int target_batch, uint64_t in_flight_sims,
                             int& out_term_or_cyc, int& out_inline_cache, bool& out_arena_full) {
        slot.tickets.clear();
        slot.items.clear();
        batch_cycle_edges.clear();
        out_term_or_cyc = 0;
        out_inline_cache = 0;
        out_arena_full = false;

        int max_attempts = target_batch * 4;
        int consec_collisions = 0;
        const int max_inline_cache = target_batch * 2;

        std::lock_guard<std::mutex> lk(graph_mtx_);
        if (nodes_.size() >= cfg_.max_arena_nodes) {
            out_arena_full = true;
            return;
        }

        std::vector<std::pair<uint32_t, uint32_t>> temp_vl_nodes;
        std::vector<std::pair<uint32_t, uint32_t>> temp_vl_edges;
        temp_vl_nodes.reserve(static_cast<size_t>(target_batch) * 8);
        temp_vl_edges.reserve(static_cast<size_t>(target_batch) * 8);
        std::vector<uint32_t> batch_terminal_nodes;
        std::vector<uint32_t> batch_solved_edges;
        batch_terminal_nodes.reserve(static_cast<size_t>(target_batch));
        batch_solved_edges.reserve(static_cast<size_t>(target_batch));

        std::unordered_map<uint32_t, uint32_t> root_col_vl;
        auto defer_collision_vl = [&](const std::vector<uint32_t>& n_path,
                                      const std::vector<uint32_t>& e_path,
                                      bool path_has_step_vl = true) {
            uint32_t extra = 0;
            if (!e_path.empty()) {
                extra = std::min<uint32_t>(8u, edges_[e_path.back()].visits / 16u);
            }
            const uint32_t step_already = path_has_step_vl ? 1u : 0u;
            for (size_t i = 0; i < n_path.size(); ++i) {
                uint32_t ni = n_path[i];
                uint32_t add = (i == 0) ? 1u : (1u + extra);
                if (add > step_already) {
                    nodes_[ni].virtual_loss += (add - step_already);
                }
                temp_vl_nodes.emplace_back(ni, add);
            }
            for (size_t i = 0; i < e_path.size(); ++i) {
                uint32_t ei = e_path[i];
                if (i == 0) {
                    const bool gpu_active = (!slot.items.empty() || in_flight_sims > 0ULL);
                    const uint32_t cap = gpu_active
                                         ? std::max<uint32_t>(6u, edges_[ei].visits / 5u)
                                         : UINT32_MAX;
                    uint32_t& cur_col = root_col_vl[ei];
                    if (cur_col >= cap) {
                        if (step_already > 0 && edges_[ei].virtual_loss >= step_already) {
                            edges_[ei].virtual_loss -= step_already;
                        }
                        continue;
                    }
                    ++cur_col;
                    if (step_already == 0) {
                        edges_[ei].virtual_loss += 1u;
                    }
                    temp_vl_edges.emplace_back(ei, 1u);
                } else {
                    uint32_t add = 1u + extra;
                    if (add > step_already) {
                        edges_[ei].virtual_loss += (add - step_already);
                    }
                    temp_vl_edges.emplace_back(ei, add);
                }
            }
        };

        auto rollback_deferred_vl = [&]() {
            for (const auto& kv : temp_vl_nodes) {
                if (nodes_[kv.first].virtual_loss >= kv.second) nodes_[kv.first].virtual_loss -= kv.second;
                else nodes_[kv.first].virtual_loss = 0;
            }
            for (const auto& kv : temp_vl_edges) {
                if (edges_[kv.first].virtual_loss >= kv.second) edges_[kv.first].virtual_loss -= kv.second;
                else edges_[kv.first].virtual_loss = 0;
            }
        };

        const float cur_root_q = (nodes_[root_idx].state == NODE_EXPANDED) ? nodes_[root_idx].eval_q : 0.0f;

        for (int att = 0; att < max_attempts && static_cast<int>(slot.tickets.size()) < target_batch; ++att) {
            if (out_term_or_cyc >= target_batch) {
                break;
            }
            if (nodes_.size() >= cfg_.max_arena_nodes) {
                out_arena_full = true;
                break;
            }
            if (limits.max_nodes > 0 && (total_simulations + in_flight_sims + slot.tickets.size()) >= limits.max_nodes) break;

            std::vector<uint32_t> node_path;
            std::vector<uint32_t> edge_path;
            std::vector<Board> hist = root_history.states;
            if (hist.size() > 16) {
                size_t keep = std::min<size_t>(hist.size(), static_cast<size_t>(root_board.halfmove_clock()) + 10);
                if (keep < hist.size()) {
                    hist.erase(hist.begin(), hist.end() - static_cast<ptrdiff_t>(keep));
                }
            }

            uint32_t cur = root_idx;
            node_path.push_back(cur);
            nodes_[cur].virtual_loss += 1;

            while (true) {
                max_seldepth = std::max(max_seldepth, static_cast<int>(edge_path.size()) + 1);
                GraphNode& cn = nodes_[cur];

                if (cn.state == NODE_TERMINAL) {
                    if (std::find(batch_terminal_nodes.begin(), batch_terminal_nodes.end(), cur) != batch_terminal_nodes.end()) {
                        defer_collision_vl(node_path, edge_path);
                        ++tel.collisions;
                        ++consec_collisions;
                        break;
                    }
                    batch_terminal_nodes.push_back(cur);
                    backpropagate_locked(edge_path, node_path, cn.eval_q, true);
                    ++total_simulations;
                    ++out_term_or_cyc;
                    break;
                }
                if (cn.state == NODE_EVALUATING) {
                    defer_collision_vl(node_path, edge_path);
                    ++tel.collisions;
                    ++consec_collisions;
                    break;
                }
                if (cn.state == NODE_UNEXPANDED) {
                    MoveList legals;
                    hist.back().generate_legal_moves(legals);
                    if (legals.empty()) {
                        const bool is_mate = hist.back().in_check();
                        cn.state = NODE_TERMINAL;
                        cn.eval_q = is_mate ? -1.0f : 0.0f;
                        cn.draw_prob = is_mate ? 0.0f : 1.0f;
                        cn.moves_left = 0.0f;
                        if (is_mate && !edge_path.empty()) {
                            GraphEdge& pe = edges_[edge_path.back()];
                            pe.bound = BOUND_SOLVED_WIN;
                            pe.bound_q = 1.0f;
                            pe.mate_plies = 1;
                        }
                        backpropagate_locked(edge_path, node_path, cn.eval_q, true);
                        ++total_simulations;
                        ++out_term_or_cyc;
                        break;
                    }

                    EvalBatchItem bi;
                    size_t h_start = (hist.size() > 8) ? (hist.size() - 8) : 0;
                    bi.history.assign(hist.begin() + static_cast<ptrdiff_t>(h_start), hist.end());
                    bi.legal_moves = legals;

                    EvalOutput cached_ev;
                    if (out_inline_cache < max_inline_cache &&
                        evaluator_.try_probe_cache(bi.history, static_cast<size_t>(legals.size()), cached_ev)) {
                        const Board& leaf_b = bi.history.back();
                        expand_leaf_locked(cur, leaf_b, cached_ev);
                        const float leaf_q = apply_rule50_decay(nodes_[cur].eval_q, leaf_b.halfmove_clock());
                        backpropagate_locked(edge_path, node_path, leaf_q, true);
                        ++total_simulations;
                        ++out_inline_cache;
                        consec_collisions = 0;
                        if (target_batch <= 1 && cur == root_idx) {
                            max_attempts = 0;
                        } else {
                            ++max_attempts;
                        }
                        break;
                    }

                    cn.state = NODE_EVALUATING;
                    RolloutTicket tk;
                    tk.node_path = std::move(node_path);
                    tk.edge_path = std::move(edge_path);
                    tk.leaf_node = cur;
                    tk.leaf_legal_moves = legals;

                    slot.tickets.push_back(std::move(tk));
                    slot.items.push_back(std::move(bi));
                    consec_collisions = 0;
                    break;
                }

                uint64_t parent_visits = 1;
                float visited_policy = 0.0f;
                bool has_non_refuted = false;
                bool root_has_unsolved = false;
                for (uint16_t k = 0; k < cn.num_edges; ++k) {
                    const GraphEdge& e = edges_[cn.first_edge + k];
                    if (!is_refuted_or_lost(e.bound)) {
                        has_non_refuted = true;
                        const bool exact_1ply = (e.bound == BOUND_SOLVED_WIN && e.mate_plies > 0 && e.mate_plies <= 2) ||
                                                (e.bound == BOUND_SOLVED_DRAW && e.mate_plies == 0);
                        if (!exact_1ply) root_has_unsolved = true;
                    }
                    uint32_t ev = e.visits + e.virtual_loss;
                    parent_visits += ev;
                    if (ev > 0) visited_policy += e.prior;
                }
                visited_policy = std::clamp(visited_policy, 0.0f, 1.0f);

                const float sqrt_parent = std::sqrt(static_cast<float>(parent_visits));
                const float eff_fpu_red = (cur == root_idx)
                                          ? ((cfg_.multi_pv > 1) ? std::min(0.03f, cfg_.root_fpu_reduction) : cfg_.root_fpu_reduction)
                                          : cfg_.fpu_reduction;
                const float fpu = std::clamp(cn.eval_q - eff_fpu_red * std::sqrt(visited_policy), -1.0f, 1.0f);
                float eff_cpuct = cfg_.cpuct + 1.25f * std::log((static_cast<float>(parent_visits) + 19653.0f) / 19652.0f);
                if (cur == root_idx) {
                    eff_cpuct *= (cfg_.multi_pv > 1)
                                 ? std::max(cfg_.root_cpuct_mult, 1.20f + 0.07f * static_cast<float>(std::min(8, cfg_.multi_pv)))
                                 : cfg_.root_cpuct_mult;
                }

                int best_k = -1;
                float best_puct = -1e9f;
                for (uint16_t k = 0; k < cn.num_edges; ++k) {
                    const uint32_t e_idx = cn.first_edge + k;
                    const GraphEdge& e = edges_[e_idx];
                    if (has_non_refuted && is_refuted_or_lost(e.bound)) {
                        continue;
                    }
                    if (cur == root_idx && root_has_unsolved) {
                        const bool exact_1ply = (e.bound == BOUND_SOLVED_WIN && e.mate_plies > 0 && e.mate_plies <= 2) ||
                                                (e.bound == BOUND_SOLVED_DRAW && e.mate_plies == 0);
                        if (exact_1ply) continue;
                    }
                    if (e.bound == BOUND_SOLVED_WIN &&
                        std::find(batch_solved_edges.begin(), batch_solved_edges.end(), e_idx) != batch_solved_edges.end()) {
                        continue;
                    }

                    float q = e.mean_q(fpu);
                    if (e.bound == BOUND_NONE && e.cycle_visits == 0 && e.subtree_cycles == 0 &&
                        e.child_node != UINT32_MAX && e.child_node < nodes_.size()) {
                        const GraphNode& ch = nodes_[e.child_node];
                        if (ch.visits > 0 && ch.state != NODE_UNEXPANDED) {
                            float tr_q = -ch.node_mean_q(-fpu);
                            if (e.visits == 0) {
                                q = (e.virtual_loss == 0)
                                    ? tr_q
                                    : std::clamp(tr_q - 0.45f * static_cast<float>(e.virtual_loss), -1.0f, 1.0f);
                                ++tel.tr_q_shares;
                            } else if (e.visits < 16 && ch.visits >= e.visits * 2 + 4) {
                                float w_tr = std::min(0.35f, static_cast<float>(ch.visits - e.visits) /
                                                             static_cast<float>(ch.visits + 16));
                                q = (1.0f - w_tr) * q + w_tr * tr_q;
                            }
                        }
                    }
                    float eff_prior = e.prior;

                    if (e.bound == BOUND_SOLVED_WIN) {
                        float win_b = 1.0f + 0.02f / static_cast<float>(std::max<int>(1, e.mate_plies));
                        uint32_t base_v = std::max<uint32_t>(1u, e.visits);
                        q = (win_b * static_cast<float>(base_v) - static_cast<float>(e.virtual_loss)) /
                            static_cast<float>(base_v + e.virtual_loss);
                    } else if (e.bound == BOUND_SOLVED_LOSS) {
                        q = -1.25f;
                        eff_prior *= 0.05f;
                    } else if (e.bound == BOUND_SOLVED_DRAW) {
                        uint32_t base_v = std::max<uint32_t>(1u, e.visits);
                        q = (-static_cast<float>(e.virtual_loss)) / static_cast<float>(base_v + e.virtual_loss);
                    } else {
                        q = (cur == root_idx) ? anchor_root_edge_q_locked(e, q)
                                              : anchor_best_reply_q_locked(e, q);
                        if (e.bound == BOUND_REFUTED) {
                            q = std::min(q, e.bound_q) - 0.12f;
                            eff_prior *= 0.25f;
                        } else if (e.has_scout_eval && e.scout_depth >= 4) {
                            const bool gpu_comp = (e.prior >= 0.10f && q >= std::max(-0.24f, cn.eval_q - 0.10f));
                            const int pen_thresh = gpu_comp ? -190 : -120;
                            if (e.scout_delta_cp >= 80) {
                                float boost = std::clamp(static_cast<float>(e.scout_delta_cp - 60) / 280.0f, 0.0f, 0.75f);
                                eff_prior = std::max(eff_prior, 0.12f) * (1.0f + boost);
                                if (cur != root_idx && e.scout_depth >= 5 && e.scout_delta_cp >= 120 && e.scout_cp >= 150) {
                                    const float sq = cp_to_q(e.scout_cp);
                                    if (sq > q + 0.16f) {
                                        q += 0.38f * (sq - q);
                                    }
                                }
                            } else if (e.scout_delta_cp <= pen_thresh) {
                                float pen = std::clamp(static_cast<float>(-e.scout_delta_cp + pen_thresh - 20) / 1400.0f, 0.0f, 0.16f);
                                if (gpu_comp) pen *= 0.30f;
                                q -= pen;
                                eff_prior *= std::max(0.40f, 1.0f - 2.0f * pen);
                            }
                        }
                        if (e.cycle_blocks > 0) {
                            const bool saving_root_draw = (cur == root_idx && cur_root_q <= -0.25f &&
                                                           q >= -0.06f && q > cur_root_q + 0.15f);
                            if (!saving_root_draw) {
                                eff_prior /= (1.0f + 0.85f * static_cast<float>(e.cycle_blocks));
                                q -= 0.04f * static_cast<float>(std::min<uint16_t>(e.cycle_blocks, 12u));
                            }
                        }
                        const uint32_t cyc_v = std::max(e.cycle_visits, e.subtree_cycles);
                        if (cyc_v >= 2u && cyc_v * 3u >= e.visits) {
                            const bool saving_root_draw = (cur == root_idx && cur_root_q <= -0.25f &&
                                                           q >= -0.06f && q > cur_root_q + 0.15f);
                            if (!saving_root_draw) {
                                const uint32_t denom = std::max<uint32_t>(1u, e.visits);
                                float cyc_ratio = std::min(1.0f, static_cast<float>(cyc_v) / static_cast<float>(denom));
                                if (cur != root_idx) {
                                    eff_prior *= std::max(0.06f, 1.0f - 0.85f * cyc_ratio) /
                                                 (1.0f + 0.06f * static_cast<float>(cyc_v));
                                } else {
                                    eff_prior *= std::max(0.10f, 1.0f - 0.70f * cyc_ratio);
                                }
                            }
                        }
                        if (e.visits > 0 && e.child_node != UINT32_MAX && e.child_node < nodes_.size()) {
                            q += compute_mlh_bonus(q, cn.moves_left, nodes_[e.child_node].moves_left, cfg_.mlh_weight);
                        }
                    }

                    float u = eff_cpuct * eff_prior * sqrt_parent / (1.0f + static_cast<float>(e.visits + e.virtual_loss));
                    float score = q + u;
                    if (score > best_puct) {
                        best_puct = score;
                        best_k = k;
                    }
                }
                if (best_k < 0) {
                    defer_collision_vl(node_path, edge_path);
                    ++tel.collisions;
                    ++consec_collisions;
                    break;
                }

                uint32_t chosen_e = cn.first_edge + static_cast<uint32_t>(best_k);
                edges_[chosen_e].virtual_loss += 1;
                edge_path.push_back(chosen_e);

                if (edges_[chosen_e].bound == BOUND_SOLVED_WIN) {
                    if (std::find(batch_solved_edges.begin(), batch_solved_edges.end(), chosen_e) != batch_solved_edges.end()) {
                        defer_collision_vl(node_path, edge_path);
                        ++tel.collisions;
                        ++consec_collisions;
                        break;
                    }
                    batch_solved_edges.push_back(chosen_e);
                    backpropagate_locked(edge_path, node_path, -1.0f, true);
                    ++total_simulations;
                    ++out_term_or_cyc;
                    break;
                }

                Board next_board = hist.back();
                next_board.make_move(edges_[chosen_e].move);
                hist.push_back(next_board);

                if (next_board.halfmove_clock() >= 100 || next_board.is_insufficient_material()) {
                    if (edge_path.size() == 1) {
                        edges_[chosen_e].bound = BOUND_SOLVED_DRAW;
                        edges_[chosen_e].bound_q = 0.0f;
                        edges_[chosen_e].mate_plies = 0;
                    }
                    if (std::find(batch_cycle_edges.begin(), batch_cycle_edges.end(), chosen_e) != batch_cycle_edges.end()) {
                        defer_collision_vl(node_path, edge_path, true);
                        ++tel.collisions;
                        ++consec_collisions;
                        break;
                    }
                    batch_cycle_edges.push_back(chosen_e);
                    float draw_leaf_q = compute_cycle_leaf_q(cur_root_q, edge_path.size(), base_contempt_q);
                    backpropagate_locked(edge_path, node_path, draw_leaf_q, true);
                    defer_collision_vl(node_path, edge_path, false);
                    ++total_simulations;
                    ++out_term_or_cyc;
                    break;
                }

                if (cfg_.enable_cpu_scout && edge_path.size() <= 3u) {
                    GraphEdge& ce = edges_[chosen_e];
                    const uint32_t req_sv = (edge_path.size() == 2u) ? 6u : 12u;
                    if (!ce.scout_queued && ce.bound == BOUND_NONE && ce.visits >= req_sv) {
                        ce.scout_queued = true;
                        ScoutJob sjob;
                        sjob.generation = gen;
                        sjob.edge_idx = chosen_e;
                        sjob.board_before_move = hist[hist.size() - 2];
                        sjob.board_after_move = next_board;
                        sjob.parent_gpu_q = nodes_[cur].eval_q;
                        sjob.edge_prior = ce.prior;
                        sjob.parent_sf_cp = (cur == root_idx) ? root_sf_cp : 0;
                        sjob.has_parent_sf = (cur == root_idx);
                        sjob.has_before_board = true;
                        sjob.is_root_edge = (cur == root_idx);
                        sjob.priority = (cur == root_idx ? 90.0f : 32.0f) +
                                        (next_board.in_check() ? 20.0f : 0.0f) +
                                        std::min(25.0f, static_cast<float>(ce.visits) * 0.5f);
                        scout_pool_.enqueue(sjob);
                    }
                }

                int reps = 0;
                int max_back = next_board.halfmove_clock();
                int steps = 0;
                for (int j = static_cast<int>(hist.size()) - 3; j >= 0 && steps + 2 <= max_back; j -= 2) {
                    steps += 2;
                    if (hist[static_cast<size_t>(j)].hash() == next_board.hash()) ++reps;
                }

                bool cycle_on_path = false;
                if (edges_[chosen_e].child_node != UINT32_MAX) {
                    uint32_t cand = edges_[chosen_e].child_node;
                    if (std::find(node_path.begin(), node_path.end(), cand) != node_path.end()) {
                        cycle_on_path = true;
                    }
                }

                // At ply 1, only true 3-fold repetition (reps >= 2) is an immediate draw;
                // 2-fold (reps == 1) expands normally so opponent deviations on ply 2 are searched.
                if (reps >= 2 || (edge_path.size() >= 2 && reps >= 1) || cycle_on_path) {
                    ++tel.cycles_avoided;
                    if (edge_path.size() == 1 && reps >= 2) {
                        edges_[chosen_e].bound = BOUND_SOLVED_DRAW;
                        edges_[chosen_e].bound_q = 0.0f;
                    }
                    bool freeze_redundant_cycle = (std::find(batch_cycle_edges.begin(), batch_cycle_edges.end(), chosen_e) != batch_cycle_edges.end());
                    uint32_t deflect_ei = UINT32_MAX;
                    if (!freeze_redundant_cycle && edges_[chosen_e].cycle_visits >= 4u && edge_path.size() >= 2u) {
                        for (size_t d = std::min(edge_path.size(), node_path.size()); d-- > 0;) {
                            const GraphNode& pn = nodes_[node_path[d]];
                            const uint32_t path_ei = edge_path[d];
                            for (uint16_t s = 0; s < pn.num_edges; ++s) {
                                const uint32_t sib_ei = pn.first_edge + s;
                                if (sib_ei == path_ei) continue;
                                const GraphEdge& sib = edges_[sib_ei];
                                if (is_refuted_or_lost(sib.bound)) continue;
                                const uint32_t sib_cyc = std::max(sib.cycle_visits, sib.subtree_cycles);
                                if (sib_cyc * 2 > sib.visits && sib.visits > 0) continue;
                                if (sib.visits < 24u || (d == 0) || sib.raw_mean_q(0.0f) > -0.08f) {
                                    freeze_redundant_cycle = true;
                                    deflect_ei = path_ei;
                                    break;
                                }
                            }
                            if (freeze_redundant_cycle) break;
                        }
                    }
                    if (freeze_redundant_cycle) {
                        if (deflect_ei != UINT32_MAX && edges_[deflect_ei].cycle_blocks < 250u) {
                            ++edges_[deflect_ei].cycle_blocks;
                        }
                        defer_collision_vl(node_path, edge_path, true);
                        ++tel.collisions;
                        ++consec_collisions;
                        break;
                    }
                    batch_cycle_edges.push_back(chosen_e);
                    ++edges_[chosen_e].cycle_visits;
                    for (uint32_t pe_idx : edge_path) {
                        ++edges_[pe_idx].subtree_cycles;
                    }
                    float cyc_leaf_q = compute_cycle_leaf_q(cur_root_q, edge_path.size(), base_contempt_q);
                    backpropagate_locked(edge_path, node_path, cyc_leaf_q, true);
                    defer_collision_vl(node_path, edge_path, false);
                    ++total_simulations;
                    ++out_term_or_cyc;
                    break;
                }

                if (edges_[chosen_e].child_node == UINT32_MAX) {
                    bool was_tr = false;
                    uint32_t child_idx = get_or_create_node_locked(next_board, was_tr);
                    if (was_tr) ++tel.transpositions;
                    edges_[chosen_e].child_node = child_idx;
                }

                cur = edges_[chosen_e].child_node;
                node_path.push_back(cur);
                nodes_[cur].virtual_loss += 1;
            }

            if (consec_collisions >= std::max(8, target_batch)) {
                break;
            }
        }

        rollback_deferred_vl();
    };

    auto apply_batch = [&](GpuSlot& slot) {
        if (slot.items.empty()) return;
        auto t_done = std::chrono::steady_clock::now();
        double b_ms = static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(t_done - slot.t_submit).count());
        if (b_ms >= 1.0 && b_ms < 500.0) {
            est_batch_ms_ = 0.65 * est_batch_ms_ + 0.35 * b_ms;
        }
        ++tel.batches;
        tel.gpu_evals += slot.items.size();

        std::lock_guard<std::mutex> lk(graph_mtx_);
        for (size_t i = 0; i < slot.tickets.size(); ++i) {
            const RolloutTicket& tk = slot.tickets[i];
            const Board& leaf_b = slot.items[i].history.back();
            expand_leaf_locked(tk.leaf_node, leaf_b, slot.outputs[i]);
            const float leaf_q = apply_rule50_decay(nodes_[tk.leaf_node].eval_q, leaf_b.halfmove_clock());
            backpropagate_locked(tk.edge_path, tk.node_path, leaf_q, true);
            ++total_simulations;
        }
    };

    bool root_needs_expand = false;
    {
        std::lock_guard<std::mutex> lk(graph_mtx_);
        root_needs_expand = (nodes_[root_idx].state == NODE_UNEXPANDED);
    }
    if (root_needs_expand && !stop_flag_.load(std::memory_order_acquire)) {
        int tc = 0;
        int ic = 0;
        bool af = false;
        collect_batch(slots[0], 1, 0, tc, ic, af);
        if (!slots[0].items.empty()) {
            evaluator_.prepare_batch(slots[0].items, slots[0].prepared, slots[0].outputs);
            submit_gpu_slot(&slots[0]);
            wait_gpu_slot();
            apply_batch(slots[0]);
        }
    }

    // Cold-Root Primer: synchronously expand the top 8 (or 16 in short blitz < 350ms)
    // root children before starting double-buffered 32-batches so Slot 1 immediately
    // searches Ply 2/3 responses and keeps DirectML batches full even under 200ms.
    if (!stop_flag_.load(std::memory_order_acquire) && root_legal.size() >= 4) {
        sync_ponder_clock();
        auto now_p = std::chrono::steady_clock::now();
        int64_t elapsed_p = std::chrono::duration_cast<std::chrono::milliseconds>(now_p - t_start).count();
        const bool ponder_p = is_pondering();
        const bool time_ok = limits.infinite || ponder_p ||
                             (limits.max_nodes > 0 && limits.max_nodes >= 32ULL) ||
                             (limits.max_nodes == 0 && (elapsed_p + 100) < target_ms);
        if (time_ok) {
            uint32_t exp_children = 0;
            {
                std::lock_guard<std::mutex> lk(graph_mtx_);
                const GraphNode& rn = nodes_[root_idx];
                if (rn.state == NODE_EXPANDED) {
                    for (uint16_t k = 0; k < rn.num_edges; ++k) {
                        uint32_t cid = edges_[rn.first_edge + k].child_node;
                        if (cid != UINT32_MAX && cid < nodes_.size() && nodes_[cid].state == NODE_EXPANDED) {
                            ++exp_children;
                        }
                    }
                }
            }
            if (exp_children < 4u) {
                const int desired_primer = (!limits.infinite && !ponder_p && limits.max_nodes == 0 && target_ms < 350) ? 16 : 8;
                int primer_b = std::min<int>(desired_primer, static_cast<int>(root_legal.size()));
                if (limits.max_nodes > 0 && total_simulations + static_cast<uint64_t>(primer_b) > limits.max_nodes) {
                    primer_b = static_cast<int>(limits.max_nodes - total_simulations);
                }
                if (primer_b > 0) {
                    int tc = 0;
                    int ic = 0;
                    bool af = false;
                    collect_batch(slots[0], primer_b, 0, tc, ic, af);
                    if (!slots[0].items.empty()) {
                        evaluator_.prepare_batch(slots[0].items, slots[0].prepared, slots[0].outputs);
                        submit_gpu_slot(&slots[0]);
                        wait_gpu_slot();
                        apply_batch(slots[0]);
                    }
                }
            }
        }
    }

    int in_flight = -1;
    int idle_iters = 0;
    bool reused_reset_done = false;
    while (!stop_flag_.load(std::memory_order_acquire)) {
        if (was_pondering && !is_pondering()) {
            t_start = std::chrono::steady_clock::now();
            was_pondering = false;
            last_info_ms = 0;
        }
        const bool unlimited_time = limits.infinite || is_pondering();
        auto now = std::chrono::steady_clock::now();
        int64_t elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - t_start).count();
        if (!unlimited_time && elapsed_ms >= max_ms) { stop_reason = "max_time"; break; }
        if (total_simulations > 0 && (tel.batches >= 2 || in_flight >= 0) &&
            !unlimited_time && limits.max_nodes == 0) {
            int64_t rem_in_flight_ms = 0;
            if (in_flight >= 0) {
                int64_t inflight_used = std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - slots[in_flight].t_submit).count();
                rem_in_flight_ms = std::max<int64_t>(0, static_cast<int64_t>(est_batch_ms_) - inflight_used);
            }
            const int64_t next_batch_ms = static_cast<int64_t>(est_batch_ms_ * 0.75);
            if (elapsed_ms + rem_in_flight_ms + next_batch_ms >= target_ms) {
                if (!instability_extended && limits.movetime_ms == 0 && rem_clock_ms >= 2500 && max_ms > target_ms) {
                    std::lock_guard<std::mutex> lk(graph_mtx_);
                    if (check_root_instability_locked(root_idx)) {
                        instability_extended = true;
                        target_ms = std::min<int64_t>(max_ms, std::max<int64_t>(target_ms, (base_target_ms * 145) / 100));
                    }
                }
                if (elapsed_ms + rem_in_flight_ms + next_batch_ms >= target_ms) {
                    stop_reason = "target_time";
                    break;
                }
            }
        }
        const uint64_t in_flight_sims = (in_flight >= 0) ? slots[in_flight].tickets.size() : 0ULL;
        if (limits.max_nodes > 0 && (total_simulations + in_flight_sims) >= limits.max_nodes) {
            stop_reason = "node_limit";
            break;
        }

        int target_batch = std::max(1, cfg_.batch_size);
        if (cfg_.adaptive_batch) {
            if (unlimited_time) {
                if (total_simulations >= 256) target_batch = std::max(target_batch, 48);
            } else if (limits.max_nodes == 0) {
                if (target_ms < 90) target_batch = std::min(target_batch, 16);
                else if (target_ms >= 2200 && total_simulations >= 256ULL && cfg_.batch_size <= 32) {
                    target_batch = 48;
                }
            }
        } else if (!unlimited_time && limits.max_nodes == 0) {
            if (target_ms < 90) target_batch = std::min(target_batch, 16);
        }

        const int cur_slot = (in_flight == 0) ? 1 : 0;
        int batch_terminal_or_cycle = 0;
        int batch_inline_cache = 0;
        bool arena_full = false;
        collect_batch(slots[cur_slot], target_batch, in_flight_sims, batch_terminal_or_cycle, batch_inline_cache, arena_full);

        if (arena_full) {
            if (unlimited_time) {
                if (in_flight >= 0) {
                    wait_gpu_slot();
                    apply_batch(slots[in_flight]);
                    in_flight = -1;
                }
                if (emit_uci) {
                    auto now_af = std::chrono::steady_clock::now();
                    int64_t ms_af = std::chrono::duration_cast<std::chrono::milliseconds>(now_af - t_start).count();
                    std::lock_guard<std::mutex> lk(graph_mtx_);
                    emit_multipv_info_locked(root_idx, total_simulations, ms_af, max_seldepth);
                }
                while (!stop_flag_.load(std::memory_order_acquire) && (limits.infinite || is_pondering())) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                stop_reason = stop_flag_.load(std::memory_order_acquire) ? "gui_stop" : "arena_full";
                break;
            }
            stop_reason = "arena_full";
            break;
        }

        if (!slots[cur_slot].items.empty() && !stop_flag_.load(std::memory_order_acquire)) {
            evaluator_.prepare_batch(slots[cur_slot].items, slots[cur_slot].prepared, slots[cur_slot].outputs);
        }

        if (in_flight >= 0) {
            wait_gpu_slot();
            const int finished_slot = in_flight;
            in_flight = -1;

            if (!slots[cur_slot].items.empty() && !stop_flag_.load(std::memory_order_acquire)) {
                in_flight = cur_slot;
                submit_gpu_slot(&slots[cur_slot]);
            }

            apply_batch(slots[finished_slot]);
        } else {
            if (!slots[cur_slot].items.empty() && !stop_flag_.load(std::memory_order_acquire)) {
                in_flight = cur_slot;
                submit_gpu_slot(&slots[cur_slot]);
            }
        }

        const bool all_non_gpu = (slots[cur_slot].items.empty() && batch_inline_cache == 0 && batch_terminal_or_cycle > 0);
        const bool completely_idle = (slots[cur_slot].items.empty() && batch_inline_cache == 0 && batch_terminal_or_cycle == 0);
        if (completely_idle) {
            ++idle_iters;
        } else {
            idle_iters = 0;
        }
        if ((batch_terminal_or_cycle >= target_batch || all_non_gpu || completely_idle) && slots[cur_slot].items.size() <= 1) {
            ++saturated_batches;
        } else if (slots[cur_slot].items.size() >= 4 || batch_inline_cache >= 4) {
            saturated_batches = 0;
        }

        if (was_pondering && !is_pondering()) {
            t_start = std::chrono::steady_clock::now();
            was_pondering = false;
            last_info_ms = 0;
        }
        const bool unlimited_now = limits.infinite || is_pondering();
        auto after_batch = std::chrono::steady_clock::now();
        int64_t cur_ms = std::chrono::duration_cast<std::chrono::milliseconds>(after_batch - t_start).count();
        bool should_stop = false;

        if (unlimited_now && (completely_idle || (all_non_gpu && saturated_batches >= 12))) {
            if (emit_uci && (cur_ms - last_info_ms >= 250)) {
                last_info_ms = cur_ms;
                std::lock_guard<std::mutex> lk(graph_mtx_);
                emit_multipv_info_locked(root_idx, total_simulations, cur_ms, max_seldepth);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        if (!unlimited_now && in_flight < 0 && idle_iters >= 6) {
            if (!reused_reset_done && tel.reused_nodes > 0 && limits.max_nodes == 0 && (cur_ms + 140 < target_ms)) {
                reused_reset_done = true;
                idle_iters = 0;
                saturated_batches = 0;
                {
                    std::lock_guard<std::mutex> lk(graph_mtx_);
                    nodes_.clear();
                    edges_.clear();
                    trans_table_.clear();
                    bool dummy_tr = false;
                    root_idx = get_or_create_node_locked(root_board, dummy_tr);
                    nodes_[root_idx].state = NODE_UNEXPANDED;
                    active_root_idx_ = root_idx;
                }
                int tc_r = 0, ic_r = 0;
                bool af_r = false;
                collect_batch(slots[0], 1, 0, tc_r, ic_r, af_r);
                if (!slots[0].items.empty()) {
                    evaluator_.prepare_batch(slots[0].items, slots[0].prepared, slots[0].outputs);
                    submit_gpu_slot(&slots[0]);
                    wait_gpu_slot();
                    apply_batch(slots[0]);
                }
                continue;
            } else {
                should_stop = true;
                stop_reason = "tree_saturated";
            }
        }

        if (!should_stop && !unlimited_now && saturated_batches >= 6 && (total_simulations >= 64 || saturated_batches >= 10)) {
            should_stop = true;
            stop_reason = "tree_saturated";
        } else if (!unlimited_now && limits.max_nodes == 0 && cfg_.multi_pv <= 1 &&
                   saturated_batches >= 3 && total_simulations >= 96 && tel.cycles_avoided >= 250) {
            std::lock_guard<std::mutex> lk(graph_mtx_);
            auto rk = rank_root_edges_locked(root_idx);
            if (!rk.empty() && std::abs(rk.front().display_q) <= 0.03f) {
                const GraphEdge& te = edges_[rk.front().edge_idx];
                const uint32_t te_cyc = std::max(te.cycle_visits, te.subtree_cycles);
                if (te.visits >= 32 && (te_cyc * 3 >= te.visits * 2 || te.bound == BOUND_SOLVED_DRAW)) {
                    should_stop = true;
                    stop_reason = "draw_cycle_saturated";
                }
            }
        }

        if (!should_stop && !unlimited_now && limits.max_nodes == 0) {
            if (cur_ms >= target_ms) {
                if (!instability_extended && limits.movetime_ms == 0 && rem_clock_ms >= 2500 && max_ms > target_ms && cur_ms < max_ms) {
                    std::lock_guard<std::mutex> lk(graph_mtx_);
                    if (check_root_instability_locked(root_idx)) {
                        instability_extended = true;
                        target_ms = std::min<int64_t>(max_ms, std::max<int64_t>(target_ms, (base_target_ms * 145) / 100));
                    }
                }
                if (cur_ms >= target_ms) {
                    should_stop = true;
                    stop_reason = "target_time";
                }
            } else if (root_legal.size() == 1 && cur_ms >= std::min<int64_t>(35, target_ms)) {
                should_stop = true;
                stop_reason = "only_legal_move";
            } else if (cfg_.multi_pv <= 1 && total_simulations >= 64) {
                std::lock_guard<std::mutex> lk(graph_mtx_);
                const GraphNode& rn = nodes_[root_idx];
                const bool root_unstable = check_root_instability_locked(root_idx);
                uint32_t v1 = 0, v2 = 0;
                float p1 = 0.0f, q1 = 0.0f;
                BoundType b1 = BOUND_NONE;
                bool proven_mate = false;
                int non_refuted_cnt = 0;
                int solved_loss_cnt = 0;
                for (uint16_t k = 0; k < rn.num_edges; ++k) {
                    const GraphEdge& e = edges_[rn.first_edge + k];
                    if (!is_refuted_or_lost(e.bound)) ++non_refuted_cnt;
                    if (e.bound == BOUND_SOLVED_LOSS) ++solved_loss_cnt;
                    if (e.bound == BOUND_SOLVED_WIN && e.mate_plies > 0 && e.mate_plies <= 5) proven_mate = true;
                    if (e.visits > v1) {
                        v2 = v1;
                        v1 = e.visits;
                        p1 = e.prior;
                        q1 = anchor_root_edge_q_locked(e, e.raw_mean_q(0.0f));
                        b1 = e.bound;
                    } else if (e.visits > v2) {
                        v2 = e.visits;
                    }
                }
                if (proven_mate && cur_ms >= std::min<int64_t>(50, target_ms)) {
                    should_stop = true;
                    stop_reason = "proven_mate";
                } else if (rn.num_edges > 0 && solved_loss_cnt == static_cast<int>(rn.num_edges) &&
                           cur_ms >= std::min<int64_t>(50, target_ms)) {
                    should_stop = true;
                    stop_reason = "all_solved_loss";
                } else if (non_refuted_cnt == 1 && v1 >= 48 && total_simulations >= 64 &&
                           (cur_ms >= 60 || target_ms < 200)) {
                    should_stop = true;
                    stop_reason = "easy_move";
                } else if (!tactical_alert && !root_unstable &&
                           cur_ms >= (target_ms * 22) / 100 && p1 >= 0.88f && v1 >= 64 &&
                           v1 >= std::max<uint32_t>(1, v2) * 8 && b1 == BOUND_NONE &&
                           q1 >= (rn.eval_q - 0.12f)) {
                    should_stop = true;
                    stop_reason = "easy_move";
                } else if (!root_unstable && b1 == BOUND_NONE && total_simulations >= 128) {
                    const bool cold_tree = (tel.reused_nodes < 256 && target_ms >= 1500);
                    const bool score_dropping = (rn.eval_q > -0.65f && q1 < rn.eval_q - 0.06f);
                    const int64_t min_smart_ms = tactical_alert
                                                 ? base_target_ms
                                                 : (cold_tree ? (target_ms * 78) / 100 : (target_ms * 55) / 100);
                    const uint32_t min_smart_v1 = cold_tree ? 220u : 80u;
                    if (!score_dropping && cur_ms >= min_smart_ms && v1 > min_smart_v1) {
                        double sims_per_ms = static_cast<double>(total_simulations) / std::max<int64_t>(1, cur_ms);
                        double rem_est = sims_per_ms * static_cast<double>(target_ms - cur_ms);
                        double req_mult = tactical_alert ? 2.20 : (cold_tree ? 2.05 : 1.75);
                        if (static_cast<double>(v1 - v2) > rem_est * req_mult) {
                            should_stop = true;
                            stop_reason = "smart_stop";
                        }
                    }
                }
            }
        }

        if (emit_uci && !should_stop && (cur_ms - last_info_ms >= 400)) {
            last_info_ms = cur_ms;
            std::lock_guard<std::mutex> lk(graph_mtx_);
            emit_multipv_info_locked(root_idx, total_simulations, cur_ms, max_seldepth);
        }

        if (should_stop) break;
    }

    if (in_flight >= 0) {
        wait_gpu_slot();
        apply_batch(slots[in_flight]);
        in_flight = -1;
    }

    if (cfg_.enable_cpu_scout && !stop_flag_.load(std::memory_order_acquire) &&
        stop_reason != "all_solved_loss" && stop_reason != "proven_mate" &&
        root_legal.size() > 1 && total_simulations >= 48) {
        auto pre_ver = std::chrono::steady_clock::now();
        int64_t used_ms = std::chrono::duration_cast<std::chrono::milliseconds>(pre_ver - t_start).count();
        int64_t rem_to_target = target_ms - used_ms;
        int64_t rem_to_max = max_ms - used_ms;
        const bool have_clock_headroom = (limits.infinite || limits.movetime_ms > 0 || rem_clock_ms >= 2500);
        int64_t ver_avail = (rem_to_target >= 40) ? rem_to_target
                          : (have_clock_headroom && rem_to_max >= 85
                             ? std::clamp<int64_t>(rem_to_max / 3, 45, 95) : 0);
        if (ver_avail >= 40) {
            verify_top_root_candidates(root_idx, root_board, root_sf_cp, ver_avail);
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    int64_t total_ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count());

    MoveDecisionLog log_entry;
    log_entry.move_number = root_board.fullmove_number();
    log_entry.stm = root_board.side_to_move();
    log_entry.fen = root_board.to_fen();
    log_entry.target_ms = target_ms;
    log_entry.max_ms = max_ms;
    log_entry.elapsed_ms = total_ms;
    log_entry.reused_nodes = tel.reused_nodes;
    log_entry.stop_reason = stop_reason;
    log_entry.root_sf_cp = root_sf_cp;

    std::vector<Move> final_pv;
    {
        std::lock_guard<std::mutex> lk(graph_mtx_);
        auto ranked = rank_root_edges_locked(root_idx);
        const GraphNode& rn = nodes_[root_idx];
        log_entry.root_w = rn.win_prob;
        log_entry.root_d = rn.draw_prob;
        log_entry.root_l = rn.loss_prob;
        log_entry.root_gpu_q = rn.eval_q;
        log_entry.root_mlh = rn.moves_left;
        log_entry.root_unc = rn.uncertainty;

        if (!ranked.empty()) {
            const RankedRootEdge& top = ranked.front();
            const GraphEdge& best_e = edges_[top.edge_idx];
            tel.best_move = best_e.move;
            tel.best_visits = best_e.visits;
            tel.score_cp = q_to_cp(top.display_q);
            tel.mate_score = top.mate_moves;
            final_pv = extract_pv_from_edge_locked(root_idx, top.edge_idx, 20);
            if (final_pv.size() >= 2) {
                tel.ponder_move = final_pv[1];
            }
            if (!limits.infinite && !stop_flag_.load(std::memory_order_acquire)) {
                last_own_score_q_[static_cast<int>(root_stm)] = top.display_q;
                has_last_own_score_[static_cast<int>(root_stm)] = true;
            }
        } else {
            tel.best_move = root_legal[0];
        }
        tel.solver_bounds = solver_bounds_count_;

        tel.depth = std::max(1, static_cast<int>(final_pv.size()));
        tel.seldepth = std::max(tel.depth, max_seldepth);
        log_entry.depth = tel.depth;
        log_entry.seldepth = tel.seldepth;

        std::vector<CandidateLogEntry> cands;
        const size_t top_n = std::min<size_t>(5, ranked.size());
        cands.reserve(top_n);
        for (size_t i = 0; i < top_n; ++i) {
            const RankedRootEdge& re = ranked[i];
            const GraphEdge& e = edges_[re.edge_idx];
            float c_mlh = (e.child_node != UINT32_MAX && e.child_node < nodes_.size())
                          ? nodes_[e.child_node].moves_left : rn.moves_left;
            CandidateLogEntry ce;
            ce.move = e.move;
            ce.prior = e.prior;
            ce.visits = e.visits;
            ce.mean_q = re.display_q;
            ce.lcb_q = re.lcb_q;
            ce.score_cp = q_to_cp(re.display_q);
            ce.child_mlh = c_mlh;
            ce.bound = e.bound;
            ce.scout_cp = e.scout_cp;
            ce.subtree_cycles = std::max(e.cycle_visits, e.subtree_cycles);
            ce.has_scout_eval = e.has_scout_eval;
            cands.push_back(ce);
        }
        log_entry.top_candidates = std::move(cands);

        if (emit_uci) {
            emit_multipv_info_locked(root_idx, total_simulations, total_ms, tel.seldepth);
        }
    }

    tel.scout_jobs = scout_pool_.jobs_completed();
    tel.scout_bounds = scout_pool_.bounds_found();
    tel.nn_cache_hits = evaluator_.cache_hits();
    tel.tb_hits = nnue_.tb_hits();
    tel.avg_gpu_ms = (tel.batches > 0)
                     ? (static_cast<double>(evaluator_.gpu_run_us()) / (1000.0 * static_cast<double>(tel.batches)))
                     : 0.0;

    log_entry.gpu_backend = evaluator_.active_backend_name();
    log_entry.scout_backend = nnue_.active_name();
    log_entry.batches = tel.batches;
    log_entry.evals = tel.gpu_evals;
    log_entry.avg_gpu_ms = tel.avg_gpu_ms;
    log_entry.nn_cache_hits = tel.nn_cache_hits;
    log_entry.tb_hits = tel.tb_hits;
    log_entry.total_sims = total_simulations;
    log_entry.collisions = tel.collisions;
    log_entry.transpositions = tel.transpositions;
    log_entry.tr_q_shares = tel.tr_q_shares;
    log_entry.cycles_avoided = tel.cycles_avoided;
    log_entry.scout_jobs = tel.scout_jobs;
    log_entry.scout_bounds = tel.scout_bounds;
    log_entry.solver_bounds = tel.solver_bounds;
    log_entry.chosen_move = tel.best_move;
    log_entry.chosen_cp = tel.score_cp;
    log_entry.chosen_mate = tel.mate_score;
    logger_.log_move(log_entry);

    if (emit_uci) {
        double avg_b = (tel.batches > 0) ? (static_cast<double>(tel.gpu_evals) / static_cast<double>(tel.batches)) : 0.0;
        std::cout << "info string [Bifrost Telemetry] gpu=" << evaluator_.active_backend_name()
                  << " scout=" << nnue_.active_name()
                  << " batches=" << tel.batches
                  << " evals=" << tel.gpu_evals
                  << " avg_batch=" << avg_b
                  << " avg_gpu_ms=" << tel.avg_gpu_ms
                  << " cache_hits=" << tel.nn_cache_hits
                  << " tbhits=" << tel.tb_hits
                  << " collisions=" << tel.collisions
                  << " reused=" << tel.reused_nodes
                  << " transpositions=" << tel.transpositions
                  << " tr_q=" << tel.tr_q_shares
                  << " cycles_avoided=" << tel.cycles_avoided
                  << " scout_jobs=" << tel.scout_jobs
                  << " scout_bounds=" << tel.scout_bounds
                  << " solver=" << tel.solver_bounds
                  << " best_visits=" << tel.best_visits
                  << " stop=" << stop_reason
                  << "\nbestmove " << tel.best_move.to_uci();
        if (!tel.ponder_move.is_none()) {
            std::cout << " ponder " << tel.ponder_move.to_uci();
        }
        std::cout << std::endl;
    }

    last_search_saturated_ = (stop_reason == "tree_saturated" || stop_reason == "draw_cycle_saturated");
    return tel;
}

} // namespace bifrost
