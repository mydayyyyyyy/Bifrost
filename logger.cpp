#include "bifrost/logger.hpp"
#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace bifrost {

namespace {

std::string timestamp_now() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S");
    return oss.str();
}

} // namespace

void DecisionLogger::configure(bool enabled, const std::string& filepath) {
    std::lock_guard<std::mutex> lk(mtx_);
    enabled_ = enabled;
    if (!filepath.empty()) filepath_ = filepath;
}

void DecisionLogger::log_game_header(const std::string& gpu_name, const std::string& scout_name) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!enabled_ || filepath_.empty()) return;
    std::ofstream ofs(filepath_, std::ios::app);
    if (!ofs.is_open()) return;
    ofs << "\n========================================================================\n"
        << "[Bifrost v0.5.7 New Game] " << timestamp_now()
        << " | GPU=" << gpu_name << " | Scout=" << scout_name << "\n"
        << "========================================================================\n";
}

void DecisionLogger::log_move(const MoveDecisionLog& e) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!enabled_ || filepath_.empty()) return;
    std::ofstream ofs(filepath_, std::ios::app);
    if (!ofs.is_open()) return;

    ofs << "\n--- Move " << e.move_number << (e.stm == WHITE ? " (White)" : " (Black)")
        << " | " << timestamp_now() << " ---\n"
        << "FEN: " << e.fen << "\n";

    if (e.book_hit) {
        ofs << "BOOK HIT: " << e.chosen_move.to_uci()
            << " (weight=" << e.book_weight << "/" << e.book_total_weight;
        if (!e.book_profile_note.empty()) {
            ofs << " | " << e.book_profile_note;
        }
        ofs << ")\n";
        return;
    }

    ofs << std::fixed << std::setprecision(3)
        << "Budget: target=" << e.target_ms << "ms max=" << e.max_ms
        << "ms elapsed=" << e.elapsed_ms << "ms | depth=" << e.depth << "/" << e.seldepth
        << " | reused_nodes=" << e.reused_nodes
        << " | stop=" << e.stop_reason << "\n"
        << "Root Raw: GPU W/D/L=(" << e.root_w << "/" << e.root_d << "/" << e.root_l
        << ") Q=" << e.root_gpu_q << " MLH=" << std::setprecision(1) << e.root_mlh
        << " UNC=" << std::setprecision(3) << e.root_unc
        << " | SF_NNUE_root=" << e.root_sf_cp << "cp\n";

    ofs << "Top Candidates:\n";
    for (const auto& c : e.top_candidates) {
        ofs << "  " << std::left << std::setw(6) << c.move.to_uci()
            << " prior=" << std::fixed << std::setprecision(3) << c.prior
            << " visits=" << std::setw(5) << c.visits
            << " Q=" << std::setw(7) << std::setprecision(4) << c.mean_q
            << " LCB=" << std::setw(7) << std::setprecision(4) << c.lcb_q
            << " cp=" << std::setw(6) << c.score_cp
            << " mlh=" << std::setw(5) << std::setprecision(1) << c.child_mlh
            << " bound=" << std::setw(11) << bound_to_str(c.bound);
        if (c.has_scout_eval || c.bound != BOUND_NONE) {
            ofs << " scout_cp=" << c.scout_cp;
        }
        if (c.subtree_cycles > 0) {
            ofs << " cyc=" << c.subtree_cycles;
        }
        ofs << "\n";
    }

    double avg_b = (e.batches > 0) ? (static_cast<double>(e.evals) / static_cast<double>(e.batches)) : 0.0;
    uint64_t nps = (e.total_sims * 1000ULL) / static_cast<uint64_t>(std::max<int64_t>(1, e.elapsed_ms));
    ofs << "Telemetry: batches=" << e.batches << " evals=" << e.evals
        << " avg_batch=" << std::setprecision(2) << avg_b
        << " avg_gpu_ms=" << std::setprecision(2) << e.avg_gpu_ms
        << " cache_hits=" << e.nn_cache_hits << " tbhits=" << e.tb_hits
        << " sims=" << e.total_sims << " nps=" << nps
        << " coll=" << e.collisions << " transp=" << e.transpositions
        << " tr_q=" << e.tr_q_shares
        << " cycles=" << e.cycles_avoided
        << " scout_jobs=" << e.scout_jobs << " scout_bounds=" << e.scout_bounds
        << " solver=" << e.solver_bounds << "\n"
        << "Chosen: " << e.chosen_move.to_uci();
    if (e.chosen_mate != 0) ofs << " (mate " << e.chosen_mate << ")\n";
    else ofs << " (" << e.chosen_cp << " cp)\n";
}

} // namespace bifrost
