#include "bifrost/sf_nnue_bridge.hpp"
#include "bifrost/evaluator.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <mutex>

#ifdef BIFROST_USE_SF_NNUE
#include "attacks.h"
#include "bitboard.h"
#include "evaluate.h"
#include "position.h"
#include "tt.h"
#include "uci.h"
#include "syzygy/tbprobe.h"
#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#endif

namespace bifrost {

#ifdef BIFROST_USE_SF_NNUE
namespace {
std::once_flag g_sf_core_once;
void ensure_sf_core_initialized() {
    std::call_once(g_sf_core_once, []() {
        Stockfish::Attacks::init();
        Stockfish::Position::init();
    });
}
} // namespace
#endif

struct SfNnueBridge::Impl {
    mutable std::mutex load_mtx;
    std::atomic<bool> loaded{false};
    std::string name = "PeSTO-Fallback";
    mutable std::atomic<uint64_t> tb_hits{0};
    std::atomic<int> tb_max_pieces{0};

#ifdef BIFROST_USE_SF_NNUE
    std::unique_ptr<Stockfish::Eval::NNUE::Network> network;
    std::atomic<uint64_t> net_version{0};
#endif
};

SfNnueBridge::SfNnueBridge() : impl_(std::make_unique<Impl>()) {}

SfNnueBridge::~SfNnueBridge() = default;

bool SfNnueBridge::is_loaded() const {
    return impl_->loaded.load(std::memory_order_acquire);
}

std::string SfNnueBridge::active_name() const {
    std::lock_guard<std::mutex> lk(impl_->load_mtx);
    return impl_->name;
}

uint64_t SfNnueBridge::tb_hits() const {
    return impl_->tb_hits.load(std::memory_order_relaxed);
}

void SfNnueBridge::reset_tb_hits() const {
    impl_->tb_hits.store(0, std::memory_order_relaxed);
}

int SfNnueBridge::syzygy_max_pieces() const {
    return impl_->tb_max_pieces.load(std::memory_order_acquire);
}

bool SfNnueBridge::init_syzygy(const std::string& syzygy_path, std::string& status_msg) {
    std::lock_guard<std::mutex> lk(impl_->load_mtx);
#ifdef BIFROST_USE_SF_NNUE
    ensure_sf_core_initialized();
    Stockfish::Tablebases::init(syzygy_path);
    int max_c = Stockfish::Tablebases::MaxCardinality;
    impl_->tb_max_pieces.store(max_c, std::memory_order_release);
    if (max_c > 0) {
        status_msg = "Loaded Syzygy tablebases from '" + syzygy_path +
                     "' (max pieces = " + std::to_string(max_c) + ").";
        return true;
    }
    if (syzygy_path.empty()) {
        status_msg = "Syzygy tablebases disabled (empty SyzygyPath).";
    } else {
        status_msg = "No Syzygy tablebase files found in '" + syzygy_path + "'.";
    }
    return false;
#else
    (void)syzygy_path;
    impl_->tb_max_pieces.store(0, std::memory_order_release);
    status_msg = "Binary compiled without USE_SF_NNUE=ON; Syzygy disabled.";
    return false;
#endif
}

bool SfNnueBridge::probe_syzygy_wdl(const Board& b, int& out_wdl) const {
#ifdef BIFROST_USE_SF_NNUE
    const int max_c = impl_->tb_max_pieces.load(std::memory_order_acquire);
    if (max_c <= 0 || b.castling_rights() != NO_CASTLING) return false;
    if (std::popcount(b.occupancy()) > max_c) return false;

    thread_local Stockfish::Position tl_pos;
    thread_local Stockfish::StateInfo tl_st;
    tl_st = Stockfish::StateInfo{};
    if (tl_pos.set(b.to_fen(), false, &tl_st)) return false;

    Stockfish::Tablebases::ProbeState result = Stockfish::Tablebases::FAIL;
    auto wdl = Stockfish::Tablebases::probe_wdl(tl_pos, &result);
    if (result == Stockfish::Tablebases::FAIL) return false;

    impl_->tb_hits.fetch_add(1, std::memory_order_relaxed);
    out_wdl = static_cast<int>(wdl);
    return true;
#else
    (void)b;
    (void)out_wdl;
    return false;
#endif
}

bool SfNnueBridge::probe_syzygy_root(const Board& b, bool use_rule50,
                                     std::vector<SyzygyRootChoice>& out_choices) const {
    out_choices.clear();
#ifdef BIFROST_USE_SF_NNUE
    const int max_c = impl_->tb_max_pieces.load(std::memory_order_acquire);
    if (max_c <= 0 || b.castling_rights() != NO_CASTLING) return false;
    if (std::popcount(b.occupancy()) > max_c) return false;

    MoveList legals;
    b.generate_legal_moves(legals);
    if (legals.empty()) return false;

    thread_local Stockfish::Position tl_pos;
    thread_local Stockfish::StateInfo tl_st;

    out_choices.reserve(static_cast<size_t>(legals.size()));
    for (int i = 0; i < legals.size(); ++i) {
        Move m = legals[i];
        Board child = b;
        if (!child.make_move(m)) continue;

        MoveList child_legals;
        child.generate_legal_moves(child_legals);
        SyzygyRootChoice ch;
        ch.move = m;

        if (child_legals.empty()) {
            if (child.in_check()) {
                ch.wdl = 2;
                ch.dtz = 1;
                ch.rank = 29000;
            } else {
                ch.wdl = 0;
                ch.dtz = 0;
                ch.rank = 0;
            }
            out_choices.push_back(ch);
            continue;
        }

        if ((use_rule50 && child.halfmove_clock() >= 100) || child.is_insufficient_material()) {
            ch.wdl = 0;
            ch.dtz = 0;
            ch.rank = 0;
            out_choices.push_back(ch);
            continue;
        }

        tl_st = Stockfish::StateInfo{};
        if (tl_pos.set(child.to_fen(), false, &tl_st)) return false;

        Stockfish::Tablebases::ProbeState wdl_state = Stockfish::Tablebases::FAIL;
        auto child_wdl = Stockfish::Tablebases::probe_wdl(tl_pos, &wdl_state);
        if (wdl_state == Stockfish::Tablebases::FAIL) {
            out_choices.clear();
            return false;
        }
        impl_->tb_hits.fetch_add(1, std::memory_order_relaxed);

        int my_wdl = -static_cast<int>(child_wdl);
        int plies = 1;

        if (my_wdl != 0) {
            Stockfish::Tablebases::ProbeState dtz_state = Stockfish::Tablebases::FAIL;
            int child_dtz = Stockfish::Tablebases::probe_dtz(tl_pos, &dtz_state);
            if (dtz_state != Stockfish::Tablebases::FAIL) {
                impl_->tb_hits.fetch_add(1, std::memory_order_relaxed);
                plies = std::max(1, std::abs(child_dtz));
            }
        } else {
            plies = 0;
        }

        const bool zeroing = (child.halfmove_clock() == 0);
        if (!use_rule50) {
            if (my_wdl > 0) my_wdl = 2;
            else if (my_wdl < 0) my_wdl = -2;
        } else {
            if (my_wdl == 2 && !zeroing && (static_cast<int>(child.halfmove_clock()) + plies > 100)) {
                my_wdl = 1; // cursed win if we don't zero in time
            } else if (my_wdl == -2 && !zeroing && (static_cast<int>(child.halfmove_clock()) + plies > 100)) {
                my_wdl = -1; // blessed loss
            }
        }

        ch.wdl = my_wdl;
        ch.dtz = plies;
        if (my_wdl == 2) {
            // Prefer zeroing winning moves and shortest DTZ
            ch.rank = (zeroing ? 22000 : 20000) - std::min(plies, 1500);
        } else if (my_wdl == 1) {
            ch.rank = 6000 - std::min(plies, 1500);
        } else if (my_wdl == 0) {
            ch.rank = 0;
        } else if (my_wdl == -1) {
            ch.rank = -6000 + std::min(plies, 1500);
        } else {
            // Prolong resistance when losing
            ch.rank = -20000 + std::min(plies, 1500);
        }
        out_choices.push_back(ch);
    }

    if (out_choices.empty()) return false;
    std::stable_sort(out_choices.begin(), out_choices.end(),
                     [](const SyzygyRootChoice& a, const SyzygyRootChoice& b) {
                         return a.rank > b.rank;
                     });
    return true;
#else
    (void)b;
    (void)use_rule50;
    return false;
#endif
}

bool SfNnueBridge::load_network(const std::string& nnue_path, std::string& status_msg) {
    std::lock_guard<std::mutex> lk(impl_->load_mtx);
    if (nnue_path.empty()) {
        impl_->loaded.store(false, std::memory_order_release);
        impl_->name = "PeSTO-Fallback";
        status_msg = "No NNUE file specified; CPU Scout using PeSTO fallback.";
        return false;
    }

#ifdef BIFROST_USE_SF_NNUE
    try {
        ensure_sf_core_initialized();

        std::filesystem::path p(nnue_path);
        if (!std::filesystem::exists(p)) {
            impl_->loaded.store(false, std::memory_order_release);
            impl_->name = "PeSTO-Fallback";
            status_msg = "NNUE file not found: " + nnue_path;
            return false;
        }

        auto net = std::make_unique<Stockfish::Eval::NNUE::Network>();
        Stockfish::Eval::NNUE::EvalFile ef{};
        net->load_external(p.parent_path(), p.filename(), ef);
        if (!ef.current.has_value()) {
            impl_->loaded.store(false, std::memory_order_release);
            impl_->name = "PeSTO-Fallback";
            status_msg = "Stockfish NNUE architecture/hash mismatch for: " + nnue_path;
            return false;
        }

        impl_->network = std::move(net);
        impl_->net_version.fetch_add(1, std::memory_order_acq_rel);
        impl_->loaded.store(true, std::memory_order_release);
        impl_->name = "Stockfish-NNUE(" + p.filename().string() + ",AVX2)";
        status_msg = "Loaded official Stockfish NNUE '" + nnue_path + "' (AVX2/SSSE3) for CPU Scout.";
        return true;
    } catch (const std::exception& e) {
        impl_->loaded.store(false, std::memory_order_release);
        impl_->name = "PeSTO-Fallback";
        status_msg = std::string("Stockfish NNUE load error: ") + e.what();
        return false;
    }
#else
    impl_->loaded.store(false, std::memory_order_release);
    impl_->name = "PeSTO-Fallback";
    status_msg = "Binary compiled without USE_SF_NNUE=ON; CPU Scout using PeSTO fallback.";
    return false;
#endif
}

int SfNnueBridge::evaluate_cp(const Board& b) const {
#ifdef BIFROST_USE_SF_NNUE
    if (impl_->loaded.load(std::memory_order_acquire) && impl_->network) {
        constexpr size_t EVAL_CACHE_SIZE = 1u << 16;
        struct EvalCacheEntry {
            uint64_t key = 0;
            int16_t cp = 0;
        };
        struct ThreadEvalState {
            uint64_t version = 0;
            std::unique_ptr<Stockfish::Eval::NNUE::AccumulatorCaches> caches;
            Stockfish::Eval::NNUE::AccumulatorStack accumulators;
            Stockfish::Position pos;
            Stockfish::StateInfo st{};
            std::vector<EvalCacheEntry> eval_cache;
        };

        thread_local ThreadEvalState tls;
        uint64_t cur_ver = impl_->net_version.load(std::memory_order_acquire);
        if (!tls.caches || tls.version != cur_ver) {
            tls.caches = std::make_unique<Stockfish::Eval::NNUE::AccumulatorCaches>(*impl_->network);
            tls.eval_cache.assign(EVAL_CACHE_SIZE, EvalCacheEntry{});
            tls.version = cur_ver;
        }

        const uint64_t h = b.hash();
        EvalCacheEntry& ce = tls.eval_cache[h & (EVAL_CACHE_SIZE - 1)];
        if (ce.key == h && h != 0ULL) {
            return static_cast<int>(ce.cp);
        }

        tls.st = Stockfish::StateInfo{};
        auto err = tls.pos.set(b.to_fen(), false, &tls.st);
        if (!err) {
            tls.accumulators.reset();
            Stockfish::Value v = 0;
            if (!tls.pos.checkers()) {
                v = Stockfish::Eval::evaluate(*impl_->network, tls.pos, tls.accumulators, *tls.caches, 0);
            } else {
                auto [psqt, positional] = impl_->network->evaluate(tls.pos, tls.accumulators, *tls.caches);
                int64_t raw = static_cast<int64_t>(psqt) + static_cast<int64_t>(positional);
                int sf_mat = 534 * tls.pos.count<Stockfish::PAWN>() + tls.pos.non_pawn_material();
                v = static_cast<Stockfish::Value>((raw * static_cast<int64_t>(91000 + sf_mat)) / 91000LL);
            }
            int cp = std::clamp(Stockfish::UCIEngine::to_cp(v, tls.pos), -20000, 20000);
            ce.key = h;
            ce.cp = static_cast<int16_t>(cp);
            return cp;
        }
    }
#endif
    return evaluate_pesto_cp(b);
}

} // namespace bifrost

#ifdef BIFROST_USE_SF_NNUE
// Minimal link stubs for Stockfish symbols referenced by position.cpp / evaluate.cpp / nnue_misc.cpp
namespace Stockfish {
TTEntry* TranspositionTable::first_entry(const Key) const { return nullptr; }
std::string UCIEngine::square(Square s) {
    return std::string{static_cast<char>('a' + file_of(s)), static_cast<char>('1' + rank_of(s))};
}
int UCIEngine::to_cp(Value v, const Position& pos) {
    int material = pos.count<PAWN>() + 3 * pos.count<KNIGHT>() + 3 * pos.count<BISHOP>()
                 + 5 * pos.count<ROOK>() + 9 * pos.count<QUEEN>();
    double m = std::clamp(material, 17, 78) / 58.0;
    constexpr double as[4] = {-72.32565836, 185.93832038, -144.58862193, 416.44950446};
    double a = (((as[0] * m + as[1]) * m + as[2]) * m) + as[3];
    return static_cast<int>(std::llround((100.0 * static_cast<double>(v)) / a));
}
} // namespace Stockfish
#endif
