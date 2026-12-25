#include "bifrost/evaluator.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>

#ifdef BIFROST_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#ifdef BIFROST_USE_DIRECTML
#include <dml_provider_factory.h>
#endif
#endif

namespace bifrost {

namespace {

constexpr int kMgValue[6] = {82, 337, 365, 477, 1025, 0};
constexpr int kEgValue[6] = {94, 281, 297, 512,  936, 0};
constexpr int kPhaseWeight[6] = {0, 1, 1, 2, 4, 0};

constexpr int kMgTable[6][64] = {
    { // PAWN
          0,   0,   0,   0,   0,   0,   0,   0,
         98, 134,  61,  95,  68, 126,  34, -11,
         -6,   7,  26,  31,  65,  56,  25, -20,
        -14,  13,   6,  21,  23,  12,  17, -23,
        -27,  -2,  -5,  12,  17,   6,  10, -25,
        -26,  -4,  -4, -10,   3,   3,  33, -12,
        -35,  -1, -20, -23, -15,  24,  38, -22,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    { // KNIGHT
        -167, -89, -34, -49,  61, -97, -15, -107,
         -73, -41,  72,  36,  23,  62,   7,  -17,
         -47,  60,  37,  65,  84, 129,  73,   44,
          -9,  17,  19,  53,  37,  69,  18,   22,
         -13,   4,  16,  13,  28,  19,  21,   -8,
         -23,  -9,  12,  10,  19,  17,  25,  -16,
         -29, -53, -12,  -3,  -1,  18, -14,  -19,
        -105, -21, -58, -33, -17, -28, -19,  -23
    },
    { // BISHOP
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21
    },
    { // ROOK
         32,  42,  32,  51,  63,   9,  31,  43,
         27,  32,  58,  62,  80,  67,  26,  44,
         -5,  19,  26,  36,  17,  45,  61,  16,
        -24, -11,   7,  26,  24,  35,  -8, -20,
        -36, -26, -12,  -1,   9,  -7,   6, -23,
        -45, -25, -16, -17,   3,   0,  -5, -33,
        -44, -16, -20,  -9,  -1,  11,  -6, -71,
        -19, -13,   1,  17,  16,   7, -37, -26
    },
    { // QUEEN
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50
    },
    { // KING
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14
    }
};

constexpr int kEgTable[6][64] = {
    { // PAWN
          0,   0,   0,   0,   0,   0,   0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    { // KNIGHT
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64
    },
    { // BISHOP
        -14, -21, -11,  -8,  -7,  -9, -17, -24,
         -8,  -4,   7, -12,  -3, -13,  -4, -14,
          2,  -8,   0,  -1,  -2,   6,   0,   4,
         -3,   9,  12,   9,  14,  10,   3,   2,
         -6,   3,  13,  19,   7,  10,  -3,  -9,
        -12,  -3,   8,  10,  13,   3,  -7, -15,
        -14, -18,  -7,  -1,   4,  -9, -15, -27,
        -23,  -9, -23,  -5,  -9, -16,  -5, -17
    },
    { // ROOK
         13,  10,  18,  15,  12,  12,   8,   5,
         11,  13,  13,  11,  -3,   3,   8,   3,
          7,   7,   7,   5,   4,  -3,  -5,  -3,
          4,   3,  13,   1,   2,   1,  -1,   2,
          3,   5,   8,   4,  -5,  -6,  -8, -11,
         -4,   0,  -5,  -1,  -7, -12,  -8, -16,
         -6,  -6,   0,   2,  -9,  -9, -11,  -3,
         -9,   2,   3,  -1,  -5, -13,   4, -20
    },
    { // QUEEN
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41
    },
    { // KING
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43
    }
};

[[maybe_unused]] uint16_t float32_to_float16(float value) {
    uint32_t f32 = 0;
    std::memcpy(&f32, &value, sizeof(uint32_t));
    uint32_t sign = (f32 >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((f32 >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f32 & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

[[maybe_unused]] float float16_to_float32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f32 = 0;
    if (exp == 0) {
        if (mant == 0) {
            f32 = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f32 = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(float));
    return out;
}

float compute_normalized_entropy(const std::vector<std::pair<Move, float>>& priors) {
    if (priors.size() <= 1) return 0.0f;
    float ent = 0.0f;
    for (const auto& kv : priors) {
        if (kv.second > 1e-7f) ent -= kv.second * std::log(kv.second);
    }
    float max_ent = std::log(static_cast<float>(priors.size()));
    return (max_ent > 1e-6f) ? std::clamp(ent / max_ent, 0.0f, 1.0f) : 0.0f;
}

void evaluate_fallback_item(const EvalBatchItem& item, EvalOutput& out) {
    const Board& b = item.history.back();
    int cp = evaluate_pesto_cp(b);
    out.q_value = cp_to_q(cp);
    out.draw_prob = std::clamp(0.45f * (1.0f - std::abs(out.q_value)), 0.05f, 0.50f);
    out.win_prob  = std::clamp(0.5f * (1.0f - out.draw_prob + out.q_value), 0.0f, 1.0f);
    out.loss_prob = std::clamp(1.0f - out.win_prob - out.draw_prob, 0.0f, 1.0f);
    out.moves_left = 35.0f;
    out.has_native_unc = false;

    const int n = item.legal_moves.size();
    out.move_priors.clear();
    if (n == 0) {
        out.uncertainty = 0.0f;
        return;
    }

    out.move_priors.reserve(static_cast<size_t>(n));
    constexpr int piece_val[7] = {100, 320, 330, 500, 950, 10000, 0};

    float max_logit = -1e9f;
    std::vector<float> logits(static_cast<size_t>(n), 0.0f);

    for (int i = 0; i < n; ++i) {
        Move m = item.legal_moves[i];
        float sc = 0.0f;
        if (m.is_capture()) {
            PieceType vic = m.is_ep() ? PAWN : b.piece_type_at(m.to());
            PieceType att = b.piece_type_at(m.from());
            sc += 1.4f + 0.0025f * static_cast<float>(piece_val[vic] - piece_val[att] / 4);
        }
        if (m.is_promotion()) {
            sc += (m.promo_piece() == QUEEN) ? 2.2f : 0.8f;
        }
        if (m.is_castle()) sc += 0.55f;

        int tf = sq_file(m.to()), tr = sq_rank(m.to());
        float center = 3.5f - 0.5f * (std::abs(tf - 3.5f) + std::abs(tr - 3.5f));
        sc += 0.12f * center;

        logits[static_cast<size_t>(i)] = sc;
        if (sc > max_logit) max_logit = sc;
    }

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float p = std::exp(logits[static_cast<size_t>(i)] - max_logit);
        out.move_priors.emplace_back(item.legal_moves[i], p);
        sum += p;
    }
    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(n));
    for (auto& kv : out.move_priors) kv.second *= inv_sum;
    out.uncertainty = compute_normalized_entropy(out.move_priors);
}

#if defined(_WIN32) && defined(BIFROST_USE_ONNXRUNTIME)
std::wstring utf8_to_wstring(const std::string& str) {
    std::wstring out;
    out.reserve(str.size());
    size_t i = 0;
    while (i < str.size()) {
        uint32_t cp = 0;
        unsigned char c = static_cast<unsigned char>(str[i]);
        if (c < 0x80) { cp = c; ++i; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < str.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(str[i + 1]) & 0x3F);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < str.size()) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(str[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(str[i + 2]) & 0x3F);
            i += 3;
        } else {
            cp = c;
            ++i;
        }
        out.push_back(static_cast<wchar_t>(cp));
    }
    return out;
}
#endif

} // namespace

int evaluate_pesto_cp(const Board& b) {
    int mg[2] = {0, 0};
    int eg[2] = {0, 0};
    int phase = 0;

    for (int c = 0; c < 2; ++c) {
        Color col = static_cast<Color>(c);
        for (int pt = 0; pt < 6; ++pt) {
            Bitboard bb = b.pieces(col, static_cast<PieceType>(pt));
            while (bb) {
                int sq = std::countr_zero(bb);
                bb &= bb - 1;
                int tbl_sq = (col == WHITE) ? flip_sq(sq) : sq;
                mg[c] += kMgValue[pt] + kMgTable[pt][tbl_sq];
                eg[c] += kEgValue[pt] + kEgTable[pt][tbl_sq];
                phase += kPhaseWeight[pt];
            }
        }
    }

    if (phase > 24) phase = 24;
    const int us = b.side_to_move();
    const int them = us ^ 1;
    int mg_score = mg[us] - mg[them];
    int eg_score = eg[us] - eg[them];
    return (mg_score * phase + eg_score * (24 - phase)) / 24;
}

// Calibrated LCZero/Ceres WDL <-> Centipawn curve
int q_to_cp(float q) {
    float c = std::clamp(q, -0.995f, 0.995f);
    double cp = 111.714640912 * std::tan(1.5620688421 * static_cast<double>(c));
    return static_cast<int>(std::round(std::clamp(cp, -2500.0, 2500.0)));
}

float cp_to_q(int cp) {
    double q = std::atan(static_cast<double>(cp) / 111.714640912) / 1.5620688421;
    return static_cast<float>(std::clamp(q, -0.995, 0.995));
}

enum class OnnxModelFormat {
    NONE,
    CERES_TPG_64x137,
    LC0_112x8x8
};

namespace {

struct NnCacheEntry {
    uint64_t key = 0;
    uint32_t stamp = 0;
    bool occupied = false;
    EvalOutput output;
};

struct NnCacheBucket {
    NnCacheEntry slots[2];
};

uint64_t compute_nn_cache_key(const std::vector<Board>& history) {
    if (history.empty()) return 0ULL;
    const Board& cur = history.back();
    // Transposition-friendly key: board Zobrist + repetition flag + rule50 tail bucket (>= 60 plies)
    uint64_t k = cur.hash();
    bool rep = false;
    int max_back = cur.halfmove_clock();
    int steps = 0;
    for (int j = static_cast<int>(history.size()) - 3; j >= 0 && steps + 2 <= max_back; j -= 2) {
        steps += 2;
        if (history[static_cast<size_t>(j)].hash() == cur.hash()) {
            rep = true;
            break;
        }
    }
    if (rep) k ^= 0xD1B54A32D192ED03ULL;
    uint64_t r50_bucket = (cur.halfmove_clock() < 60)
                          ? 0ULL
                          : static_cast<uint64_t>((cur.halfmove_clock() - 52) / 8);
    k ^= r50_bucket * 0xBF58476D1CE4E5B9ULL;
    return (k == 0ULL) ? 1ULL : k;
}

size_t round_down_pow2(size_t n) {
    if (n < 1024) return 0;
    size_t p = 1024;
    while ((p << 1) <= n) p <<= 1;
    return p;
}

} // namespace

struct Evaluator::Impl {
    mutable std::mutex mtx;
    mutable std::mutex cfg_mtx;
    std::string backend_name = "Fallback-PeSTO-CPU";
    Lc0InputMode lc0_mode = Lc0InputMode::CANONICAL_V2;
    bool king_captures_rook_policy = false;
    float policy_temp = 1.15f;

    mutable std::mutex cache_mtx;
    std::vector<NnCacheBucket> nn_cache;
    size_t nn_cache_mask = 0;
    uint32_t cache_clock = 1;
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
    std::atomic<uint64_t> gpu_us{0};

    bool probe_cache_copy(uint64_t k, size_t n_legals, EvalOutput& out) {
        std::lock_guard<std::mutex> clk(cache_mtx);
        if (nn_cache.empty() || k == 0ULL) return false;
        NnCacheBucket& b = nn_cache[k & nn_cache_mask];
        for (int s = 0; s < 2; ++s) {
            NnCacheEntry& ce = b.slots[s];
            if (ce.occupied && ce.key == k && ce.output.move_priors.size() == n_legals) {
                ce.stamp = ++cache_clock;
                out = ce.output;
                return true;
            }
        }
        return false;
    }

    void store_cache_locked(uint64_t k, const EvalOutput& out) {
        std::lock_guard<std::mutex> clk(cache_mtx);
        if (nn_cache.empty() || k == 0ULL) return;
        NnCacheBucket& b = nn_cache[k & nn_cache_mask];
        int victim = 0;
        if (b.slots[0].occupied && b.slots[0].key == k) {
            victim = 0;
        } else if (b.slots[1].occupied && b.slots[1].key == k) {
            victim = 1;
        } else if (!b.slots[0].occupied) {
            victim = 0;
        } else if (!b.slots[1].occupied) {
            victim = 1;
        } else {
            victim = (b.slots[1].stamp < b.slots[0].stamp) ? 1 : 0;
        }
        b.slots[victim].key = k;
        b.slots[victim].stamp = ++cache_clock;
        b.slots[victim].occupied = true;
        b.slots[victim].output = out;
    }

#ifdef BIFROST_USE_ONNXRUNTIME
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "Bifrost"};
    std::unique_ptr<Ort::Session> session;
    OnnxModelFormat format = OnnxModelFormat::NONE;
    std::string input_name;
    std::vector<std::string> requested_outputs;
    int policy_out_idx = -1;
    int value_out_idx  = -1;
    bool value_is_wdl  = true;
    int mlh_out_idx    = -1;
    int unc_out_idx    = -1;
    bool input_is_fp16 = false;
    int64_t fixed_batch_dim = -1;
    std::vector<float> fp32_scratch;
    std::vector<Ort::Float16_t> fp16_scratch;
#endif

    void resize_cache_locked(size_t max_entries) {
        std::lock_guard<std::mutex> clk(cache_mtx);
        size_t total_slots = round_down_pow2(max_entries);
        nn_cache.clear();
        cache_clock = 1;
        if (total_slots >= 2048) {
            size_t num_buckets = total_slots / 2;
            nn_cache.resize(num_buckets);
            nn_cache_mask = num_buckets - 1;
        } else {
            nn_cache_mask = 0;
        }
    }

    void clear_cache_locked() {
        std::lock_guard<std::mutex> clk(cache_mtx);
        cache_clock = 1;
        for (auto& b : nn_cache) {
            for (int s = 0; s < 2; ++s) {
                b.slots[s].occupied = false;
                b.slots[s].key = 0;
                b.slots[s].stamp = 0;
                b.slots[s].output.move_priors.clear();
            }
        }
    }
};

Evaluator::Evaluator() : impl_(std::make_unique<Impl>()) {
    init_policy_tables();
    impl_->resize_cache_locked(262144);
}

Evaluator::~Evaluator() = default;

void Evaluator::set_lc0_input_mode(Lc0InputMode mode) {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    std::lock_guard<std::mutex> clk(impl_->cfg_mtx);
    if (impl_->lc0_mode != mode) {
        impl_->lc0_mode = mode;
        impl_->clear_cache_locked();
    }
}

void Evaluator::set_policy_temperature(float temp) {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    std::lock_guard<std::mutex> clk(impl_->cfg_mtx);
    float clamped = std::clamp(temp, 0.50f, 2.50f);
    if (std::abs(impl_->policy_temp - clamped) > 1e-4f) {
        impl_->policy_temp = clamped;
        impl_->clear_cache_locked();
    }
}

void Evaluator::set_cache_capacity(size_t max_entries) {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->resize_cache_locked(max_entries);
}

void Evaluator::clear_cache() {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->clear_cache_locked();
}

uint64_t Evaluator::cache_hits() const {
    return impl_->hits.load(std::memory_order_relaxed);
}

uint64_t Evaluator::cache_misses() const {
    return impl_->misses.load(std::memory_order_relaxed);
}

uint64_t Evaluator::gpu_run_us() const {
    return impl_->gpu_us.load(std::memory_order_relaxed);
}

void Evaluator::reset_cache_stats() {
    impl_->hits.store(0, std::memory_order_relaxed);
    impl_->misses.store(0, std::memory_order_relaxed);
    impl_->gpu_us.store(0, std::memory_order_relaxed);
}

bool Evaluator::try_probe_cache(const std::vector<Board>& history, size_t num_legal_moves, EvalOutput& out) {
    uint64_t k = compute_nn_cache_key(history);
    if (k == 0ULL) return false;
    if (impl_->probe_cache_copy(k, num_legal_moves, out)) {
        impl_->hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

std::string Evaluator::active_backend_name() const {
    std::lock_guard<std::mutex> clk(impl_->cfg_mtx);
    return impl_->backend_name;
}

bool Evaluator::load_weights(const std::string& weights_path, const std::string& backend, std::string& status_msg) {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    std::lock_guard<std::mutex> clk(impl_->cfg_mtx);
    impl_->clear_cache_locked();

    if (weights_path.empty() || weights_path == "<empty>" || weights_path == "None") {
#ifdef BIFROST_USE_ONNXRUNTIME
        impl_->session.reset();
        impl_->format = OnnxModelFormat::NONE;
#endif
        impl_->backend_name = "Fallback-PeSTO-CPU";
        status_msg = "Using built-in PeSTO fallback evaluator (no WeightsFile set).";
        return true;
    }

#ifdef BIFROST_USE_ONNXRUNTIME
    GraphOptimizationLevel opt_levels[3] = {
        GraphOptimizationLevel::ORT_ENABLE_ALL,
        GraphOptimizationLevel::ORT_ENABLE_BASIC,
        GraphOptimizationLevel::ORT_DISABLE_ALL
    };
    const char* opt_names[3] = {"OPT_ALL", "OPT_BASIC", "OPT_OFF"};

    std::string last_err;
    for (int lv = 0; lv < 3; ++lv) {
        try {
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(2);
            opts.SetInterOpNumThreads(1);
            opts.SetGraphOptimizationLevel(opt_levels[lv]);

            std::string chosen_ep = "ONNX-CPU";
            bool want_dml  = (backend == "Auto" || backend == "DirectML");
            bool want_cuda = (backend == "Auto" || backend == "CUDA");
            (void)want_dml;
            (void)want_cuda;

#ifdef BIFROST_USE_DIRECTML
            if (want_dml) {
                opts.DisableMemPattern();
                opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
                Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(opts, 0));
                chosen_ep = "ONNX-DirectML-GPU";
            }
#endif
#ifdef BIFROST_USE_CUDA
            if (chosen_ep == "ONNX-CPU" && want_cuda) {
                OrtCUDAProviderOptions cuda_opts{};
                opts.AppendExecutionProvider_CUDA(cuda_opts);
                chosen_ep = "ONNX-CUDA-GPU";
            }
#endif

#ifdef _WIN32
            std::wstring wpath = utf8_to_wstring(weights_path);
            auto sess = std::make_unique<Ort::Session>(impl_->env, wpath.c_str(), opts);
#else
            auto sess = std::make_unique<Ort::Session>(impl_->env, weights_path.c_str(), opts);
#endif

            Ort::AllocatorWithDefaultOptions alloc;
            auto in_name = sess->GetInputNameAllocated(0, alloc);
            impl_->input_name = in_name.get();

            auto in_info = sess->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
            impl_->input_is_fp16 = (in_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
            auto in_shape = in_info.GetShape();
            impl_->fixed_batch_dim = (!in_shape.empty() && in_shape[0] > 0) ? in_shape[0] : -1;

            if (in_shape.size() == 3 && in_shape[1] == 64 && in_shape[2] == 137) {
                impl_->format = OnnxModelFormat::CERES_TPG_64x137;
            } else if (in_shape.size() == 4 && in_shape[1] == 112 && in_shape[2] == 8 && in_shape[3] == 8) {
                impl_->format = OnnxModelFormat::LC0_112x8x8;
            } else {
                status_msg = "Unsupported ONNX input shape (expected [-1,112,8,8] LC0 or [-1,64,137] Ceres).";
                return false;
            }

            std::string pol_name, val_name, mlh_name, unc_name;
            bool val_is_wdl = false;

            size_t n_out = sess->GetOutputCount();
            for (size_t i = 0; i < n_out; ++i) {
                auto oname = sess->GetOutputNameAllocated(i, alloc);
                std::string s = oname.get();
                auto oshape = sess->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();

                if (s == "policy" || s == "/output/policy" ||
                    (pol_name.empty() && s.find("policy") != std::string::npos &&
                     s.find("uncertainty") == std::string::npos && s.find("optimistic") == std::string::npos)) {
                    pol_name = s;
                } else if (s == "value" || s == "/output/wdl" || s.find("wdl") != std::string::npos) {
                    if (val_name.empty() || s == "value" || s == "/output/wdl") {
                        val_name = s;
                        val_is_wdl = (!oshape.empty() && oshape.back() == 3);
                    }
                } else if (s == "mlh" || s == "/output/mlh" || (mlh_name.empty() && s.find("mlh") != std::string::npos)) {
                    mlh_name = s;
                } else if (s == "unc") {
                    unc_name = s;
                }
            }

            if (pol_name.empty() || val_name.empty()) {
                status_msg = "ONNX model missing required 'policy' or 'value'/'wdl' output heads.";
                return false;
            }

            impl_->requested_outputs.clear();
            impl_->policy_out_idx = static_cast<int>(impl_->requested_outputs.size());
            impl_->requested_outputs.push_back(pol_name);

            impl_->value_out_idx = static_cast<int>(impl_->requested_outputs.size());
            impl_->requested_outputs.push_back(val_name);
            impl_->value_is_wdl = val_is_wdl;

            impl_->mlh_out_idx = -1;
            if (!mlh_name.empty()) {
                impl_->mlh_out_idx = static_cast<int>(impl_->requested_outputs.size());
                impl_->requested_outputs.push_back(mlh_name);
            }

            impl_->unc_out_idx = -1;
            if (!unc_name.empty()) {
                impl_->unc_out_idx = static_cast<int>(impl_->requested_outputs.size());
                impl_->requested_outputs.push_back(unc_name);
            }

            impl_->session = std::move(sess);

            std::string cal_note;
            try {
                const bool is_ceres = (impl_->format == OnnxModelFormat::CERES_TPG_64x137);
                const size_t floats_per_item = is_ceres ? CERES_TOTAL_FLOATS : LC0_PLANE_FLOATS;
                std::vector<const char*> out_ptrs;
                out_ptrs.reserve(impl_->requested_outputs.size());
                for (const auto& s : impl_->requested_outputs) out_ptrs.push_back(s.c_str());
                const char* in_ptr = impl_->input_name.c_str();
                Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

                auto run_dummy_bucket = [&](size_t bsz) {
                    std::vector<int64_t> shp = is_ceres
                        ? std::vector<int64_t>{static_cast<int64_t>(bsz), CERES_NUM_SQUARES, CERES_SQUARE_FEATURES}
                        : std::vector<int64_t>{static_cast<int64_t>(bsz), LC0_INPUT_PLANES, 8, 8};
                    if (impl_->input_is_fp16) {
                        std::vector<Ort::Float16_t> buf(bsz * floats_per_item, Ort::Float16_t::FromBits(0));
                        Ort::Value in_t = Ort::Value::CreateTensor<Ort::Float16_t>(
                            mem_info, buf.data(), buf.size(), shp.data(), shp.size());
                        impl_->session->Run(Ort::RunOptions{nullptr}, &in_ptr, &in_t, 1,
                                            out_ptrs.data(), out_ptrs.size());
                    } else {
                        std::vector<float> buf(bsz * floats_per_item, 0.0f);
                        Ort::Value in_t = Ort::Value::CreateTensor<float>(
                            mem_info, buf.data(), buf.size(), shp.data(), shp.size());
                        impl_->session->Run(Ort::RunOptions{nullptr}, &in_ptr, &in_t, 1,
                                            out_ptrs.data(), out_ptrs.size());
                    }
                };

                if (impl_->format == OnnxModelFormat::LC0_112x8x8 && impl_->lc0_mode != Lc0InputMode::CLASSICAL) {
                    Board cal_b;
                    cal_b.set_fen("rnbqk2r/ppp1ppbp/5np1/8/2BP4/2N2N2/PPP3PP/R1BQK2R w KQkq - 2 7");
                    std::vector<Board> cal_hist{cal_b};
                    MoveList cal_leg;
                    cal_b.generate_legal_moves(cal_leg);

                    auto probe_oo_prior = [&](Lc0InputMode mode, bool kcr_policy) -> float {
                        const size_t run_b = (impl_->fixed_batch_dim > 0)
                                             ? static_cast<size_t>(impl_->fixed_batch_dim)
                                             : 8u;
                        std::vector<float> fp32_b(run_b * LC0_PLANE_FLOATS, 0.0f);
                        encode_lc0_112_planes(cal_hist, fp32_b.data(), mode);
                        std::vector<int64_t> shp{static_cast<int64_t>(run_b), LC0_INPUT_PLANES, 8, 8};
                        Ort::Value in_t{nullptr};
                        std::vector<Ort::Float16_t> fp16_b;
                        if (impl_->input_is_fp16) {
                            fp16_b.resize(fp32_b.size());
                            for (size_t k = 0; k < fp32_b.size(); ++k) {
                                float v = fp32_b[k];
                                uint16_t bits = (v == 0.0f) ? 0x0000u : ((v == 1.0f) ? 0x3C00u : float32_to_float16(v));
                                fp16_b[k] = Ort::Float16_t::FromBits(bits);
                            }
                            in_t = Ort::Value::CreateTensor<Ort::Float16_t>(
                                mem_info, fp16_b.data(), fp16_b.size(), shp.data(), shp.size());
                        } else {
                            in_t = Ort::Value::CreateTensor<float>(
                                mem_info, fp32_b.data(), fp32_b.size(), shp.data(), shp.size());
                        }
                        auto outs = impl_->session->Run(Ort::RunOptions{nullptr}, &in_ptr, &in_t, 1,
                                                        out_ptrs.data(), out_ptrs.size());
                        const Ort::Value& pol_t = outs[static_cast<size_t>(impl_->policy_out_idx)];
                        auto elem_t = pol_t.GetTensorTypeAndShapeInfo().GetElementType();
                        auto rd = [&](size_t idx) -> float {
                            if (elem_t == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                                return float16_to_float32(pol_t.GetTensorData<Ort::Float16_t>()[idx].val);
                            }
                            return pol_t.GetTensorData<float>()[idx];
                        };
                        float max_lg = -1e9f;
                        float oo_lg = -1e9f;
                        std::vector<float> lgs;
                        lgs.reserve(static_cast<size_t>(cal_leg.size()));
                        for (int m_i = 0; m_i < cal_leg.size(); ++m_i) {
                            int p_idx = move_to_policy_index(cal_leg[m_i], WHITE, false, kcr_policy);
                            float lg = (p_idx >= 0 && p_idx < POLICY_SIZE) ? rd(static_cast<size_t>(p_idx)) : -10.0f;
                            lgs.push_back(lg);
                            if (lg > max_lg) max_lg = lg;
                            if (cal_leg[m_i].flag() == KING_CASTLE) oo_lg = lg;
                        }
                        float sum = 0.0f;
                        for (float lg : lgs) sum += std::exp(lg - max_lg);
                        return (sum > 0.0f && oo_lg > -1e8f) ? (std::exp(oo_lg - max_lg) / sum) : 0.0f;
                    };

                    struct CalCand { Lc0InputMode mode; bool kcr; float score; };
                    CalCand cands[4] = {
                        {Lc0InputMode::CANONICAL_V2,         false, 0.0f},
                        {Lc0InputMode::CANONICAL_V2,         true,  0.0f},
                        {Lc0InputMode::CANONICAL_HECTOPLIES, false, 0.0f},
                        {Lc0InputMode::CANONICAL_HECTOPLIES, true,  0.0f},
                    };
                    int best_c = 0;
                    for (int ci = 0; ci < 4; ++ci) {
                        cands[ci].score = probe_oo_prior(cands[ci].mode, cands[ci].kcr);
                        if (cands[ci].score > cands[best_c].score) best_c = ci;
                    }
                    impl_->lc0_mode = cands[best_c].mode;
                    impl_->king_captures_rook_policy = cands[best_c].kcr;
                    cal_note = " (auto-cal O-O: " + std::to_string(static_cast<int>(cands[best_c].score * 100.0f + 0.5f)) + "%)";
                }

                if (impl_->fixed_batch_dim <= 0) {
                    run_dummy_bucket(8);
                    run_dummy_bucket(16);
                    run_dummy_bucket(24);
                    for (int w = 0; w < 4; ++w) run_dummy_bucket(32);
                    run_dummy_bucket(48);
                } else {
                    for (int w = 0; w < 3; ++w) {
                        run_dummy_bucket(static_cast<size_t>(impl_->fixed_batch_dim));
                    }
                }
                impl_->gpu_us.store(0, std::memory_order_relaxed);
            } catch (...) {
            }

            std::string fmt_tag = "Ceres64x137";
            if (impl_->format == OnnxModelFormat::LC0_112x8x8) {
                if (impl_->lc0_mode == Lc0InputMode::CANONICAL_V2) fmt_tag = "LC0-CanonV2";
                else if (impl_->lc0_mode == Lc0InputMode::CANONICAL_HECTOPLIES) fmt_tag = "LC0-CanonHect";
                else fmt_tag = "LC0-Class";
                fmt_tag += impl_->king_captures_rook_policy ? "+e1h1" : "+e1g1";
            }
            impl_->backend_name = chosen_ep + "[" + fmt_tag + "," +
                                  (impl_->input_is_fp16 ? "FP16," : "FP32,") + opt_names[lv] + "]";
            status_msg = "Loaded ONNX network '" + weights_path + "' on " + impl_->backend_name + cal_note +
                         (impl_->mlh_out_idx >= 0 ? " (MLH active)" : "") +
                         (impl_->unc_out_idx >= 0 ? " (native UNC active)" : "");
            return true;
        } catch (const std::exception& e) {
            last_err = e.what();
        }
    }

    impl_->session.reset();
    impl_->format = OnnxModelFormat::NONE;
    impl_->backend_name = "Fallback-PeSTO-CPU";
    status_msg = "ONNX load error: " + last_err;
    return false;
#else
    (void)backend;
    impl_->backend_name = "Fallback-PeSTO-CPU";
    status_msg = "Binary compiled without USE_ONNXRUNTIME=ON; using Fallback-PeSTO-CPU.";
    return false;
#endif
}

void Evaluator::prepare_batch(const std::vector<EvalBatchItem>& batch,
                              PreparedEvalBatch& prep,
                              std::vector<EvalOutput>& results) {
    results.resize(batch.size());
    prep.miss_indices.clear();
    prep.item_keys.assign(batch.size(), 0ULL);
    prep.chunks.clear();
    prep.ready_for_onnx = false;
    if (batch.empty()) return;

    prep.miss_indices.reserve(batch.size());
    uint64_t local_hits = 0;
    for (size_t idx = 0; idx < batch.size(); ++idx) {
        uint64_t k = compute_nn_cache_key(batch[idx].history);
        prep.item_keys[idx] = k;
        if (k != 0ULL && impl_->probe_cache_copy(k, static_cast<size_t>(batch[idx].legal_moves.size()), results[idx])) {
            ++local_hits;
            continue;
        }
        prep.miss_indices.push_back(idx);
    }

    if (local_hits > 0) {
        impl_->hits.fetch_add(local_hits, std::memory_order_relaxed);
    }
    if (prep.miss_indices.empty()) {
        return;
    }
    impl_->misses.fetch_add(prep.miss_indices.size(), std::memory_order_relaxed);

#ifdef BIFROST_USE_ONNXRUNTIME
    bool has_sess = false;
    int64_t fixed_b = -1;
    OnnxModelFormat fmt = OnnxModelFormat::NONE;
    {
        std::lock_guard<std::mutex> clk(impl_->cfg_mtx);
        has_sess = (impl_->session != nullptr);
        fixed_b = impl_->fixed_batch_dim;
        fmt = impl_->format;
        prep.lc0_mode = impl_->lc0_mode;
        prep.king_captures_rook_policy = impl_->king_captures_rook_policy;
        prep.inv_temp = 1.0f / std::max(0.25f, impl_->policy_temp);
        prep.input_is_fp16 = impl_->input_is_fp16;
    }
    if (has_sess && fmt != OnnxModelFormat::NONE) {
        prep.is_ceres = (fmt == OnnxModelFormat::CERES_TPG_64x137);
        const size_t floats_per_item = prep.is_ceres ? CERES_TOTAL_FLOATS : LC0_PLANE_FLOATS;
        const size_t total_m = prep.miss_indices.size();
        const size_t max_chunk = (fixed_b > 0) ? static_cast<size_t>(fixed_b) : total_m;

        for (size_t offset = 0; offset < total_m; offset += max_chunk) {
            PreparedEvalChunk chunk;
            chunk.offset = offset;
            chunk.cur_b = std::min(max_chunk, total_m - offset);
            chunk.run_b = chunk.cur_b;
            if (fixed_b > 0) {
                chunk.run_b = max_chunk;
            } else if (chunk.cur_b <= 8) {
                chunk.run_b = 8;
            } else if (chunk.cur_b <= 16) {
                chunk.run_b = 16;
            } else if (chunk.cur_b <= 24) {
                chunk.run_b = 24;
            } else if (chunk.cur_b <= 32) {
                chunk.run_b = 32;
            } else if (chunk.cur_b <= 48) {
                chunk.run_b = 48;
            } else if (chunk.cur_b <= 64) {
                chunk.run_b = 64;
            }

            const size_t total_floats = chunk.run_b * floats_per_item;
            chunk.fp32_buf.assign(total_floats, 0.0f);
            for (size_t i = 0; i < chunk.cur_b; ++i) {
                const EvalBatchItem& item = batch[prep.miss_indices[offset + i]];
                if (prep.is_ceres) {
                    encode_ceres_tpg_64x137(item.history, chunk.fp32_buf.data() + i * floats_per_item);
                } else {
                    encode_lc0_112_planes(item.history, chunk.fp32_buf.data() + i * floats_per_item, prep.lc0_mode);
                }
            }

            if (prep.is_ceres) {
                chunk.shape = {static_cast<int64_t>(chunk.run_b), CERES_NUM_SQUARES, CERES_SQUARE_FEATURES};
            } else {
                chunk.shape = {static_cast<int64_t>(chunk.run_b), LC0_INPUT_PLANES, 8, 8};
            }

            if (prep.input_is_fp16) {
                chunk.fp16_bits.resize(total_floats);
                const float* src_f = chunk.fp32_buf.data();
                uint16_t* dst_h = chunk.fp16_bits.data();
                for (size_t k = 0; k < total_floats; ++k) {
                    float v = src_f[k];
                    if (v == 0.0f) dst_h[k] = 0x0000u;
                    else if (v == 1.0f) dst_h[k] = 0x3C00u;
                    else dst_h[k] = float32_to_float16(v);
                }
            }
            prep.chunks.push_back(std::move(chunk));
        }
        prep.ready_for_onnx = true;
    }
#endif
}

void Evaluator::run_prepared_batch(const std::vector<EvalBatchItem>& batch,
                                   PreparedEvalBatch& prep,
                                   std::vector<EvalOutput>& results) {
    if (batch.empty() || prep.miss_indices.empty()) return;

    std::lock_guard<std::mutex> lk(impl_->mtx);

#ifdef BIFROST_USE_ONNXRUNTIME
    static_assert(sizeof(Ort::Float16_t) == sizeof(uint16_t), "Ort::Float16_t must be 16-bit");
    if (impl_->session && prep.ready_for_onnx) {
        std::vector<const char*> out_ptrs;
        out_ptrs.reserve(impl_->requested_outputs.size());
        for (const auto& s : impl_->requested_outputs) out_ptrs.push_back(s.c_str());
        const char* in_ptr = impl_->input_name.c_str();
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        auto read_val = [&](const Ort::Value& tensor, size_t idx) -> float {
            auto elem_type = tensor.GetTensorTypeAndShapeInfo().GetElementType();
            if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                const auto* ptr = tensor.GetTensorData<Ort::Float16_t>();
                return float16_to_float32(ptr[idx].val);
            }
            const float* ptr = tensor.GetTensorData<float>();
            return ptr[idx];
        };

        for (auto& chunk : prep.chunks) {
            Ort::Value input_tensor{nullptr};
            if (prep.input_is_fp16) {
                input_tensor = Ort::Value::CreateTensor<Ort::Float16_t>(
                    mem_info, reinterpret_cast<Ort::Float16_t*>(chunk.fp16_bits.data()),
                    chunk.fp16_bits.size(), chunk.shape.data(), chunk.shape.size());
            } else {
                input_tensor = Ort::Value::CreateTensor<float>(
                    mem_info, chunk.fp32_buf.data(),
                    chunk.fp32_buf.size(), chunk.shape.data(), chunk.shape.size());
            }

            const auto t_run0 = std::chrono::steady_clock::now();
            auto outputs = impl_->session->Run(
                Ort::RunOptions{nullptr}, &in_ptr, &input_tensor, 1,
                out_ptrs.data(), out_ptrs.size());
            const auto t_run1 = std::chrono::steady_clock::now();
            const uint64_t run_us = static_cast<uint64_t>(
                std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(t_run1 - t_run0).count()));
            impl_->gpu_us.fetch_add(run_us, std::memory_order_relaxed);

            const Ort::Value& pol_tensor = outputs[static_cast<size_t>(impl_->policy_out_idx)];
            const Ort::Value& val_tensor = outputs[static_cast<size_t>(impl_->value_out_idx)];

            for (size_t i = 0; i < chunk.cur_b; ++i) {
                const size_t orig_idx = prep.miss_indices[chunk.offset + i];
                const EvalBatchItem& item = batch[orig_idx];
                EvalOutput& out = results[orig_idx];
                const Board& leaf_board = item.history.back();
                const Color stm = leaf_board.side_to_move();
                const bool is_canon = (!prep.is_ceres && (prep.lc0_mode == Lc0InputMode::CANONICAL_V2 ||
                                                          prep.lc0_mode == Lc0InputMode::CANONICAL_HECTOPLIES));
                const bool is_v2_960 = (!prep.is_ceres && prep.king_captures_rook_policy);
                const bool mirror_h = is_canon ? should_mirror_lc0_canonical(leaf_board) : false;

                if (impl_->value_is_wdl) {
                    float w = read_val(val_tensor, i * 3 + 0);
                    float d = read_val(val_tensor, i * 3 + 1);
                    float l = read_val(val_tensor, i * 3 + 2);
                    if (w < 0.0f || d < 0.0f || l < 0.0f || std::abs((w + d + l) - 1.0f) > 0.05f) {
                        float mx = std::max({w, d, l});
                        w = std::exp(w - mx);
                        d = std::exp(d - mx);
                        l = std::exp(l - mx);
                        float s = w + d + l;
                        w /= s; d /= s; l /= s;
                    }
                    out.win_prob  = std::clamp(w, 0.0f, 1.0f);
                    out.draw_prob = std::clamp(d, 0.0f, 1.0f);
                    out.loss_prob = std::clamp(l, 0.0f, 1.0f);
                    out.q_value   = std::clamp(w - l, -1.0f, 1.0f);
                } else {
                    out.q_value   = std::clamp(read_val(val_tensor, i), -1.0f, 1.0f);
                    out.draw_prob = 0.0f;
                    out.win_prob  = 0.5f * (1.0f + out.q_value);
                    out.loss_prob = 0.5f * (1.0f - out.q_value);
                }

                if (impl_->mlh_out_idx >= 0) {
                    float raw_mlh = read_val(outputs[static_cast<size_t>(impl_->mlh_out_idx)], i);
                    if (prep.is_ceres && raw_mlh >= 0.0f && raw_mlh < 3.0f) {
                        float scaled = raw_mlh / 0.1f;
                        out.moves_left = std::clamp(scaled * scaled, 1.0f, 255.0f);
                    } else {
                        out.moves_left = std::clamp(raw_mlh, 1.0f, 255.0f);
                    }
                } else {
                    out.moves_left = 30.0f;
                }

                const int n_moves = item.legal_moves.size();
                out.move_priors.clear();
                if (n_moves > 0) {
                    out.move_priors.reserve(static_cast<size_t>(n_moves));
                    std::vector<float> logits(static_cast<size_t>(n_moves), -1e9f);
                    float max_logit = -1e9f;
                    for (int m_i = 0; m_i < n_moves; ++m_i) {
                        int p_idx = move_to_policy_index(item.legal_moves[m_i], stm, mirror_h, is_v2_960);
                        float lg = (p_idx >= 0 && p_idx < POLICY_SIZE)
                                   ? read_val(pol_tensor, i * POLICY_SIZE + static_cast<size_t>(p_idx))
                                   : -10.0f;
                        logits[static_cast<size_t>(m_i)] = lg;
                        if (lg > max_logit) max_logit = lg;
                    }
                    float sum = 0.0f;
                    for (int m_i = 0; m_i < n_moves; ++m_i) {
                        float p = std::exp((logits[static_cast<size_t>(m_i)] - max_logit) * prep.inv_temp);
                        out.move_priors.emplace_back(item.legal_moves[m_i], p);
                        sum += p;
                    }
                    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(n_moves));
                    for (auto& kv : out.move_priors) kv.second *= inv_sum;
                }

                if (impl_->unc_out_idx >= 0) {
                    float raw_unc = read_val(outputs[static_cast<size_t>(impl_->unc_out_idx)], i);
                    out.uncertainty = std::clamp(std::abs(raw_unc), 0.0f, 1.0f);
                    out.has_native_unc = true;
                } else {
                    out.uncertainty = compute_normalized_entropy(out.move_priors);
                    out.has_native_unc = false;
                }

                if (prep.item_keys[orig_idx] != 0ULL) {
                    impl_->store_cache_locked(prep.item_keys[orig_idx], out);
                }
            }
        }
        return;
    }
#endif

    for (size_t orig_idx : prep.miss_indices) {
        evaluate_fallback_item(batch[orig_idx], results[orig_idx]);
        if (prep.item_keys[orig_idx] != 0ULL) {
            impl_->store_cache_locked(prep.item_keys[orig_idx], results[orig_idx]);
        }
    }
}

void Evaluator::evaluate_batch(const std::vector<EvalBatchItem>& batch, std::vector<EvalOutput>& results) {
    PreparedEvalBatch prep;
    prepare_batch(batch, prep, results);
    run_prepared_batch(batch, prep, results);
}

} // namespace bifrost
