#pragma once

#include "bifrost/board.hpp"
#include "bifrost/ceres_encoder.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace bifrost {

struct EvalOutput {
    float q_value = 0.0f;
    float win_prob = 0.0f;
    float draw_prob = 0.0f;
    float loss_prob = 0.0f;
    float moves_left = 30.0f;
    float uncertainty = 0.5f;
    bool has_native_unc = false;
    std::vector<std::pair<Move, float>> move_priors;
};

struct EvalBatchItem {
    std::vector<Board> history;
    MoveList legal_moves;
};

struct PreparedEvalChunk {
    size_t offset = 0;
    size_t cur_b = 0;
    size_t run_b = 0;
    std::vector<int64_t> shape;
    std::vector<float> fp32_buf;
    std::vector<uint16_t> fp16_bits;
};

struct PreparedEvalBatch {
    std::vector<size_t> miss_indices;
    std::vector<uint64_t> item_keys;
    std::vector<PreparedEvalChunk> chunks;
    Lc0InputMode lc0_mode = Lc0InputMode::CANONICAL_V2;
    bool king_captures_rook_policy = false;
    float inv_temp = 1.0f;
    bool is_ceres = false;
    bool input_is_fp16 = false;
    bool ready_for_onnx = false;
};

int evaluate_pesto_cp(const Board& b);

int q_to_cp(float q);
float cp_to_q(int cp);

class Evaluator {
public:
    Evaluator();
    ~Evaluator();

    void set_lc0_input_mode(Lc0InputMode mode);
    void set_policy_temperature(float temp);
    void set_cache_capacity(size_t max_entries);
    void clear_cache();

    uint64_t cache_hits() const;
    uint64_t cache_misses() const;
    uint64_t gpu_run_us() const;
    void reset_cache_stats();
    bool try_probe_cache(const std::vector<Board>& history, size_t num_legal_moves, EvalOutput& out);

    bool load_weights(const std::string& weights_path, const std::string& backend, std::string& status_msg);

    void prepare_batch(const std::vector<EvalBatchItem>& batch,
                       PreparedEvalBatch& prep,
                       std::vector<EvalOutput>& results);
    void run_prepared_batch(const std::vector<EvalBatchItem>& batch,
                            PreparedEvalBatch& prep,
                            std::vector<EvalOutput>& results);
    void evaluate_batch(const std::vector<EvalBatchItem>& batch, std::vector<EvalOutput>& results);
    std::string active_backend_name() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace bifrost
