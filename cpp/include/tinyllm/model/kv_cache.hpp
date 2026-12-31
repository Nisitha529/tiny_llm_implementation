// Float KV cache for the fp model. For each layer, keys and values for
// positions 0..max_pos-1 in the layout fp::attention expects:
// [pos][kv_heads][head_dim].
//
// Stored as float: for Qwen3-0.6B that is 28 layers x 2 x 1024 x 4 bytes =
// 224 KiB per position, so size it for the run (prompt + new tokens), not for
// the model's 38,912 positions. (The hardware stores BF16: half that.)
#pragma once

#include <vector>

#include "tinyllm/qwen3_config.hpp"

namespace tinyllm {

struct KvCache {
    int max_pos;
    int kv_dim;                              // kv_heads * head_dim
    std::vector<std::vector<float>> k, v;    // [layer][pos * kv_dim + i]
};

// A zero-filled cache for config.layers layers and max_pos positions.
// Throws std::invalid_argument unless 0 < max_pos <= config.max_position.
KvCache make_kv_cache(const ModelConfig& config, int max_pos);

// Copies kv_dim keys and kv_dim values (after RoPE for the keys) into layer
// `layer` at position `pos`. Throws std::out_of_range if layer or pos is
// outside the cache.
void kv_cache_write(KvCache& cache, int layer, int pos, const float* k, const float* v);

}  // namespace tinyllm
