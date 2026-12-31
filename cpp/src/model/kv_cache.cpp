// Interface: include/tinyllm/model/kv_cache.hpp.
#include "tinyllm/model/kv_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace tinyllm {

KvCache make_kv_cache(const ModelConfig& config, int max_pos) {
    if (max_pos <= 0 || max_pos > config.max_position) {
        throw std::invalid_argument("make_kv_cache: max_pos " + std::to_string(max_pos) +
                                    " is outside 1.." + std::to_string(config.max_position));
    }
    KvCache cache;
    cache.max_pos = max_pos;
    cache.kv_dim = config.kv_dim();
    const std::size_t per_layer = std::size_t(max_pos) * cache.kv_dim;
    cache.k.assign(config.layers, std::vector<float>(per_layer, 0.0f));
    cache.v.assign(config.layers, std::vector<float>(per_layer, 0.0f));
    return cache;
}

void kv_cache_write(KvCache& cache, int layer, int pos, const float* k, const float* v) {
    if (layer < 0 || layer >= int(cache.k.size())) {
        throw std::out_of_range("kv_cache_write: layer " + std::to_string(layer) +
                                " is outside 0.." + std::to_string(int(cache.k.size()) - 1));
    }
    if (pos < 0 || pos >= cache.max_pos) {
        throw std::out_of_range("kv_cache_write: position " + std::to_string(pos) +
                                " is outside 0.." + std::to_string(cache.max_pos - 1) +
                                " (the cache is full)");
    }
    const std::size_t at = std::size_t(pos) * cache.kv_dim;
    std::copy(k, k + cache.kv_dim, cache.k[layer].begin() + at);
    std::copy(v, v + cache.kv_dim, cache.v[layer].begin() + at);
}

}  // namespace tinyllm
