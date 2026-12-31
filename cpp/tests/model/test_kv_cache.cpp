// Tests for model/kv_cache.hpp: sizes, layout and bounds of the float KV cache.
// Its use with real data is covered by test_fp_attention --real.
// Any failed check prints file:line and exits with 1.
#include "tinyllm/model/kv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "tinyllm/fp/attention.hpp"
#include "tinyllm/qwen3_config.hpp"

using tinyllm::KvCache;
using tinyllm::kv_cache_write;
using tinyllm::make_kv_cache;

namespace {

// True if f() throws exception type E.
template <class E, class F>
bool throws(F f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

// 1. Sizes and zero fill, for the real model with a short context.
void test_sizes() {
    const tinyllm::ModelConfig& cfg = tinyllm::kQwen3_0_6B;
    const KvCache c = make_kv_cache(cfg, 11);
    REQUIRE(c.max_pos == 11 && c.kv_dim == 1024);
    REQUIRE(int(c.k.size()) == cfg.layers && int(c.v.size()) == cfg.layers);
    for (int l = 0; l < cfg.layers; ++l) {
        REQUIRE(c.k[l].size() == 11u * 1024 && c.v[l].size() == 11u * 1024);
        for (float x : c.k[l]) REQUIRE(x == 0.0f);
        for (float x : c.v[l]) REQUIRE(x == 0.0f);
    }
    // Float storage is twice the hardware's BF16 figure: 224 KiB per position.
    REQUIRE(std::int64_t(cfg.layers * 2 * c.kv_dim * sizeof(float)) == 2 * cfg.kv_bytes_per_position());
}

// 2. A write lands at [layer][pos * kv_dim ...] and touches nothing else.
void test_write_layout() {
    const tinyllm::ModelConfig& cfg = tinyllm::kTinyTest;  // 2 layers, kv_dim 128
    KvCache c = make_kv_cache(cfg, 6);
    const std::vector<float> k = check::random_vector(c.kv_dim, 1, -1.0f, 1.0f);
    const std::vector<float> v = check::random_vector(c.kv_dim, 2, -1.0f, 1.0f);
    kv_cache_write(c, 1, 4, k.data(), v.data());
    for (int l = 0; l < cfg.layers; ++l) {
        for (int i = 0; i < 6 * c.kv_dim; ++i) {
            const bool written = l == 1 && i / c.kv_dim == 4;
            REQUIRE(c.k[l][i] == (written ? k[i % c.kv_dim] : 0.0f));
            REQUIRE(c.v[l][i] == (written ? v[i % c.kv_dim] : 0.0f));
        }
    }
    // Writing the same position again replaces it.
    kv_cache_write(c, 1, 4, v.data(), k.data());
    REQUIRE(c.k[1][4 * c.kv_dim] == v[0] && c.v[1][4 * c.kv_dim] == k[0]);
}

// 3. The layout is the one fp::attention reads: with one position written,
//    attention over it returns that position's values.
void test_feeds_attention() {
    const tinyllm::ModelConfig& cfg = tinyllm::kTinyTest;
    KvCache c = make_kv_cache(cfg, 3);
    const std::vector<float> k = check::random_vector(c.kv_dim, 3, -1.0f, 1.0f);
    const std::vector<float> v = check::random_vector(c.kv_dim, 4, -1.0f, 1.0f);
    kv_cache_write(c, 0, 0, k.data(), v.data());
    const std::vector<float> q = check::random_vector(cfg.q_dim(), 5, -1.0f, 1.0f);
    std::vector<float> out(cfg.q_dim());
    tinyllm::fp::attention(q.data(), c.k[0].data(), c.v[0].data(), 1, cfg.heads, cfg.kv_heads,
                           cfg.head_dim, out.data());
    for (int h = 0; h < cfg.heads; ++h)
        for (int d = 0; d < cfg.head_dim; ++d)
            REQUIRE(out[h * cfg.head_dim + d] == v[(h / cfg.gqa_group()) * cfg.head_dim + d]);
}

// 4. Out-of-range sizes and positions throw instead of corrupting memory.
void test_bounds() {
    const tinyllm::ModelConfig& cfg = tinyllm::kTinyTest;  // max_position 512
    REQUIRE(throws<std::invalid_argument>([&] { make_kv_cache(cfg, 0); }));
    REQUIRE(throws<std::invalid_argument>([&] { make_kv_cache(cfg, cfg.max_position + 1); }));
    KvCache full = make_kv_cache(cfg, cfg.max_position);  // the largest allowed
    REQUIRE(full.max_pos == cfg.max_position);

    KvCache c = make_kv_cache(cfg, 4);
    const std::vector<float> x(c.kv_dim, 1.0f);
    REQUIRE(throws<std::out_of_range>([&] { kv_cache_write(c, 0, 4, x.data(), x.data()); }));
    REQUIRE(throws<std::out_of_range>([&] { kv_cache_write(c, 0, -1, x.data(), x.data()); }));
    REQUIRE(throws<std::out_of_range>([&] { kv_cache_write(c, cfg.layers, 0, x.data(), x.data()); }));
    REQUIRE(throws<std::out_of_range>([&] { kv_cache_write(c, -1, 0, x.data(), x.data()); }));
    kv_cache_write(c, cfg.layers - 1, 3, x.data(), x.data());  // the last valid slot
    REQUIRE(c.k[cfg.layers - 1].back() == 1.0f);
}

}  // namespace

int main() {
    try {
        test_sizes();
        test_write_layout();
        test_feeds_attention();
        test_bounds();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_kv_cache: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("test_kv_cache: passed\n");
    return 0;
}
