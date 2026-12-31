// Tests for fp/attention.hpp: decode attention with grouped-query attention.
//
// Without arguments: hand-checked cases and random inputs. With --real:
// against the Phase 0 reference data (skipped if it is missing), with the KV
// cache filled one position at a time as in a real decode.
// Any failed check prints file:line and exits with 1.
#include "tinyllm/fp/attention.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "check.hpp"
#include "tinyllm/model/kv_cache.hpp"
#include "tinyllm/qwen3_config.hpp"

using tinyllm::fp::attention;

namespace {

const tinyllm::ModelConfig& kCfg = tinyllm::kQwen3_0_6B;

// Random query and cache for one attention call.
struct Case {
    int n_pos, heads, kv_heads, head_dim;
    std::vector<float> q, k, v;  // q [heads][head_dim]; k, v [n_pos][kv_heads][head_dim]
};

Case random_case(int n_pos, int heads, int kv_heads, int head_dim, std::uint32_t seed,
                 float q_range = 4.0f) {
    Case c{n_pos, heads, kv_heads, head_dim, {}, {}, {}};
    c.q = check::random_vector(heads * head_dim, seed, -q_range, q_range);
    c.k = check::random_vector(n_pos * kv_heads * head_dim, seed + 1, -1.0f, 1.0f);
    c.v = check::random_vector(n_pos * kv_heads * head_dim, seed + 2, -1.0f, 1.0f);
    return c;
}

std::vector<float> run(const Case& c) {
    std::vector<float> out(c.heads * c.head_dim);
    attention(c.q.data(), c.k.data(), c.v.data(), c.n_pos, c.heads, c.kv_heads, c.head_dim,
              out.data());
    return out;
}

// Attention in double, written differently from the kernel: it stores the
// scores and normalizes with log-sum-exp (w_j = e^(s_j - lse)) before
// summing the values, instead of dividing by the sum at the end.
std::vector<float> attention_ref(const Case& c) {
    const int group = c.heads / c.kv_heads, kv_dim = c.kv_heads * c.head_dim;
    std::vector<float> out(c.heads * c.head_dim);
    std::vector<double> s(c.n_pos);
    for (int h = 0; h < c.heads; ++h) {
        const int g = h / group;
        double max_s = -INFINITY;
        for (int j = 0; j < c.n_pos; ++j) {
            double dot = 0;
            for (int d = 0; d < c.head_dim; ++d)
                dot += double(c.q[h * c.head_dim + d]) * c.k[j * kv_dim + g * c.head_dim + d];
            s[j] = dot / std::sqrt(double(c.head_dim));
            max_s = std::fmax(max_s, s[j]);
        }
        double total = 0;
        for (int j = 0; j < c.n_pos; ++j) total += std::exp(s[j] - max_s);
        const double lse = max_s + std::log(total);
        for (int d = 0; d < c.head_dim; ++d) {
            double acc = 0;
            for (int j = 0; j < c.n_pos; ++j)
                acc += std::exp(s[j] - lse) * c.v[j * kv_dim + g * c.head_dim + d];
            out[h * c.head_dim + d] = float(acc);
        }
    }
    return out;
}

// ---------------------------------------------------------------- unit

// 1. With one position the only weight is exactly 1: each query head returns
//    the value vector of its KV head, bit for bit.
void test_one_position() {
    const Case c = random_case(1, kCfg.heads, kCfg.kv_heads, kCfg.head_dim, 1);
    const std::vector<float> out = run(c);
    for (int h = 0; h < c.heads; ++h)
        for (int d = 0; d < c.head_dim; ++d)
            REQUIRE(out[h * c.head_dim + d] == c.v[(h / kCfg.gqa_group()) * c.head_dim + d]);
}

// 2. Hand-checked softmax with head_dim 4, so the scale is 1/sqrt(4) = 1/2.
//    q = (2,0,0,0) against keys (1,0,0,0) and 0 gives scores 1 and 0, so the
//    weights are e/(1+e) = 0.731 and 1/(1+e) = 0.269. Without the 1/sqrt
//    scale they would be 0.881 and 0.119.
void test_hand_values() {
    const float q[] = {2, 0, 0, 0};
    const float k[] = {1, 0, 0, 0, /* position 1 */ 0, 0, 0, 0};
    const float v[] = {1, 0, 0, 0, /* position 1 */ 0, 1, 0, 0};
    float out[4];
    attention(q, k, v, 2, 1, 1, 4, out);
    REQUIRE(out[0] == float(1.0 / (1.0 + std::exp(-1.0))));
    REQUIRE(out[1] == float(std::exp(-1.0) / (1.0 + std::exp(-1.0))));
    REQUIRE(out[2] == 0.0f && out[3] == 0.0f);
}

// 3. When every key is the same, every weight is 1/n_pos: the output is the
//    plain average of the values.
void test_equal_keys() {
    const int n_pos = 5, hd = kCfg.head_dim;
    Case c = random_case(n_pos, 1, 1, hd, 2);
    for (int j = 1; j < n_pos; ++j)
        for (int d = 0; d < hd; ++d) c.k[j * hd + d] = c.k[d];
    const std::vector<float> out = run(c);
    for (int d = 0; d < hd; ++d) {
        double sum = 0;
        for (int j = 0; j < n_pos; ++j) sum += c.v[j * hd + d];
        REQUIRE(out[d] == float(sum / n_pos));
    }
}

// 4. Grouped-query attention: query head h must read KV head h / 2, and only
//    that one. Each head of a 16-head call must equal a 1-head call on its
//    own KV head, bit for bit.
void test_gqa() {
    const int hd = kCfg.head_dim, n_pos = 9, kv_dim = kCfg.kv_dim();
    const Case c = random_case(n_pos, kCfg.heads, kCfg.kv_heads, hd, 3);
    const std::vector<float> all = run(c);
    for (int h = 0; h < c.heads; ++h) {
        const int g = h / kCfg.gqa_group();
        Case one{n_pos, 1, 1, hd, {}, {}, {}};
        one.q.assign(c.q.begin() + h * hd, c.q.begin() + (h + 1) * hd);
        for (int j = 0; j < n_pos; ++j) {
            const auto at = j * kv_dim + g * hd;
            one.k.insert(one.k.end(), c.k.begin() + at, c.k.begin() + at + hd);
            one.v.insert(one.v.end(), c.v.begin() + at, c.v.begin() + at + hd);
        }
        const std::vector<float> want = run(one);
        REQUIRE(std::vector<float>(all.begin() + h * hd, all.begin() + (h + 1) * hd) == want);
    }
}

// 5. Huge scores. With a score of +5000, e^5000 overflows a double, and with
//    every score at -5000, e^-5000 is 0 and the sum would be 0. Subtracting
//    the largest score first must avoid both.
void test_large_scores() {
    const int hd = kCfg.head_dim, n_pos = 4;
    const float big = float(5000 * std::sqrt(double(hd)));  // score = big / sqrt(hd)
    Case c{n_pos, 1, 1, hd, std::vector<float>(hd, 0.0f), std::vector<float>(n_pos * hd, 0.0f),
           check::random_vector(n_pos * hd, 4, -1.0f, 1.0f)};
    for (int j = 0; j < n_pos; ++j) c.k[j * hd + j] = 1.0f;  // key j = unit vector e_j

    // Score +5000 for position 2, 0 for the others: the output is v_2.
    c.q[2] = big;
    std::vector<float> out = run(c);
    for (int d = 0; d < hd; ++d) REQUIRE(out[d] == c.v[2 * hd + d]);

    // Every score -5000: equal weights, the average of the values.
    for (int j = 0; j < n_pos; ++j) c.q[j] = -big;
    out = run(c);
    for (int d = 0; d < hd; ++d) {
        REQUIRE(std::isfinite(out[d]));
        double sum = 0;
        for (int j = 0; j < n_pos; ++j) sum += c.v[j * hd + d];
        REQUIRE_LE(std::fabs(out[d] - sum / n_pos), 1e-6);
    }
}

// 6. Random inputs against attention_ref, for both model shapes and context
//    lengths up to the tiny model's limit. Narrow and wide score spreads
//    (q_range 4 gives softmax weights spread over many positions, 20 makes a
//    few positions dominate). The kernel works in double and rounds once, so
//    each output is within 1 float ulp, and nearly all are exact.
void test_random() {
    struct Shape {
        const tinyllm::ModelConfig* cfg;
        int n_pos;
    };
    const Shape shapes[] = {{&kCfg, 1},  {&kCfg, 2},  {&kCfg, 11},  {&kCfg, 300},
                            {&tinyllm::kTinyTest, 1}, {&tinyllm::kTinyTest, 64},
                            {&tinyllm::kTinyTest, tinyllm::kTinyTest.max_position}};
    std::uint32_t seed = 100;
    long total = 0, inexact = 0;
    for (const Shape& s : shapes) {
        for (float q_range : {4.0f, 20.0f}) {
            const Case c = random_case(s.n_pos, s.cfg->heads, s.cfg->kv_heads, s.cfg->head_dim,
                                       seed, q_range);
            seed += 3;
            const std::vector<float> got = run(c);
            const std::vector<float> want = attention_ref(c);
            const int n = int(got.size());
            REQUIRE_LE(check::max_rel_error(got.data(), want.data(), n, 1e-6), 1.2e-7);
            for (int i = 0; i < n; ++i) inexact += got[i] != want[i];
            total += n;
        }
    }
    REQUIRE_LE(double(inexact), total / 1000.0);
}

// ---------------------------------------------------------------- real data

// 7. Every layer at every position, in decode order: write that position's
//    L{NN}_k_rope and L{NN}_v into a KvCache, run attention for L{NN}_q_rope
//    over positions 0..p, and compare with mlx-lm's L{NN}_attn.
//    Position 0 must match bit for bit (one key, weight exactly 1). After
//    that mlx's float32 scores and softmax differ from the exact values by up
//    to about 3e-5 x rms; outputs can be near-zero sums, so the error is
//    measured against the rms rather than per element.
const double kMaxErrorPerRms = 1e-4;
const double kMinCosine = 0.9999999;

int run_real() {
    const int layers = kCfg.layers;
    if (!check::have_files({check::ref_path("tokens.npy"), check::ref_path("pos0/L00_q_rope.npy"),
                            check::ref_path("pos0/L00_k_rope.npy"), check::ref_path("pos0/L00_v.npy"),
                            check::ref_path("pos0/L00_attn.npy")}) ||
        !check::ref_is_float32()) {
        return check::kSkip;
    }
    const int n_pos = int(check::load_i32(check::ref_path("tokens.npy")).size()) - 1;
    tinyllm::KvCache cache = tinyllm::make_kv_cache(kCfg, n_pos);

    double worst = 0, worst_cos = 1;
    int calls = 0;
    for (int p = 0; p < n_pos; ++p) {
        for (int n = 0; n < layers; ++n) {
            char base[32];
            std::snprintf(base, sizeof base, "pos%d/L%02d_", p, n);
            const std::string b = base;
            const std::vector<float> q = check::load_f32(check::ref_path(b + "q_rope.npy"));
            const std::vector<float> k = check::load_f32(check::ref_path(b + "k_rope.npy"));
            const std::vector<float> v = check::load_f32(check::ref_path(b + "v.npy"));
            const std::vector<float> want = check::load_f32(check::ref_path(b + "attn.npy"));
            REQUIRE(int(q.size()) == kCfg.q_dim() && int(want.size()) == kCfg.q_dim());
            REQUIRE(int(k.size()) == kCfg.kv_dim() && int(v.size()) == kCfg.kv_dim());

            tinyllm::kv_cache_write(cache, n, p, k.data(), v.data());
            std::vector<float> got(kCfg.q_dim());
            attention(q.data(), cache.k[n].data(), cache.v[n].data(), p + 1, kCfg.heads,
                      kCfg.kv_heads, kCfg.head_dim, got.data());

            if (p == 0) REQUIRE(got == want);
            const int len = int(got.size());
            const double err =
                check::max_abs_error(got.data(), want.data(), len) / check::rms(want.data(), len);
            const double cos = check::cosine_similarity(got.data(), want.data(), len);
            REQUIRE_LE(err, kMaxErrorPerRms);
            REQUIRE(cos >= kMinCosine);
            worst = std::fmax(worst, err);
            worst_cos = std::fmin(worst_cos, cos);
            ++calls;
        }
    }
    std::printf("  attention: %d calls (%d positions x %d layers, context 1..%d), max error "
                "%.3g x rms (limit %.3g), min cosine %.9f; position 0 bit-exact\n",
                calls, n_pos, layers, n_pos, worst, kMaxErrorPerRms, worst_cos);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (check::real_mode(argc, argv)) {
            const int rc = run_real();
            if (rc == 0) std::printf("test_fp_attention --real: passed\n");
            return rc;
        }
        test_one_position();
        test_hand_values();
        test_equal_keys();
        test_gqa();
        test_large_scores();
        test_random();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_fp_attention: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("test_fp_attention: passed\n");
    return 0;
}
