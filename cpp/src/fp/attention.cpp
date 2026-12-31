// Float attention. Interface: include/tinyllm/fp/attention.hpp. Math: docs/kernels.md.
#include "tinyllm/fp/attention.hpp"

#include <cassert>
#include <cmath>

namespace tinyllm {
namespace fp {

namespace {

// Largest head_dim supported. The per-head accumulator is a fixed array of
// this size, so the kernel never allocates.
constexpr int kMaxHeadDim = 256;

// (q . k) * scale, in double.
double score(const float* q, const float* k, int head_dim, double scale) {
    double dot = 0;
    for (int d = 0; d < head_dim; ++d) {
        dot += double(q[d]) * k[d];
    }
    return dot * scale;
}

}  // namespace

void attention(const float* q, const float* k_cache, const float* v_cache, int n_pos,
               int heads, int kv_heads, int head_dim, float* out) {
    assert(n_pos > 0 && heads > 0 && kv_heads > 0 && heads % kv_heads == 0);
    assert(head_dim > 0 && head_dim <= kMaxHeadDim);
    const int group = heads / kv_heads;       // query heads per KV head
    const int kv_dim = kv_heads * head_dim;   // floats per position in the cache
    const double scale = 1.0 / std::sqrt(double(head_dim));

    for (int h = 0; h < heads; ++h) {
        const float* qh = q + h * head_dim;
        // KV head h / group; position j of it starts at kh + j * kv_dim.
        const float* kh = k_cache + (h / group) * head_dim;
        const float* vh = v_cache + (h / group) * head_dim;

        // Pass 1: the largest score. Subtracting it below makes every
        // exponent <= 0, so exp cannot overflow however large the scores are.
        double max_s = score(qh, kh, head_dim, scale);
        for (int j = 1; j < n_pos; ++j) {
            const double s = score(qh, kh + j * kv_dim, head_dim, scale);
            if (s > max_s) max_s = s;
        }

        // Pass 2: softmax weights w_j = e^(s_j - max) / sum, applied to the
        // values. The scores are recomputed (bit-identical) instead of
        // stored, so no buffer of n_pos values is needed.
        double acc[kMaxHeadDim] = {};
        double sum = 0;
        for (int j = 0; j < n_pos; ++j) {
            const double w = std::exp(score(qh, kh + j * kv_dim, head_dim, scale) - max_s);
            sum += w;
            const float* vj = vh + j * kv_dim;
            for (int d = 0; d < head_dim; ++d) {
                acc[d] += w * vj[d];
            }
        }

        // sum >= 1, since the largest score contributes e^0 = 1.
        float* oh = out + h * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            oh[d] = float(acc[d] / sum);
        }
    }
}

}  // namespace fp
}  // namespace tinyllm
