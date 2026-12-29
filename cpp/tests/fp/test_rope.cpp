// Tests for fp/rope.hpp: rotary position embedding, split-half layout.
//
// Without arguments: hand-checked cases, the properties attention relies on,
// and random inputs. With --real: against the Phase 0 reference data (skipped
// if it is missing).
// Any failed check prints file:line and exits with 1.
#include "tinyllm/fp/rope.hpp"

#include <cmath>
#include <complex>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "check.hpp"
#include "tinyllm/qwen3_config.hpp"

using tinyllm::fp::rope;

namespace {

const tinyllm::ModelConfig& kCfg = tinyllm::kQwen3_0_6B;
const double kTheta = kCfg.rope_theta;  // 1e6
const int kHeadDim = kCfg.head_dim;     // 128
const int kLastPos = kCfg.max_position - 1;

// rope on a copy.
std::vector<float> roped(std::vector<float> x, int heads, int head_dim, int pos) {
    rope(x.data(), heads, head_dim, pos, kTheta);
    return x;
}

// Rope in double, written differently from the kernel: each pair is the
// complex number x[i] + j*x[i+half], multiplied by e^(j*a), with the frequency
// taken from exp/log instead of pow.
std::vector<double> rope_ref(const std::vector<float>& x, int heads, int head_dim, int pos) {
    const int half = head_dim / 2;
    std::vector<double> y(x.size());
    for (int h = 0; h < heads; ++h) {
        for (int i = 0; i < half; ++i) {
            const double freq = std::exp(-2.0 * i / head_dim * std::log(kTheta));
            const std::complex<double> v(x[h * head_dim + i], x[h * head_dim + i + half]);
            const std::complex<double> r = v * std::polar(1.0, pos * freq);
            y[h * head_dim + i] = r.real();
            y[h * head_dim + i + half] = r.imag();
        }
    }
    return y;
}

double dot(const float* a, const float* b, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += double(a[i]) * b[i];
    return s;
}

// ---------------------------------------------------------------- unit

// 1. Position 0 is a rotation by 0 for every pair: nothing changes.
void test_position_zero() {
    const std::vector<float> x = check::random_vector(kCfg.q_dim(), 1, -3.0f, 3.0f);
    REQUIRE(roped(x, kCfg.heads, kHeadDim, 0) == x);
}

// 2. Hand-checked values with head_dim 4 (two pairs). Pair 0 turns by pos
//    radians (frequency 1); pair 1 by pos * 1e6^(-1/2) = pos / 1000.
//    A unit vector in element 0 must come out in elements 0 and 2, which
//    shows the split-half layout (the interleaved layout would use 0 and 1).
void test_hand_values() {
    std::vector<float> y = roped({1.0f, 0.0f, 0.0f, 0.0f}, 1, 4, 1);
    REQUIRE(y[0] == float(std::cos(1.0)) && y[2] == float(std::sin(1.0)));
    REQUIRE(y[1] == 0.0f && y[3] == 0.0f);

    y = roped({0.0f, 1.0f, 0.0f, 0.0f}, 1, 4, 2);
    REQUIRE(y[1] == float(std::cos(0.002)) && y[3] == float(std::sin(0.002)));
    REQUIRE(y[0] == 0.0f && y[2] == 0.0f);

    // The second half turns the same way: (0, 1) -> (-sin a, cos a).
    y = roped({0.0f, 0.0f, 1.0f, 0.0f}, 1, 4, 3);
    REQUIRE(y[0] == float(-std::sin(3.0)) && y[2] == float(std::cos(3.0)));
}

// 3. A rotation keeps the length of every pair (i, i + head_dim/2).
void test_keeps_length() {
    const int heads = kCfg.heads, half = kHeadDim / 2;
    const std::vector<float> x = check::random_vector(heads * kHeadDim, 2, -4.0f, 4.0f);
    for (int pos : {1, 7, 1000, kLastPos}) {
        const std::vector<float> y = roped(x, heads, kHeadDim, pos);
        for (int h = 0; h < heads; ++h) {
            for (int i = 0; i < half; ++i) {
                const int a = h * kHeadDim + i, b = a + half;
                const double before = std::hypot(double(x[a]), double(x[b]));
                const double after = std::hypot(double(y[a]), double(y[b]));
                REQUIRE_LE(std::fabs(after - before), 2e-7 * before);
            }
        }
    }
}

// 4. Every head turns by the same angles and independently of the others:
//    rotating 16 heads at once equals rotating each head on its own.
void test_heads_independent() {
    const int heads = kCfg.heads;
    const std::vector<float> x = check::random_vector(heads * kHeadDim, 3, -2.0f, 2.0f);
    const std::vector<float> all = roped(x, heads, kHeadDim, 37);
    for (int h = 0; h < heads; ++h) {
        const std::vector<float> one(x.begin() + h * kHeadDim, x.begin() + (h + 1) * kHeadDim);
        const std::vector<float> want = roped(one, 1, kHeadDim, 37);
        REQUIRE(std::vector<float>(all.begin() + h * kHeadDim,
                                   all.begin() + (h + 1) * kHeadDim) == want);
    }
}

// 5. The property attention relies on: the score q.k after rope depends only
//    on how far apart the two positions are, not on where they are.
void test_relative_position() {
    const std::vector<float> q = check::random_vector(kHeadDim, 4, -1.0f, 1.0f);
    const std::vector<float> k = check::random_vector(kHeadDim, 5, -1.0f, 1.0f);
    const double scale = std::sqrt(dot(q.data(), q.data(), kHeadDim) *
                                   dot(k.data(), k.data(), kHeadDim));
    for (int dist : {0, 1, 5, 100}) {
        const std::vector<float> q0 = roped(q, 1, kHeadDim, dist);
        const std::vector<float> k0 = roped(k, 1, kHeadDim, 0);
        const double want = dot(q0.data(), k0.data(), kHeadDim);
        for (int start : {1, 9, 250, 20000}) {
            const std::vector<float> qs = roped(q, 1, kHeadDim, start + dist);
            const std::vector<float> ks = roped(k, 1, kHeadDim, start);
            REQUIRE_LE(std::fabs(dot(qs.data(), ks.data(), kHeadDim) - want), 1e-6 * scale);
        }
    }
}

// 6. Turning by pos a, then by pos b, equals turning by pos a + b.
void test_composition() {
    const std::vector<float> x = check::random_vector(kHeadDim * 2, 6, -2.0f, 2.0f);
    const std::vector<float> twice = roped(roped(x, 2, kHeadDim, 300), 2, kHeadDim, 45);
    const std::vector<float> once = roped(x, 2, kHeadDim, 345);
    REQUIRE_LE(check::max_abs_error(twice.data(), once.data(), int(x.size())), 1e-6);
}

// 7. Random vectors against rope_ref, for both model shapes and positions up
//    to the last one the model supports. The kernel works in double and rounds
//    once, so each element is within 1 float ulp of the exact value, and
//    nearly every element is exactly the correctly rounded value.
void test_random() {
    const tinyllm::ModelConfig* cfgs[] = {&tinyllm::kQwen3_0_6B, &tinyllm::kTinyTest};
    std::uint32_t seed = 20;
    long total = 0, inexact = 0;
    for (const tinyllm::ModelConfig* cfg : cfgs) {
        for (int heads : {cfg->heads, cfg->kv_heads}) {
            for (int pos : {0, 1, 2, 11, 500, 4097, cfg->max_position - 1}) {
                const int n = heads * cfg->head_dim;
                const std::vector<float> x = check::random_vector(n, seed++, -5.0f, 5.0f);
                const std::vector<float> got = roped(x, heads, cfg->head_dim, pos);
                const std::vector<double> ref = rope_ref(x, heads, cfg->head_dim, pos);
                const std::vector<float> want(ref.begin(), ref.end());
                REQUIRE_LE(check::max_rel_error(got.data(), want.data(), n, 1e-30), 1.2e-7);
                for (int i = 0; i < n; ++i) inexact += got[i] != want[i];
                total += n;
            }
        }
    }
    REQUIRE_LE(double(inexact), total / 1000.0);
}

// ---------------------------------------------------------------- real data

// 8. Every layer at every position: rope(L{NN}_q_norm) against L{NN}_q_rope
//    (16 heads) and rope(L{NN}_k_norm) against L{NN}_k_rope (8 heads). At
//    position 0 they must match bit for bit.
//
//    The error is measured per pair (i, i + head_dim/2), divided by the
//    pair's length; for a rotation that is the angle error in radians. mlx
//    rounds the angle p * f to float32, an error of up to about one float ulp
//    of p (p * 2^-23), so its error grows with the position. The limit allows
//    twice that, plus room for rounding the outputs: (p + 1) * 2^-22.
const double kAngleErrorPerPos = std::ldexp(1.0, -22);  // 2.4e-7

// Largest |got - want| over each pair's two elements, divided by the length
// of that pair in x (the input).
double max_pair_error(const std::vector<float>& x, const std::vector<float>& got,
                      const std::vector<float>& want, int head_dim) {
    const int half = head_dim / 2;
    double worst = 0;
    for (int base = 0; base < int(x.size()); base += head_dim) {
        for (int i = base; i < base + half; ++i) {
            const double len = std::hypot(double(x[i]), double(x[i + half]));
            const double err = std::fmax(std::fabs(double(got[i]) - want[i]),
                                         std::fabs(double(got[i + half]) - want[i + half]));
            if (err > 0) worst = std::fmax(worst, err / std::fmax(len, 1e-30));
        }
    }
    return worst;
}

int run_real() {
    const int layers = kCfg.layers;
    if (!check::have_files({check::ref_path("tokens.npy"), check::ref_path("pos0/L00_q_norm.npy"),
                            check::ref_path("pos0/L00_q_rope.npy")}) ||
        !check::ref_is_float32()) {
        return check::kSkip;
    }
    const int n_pos = int(check::load_i32(check::ref_path("tokens.npy")).size()) - 1;

    struct Tap {
        const char* in;
        const char* out;
        int heads;
    };
    const Tap taps[] = {{"q_norm", "q_rope", kCfg.heads}, {"k_norm", "k_rope", kCfg.kv_heads}};

    for (const Tap& t : taps) {
        double worst = 0, worst_of_limit = 0;
        int calls = 0;
        for (int p = 0; p < n_pos; ++p) {
            const double limit = (p + 1) * kAngleErrorPerPos;
            for (int n = 0; n < layers; ++n) {
                char base[32];
                std::snprintf(base, sizeof base, "pos%d/L%02d_", p, n);
                const std::string b = base;
                const std::vector<float> x = check::load_f32(check::ref_path(b + t.in + ".npy"));
                const std::vector<float> want = check::load_f32(check::ref_path(b + t.out + ".npy"));
                REQUIRE(int(x.size()) == t.heads * kHeadDim && want.size() == x.size());

                const std::vector<float> got = roped(x, t.heads, kHeadDim, p);
                if (p == 0) REQUIRE(got == want);
                const double err = max_pair_error(x, got, want, kHeadDim);
                REQUIRE_LE(err, limit);
                worst = std::fmax(worst, err);
                worst_of_limit = std::fmax(worst_of_limit, err / limit);
                ++calls;
            }
        }
        std::printf("  %s -> %s: %d calls (%d positions x %d layers), max angle error %.3g rad, "
                    "at most %.0f%% of its limit; position 0 bit-exact\n",
                    t.in, t.out, calls, n_pos, layers, worst, 100 * worst_of_limit);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (check::real_mode(argc, argv)) {
            const int rc = run_real();
            if (rc == 0) std::printf("test_fp_rope --real: passed\n");
            return rc;
        }
        test_position_zero();
        test_hand_values();
        test_keeps_length();
        test_heads_independent();
        test_relative_position();
        test_composition();
        test_random();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_fp_rope: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("test_fp_rope: passed\n");
    return 0;
}
