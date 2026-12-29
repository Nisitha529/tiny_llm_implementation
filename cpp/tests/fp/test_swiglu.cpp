// Tests for fp/swiglu.hpp: y = silu(gate) * up.
//
// Without arguments: hand-checked cases and random inputs. With --real:
// against the Phase 0 reference data (skipped if it is missing).
// Any failed check prints file:line and exits with 1.
#include "tinyllm/fp/swiglu.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "check.hpp"
#include "tinyllm/qwen3_config.hpp"

using tinyllm::fp::swiglu;

namespace {

// silu(z) in double, written differently from the kernel so the two cannot
// share a mistake: z * (1 + tanh(z/2)) / 2 for z >= 0, and z * e^z / (1 + e^z)
// for z < 0 (neither form cancels on its side of zero).
double silu_ref(double z) {
    if (z >= 0) return z * (1.0 + std::tanh(z / 2)) / 2;
    const double e = std::exp(z);
    return z * e / (1.0 + e);
}

// swiglu on one pair of values.
float swiglu1(float g, float u) {
    float y;
    swiglu(&g, &u, &y, 1);
    return y;
}

// ---------------------------------------------------------------- unit

// 1. Hand-checked values: silu(0) = 0, silu(1) = 1 / (1 + 1/e), and the two
//    limits, silu(z) -> z for large z and -> 0 for very negative z.
void test_hand_values() {
    REQUIRE(swiglu1(0.0f, 5.0f) == 0.0f);
    REQUIRE(swiglu1(3.0f, 0.0f) == 0.0f);
    REQUIRE(swiglu1(1.0f, 1.0f) == float(1.0 / (1.0 + std::exp(-1.0))));  // 0.7310586
    REQUIRE(swiglu1(1.0f, -2.0f) == float(-2.0 / (1.0 + std::exp(-1.0))));

    // 1 - sigmoid(30) is 9.4e-14, far below half a float ulp of 1.
    REQUIRE(swiglu1(30.0f, 2.0f) == 60.0f);
    // silu(-30) = -2.8e-12: tiny and negative.
    const float neg = swiglu1(-30.0f, 1.0f);
    REQUIRE(neg < 0.0f && neg > -1e-11f);
    // e^1000 overflows a double; the result must still be the limit, 0.
    REQUIRE(swiglu1(-1000.0f, 1.0f) == 0.0f);
    REQUIRE(swiglu1(1000.0f, 1.0f) == 1000.0f);
}

// 2. Shape of silu over a sweep of z: never below its minimum
//    silu(-1.2785) = -0.27846, and silu(z) - silu(-z) = z for every z.
void test_shape() {
    const float kMin = -0.2784645427610738f;
    for (int k = -4000; k <= 4000; ++k) {
        const float z = k * 0.005f;  // -20 .. 20
        const float pos = swiglu1(z, 1.0f);
        const float neg = swiglu1(-z, 1.0f);
        REQUIRE(pos >= kMin - 1e-7f);
        REQUIRE_LE(std::fabs((double(pos) - neg) - z), 1e-6 * (1 + std::fabs(z)));
    }
}

// 3. y may be the same buffer as gate or as up.
void test_aliasing() {
    const int n = 64;
    const std::vector<float> g = check::random_vector(n, 1, -6.0f, 6.0f);
    const std::vector<float> u = check::random_vector(n, 2, -3.0f, 3.0f);
    std::vector<float> want(n);
    swiglu(g.data(), u.data(), want.data(), n);

    std::vector<float> in_gate = g;
    swiglu(in_gate.data(), u.data(), in_gate.data(), n);
    REQUIRE(in_gate == want);

    std::vector<float> in_up = u;
    swiglu(g.data(), in_up.data(), in_up.data(), n);
    REQUIRE(in_up == want);
}

// 4. Random vectors against silu_ref. The kernel works in double and rounds
//    once, so it must land within 1 float ulp (2^-23 relative) of the exact
//    value, at every MLP width the models use, and nearly every output must
//    be exactly the correctly rounded value (a kernel that does part of the
//    work in float is off by 1 ulp far more often).
void test_random() {
    const int sizes[] = {1, 7, tinyllm::kTinyTest.mlp, tinyllm::kQwen3_0_6B.mlp};
    std::uint32_t seed = 10;
    long total = 0, inexact = 0;
    for (int n : sizes) {
        for (float range : {1.0f, 8.0f, 40.0f}) {
            const std::vector<float> g = check::random_vector(n, seed++, -range, range);
            const std::vector<float> u = check::random_vector(n, seed++, -4.0f, 4.0f);
            std::vector<float> got(n), want(n);
            swiglu(g.data(), u.data(), got.data(), n);
            for (int i = 0; i < n; ++i) want[i] = float(silu_ref(g[i]) * u[i]);
            REQUIRE_LE(check::max_rel_error(got.data(), want.data(), n, 1e-30), 1.2e-7);
            for (int i = 0; i < n; ++i) inexact += got[i] != want[i];
            total += n;
        }
    }
    REQUIRE_LE(double(inexact), total / 1000.0);
}

// ---------------------------------------------------------------- real data

// 5. Every layer at every position: swiglu(L{NN}_gate, L{NN}_up) against
//    mlx-lm's L{NN}_act. mlx computes silu in float32, so it is within about
//    1e-6 relative of the exact value; the limit leaves room for that.
const double kMaxRel = 5e-6;

int run_real() {
    const int layers = tinyllm::kQwen3_0_6B.layers;
    if (!check::have_files({check::ref_path("tokens.npy"), check::ref_path("pos0/L00_act.npy")}) ||
        !check::ref_is_float32()) {
        return check::kSkip;
    }
    const int n_pos = int(check::load_i32(check::ref_path("tokens.npy")).size()) - 1;

    double worst_rel = 0;
    int calls = 0;
    for (int p = 0; p < n_pos; ++p) {
        for (int n = 0; n < layers; ++n) {
            char base[32];
            std::snprintf(base, sizeof base, "pos%d/L%02d_", p, n);
            const std::string b = base;
            const std::vector<float> g = check::load_f32(check::ref_path(b + "gate.npy"));
            const std::vector<float> u = check::load_f32(check::ref_path(b + "up.npy"));
            const std::vector<float> want = check::load_f32(check::ref_path(b + "act.npy"));
            REQUIRE(int(g.size()) == tinyllm::kQwen3_0_6B.mlp);
            REQUIRE(u.size() == g.size() && want.size() == g.size());

            std::vector<float> got(g.size());
            swiglu(g.data(), u.data(), got.data(), int(g.size()));
            const double rel = check::max_rel_error(got.data(), want.data(), int(got.size()));
            REQUIRE_LE(rel, kMaxRel);
            if (rel > worst_rel) worst_rel = rel;
            ++calls;
        }
    }
    std::printf("  swiglu: %d calls (%d positions x %d layers), max relative error %.3g "
                "(limit %.3g)\n",
                calls, n_pos, layers, worst_rel, kMaxRel);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (check::real_mode(argc, argv)) {
            const int rc = run_real();
            if (rc == 0) std::printf("test_fp_swiglu --real: passed\n");
            return rc;
        }
        test_hand_values();
        test_shape();
        test_aliasing();
        test_random();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_fp_swiglu: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("test_fp_swiglu: passed\n");
    return 0;
}
