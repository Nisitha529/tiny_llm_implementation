// Tests for fp/vecops.hpp (residual_add and argmax).
//
// Without arguments: hand-checked cases. With --real: against the Phase 0
// reference data (skipped if it is missing).
// Any failed check prints file:line and exits with 1.
#include "tinyllm/fp/vecops.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#include "check.hpp"
#include "tinyllm/qwen3_config.hpp"

using tinyllm::fp::argmax;
using tinyllm::fp::residual_add;

namespace {

// ---------------------------------------------------------------- unit

// 1. residual_add on hand-checked values, including a cancellation.
void test_residual_add() {
    float x[] = {1.0f, -2.0f, 0.5f, 1e30f, 0.0f};
    const float y[] = {2.0f, 2.0f, 0.25f, -1e30f, -0.0f};
    const float want[] = {3.0f, 0.0f, 0.75f, 0.0f, 0.0f};
    residual_add(x, y, 5);
    for (int i = 0; i < 5; ++i) REQUIRE(x[i] == want[i]);

    // x and y may be the same buffer: x doubles.
    float z[] = {1.5f, -3.0f};
    residual_add(z, z, 2);
    REQUIRE(z[0] == 3.0f && z[1] == -6.0f);
}

// 2. argmax: ties, signs, ends of the range, full vocabulary size, NaN.
void test_argmax() {
    const float tie[] = {1.0f, 5.0f, 2.0f, 5.0f, 5.0f};
    REQUIRE(argmax(tie, 5) == 1);  // lowest index wins a tie

    const float neg[] = {-3.0f, -1.5f, -7.0f, -1.5f};
    REQUIRE(argmax(neg, 4) == 1);

    const float one[] = {-42.0f};
    REQUIRE(argmax(one, 1) == 0);

    const int vocab = tinyllm::kQwen3_0_6B.vocab;  // 151,936
    std::vector<float> v = check::random_vector(vocab, 9, -10.0f, 10.0f);
    v[vocab - 1] = 11.0f;
    REQUIRE(argmax(v.data(), vocab) == vocab - 1);  // max at the last index
    v[0] = 12.0f;
    REQUIRE(argmax(v.data(), vocab) == 0);  // max at the first index

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float with_nan[] = {nan, 1.0f, nan, 3.0f, 2.0f};
    REQUIRE(argmax(with_nan, 5) == 3);  // a NaN never wins

    const float inf = std::numeric_limits<float>::infinity();
    const float with_inf[] = {1.0f, inf, 2.0f};
    REQUIRE(argmax(with_inf, 3) == 1);
}

// ---------------------------------------------------------------- real data

// x + y with fp::residual_add, on copies.
std::vector<float> add(const std::vector<float>& x, const std::vector<float>& y) {
    std::vector<float> s = x;
    residual_add(s.data(), y.data(), int(s.size()));
    return s;
}

int run_real() {
    const int layers = tinyllm::kQwen3_0_6B.layers;
    if (!check::have_files({check::ref_path("tokens.npy"), check::ref_path("meta.json"),
                            check::ref_path("pos0/L00_out.npy")}) ||
        !check::ref_is_float32()) {
        return check::kSkip;
    }
    const std::vector<std::int32_t> tokens = check::load_i32(check::ref_path("tokens.npy"));
    const int n_prompt = check::ref_meta_int("n_prompt");
    const int n_pos = int(tokens.size()) - 1;

    // 3a. Both residual adds of every layer at every position must equal
    //     mlx-lm's float32 result bit for bit (one float add each).
    int adds = 0;
    for (int p = 0; p < n_pos; ++p) {
        const std::string dir = "pos" + std::to_string(p) + "/";
        std::vector<float> x = check::load_f32(check::ref_path(dir + "embed.npy"));
        for (int n = 0; n < layers; ++n) {
            char pre[8];
            std::snprintf(pre, sizeof pre, "L%02d_", n);
            const std::string base = dir + pre;
            const std::vector<float> o = check::load_f32(check::ref_path(base + "o.npy"));
            const std::vector<float> r1 = check::load_f32(check::ref_path(base + "resid1.npy"));
            const std::vector<float> d = check::load_f32(check::ref_path(base + "down.npy"));
            const std::vector<float> out = check::load_f32(check::ref_path(base + "out.npy"));
            REQUIRE(add(x, o) == r1);
            REQUIRE(add(r1, d) == out);
            adds += 2;
            x = out;
        }
    }
    std::printf("  residual_add: %d adds (%d positions x %d layers x 2), all bit-exact\n", adds,
                n_pos, layers);

    // 3b. argmax of each position's logits is the next token mlx-lm chose.
    for (int p = n_prompt - 1; p < n_pos; ++p) {
        const std::vector<float> logits =
            check::load_f32(check::ref_path("pos" + std::to_string(p) + "/logits.npy"));
        REQUIRE(argmax(logits.data(), int(logits.size())) == tokens[p + 1]);
    }
    std::printf("  argmax: next token matches tokens.npy at all %d generating positions\n",
                n_pos - (n_prompt - 1));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (check::real_mode(argc, argv)) {
            const int rc = run_real();
            if (rc == 0) std::printf("test_fp_vecops --real: passed\n");
            return rc;
        }
        test_residual_add();
        test_argmax();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_fp_vecops: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("test_fp_vecops: passed\n");
    return 0;
}
