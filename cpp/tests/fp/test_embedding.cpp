// Tests for fp/embedding.hpp.
//
// Without arguments: hand-built and random tables. With --real: the real
// embedding table against mlx-lm's embed.npy (skipped if the data is missing).
// Any failed check prints file:line and exits with 1.
#include "tinyllm/fp/embedding.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "check.hpp"
#include "tinyllm/common/bf16.hpp"

using tinyllm::bf16;
using tinyllm::QMatrix;
using tinyllm::to_bf16;
using tinyllm::to_float;
using tinyllm::fp::embedding;

namespace {

// ---------------------------------------------------------------- unit

// 1. Hand-built 2 x 128 table. Row 1: code i%16, scale 0.25, bias -1, so
//    y[i] = 0.25 * (i % 16) - 1, all exact. Row 0 is different, so a wrong
//    row would show.
void test_hand_built() {
    std::vector<std::uint32_t> codes(2 * 16, 0x11111111u);  // row 0: every code 1
    for (int w = 0; w < 16; ++w) codes[16 + w] = (w % 2 == 0) ? 0x76543210u : 0xFEDCBA98u;
    const std::vector<bf16> scales = {to_bf16(3.0f), to_bf16(0.25f)};
    const std::vector<bf16> biases = {to_bf16(5.0f), to_bf16(-1.0f)};
    const QMatrix t{codes.data(), scales.data(), biases.data(), 2, 128};

    float y[128];
    embedding(t, 1, y);
    for (int i = 0; i < 128; ++i) REQUIRE(y[i] == 0.25f * float(i % 16) - 1.0f);
    embedding(t, 0, y);
    for (int i = 0; i < 128; ++i) REQUIRE(y[i] == 8.0f);  // 1 * 3 + 5
}

// 2. Random 5 x 1024 table: every column equals weight_at, bit for bit.
void test_random_table() {
    const int rows = 5, cols = 1024;
    std::vector<std::uint32_t> codes(rows * cols / 8);
    std::uint32_t s = 12345;
    for (std::uint32_t& c : codes) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        c = s;
    }
    const std::vector<float> fs = check::random_vector(rows * cols / 128, 21, -0.05f, 0.05f);
    const std::vector<float> fb = check::random_vector(rows * cols / 128, 22, -0.5f, 0.5f);
    std::vector<bf16> scales, biases;
    for (float v : fs) scales.push_back(to_bf16(v));
    for (float v : fb) biases.push_back(to_bf16(v));
    const QMatrix t{codes.data(), scales.data(), biases.data(), rows, cols};

    std::vector<float> y(cols);
    for (int r = 0; r < rows; ++r) {
        embedding(t, r, y.data());
        for (int i = 0; i < cols; ++i) {
            REQUIRE_EQ_HEX(check::float_bits(y[i]), check::float_bits(tinyllm::weight_at(t, r, i)));
        }
    }
}

// ---------------------------------------------------------------- real data

// 3. Every fed token's row of the real table against mlx-lm's embed.npy
//    (float32 run). With float32 scales MLX computes q * s + b with one
//    rounding, as weight_at does, so every value must be bit-exact. Any
//    difference is also reported in units of the group's quantization step.

int run_real() {
    if (!check::have_files({check::weights_path("model.embed_tokens.weight"),
                            check::ref_path("tokens.npy"), check::ref_path("pos0/embed.npy")}) ||
        !check::ref_is_float32()) {
        return check::kSkip;
    }
    const check::QMatrixData table = check::load_qmatrix("model.embed_tokens");
    const QMatrix t = table.view();
    const std::vector<std::int32_t> tokens = check::load_i32(check::ref_path("tokens.npy"));
    const int n_pos = int(tokens.size()) - 1;

    double worst_steps = 0;
    long exact = 0;
    std::vector<float> y(t.cols);
    for (int p = 0; p < n_pos; ++p) {
        const std::vector<float> want =
            check::load_f32(check::ref_path("pos" + std::to_string(p) + "/embed.npy"));
        REQUIRE(int(want.size()) == t.cols);
        embedding(t, tokens[p], y.data());
        for (int i = 0; i < t.cols; ++i) {
            const std::size_t g = std::size_t(tokens[p]) * (t.cols / 128) + i / 128;
            const double step = std::fabs(to_float(t.scales[g]));
            worst_steps = std::fmax(worst_steps, std::fabs(double(y[i]) - want[i]) / step);
            exact += y[i] == want[i];
        }
    }
    std::printf("  %d tokens: %ld/%d values bit-exact, max difference %.3g quantization steps\n",
                n_pos, exact, n_pos * t.cols, worst_steps);
    REQUIRE(exact == long(n_pos) * t.cols);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (check::real_mode(argc, argv)) {
            const int rc = run_real();
            if (rc == 0) std::printf("test_fp_embedding --real: passed\n");
            return rc;
        }
        test_hand_built();
        test_random_table();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_fp_embedding: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("test_fp_embedding: passed\n");
    return 0;
}
