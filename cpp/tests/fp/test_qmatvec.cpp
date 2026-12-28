// Tests for fp/qmatvec.hpp.
//
// Without arguments: hand-built and random matrices. With --real: real layer
// weights against mlx-lm's tap points (skipped if the data is missing).
// Any failed check prints file:line and exits with 1.
#include "tinyllm/fp/qmatvec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "check.hpp"
#include "tinyllm/common/bf16.hpp"
#include "tinyllm/fp/vecops.hpp"

using tinyllm::bf16;
using tinyllm::QMatrix;
using tinyllm::to_bf16;
using tinyllm::fp::qmatvec;

namespace {

// ---------------------------------------------------------------- unit

// 1. Hand-built 2 x 256 matrix (2 groups per row), exact results.
//    Row 0: every code 1; group 0 s=1 b=0 (w=1), group 1 s=2 b=1 (w=3).
//    Row 1: code i%16; s=0.5, b=-2 in both groups, so w = 0.5*(i%16) - 2.
void test_hand_built() {
    std::vector<std::uint32_t> codes(2 * 32);
    for (int w = 0; w < 32; ++w) {
        codes[w] = 0x11111111u;
        codes[32 + w] = (w % 2 == 0) ? 0x76543210u : 0xFEDCBA98u;
    }
    const std::vector<bf16> scales = {to_bf16(1.0f), to_bf16(2.0f), to_bf16(0.5f), to_bf16(0.5f)};
    const std::vector<bf16> biases = {to_bf16(0.0f), to_bf16(1.0f), to_bf16(-2.0f), to_bf16(-2.0f)};
    const QMatrix m{codes.data(), scales.data(), biases.data(), 2, 256};

    // x = 1 everywhere: row 0 = 128*1 + 128*3 = 512.
    // Row 1 = 16 repeats of sum_{q=0..15} (0.5q - 2) = 16 * (60 - 32) = 448.
    std::vector<float> x(256, 1.0f);
    float y[2];
    qmatvec(m, x.data(), y);
    REQUIRE(y[0] == 512.0f);
    REQUIRE(y[1] == 448.0f);

    // x = 1 in group 1 only: picks out the second group's scale and bias.
    for (int i = 0; i < 128; ++i) x[i] = 0.0f;
    qmatvec(m, x.data(), y);
    REQUIRE(y[0] == 384.0f);
    REQUIRE(y[1] == 224.0f);
}

// 2. Random matrices of every width the model uses, against a plain double
//    dot product over weight_at. Limit: 1e-6 of sum |w * x| per row.
void test_random(int rows, int cols, std::uint32_t seed) {
    std::vector<std::uint32_t> codes(std::size_t(rows) * cols / 8);
    std::uint32_t s = seed;
    for (std::uint32_t& c : codes) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        c = s;
    }
    const int groups = rows * cols / 128;
    const std::vector<float> fs = check::random_vector(groups, seed + 1, -0.05f, 0.05f);
    const std::vector<float> fb = check::random_vector(groups, seed + 2, -0.4f, 0.4f);
    std::vector<bf16> scales, biases;
    for (float v : fs) scales.push_back(to_bf16(v));
    for (float v : fb) biases.push_back(to_bf16(v));
    const QMatrix m{codes.data(), scales.data(), biases.data(), rows, cols};
    const std::vector<float> x = check::random_vector(cols, seed + 3, -3.0f, 3.0f);

    std::vector<float> y(rows);
    qmatvec(m, x.data(), y.data());
    for (int o = 0; o < rows; ++o) {
        double ref = 0, mag = 0;
        for (int i = 0; i < cols; ++i) {
            const double p = double(tinyllm::weight_at(m, o, i)) * x[i];
            ref += p;
            mag += std::fabs(p);
        }
        REQUIRE_LE(std::fabs(y[o] - ref), 1e-6 * mag + 1e-30);
    }
}

// ---------------------------------------------------------------- real data

struct Projection {
    const char* weight;  // tensor name after "model.layers.N."
    const char* input;   // tap fed in
    const char* output;  // tap expected
};

const Projection kProjections[] = {
    {"self_attn.q_proj", "attn_norm", "q"},
    {"self_attn.k_proj", "attn_norm", "k"},
    {"self_attn.v_proj", "attn_norm", "v"},
    {"self_attn.o_proj", "attn", "o"},
    {"mlp.gate_proj", "mlp_norm", "gate"},
    {"mlp.up_proj", "mlp_norm", "up"},
    {"mlp.down_proj", "act", "down"},
};

// Against mlx-lm's float32 run. Both sides compute the same exact sums; they
// differ only in rounding (fp: double accumulation; MLX: float32).
const double kMaxErrorPerRms = 1e-4;
const double kMinCosine = 0.9999999;

void check_projection(const QMatrix& w, const std::string& in_path, const std::string& out_path,
                      const std::string& label) {
    const std::vector<float> x = check::load_f32(in_path);
    const std::vector<float> want = check::load_f32(out_path);
    REQUIRE(int(x.size()) == w.cols);
    REQUIRE(int(want.size()) == w.rows);
    std::vector<float> y(w.rows);
    qmatvec(w, x.data(), y.data());
    const double err = check::report_error(label.c_str(), y.data(), want.data(), w.rows);
    REQUIRE_LE(err, kMaxErrorPerRms);
    REQUIRE(check::cosine_similarity(y.data(), want.data(), w.rows) >= kMinCosine);
}

int run_real() {
    if (!check::have_files({check::weights_path("model.layers.0.self_attn.q_proj.weight"),
                            check::weights_path("model.embed_tokens.weight"),
                            check::ref_path("tokens.npy"), check::ref_path("meta.json"),
                            check::ref_path("pos0/L00_q.npy")}) ||
        !check::ref_is_float32()) {
        return check::kSkip;
    }
    const std::vector<std::int32_t> tokens = check::load_i32(check::ref_path("tokens.npy"));
    const int n_prompt = check::ref_meta_int("n_prompt");
    const int n_pos = int(tokens.size()) - 1;
    const int positions[] = {0, n_pos - 1};

    // 3a. All 7 projections of the first, a middle and the last layer.
    for (int layer : {0, 13, 27}) {
        char tap[8];
        std::snprintf(tap, sizeof tap, "L%02d_", layer);
        for (const Projection& pr : kProjections) {
            const std::string name = "model.layers." + std::to_string(layer) + "." + pr.weight;
            const check::QMatrixData w = check::load_qmatrix(name);
            for (int p : positions) {
                const std::string dir = "pos" + std::to_string(p) + "/" + tap;
                check_projection(w.view(), check::ref_path(dir + pr.input + ".npy"),
                                 check::ref_path(dir + pr.output + ".npy"),
                                 std::string(tap) + pr.output + " pos" + std::to_string(p));
            }
        }
    }

    // 3b. lm_head: the embedding table reused as the output layer (tied).
    //     final_norm -> logits, and its argmax must be the token mlx-lm chose.
    const check::QMatrixData table = check::load_qmatrix("model.embed_tokens");
    for (int p : {n_prompt - 1, n_pos - 1}) {
        const std::string dir = "pos" + std::to_string(p) + "/";
        check_projection(table.view(), check::ref_path(dir + "final_norm.npy"),
                         check::ref_path(dir + "logits.npy"), "lm_head pos" + std::to_string(p));
        const std::vector<float> x = check::load_f32(check::ref_path(dir + "final_norm.npy"));
        std::vector<float> logits(table.rows);
        qmatvec(table.view(), x.data(), logits.data());
        REQUIRE(tinyllm::fp::argmax(logits.data(), table.rows) == tokens[p + 1]);
    }
    std::printf("  lm_head argmax matches the next token at both positions\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (check::real_mode(argc, argv)) {
            const int rc = run_real();
            if (rc == 0) std::printf("test_fp_qmatvec --real: passed\n");
            return rc;
        }
        test_hand_built();
        test_random(7, 128, 101);
        test_random(9, 1024, 202);
        test_random(5, 2048, 303);
        test_random(4, 3072, 404);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_fp_qmatvec: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("test_fp_qmatvec: passed\n");
    return 0;
}
