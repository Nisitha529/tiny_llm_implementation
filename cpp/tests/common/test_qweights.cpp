// Tests for common/qweights.hpp (code_at and weight_at).
//
// Uses a hand-built 2 x 256 matrix: 32 code words and 2 groups per row.
// These checks confirm the code matches the documented format; whether the
// documented format matches the real checkpoint is checked later against
// mx.dequantize (fp/embedding real-data test).
// Any failed check prints file:line and exits with 1.
#include "tinyllm/common/qweights.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

#include "check.hpp"

using tinyllm::bf16;
using tinyllm::code_at;
using tinyllm::QMatrix;
using tinyllm::to_bf16;
using tinyllm::weight_at;

namespace {

const int kRows = 2;
const int kCols = 256;
const int kWordsPerRow = kCols / 8;     // 32
const int kGroupsPerRow = kCols / 128;  // 2

// Owns the arrays a QMatrix points into.
struct TestMatrix {
    std::vector<std::uint32_t> codes = std::vector<std::uint32_t>(kRows * kWordsPerRow, 0);
    std::vector<bf16> scales = std::vector<bf16>(kRows * kGroupsPerRow, to_bf16(1.0f));
    std::vector<bf16> biases = std::vector<bf16>(kRows * kGroupsPerRow, to_bf16(0.0f));

    QMatrix view() const {
        return QMatrix{codes.data(), scales.data(), biases.data(), kRows, kCols};
    }
    void set_code(int row, int col, int code) {
        std::uint32_t& w = codes[row * kWordsPerRow + col / 8];
        const int shift = 4 * (col % 8);
        w = (w & ~(0xFu << shift)) | (std::uint32_t(code) << shift);
    }
    void set_group(int row, int group, float scale, float bias) {
        scales[row * kGroupsPerRow + group] = to_bf16(scale);
        biases[row * kGroupsPerRow + group] = to_bf16(bias);
    }
};

// 1. Nibble order: lowest nibble is the lowest column.
void test_nibble_order() {
    TestMatrix t;
    t.codes[0] = 0x76543210u;
    t.codes[1] = 0xFEDCBA98u;
    const QMatrix m = t.view();
    for (int col = 0; col < 16; ++col) REQUIRE_EQ_HEX(code_at(m, 0, col), col);
    for (int col = 16; col < kCols; ++col) REQUIRE_EQ_HEX(code_at(m, 0, col), 0);
}

// 2. Columns 127 and 128 sit in different groups.
void test_group_boundary() {
    TestMatrix t;
    t.set_code(0, 127, 3);
    t.set_code(0, 128, 3);
    t.set_group(0, 0, 1.0f, 0.0f);
    t.set_group(0, 1, 2.0f, 0.0f);
    const QMatrix m = t.view();
    REQUIRE(weight_at(m, 0, 127) == 3.0f);
    REQUIRE(weight_at(m, 0, 128) == 6.0f);
}

// 3. Row 1 uses its own words, scales and biases, never row 0's.
void test_row_stride() {
    TestMatrix t;
    for (int col = 0; col < kCols; ++col) {
        t.set_code(0, col, 1);
        t.set_code(1, col, (col * 7) % 16);
    }
    t.set_group(0, 0, 100.0f, 100.0f);
    t.set_group(0, 1, 100.0f, 100.0f);
    t.set_group(1, 0, 0.25f, -1.0f);
    t.set_group(1, 1, 0.5f, 2.0f);
    const QMatrix m = t.view();
    for (int col = 0; col < kCols; ++col) {
        const int code = (col * 7) % 16;
        REQUIRE_EQ_HEX(code_at(m, 1, col), code);
        const float want = col < 128 ? code * 0.25f - 1.0f : code * 0.5f + 2.0f;
        REQUIRE(weight_at(m, 1, col) == want);
    }
}

// 4. The formula on a hand value: code 15, scale 0.5, bias -4 -> 3.5.
void test_formula() {
    TestMatrix t;
    t.set_code(1, 200, 15);
    t.set_group(1, 1, 0.5f, -4.0f);
    REQUIRE(weight_at(t.view(), 1, 200) == 3.5f);
}

// 5. Every code value 0..15, with a negative scale (allowed by the format).
void test_all_codes() {
    TestMatrix t;
    for (int c = 0; c < 16; ++c) t.set_code(0, 8 * c + 5, c);  // one per word, nibble 5
    t.set_group(0, 0, -0.125f, 0.75f);
    const QMatrix m = t.view();
    for (int c = 0; c < 16; ++c) {
        REQUIRE_EQ_HEX(code_at(m, 0, 8 * c + 5), c);
        REQUIRE(weight_at(m, 0, 8 * c + 5) == c * -0.125f + 0.75f);
    }
}

}  // namespace

int main() {
    test_nibble_order();
    test_group_boundary();
    test_row_stride();
    test_formula();
    test_all_codes();
    std::printf("test_qweights: passed\n");
    return 0;
}
