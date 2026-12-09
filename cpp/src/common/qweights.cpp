// 4-bit matrix helpers. Interface: include/tinyllm/common/qweights.hpp.
//
// Element (row, col) of a [rows, cols] matrix:
//   word  = row * (cols / 8)   + col / 8      index into codes
//   shift = 4 * (col % 8)                     lowest nibble = lowest column
//   group = row * (cols / 128) + col / 128    index into scales and biases
//   value = code * scale[group] + bias[group]
#include "tinyllm/common/qweights.hpp"

#include <cassert>
#include <cstddef>

namespace tinyllm {

namespace {

const int kCodesPerWord = 8;
const int kGroupSize = 128;

void check_index(const QMatrix& m, int row, int col) {
    // Compiled out in Release builds (NDEBUG); active in Debug.
    assert(m.cols % kGroupSize == 0);
    assert(row >= 0 && row < m.rows);
    assert(col >= 0 && col < m.cols);
    (void)m;
    (void)row;
    (void)col;
}

std::size_t group_index(const QMatrix& m, int row, int col) {
    return std::size_t(row) * std::size_t(m.cols / kGroupSize) + std::size_t(col / kGroupSize);
}

}  // namespace

int code_at(const QMatrix& m, int row, int col) {
    check_index(m, row, col);
    const std::size_t word =
        std::size_t(row) * std::size_t(m.cols / kCodesPerWord) + std::size_t(col / kCodesPerWord);
    const int shift = 4 * (col % kCodesPerWord);
    return int((m.codes[word] >> shift) & 0xFu);
}

float weight_at(const QMatrix& m, int row, int col) {
    const std::size_t g = group_index(m, row, col);
    const float scale = to_float(m.scales[g]);
    const float bias = to_float(m.biases[g]);
    // code * scale is exact in float (4 bits x 8-bit mantissa); only + bias rounds.
    return float(code_at(m, row, col)) * scale + bias;
}

}  // namespace tinyllm
