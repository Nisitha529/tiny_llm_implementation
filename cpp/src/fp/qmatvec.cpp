// Float qmatvec. Interface: include/tinyllm/fp/qmatvec.hpp. Math: docs/kernels.md.
//
// Golden reference, so it favours accuracy over speed:
// - Each weight q * s + b is formed in double, where it is exact (a 4-bit
//   code times an 8-bit mantissa, plus another 8-bit mantissa).
// - Each product with x[i] is also exact in double (about 21 x 24 bits).
// - The sum is accumulated in double and rounded to float once, at the end.
// So the only rounding error is the double accumulation, far below anything
// the hw/ model will introduce.
//
// The codes are unpacked here directly (same format as common/qweights.cpp:
// lowest nibble first, groups of 128) rather than through code_at, to avoid a
// function call per weight; test_qmatvec checks the two agree.
#include "tinyllm/fp/qmatvec.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>

namespace tinyllm {
namespace fp {

namespace {
const int kCodesPerWord = 8;
const int kGroupSize = 128;
}  // namespace

void qmatvec(const QMatrix& w, const float* x, float* y) {
    assert(w.cols % kGroupSize == 0);
    const int words_per_row = w.cols / kCodesPerWord;
    const int groups_per_row = w.cols / kGroupSize;

    for (int o = 0; o < w.rows; ++o) {
        const std::uint32_t* codes = w.codes + std::size_t(o) * std::size_t(words_per_row);
        const bf16* scales = w.scales + std::size_t(o) * std::size_t(groups_per_row);
        const bf16* biases = w.biases + std::size_t(o) * std::size_t(groups_per_row);

        double acc = 0;
        for (int g = 0; g < groups_per_row; ++g) {
            const double s = to_float(scales[g]);
            const double b = to_float(biases[g]);
            for (int k = 0; k < kGroupSize; ++k) {
                const int i = g * kGroupSize + k;
                const int q = int((codes[i / kCodesPerWord] >> (4 * (i % kCodesPerWord))) & 0xFu);
                acc += (q * s + b) * double(x[i]);
            }
        }
        y[o] = float(acc);
    }
}

}  // namespace fp
}  // namespace tinyllm
