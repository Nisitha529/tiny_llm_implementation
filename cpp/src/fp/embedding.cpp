// Float embedding. Interface: include/tinyllm/fp/embedding.hpp. Math: docs/kernels.md.
#include "tinyllm/fp/embedding.hpp"

#include <cassert>

namespace tinyllm {
namespace fp {

void embedding(const QMatrix& table, int token, float* y) {
    assert(token >= 0 && token < table.rows);
    // weight_at gives q * s + b rounded once to float, the correctly rounded
    // value. (mx.dequantize rounds twice in bf16; see docs/number_formats.md.)
    for (int i = 0; i < table.cols; ++i) {
        y[i] = weight_at(table, token, i);
    }
}

}  // namespace fp
}  // namespace tinyllm
