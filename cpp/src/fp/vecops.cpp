// Float vecops. Interface: include/tinyllm/fp/vecops.hpp. Math: docs/kernels.md.
#include "tinyllm/fp/vecops.hpp"

#include <cassert>
#include <cmath>

namespace tinyllm {
namespace fp {

void residual_add(float* x, const float* y, int n) {
    // One float rounding per element: the correctly rounded sum.
    for (int i = 0; i < n; ++i) {
        x[i] += y[i];
    }
}

int argmax(const float* x, int n) {
    assert(n > 0);
    int best = 0;
    for (int i = 1; i < n; ++i) {
        // Strictly greater, so on a tie the lowest index stays. A NaN never
        // wins; if x[0] is NaN, the first non-NaN value replaces it.
        if (x[i] > x[best] || (std::isnan(x[best]) && !std::isnan(x[i]))) {
            best = i;
        }
    }
    return best;
}

}  // namespace fp
}  // namespace tinyllm
