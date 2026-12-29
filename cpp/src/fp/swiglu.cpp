// Float swiglu. Interface: include/tinyllm/fp/swiglu.hpp. Math: docs/kernels.md.
#include "tinyllm/fp/swiglu.hpp"

#include <cmath>

namespace tinyllm {
namespace fp {

void swiglu(const float* gate, const float* up, float* y, int n) {
    for (int i = 0; i < n; ++i) {
        // Read both inputs before writing y[i], so y may alias gate or up.
        const double g = gate[i];
        const double u = up[i];
        // silu(g) = g / (1 + e^-g), in double, rounded to float once at the
        // end. For very negative g, e^-g overflows to +inf and the quotient
        // goes to 0, which is the correct limit.
        y[i] = float(g / (1.0 + std::exp(-g)) * u);
    }
}

}  // namespace fp
}  // namespace tinyllm
