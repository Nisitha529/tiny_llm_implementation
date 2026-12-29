// Float rope. Interface: include/tinyllm/fp/rope.hpp. Math: docs/kernels.md.
#include "tinyllm/fp/rope.hpp"

#include <cassert>
#include <cmath>

namespace tinyllm {
namespace fp {

void rope(float* x, int heads, int head_dim, int pos, double theta) {
    assert(heads > 0 && head_dim > 0 && head_dim % 2 == 0 && pos >= 0);
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        // Pair i turns by angle a = pos * theta^(-2i/head_dim). The angle,
        // cos and sin are computed in double, so they stay accurate at large
        // positions (mlx computes the angle in float32, see docs/kernels.md).
        const double a = pos * std::pow(theta, -2.0 * i / head_dim);
        const double c = std::cos(a);
        const double s = std::sin(a);
        // Every head turns by the same angles.
        for (int h = 0; h < heads; ++h) {
            float* v = x + h * head_dim;
            const double x0 = v[i];
            const double x1 = v[i + half];
            v[i] = float(x0 * c - x1 * s);
            v[i + half] = float(x1 * c + x0 * s);
        }
    }
}

}  // namespace fp
}  // namespace tinyllm
