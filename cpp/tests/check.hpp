// Shared test helpers. Definitions: tests/check.cpp.
//
// Macros (they must be macros so they can print __FILE__ and __LINE__):
//   REQUIRE(cond)               fail if cond is false
//   REQUIRE_EQ_HEX(got, want)   fail if two integers / bit patterns differ
//   REQUIRE_LE(got, limit)      fail if got > limit (or got is NaN)
// Each failure prints file:line and exits with 1.
//
// Real-data tests: a test program run with --real compares against the files
// from Phase 0 (weights/npy/ and reference/data/<run>/). Those files are not
// in git, so when one is missing the program returns kSkip and ctest reports
// the test as skipped, not failed. See the tinyllm_real_test() CMake function.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <vector>

#include "tinyllm/common/bf16.hpp"
#include "tinyllm/common/qweights.hpp"

#define REQUIRE(cond) do { \
  if (!(cond)) { \
    std::fprintf (stderr, "%s:%d: REQUIRE (%s) failed.\n", __FILE__, __LINE__, #cond); \
    std::exit (1); \
  } \
}  while (0)

#define REQUIRE_EQ_HEX(got, want) do { \
  unsigned long g_ = (got), w_ = (want); \
  if (g_ != w_) { \
    std::fprintf (stderr, "%s:%d: got 0x%lX, want 0x%lX\n", __FILE__, __LINE__, g_, w_); \
    std::exit (1); \
  } \
} while (0)

// Written as !(g_ <= l_) so that a NaN error also fails.
#define REQUIRE_LE(got, limit) do { \
  double g_ = (got), l_ = (limit); \
  if (!(g_ <= l_)) { \
    std::fprintf (stderr, "%s:%d: %s = %g, limit %g\n", __FILE__, __LINE__, #got, g_, l_); \
    std::exit (1); \
  } \
} while (0)

namespace check {

// Largest |a[i] - b[i]|.
double max_abs_error(const float* a, const float* b, int n);

// Largest |a[i] - b[i]| / max(|b[i]|, floor). b is the reference.
double max_rel_error(const float* a, const float* b, int n, double floor = 1e-6);

// n repeatable uniform values in [lo, hi). Uses its own xorshift32 generator,
// so the numbers are the same on every compiler and machine.
std::vector<float> random_vector(int n, std::uint32_t seed, float lo, float hi);

// The 32 bits of a float.
std::uint32_t float_bits(float f);

// Root mean square of a[0..n-1].
double rms(const float* a, int n);

// a.b / (|a| |b|). 1 means the same direction.
double cosine_similarity(const float* a, const float* b, int n);

// ---------------------------------------------------------------- real data

// Return code that ctest reports as "skipped" (SKIP_RETURN_CODE).
const int kSkip = 77;

// True if the program was started with --real.
bool real_mode(int argc, char** argv);

// <repo>/<rel>.
std::string repo_path(const std::string& rel);

// <repo>/weights/npy/<tensor>.npy, e.g. weights_path("model.norm.weight").
std::string weights_path(const std::string& tensor);

// <repo>/reference/data/<run>/<rel>. run is $TINYLLM_REF_RUN, or "default".
std::string ref_path(const std::string& rel);

// True if every file exists. Otherwise prints the first missing one, with a
// hint to run the Phase 0 scripts, and returns false.
bool have_files(std::initializer_list<std::string> paths);

// Read an .npy file of the given type. Throws std::runtime_error on a wrong
// dtype. load_bf16 expects "<u2" (raw BF16 bits).
std::vector<float> load_f32(const std::string& path);
std::vector<std::int32_t> load_i32(const std::string& path);
std::vector<tinyllm::bf16> load_bf16(const std::string& path);

// An integer field of reference/data/<run>/meta.json, e.g. "n_prompt".
int ref_meta_int(const std::string& key);

// A string field of meta.json, e.g. ref_meta_string("dtype") -> "float32".
std::string ref_meta_string(const std::string& key);

// The real-data checks of cpp/src/fp compare against a float32 reference run
// (dump_reference.py --dtype float32, the default). True if the run is one;
// otherwise prints why and returns false (the caller then returns kSkip).
bool ref_is_float32();

// A 4-bit matrix loaded from weights/npy/, owning its arrays.
struct QMatrixData {
    std::vector<std::uint32_t> codes;
    std::vector<tinyllm::bf16> scales;
    std::vector<tinyllm::bf16> biases;
    int rows = 0;
    int cols = 0;
    tinyllm::QMatrix view() const;
};

// Loads <name>.weight, <name>.scales and <name>.biases, and checks their
// dtypes and shapes agree. name is e.g. "model.layers.0.self_attn.q_proj".
QMatrixData load_qmatrix(const std::string& name);

// Largest |got[i] - want[i]| in units of want[i]'s BF16 ulp (the gap between
// neighbouring bf16 values near want[i]: 2^(e-7) for want = 1.m x 2^e). Suits
// elementwise kernels whose reference output was rounded to bf16.
double max_bf16_ulps(const float* got, const float* want, int n);

// Prints one line comparing got with want (the reference):
//   <label>: max error <e> x rms, cosine <c>
// and returns the max error divided by rms(want).
double report_error(const char* label, const float* got, const float* want, int n);

}  // namespace check
