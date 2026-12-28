// Shared test helpers. Interface: tests/check.hpp.
#include "check.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "tinyllm/common/npy.hpp"

namespace check {

double max_abs_error(const float* a, const float* b, int n) {
    double worst = 0;
    for (int i = 0; i < n; ++i) {
        const double e = std::fabs(double(a[i]) - double(b[i]));
        if (!(e <= worst)) worst = e;  // keeps a NaN once one appears
    }
    return worst;
}

double max_rel_error(const float* a, const float* b, int n, double floor) {
    double worst = 0;
    for (int i = 0; i < n; ++i) {
        const double denom = std::max(std::fabs(double(b[i])), floor);
        const double e = std::fabs(double(a[i]) - double(b[i])) / denom;
        if (!(e <= worst)) worst = e;
    }
    return worst;
}

std::vector<float> random_vector(int n, std::uint32_t seed, float lo, float hi) {
    std::uint32_t s = seed ? seed : 1;  // xorshift32 must not start at 0
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        const double u = double(s >> 8) / 16777216.0;  // 24 bits -> [0, 1)
        v[i] = float(lo + (double(hi) - lo) * u);
    }
    return v;
}

std::uint32_t float_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

double rms(const float* a, int n) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += double(a[i]) * a[i];
    return std::sqrt(sum / n);
}

double cosine_similarity(const float* a, const float* b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) {
        ab += double(a[i]) * b[i];
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

// ---------------------------------------------------------------- real data

bool real_mode(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--real") == 0) return true;
    }
    return false;
}

std::string repo_path(const std::string& rel) {
    return std::string(TINYLLM_REPO_ROOT) + "/" + rel;
}

std::string weights_path(const std::string& tensor) {
    return repo_path("weights/npy/" + tensor + ".npy");
}

std::string ref_path(const std::string& rel) {
    const char* run = std::getenv("TINYLLM_REF_RUN");
    return repo_path(std::string("reference/data/") + (run && *run ? run : "default") + "/" + rel);
}

bool have_files(std::initializer_list<std::string> paths) {
    for (const std::string& p : paths) {
        if (!std::ifstream(p).good()) {
            std::printf("skipped: missing %s\n"
                        "  (create it with the Phase 0 scripts, see reference/README.md)\n",
                        p.c_str());
            return false;
        }
    }
    return true;
}

namespace {

tinyllm::NpyArray load_typed(const std::string& path, const char* dtype) {
    tinyllm::NpyArray a = tinyllm::read_npy(path);
    if (a.dtype != dtype) {
        throw std::runtime_error(path + ": dtype " + a.dtype + ", expected " + dtype);
    }
    return a;
}

// Copies the raw bytes into a typed vector (memcpy, so no aliasing issues).
template <typename T>
std::vector<T> as_vector(const tinyllm::NpyArray& a) {
    std::vector<T> v(a.data.size() / sizeof(T));
    if (!v.empty()) std::memcpy(v.data(), a.data.data(), v.size() * sizeof(T));
    return v;
}

}  // namespace

std::vector<float> load_f32(const std::string& path) {
    return as_vector<float>(load_typed(path, "<f4"));
}

std::vector<std::int32_t> load_i32(const std::string& path) {
    return as_vector<std::int32_t>(load_typed(path, "<i4"));
}

std::vector<tinyllm::bf16> load_bf16(const std::string& path) {
    return as_vector<tinyllm::bf16>(load_typed(path, "<u2"));
}

int ref_meta_int(const std::string& key) {
    const std::string path = ref_path("meta.json");
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    const std::string tag = "\"" + key + "\":";
    const std::size_t at = text.find(tag);
    if (at == std::string::npos) throw std::runtime_error(path + ": no field " + key);
    return std::atoi(text.c_str() + at + tag.size());
}

std::string ref_meta_string(const std::string& key) {
    const std::string path = ref_path("meta.json");
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    const std::string tag = "\"" + key + "\": \"";
    const std::size_t at = text.find(tag);
    if (at == std::string::npos) return "";
    const std::size_t start = at + tag.size();
    return text.substr(start, text.find('"', start) - start);
}

bool ref_is_float32() {
    const std::string dtype = ref_meta_string("dtype");
    if (dtype == "float32") return true;
    std::printf("skipped: %s is a '%s' run; the fp/ real-data checks need a float32 run\n"
                "  (reference/scripts/dump_reference.py --dtype float32)\n",
                ref_path("").c_str(), dtype.empty() ? "bfloat16" : dtype.c_str());
    return false;
}

tinyllm::QMatrix QMatrixData::view() const {
    return tinyllm::QMatrix{codes.data(), scales.data(), biases.data(), rows, cols};
}

QMatrixData load_qmatrix(const std::string& name) {
    const tinyllm::NpyArray w = load_typed(weights_path(name + ".weight"), "<u4");
    const tinyllm::NpyArray s = load_typed(weights_path(name + ".scales"), "<u2");
    const tinyllm::NpyArray b = load_typed(weights_path(name + ".biases"), "<u2");
    if (w.shape.size() != 2 || s.shape.size() != 2 || s.shape != b.shape ||
        s.shape[0] != w.shape[0] || s.shape[1] * 16 != w.shape[1]) {
        throw std::runtime_error(name + ": inconsistent 4-bit matrix shapes");
    }
    QMatrixData m;
    m.codes = as_vector<std::uint32_t>(w);
    m.scales = as_vector<tinyllm::bf16>(s);
    m.biases = as_vector<tinyllm::bf16>(b);
    m.rows = int(w.shape[0]);
    m.cols = int(w.shape[1] * 8);
    return m;
}

double max_bf16_ulps(const float* got, const float* want, int n) {
    double worst = 0;
    for (int i = 0; i < n; ++i) {
        int e = 0;
        std::frexp(std::fmax(std::fabs(double(want[i])), 1e-38), &e);  // |want| = m * 2^e, m in [0.5, 1)
        const double ulp = std::ldexp(1.0, e - 8);
        const double d = std::fabs(double(got[i]) - double(want[i])) / ulp;
        if (!(d <= worst)) worst = d;
    }
    return worst;
}

double report_error(const char* label, const float* got, const float* want, int n) {
    const double err = max_abs_error(got, want, n) / rms(want, n);
    std::printf("  %-34s max error %.2e x rms, cosine %.8f\n", label, err,
                cosine_similarity(got, want, n));
    return err;
}

}  // namespace check
