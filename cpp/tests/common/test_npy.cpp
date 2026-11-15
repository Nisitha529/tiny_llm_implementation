// Tests for common/npy.hpp (read_npy and write_npy).
//
// The files in tests/data/ were written by numpy (tests/data/make_npy_fixtures.py),
// so the reader is checked against the real format. Temporary files are written
// to the current folder (ctest runs tests inside the build folder) and removed.
// Any failed check prints file:line and exits with 1.
#include "tinyllm/common/npy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"

using tinyllm::NpyArray;
using tinyllm::read_npy;
using tinyllm::write_npy;

namespace {

std::string data_path(const std::string& name) {
    return std::string(TINYLLM_TEST_DATA) + "/" + name;
}

std::vector<std::uint8_t> file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f.good());
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(f),
                                     std::istreambuf_iterator<char>());
}

void write_bytes(const std::string& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    REQUIRE(f.good());
}

// Element i of the data, read as a little-endian value of type T.
template <typename T>
T element(const NpyArray& a, int i) {
    T v;
    std::memcpy(&v, a.data.data() + std::size_t(i) * sizeof(T), sizeof(T));
    return v;
}

// True if fn() throws std::runtime_error.
template <typename F>
bool throws_runtime_error(F fn) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

// 1. Files written by numpy: dtype, shape and values come out right.
void test_read_numpy_files() {
    {
        const NpyArray a = read_npy(data_path("f4_3x4.npy"));  // arange(12).reshape(3, 4)
        REQUIRE(a.dtype == "<f4");
        REQUIRE(a.shape == (std::vector<std::int64_t>{3, 4}));
        REQUIRE(a.data.size() == 48);
        for (int i = 0; i < 12; ++i) REQUIRE(element<float>(a, i) == float(i));
    }
    {
        const NpyArray a = read_npy(data_path("u2_5.npy"));  // raw BF16 bit patterns
        REQUIRE(a.dtype == "<u2");
        REQUIRE(a.shape == (std::vector<std::int64_t>{5}));
        const std::uint16_t want[] = {0x3F80, 0x4049, 0x7FC0, 0x0000, 0xFFFF};
        for (int i = 0; i < 5; ++i) REQUIRE_EQ_HEX(element<std::uint16_t>(a, i), want[i]);
    }
    {
        const NpyArray a = read_npy(data_path("u4_2x3.npy"));  // like packed 4-bit codes
        REQUIRE(a.dtype == "<u4");
        REQUIRE(a.shape == (std::vector<std::int64_t>{2, 3}));
        const std::uint32_t want[] = {0x76543210, 1, 0xFFFFFFFF, 0, 2, 3};
        for (int i = 0; i < 6; ++i) REQUIRE_EQ_HEX(element<std::uint32_t>(a, i), want[i]);
    }
    {
        const NpyArray a = read_npy(data_path("u1_4.npy"));  // one-byte type: '|' not '<'
        REQUIRE(a.dtype == "|u1");
        REQUIRE(a.shape == (std::vector<std::int64_t>{4}));
        REQUIRE(a.data == (std::vector<std::uint8_t>{1, 2, 3, 4}));
    }
    {
        const NpyArray a = read_npy(data_path("f4_scalar.npy"));  // shape () = 1 element
        REQUIRE(a.dtype == "<f4");
        REQUIRE(a.shape.empty());
        REQUIRE(a.data.size() == 4);
        REQUIRE(element<float>(a, 0) == 2.5f);
    }
    {
        const NpyArray a = read_npy(data_path("f4_v2.npy"));  // version 2.0, 4-byte length
        REQUIRE(a.dtype == "<f4");
        REQUIRE(a.shape == (std::vector<std::int64_t>{3}));
        for (int i = 0; i < 3; ++i) REQUIRE(element<float>(a, i) == float(i + 1));
    }
}

// 2. write_npy produces the same bytes numpy does (all version 1.0 files).
void test_write_matches_numpy() {
    const char* names[] = {"f4_3x4.npy", "u2_5.npy", "u4_2x3.npy", "u1_4.npy", "f4_scalar.npy"};
    const std::string tmp = "test_npy_tmp_same.npy";
    for (const char* name : names) {
        write_npy(tmp, read_npy(data_path(name)));
        REQUIRE(file_bytes(tmp) == file_bytes(data_path(name)));
    }
    std::remove(tmp.c_str());
}

// 3. Round trip of a bigger array with every byte value in it.
void test_round_trip() {
    NpyArray a;
    a.dtype = "<u2";
    a.shape = {7, 129};
    a.data.resize(7 * 129 * 2);
    for (std::size_t i = 0; i < a.data.size(); ++i) a.data[i] = std::uint8_t(i * 37 + 11);

    const std::string tmp = "test_npy_tmp_round.npy";
    write_npy(tmp, a);
    const NpyArray b = read_npy(tmp);
    REQUIRE(b.dtype == a.dtype);
    REQUIRE(b.shape == a.shape);
    REQUIRE(b.data == a.data);

    // numpy pads the start of the data to a multiple of 64 bytes.
    REQUIRE(file_bytes(tmp).size() % 64 == (a.data.size() % 64));
    std::remove(tmp.c_str());
}

// 4. Bad files and bad arrays throw std::runtime_error.
void test_errors() {
    const std::string tmp = "test_npy_tmp_bad.npy";
    const std::vector<std::uint8_t> good = file_bytes(data_path("f4_3x4.npy"));

    // Missing file.
    REQUIRE(throws_runtime_error([] { read_npy("no_such_file.npy"); }));

    // Wrong magic.
    std::vector<std::uint8_t> bad = good;
    bad[1] = 'X';
    write_bytes(tmp, bad);
    REQUIRE(throws_runtime_error([&] { read_npy(tmp); }));

    // Data one byte short.
    bad = good;
    bad.pop_back();
    write_bytes(tmp, bad);
    REQUIRE(throws_runtime_error([&] { read_npy(tmp); }));

    // One byte too many.
    bad = good;
    bad.push_back(0);
    write_bytes(tmp, bad);
    REQUIRE(throws_runtime_error([&] { read_npy(tmp); }));

    // Cut off inside the header.
    bad.assign(good.begin(), good.begin() + 20);
    write_bytes(tmp, bad);
    REQUIRE(throws_runtime_error([&] { read_npy(tmp); }));

    // Big-endian dtype: change '<f4' to '>f4' in the header.
    bad = good;
    const std::string text(bad.begin(), bad.end());
    bad[text.find("'<f4'") + 1] = '>';
    write_bytes(tmp, bad);
    REQUIRE(throws_runtime_error([&] { read_npy(tmp); }));

    // Column-major array (written by numpy with fortran_order True).
    REQUIRE(throws_runtime_error([] { read_npy(data_path("f4_fortran.npy")); }));

    // write_npy: data size that doesn't match the shape.
    NpyArray wrong;
    wrong.dtype = "<f4";
    wrong.shape = {3};
    wrong.data.resize(8);
    REQUIRE(throws_runtime_error([&] { write_npy(tmp, wrong); }));

    std::remove(tmp.c_str());
}

}  // namespace

int main() {
    try {
        test_read_numpy_files();
        test_write_matches_numpy();
        test_round_trip();
        test_errors();
    } catch (const std::exception& e) {
        // A read or write that should have worked threw instead.
        std::fprintf(stderr, "test_npy: unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("test_npy: passed\n");
    return 0;
}
