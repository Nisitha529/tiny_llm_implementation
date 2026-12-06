// .npy reader and writer. Interface: include/tinyllm/common/npy.hpp.
//
// File layout (format versions 1.0, 2.0 and 3.0):
//   bytes 0-5   magic "\x93NUMPY"
//   byte  6     major version (1, 2 or 3)
//   byte  7     minor version (0)
//   then        header length, little-endian: 2 bytes for v1, 4 bytes for v2/v3
//   then        header text, a Python dict literal ending in '\n', e.g.
//               {'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }
//   then        the array bytes in C order, exactly count(shape) * item size
//
// The data bytes are copied as they are. Turning them into float, bf16 or
// uint32 is up to the caller.
#include "tinyllm/common/npy.hpp"

#include <fstream>
#include <stdexcept>

namespace tinyllm {

namespace {

  const char kMagic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
  const std::size_t kAlign = 64;  // numpy pads magic + length + header to this

  [[noreturn]] void fail(const std::string& path, const std::string& why) {
    throw std::runtime_error("npy: " + path + ": " + why);
  }

  // "<f4" -> 4, "<u2" -> 2, "|u1" -> 1. Throws for big-endian or unknown text.
  std::size_t item_size(const std::string& path, const std::string& dtype) {
    if (dtype.size() < 3) fail(path, "bad dtype '" + dtype + "'");
    if (dtype[0] == '>') fail(path, "big-endian dtype '" + dtype + "' not supported");
    if (dtype[0] != '<' && dtype[0] != '|') fail(path, "bad dtype '" + dtype + "'");
    std::size_t size = 0;
    for (std::size_t i = 2; i < dtype.size(); ++i) {
        const char c = dtype[i];
        if (c < '0' || c > '9') fail(path, "bad dtype '" + dtype + "'");
        size = size * 10 + std::size_t(c - '0');
    }
    if (size == 0) fail(path, "bad dtype '" + dtype + "'");
    return size;
  }

// Number of elements. {3, 4} -> 12, {} (a scalar) -> 1.
std::int64_t element_count(const std::vector<std::int64_t>& shape) {
    std::int64_t n = 1;
    for (std::int64_t d : shape) n *= d;
    return n;
}

// "(3, 4)" -> {3, 4}, "(3,)" -> {3}, "()" -> {}.
std::vector<std::int64_t> parse_shape(const std::string& path, const std::string& text) {
    std::vector<std::int64_t> shape;
    std::int64_t num = 0;
    bool in_number = false;
    for (char c : text) {
        if (c >= '0' && c <= '9') {
            num = num * 10 + (c - '0');
            in_number = true;
        } else if (c == ',' || c == ')') {
            if (in_number) shape.push_back(num);
            num = 0;
            in_number = false;
        } else if (c != ' ' && c != '(') {
            fail(path, "bad shape '" + text + "'");
        }
    }
    return shape;
}

// {3, 4} -> "(3, 4)", {3} -> "(3,)", {} -> "()". Same text numpy writes.
std::string shape_to_text(const std::vector<std::int64_t>& shape) {
    std::string s = "(";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) s += ", ";
        s += std::to_string(shape[i]);
    }
    if (shape.size() == 1) s += ",";
    s += ")";
    return s;
}

// The text right after "'key':" in the header, with leading spaces skipped.
std::string after_key(const std::string& path, const std::string& header,
                      const std::string& key) {
    const std::string tag = "'" + key + "':";
    const std::size_t at = header.find(tag);
    if (at == std::string::npos) fail(path, "header has no '" + key + "'");
    std::size_t i = at + tag.size();
    while (i < header.size() && header[i] == ' ') ++i;
    return header.substr(i);
}

}  // namespace

NpyArray read_npy(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail(path, "cannot open");

    // Total file size, to check the data length before allocating.
    f.seekg(0, std::ios::end);
    const std::streamoff file_size = f.tellg();
    f.seekg(0, std::ios::beg);

    // 1. Magic and version.
    unsigned char pre[8];
    if (!f.read(reinterpret_cast<char*>(pre), 8)) fail(path, "too short for an npy file");
    for (int i = 0; i < 6; ++i) {
        if (char(pre[i]) != kMagic[i]) fail(path, "not an npy file (bad magic)");
    }
    const int major = pre[6];
    if (major < 1 || major > 3) fail(path, "unsupported version " + std::to_string(major));

    // 2. Header length, little-endian, 2 or 4 bytes.
    std::size_t header_len = 0;
    std::streamoff prefix = 0;
    if (major == 1) {
        unsigned char b[2];
        if (!f.read(reinterpret_cast<char*>(b), 2)) fail(path, "truncated header length");
        header_len = std::size_t(b[0]) | (std::size_t(b[1]) << 8);
        prefix = 10;
    } else {
        unsigned char b[4];
        if (!f.read(reinterpret_cast<char*>(b), 4)) fail(path, "truncated header length");
        header_len = std::size_t(b[0]) | (std::size_t(b[1]) << 8) |
                     (std::size_t(b[2]) << 16) | (std::size_t(b[3]) << 24);
        prefix = 12;
    }
    if (std::streamoff(header_len) > file_size - prefix) fail(path, "truncated header");

    // 3. Header text.
    std::string header(header_len, ' ');
    if (!f.read(&header[0], std::streamsize(header_len))) fail(path, "truncated header");

    // 4. The three fields.
    NpyArray a;
    const std::string descr = after_key(path, header, "descr");
    if (descr.empty() || descr[0] != '\'') fail(path, "bad 'descr'");
    const std::size_t close = descr.find('\'', 1);
    if (close == std::string::npos) fail(path, "bad 'descr'");
    a.dtype = descr.substr(1, close - 1);
    const std::size_t isize = item_size(path, a.dtype);

    const std::string order = after_key(path, header, "fortran_order");
    if (order.compare(0, 5, "False") != 0) fail(path, "fortran_order arrays not supported");

    const std::string shape = after_key(path, header, "shape");
    const std::size_t end = shape.find(')');
    if (shape.empty() || shape[0] != '(' || end == std::string::npos) fail(path, "bad 'shape'");
    a.shape = parse_shape(path, shape.substr(0, end + 1));

    // 5. Data: must fill the rest of the file exactly.
    const std::int64_t bytes = element_count(a.shape) * std::int64_t(isize);
    const std::streamoff left = file_size - prefix - std::streamoff(header_len);
    if (left < bytes) fail(path, "truncated data");
    if (left > bytes) fail(path, "extra bytes after data");
    a.data.resize(std::size_t(bytes));
    if (bytes > 0 && !f.read(reinterpret_cast<char*>(a.data.data()), std::streamsize(bytes))) {
        fail(path, "truncated data");
    }
    return a;
}

void write_npy(const std::string& path, const NpyArray& a) {
    const std::size_t isize = item_size(path, a.dtype);
    if (a.data.size() != std::size_t(element_count(a.shape)) * isize) {
        fail(path, "data size does not match dtype and shape");
    }

    // Header text, padded with spaces so 10 + length is a multiple of 64,
    // ending in '\n'. This is exactly what numpy writes for version 1.0.
    std::string header = "{'descr': '" + a.dtype + "', 'fortran_order': False, 'shape': " +
                         shape_to_text(a.shape) + ", }";
    while ((10 + header.size() + 1) % kAlign != 0) header += ' ';
    header += '\n';
    if (header.size() > 0xFFFF) fail(path, "header too long for version 1.0");

    std::ofstream f(path, std::ios::binary);
    if (!f) fail(path, "cannot create");
    const char pre[10] = {kMagic[0], kMagic[1], kMagic[2], kMagic[3], kMagic[4], kMagic[5],
                          1, 0,
                          char(header.size() & 0xFF), char(header.size() >> 8)};
    f.write(pre, 10);
    f.write(header.data(), std::streamsize(header.size()));
    f.write(reinterpret_cast<const char*>(a.data.data()), std::streamsize(a.data.size()));
    if (!f) fail(path, "write failed");
}

}  // namespace tinyllm
