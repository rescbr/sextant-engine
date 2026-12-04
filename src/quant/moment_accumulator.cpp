#include "quant/moment_accumulator.hpp"

#include "sextant/error.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>

namespace sextant {

namespace {
constexpr uint32_t kMomentMagic = 0x534D4D51;  // "SQMM"
constexpr uint32_t kMomentVersion = 1;
}  // namespace

MomentAccumulator::MomentAccumulator(Dim dim) : dim_(dim) {
    if (dim_ == 0) {
        throw Error(ErrorCode::InvalidParam,
                    "MomentAccumulator: dim must be > 0");
    }
    sx_.assign(dim_, 0.0);
    // a = 0 contributes dim entries, a = dim-1 contributes 1.
    sxx_.assign(size_t(dim_) * (size_t(dim_) + 1) / 2, 0.0);
}

void MomentAccumulator::add_one(const float* x, double sign) {
    size_t idx = 0;
    for (uint32_t a = 0; a < dim_; ++a) {
        const double xa = static_cast<double>(x[a]);
        sx_[a] += sign * xa;
        const double sxa = sign * xa;
        // Unit stride over b: the compiler vectorizes this FMA loop.
        for (uint32_t b = a; b < dim_; ++b) sxx_[idx++] += sxa * static_cast<double>(x[b]);
    }
}

void MomentAccumulator::add(const float* x) {
    add_one(x, 1.0);
    ++n_;
}

void MomentAccumulator::subtract(const float* x) {
    if (n_ == 0) {
        throw Error(ErrorCode::InvalidParam,
                    "MomentAccumulator::subtract: no vectors to remove");
    }
    add_one(x, -1.0);
    --n_;
}

void MomentAccumulator::add_block(const float* rows, uint64_t n, uint32_t threads) {
    if (threads <= 1 || n < 2) {
        for (uint64_t i = 0; i < n; ++i) add(rows + size_t(i) * dim_);
        return;
    }
    const uint32_t nt = static_cast<uint32_t>(
        std::min<uint64_t>(threads, n));
    std::vector<MomentAccumulator> parts;
    parts.reserve(nt);
    for (uint32_t t = 0; t < nt; ++t) parts.emplace_back(dim_);
    std::vector<std::thread> ts;
    const uint64_t per = (n + nt - 1) / nt;
    for (uint32_t t = 0; t < nt; ++t) {
        const uint64_t a = t * per, b = std::min(n, a + per);
        if (a >= b) break;
        ts.emplace_back([&, a, b, t] {
            for (uint64_t i = a; i < b; ++i) parts[t].add(rows + size_t(i) * dim_);
        });
    }
    for (auto& th : ts) th.join();
    for (const auto& p : parts) merge(p);
}

void MomentAccumulator::merge(const MomentAccumulator& other) {
    if (other.dim_ != dim_) {
        throw Error(ErrorCode::InvalidParam,
                    "MomentAccumulator::merge: dimension mismatch");
    }
    n_ += other.n_;
    for (size_t i = 0; i < sx_.size(); ++i) sx_[i] += other.sx_[i];
    for (size_t i = 0; i < sxx_.size(); ++i) sxx_[i] += other.sxx_[i];
}

void MomentAccumulator::sum_xx(std::vector<double>& out) const {
    out.assign(size_t(dim_) * dim_, 0.0);
    size_t idx = 0;
    for (uint32_t a = 0; a < dim_; ++a)
        for (uint32_t b = a; b < dim_; ++b) {
            out[size_t(a) * dim_ + b] = sxx_[idx];
            out[size_t(b) * dim_ + a] = sxx_[idx];
            ++idx;
        }
}

std::vector<double> MomentAccumulator::covariance() const {
    std::vector<double> cov;
    if (n_ == 0) return cov;
    sum_xx(cov);
    const double inv_n = 1.0 / static_cast<double>(n_);
    for (uint32_t a = 0; a < dim_; ++a) {
        const double ma = sx_[a] * inv_n;
        for (uint32_t b = 0; b < dim_; ++b)
            cov[size_t(a) * dim_ + b] =
                cov[size_t(a) * dim_ + b] * inv_n - ma * (sx_[b] * inv_n);
    }
    return cov;
}

std::vector<double> MomentAccumulator::mean() const {
    std::vector<double> m(dim_, 0.0);
    if (n_ == 0) return m;
    const double inv_n = 1.0 / static_cast<double>(n_);
    for (uint32_t a = 0; a < dim_; ++a) m[a] = sx_[a] * inv_n;
    return m;
}

void MomentAccumulator::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw Error(ErrorCode::IoError, "cannot create moments " + path);
    const uint32_t pad = 0;
    f.write(reinterpret_cast<const char*>(&kMomentMagic), 4);
    f.write(reinterpret_cast<const char*>(&kMomentVersion), 4);
    f.write(reinterpret_cast<const char*>(&dim_), 4);
    f.write(reinterpret_cast<const char*>(&pad), 4);
    f.write(reinterpret_cast<const char*>(&n_), 8);
    f.write(reinterpret_cast<const char*>(sx_.data()),
            std::streamsize(sx_.size()) * 8);
    f.write(reinterpret_cast<const char*>(sxx_.data()),
            std::streamsize(sxx_.size()) * 8);
    f.flush();
    if (!f) throw Error(ErrorCode::IoError, "short write on moments " + path);
}

MomentAccumulator MomentAccumulator::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw Error(ErrorCode::IoError, "cannot open moments " + path);
    uint32_t magic = 0, version = 0, dim = 0, pad = 0;
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&version), 4);
    f.read(reinterpret_cast<char*>(&dim), 4);
    f.read(reinterpret_cast<char*>(&pad), 4);
    f.read(reinterpret_cast<char*>(&n), 8);
    if (!f || magic != kMomentMagic || version != kMomentVersion || dim == 0) {
        throw Error(ErrorCode::CorruptIndex,
                    "not an SQMM v1 moments file: " + path);
    }
    MomentAccumulator m(dim);
    f.read(reinterpret_cast<char*>(m.sx_.data()),
           std::streamsize(m.sx_.size()) * 8);
    f.read(reinterpret_cast<char*>(m.sxx_.data()),
           std::streamsize(m.sxx_.size()) * 8);
    if (!f) throw Error(ErrorCode::CorruptIndex, "truncated moments " + path);
    m.n_ = n;
    return m;
}

}  // namespace sextant
