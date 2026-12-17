#pragma once
// FastEnhancer AX650 C++ runtime: host STFT/ISTFT + overlap-add, NPU core axmodel.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "ax_model.hpp"

namespace fe {

struct ModelConfig {
    std::string name;
    std::string dir;
    std::string file;
    std::string stft;
    int hop = 0, delay = 0, nfft = 1024, nb = 512;
    std::vector<std::array<int, 2>> cache_shapes;
};

inline bool load_models_conf(const std::string& dir, const std::string& wanted, ModelConfig& out) {
    std::string path = dir + "/models.conf";
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        return false;
    }
    bool in_wanted = false, found = false;
    std::string line;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        if (line.front() == '[') {
            auto pos = line.find(']');
            if (pos == std::string::npos) continue;
            std::string name = line.substr(1, pos - 1);
            in_wanted = (name == wanted);
            if (in_wanted) {
                found = true;
                out = ModelConfig{};
                out.name = name;
                out.dir = dir;
            }
            continue;
        }
        if (!in_wanted) continue;
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        if (k == "file") out.file = v;
        else if (k == "stft") out.stft = v;
        else if (k == "hop") out.hop = std::stoi(v);
        else if (k == "delay") out.delay = std::stoi(v);
        else if (k == "nfft") out.nfft = std::stoi(v);
        else if (k == "nb") out.nb = std::stoi(v);
        else if (k == "cache") {
            auto x = v.find('x');
            if (x != std::string::npos)
                out.cache_shapes.push_back({std::stoi(v.substr(0, x)), std::stoi(v.substr(x + 1))});
        }
    }
    if (!found) {
        std::fprintf(stderr, "model '%s' not found in %s\n", wanted.c_str(), path.c_str());
        return false;
    }
    return true;
}

class FastEnhancer {
public:
    bool init(const ModelConfig& cfg) {
        cfg_ = cfg;
        n_ = cfg.nfft;
        hop_ = cfg.hop;
        delay_ = cfg.delay;
        nb_ = cfg.nb;
        k_ = static_cast<int>(cfg.cache_shapes.size());
        std::string stft_path = cfg.dir + "/" + cfg.stft;
        std::ifstream sf(stft_path, std::ios::binary | std::ios::ate);
        if (!sf) {
            std::fprintf(stderr, "cannot open stft asset %s\n", stft_path.c_str());
            return false;
        }
        const size_t sz = static_cast<size_t>(sf.tellg());
        if (sz != static_cast<size_t>(2 * n_) * sizeof(float)) {
            std::fprintf(stderr, "bad stft asset size %zu (expected %zu)\n", sz,
                         static_cast<size_t>(2 * n_) * sizeof(float));
            return false;
        }
        sf.seekg(0);
        window_.resize(n_);
        window_istft_.resize(n_);
        sf.read(reinterpret_cast<char*>(window_.data()), n_ * sizeof(float));
        sf.read(reinterpret_cast<char*>(window_istft_.data()), n_ * sizeof(float));

        std::string model_path = cfg.dir + "/" + cfg.file;
        if (!core_.load(model_path)) return false;
        in_comp_ = core_.input_index("comp_spec");
        out_mask_ = core_.output_index("mask");
        if (in_comp_ < 0 || out_mask_ < 0) {
            std::fprintf(stderr, "core model missing comp_spec/mask\n");
            return false;
        }
        cache_in_idx_.resize(k_);
        cache_out_idx_.resize(k_);
        for (int i = 0; i < k_; ++i) {
            cache_in_idx_[i] = core_.input_index("cache_in_" + std::to_string(i));
            cache_out_idx_[i] = core_.output_index("cache_out_" + std::to_string(i));
            if (cache_in_idx_[i] < 0 || cache_out_idx_[i] < 0) {
                std::fprintf(stderr, "core model missing cache %d\n", i);
                return false;
            }
            const size_t floats = static_cast<size_t>(cfg.cache_shapes[i][0]) * cfg.cache_shapes[i][1];
            if (core_.input_bytes(cache_in_idx_[i]) < floats * sizeof(float) ||
                core_.output_bytes(cache_out_idx_[i]) < floats * sizeof(float)) {
                std::fprintf(stderr, "cache %d buffer too small\n", i);
                return false;
            }
        }
        if (core_.input_bytes(in_comp_) < static_cast<size_t>(nb_) * 2 * sizeof(float) ||
            core_.output_bytes(out_mask_) < static_cast<size_t>(nb_) * 2 * sizeof(float)) {
            std::fprintf(stderr, "spectrum buffer too small\n");
            return false;
        }
        buf_in_.assign(delay_, 0.f);
        buf_out_.assign(delay_, 0.f);
        caches_.assign(k_, {});
        for (int i = 0; i < k_; ++i) {
            const size_t floats = static_cast<size_t>(cfg.cache_shapes[i][0]) * cfg.cache_shapes[i][1];
            caches_[i].assign(floats, 0.f);
            std::memcpy(core_.in_vir(cache_in_idx_[i]), caches_[i].data(), floats * sizeof(float));
        }
        work_.assign(n_, 0.f);
        d_re_.assign(n_, 0.0);
        d_im_.assign(n_, 0.0);
        bitrev_.resize(n_);
        int bits = 0;
        while ((1 << bits) < n_) ++bits;
        for (int i = 0; i < n_; ++i) {
            int r = 0;
            for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
            bitrev_[i] = r;
        }
        return true;
    }

    void reset() {
        std::fill(buf_in_.begin(), buf_in_.end(), 0.f);
        std::fill(buf_out_.begin(), buf_out_.end(), 0.f);
        for (int i = 0; i < k_; ++i) {
            std::fill(caches_[i].begin(), caches_[i].end(), 0.f);
            std::memcpy(core_.in_vir(cache_in_idx_[i]), caches_[i].data(),
                        caches_[i].size() * sizeof(float));
        }
    }

    bool process_frame(const float* frame, float* out) {
        const int n = n_, hop = hop_, delay = delay_, nb = nb_;
        // cat = [buf_in (delay), frame (hop)], windowed into d_re_
        for (int i = 0; i < delay; ++i) d_re_[i] = static_cast<double>(buf_in_[i]) * window_[i];
        for (int i = 0; i < hop; ++i) d_re_[delay + i] = static_cast<double>(frame[i]) * window_[delay + i];
        std::fill(d_im_.begin(), d_im_.end(), 0.0);
        // update buf_in = cat[-delay:] = buf_in[hop:] + frame
        const int keep = delay - hop;
        if (keep > 0) std::memmove(buf_in_.data(), buf_in_.data() + hop, static_cast<size_t>(keep) * sizeof(float));
        std::memcpy(buf_in_.data() + keep, frame, static_cast<size_t>(hop) * sizeof(float));

        fft_d(false);
        float* comp_in = static_cast<float*>(core_.in_vir(in_comp_));
        for (int b = 0; b < nb; ++b) {
            const float re = static_cast<float>(d_re_[b]);
            const float im = static_cast<float>(d_im_[b]);
            float mag = std::sqrt(re * re + im * im);
            if (mag < 1.0e-5f) mag = 1.0e-5f;
            const float scale = std::pow(mag, -0.7f);
            comp_in[2 * b] = re * scale;
            comp_in[2 * b + 1] = im * scale;
        }
        core_.flush_inputs();
        if (!core_.run()) return false;
        const float* mask = static_cast<const float*>(core_.out_vir(out_mask_));
        // complex multiply + decompression into d_re_/d_im_ (double)
        for (int b = 0; b < nb; ++b) {
            const float sr = comp_in[2 * b], si = comp_in[2 * b + 1];
            const float mr = mask[2 * b], mi = mask[2 * b + 1];
            float re = sr * mr - si * mi;
            float im = sr * mi + si * mr;
            const float lm = std::sqrt(re * re + im * im);
            const float scale = std::pow(lm, 2.3333332538604736f);
            d_re_[b] = static_cast<double>(re * scale);
            d_im_[b] = static_cast<double>(im * scale);
        }
        const float dc = static_cast<float>(d_re_[0]);
        for (int b = nb; b < n; ++b) { d_re_[b] = 0.0; d_im_[b] = 0.0; }
        fft_d(true);  // normalized inverse; d_re_ = real time signal
        const float corr = dc / static_cast<float>(n);
        for (int i = 0; i < n; ++i) {
            work_[i] = (2.0f * static_cast<float>(d_re_[i]) - corr) * window_istft_[i];
        }
        // overlap-add
        for (int i = 0; i < delay; ++i) work_[i] += buf_out_[i];
        for (int i = 0; i < hop; ++i) out[i] = work_[i];
        const int first = delay - hop;
        if (first > 0) std::memmove(buf_out_.data(), work_.data() + hop, static_cast<size_t>(first) * sizeof(float));
        std::memcpy(buf_out_.data() + first, work_.data() + delay, static_cast<size_t>(hop) * sizeof(float));
        // copy updated GRU caches
        for (int i = 0; i < k_; ++i) {
            const float* src = static_cast<const float*>(core_.out_vir(cache_out_idx_[i]));
            std::memcpy(caches_[i].data(), src, caches_[i].size() * sizeof(float));
            std::memcpy(core_.in_vir(cache_in_idx_[i]), src, caches_[i].size() * sizeof(float));
        }
        return true;
    }

    bool process(const std::vector<float>& x, std::vector<float>& y) {
        reset();
        const int hop = hop_, delay = delay_;
        const int tail = delay + (-(static_cast<int>(x.size()) + delay) % hop + hop) % hop;
        const size_t total = x.size() + tail;
        const size_t nframes = total / hop;
        std::vector<float> padded(total, 0.f);
        if (!x.empty()) std::memcpy(padded.data(), x.data(), x.size() * sizeof(float));
        std::vector<float> out(total, 0.f);
        std::vector<float> frame(hop);
        for (size_t f = 0; f < nframes; ++f) {
            std::memcpy(frame.data(), padded.data() + f * hop, hop * sizeof(float));
            if (!process_frame(frame.data(), out.data() + f * hop)) return false;
        }
        y.resize(x.size());
        if (!x.empty() && delay < static_cast<int>(total))
            std::memcpy(y.data(), out.data() + delay, x.size() * sizeof(float));
        return true;
    }

private:
    void fft_d(bool inverse) {
        const int n = n_;
        double* re = d_re_.data();
        double* im = d_im_.data();
        for (int i = 0; i < n; ++i) {
            int j = bitrev_[i];
            if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
        }
        const double pi = 3.14159265358979323846;
        for (int len = 2; len <= n; len <<= 1) {
            const double ang = (inverse ? 2.0 : -2.0) * pi / len;
            const double wr = std::cos(ang), wi = std::sin(ang);
            const int half = len >> 1;
            for (int base = 0; base < n; base += len) {
                double cr = 1.0, ci = 0.0;
                for (int k = 0; k < half; ++k) {
                    const int i0 = base + k, i1 = i0 + half;
                    const double tr = cr * re[i1] - ci * im[i1];
                    const double ti = cr * im[i1] + ci * re[i1];
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                    const double nxt = cr * wr - ci * wi;
                    ci = cr * wi + ci * wr;
                    cr = nxt;
                }
            }
        }
        if (inverse) {
            const double inv = 1.0 / n;
            for (int i = 0; i < n; ++i) { re[i] *= inv; im[i] *= inv; }
        }
    }

    ModelConfig cfg_;
    AxModel core_;
    int n_ = 1024, hop_ = 320, delay_ = 704, nb_ = 512, k_ = 0;
    int in_comp_ = -1, out_mask_ = -1;
    std::vector<int> cache_in_idx_, cache_out_idx_;
    std::vector<float> window_, window_istft_;
    std::vector<float> buf_in_, buf_out_;
    std::vector<std::vector<float>> caches_;
    std::vector<float> work_;
    std::vector<double> d_re_, d_im_;
    std::vector<int> bitrev_;
};

}  // namespace fe
