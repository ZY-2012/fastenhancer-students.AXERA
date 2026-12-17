#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "fastenhancer.hpp"
#include "wav.hpp"

static void usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s --models-dir <dir> --model <name> --in <in.wav> --out <out.wav> [--format f32|s16] [--bench N]\n",
        argv0);
}

int main(int argc, char** argv) {
    std::string models_dir, model_name, in_path, out_path, format = "f32";
    int bench = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(argv[0]); std::exit(2); }
            return argv[++i];
        };
        if (a == "--models-dir") models_dir = next();
        else if (a == "--model") model_name = next();
        else if (a == "--in") in_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--format") format = next();
        else if (a == "--bench") bench = std::stoi(next());
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); usage(argv[0]); return 2; }
    }
    if (models_dir.empty() || model_name.empty() || in_path.empty() || out_path.empty()) {
        usage(argv[0]);
        return 2;
    }
    fe::ModelConfig cfg;
    if (!fe::load_models_conf(models_dir, model_name, cfg)) return 1;
    fe::FastEnhancer enh;
    if (!enh.init(cfg)) return 1;

    fe::Wav wav;
    if (!fe::read_wav(in_path, wav)) return 1;
    if (wav.sample_rate != 48000) {
        std::fprintf(stderr, "input must be 48 kHz mono, got %d Hz (%d ch)\n", wav.sample_rate, wav.channels);
        return 1;
    }
    std::vector<float> y;
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < bench; ++k) {
        if (!enh.process(wav.samples, y)) {
            std::fprintf(stderr, "inference failed\n");
            return 1;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double dur = wav.samples.empty() ? 1e-9 : wav.samples.size() / 48000.0;
    std::printf("model=%s samples=%zu dur=%.3fs bench=%d time=%.3fs rtf=%.4f\n",
                model_name.c_str(), wav.samples.size(), dur, bench, sec, sec / bench / dur);
    bool ok = (format == "s16") ? fe::write_wav_s16(out_path, y, 48000)
                                : fe::write_wav_f32(out_path, y, 48000);
    if (!ok) {
        std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
        return 1;
    }
    return 0;
}
