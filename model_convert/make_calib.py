"""Generate real-audio calibration traces for a model core and write Numpy tar.gz.

Usage: python3 make_calib.py [model names...]
Outputs: build/<slug>/export/{model_meta.json, calib_data/<input>.tar.gz}
"""
import os, sys, json, glob, tarfile, tempfile
import numpy as np
import onnx
from common import HERE, MODELS, CALIB_WAVS, slug, onnx_path, load_wav_48k, host_stft_params, model_dims, OrtCore
from extract_core import extract

BUILD = os.path.join(HERE, "build")

# Calibration recipe used for the published axmodels:
# - all cool/medium models: two noisy 48k speech clips sampled along the streaming trace
# - dry: mix of dry + noisy speech (improves accuracy on clean speech)
def calib_wavs_for(name):
    if name == "dry":
        return [os.path.join(CALIB_WAVS, f) for f in ("t000_dry.wav", "t000_noise10.wav", "tts00_dry.wav")]
    return [os.path.join(CALIB_WAVS, f) for f in ("t000_noise10.wav", "t001_noise10.wav")]


def collect_trace(name, core_path, wavs):
    w, _ = host_stft_params(name)
    core = OrtCore(core_path)
    hop, delay, nfft, nb, _ = model_dims(name)
    all_inputs = [[] for _ in range(len(core.names))]
    for wavp in wavs:
        x = load_wav_48k(wavp, max_sec=4.0)
        tail = delay + (-(len(x) + delay) % hop)
        frames = np.pad(x, (0, tail)).reshape(-1, hop)
        buf_in = np.zeros(delay, np.float32)
        caches = [np.zeros(s, np.float32) for s in core.shapes[1:]]
        for fr in frames:
            cat = np.concatenate([buf_in, fr])
            new_buf_in = cat[-delay:]
            spec = np.fft.rfft(cat * w, n=nfft)[:nb]
            mag = np.maximum(np.abs(spec), np.float32(1e-5))
            comp = spec * (mag ** np.float32(-0.7))
            comp_arr = np.zeros((1, nb, 1, 2), np.float32)
            comp_arr[0, :, 0, 0] = comp.real
            comp_arr[0, :, 0, 1] = comp.imag
            all_inputs[0].append(comp_arr.copy())
            for j, c in enumerate(caches):
                all_inputs[1 + j].append(c.reshape(1, *c.shape).copy())
            outs = core.run([comp_arr] + [c.reshape(1, *c.shape) for c in caches])
            caches = [o.astype(np.float32).reshape(o.shape[1:]) for o in outs[1:]]
            buf_in = new_buf_in
    n = len(all_inputs[0])
    idx = np.unique(np.linspace(min(5, n - 1), n - 1, 30).astype(int))
    return [[all_inputs[j][i] for i in idx] for j in range(len(core.names))]


def build(name):
    sp = slug(name)
    exp = os.path.join(BUILD, sp, "export")
    cal = os.path.join(exp, "calib_data")
    os.makedirs(cal, exist_ok=True)
    core_path = extract(name, os.path.join(exp, "model.onnx"))
    m = onnx.load(core_path)
    inputs = [{"name": i.name, "shape": [d.dim_value for d in i.type.tensor_type.shape.dim],
               "dtype": "float32", "layout": "NCHW"} for i in m.graph.input]
    outputs = [{"name": o.name, "shape": [d.dim_value for d in o.type.tensor_type.shape.dim],
                "dtype": "float32", "layout": "NCHW"} for o in m.graph.output]
    meta = {"model_name": "fastenhancer_" + sp, "framework": "onnx",
            "source": onnx_path(name), "inputs": inputs, "outputs": outputs,
            "note": "neural core of FastEnhancer streaming 48k; host does STFT/ISTFT + waveform buffers"}
    with open(os.path.join(exp, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    cols = collect_trace(name, core_path, calib_wavs_for(name))
    for j, info in enumerate(inputs):
        arr = np.stack(cols[j])
        with tempfile.TemporaryDirectory() as td:
            for k in range(len(arr)):
                np.save(os.path.join(td, f"{k:04d}.npy"), arr[k].astype(np.float32))
            with tarfile.open(os.path.join(cal, info["name"] + ".tar.gz"), "w:gz") as tar:
                for k in range(len(arr)):
                    fn = f"{k:04d}.npy"
                    tar.add(os.path.join(td, fn), arcname=fn)
    print("built calib", name, "->", exp)


if __name__ == "__main__":
    for n in (sys.argv[1:] or MODELS):
        build(n)
