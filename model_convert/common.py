"""Shared paths and model list for FastEnhancer conversion scripts."""
import os
import glob
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "origin", "weights")
CALIB_WAVS = os.path.join(HERE, "calib_wavs")

MODELS = [
    "tiny", "base", "small", "tono9", "duo/i10", "duo/rb50", "duo/rc05",
    "sala75", "mix90", "medium-speech-v9", "rts", "dry",
]


def slug(name):
    return name.replace("/", "_")


def onnx_path(name):
    return os.path.join(WEIGHTS, name + ".onnx")


def load_wav_48k(path, max_sec=None):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 48000:
        from scipy.signal import resample_poly
        g = np.gcd(int(sr), 48000)
        x = resample_poly(x, 48000 // g, int(sr) // g).astype(np.float32)
    if max_sec:
        x = x[:int(max_sec * 48000)]
    return x.astype(np.float32)


def host_stft_params(name):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(onnx_path(name))
    ini = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    return ini["model.stft.window"].astype(np.float32), ini["model.stft.window_istft"].astype(np.float32)


def model_dims(name):
    import onnx
    m = onnx.load(onnx_path(name))
    dims = {}
    for inp in m.graph.input:
        dims[inp.name] = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    nfft = 1024
    hop = dims["wav_in"][1]
    delay = dims["cache_in_0"][1]
    nb = nfft // 2
    cache_shapes = []
    for inp in m.graph.input:
        if inp.name.startswith("cache_in_") and inp.name not in ("cache_in_0", "cache_in_1"):
            cache_shapes.append(dims[inp.name][1:])
    return hop, delay, nfft, nb, cache_shapes


class OrtCore:
    def __init__(self, path):
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.ins = self.s.get_inputs()
        self.names = [i.name for i in self.ins]
        self.shapes = [list(i.shape[1:]) for i in self.ins]

    def run(self, inputs):
        return self.s.run(None, {n: a for n, a in zip(self.names, inputs)})
