"""Streaming FastEnhancer: host STFT/ISTFT + overlap-add, NPU runs neural core."""
import os
import numpy as np

from .engine import Engine


class FastEnhancer:
    def __init__(self, model_path, config, engine=None, strict=False):
        self.model_path = str(model_path)
        self.cfg = config
        self.hop = int(config["hop"])
        self.delay = int(config["delay"])
        self.nfft = int(config["nfft"])
        self.nb = int(config["nb"])
        self.window = np.asarray(config["window"], np.float32)
        self.window_istft = np.asarray(config["window_istft"], np.float32)
        self.cache_shapes = [tuple(s) for s in config["cache_shapes"]]
        self.engine = engine or Engine(self.model_path, strict=strict)
        self.reset()

    def reset(self):
        self.buf_in = np.zeros(self.delay, np.float32)
        self.buf_out = np.zeros(self.delay, np.float32)
        self.caches = [np.zeros(s, np.float32) for s in self.cache_shapes]

    def process_frame(self, frame):
        hop, delay, nfft, nb = self.hop, self.delay, self.nfft, self.nb
        frame = np.asarray(frame, np.float32).reshape(hop)
        cat = np.concatenate([self.buf_in, frame])
        new_buf_in = cat[-delay:].copy()
        spec = np.fft.rfft(cat * self.window, n=nfft)[:nb]
        mag = np.maximum(np.abs(spec), np.float32(1e-5))
        comp = spec * (mag ** np.float32(-0.7))
        comp_arr = np.zeros((1, nb, 1, 2), np.float32)
        comp_arr[0, :, 0, 0] = comp.real
        comp_arr[0, :, 0, 1] = comp.imag
        core_in = [comp_arr] + [c.reshape(1, *c.shape) for c in self.caches]
        outs = self.engine.run(core_in)
        mask = np.asarray(outs[0], np.float32).reshape(nb, 2)
        new_caches = [np.asarray(o, np.float32).reshape(self.cache_shapes[i])
                      for i, o in enumerate(outs[1:])]
        cr, ci = comp.real, comp.imag
        mr, mi = mask[:, 0], mask[:, 1]
        re = cr * mr - ci * mi
        im = cr * mi + ci * mr
        lm = np.sqrt(re * re + im * im)
        scale = lm ** np.float32(2.3333332538604736)
        re = re * scale
        im = im * scale
        X = np.zeros(nfft, np.complex64)
        X[:nb] = re.astype(np.float32) + 1j * im.astype(np.float32)
        y = np.fft.ifft(X, n=nfft)
        real = y.real.astype(np.float32).reshape(nb, 2)
        dc = np.float32(re[0])
        stack1 = np.array([dc, dc], np.float32)
        sub2 = real * np.float32(2.0) - (stack1 / np.float32(nfft))[None, :]
        mul8 = sub2.reshape(nfft) * self.window_istft
        add11 = mul8[:delay] + self.buf_out
        out_frame = add11[:hop].copy()
        new_buf_out = np.concatenate([add11[hop:delay], mul8[delay:]])
        self.buf_in = new_buf_in
        self.buf_out = new_buf_out.astype(np.float32)
        self.caches = new_caches
        return out_frame

    def process(self, x):
        x = np.asarray(x, np.float32).ravel()
        h, d = self.hop, self.delay
        tail = d + (-(len(x) + d) % h)
        frames = np.pad(x, (0, tail)).reshape(-1, h)
        out = np.empty(len(frames) * h, np.float32)
        for i in range(len(frames)):
            out[i * h:(i + 1) * h] = self.process_frame(frames[i])
        return out[d:d + len(x)]

    __call__ = process
