#!/usr/bin/env python3
"""Enhance a 48 kHz mono WAV file with a precompiled FastEnhancer AX650 axmodel.

Usage:
  python3 python/demo.py input.wav output.wav --model tono9
  python3 python/demo.py input.wav output.wav --model duo/i10 --bench 3
"""
import argparse
import os
import struct
import sys
import time
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fastenhancer_sdk import create


def read_wav_48k(path):
    """Read mono (downmixed) 48 kHz WAV: PCM8/16/24/32 or IEEE float32."""
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < 12 or buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file: " + path)
    pos = 12
    fmt = channels = rate = bits = 0
    data = None
    while pos + 8 <= len(buf):
        cid = buf[pos:pos + 4]
        csz = struct.unpack_from("<I", buf, pos + 4)[0]
        body = buf[pos + 8:pos + 8 + csz]
        if cid == b"fmt " and len(body) >= 16:
            fmt, channels, rate = struct.unpack_from("<HHI", body, 0)
            bits = struct.unpack_from("<H", body, 14)[0]
        elif cid == b"data":
            data = body
        pos += 8 + csz + (csz & 1)
    if data is None or rate != 48000:
        raise ValueError(f"expected 48 kHz WAV, got {rate} Hz")
    nbytes = bits // 8
    n = len(data) // (nbytes * channels)
    if fmt == 3 and bits == 32:
        arr = np.frombuffer(data[:n * channels * 4], dtype="<f4").astype(np.float32)
    elif bits == 16:
        arr = np.frombuffer(data[:n * channels * 2], dtype="<i2").astype(np.float32) / 32768.0
    elif bits == 24:
        raw = np.frombuffer(data[:n * channels * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
        v = np.where(v >= 0x800000, v - 0x1000000, v)
        arr = (v / 8388608.0).astype(np.float32)
    elif bits == 32:
        arr = np.frombuffer(data[:n * channels * 4], dtype="<i4").astype(np.float32) / 2147483648.0
    elif bits == 8:
        arr = (np.frombuffer(data[:n * channels], dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV format fmt={fmt} bits={bits}")
    if channels > 1:
        arr = arr.reshape(n, channels).mean(axis=1)
    return arr.astype(np.float32)


def write_wav_pcm16(path, x, rate=48000):
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--model", default="tono9")
    ap.add_argument("--models-dir", default=os.path.join(os.path.dirname(HERE), "models"))
    ap.add_argument("--bench", type=int, default=1)
    args = ap.parse_args()

    x = read_wav_48k(args.input)
    fe = create(args.models_dir, args.model, strict=True)
    y = None
    t0 = time.perf_counter()
    for _ in range(args.bench):
        fe.reset()
        y = fe(x)
    dt = time.perf_counter() - t0
    write_wav_pcm16(args.output, y)
    dur = len(x) / 48000.0
    print(f"model={args.model} audio={dur:.3f}s time={dt:.3f}s rtf={dt / args.bench / dur:.4f} -> {args.output}")


if __name__ == "__main__":
    main()
