# Model conversion — FastEnhancer students → AX650 axmodel

上游仓库：`fastenhancer-students`（12 个 48 kHz 流式语音增强/去混响模型，MIT）。
原始 ONNX 暴露 `wav_in + cache_in_* → wav_out + cache_out_*`，内部包含完整 STFT/ISTFT
（ONNX `DFT`）与神经网络核。Pulsar2 8.0 不支持 `DFT`，也不支持原图的 FP64 Cast，
因此采用与仓库前代 FastEnhancer 相同的“host DSP + NPU core”拆分：

```
wav frame + buf_in ──STFT/compress(CPU)──> comp_spec [1,512,1,2] ──NPU core──> mask [1,512,1,2]
      │                                      ▲  + GRU caches x2/x4               │
      └─ buf_out/cache ──ISTFT/decompress/overlap-add(CPU)◄─────────────────────┘
```

- `extract_core.py`：从完整 ONNX 按数据流切出神经核（`comp_spec` + GRU cache →
  `mask` + 新 GRU cache）；opset 降为 18（仅 core 不含 DFT），自动识别 2/3/4 个 cache。
- `make_calib.py`：用真实 48 kHz 语音/含噪语音跑 host STFT + FP32 core 轨迹，
  采样 30 帧压缩频谱与对应 cache 状态，生成每输入 `tar.gz`（float32 `.npy`，带 batch 维）。
  校准配方：一般模型用 2 条含噪语音（`t000_noise10`、`t001_noise10`）；
  `dry` 模型使用干声+含噪混合（`t000_dry`、`t000_noise10`、`tts00_dry`），
  改善干声上的相对精度（t000_dry cos 0.9945 → 0.9983）。
- `compile_all.py`：生成 Pulsar2 配置并编译。统一配置：
  AX650 / **NPU3（默认，`--npu NPU1` 可切换）**，激活 **U16** / 权重 **S8** / 输出 **U16**，MinMax，SmoothQuant 开启，
  `highest_mix_precision=false`，`compiler.check=0`（不做仿真，精度只在板端验证）。

## 复现

```bash
export PULSAR2_HOME=$HOME/.cache/magnetar/pulsar2/8.0   # Pulsar2 8.0 独立包
cd model_convert
python3 compile_all.py                     # 默认 NPU3 编译全部 12 个模型 -> build/<slug>/compile/model.axmodel
python3 compile_all.py tono9 duo/i10       # 只编译指定模型
```

依赖：`python3` + `onnx` + `onnxruntime` + `numpy`（PC 侧，不需要 torch）。

## 产物说明

| 原模型 | 参数 | axmodel 大小（NPU3 / NPU1） | core caches | hop / delay |
|---|---:|---:|---|---|
| tiny | 28,078 | 154 / 138 KB | 2 × [24,20] | 512 / 512 |
| base | 101,078 | 304 / 277 KB | 3 × [36,36] | 512 / 512 |
| small | 207,282 | 415 / 370 KB | 3 × [48,48] | 512 / 512 |
| tono9 / duo/* / sala75 / mix90 / medium-speech-v9 / rts / dry | 516,147 | ~1028 / ~903 KB | 4 × [72,72] | 320 / 704 |

原图 `weights/duo/rc05.onnx` 同样按 medium 架构编译。
