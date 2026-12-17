# FastEnhancer-students.AXERA

**12 个 48 kHz 流式语音增强 / 去混响 / 说话人隔离模型（28K–516K 参数）在 AX650N 上的全 NPU 部署：C++ RTF 0.045–0.123，Python RTF 0.197–0.458，精度 cos ≥ 0.9983，输出 48 kHz mono WAV。**

C++ 与 Python 双 SDK，支持逐帧流式状态缓存；数字静音输入输出严格全 0。

![RTF](https://img.shields.io/badge/RTF-0.045--0.123%20cpp-brightgreen)
![Cos](https://img.shields.io/badge/cos%20vs%20FP32-0.9983--0.99995-blue)
![Size](https://img.shields.io/badge/axmodel-138--903%20KB-green)
![NPU](https://img.shields.io/badge/NPU-AX650N-orange)
![License](https://img.shields.io/badge/license-MIT-green)

- HuggingFace（预编译模型 + SDK）: https://huggingface.co/HY-2012/fastenhancer-students.AXERA
- GitHub（源码 + 转换脚本 + C++）: https://github.com/ZY-2012/fastenhancer-students.AXERA
- 上游模型: https://github.com/hernan-lc/fastenhancer-students

## 目录

- [快速开始](#quickstart)
- [支持模型](#models)
- [支持平台与部署](#deploy)
- [精度结果](#results)
- [推理速度](#speed)
- [模型转换](#convert)
- [License](#license)

<a id="quickstart"></a>
## 快速开始

```bash
# 1) 检查模型 / 二进制 / Python 依赖（板端 AX650）
bash setup.sh

# 2) 默认 C++ 推理：输入必须为 48 kHz mono WAV，输出为标准 PCM16 WAV
bash run_ax650.sh samples/input_t000_noise10.wav out.wav tono9

# 说话人隔离模型
bash run_ax650.sh samples/input_t000_noise10.wav out_duo.wav duo/i10

# Python SDK
bash run_ax650.sh samples/input_t000_noise10.wav out_py.wav tono9 --python
```

<a id="models"></a>
## 支持模型

| 模型 | 参数量 | axmodel | 定位 |
|---|---:|---:|---|
| `tiny` | 28K | 138 KB | v5，轻量降噪，适合多路并发 |
| `base` | 101K | 277 KB | v5，均衡通用 |
| `small` | 207K | 370 KB | v5，强降噪、中等体积 |
| `tono9` | 516K | 903 KB | v1.4，**默认推荐**，降噪+去混响综合最佳 |
| `duo/i10` | 516K | 903 KB | v1.5，**说话人隔离推荐**，多人同时说话 |
| `duo/rb50` | 516K | 903 KB | v1.5，duo 备选，偏 WER / 更低底噪 |
| `duo/rc05` | 516K | 903 KB | v1.5，duo 备选 |
| `sala75` | 516K | 903 KB | v1.3，低混响场景，保留干声 |
| `mix90` | 516K | 903 KB | v1.1，综合/去混响 |
| `medium-speech-v9` | 516K | 903 KB | v9，最大保留语音、弱去混响 |
| `rts` | 516K | 903 KB | 强去混响，干声基准 |
| `dry` | 516K | 903 KB | 强去混响/强干声抑制，输出更小 |

`tono9` 为默认推荐（降噪 + 去混响综合最佳）；多人同时说话选 `duo/i10`；极端轻量多路并发选 `tiny`。

<a id="deploy"></a>
## 支持平台与部署

| 芯片 | NPU | 模型 | 运行时 |
|---|---|---|---|
| AX650N | NPU1（单核） | `models/` 12 个 axmodel + host STFT/ISTFT | C++ `bin/fastenhancer_ax650`；Python 板端 axengine |

```text
fastenhancer-students.AXERA/
├── bin/fastenhancer_ax650       # AX650 aarch64 C++ 推理
├── models/                      # 12 个 *.axmodel + config.json + models.conf + assets/
├── python/fastenhancer_sdk/     # NPU-only Python SDK（numpy + pyaxengine）
├── python/demo.py               # CLI 示例
├── cpp/                         # C++ 源码 + build_ax650.sh
├── model_convert/               # ONNX 拆核 / 真实语音校准 / Pulsar2 编译脚本
├── samples/                     # 板端生成样例（PCM16 WAV）
├── reports/                     # 精度与性能实测报告
├── setup.sh / run_ax650.sh
└── LICENSE / NOTICE / VERSION
```

<a id="results"></a>
## 精度结果

板端实测（`root@10.126.29.50`，AX650N，Pulsar2 8.0，未做仿真），对比原版 FP32 流式 ONNX：

| 模型 | 最小 cos | 最小 SNR | SI-SDR noise10（FP32 → 板端） | SI-SDR noise5（FP32 → 板端） |
|---|---:|---:|---:|---:|
| `tiny` | 0.9996 | 27.8 dB | 14.43 → 14.46 dB | 9.75 → 9.76 dB |
| `base` | 1.0000 | 40.0 dB | 15.02 → 14.98 dB | 11.01 → 10.96 dB |
| `small` | 0.9999 | 37.0 dB | 15.38 → 15.33 dB | 11.91 → 11.87 dB |
| `tono9` | 0.9999 | 39.3 dB | 15.97 → 15.98 dB | 12.94 → 12.94 dB |
| `duo/i10` | 1.0000 | 40.2 dB | 15.88 → 15.91 dB | 12.92 → 12.93 dB |
| `duo/rb50` | 0.9999 | 39.7 dB | 15.89 → 15.88 dB | 12.91 → 12.89 dB |
| `duo/rc05` | 0.9999 | 39.3 dB | 15.89 → 15.88 dB | 12.91 → 12.90 dB |
| `sala75` | 1.0000 | 40.2 dB | 15.98 → 15.97 dB | 12.92 → 12.92 dB |
| `mix90` | 0.9999 | 39.5 dB | 16.07 → 16.07 dB | 12.97 → 12.96 dB |
| `medium-speech-v9` | 0.9999 | 37.2 dB | 16.02 → 15.99 dB | 12.90 → 12.86 dB |
| `rts` | 0.9999 | 35.6 dB | 15.49 → 15.47 dB | 12.63 → 12.60 dB |
| `dry` | 0.9983 | 23.6 dB | 13.69 → 13.47 dB | 10.56 → 10.47 dB |

> 数字静音输入输出严格全 0；同一输入重复运行逐样本一致。SI-SDR 在 `t000_noise10` / `t000_noise5` 两条真实 48 kHz 混合语音上相对干净干声计算。

### 样例（板端 C++ 生成）

| 样例 | 模型 | 输入 | 输出 | 时长 |
|---|---|---|---|---:|
| `tono9_t000_noise10.wav` | `tono9` | [▶](samples/input_t000_noise10.wav) | [▶](samples/tono9_t000_noise10.wav) | 5.03 s |
| `tono9_t000_noise5.wav` | `tono9` | [▶](samples/input_t000_noise5.wav) | [▶](samples/tono9_t000_noise5.wav) | 5.03 s |
| `duo_i10_t000_noise10.wav` | `duo/i10` | [▶](samples/input_t000_noise10.wav) | [▶](samples/duo_i10_t000_noise10.wav) | 5.03 s |
| `duo_i10_t000_noise5.wav` | `duo/i10` | [▶](samples/input_t000_noise5.wav) | [▶](samples/duo_i10_t000_noise5.wav) | 5.03 s |
| `sala75_t000_noise5.wav` | `sala75` | [▶](samples/input_t000_noise5.wav) | [▶](samples/sala75_t000_noise5.wav) | 5.03 s |
| `medium-speech-v9_t000_noise5.wav` | `medium-speech-v9` | [▶](samples/input_t000_noise5.wav) | [▶](samples/medium-speech-v9_t000_noise5.wav) | 5.03 s |

<a id="speed"></a>
## 推理速度

测试音频 5.030 s（`t000_noise10.wav`），AX650N 实测；RTF（耗时 / 音频时长，<1 为快于实时）。

| 模型 | C++ RTF | C++ 每帧 | Python RTF |
|---|---:|---:|---:|
| `tiny` | 0.0452 | 0.48 ms | 0.189 |
| `base` | 0.0519 | 0.55 ms | 0.217 |
| `small` | 0.0561 | 0.60 ms | 0.223 |
| `tono9` | 0.1222 | 0.81 ms | 0.428 |
| `duo/i10` | 0.1225 | 0.82 ms | 0.432 |
| `duo/rb50` | 0.1209 | 0.81 ms | 0.435 |
| `duo/rc05` | 0.1207 | 0.80 ms | 0.424 |
| `sala75` | 0.1212 | 0.81 ms | 0.427 |
| `mix90` | 0.1194 | 0.80 ms | 0.427 |
| `medium-speech-v9` | 0.1209 | 0.81 ms | 0.422 |
| `rts` | 0.1209 | 0.81 ms | 0.438 |
| `dry` | 0.1216 | 0.81 ms | 0.432 |

C++ 每帧耗时 0.45–0.81 ms，远小于帧长（medium hop 6.67 ms、small hop 10.67 ms），可实时逐帧处理。

<a id="convert"></a>
## 模型转换

- 上游模型原图包含 STFT/ISTFT（ONNX `DFT`）；Pulsar2 8.0 不支持 `DFT`，因此拆为 host STFT/ISTFT + NPU 神经核（`comp_spec + GRU caches → mask + new caches`）。
- 量化配置：AX650 / NPU1，激活 U16、权重 S8、输出 U16，MinMax，SmoothQuant。
- 完整可复现脚本与说明：[model_convert/README.md](model_convert/README.md)。

```bash
export PULSAR2_HOME=$HOME/.cache/magnetar/pulsar2/8.0
cd model_convert && python3 compile_all.py
```

<a id="license"></a>
## License

架构与原始权重：FastEnhancer（MIT，`LICENSE-fastenhancer`）；蒸馏参考：Inworld Voice Isolator（Apache-2.0，`LICENSE-voice-isolator`）。本工程部署转换代码 MIT。
