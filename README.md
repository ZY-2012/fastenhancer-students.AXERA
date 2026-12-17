# FastEnhancer-students.AXERA

**12 个 48 kHz 流式语音增强模型：3 个轻量降噪档 + 9 个降噪 / 去混响 / 说话人隔离 medium 档，C++ RTF 0.045–0.107，输出 mono WAV。**

![RTF](https://img.shields.io/badge/RTF-0.045--0.107%20cpp-brightgreen)
![Cos](https://img.shields.io/badge/cos%20vs%20FP32-0.9983--0.99995-blue)
![Size](https://img.shields.io/badge/axmodel-154--1029%20KB-green)
![NPU](https://img.shields.io/badge/NPU-AX650N-orange)
![License](https://img.shields.io/badge/license-MIT-green)

- HuggingFace（预编译模型 + SDK）: https://huggingface.co/HY-2012/fastenhancer-students.AXERA
- GitHub（源码 + 转换脚本 + C++）: https://github.com/ZY-2012/fastenhancer-students.AXERA
- 上游模型: https://github.com/hernan-lc/fastenhancer-students

## 目录

- [模型转换](#convert)
- [支持平台](#platform)
- [上板部署](#deploy)
- [工程结构](#tree)
- [Python 环境](#python)
- [快速开始](#quickstart)
- [结果](#results)
- [推理速度](#speed)
- [参考](#refs)
- [License](#license)

<a id="convert"></a>
## 模型转换

For those who are interested in model conversion, you can try to export axmodel through:

- [The repo of AXera Platform](https://github.com/AXERA-TECH), where you can get the detailed guide.
- [Pulsar2 Link, How to Convert ONNX to axmodel](https://pulsar2-docs.readthedocs.io/en/latest/pulsar2/introduction.html)

完整转换脚本与环境配置（ONNX 拆核 / 真实语音校准 / Pulsar2 配置）：[model_convert/README.md](https://github.com/ZY-2012/fastenhancer-students.AXERA/tree/main/model_convert)

<a id="platform"></a>
## 支持平台

- **AX650N/AX8850**
  - [M4N-Dock(爱芯派Pro)](https://wiki.sipeed.com/hardware/zh/maixIV/m4ndock/m4ndock.html)
  - [AI Pyramid](https://docs.m5stack.com/zh_CN/ai_hardware/AI_Pyramid-Pro)
  - [M.2 Accelerator card](https://docs.m5stack.com/en/ai_hardware/LLM-8850_Card)

<a id="deploy"></a>
## 上板部署

以 root 权限登录 AX650N 板卡设备。

默认使用 NPU3（三核）模型；NPU1 版本位于 `models/npu1/`。

已验证设备：AX650N DEMO Board

<a id="tree"></a>
## 工程结构

```text
fastenhancer-students.AXERA/
├── bin/fastenhancer_ax650       # C++ 推理
├── models/                      # 默认 NPU3 axmodel + config + assets（npu1/ 为 NPU1）
├── python/fastenhancer_sdk/     # Python SDK（numpy + pyaxengine）
├── python/demo.py               # CLI 示例
├── cpp/                         # C++ 源码 + build_ax650.sh
├── model_convert/               # ONNX 拆核 / 校准 / Pulsar2 编译脚本
├── samples/                     # 板端生成样例（PCM16 WAV）
├── reports/                     # 精度与性能报告
├── setup.sh / run_ax650.sh
└── LICENSE / NOTICE / VERSION
```

<a id="python"></a>
## Python 环境

```bash
conda create -n fastenhancer python=3.10
conda activate fastenhancer

# axengine: https://github.com/AXERA-TECH/pyaxengine/releases/latest
pip install axengine-x.x.x-py3-none-any.whl

pip install -r python/requirements.txt
```

仅 Python SDK（`--python`）需要 Python 环境；C++ 推理不依赖 Python / conda。

<a id="quickstart"></a>
## 快速开始

- 输入：48 kHz mono WAV；输出：PCM16 WAV；默认 NPU3 模型，模型名默认 `tono9`。
- 步骤：
  1. **（可选）** `bash setup.sh`：只检查模型、二进制和依赖是否齐全，C++ 推理可跳过。
  2. **C++ 推理（推荐，无需 Python 环境）**：`bash run_ax650.sh <输入.wav> <输出.wav> [模型]`。
  3. **Python SDK 推理（可选）**：命令末尾加 `--python`，需先配置「Python 环境」。

```bash
# 可选：检查包完整性
bash setup.sh

# C++ 推理，默认 tono9
bash run_ax650.sh samples/input_white_10db.wav out.wav

# C++ 推理，指定 duo/i10
bash run_ax650.sh samples/input_white_10db.wav out_duo.wav duo/i10

# Python SDK 推理（需 Python 环境）
bash run_ax650.sh samples/input_white_10db.wav out_py.wav tono9 --python
```

<a id="results"></a>
## 结果

4 种噪声场景，全部 12 个模型样例均由板端 C++ 生成（3 s，48 kHz mono WAV）。

**基础模型**

| 噪声场景 | 输入 | `tiny` | `base` | `small` | `tono9` |
|---|---|---|---|---|---|
| 白噪 10 dB | [▶](samples/input_white_10db.wav) | [▶](samples/tiny_white_10db.wav) | [▶](samples/base_white_10db.wav) | [▶](samples/small_white_10db.wav) | [▶](samples/tono9_white_10db.wav) |
| 粉噪 5 dB | [▶](samples/input_pink_5db.wav) | [▶](samples/tiny_pink_5db.wav) | [▶](samples/base_pink_5db.wav) | [▶](samples/small_pink_5db.wav) | [▶](samples/tono9_pink_5db.wav) |
| 人声底噪 5 dB | [▶](samples/input_babble_5db.wav) | [▶](samples/tiny_babble_5db.wav) | [▶](samples/base_babble_5db.wav) | [▶](samples/small_babble_5db.wav) | [▶](samples/tono9_babble_5db.wav) |
| 混响 RT60 0.8 s | [▶](samples/input_reverb.wav) | [▶](samples/tiny_reverb.wav) | [▶](samples/base_reverb.wav) | [▶](samples/small_reverb.wav) | [▶](samples/tono9_reverb.wav) |

**duo / 去混响模型**

| 噪声场景 | 输入 | `duo/i10` | `duo/rb50` | `duo/rc05` | `sala75` |
|---|---|---|---|---|---|
| 白噪 10 dB | [▶](samples/input_white_10db.wav) | [▶](samples/duo_i10_white_10db.wav) | [▶](samples/duo_rb50_white_10db.wav) | [▶](samples/duo_rc05_white_10db.wav) | [▶](samples/sala75_white_10db.wav) |
| 粉噪 5 dB | [▶](samples/input_pink_5db.wav) | [▶](samples/duo_i10_pink_5db.wav) | [▶](samples/duo_rb50_pink_5db.wav) | [▶](samples/duo_rc05_pink_5db.wav) | [▶](samples/sala75_pink_5db.wav) |
| 人声底噪 5 dB | [▶](samples/input_babble_5db.wav) | [▶](samples/duo_i10_babble_5db.wav) | [▶](samples/duo_rb50_babble_5db.wav) | [▶](samples/duo_rc05_babble_5db.wav) | [▶](samples/sala75_babble_5db.wav) |
| 混响 RT60 0.8 s | [▶](samples/input_reverb.wav) | [▶](samples/duo_i10_reverb.wav) | [▶](samples/duo_rb50_reverb.wav) | [▶](samples/duo_rc05_reverb.wav) | [▶](samples/sala75_reverb.wav) |

**其他 medium 模型**

| 噪声场景 | 输入 | `mix90` | `medium-speech-v9` | `rts` | `dry` |
|---|---|---|---|---|---|
| 白噪 10 dB | [▶](samples/input_white_10db.wav) | [▶](samples/mix90_white_10db.wav) | [▶](samples/medium-speech-v9_white_10db.wav) | [▶](samples/rts_white_10db.wav) | [▶](samples/dry_white_10db.wav) |
| 粉噪 5 dB | [▶](samples/input_pink_5db.wav) | [▶](samples/mix90_pink_5db.wav) | [▶](samples/medium-speech-v9_pink_5db.wav) | [▶](samples/rts_pink_5db.wav) | [▶](samples/dry_pink_5db.wav) |
| 人声底噪 5 dB | [▶](samples/input_babble_5db.wav) | [▶](samples/mix90_babble_5db.wav) | [▶](samples/medium-speech-v9_babble_5db.wav) | [▶](samples/rts_babble_5db.wav) | [▶](samples/dry_babble_5db.wav) |
| 混响 RT60 0.8 s | [▶](samples/input_reverb.wav) | [▶](samples/mix90_reverb.wav) | [▶](samples/medium-speech-v9_reverb.wav) | [▶](samples/rts_reverb.wav) | [▶](samples/dry_reverb.wav) |

<a id="speed"></a>
## 推理速度

测试音频 5.030 s（`t000_noise10.wav`），AX650N 实测；默认 NPU3（三核），同时列出 NPU1 对比。RTF（耗时 / 音频时长，<1 为快于实时）。

| 模型 | 功能 / 特点 | 模型大小（NPU3 / NPU1） | C++ RTF（NPU3） | C++ 每帧（NPU3） | Python RTF（NPU3） | C++ RTF（NPU1） |
|---|---|---:|---:|---:|---:|---:|
| `tiny` | 轻量降噪，适合多路并发 | 154 / 138 KB | 0.0447 | 0.48 ms | 0.197 | 0.0452 |
| `base` | 均衡通用 | 304 / 277 KB | 0.0513 | 0.55 ms | 0.220 | 0.0519 |
| `small` | 强降噪，中等体积 | 415 / 370 KB | 0.0540 | 0.58 ms | 0.223 | 0.0561 |
| `tono9` | 默认推荐，降噪 + 去混响综合最佳 | 1028 / 903 KB | 0.1040 | 0.69 ms | 0.444 | 0.1222 |
| `duo/i10` | 说话人隔离推荐，多人同时说话 | 1028 / 903 KB | 0.1049 | 0.70 ms | 0.449 | 0.1225 |
| `duo/rb50` | 说话人隔离备选，偏 WER / 低底噪 | 1028 / 903 KB | 0.1043 | 0.70 ms | 0.444 | 0.1209 |
| `duo/rc05` | 说话人隔离备选 | 1028 / 903 KB | 0.1052 | 0.70 ms | 0.410 | 0.1207 |
| `sala75` | 低混响场景，保留干声 | 1028 / 903 KB | 0.1053 | 0.70 ms | 0.417 | 0.1212 |
| `mix90` | 综合降噪 / 去混响 | 1029 / 903 KB | 0.1056 | 0.70 ms | 0.412 | 0.1194 |
| `medium-speech-v9` | 最大保留语音，弱去混响 | 1028 / 903 KB | 0.1070 | 0.71 ms | 0.412 | 0.1209 |
| `rts` | 强去混响 | 1028 / 903 KB | 0.1053 | 0.70 ms | 0.413 | 0.1209 |
| `dry` | 强去混响 / 强干声抑制 | 1029 / 903 KB | 0.1049 | 0.70 ms | 0.434 | 0.1216 |

<a id="refs"></a>
## 参考

- [AXERA Platform](https://github.com/AXERA-TECH)
- [Pulsar2 文档](https://pulsar2-docs.readthedocs.io/en/latest/pulsar2/introduction.html)
- 上游模型：https://github.com/hernan-lc/fastenhancer-students

<a id="license"></a>
## License

架构与原始权重：FastEnhancer（MIT，`LICENSE-fastenhancer`）；蒸馏参考：Inworld Voice Isolator（Apache-2.0，`LICENSE-voice-isolator`）。本工程部署转换代码 MIT。
