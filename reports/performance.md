# 性能报告（AX650N 板端实测）

- 板子：`root@10.126.29.50`（AX650N_CHIP，Linux 5.15.73，8 核 A55，5.8 GB RAM）
- 测试音频：`t000_noise10.wav`，5.030 s（241,437 samples @ 48 kHz）
- 模型：12 个 neural core（U16 激活 / S8 权重 / U16 输出，NPU1，SmoothQuant）
- RTF = 推理耗时 / 音频时长（<1 为快于实时）；C++ 不含模型加载，Python 不含进程启动

## C++（`bin/fastenhancer_ax650`，3 次平均）

| 模型 | 5.03 s 音频耗时 | RTF | 每帧耗时 (ms) | hop (ms) |
|---|---:|---:|---:|---:|
| `tiny` | 227 ms | 0.0452 | 0.48 | 10.67 |
| `base` | 261 ms | 0.0519 | 0.55 | 10.67 |
| `small` | 282 ms | 0.0561 | 0.60 | 10.67 |
| `tono9` | 615 ms | 0.1222 | 0.81 | 6.67 |
| `duo/i10` | 616 ms | 0.1225 | 0.82 | 6.67 |
| `duo/rb50` | 608 ms | 0.1209 | 0.81 | 6.67 |
| `duo/rc05` | 607 ms | 0.1207 | 0.80 | 6.67 |
| `sala75` | 609 ms | 0.1212 | 0.81 | 6.67 |
| `mix90` | 601 ms | 0.1194 | 0.80 | 6.67 |
| `medium-speech-v9` | 608 ms | 0.1209 | 0.81 | 6.67 |
| `rts` | 608 ms | 0.1209 | 0.81 | 6.67 |
| `dry` | 611 ms | 0.1216 | 0.81 | 6.67 |

每帧耗时均显著小于帧长（hop），满足 48 kHz 逐帧流式实时处理。

## Python SDK（`python/demo.py`，`AxEngineExecutionProvider`）

| 模型档位 | 5.03 s 音频 RTF | 说明 |
|---|---:|---|
| tiny / base / small | 0.197–0.237 | hop 512 |
| medium 全系列（tono9 / duo / sala75 / mix90 / v9 / rts / dry） | 0.425–0.458 | hop 320 |

Python 路径包含逐帧 numpy STFT/ISTFT 与 axengine 调用开销；C++ 路径同模型 RTF 为 0.045–0.122。
