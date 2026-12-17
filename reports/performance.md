# 性能报告（AX650N 板端实测）

- 板子：`root@10.126.29.50`（AX650N_CHIP，Linux 5.15.73，8 核 A55，5.8 GB RAM）
- 测试音频：`t000_noise10.wav`，5.030 s（241,437 samples @ 48 kHz）
- 模型：12 个 neural core（U16 激活 / S8 权重 / U16 输出，SmoothQuant）；**默认 NPU3（三核）**，保留 NPU1 对比
- RTF = 推理耗时 / 音频时长（<1 为快于实时）；C++ 不含模型加载，Python 不含进程启动

## C++（`bin/fastenhancer_ax650`，3 次平均）

| 模型 | 模型大小 NPU3/NPU1 | NPU3 耗时 | NPU3 RTF | NPU3 每帧 | NPU1 RTF |
|---|---:|---:|---:|---:|---:|
| `tiny` | 154 / 138 KB | 225 ms | 0.0447 | 0.48 ms | 0.0452 |
| `base` | 304 / 277 KB | 258 ms | 0.0513 | 0.55 ms | 0.0519 |
| `small` | 415 / 370 KB | 271 ms | 0.0540 | 0.58 ms | 0.0561 |
| `tono9` | 1028 / 903 KB | 523 ms | 0.1040 | 0.69 ms | 0.1222 |
| `duo/i10` | 1028 / 903 KB | 528 ms | 0.1049 | 0.70 ms | 0.1225 |
| `duo/rb50` | 1028 / 903 KB | 525 ms | 0.1043 | 0.70 ms | 0.1209 |
| `duo/rc05` | 1028 / 903 KB | 529 ms | 0.1052 | 0.70 ms | 0.1207 |
| `sala75` | 1028 / 903 KB | 530 ms | 0.1053 | 0.70 ms | 0.1212 |
| `mix90` | 1029 / 903 KB | 531 ms | 0.1056 | 0.70 ms | 0.1194 |
| `medium-speech-v9` | 1028 / 903 KB | 538 ms | 0.1070 | 0.71 ms | 0.1209 |
| `rts` | 1028 / 903 KB | 530 ms | 0.1053 | 0.70 ms | 0.1209 |
| `dry` | 1029 / 903 KB | 528 ms | 0.1049 | 0.70 ms | 0.1216 |

NPU3 相比 NPU1：medium 模型 C++ RTF 0.122 → 0.104（约快 15%）；每帧耗时均显著小于帧长（hop），满足 48 kHz 逐帧流式实时处理。

## Python SDK（`python/demo.py`，`AxEngineExecutionProvider`，默认 NPU3）

| 模型 | 5.03 s 音频 RTF | 说明 |
|---|---:|---|
| `tiny` | 0.197 | hop 512 |
| `base` | 0.220 | hop 512 |
| `small` | 0.223 | hop 512 |
| `tono9` | 0.444 | hop 320 |
| `duo/i10` | 0.449 | hop 320 |
| `duo/rb50` | 0.444 | hop 320 |
| `duo/rc05` | 0.410 | hop 320 |
| `sala75` | 0.417 | hop 320 |
| `mix90` | 0.412 | hop 320 |
| `medium-speech-v9` | 0.412 | hop 320 |
| `rts` | 0.413 | hop 320 |
| `dry` | 0.434 | hop 320 |

Python 路径包含逐帧 numpy STFT/ISTFT 与 axengine 调用开销；C++ 路径同模型 NPU3 RTF 为 0.045–0.107。
