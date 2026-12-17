# RUNONBOARD 报告

- 板子：`root@10.126.29.50` / AX650N_CHIP / Linux 5.15.73 aarch64 / 8 核 / 5.8 GB
- 挂载：板端 `/root/huyuan/183_workspace` = 宿主 `/ai_data/AX615/hy/workspace`（NFS）
- 运行时：板端 python3 + axengine（pyaxengine，AxEngineExecutionProvider），C++ 链接 ax_engine/ax_sys
- 编译：Pulsar2 8.0（`/root/.cache/magnetar/pulsar2/8.0`），AX650 / **默认 NPU3**（NPU1 可选），`compiler.check=0`
- 仿真：**未做**（按要求直接上板验证）

## 验证项

- 12 个模型全部在板端 C++ 与 Python 两条路径跑通
- 与 FP32 原始 ONNX 对比：全部模型 cos ≥ 0.9983；C++ 输出与 Python 输出一致
- 数字静音输入：12 个模型输出均为严格全 0
- 确定性：同一输入重复运行逐样本一致（max abs = 0）
- 增强质量：noise10 SI-SDR 10.01 → 14.46–16.07 dB；noise5 5.01 → 9.76–12.96 dB
- C++ RTF（NPU3 默认）：tiny 0.045 / base 0.051 / small 0.054 / medium 系列 0.104–0.107（NPU1 对比：medium 0.119–0.123）
- Python RTF：tiny 0.197 / base 0.224 / small 0.237 / medium 系列 0.425–0.458

## 复现命令（板端）

```bash
cd /root/huyuan/183_workspace/TTS_Train/Ehance_quant/fastenhancer-students.AXERA
bash setup.sh
bash run_ax650.sh samples/input_white_10db.wav out.wav tono9
bash run_ax650.sh samples/input_white_10db.wav out_py.wav duo/i10 --python --bench 2
```
