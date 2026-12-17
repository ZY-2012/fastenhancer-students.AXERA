"""Compile core ONNX -> AXMODEL with Pulsar2 8.0 (AX650, NPU3 default).

Configuration: activation U16 / weight S8 / output U16, MinMax, SmoothQuant on,
highest_mix_precision=false, compiler.check=0 (no simulation; accuracy verified on board).
"""
import os, sys, json, subprocess, argparse
from common import HERE, MODELS, slug
from make_calib import build, BUILD

PULSAR2_HOME = os.environ.get("PULSAR2_HOME", os.path.expanduser("~/.cache/magnetar/pulsar2/8.0"))
PULSAR2 = os.path.join(PULSAR2_HOME, "bin", "pulsar2")


def write_config(name, target_hw="AX650", npu_mode="NPU3"):
    import onnx
    sp = slug(name)
    root = os.path.join(BUILD, sp)
    exp = os.path.join(root, "export")
    comp_dir = os.path.join(root, "compile")
    os.makedirs(comp_dir, exist_ok=True)
    meta = json.load(open(os.path.join(exp, "model_meta.json")))
    input_configs, input_processors = [], []
    for info in meta["inputs"]:
        input_configs.append({
            "tensor_name": info["name"],
            "calibration_dataset": os.path.join(exp, "calib_data", info["name"] + ".tar.gz"),
            "calibration_format": "Numpy",
            "calibration_size": 30,
            "calibration_mean": [],
            "calibration_std": [],
        })
        input_processors.append({
            "tensor_name": info["name"], "tensor_layout": "NCHW",
            "src_dtype": "FP32", "src_layout": "NCHW",
        })
    shapes = ";".join(f"{i['name']}:{'x'.join(str(d) for d in i['shape'])}" for i in meta["inputs"])
    cfg = {
        "input": os.path.join(exp, "model.onnx"),
        "output_dir": comp_dir,
        "output_name": "model.axmodel",
        "work_dir": os.path.join(comp_dir, "work"),
        "model_type": "ONNX",
        "target_hardware": target_hw,
        "npu_mode": npu_mode,
        "input_shapes": shapes,
        "onnx_opt": {"disable_onnx_optimization": False, "enable_onnxsim": False, "model_check": True},
        "quant": {
            "input_configs": input_configs,
            "calibration_method": "MinMax",
            "precision_analysis": True,
            "precision_analysis_method": "EndToEnd",
            "highest_mix_precision": False,
            "enable_smooth_quant": True,
            "layer_configs": [{
                "start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"],
                "data_type": "U16", "weight_data_type": "S8", "output_data_type": "U16",
            }],
        },
        "input_processors": input_processors,
        "compiler": {"check": 0},
    }
    path = os.path.join(comp_dir, "pulsar2_config.json")
    json.dump(cfg, open(path, "w"), indent=2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=MODELS)
    ap.add_argument("--npu", default="NPU3")
    args = ap.parse_args()
    if not os.path.exists(PULSAR2):
        print(f"pulsar2 not found at {PULSAR2}; set PULSAR2_HOME", file=sys.stderr)
        sys.exit(1)
    for name in args.models:
        build(name)
        cfg = write_config(name, npu_mode=args.npu)
        subprocess.run([PULSAR2, "build", "--config", cfg], check=True)
        print("compiled", name)


if __name__ == "__main__":
    main()
