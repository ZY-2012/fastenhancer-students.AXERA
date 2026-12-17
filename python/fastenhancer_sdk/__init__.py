import json
import os

from .engine import Engine
from .host import FastEnhancer

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(model_dir=None, model="tono9"):
    model_dir = model_dir or os.path.join(_HERE, "..", "..", "models")
    model_dir = os.path.abspath(model_dir)
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if model not in cfg["models"]:
        raise KeyError(f"unknown model '{model}'; available: {sorted(cfg['models'])}")
    return model_dir, cfg["models"][model]


def create(model_dir=None, model="tono9", strict=False, engine=None):
    md, mcfg = load_config(model_dir, model)
    model_path = os.path.join(md, mcfg["file"])
    eng = engine or Engine(model_path, strict=strict)
    return FastEnhancer(model_path, mcfg, engine=eng, strict=strict)
