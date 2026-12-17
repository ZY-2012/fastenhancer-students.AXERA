"""AX650 NPU inference session for FastEnhancer core axmodels (pyaxengine only)."""
import os
import numpy as np


class Engine:
    def __init__(self, path, strict=True):
        self.path = str(path)
        if os.path.splitext(self.path)[1].lower() != ".axmodel":
            raise RuntimeError("this package only supports precompiled .axmodel on AX650")
        try:
            import axengine as axe
        except ImportError as e:
            raise RuntimeError(
                "axengine 不可用：请在 AX650 板端运行（pip install pyaxengine）"
            ) from e
        self.sess = axe.InferenceSession(self.path, providers=["AxEngineExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.output_names = [o.name for o in self.sess.get_outputs()]

    def run(self, inputs):
        feed = {name: np.ascontiguousarray(arr, dtype=np.float32)
                for name, arr in zip(self.input_names, inputs)}
        return self.sess.run(None, feed)
