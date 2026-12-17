"""Extract NPU-friendly neural core from full FastEnhancer streaming ONNX.

Original weights export includes host STFT/ISTFT (DFT ops) + neural core.
Pulsar2 8.0 has no DFT operator and no FP64, so the graph is split:
  host: waveform buffers + STFT/compress + decompress/ISTFT/overlap-add
  core: comp_spec [1,512,1,2] + GRU caches -> complex mask [1,512,1,2] + new caches
The original opset-20 DFT `axis` input is dropped and opset lowered to 18.
"""
import os, sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
from common import onnx_path, slug, HERE

CORE_SPEC = "comp_spec"
MASK_NAME = "mask"


def extract(name, out_path=None):
    m = onnx.load(onnx_path(name))
    in_names = [i.name for i in m.graph.input]
    out_names = [o.name for o in m.graph.output]
    cache_in_orig = [n for n in in_names if n not in ("wav_in", "cache_in_0", "cache_in_1")]
    k = len(cache_in_orig)
    cache_out_orig = [f"cache_out_{2+i}" for i in range(k)]
    mask_orig = "permute_5"
    boundary_in = {"mul_1": CORE_SPEC}
    for i, c in enumerate(cache_in_orig):
        boundary_in[c] = f"cache_in_{i}"
    boundary_out_names = {"permute_5": MASK_NAME}
    for i, c in enumerate(cache_out_orig):
        boundary_out_names[c] = f"cache_out_{i}"

    prod = {o: n for n in m.graph.node for o in n.output}
    needed_nodes = set()
    visited_vals = set()

    def visit_value(v):
        if v in visited_vals:
            return
        visited_vals.add(v)
        if v in boundary_in:
            return
        if v in prod:
            pn = prod[v]
            if id(pn) in needed_nodes:
                return
            needed_nodes.add(id(pn))
            for inp in pn.input:
                if inp:
                    visit_value(inp)

    for v in [mask_orig] + cache_out_orig:
        visit_value(v)

    nodes_new = []
    used_init = set()
    for n in m.graph.node:
        if id(n) not in needed_nodes:
            continue
        new_in = [boundary_in.get(x, x) for x in n.input]
        new_out = [boundary_out_names.get(x, x) for x in n.output]
        nn = helper.make_node(n.op_type, new_in, new_out, name=n.name)
        nn.attribute.extend(n.attribute)
        nodes_new.append(nn)
        for x in n.input:
            if x:
                used_init.add(x)

    inits_new = []
    for ini in m.graph.initializer:
        if ini.name in used_init:
            inits_new.append(numpy_helper.from_array(numpy_helper.to_array(ini), name=ini.name))

    vi_map = {vi.name: vi for vi in m.graph.value_info}
    vi_map.update({vi.name: vi for vi in m.graph.input})
    vi_map.update({vi.name: vi for vi in m.graph.output})

    def vi(name, orig_name):
        old = vi_map[orig_name]
        dims = [d.dim_value if d.dim_value > 0 else 0 for d in old.type.tensor_type.shape.dim]
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    inputs_new = [vi(CORE_SPEC, "mul_1")] + [vi(f"cache_in_{i}", c) for i, c in enumerate(cache_in_orig)]
    outputs_new = [vi(MASK_NAME, "permute_5")] + [vi(f"cache_out_{i}", c) for i, c in enumerate(cache_out_orig)]
    graph = helper.make_graph(nodes_new, f"fastenhancer_core_{slug(name)}",
                              inputs_new, outputs_new, initializer=inits_new)
    opset = m.opset_import[0]
    opset.version = 18  # Pulsar2 frontend needs Cast opset < 19; DFT is not in core
    model = helper.make_model(graph, opset_imports=[opset])
    model.ir_version = min(m.ir_version, 9)
    onnx.checker.check_model(model)
    out_path = out_path or os.path.join(HERE, "build", slug(name), "export", "model.onnx")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    onnx.save(model, out_path)
    return out_path


if __name__ == "__main__":
    names = sys.argv[1:] or ["tono9"]
    for n in names:
        print("extracted", n, "->", extract(n))
