"""Convert a YOLOX ONNX model into the numpy bundle the integration loads.

Run on a development machine (needs the `onnx` package, which is not
available in Home Assistant):

    python tools/convert_model.py yolox_nano.onnx \
        custom_components/headcount/model/yolox_nano.npz

The bundle holds every weight tensor plus the graph as JSON, so Home Assistant
only needs numpy to run the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

SUPPORTED_OPS = {
    "Add",
    "Concat",
    "Conv",
    "MaxPool",
    "Mul",
    "Reshape",
    "Resize",
    "Sigmoid",
    "Slice",
    "Transpose",
}

# Inputs that are small integer constants are folded into node attributes
# so the runtime never has to look them up.
CONSTANT_INPUTS = {
    "Slice": {1: "starts", 2: "ends", 3: "axes", 4: "steps"},
    "Reshape": {1: "shape"},
    "Resize": {2: "scales"},
}


def _attrs(node: onnx.NodeProto) -> dict:
    out = {}
    for attr in node.attribute:
        value = onnx.helper.get_attribute_value(attr)
        if isinstance(value, bytes):
            value = value.decode()
        elif isinstance(value, list):
            value = [v.decode() if isinstance(v, bytes) else v for v in value]
        out[attr.name] = value
    return out


def convert(src: Path, dst: Path) -> None:
    """Convert `src` (ONNX) into `dst` (npz bundle)."""
    model = onnx.load(str(src))
    graph = model.graph
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}

    nodes: list[dict] = []
    for node in graph.node:
        if node.op_type not in SUPPORTED_OPS:
            raise SystemExit(f"Unsupported op {node.op_type} in {node.name}")
        attrs = _attrs(node)
        inputs = list(node.input)
        for index, name in CONSTANT_INPUTS.get(node.op_type, {}).items():
            if index < len(inputs) and inputs[index]:
                attrs[name] = inits[inputs[index]].tolist()
        # Keep only real tensor inputs: graph inputs, node outputs or weights
        # (Conv weight and bias).
        if node.op_type in CONSTANT_INPUTS:
            inputs = inputs[:1]
        nodes.append(
            {"op": node.op_type, "in": inputs, "out": list(node.output), "a": attrs}
        )

    nodes = _fuse_silu(nodes)

    weights = {}
    for node in nodes:
        for name in node["in"][1:]:
            if name in inits:
                weights[name] = inits[name].astype(np.float32)
    weights = _safe_names(weights, nodes)

    graph_json = {
        "input": graph.input[0].name,
        "input_shape": [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim],
        "output": graph.output[0].name,
        "nodes": nodes,
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
    }
    blob = np.frombuffer(json.dumps(graph_json).encode(), dtype=np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, __graph__=blob, **weights)
    print(f"Wrote {dst} ({dst.stat().st_size} bytes, {len(nodes)} nodes)")


def _fuse_silu(nodes: list[dict]) -> list[dict]:
    """Replace Sigmoid + Mul(x, sigmoid(x)) pairs with a single SiLU node."""
    consumers: dict[str, int] = {}
    for node in nodes:
        for name in node["in"]:
            consumers[name] = consumers.get(name, 0) + 1
    sigmoid_of = {n["out"][0]: n["in"][0] for n in nodes if n["op"] == "Sigmoid"}
    fused_sigmoids: set[str] = set()
    out: list[dict] = []
    for node in nodes:
        if node["op"] == "Mul" and len(node["in"]) == 2:
            a, b = node["in"]
            for sig, other in ((a, b), (b, a)):
                if sigmoid_of.get(sig) == other and consumers.get(sig) == 1:
                    fused_sigmoids.add(sig)
                    node = {"op": "SiLU", "in": [other], "out": node["out"], "a": {}}
                    break
        out.append(node)
    return [
        n for n in out if not (n["op"] == "Sigmoid" and n["out"][0] in fused_sigmoids)
    ]


def _safe_names(weights: dict, nodes: list[dict]) -> dict:
    """Rename weights to npz-safe keys and rewrite node references."""
    mapping = {name: f"w{index}" for index, name in enumerate(sorted(weights))}
    for node in nodes:
        node["in"] = [mapping.get(name, name) for name in node["in"]]
    return {mapping[name]: value for name, value in weights.items()}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    convert(args.src, args.dst)


if __name__ == "__main__":
    main()
