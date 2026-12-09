"""Compare people counts across detection settings on real images.

    python tools/evaluate.py yolox_nano.onnx images/*.jpg \
        --sizes 416 640 800 960 --ious 0.45 0.6 --scores 0.3 0.4 \
        --draw out/ --draw-size 640 --draw-iou 0.6 --draw-score 0.3

Use it on a camera snapshot where the true number of people is known (for
example a frame where the sensor under-counted). For every size it also
checks the numpy engine against onnxruntime with a dynamic input shape.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime
from PIL import Image, ImageDraw

_DETECTOR_FILE = (
    Path(__file__).resolve().parents[1]
    / "custom_components"
    / "headcount"
    / "detector.py"
)
_spec = importlib.util.spec_from_file_location("detector", _DETECTOR_FILE)
assert _spec and _spec.loader
_detector = importlib.util.module_from_spec(_spec)
sys.modules["detector"] = _detector
_spec.loader.exec_module(_detector)

BUNDLE = _DETECTOR_FILE.parent / "model" / "yolox_nano.npz"


def _dynamic_session(onnx_path: Path) -> onnxruntime.InferenceSession:
    """Open the ONNX model with free height and width for reference runs."""
    model = onnx.load(str(onnx_path))
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_param, dims[3].dim_param = "height", "width"
    out_dims = model.graph.output[0].type.tensor_type.shape.dim
    out_dims[1].dim_param = "anchors"
    options = onnxruntime.SessionOptions()
    # The model declares a fixed output shape; other sizes only warn.
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(model.SerializeToString(), options)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--sizes", type=int, nargs="+", default=[416, 640])
    parser.add_argument("--ious", type=float, nargs="+", default=[0.45])
    parser.add_argument("--scores", type=float, nargs="+", default=[0.4])
    parser.add_argument("--draw", type=Path)
    parser.add_argument("--draw-size", type=int, default=640)
    parser.add_argument("--draw-iou", type=float, default=0.45)
    parser.add_argument("--draw-score", type=float, default=0.4)
    args = parser.parse_args()

    detector = _detector.PersonDetector(BUNDLE)
    session = _dynamic_session(args.onnx)
    input_name = session.get_inputs()[0].name
    worst = 0.0

    header = (
        "image".ljust(22)
        + "size  ms   "
        + "  ".join(
            f"iou{iou:.2f}/s{score:.2f}" for iou in args.ious for score in args.scores
        )
    )
    print(header)
    for path in args.images:
        data = path.read_bytes()
        for size in args.sizes:
            tensor, ratio, _height = detector.preprocess(data, size)
            start = time.perf_counter()
            raw = detector.run(tensor)
            elapsed = (time.perf_counter() - start) * 1000
            reference = session.run(None, {input_name: tensor})[0]
            worst = max(worst, float(np.abs(raw - reference).max()))
            counts = [
                len(
                    detector.postprocess(
                        raw, ratio, score, iou, tensor.shape[2], tensor.shape[3]
                    )
                )
                for iou in args.ious
                for score in args.scores
            ]
            print(
                f"{path.name[:21]:<22}{size:<6}{elapsed:<5.0f}"
                + "  ".join(f"{c:>12}" for c in counts)
            )
        # What the sensor reports: detect() adds the large-person pass
        # above the trained size.
        sensor = []
        for size in args.sizes:
            start = time.perf_counter()
            found = detector.detect(data, args.scores[0], args.ious[0], size)
            elapsed = (time.perf_counter() - start) * 1000
            sensor.append(f"{size}: {len(found)} ({elapsed:.0f} ms)")
        print(f"{'':<22}sensor  " + ", ".join(sensor))
        if args.draw:
            _draw(detector, data, path, args)

    print(f"numpy vs onnxruntime worst difference: {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("FAIL: numpy output differs from onnxruntime")
    print("PASS")


def _draw(detector, data: bytes, path: Path, args: argparse.Namespace) -> None:
    """Save the image with the chosen setting's boxes drawn on it."""
    args.draw.mkdir(parents=True, exist_ok=True)
    found = detector.detect(data, args.draw_score, args.draw_iou, args.draw_size)
    image = Image.open(io.BytesIO(data)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for det in found:
        draw.rectangle(det.box, outline=(255, 0, 0), width=3)
        draw.text(
            (det.box[0] + 3, det.box[1] + 2), f"{det.score:.2f}", fill=(255, 255, 0)
        )
    draw.text((10, 10), f"{len(found)} people", fill=(255, 255, 0))
    image.save(args.draw / f"{path.stem}_s{args.draw_size}.jpg", quality=85)


if __name__ == "__main__":
    main()
