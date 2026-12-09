"""Person detector that runs a YOLOX model with numpy only.

Home Assistant's container image (Alpine, musl) has no onnxruntime or OpenCV
wheels, so the model graph (converted offline by `tools/convert_model.py`) is
executed here with plain numpy. Only the handful of operators YOLOX needs are
implemented. Nothing in this module imports Home Assistant, so it can be
tested and benchmarked on its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageOps

PERSON_CLASS = 0
STRIDES = (8, 16, 32)
PAD_VALUE = 114.0
# Raw box size outputs are exponentiated; clamp them so a corrupt frame can
# never overflow to infinity.
MAX_LOG_SIZE = 10.0
# Above the trained size, people taller than this share of the image are
# taken from a pass at the trained size instead. Run larger than it was
# trained for, the model splits someone filling the frame into two boxes.
LARGE_PERSON_SHARE = 0.4
# Overlap band where both passes may report the same person; the final
# suppression merges those.
LARGE_PERSON_OVERLAP = 0.75


@dataclass(frozen=True, slots=True)
class Detection:
    """One detected person in source image pixel coordinates."""

    score: float
    box: tuple[float, float, float, float]

    @property
    def height(self) -> float:
        """Box height in pixels."""
        return self.box[3] - self.box[1]


class DetectorError(Exception):
    """Raised when an image or model cannot be processed."""


class PersonDetector:
    """Count people in still images with a YOLOX model."""

    def __init__(self, model_path: Path) -> None:
        """Load the model bundle (blocking: call from an executor)."""
        try:
            with np.load(model_path, allow_pickle=False) as data:
                graph = json.loads(data["__graph__"].tobytes())
                self._weights = {
                    key: data[key] for key in data.files if key != "__graph__"
                }
        except (OSError, KeyError, ValueError) as err:
            raise DetectorError(f"Cannot load model {model_path}: {err}") from err

        self._nodes: list[dict[str, Any]] = graph["nodes"]
        self._input: str = graph["input"]
        self._output: str = graph["output"]
        _, _, self._height, self._width = graph["input_shape"]
        self.model_sha256: str = graph.get("source_sha256", "")

        for node in self._nodes:
            if node["op"] not in _OPS:
                raise DetectorError(f"Unsupported operator {node['op']}")
            if any(d != 1 for d in node["a"].get("dilations", [1])):
                raise DetectorError("Dilated convolutions are not supported")

        # Index of the last node that reads each tensor, so intermediate
        # results can be freed as soon as possible and memory stays low.
        self._last_use: dict[str, int] = {}
        for index, node in enumerate(self._nodes):
            for name in node["in"]:
                self._last_use[name] = index

        self._grid_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    @property
    def input_size(self) -> tuple[int, int]:
        """Size the model was trained at, as (width, height)."""
        return self._width, self._height

    def detect(
        self,
        image_bytes: bytes,
        min_score: float = 0.5,
        iou_threshold: float = 0.45,
        size: int | None = None,
    ) -> list[Detection]:
        """Return the people found in an encoded image (JPEG, PNG and so on).

        `size` is the length of the image's longer side when it is fed to the
        model. Larger finds smaller (more distant) people, which matters in
        crowds, but costs time roughly in proportion to the pixel count.
        Defaults to the size the model was trained at.

        Above the trained size a second pass at the trained size supplies
        the large (close) people, see `LARGE_PERSON_SHARE`.
        """
        trained = max(self._width, self._height)
        size = size or trained
        found, image_height = self._detect_once(
            image_bytes, min_score, iou_threshold, size
        )
        if size <= trained:
            return found

        large = LARGE_PERSON_SHARE * image_height
        small_people = [d for d in found if d.height < large]
        close, _ = self._detect_once(image_bytes, min_score, iou_threshold, trained)
        large_people = [d for d in close if d.height >= large * LARGE_PERSON_OVERLAP]
        return _merge(small_people + large_people, iou_threshold)

    def _detect_once(
        self, image_bytes: bytes, min_score: float, iou_threshold: float, size: int
    ) -> tuple[list[Detection], float]:
        """Run one pass; also return the source image height."""
        tensor, ratio, image_height = self.preprocess(image_bytes, size)
        raw = self.run(tensor)
        found = self.postprocess(
            raw, ratio, min_score, iou_threshold, tensor.shape[2], tensor.shape[3]
        )
        return found, image_height

    def preprocess(
        self, image_bytes: bytes, size: int | None = None
    ) -> tuple[np.ndarray, float, float]:
        """Scale an image into the model input tensor (BGR, 0 to 255).

        The aspect ratio is kept and each side is padded up to a multiple of
        32 (the model's coarsest stride), so a 16:9 camera does not pay for
        a square input full of padding.

        Returns the tensor, the ratio that maps model coordinates back to the
        source image, and the source image height in pixels.
        """
        size = size or max(self._width, self._height)
        try:
            image: Image.Image = Image.open(io.BytesIO(image_bytes))
            full_width = image.width
            # Let the JPEG decoder downscale while decoding. A 4K snapshot
            # then costs a fraction of a full decode on a small device.
            image.draft("RGB", (size, size))
            draft_scale = image.width / full_width
            image = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as err:
            raise DetectorError(f"Cannot decode image: {err}") from err

        ratio = size / max(image.width, image.height)
        new_width = max(1, round(image.width * ratio))
        new_height = max(1, round(image.height * ratio))
        resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)

        stride = STRIDES[-1]
        height = -(-new_height // stride) * stride
        width = -(-new_width // stride) * stride
        canvas = np.full((height, width, 3), PAD_VALUE, np.float32)
        canvas[:new_height, :new_width] = np.asarray(resized, np.float32)[..., ::-1]
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None])
        # Boxes are divided by this ratio, which maps model coordinates back
        # to the full-size image the camera sent (before draft downscaling).
        source_ratio = ratio * draft_scale
        return tensor, source_ratio, new_height / source_ratio

    def run(self, tensor: np.ndarray) -> np.ndarray:
        """Execute the model graph and return its raw output."""
        env: dict[str, np.ndarray] = {self._input: tensor}
        for index, node in enumerate(self._nodes):
            args = [
                env[name] if name in env else self._weights[name]
                for name in node["in"]
                if name
            ]
            env[node["out"][0]] = _OPS[node["op"]](args, node["a"])
            for name in node["in"]:
                if self._last_use.get(name) == index and name != self._output:
                    env.pop(name, None)
        return env[self._output]

    def postprocess(
        self,
        raw: np.ndarray,
        ratio: float,
        min_score: float,
        iou_threshold: float,
        input_height: int,
        input_width: int,
    ) -> list[Detection]:
        """Decode YOLOX output into person boxes after non-maximum suppression."""
        output = raw[0]
        scores = output[:, 4] * output[:, 5 + PERSON_CLASS]
        keep = scores >= min_score
        if not keep.any():
            return []

        grids, strides = self._grids_for(input_height, input_width)
        output = output[keep]
        scores = scores[keep]
        strides = strides[keep]
        centers = (output[:, :2] + grids[keep]) * strides
        sizes = np.exp(np.minimum(output[:, 2:4], MAX_LOG_SIZE)) * strides
        boxes = np.concatenate((centers - sizes / 2, centers + sizes / 2), axis=1)
        boxes /= ratio

        kept = _nms(boxes, scores, iou_threshold)
        return [
            Detection(
                score=round(float(scores[i]), 3),
                box=tuple(round(float(v), 1) for v in boxes[i]),  # type: ignore[arg-type]
            )
            for i in kept
        ]

    def _grids_for(self, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Cell offsets and strides for each output row at an input size."""
        if (cached := self._grid_cache.get((height, width))) is not None:
            return cached
        grids: list[np.ndarray] = []
        strides: list[np.ndarray] = []
        for stride in STRIDES:
            rows, cols = height // stride, width // stride
            ys, xs = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
            grids.append(np.stack((xs, ys), axis=2).reshape(-1, 2))
            strides.append(np.full((rows * cols, 1), stride))
        result = (
            np.concatenate(grids).astype(np.float32),
            np.concatenate(strides).astype(np.float32),
        )
        self._grid_cache[(height, width)] = result
        return result


def _merge(found: list[Detection], iou_threshold: float) -> list[Detection]:
    """Suppress duplicates across passes, highest score first."""
    if not found:
        return []
    boxes = np.array([d.box for d in found], dtype=np.float32)
    scores = np.array([d.score for d in found], dtype=np.float32)
    return [found[i] for i in _nms(boxes, scores, iou_threshold)]


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Greedy non-maximum suppression, returns kept indices."""
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    order = scores.argsort()[::-1]
    kept: list[int] = []
    while order.size:
        best = int(order[0])
        kept.append(best)
        rest = order[1:]
        inter_w = np.maximum(
            np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest]), 0
        )
        inter_h = np.maximum(
            np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest]), 0
        )
        inter = inter_w * inter_h
        union = areas[best] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= threshold]
    return kept


# ---------------------------------------------------------------------------
# Operators. Each takes the list of input arrays and the node attributes.
# Tensors keep the ONNX NCHW layout with a batch size of 1.
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # tanh form is numerically stable and never warns on overflow.
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _windows(x: np.ndarray, kernel_h: int, kernel_w: int) -> np.ndarray:
    """Sliding (C, H', W', kh, kw) windows over a (C, H, W) array, no copy."""
    # A window of 1 on the channel axis keeps channels separate; drop it.
    return sliding_window_view(x, (1, kernel_h, kernel_w))[:, :, :, 0]


def _op_conv(args: list[np.ndarray], attrs: dict[str, Any]) -> np.ndarray:
    x, weight = args[0][0], args[1]
    bias = args[2] if len(args) > 2 else None
    group = attrs.get("group", 1)
    kernel_h, kernel_w = attrs.get("kernel_shape", weight.shape[2:])
    stride_h, stride_w = attrs.get("strides", [1, 1])
    pad_top, pad_left, pad_bottom, pad_right = attrs.get("pads", [0, 0, 0, 0])
    channels, height, width = x.shape

    if (
        group == 1
        and kernel_h == kernel_w == 1
        and stride_h == stride_w == 1
        and not any((pad_top, pad_left, pad_bottom, pad_right))
    ):
        # Pointwise convolution is a plain matrix multiply.
        out = weight.reshape(weight.shape[0], channels) @ x.reshape(channels, -1)
        out = out.reshape(-1, height, width)
    else:
        padded = np.pad(x, ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)))
        out_h = (padded.shape[1] - kernel_h) // stride_h + 1
        out_w = (padded.shape[2] - kernel_w) // stride_w + 1
        if group == 1:
            windows = _windows(padded, kernel_h, kernel_w)[:, ::stride_h, ::stride_w]
            out = np.tensordot(weight, windows, axes=([1, 2, 3], [0, 3, 4]))
        elif group == channels == weight.shape[0] and weight.shape[1] == 1:
            # Depthwise: one multiply-add per kernel tap over all channels.
            out = np.zeros((channels, out_h, out_w), np.float32)
            for dy in range(kernel_h):
                rows = slice(dy, dy + stride_h * (out_h - 1) + 1, stride_h)
                for dx in range(kernel_w):
                    cols = slice(dx, dx + stride_w * (out_w - 1) + 1, stride_w)
                    out += weight[:, 0, dy, dx, None, None] * padded[:, rows, cols]
        else:
            raise DetectorError(f"Unsupported convolution group {group}")

    if bias is not None:
        out += bias[:, None, None]
    return out[None].astype(np.float32, copy=False)


def _op_maxpool(args: list[np.ndarray], attrs: dict[str, Any]) -> np.ndarray:
    x = args[0][0]
    kernel_h, kernel_w = attrs["kernel_shape"]
    stride_h, stride_w = attrs.get("strides", [1, 1])
    pad_top, pad_left, pad_bottom, pad_right = attrs.get("pads", [0, 0, 0, 0])
    padded = np.pad(
        x,
        ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)),
        constant_values=-np.inf,
    )
    windows = _windows(padded, kernel_h, kernel_w)
    return windows[:, ::stride_h, ::stride_w].max(axis=(3, 4))[None]


def _op_resize(args: list[np.ndarray], attrs: dict[str, Any]) -> np.ndarray:
    scales = attrs["scales"]
    if attrs.get("mode", "nearest") != "nearest" or any(s != int(s) for s in scales):
        raise DetectorError("Only integer nearest-neighbour resize is supported")
    out = args[0]
    for axis, scale in enumerate(scales):
        if scale != 1:
            out = out.repeat(int(scale), axis=axis)
    return out


def _op_slice(args: list[np.ndarray], attrs: dict[str, Any]) -> np.ndarray:
    x = args[0]
    axes = attrs.get("axes", list(range(len(attrs["starts"]))))
    steps = attrs.get("steps", [1] * len(axes))
    index: list[slice] = [slice(None)] * x.ndim
    for start, end, axis, step in zip(
        attrs["starts"], attrs["ends"], axes, steps, strict=True
    ):
        index[axis] = slice(start, end, step)
    return x[tuple(index)]


def _op_reshape(args: list[np.ndarray], attrs: dict[str, Any]) -> np.ndarray:
    x = args[0]
    shape = [x.shape[i] if dim == 0 else dim for i, dim in enumerate(attrs["shape"])]
    return x.reshape(shape)


_OPS: dict[str, Callable[[list[np.ndarray], dict[str, Any]], np.ndarray]] = {
    "Add": lambda a, _: a[0] + a[1],
    "Concat": lambda a, attrs: np.concatenate(a, axis=attrs["axis"]),
    "Conv": _op_conv,
    "MaxPool": _op_maxpool,
    "Mul": lambda a, _: a[0] * a[1],
    "Reshape": _op_reshape,
    "Resize": _op_resize,
    "Sigmoid": lambda a, _: _sigmoid(a[0]),
    "SiLU": lambda a, _: a[0] * _sigmoid(a[0]),
    "Slice": _op_slice,
    "Transpose": lambda a, attrs: a[0].transpose(attrs["perm"]),
}
