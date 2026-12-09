"""Tests for the numpy detector (runs the real bundled model)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image
import pytest

from custom_components.headcount.const import MODEL_PATH
from custom_components.headcount.detector import (
    Detection,
    DetectorError,
    PersonDetector,
)


@pytest.fixture(scope="module")
def detector() -> PersonDetector:
    """Load the bundled model once."""
    return PersonDetector(MODEL_PATH)


def _jpeg(color: tuple[int, int, int], size: tuple[int, int] = (1280, 720)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG")
    return buffer.getvalue()


def test_model_loads(detector: PersonDetector) -> None:
    """The bundle loads and reports its input size."""
    assert detector.input_size == (416, 416)
    assert len(detector.model_sha256) == 64


@pytest.mark.parametrize("size", [(1280, 720), (720, 1280), (300, 200)])
def test_empty_scene(detector: PersonDetector, size: tuple[int, int]) -> None:
    """A plain image has nobody in it, whatever its shape."""
    assert detector.detect(_jpeg((90, 120, 150), size)) == []


def test_bad_image(detector: PersonDetector) -> None:
    """Undecodable data raises DetectorError."""
    with pytest.raises(DetectorError):
        detector.detect(b"not an image")


def test_missing_model(tmp_path) -> None:
    """A missing model file raises DetectorError."""
    with pytest.raises(DetectorError):
        PersonDetector(tmp_path / "missing.npz")


@pytest.mark.parametrize("size", [416, 640, 800])
def test_detail_sizes_on_empty_scene(detector: PersonDetector, size: int) -> None:
    """Every detail size (two passes above 416) runs and finds nobody."""
    assert detector.detect(_jpeg((90, 120, 150)), 0.4, 0.6, size) == []


@pytest.mark.parametrize(
    ("image_size", "detect_size", "tensor_hw"),
    [
        ((1280, 720), 800, (480, 800)),
        ((720, 1280), 800, (800, 480)),
        ((640, 480), 416, (320, 416)),
    ],
)
def test_preprocess_keeps_aspect_ratio(
    detector: PersonDetector,
    image_size: tuple[int, int],
    detect_size: int,
    tensor_hw: tuple[int, int],
) -> None:
    """The long side matches the detail size; both sides pad to 32."""
    tensor, ratio, height = detector.preprocess(
        _jpeg((0, 0, 0), image_size), detect_size
    )
    assert tensor.shape == (1, 3, *tensor_hw)
    assert ratio == pytest.approx(detect_size / max(image_size))
    assert height == pytest.approx(image_size[1], abs=2)


def _raw_output(
    rows: dict[int, tuple[float, float, float, float, float, int]],
) -> np.ndarray:
    """Build a raw 416x416 YOLOX output with the given rows set.

    Each row is (x offset, y offset, width, height, objectness, class) in
    model terms; width and height are in pixels and stored as logs.
    """
    raw = np.zeros((1, 52 * 52 + 26 * 26 + 13 * 13, 85), np.float32)
    for index, (dx, dy, width, height, objectness, cls) in rows.items():
        stride = 8 if index < 52 * 52 else 16 if index < 52 * 52 + 26 * 26 else 32
        raw[0, index, :4] = (dx, dy, np.log(width / stride), np.log(height / stride))
        raw[0, index, 4] = objectness
        raw[0, index, 5 + cls] = 0.9
    return raw


def test_postprocess_decodes_boxes_and_drops_duplicates(
    detector: PersonDetector,
) -> None:
    """Boxes map back to the source image; overlaps and non-people are dropped."""
    first_person = 20 * 52 + 10  # stride 8 cell at column 10, row 20
    raw = _raw_output(
        {
            first_person: (0.5, 0.5, 40, 100, 0.9, 0),
            # The same person seen from the next cell, slightly less sure.
            first_person + 1: (-0.5, 0.5, 40, 100, 0.8, 0),
            # A second person in a stride 32 cell at column 3, row 4.
            52 * 52 + 26 * 26 + 4 * 13 + 3: (0.5, 0.5, 64, 160, 0.9, 0),
            # A confident detection of something that is not a person.
            100: (0.5, 0.5, 40, 40, 0.9, 2),
        }
    )

    found = detector.postprocess(raw, 0.5, 0.4, 0.6, 416, 416)

    assert [d.score for d in found] == [0.81, 0.81]
    # Model pixels are divided by the 0.5 ratio to give source pixels.
    assert sorted(d.box for d in found) == [
        (128.0, 228.0, 208.0, 428.0),
        (160.0, 128.0, 288.0, 448.0),
    ]


def test_postprocess_nothing_above_threshold(detector: PersonDetector) -> None:
    """Scores below the minimum are ignored."""
    raw = _raw_output({0: (0.5, 0.5, 40, 100, 0.3, 0)})
    assert detector.postprocess(raw, 1.0, 0.4, 0.6, 416, 416) == []


def test_large_people_come_from_trained_size_pass(
    detector: PersonDetector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Above 416, close people come from the 416 pass, the rest from the large one."""
    small = Detection(score=0.8, box=(10.0, 10.0, 30.0, 60.0))
    split_half = Detection(score=0.7, box=(100.0, 100.0, 200.0, 500.0))
    whole = Detection(score=0.9, box=(100.0, 50.0, 300.0, 650.0))
    passes = {800: [small, split_half], 416: [whole, small]}

    def fake_detect_once(
        _image: bytes, _score: float, _iou: float, size: int
    ) -> tuple[list[Detection], float]:
        return passes[size], 720.0

    monkeypatch.setattr(detector, "_detect_once", fake_detect_once)

    found = detector.detect(b"jpeg", 0.4, 0.6, 800)

    assert found == [whole, small]
