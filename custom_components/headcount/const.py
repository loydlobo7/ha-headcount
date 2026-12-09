"""Constants for the HeadCount integration."""

from __future__ import annotations

from datetime import timedelta
import logging
from pathlib import Path

DOMAIN = "headcount"
LOGGER = logging.getLogger(__package__)

MODEL_PATH = Path(__file__).parent / "model" / "yolox_nano.npz"

CONF_MIN_SCORE = "min_score"
CONF_EXCLUDED_CAMERAS = "excluded_cameras"
CONF_DETAIL = "detail"

DEFAULT_MIN_SCORE = 0.4
MIN_SCORE_RANGE = (0.2, 0.9)
# People standing close together overlap a lot; 0.6 keeps them apart while
# still merging duplicate boxes for one person.
IOU_THRESHOLD = 0.6

# Detection detail: the image's longer side when fed to the model. Higher
# finds smaller, more distant people (crowds) but takes longer. Measured on
# test photos, a group of about 70 people counted 10 / 26 / 35.
DETAIL_SIZES: dict[str, int] = {"fast": 416, "balanced": 640, "accurate": 800}
DEFAULT_DETAIL = "accurate"

# How often each camera is counted. Detection runs one image at a time, so
# with many cameras on a slow machine each one is simply counted less often.
SCAN_INTERVAL = timedelta(seconds=10)
IMAGE_TIMEOUT = 10
# Snapshot width to ask cameras for. Above the largest detail size so
# distant people keep enough pixels; the JPEG decoder downsizes cheaply.
SNAPSHOT_WIDTH = 1280

# Wait for camera changes to settle before reloading (for example while an
# integration adds several cameras at once).
RELOAD_DELAY = 10

# Camera entities whose id contains one of these are low resolution
# variants. When a device has several streams the others are preferred:
# distant people in a crowd need the pixels.
LOW_RES_HINTS = ("fluent", "sub", "low")
