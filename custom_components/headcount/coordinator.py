"""Per camera update coordinator for the people counter."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import TYPE_CHECKING

from homeassistant.components import camera
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed

from .const import (
    CONF_DETAIL,
    CONF_MIN_SCORE,
    DEFAULT_DETAIL,
    DEFAULT_MIN_SCORE,
    DETAIL_SIZES,
    DOMAIN,
    IMAGE_TIMEOUT,
    IOU_THRESHOLD,
    LOGGER,
    SCAN_INTERVAL,
    SNAPSHOT_WIDTH,
)
from .detector import Detection, DetectorError

if TYPE_CHECKING:
    from . import PeopleCounterConfigEntry


@dataclass(frozen=True, slots=True)
class PeopleCount:
    """Result of counting one camera snapshot."""

    count: int
    detections: list[Detection]
    duration_ms: int


class PeopleCountCoordinator(DataUpdateCoordinator[PeopleCount]):
    """Grab a snapshot from one camera and count the people in it."""

    config_entry: PeopleCounterConfigEntry

    def __init__(
        self,
        hass: HomeAssistant,
        entry: PeopleCounterConfigEntry,
        camera_entity_id: str,
    ) -> None:
        """Initialize the coordinator for one camera."""
        super().__init__(
            hass,
            LOGGER,
            config_entry=entry,
            name=f"{DOMAIN} {camera_entity_id}",
            update_interval=SCAN_INTERVAL,
        )
        self.camera_entity_id = camera_entity_id

    async def _async_update_data(self) -> PeopleCount:
        """Fetch a snapshot and run detection on it."""
        try:
            image = await camera.async_get_image(
                self.hass,
                self.camera_entity_id,
                timeout=IMAGE_TIMEOUT,
                width=SNAPSHOT_WIDTH,
            )
        except HomeAssistantError as err:
            raise UpdateFailed(
                translation_domain=DOMAIN,
                translation_key="snapshot_failed",
                translation_placeholders={
                    "camera": self.camera_entity_id,
                    "error": str(err),
                },
            ) from err

        runtime = self.config_entry.runtime_data
        options = self.config_entry.options
        min_score = options.get(CONF_MIN_SCORE, DEFAULT_MIN_SCORE)
        size = DETAIL_SIZES.get(
            options.get(CONF_DETAIL, DEFAULT_DETAIL), DETAIL_SIZES[DEFAULT_DETAIL]
        )
        async with runtime.lock:
            start = time.monotonic()
            try:
                detections = await self.hass.async_add_executor_job(
                    runtime.detector.detect,
                    image.content,
                    min_score,
                    IOU_THRESHOLD,
                    size,
                )
            except DetectorError as err:
                raise UpdateFailed(
                    translation_domain=DOMAIN,
                    translation_key="detection_failed",
                    translation_placeholders={
                        "camera": self.camera_entity_id,
                        "error": str(err),
                    },
                ) from err
            duration_ms = round((time.monotonic() - start) * 1000)

        return PeopleCount(
            count=len(detections), detections=detections, duration_ms=duration_ms
        )
