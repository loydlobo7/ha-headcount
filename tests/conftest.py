"""Fixtures for HeadCount tests."""

from __future__ import annotations

from collections.abc import Generator
from unittest.mock import AsyncMock, patch

from homeassistant.components.camera import Image
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.headcount.const import (
    CONF_EXCLUDED_CAMERAS,
    CONF_MIN_SCORE,
    DOMAIN,
)
from custom_components.headcount.detector import Detection

TWO_PEOPLE = [
    Detection(score=0.9, box=(1.0, 2.0, 30.0, 80.0)),
    Detection(score=0.7, box=(40.0, 2.0, 70.0, 80.0)),
]


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations: None) -> None:
    """Load integrations from custom_components."""


@pytest.fixture
def mock_config_entry() -> MockConfigEntry:
    """Return the people counter config entry."""
    return MockConfigEntry(
        domain=DOMAIN,
        title="HeadCount",
        options={CONF_MIN_SCORE: 0.4, CONF_EXCLUDED_CAMERAS: []},
    )


@pytest.fixture
def mock_detect() -> Generator[AsyncMock]:
    """Patch detection so tests do not run the model."""
    with patch(
        "custom_components.headcount.detector.PersonDetector.detect",
        return_value=TWO_PEOPLE,
    ) as detect:
        yield detect


@pytest.fixture
def mock_snapshot() -> Generator[AsyncMock]:
    """Patch camera snapshots."""
    with patch(
        "custom_components.headcount.coordinator.camera.async_get_image",
        return_value=Image("image/jpeg", b"jpeg"),
    ) as snapshot:
        yield snapshot


@pytest.fixture
def camera_device(hass: HomeAssistant) -> dr.DeviceEntry:
    """Create a camera device from another brand, in the living room."""
    brand_entry = MockConfigEntry(domain="somebrand")
    brand_entry.add_to_hass(hass)
    area = ar.async_get(hass).async_create("Living room")
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=brand_entry.entry_id,
        identifiers={("somebrand", "cam1")},
        name="Living room cam",
        manufacturer="Some brand",
    )
    return dr.async_get(hass).async_update_device(device.id, area_id=area.id)


def add_camera(
    hass: HomeAssistant,
    object_id: str,
    device: dr.DeviceEntry | None,
    *,
    disabled: bool = False,
) -> er.RegistryEntry:
    """Register a camera entity (optionally on a device) and give it a state."""
    entry = er.async_get(hass).async_get_or_create(
        "camera",
        "somebrand",
        object_id,
        suggested_object_id=object_id,
        device_id=device.id if device else None,
        disabled_by=er.RegistryEntryDisabler.USER if disabled else None,
    )
    hass.states.async_set(entry.entity_id, "idle", {"friendly_name": object_id})
    return entry
