"""Tests for setup, model loading and diagnostics."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.headcount.detector import DetectorError
from custom_components.headcount.diagnostics import async_get_config_entry_diagnostics

from .conftest import add_camera


async def test_model_load_failure(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """A model that cannot be loaded stops setup with an error."""
    mock_config_entry.add_to_hass(hass)
    with patch(
        "custom_components.headcount.PersonDetector",
        side_effect=DetectorError("corrupt bundle"),
    ):
        assert not await hass.config_entries.async_setup(mock_config_entry.entry_id)
    assert mock_config_entry.state is ConfigEntryState.SETUP_ERROR


async def test_unload(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
) -> None:
    """The entry unloads cleanly."""
    add_camera(hass, "living_room_cam", camera_device)
    mock_config_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)

    assert await hass.config_entries.async_unload(mock_config_entry.entry_id)
    assert mock_config_entry.state is ConfigEntryState.NOT_LOADED


async def test_diagnostics(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
) -> None:
    """Diagnostics show options, the model and each sensor."""
    add_camera(hass, "living_room_cam", camera_device)
    mock_config_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)

    result = await async_get_config_entry_diagnostics(hass, mock_config_entry)

    assert result["options"] == dict(mock_config_entry.options)
    assert len(result["model"]["source_sha256"]) == 64
    assert result["model"]["input_size"] == (416, 416)
    [sensor] = result["sensors"]
    assert sensor["state"] == "2"
    assert sensor["camera"] == "camera.living_room_cam"
    assert sensor["device_id"] == camera_device.id
    assert isinstance(sensor["detection_time_ms"], int)
