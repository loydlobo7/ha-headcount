"""Tests for the people count sensors."""

from __future__ import annotations

from datetime import timedelta
from unittest.mock import AsyncMock

from freezegun.api import FrozenDateTimeFactory
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, STATE_UNAVAILABLE
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr, entity_registry as er
import pytest
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)

from custom_components.headcount.const import (
    CONF_DETAIL,
    CONF_EXCLUDED_CAMERAS,
    CONF_MIN_SCORE,
    DOMAIN,
    RELOAD_DELAY,
    SCAN_INTERVAL,
)
from custom_components.headcount.detector import DetectorError

from .conftest import add_camera


async def _setup(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)


def _our_sensors(hass: HomeAssistant, entry: MockConfigEntry) -> list[er.RegistryEntry]:
    return er.async_entries_for_config_entry(er.async_get(hass), entry.entry_id)


def _device_sensor_id(hass: HomeAssistant, device: dr.DeviceEntry) -> str | None:
    """Return the entity ID of the camera device's sensor.

    Looked up by unique ID: newer Home Assistant versions put the area name
    in generated entity IDs, so the ID itself differs between versions.
    """
    return er.async_get(hass).async_get_entity_id(
        "sensor", DOMAIN, f"device_{device.id}"
    )


async def test_sensor_on_camera_device(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
) -> None:
    """The count sensor joins the camera's device and inherits its area."""
    add_camera(hass, "living_room_cam", camera_device)
    await _setup(hass, mock_config_entry)

    sensors = _our_sensors(hass, mock_config_entry)
    assert len(sensors) == 1
    sensor = sensors[0]
    assert sensor.device_id == camera_device.id
    assert sensor.entity_id == _device_sensor_id(hass, camera_device)
    assert sensor.entity_id.endswith("living_room_cam_people_count")

    # Not a new device: the camera's device is reused, area included.
    device = dr.async_get(hass).async_get(sensor.device_id)
    assert device.area_id == camera_device.area_id
    assert not dr.async_entries_for_config_entry(
        dr.async_get(hass), mock_config_entry.entry_id
    )

    state = hass.states.get(sensor.entity_id)
    assert state.state == "2"
    assert state.attributes["friendly_name"] == "Living room cam People count"
    assert state.attributes["camera"] == "camera.living_room_cam"
    assert len(state.attributes["detections"]) == 2
    mock_snapshot.assert_awaited()


async def test_one_sensor_per_device_prefers_full_res(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
) -> None:
    """A device with several streams gets one sensor on the full-res stream."""
    add_camera(hass, "cam_a_sub", camera_device)
    add_camera(hass, "cam_fluent", camera_device)
    add_camera(hass, "cam_clear", camera_device)
    add_camera(hass, "cam_b_disabled", camera_device, disabled=True)
    await _setup(hass, mock_config_entry)

    sensors = _our_sensors(hass, mock_config_entry)
    assert len(sensors) == 1
    state = hass.states.get(sensors[0].entity_id)
    assert state.attributes["camera"] == "camera.cam_clear"
    assert mock_snapshot.call_args.kwargs["width"] == 1280


async def test_camera_without_device(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
) -> None:
    """Cameras without a device (or registry entry) still get a sensor."""
    add_camera(hass, "garage", None)
    hass.states.async_set("camera.yaml_cam", "idle", {"friendly_name": "Yaml cam"})
    await _setup(hass, mock_config_entry)

    garage = hass.states.get("sensor.garage_people_count")
    assert garage.state == "2"
    assert garage.attributes["friendly_name"] == "garage people count"
    yaml_cam = hass.states.get("sensor.yaml_cam_people_count")
    assert yaml_cam.state == "2"
    assert yaml_cam.attributes["friendly_name"] == "Yaml cam people count"


async def test_snapshot_failure_makes_sensor_unavailable(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
    freezer: FrozenDateTimeFactory,
) -> None:
    """A camera that stops answering turns its sensor unavailable."""
    add_camera(hass, "living_room_cam", camera_device)
    await _setup(hass, mock_config_entry)
    entity_id = _device_sensor_id(hass, camera_device)
    assert hass.states.get(entity_id).state == "2"

    mock_snapshot.side_effect = HomeAssistantError("Camera is off")
    freezer.tick(SCAN_INTERVAL + timedelta(seconds=1))
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert hass.states.get(entity_id).state == STATE_UNAVAILABLE

    mock_snapshot.side_effect = None
    freezer.tick(SCAN_INTERVAL + timedelta(seconds=1))
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert hass.states.get(entity_id).state == "2"


async def test_new_camera_gets_sensor(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
    freezer: FrozenDateTimeFactory,
) -> None:
    """Adding a camera later reloads and creates its sensor."""
    await _setup(hass, mock_config_entry)
    assert _our_sensors(hass, mock_config_entry) == []

    add_camera(hass, "living_room_cam", camera_device)
    await hass.async_block_till_done()
    freezer.tick(timedelta(seconds=RELOAD_DELAY + 1))
    async_fire_time_changed(hass)
    await hass.async_block_till_done(wait_background_tasks=True)

    assert len(_our_sensors(hass, mock_config_entry)) == 1
    assert hass.states.get(_device_sensor_id(hass, camera_device)).state == "2"


async def test_excluded_camera_sensor_removed(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
) -> None:
    """Excluding a camera in options removes its sensor."""
    add_camera(hass, "living_room_cam", camera_device)
    await _setup(hass, mock_config_entry)
    assert len(_our_sensors(hass, mock_config_entry)) == 1

    result = await hass.config_entries.options.async_init(mock_config_entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_DETAIL: "accurate",
            "min_score": 0.5,
            CONF_EXCLUDED_CAMERAS: ["camera.living_room_cam"],
        },
    )
    await hass.async_block_till_done(wait_background_tasks=True)

    assert _our_sensors(hass, mock_config_entry) == []
    assert _device_sensor_id(hass, camera_device) is None


async def test_default_options_reach_detector(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
) -> None:
    """Confidence and the default (accurate) detail reach the detector."""
    add_camera(hass, "living_room_cam", camera_device)
    await _setup(hass, mock_config_entry)
    _image, min_score, iou, size = mock_detect.call_args.args
    assert (min_score, iou, size) == (0.4, 0.6, 800)


@pytest.mark.parametrize(("detail", "size"), [("fast", 416), ("balanced", 640)])
async def test_detail_option_sets_size(
    hass: HomeAssistant,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
    detail: str,
    size: int,
) -> None:
    """The detail option picks the detection size."""
    entry = MockConfigEntry(
        domain=DOMAIN, options={CONF_DETAIL: detail, CONF_MIN_SCORE: 0.5}
    )
    add_camera(hass, "living_room_cam", camera_device)
    await _setup(hass, entry)
    assert mock_detect.call_args.args[1:] == (0.5, 0.6, size)


async def test_counting_waits_for_startup(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
) -> None:
    """During boot, sensors and counting start only once Home Assistant runs."""
    hass.set_state(CoreState.not_running)
    add_camera(hass, "living_room_cam", camera_device)
    await _setup(hass, mock_config_entry)
    assert _our_sensors(hass, mock_config_entry) == []
    mock_snapshot.assert_not_awaited()

    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass.states.get(_device_sensor_id(hass, camera_device)).state == "2"


async def test_detection_failure_makes_sensor_unavailable(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    camera_device: dr.DeviceEntry,
    mock_detect: AsyncMock,
    mock_snapshot: AsyncMock,
) -> None:
    """An image the detector cannot process leaves the sensor unavailable."""
    mock_detect.side_effect = DetectorError("Cannot decode image")
    add_camera(hass, "living_room_cam", camera_device)
    await _setup(hass, mock_config_entry)

    assert hass.states.get(_device_sensor_id(hass, camera_device)).state == (
        STATE_UNAVAILABLE
    )
