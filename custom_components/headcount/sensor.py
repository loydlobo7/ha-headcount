"""People count sensors, attached to each camera's own device."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from homeassistant.components.sensor import SensorEntity, SensorStateClass
from homeassistant.const import ATTR_FRIENDLY_NAME
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.start import async_at_started
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from . import PeopleCounterConfigEntry
from .const import CONF_EXCLUDED_CAMERAS, DOMAIN, LOGGER, LOW_RES_HINTS
from .coordinator import PeopleCountCoordinator

CAMERA_DOMAIN = "camera"


@dataclass(frozen=True, slots=True)
class CameraSource:
    """A camera to count people on."""

    entity_id: str
    unique_id: str
    device_id: str | None


async def async_setup_entry(
    hass: HomeAssistant,
    entry: PeopleCounterConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Create one people count sensor per camera device."""
    excluded = set(entry.options.get(CONF_EXCLUDED_CAMERAS, []))

    @callback
    def _async_start(_hass: HomeAssistant) -> None:
        sources = _async_find_cameras(hass, excluded)
        _async_remove_stale_sensors(hass, entry, {s.unique_id for s in sources})
        entities: list[PeopleCountSensor] = []
        for source in sources:
            coordinator = PeopleCountCoordinator(hass, entry, source.entity_id)
            entities.append(PeopleCountSensor(hass, coordinator, source))
            # Do not block on cameras: one may be offline. Each sensor
            # stays unknown until its first count.
            entry.async_create_background_task(
                hass,
                coordinator.async_refresh(),
                f"{DOMAIN} first count {source.entity_id}",
            )
        LOGGER.debug("Counting people on %s", [s.entity_id for s in sources])
        async_add_entities(entities)

    # During boot the camera integrations may not be loaded yet; counting
    # then would only log snapshot errors, so start once Home Assistant runs.
    entry.async_on_unload(async_at_started(hass, _async_start))


@callback
def _async_find_cameras(hass: HomeAssistant, excluded: set[str]) -> list[CameraSource]:
    """Pick one camera entity per device, plus cameras without a device."""
    ent_reg = er.async_get(hass)
    by_device: dict[str, list[er.RegistryEntry]] = {}
    sources: list[CameraSource] = []
    registered: set[str] = set()

    for entry in ent_reg.entities.values():
        if entry.domain != CAMERA_DOMAIN:
            continue
        registered.add(entry.entity_id)
        if entry.disabled or entry.entity_id in excluded:
            continue
        if entry.device_id:
            by_device.setdefault(entry.device_id, []).append(entry)
        else:
            sources.append(CameraSource(entry.entity_id, f"entity_{entry.id}", None))

    for device_id, entries in by_device.items():
        best = min(entries, key=_stream_preference)
        sources.append(CameraSource(best.entity_id, f"device_{device_id}", device_id))

    # Cameras set up in YAML without a unique ID never reach the registry.
    for entity_id in hass.states.async_entity_ids(CAMERA_DOMAIN):
        if entity_id not in registered and entity_id not in excluded:
            sources.append(CameraSource(entity_id, f"state_{entity_id}", None))

    return sorted(sources, key=lambda s: s.entity_id)


def _stream_preference(entry: er.RegistryEntry) -> tuple[int, str]:
    """Sort key: full resolution streams first, then by entity id."""
    object_id = entry.entity_id.split(".", 1)[1]
    is_low_res = any(hint in object_id for hint in LOW_RES_HINTS)
    return (1 if is_low_res else 0, entry.entity_id)


@callback
def _async_remove_stale_sensors(
    hass: HomeAssistant, entry: PeopleCounterConfigEntry, wanted: set[str]
) -> None:
    """Remove sensors whose camera is gone, disabled or excluded."""
    ent_reg = er.async_get(hass)
    for reg_entry in er.async_entries_for_config_entry(ent_reg, entry.entry_id):
        if reg_entry.unique_id not in wanted:
            LOGGER.debug("Removing people count sensor %s", reg_entry.entity_id)
            ent_reg.async_remove(reg_entry.entity_id)


class PeopleCountSensor(CoordinatorEntity[PeopleCountCoordinator], SensorEntity):
    """Number of people currently visible to one camera."""

    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_translation_key = "people_count"
    _unrecorded_attributes = frozenset({"detections", "detection_time_ms"})

    def __init__(
        self,
        hass: HomeAssistant,
        coordinator: PeopleCountCoordinator,
        source: CameraSource,
    ) -> None:
        """Link the sensor to the camera's device so it shows on its page."""
        super().__init__(coordinator)
        self._source = source
        self._attr_unique_id = source.unique_id

        device = (
            dr.async_get(hass).async_get(source.device_id) if source.device_id else None
        )
        if device is not None:
            # Same device as the camera: the sensor appears on the camera's
            # device page and inherits its area, whatever the brand.
            self.device_entry = device
            self._attr_has_entity_name = True
        else:
            state = hass.states.get(source.entity_id)
            camera_name = (
                state.attributes.get(ATTR_FRIENDLY_NAME) if state else None
            ) or source.entity_id.split(".", 1)[1].replace("_", " ").title()
            self._attr_has_entity_name = False
            self._attr_name = f"{camera_name} people count"

    @property
    def native_value(self) -> int | None:
        """Return the number of people in the latest snapshot."""
        if self.coordinator.data is None:
            return None
        return self.coordinator.data.count

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the camera used and the latest detections."""
        attributes: dict[str, Any] = {"camera": self._source.entity_id}
        if (data := self.coordinator.data) is not None:
            attributes["detection_time_ms"] = data.duration_ms
            attributes["detections"] = [
                {"score": det.score, "box": list(det.box)} for det in data.detections
            ]
        return attributes
