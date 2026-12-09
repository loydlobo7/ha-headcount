"""HeadCount: a people count sensor on every camera device."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import CALLBACK_TYPE, Event, HomeAssistant, callback
from homeassistant.exceptions import ConfigEntryError
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.event import async_call_later

from .const import DOMAIN, LOGGER, MODEL_PATH, RELOAD_DELAY
from .detector import DetectorError, PersonDetector

PLATFORMS: list[Platform] = [Platform.SENSOR]


@dataclass(slots=True)
class PeopleCounterData:
    """Runtime data shared by every camera sensor."""

    detector: PersonDetector
    # Detection is CPU heavy, so only one image is processed at a time.
    lock: asyncio.Lock


type PeopleCounterConfigEntry = ConfigEntry[PeopleCounterData]


async def async_setup_entry(
    hass: HomeAssistant, entry: PeopleCounterConfigEntry
) -> bool:
    """Set up the people counter from a config entry."""
    try:
        detector = await hass.async_add_executor_job(PersonDetector, MODEL_PATH)
    except DetectorError as err:
        raise ConfigEntryError(
            translation_domain=DOMAIN,
            translation_key="model_load_failed",
            translation_placeholders={"error": str(err)},
        ) from err

    entry.runtime_data = PeopleCounterData(detector=detector, lock=asyncio.Lock())
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    _async_watch_cameras(hass, entry)
    return True


async def async_unload_entry(
    hass: HomeAssistant, entry: PeopleCounterConfigEntry
) -> bool:
    """Unload a config entry."""
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)


@callback
def _async_watch_cameras(hass: HomeAssistant, entry: PeopleCounterConfigEntry) -> None:
    """Reload when cameras are added, removed, moved or re-enabled.

    Reloading rebuilds the sensor list from the current cameras, which is
    simpler and safer than patching individual sensors in place.
    """
    cancel_pending: list[CALLBACK_TYPE] = []

    @callback
    def _reload(_now: object) -> None:
        cancel_pending.clear()
        LOGGER.debug("Cameras changed, reloading people counter")
        hass.config_entries.async_schedule_reload(entry.entry_id)

    @callback
    def _camera_filter(event_data: er.EventEntityRegistryUpdatedData) -> bool:
        if not event_data["entity_id"].startswith("camera."):
            return False
        if event_data["action"] != "update":
            return True
        return bool(
            {"device_id", "disabled_by", "entity_id"} & set(event_data["changes"])
        )

    @callback
    def _camera_changed(_event: Event[er.EventEntityRegistryUpdatedData]) -> None:
        if not cancel_pending:
            cancel_pending.append(async_call_later(hass, RELOAD_DELAY, _reload))

    @callback
    def _cancel() -> None:
        for cancel in cancel_pending:
            cancel()

    entry.async_on_unload(
        hass.bus.async_listen(
            er.EVENT_ENTITY_REGISTRY_UPDATED,
            _camera_changed,
            event_filter=_camera_filter,
        )
    )
    entry.async_on_unload(_cancel)
