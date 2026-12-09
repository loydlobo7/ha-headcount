"""Diagnostics for the HeadCount integration."""

from __future__ import annotations

from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from . import PeopleCounterConfigEntry


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: PeopleCounterConfigEntry
) -> dict[str, Any]:
    """Return diagnostics: options, model and the sensors in use."""
    ent_reg = er.async_get(hass)
    sensors = []
    for reg_entry in er.async_entries_for_config_entry(ent_reg, entry.entry_id):
        state = hass.states.get(reg_entry.entity_id)
        sensors.append(
            {
                "entity_id": reg_entry.entity_id,
                "device_id": reg_entry.device_id,
                "disabled": reg_entry.disabled,
                "state": state.state if state else None,
                "camera": state.attributes.get("camera") if state else None,
                "detection_time_ms": (
                    state.attributes.get("detection_time_ms") if state else None
                ),
            }
        )
    detector = entry.runtime_data.detector
    return {
        "options": dict(entry.options),
        "model": {
            "source_sha256": detector.model_sha256,
            "input_size": detector.input_size,
        },
        "sensors": sensors,
    }
