"""Tests for the config and options flows."""

from __future__ import annotations

from homeassistant.config_entries import SOURCE_USER
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.headcount.const import (
    CONF_DETAIL,
    CONF_EXCLUDED_CAMERAS,
    CONF_MIN_SCORE,
    DEFAULT_MIN_SCORE,
    DOMAIN,
)


async def test_user_flow(hass: HomeAssistant) -> None:
    """Setup is a single confirmation with default options."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    result = await hass.config_entries.flow.async_configure(result["flow_id"], {})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["options"] == {
        CONF_DETAIL: "accurate",
        CONF_MIN_SCORE: DEFAULT_MIN_SCORE,
        CONF_EXCLUDED_CAMERAS: [],
    }


async def test_single_instance(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """Only one people counter can be added."""
    mock_config_entry.add_to_hass(hass)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "single_instance_allowed"


async def test_options_flow(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry, mock_detect, mock_snapshot
) -> None:
    """Options update the detail and confidence."""
    mock_config_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(mock_config_entry.entry_id)
    result = await hass.config_entries.options.async_init(mock_config_entry.entry_id)
    assert result["type"] is FlowResultType.FORM
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {CONF_DETAIL: "balanced", CONF_MIN_SCORE: 0.6}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert mock_config_entry.options == {CONF_DETAIL: "balanced", CONF_MIN_SCORE: 0.6}
