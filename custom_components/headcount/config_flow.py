"""Config flow for the HeadCount integration."""

from __future__ import annotations

from typing import Any

from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlowWithReload,
)
from homeassistant.core import callback
from homeassistant.helpers.selector import (
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
)
import voluptuous as vol

from .const import (
    CONF_DETAIL,
    CONF_EXCLUDED_CAMERAS,
    CONF_MIN_SCORE,
    DEFAULT_DETAIL,
    DEFAULT_MIN_SCORE,
    DETAIL_SIZES,
    DOMAIN,
    MIN_SCORE_RANGE,
)

DEFAULT_OPTIONS: dict[str, Any] = {
    CONF_DETAIL: DEFAULT_DETAIL,
    CONF_MIN_SCORE: DEFAULT_MIN_SCORE,
    CONF_EXCLUDED_CAMERAS: [],
}


class PeopleCounterConfigFlow(ConfigFlow, domain=DOMAIN):
    """Set up the people counter (one instance covers every camera)."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm setup; cameras are found automatically."""
        if user_input is not None:
            return self.async_create_entry(
                title="HeadCount", data={}, options=DEFAULT_OPTIONS
            )
        return self.async_show_form(step_id="user")

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> PeopleCounterOptionsFlow:
        """Return the options flow."""
        return PeopleCounterOptionsFlow()


class PeopleCounterOptionsFlow(OptionsFlowWithReload):
    """Tune detection and choose which cameras to skip."""

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage the options."""
        if user_input is not None:
            return self.async_create_entry(data=user_input)

        options = {**DEFAULT_OPTIONS, **self.config_entry.options}
        schema = vol.Schema(
            {
                vol.Required(CONF_DETAIL): SelectSelector(
                    SelectSelectorConfig(
                        options=list(DETAIL_SIZES),
                        translation_key=CONF_DETAIL,
                        mode=SelectSelectorMode.LIST,
                    )
                ),
                vol.Required(CONF_MIN_SCORE): NumberSelector(
                    NumberSelectorConfig(
                        min=MIN_SCORE_RANGE[0],
                        max=MIN_SCORE_RANGE[1],
                        step=0.05,
                        mode=NumberSelectorMode.SLIDER,
                    )
                ),
                vol.Optional(CONF_EXCLUDED_CAMERAS): EntitySelector(
                    EntitySelectorConfig(domain="camera", multiple=True)
                ),
            }
        )
        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(schema, options),
        )
