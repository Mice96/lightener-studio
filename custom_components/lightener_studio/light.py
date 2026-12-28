"""Platform for Lightener lights."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from time import monotonic
from types import MappingProxyType
from typing import Any

import homeassistant.helpers.config_validation as cv
import voluptuous as vol
from homeassistant.components.group.light import FORWARDED_ATTRIBUTES, LightGroup
from homeassistant.components.light import (
    ATTR_BRIGHTNESS,
    ATTR_TRANSITION,
    ColorMode,
)
from homeassistant.components.light import DOMAIN as LIGHT_DOMAIN
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import (
    ATTR_ENTITY_ID,
    CONF_ENTITIES,
    CONF_FRIENDLY_NAME,
    CONF_LIGHTS,
    SERVICE_TURN_OFF,
    SERVICE_TURN_ON,
    STATE_OFF,
    STATE_ON,
)
from homeassistant.core import CALLBACK_TYPE, Context, HassJob, HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.config_validation import PLATFORM_SCHEMA
from homeassistant.helpers.entity import DeviceInfo
from homeassistant.helpers.entity_platform import (
    AddEntitiesCallback,
    current_platform,
)
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.typing import ConfigType, DiscoveryInfoType

from . import async_migrate_data
from .brightness import (
    build_brightness_maps,
    closest_lightener_level,
    create_brightness_map,
    create_reverse_brightness_map,
    create_reverse_brightness_map_on_off,
    prepare_brightness_config,
    scale_ranged_value_to_int_range,
    translate_config_to_brightness,
)
from .const import (
    ATTR_DIRECTION,
    ATTR_DURATION,
    DEFAULT_DIMMING_SECONDS,
    DIRECTION_DOWN,
    DIRECTION_UP,
    DOMAIN,
    SERVICE_START_DIMMING,
    SERVICE_STOP_DIMMING,
    TYPE_ONOFF,
)
from .dimming import joining_level, landing_brightness, plan_fades
from .observability import end_span, entity_ref, log_event, metric, start_span
from .util import get_light_type

# Re-exports so existing callers and tests that reference
# ``custom_components.lightener_studio.light.<helper>`` continue to resolve.
# The ``@lru_cache`` decorator is applied once in ``brightness.py``; this
# module binds the same object — do not re-decorate.
__all__ = [
    "LightenerControlledLight",
    "LightenerLight",
    "async_setup_entry",
    "async_setup_platform",
    "build_brightness_maps",
    "closest_lightener_level",
    "create_brightness_map",
    "create_reverse_brightness_map",
    "create_reverse_brightness_map_on_off",
    "prepare_brightness_config",
    "scale_ranged_value_to_int_range",
    "translate_config_to_brightness",
]

_LOGGER = logging.getLogger(__name__)

# After a change by the group itself, lights report old and in-between values for a
# while. Keep the requested level this many seconds, plus any transition, then look.
SETTLE_SECONDS = 6

# While a button is held, send each fade a little before the previous one ends, so
# the bulb never comes to a stop in between.
FADE_OVERLAP_SECONDS = 0.25

# Let go of the button: glide to the final value instead of snapping to it.
LANDING_TRANSITION = 0.3

# Lights round brightness when they report it back: 254 for 255 is common.
REPORTED_BRIGHTNESS_TOLERANCE = 2

ENTITY_SCHEMA = vol.All(
    vol.DefaultTo({1: 1, 100: 100}),
    {
        vol.All(vol.Coerce(int), vol.Range(min=0, max=100)): vol.All(
            vol.Coerce(int), vol.Range(min=0, max=100)
        )
    },
)

LIGHT_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_ENTITIES): {cv.entity_id: ENTITY_SCHEMA},
        vol.Optional(CONF_FRIENDLY_NAME): cv.string,
    }
)

PLATFORM_SCHEMA = PLATFORM_SCHEMA.extend(
    {vol.Required(CONF_LIGHTS): cv.schema_with_slug_keys(LIGHT_SCHEMA)}
)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up entities for config entries."""
    _async_register_services()
    unique_id = config_entry.entry_id

    entity = LightenerLight(hass, config_entry.data, unique_id)
    # Store a reference so ws_save_curves can do a targeted curve refresh
    # without triggering a full config entry reload.
    hass.data.setdefault(DOMAIN, {})[config_entry.entry_id] = entity
    async_add_entities([entity])


async def async_setup_platform(
    hass: HomeAssistant,
    config: ConfigType,
    async_add_entities: AddEntitiesCallback,
    discovery_info: DiscoveryInfoType | None = None,  # pylint: disable=unused-argument
) -> None:
    """Set up entities for configuration.yaml entries."""
    _async_register_services()

    lights = []

    for object_id, entity_config in config[CONF_LIGHTS].items():
        data = dict(await async_migrate_data(entity_config, 1))
        data["entity_id"] = object_id

        lights.append(LightenerLight(hass, data))

    async_add_entities(lights)


@dataclass
class _Hold:
    """A room on its way from ``start`` to ``goal`` while a button is held."""

    start: int
    goal: int
    began_at: float
    levels_per_second: float
    began: dict[str, int | None]
    context: Context | None
    task: asyncio.Task[None] | None = None

    @property
    def up(self) -> bool:
        """Return whether the room gets brighter."""
        return self.goal > self.start

    def level(self, now: float) -> int:
        """Return the room level at a moment, from the time held.

        Lights do not reliably report their brightness in the middle of a fade.
        """
        moved = round((now - self.began_at) * self.levels_per_second)
        if self.up:
            return max(1, min(self.goal, self.start + moved))
        return max(self.goal, self.start - moved)

    def seconds_until(self, level: int, now: float) -> float:
        """Return how long until the room reaches a level."""
        due = self.began_at + abs(level - self.start) / self.levels_per_second
        return max(0.0, due - now)


@callback
def _async_register_services() -> None:
    """Register the services for dimming while a button is held."""

    if (platform := current_platform.get()) is None:
        return
    platform.async_register_entity_service(
        SERVICE_START_DIMMING,
        {
            vol.Required(ATTR_DIRECTION): vol.In([DIRECTION_UP, DIRECTION_DOWN]),
            vol.Optional(ATTR_DURATION, default=DEFAULT_DIMMING_SECONDS): vol.All(
                vol.Coerce(float), vol.Range(min=0.1, max=60)
            ),
        },
        "async_start_dimming",
    )
    platform.async_register_entity_service(
        SERVICE_STOP_DIMMING, None, "async_stop_dimming"
    )


class LightenerLight(LightGroup):
    """Represents a Lightener light."""

    _is_frozen = False
    _prefered_brightness = None

    def __init__(
        self,
        hass: HomeAssistant,
        config_data: MappingProxyType,
        unique_id: str | None = None,
    ) -> None:
        """Initialize the light using the config entry information."""

        ## Add all entities that are managed by this lightened.
        entities: list[LightenerControlledLight] = []
        entity_ids: list[str] = []

        if config_data.get(CONF_ENTITIES) is not None:
            for entity_id, entity_config in config_data[CONF_ENTITIES].items():
                entity_ids.append(entity_id)
                entities.append(
                    LightenerControlledLight(entity_id, entity_config, hass=hass)
                )

        super().__init__(
            unique_id=unique_id,
            name=config_data[CONF_FRIENDLY_NAME] if unique_id is None else None,
            entity_ids=entity_ids,
            mode=None,
        )

        self._attr_has_entity_name = unique_id is not None

        if self._attr_has_entity_name:
            self._attr_device_info = DeviceInfo(
                identifiers={(DOMAIN, self.unique_id)},
                name=config_data[CONF_FRIENDLY_NAME],
                configuration_url=(
                    f"homeassistant://lightener-editor?config_entry={unique_id}"
                ),
            )

        self._entities = entities
        self._entities_by_id = {entity.entity_id: entity for entity in entities}

        # Runs while the lights may still be on their way after a change by the group.
        self._cancel_settling: CALLBACK_TYPE | None = None

        # The room level last asked for, and the hold that is running.
        self._requested_brightness: int | None = None
        self._hold: _Hold | None = None

        # The brightness last sent to each light, 0 for off.
        self._sent_brightness: dict[str, int] = {}

        _LOGGER.debug(
            "Created lightener `%s`",
            config_data[CONF_FRIENDLY_NAME],
        )

    def reload_curves(self, entities_data: dict) -> None:
        """Update brightness curve maps in-place without a full platform reload.

        Called by ws_save_curves when only curve data changes (no entity add/remove).
        """
        new_entities = []
        new_entities_by_id = {}
        for entity_id, entity_config in entities_data.items():
            controlled = LightenerControlledLight(
                entity_id, entity_config, hass=self.hass
            )
            new_entities.append(controlled)
            new_entities_by_id[entity_id] = controlled
        self._entities = new_entities
        self._entities_by_id = new_entities_by_id
        self._sent_brightness.clear()
        # Recompute the group brightness immediately so the Lightener entity state
        # stays in sync with the new curve mapping while controlled lights remain on.
        self.async_update_group_state()
        self.async_write_ha_state()

    @property
    def color_mode(self) -> ColorMode | None:
        """Return the color mode of the light."""

        if not self.is_on:
            return None

        # If the controlled lights are on/off only, we force the color mode to BRIGHTNESS
        # since Lightner always support it.
        if self._attr_color_mode == ColorMode.ONOFF:
            return ColorMode.BRIGHTNESS

        # The group may calculate the color mode as UNKNOWN if any of the controlled lights is UNKNOWN.
        # We don't want that, so we force it to BRIGHTNESS.
        if self._attr_color_mode == ColorMode.UNKNOWN:
            return ColorMode.BRIGHTNESS

        return self._attr_color_mode

    @property
    def supported_color_modes(self) -> set[ColorMode] | None:
        """Flag supported color modes."""

        color_modes = super().supported_color_modes or set()

        # We support BRIGHNESS if the controlled lights are not on/off only.
        color_modes.discard(ColorMode.ONOFF)

        if len(color_modes) == 0:
            # As a minimum, we support the current color mode, or default to BRIGHTNESS.
            if (
                self.color_mode
                and self.color_mode != ColorMode.UNKNOWN
                and self.color_mode != ColorMode.ONOFF
            ):
                color_modes.add(self.color_mode)
            else:
                color_modes.add(ColorMode.BRIGHTNESS)

        return color_modes

    async def async_turn_on(self, **kwargs: Any) -> None:
        """Forward the turn_on command to all controlled lights."""

        # This is basically a copy of LightGroup::async_turn_on but it has been changed
        # so we can pass different brightness to each light.

        # List all attributes we want to forward.
        data = {
            key: value for key, value in kwargs.items() if key in FORWARDED_ATTRIBUTES
        }

        self._cancel_hold()

        # Retrieve the brightness being set to the Lightener
        brightness = kwargs.get(ATTR_BRIGHTNESS)

        # If the brightness is not being set, check if it was set in the Lightener.
        if brightness is None and self._attr_brightness:
            brightness = self._attr_brightness
        else:
            # Update the Lightener brightness level to the one being set.
            self._attr_brightness = brightness

        if brightness is None:
            brightness = self._prefered_brightness
        else:
            self._prefered_brightness = brightness

        self._start_settling(kwargs.get(ATTR_TRANSITION) or 0)

        operation_start = monotonic()
        root_span = start_span(
            _LOGGER,
            "lightener.turn_on",
            lightener_entity_ref=entity_ref(self.entity_id or "unknown"),
            managed_entities=len(self._entities),
            requested_brightness=brightness,
        )

        metric(
            _LOGGER,
            "lightener.turn_on.requests_total",
            "counter",
            1,
            lightener_entity_ref=entity_ref(self.entity_id or "unknown"),
        )
        metric(
            _LOGGER,
            "lightener.turn_on.target_entities",
            "gauge",
            len(self._entities),
            lightener_entity_ref=entity_ref(self.entity_id or "unknown"),
        )
        log_event(
            _LOGGER,
            logging.INFO,
            "lightener.turn_on.start",
            trace_id=root_span.trace_id,
            span_id=root_span.span_id,
            lightener_entity_ref=entity_ref(self.entity_id or "unknown"),
            managed_entities=len(self._entities),
            requested_brightness=brightness,
        )

        self._is_frozen = True
        service_failures = 0
        operation_error: Exception | None = None

        async def _safe_service_call(
            entity: LightenerControlledLight, service: str, entity_data: dict
        ) -> None:
            """Call a service for an entity, logging success and guarding failures."""
            nonlocal service_failures
            child_span = (
                start_span(
                    _LOGGER,
                    "lightener.turn_on.service_call",
                    trace_id=root_span.trace_id,
                    parent_span_id=root_span.span_id,
                    sampled=root_span.sampled,
                    service=service,
                    controlled_entity_ref=entity_ref(entity.entity_id),
                )
                if root_span.sampled
                else root_span
            )
            call_started = monotonic()
            try:
                await self.hass.services.async_call(
                    LIGHT_DOMAIN,
                    service,
                    entity_data,
                    blocking=True,
                    context=self._context,
                )
                duration_ms = (monotonic() - call_started) * 1000
                metric(
                    _LOGGER,
                    "lightener.turn_on.service_call.duration_ms",
                    "histogram",
                    round(duration_ms, 2),
                    service=service,
                )
                log_event(
                    _LOGGER,
                    logging.DEBUG,
                    "lightener.turn_on.service_call.success",
                    trace_id=root_span.trace_id,
                    span_id=child_span.span_id,
                    service=service,
                    controlled_entity_ref=entity_ref(entity.entity_id),
                    controlled_light_type=entity.type,
                    duration_ms=round(duration_ms, 2),
                )
                end_span(
                    _LOGGER,
                    child_span,
                    status="ok",
                    controlled_entity_ref=entity_ref(entity.entity_id),
                )
            except Exception as exc:
                self._sent_brightness.pop(entity.entity_id, None)
                service_failures += 1
                metric(
                    _LOGGER,
                    "lightener.turn_on.service_call.failures_total",
                    "counter",
                    1,
                    service=service,
                )
                log_event(
                    _LOGGER,
                    logging.ERROR,
                    "lightener.turn_on.service_call.failure",
                    trace_id=root_span.trace_id,
                    span_id=child_span.span_id,
                    service=service,
                    controlled_entity_ref=entity_ref(entity.entity_id),
                    controlled_light_type=entity.type,
                    error_type=type(exc).__name__,
                )
                _LOGGER.exception("lightener service call failure")
                end_span(
                    _LOGGER,
                    child_span,
                    status="error",
                    controlled_entity_ref=entity_ref(entity.entity_id),
                    error_type=type(exc).__name__,
                )

        try:
            async with asyncio.TaskGroup() as group:
                settled = self._settled_lights(kwargs)
                for entity in self._entities:
                    if entity.entity_id in settled:
                        continue

                    service = SERVICE_TURN_ON
                    entity_brightness = None

                    # If the brightness is being set in the lightener, translate it to the entity level.
                    if brightness is not None:
                        entity_brightness = entity.translate_brightness(brightness)

                    # If the light brightness level is zero, we turn it off instead.
                    if entity_brightness == 0:
                        service = SERVICE_TURN_OFF
                        entity_data = {}

                        # "Transition" is the only additional data allowed with the turn_off service.
                        if ATTR_TRANSITION in data:
                            entity_data[ATTR_TRANSITION] = data[ATTR_TRANSITION]
                    else:
                        # Make a copy of the data being sent to the lightener call so we can modify it.
                        entity_data = data.copy()

                        # Set the translated brightness level.
                        if brightness is not None:
                            entity_data[ATTR_BRIGHTNESS] = entity_brightness

                    # Set the proper entity ID.
                    entity_data[ATTR_ENTITY_ID] = entity.entity_id

                    if entity_brightness is None:
                        self._sent_brightness.pop(entity.entity_id, None)
                    else:
                        self._sent_brightness[entity.entity_id] = entity_brightness

                    # Submit the service call concurrently, guarded to avoid cancelling siblings on failure.
                    group.create_task(_safe_service_call(entity, service, entity_data))
        except Exception as exc:
            operation_error = exc
            raise
        finally:
            self._is_frozen = False

            duration_ms = (monotonic() - operation_start) * 1000
            metric(
                _LOGGER,
                "lightener.turn_on.duration_ms",
                "histogram",
                round(duration_ms, 2),
                lightener_entity_ref=entity_ref(self.entity_id or "unknown"),
            )
            log_event(
                _LOGGER,
                logging.INFO,
                "lightener.turn_on.complete",
                trace_id=root_span.trace_id,
                span_id=root_span.span_id,
                lightener_entity_ref=entity_ref(self.entity_id or "unknown"),
                service_failures=service_failures,
                duration_ms=round(duration_ms, 2),
                error_type=type(operation_error).__name__ if operation_error else None,
            )
            end_span(
                _LOGGER,
                root_span,
                status="error" if service_failures or operation_error else "ok",
                service_failures=service_failures,
                error_type=type(operation_error).__name__ if operation_error else None,
            )

        # Define a coroutine as a ha task.
        async def _async_refresh() -> None:
            """Turn on all lights controlled by this Lightener."""
            self.async_update_group_state()
            self.async_write_ha_state()

        # Schedule the task to run.
        self.hass.async_create_task(
            _async_refresh(), name="Lightener [turn_on refresh]"
        )

    def _settled_lights(self, kwargs: dict[str, Any]) -> set[str]:
        """Return the lights that already are where this turn_on would put them.

        A light counts only if the group itself last sent it that brightness and the
        light still reports it. Comparing the report alone is not enough: during a
        drag, a newer command may be on its way while the report is still the old one.

        Nothing is skipped when more than brightness is asked for, or when the same
        room brightness is asked for again, which is how a missed command is repaired.
        """

        repeated = kwargs.get(ATTR_BRIGHTNESS) == self._requested_brightness
        self._requested_brightness = kwargs.get(ATTR_BRIGHTNESS)

        brightness = kwargs.get(ATTR_BRIGHTNESS)
        if (
            brightness is None
            or repeated
            or kwargs.keys() - {ATTR_BRIGHTNESS, ATTR_TRANSITION}
        ):
            return set()

        settled = set()
        for entity in self._entities:
            wanted = entity.translate_brightness(brightness)
            state = self.hass.states.get(entity.entity_id)
            if (
                wanted is None
                or state is None
                or self._sent_brightness.get(entity.entity_id) != wanted
                # A group can report full brightness while one of its lights is off.
                or ATTR_ENTITY_ID in state.attributes
            ):
                continue
            if wanted == 0:
                if state.state == STATE_OFF:
                    settled.add(entity.entity_id)
            elif state.state == STATE_ON:
                reported = state.attributes.get(ATTR_BRIGHTNESS)
                if reported is None:
                    # On/off lights have no brightness to compare.
                    matches = entity.type == TYPE_ONOFF
                else:
                    matches = abs(reported - wanted) <= REPORTED_BRIGHTNESS_TOLERANCE
                if matches:
                    settled.add(entity.entity_id)

        return settled

    async def async_turn_off(self, **kwargs: Any) -> None:
        """Turn off all lights controlled by this Lightener."""
        root_span = start_span(
            _LOGGER,
            "lightener.turn_off",
            lightener_entity_ref=entity_ref(self.entity_id or "unknown"),
            managed_entities=len(self._entities),
        )
        op_started = monotonic()
        op_error: Exception | None = None
        self._is_frozen = True

        self._prefered_brightness = self._attr_brightness
        self._cancel_hold()
        self._stop_settling()
        self._requested_brightness = None
        self._sent_brightness.clear()

        try:
            await super().async_turn_off(**kwargs)
        except Exception as exc:
            op_error = exc
            raise
        finally:
            self._is_frozen = False

            self.async_update_group_state()
            self.async_write_ha_state()
            duration_ms = (monotonic() - op_started) * 1000
            metric(
                _LOGGER,
                "lightener.turn_off.duration_ms",
                "histogram",
                round(duration_ms, 2),
                lightener_entity_ref=entity_ref(self.entity_id or "unknown"),
            )
            log_event(
                _LOGGER,
                logging.INFO,
                "lightener.turn_off.complete",
                trace_id=root_span.trace_id,
                span_id=root_span.span_id,
                lightener_entity_ref=entity_ref(self.entity_id or "unknown"),
                duration_ms=round(duration_ms, 2),
                error_type=type(op_error).__name__ if op_error else None,
            )
            end_span(
                _LOGGER,
                root_span,
                status="error" if op_error else "ok",
                error_type=type(op_error).__name__ if op_error else None,
            )

    @callback
    def async_update_group_state(self) -> None:
        """Update the Lightener state based on the controlled entities."""

        if self._is_frozen:
            return

        was_off = not self.is_on
        current_brightness = self._attr_brightness

        # Let the Group integration make its magic, which includes recalculating the brightness.
        super().async_update_group_state()

        if self._hold:
            self._attr_brightness = self._hold.level(self.hass.loop.time())
            return

        common_level: set = None

        if self.is_on:
            # Calculates the brighteness by checking if the current levels in al controlled lights
            # preciselly match one of the possible values for this lightener.
            common_levels: set[int] | None = None
            _levels_cache: dict[tuple[str, int], set[int]] = {}
            for entity_id in self._entity_ids:
                state = self.hass.states.get(entity_id)

                # State may return None if the entity is not available, so we ignore it.
                if state is not None:
                    entity = self._entities_by_id.get(state.entity_id)
                    if entity is None:
                        continue

                    # Skip levels computation once we know there's no common level.
                    if common_levels is not None and not common_levels:
                        continue

                    if state.state == STATE_ON:
                        entity_brightness = state.attributes.get(ATTR_BRIGHTNESS, 255)
                    else:
                        entity_brightness = 0

                    _LOGGER.debug(
                        "Current brightness of `%s` is `%s`",
                        entity.entity_id,
                        entity_brightness,
                    )

                    if entity_brightness is not None:
                        cache_key = (entity.entity_id, entity_brightness)
                        entity_levels = _levels_cache.get(cache_key)
                        if entity_levels is None:
                            entity_levels = set(
                                entity.translate_brightness_back(entity_brightness)
                            )
                            _levels_cache[cache_key] = entity_levels
                    else:
                        entity_levels = set()

                    if common_levels is None:
                        common_levels = entity_levels
                    else:
                        common_levels.intersection_update(entity_levels)

            if common_levels:
                # If the current lightener level is not present in the possible levels of the controlled lights.
                if self._prefered_brightness in common_levels:
                    common_level = {self._prefered_brightness}
                else:
                    common_level = common_levels

        if common_level:
            # Use the common level if any was found.
            self._attr_brightness = common_level.pop()
        elif self.is_on and self._cancel_settling:
            # The lights may still be on their way, so keep the requested level for now.
            self._attr_brightness = self._prefered_brightness
        elif self.is_on:
            # Something else changed the lights, such as a scene or a wall switch,
            # and no level matches them all. Show the closest one, not the old one.
            self._attr_brightness = self._closest_brightness(current_brightness)
        else:
            self._attr_brightness = current_brightness if was_off else None

        _LOGGER.debug(
            "Setting the brightness of `%s` to `%s`",
            self.entity_id,
            self._attr_brightness,
        )

    def _start_settling(self, transition: float) -> None:
        """Trust the requested level until the lights had time to get there."""

        self._stop_settling()
        self._cancel_settling = async_call_later(
            self.hass,
            SETTLE_SECONDS + transition,
            HassJob(self._async_settled, cancel_on_shutdown=True),
        )

    def _stop_settling(self) -> None:
        """Drop a pending second look."""

        if self._cancel_settling:
            self._cancel_settling()
            self._cancel_settling = None

    @callback
    def _async_settled(self, _now: datetime) -> None:
        """Take what the lights show now at face value."""

        self._cancel_settling = None
        self.async_update_group_state()
        self.async_write_ha_state()

    async def async_start_dimming(
        self, direction: str, duration: float = DEFAULT_DIMMING_SECONDS
    ) -> None:
        """Brighten or dim along the curves until told to stop.

        ``duration`` is the time from the bottom to the top of the room brightness.
        """

        self._cancel_hold()
        up = direction == DIRECTION_UP

        began = {
            entity.entity_id: entity.current_brightness for entity in self._entities
        }
        lit = any(began.values())
        if not up and not lit:
            return

        start = (self._closest_brightness(self._attr_brightness) or 0) if lit else 0
        lowest = min(
            (joining_level(entity.points) for entity in self._entities), default=1
        )
        goal = 255 if up else min(lowest, start)

        # Commands go out one light at a time from here, so forget what was sent last.
        self._sent_brightness.clear()
        self._requested_brightness = None
        self._stop_settling()

        hold = self._hold = _Hold(
            start=start,
            goal=goal,
            began_at=self.hass.loop.time(),
            levels_per_second=254 / duration,
            began=began,
            context=self._context,
        )
        hold.task = self.hass.async_create_background_task(
            self._async_run_hold(hold), name="Lightener [dimming]"
        )

    async def async_stop_dimming(self) -> None:
        """Stop where the room is now, with every light on its curve."""

        if not (hold := self._hold):
            return
        level = hold.level(self.hass.loop.time())
        self._cancel_hold()
        self._finish_hold(level)

        async with asyncio.TaskGroup() as group:
            for entity in self._entities:
                began = hold.began.get(entity.entity_id)
                if began is None:
                    continue
                brightness = landing_brightness(
                    entity.effective_levels, began, hold.start, level, hold.up
                )
                group.create_task(
                    self._async_send_fade(
                        entity, brightness, LANDING_TRANSITION, self._context
                    )
                )

    async def _async_run_hold(self, hold: _Hold) -> None:
        """Send every light its own fades until the end of the curves."""

        async with asyncio.TaskGroup() as group:
            for entity in self._entities:
                began = hold.began.get(entity.entity_id)
                if began is not None:
                    group.create_task(self._async_fade_light(entity, began, hold))

        await asyncio.sleep(hold.seconds_until(hold.goal, self.hass.loop.time()))
        self._hold = None
        self._finish_hold(hold.goal)

    async def _async_fade_light(
        self, entity: LightenerControlledLight, began: int, hold: _Hold
    ) -> None:
        """Send one light its fades, each just before the previous one ends."""

        fades = plan_fades(
            entity.points, entity.effective_levels, began, hold.start, hold.goal
        )
        first_at = fades[0].start if fades else None
        for fade in fades:
            wait = hold.seconds_until(fade.start, self.hass.loop.time())
            if fade.start != fade.end and fade.start != first_at:
                wait -= FADE_OVERLAP_SECONDS
            await asyncio.sleep(max(0, wait))

            transition = 0.0
            if fade.start != fade.end:
                left = hold.seconds_until(fade.end, self.hass.loop.time())
                transition = round(max(0.1, left), 1)
            await self._async_send_fade(
                entity, fade.brightness, transition, hold.context
            )

    async def _async_send_fade(
        self,
        entity: LightenerControlledLight,
        brightness: int,
        transition: float,
        context: Context | None,
    ) -> None:
        """Send one light a brightness, or off for 0. One failure stops no other light."""

        data: dict[str, Any] = {ATTR_ENTITY_ID: entity.entity_id}
        service = SERVICE_TURN_OFF
        if brightness > 0:
            service = SERVICE_TURN_ON
            data[ATTR_BRIGHTNESS] = brightness
            data[ATTR_TRANSITION] = transition
        try:
            await self.hass.services.async_call(
                LIGHT_DOMAIN, service, data, blocking=True, context=context
            )
        except Exception:
            _LOGGER.exception("lightener dimming call failure")

    def _cancel_hold(self) -> None:
        """Stop sending the fades of a hold."""

        if hold := self._hold:
            self._hold = None
            if hold.task:
                hold.task.cancel()

    def _finish_hold(self, level: int) -> None:
        """Show where a hold ended."""

        self._attr_brightness = self._prefered_brightness = level
        self._start_settling(0)
        self.async_update_group_state()
        self.async_write_ha_state()

    async def async_will_remove_from_hass(self) -> None:
        """Clean up when the entity is removed."""

        self._cancel_hold()
        self._stop_settling()
        await super().async_will_remove_from_hass()

    def _closest_brightness(self, current: int | None) -> int | None:
        """Return the level closest to what the reachable members show now."""

        members = [
            (entity.effective_levels, brightness)
            for entity in self._entities
            if (brightness := entity.current_brightness) is not None
        ]

        return closest_lightener_level(members, current) if members else current

    @callback
    def async_write_ha_state(self) -> None:
        """Write the state to the state machine."""

        if self._is_frozen:
            return

        _LOGGER.debug(
            "Writing state of `%s` with brightness `%s`",
            self.entity_id,
            self._attr_brightness,
        )

        super().async_write_ha_state()


class LightenerControlledLight:
    """Represents a light entity managed by a LightnerLight."""

    def __init__(
        self: LightenerControlledLight,
        entity_id: str,
        config: dict,
        hass: HomeAssistant,
    ) -> None:
        """Create and instance of this class."""

        self.entity_id = entity_id
        self.hass = hass

        # Get the brightness configuration and prepare it for processing,
        brightness_config = prepare_brightness_config(config.get("brightness", {}))

        self.points = brightness_config

        # Create the brightness conversion maps (from lightener to entity and from entity to lightener).
        self.levels, self.to_lightener_levels, self.to_lightener_levels_on_off = (
            build_brightness_maps(tuple(brightness_config))
        )

    @property
    def type(self) -> str | None:
        """The entity type."""

        try:
            return get_light_type(self.hass, self.entity_id)
        except HomeAssistantError:
            return None

    @property
    def current_brightness(self) -> int | None:
        """What the light reports: 0 when off, None when it cannot be told."""

        state = self.hass.states.get(self.entity_id)
        if state is None:
            return None
        if state.state == STATE_OFF:
            return 0
        if state.state != STATE_ON:
            # An unreachable light says nothing about the room.
            return None
        brightness = state.attributes.get(ATTR_BRIGHTNESS, 255)
        return None if brightness is None else int(brightness)

    @property
    def effective_levels(self) -> dict[int, int]:
        """The brightness this light gets at each Lightener level."""

        if self.type == TYPE_ONOFF:
            return {k: 0 if v == 0 else 255 for k, v in self.levels.items()}

        return self.levels

    def translate_brightness(self, brightness: int) -> int | None:
        """Calculate the entitiy brightness for the give Lightener brightness level."""

        level = self.levels.get(int(brightness))

        if self.type == TYPE_ONOFF:
            return 0 if level == 0 else 255

        return level

    def translate_brightness_back(self, brightness: int | None) -> list[int]:
        """Calculate all possible Lightener brightness levels for a give entity brightness."""

        if brightness is None:
            return []

        levels = self.to_lightener_levels.get(int(brightness))

        if self.type == TYPE_ONOFF:
            return self.to_lightener_levels_on_off[int(brightness)]

        return levels or []
