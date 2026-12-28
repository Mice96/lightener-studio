"""Tests for planning the fades of a hold."""

from __future__ import annotations

import pytest

from custom_components.lightener_studio.brightness import (
    build_brightness_maps,
    prepare_brightness_config,
)
from custom_components.lightener_studio.dimming import (
    Fade,
    joining_level,
    landing_brightness,
    plan_fades,
)

STRIP = {"1": "1", "10": "25", "50": "80", "70": "100", "100": "100"}
CEILING = {"9": "0", "10": "1", "50": "20", "69": "50", "70": "50", "100": "100"}


def _curve(config: dict[str, str]) -> tuple[list[tuple[int, int]], dict[int, int]]:
    points = prepare_brightness_config(config)
    return points, build_brightness_maps(tuple(points))[0]


def test_hold_up_fades_only_at_the_real_bends() -> None:
    """Two points 1% apart are one bend, and a flat end needs no command."""
    assert plan_fades(*_curve(STRIP), now=3, start=3, goal=255) == [
        Fade(3, 26, 64),
        Fade(26, 128, 204),
        Fade(128, 178, 255),
    ]
    assert plan_fades(*_curve(CEILING), now=0, start=3, goal=255) == [
        Fade(26, 26, 3),
        Fade(26, 128, 51),
        Fade(128, 178, 128),
        Fade(178, 255, 255),
    ]


def test_hold_down_runs_the_bends_backwards_and_ends_with_off() -> None:
    """The light leaves the room where it joined it."""
    assert plan_fades(*_curve(CEILING), now=255, start=255, goal=3) == [
        Fade(255, 178, 128),
        Fade(178, 128, 51),
        Fade(128, 26, 3),
        Fade(26, 26, 0),
    ]


def test_a_straight_curve_is_one_fade() -> None:
    """The midpoint handle of an equal shape is not a bend."""
    points = {"1": "1", "50": "50", "100": "100"}
    assert plan_fades(*_curve(points), now=3, start=3, goal=255) == [Fade(3, 255, 255)]


@pytest.mark.parametrize(
    ("now", "start", "goal"),
    [
        (0, 200, 3),  # Dimming never turns a light on.
        (0, 3, 20),  # The room stops before the light joins.
        (128, 178, 178),  # Nowhere to go.
        (255, 128, 200),  # Ahead of its curve all the way.
    ],
)
def test_lights_that_have_nothing_to_do(now: int, start: int, goal: int) -> None:
    """No command is planned for a light that stays as it is."""
    assert plan_fades(*_curve(CEILING), now=now, start=start, goal=goal) == []


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"1": "1"}, 3),
        ({"9": "0", "10": "1"}, 26),
        ({"50": "0"}, 129),
        ({"0": "10"}, 1),
        ({"50": "0", "100": "0"}, 256),
    ],
)
def test_joining_level(config: dict[str, str], expected: int) -> None:
    """A light joins at its first point above 0, or right after a long flat 0."""
    assert joining_level(_curve(config)[0]) == expected


@pytest.mark.parametrize(
    ("began", "start", "stop", "up", "expected"),
    [
        (0, 3, 128, True, 51),  # Joined on the way.
        (200, 100, 128, True, 200),  # Ahead: stays.
        (255, 255, 128, False, 51),
        (30, 255, 128, False, 30),  # Already dimmer: stays.
        (0, 255, 128, False, 0),  # Was off: stays off.
    ],
)
def test_landing(began: int, start: int, stop: int, up: bool, expected: int) -> None:
    """Letting go puts a light on its curve unless it was ahead of it."""
    levels = _curve(CEILING)[1]
    assert landing_brightness(levels, began, start, stop, up) == expected


def test_landing_follows_a_curve_that_goes_the_other_way() -> None:
    """A light that fades out as the room brightens follows its curve."""
    levels = _curve({"1": "100", "100": "10"})[1]
    assert landing_brightness(levels, 255, 3, 128, True) == levels[128]
