"""Plan how each light moves while a room is dimmed by holding a button.

Framework-free, like ``brightness.py``. Levels are Home Assistant's 0..255.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

# 1%. Many bulbs go dark or flicker below it.
LOWEST_BRIGHTNESS = 3

# Curve points closer together than this (3%) become one. A fade that short is over
# before the bulb gets going and shows as a step.
MIN_FADE_LEVELS = 8

# A point this close to the straight line between its neighbors needs no new fade.
STRAIGHT_TOLERANCE = 2


@dataclass(frozen=True)
class Fade:
    """One command to a light: be at ``brightness`` when the room is at ``end``.

    ``start`` is the room level at which the fade begins. With ``start == end`` the
    light switches at once; brightness 0 switches it off.
    """

    start: int
    end: int
    brightness: int


def joining_level(points: Sequence[tuple[int, int]]) -> int:
    """Return the lowest room level at which a light with this curve is on."""

    for (level, brightness), (next_level, next_brightness) in pairwise(points):
        if brightness > 0:
            return max(level, 1)
        if next_brightness > 0:
            # "9: 0, 10: 1" means on from 10. A long ramp from 0 starts right away.
            short = next_level - level <= MIN_FADE_LEVELS
            return next_level if short else level + 1
    return 256


def _bends(points: Sequence[tuple[int, int]]) -> list[int]:
    """Return the room levels where the curve really changes direction."""

    kept = [
        point
        for point, following in pairwise(points)
        if following[0] - point[0] >= MIN_FADE_LEVELS
    ] + [points[-1]]

    bends = [kept[0]]
    for point, following in pairwise(kept[1:]):
        (x0, y0), (x1, y1), (x2, y2) = bends[-1], point, following
        if abs(y0 + (y2 - y0) * (x1 - x0) / (x2 - x0) - y1) > STRAIGHT_TOLERANCE:
            bends.append(point)
    return [level for level, _ in bends]


def plan_fades(
    points: Sequence[tuple[int, int]],
    levels: Mapping[int, int],
    now: int,
    start: int,
    goal: int,
) -> list[Fade]:
    """Plan one light's commands while the room goes from ``start`` to ``goal``.

    ``now`` is the light's brightness, 0 when off. A light that is brighter than its
    curve when the room brightens, or dimmer when it dims, waits until its curve gets
    there. Dimming never turns a light on.
    """

    up = goal > start
    joins = joining_level(points)
    if goal == start or (up and goal < joins) or (not up and now == 0):
        return []

    fades = []
    at = max(start, joins) if up else start
    end = goal if up else max(goal, joins)
    brightness = now
    if now == 0:
        brightness = LOWEST_BRIGHTNESS
        fades.append(Fade(at, at, brightness))

    low, high = sorted((at, end))
    stops = [level for level in _bends(points) if low < level < high]
    if not up:
        stops.reverse()

    for stop in [*stops, end]:
        if stop == at:
            continue
        here, there = levels[at], max(levels[stop], LOWEST_BRIGHTNESS)
        if (there > here) == up:
            target = max(brightness, there) if up else min(brightness, there)
        else:
            # The curve itself goes the other way here.
            target = there
        if abs(target - brightness) > 1:
            fades.append(Fade(at, stop, target))
            brightness = target
        at = stop

    if not up and goal < joins:
        off_at = min(start, joins)
        fades.append(Fade(off_at, off_at, 0))
    return fades


def landing_brightness(
    levels: Mapping[int, int], began: int, start: int, stop: int, up: bool
) -> int:
    """Return where a light belongs when the button is let go at ``stop``."""

    there = levels[stop]
    if not up and began == 0:
        return 0
    if (there >= levels[start]) != up and there != levels[start]:
        return there
    return max(began, there) if up else min(began, there)
