"""Robot heading from the GPS track, in the compass convention the goal pose uses."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import utm


def course_heading_deg(
    past_lonlat: Sequence[float], now_lonlat: Sequence[float], min_move: float = 0.5
) -> Optional[float]:
    """Direction of travel in degrees clockwise from UTM north (0 = north, 90 = east).

    Returns None when a fix is missing or the robot moved less than `min_move` metres.
    """
    past, now = np.asarray(past_lonlat, float), np.asarray(now_lonlat, float)
    if past.shape != (2,) or now.shape != (2,) or not (np.isfinite(past).all() and np.isfinite(now).all()):
        return None
    # ponytail: no forced UTM zone, a track straddling a zone edge gives a wrong course
    east_a, north_a = utm.from_latlon(past[1], past[0])[:2]
    east_b, north_b = utm.from_latlon(now[1], now[0])[:2]
    move_e, move_n = east_b - east_a, north_b - north_a
    if math.hypot(move_e, move_n) < min_move:
        return None
    return math.degrees(math.atan2(move_e, move_n)) % 360.0


def course_at(rows, idx: int, back: int, key: str = "observation.state.waypoints") -> Optional[float]:
    """Course heading at frame `idx` from the fix `back` frames earlier; `rows` indexes like a HF dataset."""
    past, now = rows[max(0, idx - back)].get(key), rows[idx].get(key)
    if past is None or now is None:
        return None
    return course_heading_deg(np.reshape(np.asarray(past, float), -1)[:2], np.reshape(np.asarray(now, float), -1)[:2])


def odom_heading_at(rows, idx: int, key: str = "observation.state.heading") -> Optional[float]:
    """Recorded /odometry/global yaw (radians, 0 = east, counter clockwise) at `idx` as a compass bearing; None if missing."""
    value = rows[idx].get(key)
    if value is None:
        return None
    yaw = np.reshape(np.asarray(value, float), -1)
    if yaw.size == 0 or not np.isfinite(yaw[0]):
        return None
    return (90.0 - math.degrees(yaw[0])) % 360.0


def first_stop(rows, start: int, end: int, back: int, key: str = "observation.state.waypoints") -> Optional[int]:
    """First frame in start..end where the robot moved under 0.5 m over the last `back` frames; None if it kept moving."""
    for idx in range(start, end + 1):
        past, now = rows[max(0, idx - back)].get(key), rows[idx].get(key)
        if past is None or now is None:
            continue
        past, now = np.reshape(np.asarray(past, float), -1)[:2], np.reshape(np.asarray(now, float), -1)[:2]
        if np.isfinite(past).all() and np.isfinite(now).all() and course_heading_deg(past, now) is None:
            return idx
    return None
