"""Per-sample weights that favour frames where the robot is turning.

Pure numpy and pyarrow, so it runs without torch or the dataset class.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads


def _episode_rows(data_dir: Path, index: Sequence[Tuple[int, int]], column: str):
    """Rows of `column` sorted by (episode, frame), each row's episode start and length, and each index entry's row."""
    keys = np.asarray(index, dtype=np.int64).reshape(-1, 2)
    table = pads.dataset(data_dir, format="parquet").to_table(
        columns=["episode_index", "frame_index", column],
        filter=pads.field("episode_index").isin(np.unique(keys[:, 0]).tolist()),
    )
    episode = table["episode_index"].to_numpy()
    frame = table["frame_index"].to_numpy()
    order = np.lexsort((frame, episode))
    episode, frame = episode[order], frame[order]
    rows = np.arange(len(episode))
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    lengths = np.diff(np.r_[starts, len(episode)])
    row_start = np.repeat(starts, lengths)
    if not np.array_equal(frame, rows - row_start):
        raise ValueError("frame_index must run 0..length-1 inside every episode")
    values = table[column].combine_chunks().take(pa.array(order))
    picked = starts[np.searchsorted(episode[starts], keys[:, 0])] + keys[:, 1]
    return values, row_start, np.repeat(lengths, lengths), picked


def turn_rates(data_dir: Path, index: Sequence[Tuple[int, int]], width: int) -> np.ndarray:
    """Mean angular.z over frames i..i+width-1 for each (episode, frame) in `index`."""
    values, row_start, length, picked = _episode_rows(data_dir, index, "action")
    yaw_rate = pc.list_flatten(values).to_numpy(zero_copy_only=False).reshape(len(values), -1)[:, 1]
    rows = np.arange(len(yaw_rate))
    ends = np.minimum(rows + width, row_start + length)
    csum = np.concatenate([[0.0], np.cumsum(yaw_rate)])
    return ((csum[ends] - csum[rows]) / (ends - rows))[picked]


def goal_behind(
    data_dir: Path,
    index: Sequence[Tuple[int, int]],
    ahead: int,
    back: int = 15,
    min_move: float = 0.5,
    key: str = "observation.state.waypoints",
) -> np.ndarray:
    """True where the robot is moving and its GPS point `ahead` frames on lies behind its course."""
    values, row_start, length, picked = _episode_rows(data_dir, index, key)
    fixes = np.full((len(values), 2), np.nan)
    ok = pc.fill_null(pc.list_value_length(values), 0).to_numpy(zero_copy_only=False) >= 2
    flat = values.cast(pa.list_(pa.float64()))
    offsets = np.asarray(flat.offsets)[:-1]
    numbers = flat.values.to_numpy(zero_copy_only=False)
    fixes[ok] = np.stack([numbers[offsets[ok]], numbers[offsets[ok] + 1]], axis=1)
    lon, lat = fixes[picked, 0], fixes[picked, 1]
    # ponytail: flat-earth metres, fine over the 15 s and few tens of metres compared here
    scale = np.cos(np.radians(lat)) * 111_320
    past = np.maximum(picked - back, row_start[picked])
    end = np.minimum(picked + ahead, row_start[picked] + length[picked] - 1)
    move_e, move_n = (lon - fixes[past, 0]) * scale, (lat - fixes[past, 1]) * 110_540
    goal_e, goal_n = (fixes[end, 0] - lon) * scale, (fixes[end, 1] - lat) * 110_540
    moving = np.hypot(move_e, move_n) >= min_move
    return np.where(moving, move_e * goal_e + move_n * goal_n < 0, False)


def turn_sample_weights(
    data_dir: Path,
    index: Sequence[Tuple[int, int]],
    width: int,
    rate_threshold: float,
    boost: float,
) -> np.ndarray:
    """`boost` for each (episode, frame) whose |turn rate| exceeds `rate_threshold`, else 1."""
    return np.where(np.abs(turn_rates(data_dir, index, width)) > rate_threshold, float(boost), 1.0)
