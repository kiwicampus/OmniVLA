"""Utilities for compact episode subset manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import yaml


def collapse_episode_ranges(values: Iterable[int]) -> list[list[int]]:
    episodes = sorted({int(value) for value in values})
    if not episodes:
        return []

    ranges: list[list[int]] = []
    start = previous = episodes[0]
    for episode in episodes[1:]:
        if episode == previous + 1:
            previous = episode
            continue
        ranges.append([start, previous])
        start = previous = episode
    ranges.append([start, previous])
    return ranges


def expand_episode_ranges(ranges: Iterable[Iterable[int]]) -> list[int]:
    episodes: list[int] = []
    for raw_range in ranges:
        values = list(raw_range)
        if len(values) != 2:
            raise ValueError(
                f"Episode ranges must have exactly two values, got {values!r}"
            )
        start, end = int(values[0]), int(values[1])
        if end < start:
            raise ValueError(f"Invalid episode range [{start}, {end}]")
        episodes.extend(range(start, end + 1))
    return sorted(set(episodes))


def load_structured_file(path: Path) -> Any:
    if path.suffix.lower() in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    return json.loads(path.read_text(encoding="utf-8"))


def dump_structured_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".yaml", ".yml"}:
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def drop_holdout(episodes: list[int], holdout: list[int]) -> list[int]:
    """Episodes minus the held-out ones; fails if nothing is left to train on."""
    held = set(holdout)
    kept = [ep for ep in episodes if ep not in held]
    if not kept:
        raise ValueError("Every episode is held out; nothing left to train on.")
    return kept


# Metadata plus the first data and video files: a small download for smoke runs on a large dataset.
FIRST_FILE_PATTERNS = ["meta/*", "meta/**", "data/chunk-000/file-000.parquet", "videos/*/chunk-000/file-000.mp4"]


def first_file_episodes(episodes_meta: list[dict[str, Any]]) -> list[int]:
    """Episodes whose data and every video live in file 000 of chunk 000."""
    return [
        row["episode_index"]
        for row in episodes_meta
        if all(v == 0 for k, v in row.items() if k.endswith(("chunk_index", "file_index")))
    ]


def read_first_file_episodes(root: Path) -> list[int]:
    """first_file_episodes over a LeRobot v3 dataset's meta/episodes parquet files."""
    import pyarrow.parquet as pq

    paths = sorted(Path(root, "meta", "episodes").rglob("*.parquet"))
    columns = ["episode_index"] + [
        c
        for c in pq.read_schema(paths[0]).names
        if c.startswith(("data/", "videos/")) and c.endswith(("chunk_index", "file_index"))
    ]
    rows = []
    for path in paths:
        rows += pq.read_table(path, columns=columns).to_pylist()
    return first_file_episodes(rows)


def load_episode_subset(path: Path) -> list[int]:
    payload = load_structured_file(path)

    if isinstance(payload, list):
        return sorted({int(ep) for ep in payload})

    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported episode subset format in {path}")

    if "clean_episodes" in payload:
        return sorted({int(ep) for ep in payload["clean_episodes"]})
    if "episodes" in payload:
        return sorted({int(ep) for ep in payload["episodes"]})
    if "clean_episode_ranges" in payload:
        return expand_episode_ranges(payload["clean_episode_ranges"])
    if "episode_ranges" in payload:
        return expand_episode_ranges(payload["episode_ranges"])

    raise ValueError(
        f"Unsupported episode subset format in {path}. Expected `clean_episodes`, "
        "`episodes`, `clean_episode_ranges`, or `episode_ranges`."
    )
