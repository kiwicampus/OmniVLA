#!/usr/bin/env python3
"""Offline checks for a trained OmniVLA checkpoint against a LeRobot navigation dataset (e.g. R-KNav).

`eval` runs a checkpoint on real frames (GPU); the other commands check the dataset on CPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads
import pyarrow.parquet as pq

OMNIVLA_ROOT = Path(__file__).resolve().parents[1]
if str(OMNIVLA_ROOT) not in sys.path:
    sys.path.insert(0, str(OMNIVLA_ROOT))

# name: (modality id, needs a GPS goal). The ids are defined in the model's attention masks.
MODES = {
    "image": (6, False),
    "pose": (4, True),
    "pose_image": (5, True),
    "language": (7, False),
    "language_pose": (8, True),
}
DEFAULT_MODES = ["as_trained", *MODES]
NO_TEXT_MODES = (4, 5, 6)
# A checkpoint without resolved_config.yaml is the original model, trained at spacing 3.
ORIGINAL_ACTION_SPACING = 3
GPS_MODALITY = 8


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def summarize(pred: np.ndarray, gt: np.ndarray, turn_threshold: float = 1.0) -> dict:
    """pred and gt are (N, 8, 4) waypoints in units of 0.1 m, x forward and y left."""
    final_pred, final_gt = pred[:, -1], gt[:, -1]
    turning = np.abs(final_gt[:, 1]) > turn_threshold
    agree = float("nan")
    if turning.any():
        agree = float(np.mean(np.sign(final_pred[turning, 1]) == np.sign(final_gt[turning, 1])))
    return {
        "n": int(len(gt)),
        "l1": float(np.abs(pred - gt).mean()),
        "final_xy_l1": float(np.abs(final_pred[:, :2] - final_gt[:, :2]).mean()),
        "n_turning": int(turning.sum()),
        "turn_sign_agreement": agree,
        "corr_final_x": pearson(final_pred[:, 0], final_gt[:, 0]),
        "corr_final_y": pearson(final_pred[:, 1], final_gt[:, 1]),
        "pred_final_y_std": float(final_pred[:, 1].std()),
        "gt_final_y_std": float(final_gt[:, 1].std()),
    }


def baselines(gt: np.ndarray) -> dict:
    mean_chunk = np.broadcast_to(gt.mean(axis=0), gt.shape)
    return {
        "zeros": summarize(np.zeros_like(gt), gt),
        "mean_chunk": summarize(mean_chunk, gt),
    }


def summarize_text_swap(preds: dict) -> dict:
    """preds maps straight, left and right to (N, 8, 4) predictions for the same frames."""
    left, right = preds["left"][:, -1, 1], preds["right"][:, -1, 1]
    labels = list(preds)
    gaps = [np.abs(preds[a] - preds[b]).mean() for i, a in enumerate(labels) for b in labels[i + 1 :]]
    return {
        "n": int(len(left)),
        "mean_final_y": {k: float(v[:, -1, 1].mean()) for k, v in preds.items()},
        "mean_final_x": {k: float(v[:, -1, 0].mean()) for k, v in preds.items()},
        "left_minus_right_y": float((left - right).mean()),
        "left_above_right_fraction": float((left > right).mean()),
        "mean_change_between_texts": float(np.mean(gaps)),
    }


def window_mean(values: np.ndarray, width: int) -> np.ndarray:
    """Mean of values[i:i+width] for each i, shorter near the end."""
    start = np.arange(len(values))
    end = np.minimum(start + width, len(values))
    csum = np.concatenate([[0.0], np.cumsum(values)])
    return (csum[end] - csum[start]) / (end - start)


def turn_sign_check(rates: np.ndarray, gt: np.ndarray, threshold: float) -> dict:
    """Mean ground truth final y for left (angular.z > 0) and right turns."""
    final_y = gt[:, -1, 1]
    left, right = rates > threshold, rates < -threshold
    return {
        "n_left": int(left.sum()),
        "n_right": int(right.sum()),
        "mean_final_y_left_turns": float(final_y[left].mean()) if left.any() else None,
        "mean_final_y_right_turns": float(final_y[right].mean()) if right.any() else None,
    }


def steering_fit(goal_pose: np.ndarray, preds: np.ndarray, max_bearing: float = 120.0) -> dict:
    """Fit aim = lean + gain * goal bearing, in degrees, as the field logs were analyzed.

    goal_pose is (N, 4) [forward, left, cos, sin]; preds is (N, 8, 4). The aim is the bearing of waypoint 4.
    """
    keep = (goal_pose[:, :2] != 0).any(axis=1)
    bearing = np.degrees(np.arctan2(goal_pose[keep, 1], goal_pose[keep, 0]))
    aim = np.degrees(np.arctan2(preds[keep, 4, 1], preds[keep, 4, 0]))
    near = np.abs(bearing) <= max_bearing
    if near.sum() < 3 or np.std(bearing[near]) == 0:
        return {"n": int(near.sum()), "lean_deg": None, "gain": None, "corr": None}
    gain, lean = np.polyfit(bearing[near], aim[near], 1)
    return {
        "n": int(near.sum()),
        "lean_deg": float(lean),
        "gain": float(gain),
        "corr": pearson(bearing[near], aim[near]),
        "aim_left_fraction": float((aim > 0).mean()),
        **side_aim(bearing, aim),
    }


def side_aim(bearing: np.ndarray, aim: np.ndarray, lo: float = 30.0, hi: float = 90.0) -> dict:
    """Per side, for goals lo to hi degrees off: count, share aimed to that side, mean aim."""
    out = {}
    for side, sign in (("right", -1), ("left", 1)):
        sel = (sign * bearing >= lo) & (sign * bearing <= hi)
        out[f"{side}_n"] = int(sel.sum())
        out[f"{side}_aim_fraction"] = float((sign * aim[sel] > 0).mean()) if sel.any() else None
        out[f"{side}_mean_aim_deg"] = float(aim[sel].mean()) if sel.any() else None
    return out


def no_heading_change(goal_pose: Any) -> np.ndarray:
    """Copy of a goal pose [x, y, cos, sin] saying the goal heading equals the current one."""
    pose = np.array(goal_pose, dtype=np.float32)
    pose[2:] = (1.0, 0.0)
    return pose


def _forced_text(parse: Any, text: str) -> Any:
    """Wrap the dataloader's step parser so every frame carries the given instruction."""

    def parse_with_text(data_item: Any, action_key: str = "action") -> tuple:
        obs, action, _ = parse(data_item, action_key=action_key)
        return obs, action, text

    return parse_with_text


def _gps_pairs(table: pa.Table) -> np.ndarray:
    """Return an (N, 2) array of lon, lat with NaN where a row has no valid pair."""
    wp = table["observation.state.waypoints"].combine_chunks().cast(pa.list_(pa.float64()))
    lengths = pc.fill_null(pc.list_value_length(wp), 0).to_numpy(zero_copy_only=False)
    offsets = np.asarray(wp.offsets)[:-1]
    values = wp.values.to_numpy(zero_copy_only=False).astype(np.float64)
    ok = lengths == 2
    pairs = np.full((len(wp), 2), np.nan)
    pairs[ok, 0] = values[offsets[ok]]
    pairs[ok, 1] = values[offsets[ok] + 1]
    return pairs


def _task_names(root: Path) -> dict:
    tasks = pq.read_table(root / "meta" / "tasks.parquet").to_pydict()
    text_col = next(c for c in tasks if c != "task_index")
    return dict(zip(tasks["task_index"], tasks[text_col]))


def _read_episodes(root: Path, num_episodes: int, seed: int, extra: list) -> tuple:
    """Sampled episodes sorted by (episode, frame): table, row order, episode ids, angular.z."""
    total = json.loads((root / "meta" / "info.json").read_text())["total_episodes"]
    episodes = random.Random(seed).sample(range(total), min(num_episodes, total))
    table = pads.dataset(root / "data", format="parquet").to_table(
        columns=["episode_index", "frame_index", "action", *extra],
        filter=pads.field("episode_index").isin(episodes),
    )
    ep = table["episode_index"].to_numpy()
    order = np.lexsort((table["frame_index"].to_numpy(), ep))
    yaw = pc.list_flatten(table["action"]).to_numpy(zero_copy_only=False)
    return table, order, ep[order], yaw.reshape(len(order), -1)[order, 1]


def holdout_by_area(starts: dict, share: float, cell_m: float, seed: int) -> tuple:
    """Hold out whole grid cells of start points until about ``share`` of episodes; returns (episodes, cells)."""
    # ponytail: square cells, so a street on a cell edge can sit on both sides; use larger cells if that matters.
    cells: dict = {}
    for ep, (lon, lat) in starts.items():
        if np.isfinite(lon) and np.isfinite(lat):
            x = lon * 111320.0 * np.cos(np.radians(lat))
            cells.setdefault((int(x // cell_m), int(lat * 110540.0 // cell_m)), []).append(ep)
    target = share * len(starts)
    order = sorted(cells)
    random.Random(seed).shuffle(order)
    held, picked = [], []
    for cell in order:
        if len(held) >= target:
            break
        if len(cells[cell]) <= target - len(held) + 0.5 * target:
            held += cells[cell]
            picked.append(cell)
    return sorted(held), picked


def make_holdout(root: Path, share: float, cell_m: float, seed: int) -> dict:
    """First GPS fix of every episode, then holdout_by_area."""
    table = pads.dataset(root / "data", format="parquet").to_table(
        columns=["episode_index", "observation.state.waypoints"],
        filter=pads.field("frame_index") == 0,
    )
    wp = table["observation.state.waypoints"].to_pylist()
    starts = {
        int(ep): (float(w[0]), float(w[1])) if w else (np.nan, np.nan)
        for ep, w in zip(table["episode_index"].to_pylist(), wp)
    }
    held, cells = holdout_by_area(starts, share, cell_m, seed)
    return {"episodes": held, "cells": len(cells), "total": len(starts)}


def goal_check_episode(
    east: np.ndarray,
    north: np.ndarray,
    yaw_rate: np.ndarray,
    turn_rate: float = 0.3,
    back: int = 15,
    ahead: int = 100,
    min_move: float = 0.5,
) -> dict:
    """On turning frames with a usable course, is each variant's goal on the turn's side?

    Heading is clockwise from north (0 = north). Lateral is the goal's left component.
    """
    n = len(east)
    t = np.arange(n)
    rate = window_mean(yaw_rate, 8)
    past = np.maximum(t - back, 0)
    move_e, move_n = east - east[past], north - north[past]
    course = np.arctan2(move_e, move_n)
    lateral = {}
    for goal, idx in (
        ("last", np.full(n, n - 1)),
        ("ahead", np.minimum(t + ahead, n - 1)),
    ):
        ge, gn = east[idx] - east, north[idx] - north
        for heading, h in (("heading 0", np.zeros(n)), ("course", course)):
            lateral[f"{heading} + {goal}"] = -ge * np.cos(h) + gn * np.sin(h)
    ok = (np.hypot(move_e, move_n) >= min_move) & (np.abs(rate) > turn_rate)
    for value in lateral.values():
        ok &= np.isfinite(value)
    return {"turn_left": rate[ok] > 0, **{k: v[ok] > 0 for k, v in lateral.items()}}


def goal_coverage_episode(
    east: np.ndarray,
    north: np.ndarray,
    back: int = 15,
    ahead: int = 150,
    min_move: float = 0.5,
) -> tuple:
    """On moving frames: does the robot stop within `ahead` frames, and is the goal `ahead` frames on behind it?"""
    n = len(east)
    t = np.arange(n)
    past = np.maximum(t - back, 0)
    move_e, move_n = east - east[past], north - north[past]
    moved = np.hypot(move_e, move_n)
    stopped = np.where(np.isfinite(moved), moved < min_move, False)
    # Index of the next stopped frame after each frame, n when there is none.
    nxt = np.where(stopped, t, n)[::-1]
    next_stop = np.r_[np.minimum.accumulate(nxt)[::-1][1:], n]
    end = np.minimum(t + ahead, n - 1)
    ge, gn = east[end] - east, north[end] - north
    forward = ge * move_e + gn * move_n
    ok = np.isfinite(moved) & (moved >= min_move) & np.isfinite(forward)
    return (next_stop[ok] < n) & (next_stop[ok] - t[ok] <= ahead), forward[ok] < 0


STOP_BINS = (0.0, 1.0, 3.0, 6.0, 15.0, np.inf)


def stop_speed_episode(
    east: np.ndarray,
    north: np.ndarray,
    speed: np.ndarray,
    back: int = 15,
    ahead: int = 150,
    min_move: float = 0.5,
) -> tuple:
    """On moving frames with a stop within `ahead` frames: metres to the stop, mean commanded speed over the next 8."""
    n = len(east)
    t = np.arange(n)
    past = np.maximum(t - back, 0)
    moved = np.hypot(east - east[past], north - north[past])
    stopped = np.where(np.isfinite(moved), moved < min_move, False)
    nxt = np.where(stopped, t, n)[::-1]
    next_stop = np.r_[np.minimum.accumulate(nxt)[::-1][1:], n]
    ok = np.isfinite(moved) & (moved >= min_move) & (next_stop - t <= ahead) & (next_stop < n)
    stop = next_stop[ok]
    dist = np.hypot(east[stop] - east[ok], north[stop] - north[ok])
    return dist, window_mean(speed, 8)[ok]


def goal_check(root: Path, num_episodes: int, seed: int, turn_rate: float) -> dict:
    """Run goal_check_episode on sampled episodes and report how often each variant's side matches."""
    table, order, ep, yaw = _read_episodes(root, num_episodes, seed, ["observation.state.waypoints"])
    lonlat = _gps_pairs(table)[order]
    speed = pc.list_flatten(table["action"]).to_numpy(zero_copy_only=False)
    speed = speed.reshape(len(order), -1)[order, 0]
    parts, stops, behind, dists, speeds = [], [], [], [], []
    for e in np.unique(ep):
        rows = ep == e
        lon, lat = lonlat[rows, 0], lonlat[rows, 1]
        good = np.isfinite(lon)
        if not good.any():
            continue
        lon0, lat0 = lon[good][0], lat[good][0]
        # ponytail: flat-earth metres, fine inside one episode's few hundred metres
        east = (lon - lon0) * np.cos(np.radians(lat0)) * 111_320
        north = (lat - lat0) * 110_540
        parts.append(goal_check_episode(east, north, yaw[rows], turn_rate))
        stop, back = goal_coverage_episode(east, north)
        stops.append(stop)
        behind.append(back)
        dist, spd = stop_speed_episode(east, north, speed[rows])
        dists.append(dist)
        speeds.append(spd)
    hits = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    left = hits.pop("turn_left")
    return {
        "episodes": len(parts),
        "turning_frames": int(len(left)),
        "left_share": float(left.mean()),
        "accuracy": {k: float((v == left).mean()) for k, v in hits.items()},
        "moving_frames": int(sum(len(s) for s in stops)),
        "stop_ahead_share": float(np.concatenate(stops).mean()),
        "goal_behind_share": float(np.concatenate(behind).mean()),
        "stop_speed": stop_speed_bins(np.concatenate(dists), np.concatenate(speeds)),
    }


def stop_speed_bins(dist: np.ndarray, speed: np.ndarray) -> list:
    """Per distance to the stop: share of stop goal frames and median commanded speed."""
    rows = []
    for lo, hi in zip(STOP_BINS[:-1], STOP_BINS[1:]):
        sel = (dist >= lo) & (dist < hi)
        rows.append(
            {
                "from_m": lo,
                "to_m": hi,
                "share": float(sel.mean()) if len(sel) else 0.0,
                "median_speed": float(np.median(speed[sel])) if sel.any() else None,
            }
        )
    return rows


def classify_text(text: str) -> str:
    """left, right, mixed (both words), straight, or other, from an instruction."""
    low = text.lower()
    left, right = "left" in low, "right" in low
    if left != right:
        return "left" if left else "right"
    if left:
        return "mixed"
    return "straight" if "straight" in low else "other"


def turn_extremes(yaw_rate: np.ndarray, window: int = 50, dt: float = 0.1) -> tuple:
    """Largest left and right heading change in degrees over any `window` frames."""
    total = np.concatenate([[0.0], np.cumsum(yaw_rate)]) * dt
    change = np.degrees(total[window:] - total[:-window] if len(total) > window else total[-1:])
    return max(float(change.max()), 0.0), max(float(-change.min()), 0.0)


def text_check(root: Path, num_episodes: int, seed: int, min_deg: float) -> dict:
    """Per instruction class, how many episodes really contain a left or a right turn."""
    table, order, ep, yaw = _read_episodes(root, num_episodes, seed, ["task_index"])
    task, names = table["task_index"].to_numpy()[order], _task_names(root)
    rows: dict = {}
    for e in np.unique(ep):
        sel = ep == e
        left, right = turn_extremes(yaw[sel])
        row = rows.setdefault(classify_text(names[int(task[sel][0])]), [0, 0, 0, 0])
        row[0] += 1
        row[1] += left >= min_deg
        row[2] += right >= min_deg
        row[3] += left < min_deg and right < min_deg
    return {"min_deg": min_deg, "classes": rows}


def _print_text_check(result: dict) -> None:
    print(f"share of episodes with a turn of {result['min_deg']:g} degrees or more within 5 s:")
    print(f"{'instruction':<12}{'episodes':>9}{'left turn':>11}{'right turn':>12}{'no turn':>9}")
    for name, (n, left, right, none) in sorted(result["classes"].items()):
        print(f"{name:<12}{n:>9}{left / n:>11.0%}{right / n:>12.0%}{none / n:>9.0%}")
    print("a left turn and a right turn can both be in one episode, so the shares can add up past 100%")


def _print_goal_check(result: dict) -> None:
    print(
        f"{result['turning_frames']} turning frames from {result['episodes']} episodes, "
        f"{result['left_share']:.0%} are left turns"
    )
    print(f"always guessing the commoner side scores {max(result['left_share'], 1 - result['left_share']):.0%}")
    print("how often the goal's left or right side matches the turn:")
    for name, acc in result["accuracy"].items():
        print(f"  {name:<20}{acc:6.1%}")
    print("heading 0 + last is today's training setup; course heading is from the GPS track")
    print(
        f"of {result['moving_frames']} moving frames, {result['stop_ahead_share']:.1%} stop within 15 s "
        f"(--goal-stop goals) and {result['goal_behind_share']:.1%} have the point 15 s ahead behind them"
    )
    print("stop goal frames by distance to the stop: share, median commanded speed over the next 0.8 s")
    for row in result["stop_speed"]:
        speed = row["median_speed"]
        print(
            f"  {row['from_m']:>4g} to {row['to_m']:<4g} m  {row['share']:6.1%}  "
            f"{'n/a' if speed is None else format(speed, '.2f') + ' m/s'}"
        )


def _load_trainer() -> Any:
    path = OMNIVLA_ROOT / "vla-scripts" / "train_omnivla.py"
    spec = importlib.util.spec_from_file_location("omnivla_trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _CapturingHead:
    """Wraps the action head so the trainer's own forward pass also hands back predictions."""

    def __init__(self, head: Any) -> None:
        self.head = head
        self.last = None

    def predict_action(self, hidden_states: Any, modality_id: Any) -> Any:
        self.last = self.head.predict_action(hidden_states, modality_id)
        return self.last


def run_eval(args: argparse.Namespace) -> dict:
    import torch
    import yaml
    from accelerate import PartialState
    from peft import PeftModel

    trainer = _load_trainer()
    from omnivla_training.checkpoint_utils import checkpoint_step
    from omnivla_training.turn_sampling import turn_rates
    from prismatic.models.action_heads import L1RegressionActionHead_idcat
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    from prismatic.models.projectors import ProprioProjector
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction_Nav_MMN
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.vla.constants import ACTION_DIM, POSE_DIM
    from prismatic.vla.datasets import KiwiBotDatasetComplete
    from omnivla_training.episode_manifest import load_episode_subset

    ckpt = args.checkpoint_dir
    step = args.step if args.step is not None else checkpoint_step(ckpt)
    saved = {}
    if (ckpt / "resolved_config.yaml").exists():
        saved = yaml.safe_load((ckpt / "resolved_config.yaml").read_text())
    model_saved, dataset_saved = saved.get("model", {}), saved.get("dataset", {})
    base_model = args.base_model or model_saved.get("requested_vla_path") or "NHirose/omnivla-original"

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    model_cfg = {
        "vla_path": base_model,
        "num_images_in_input": model_saved.get("num_images_in_input", 2),
    }
    _, vla, processor = trainer.load_vla_and_processor(model_cfg, PartialState(), device)
    vla = PeftModel.from_pretrained(vla, ckpt / "lora_adapter", is_trainable=False).eval()
    pose_projector = ProprioProjector(llm_dim=vla.llm_dim, proprio_dim=POSE_DIM).to(device).eval()
    head = L1RegressionActionHead_idcat(input_dim=vla.llm_dim, hidden_dim=vla.llm_dim, action_dim=ACTION_DIM)
    head = head.to(device=device, dtype=torch.bfloat16).eval()
    pose_projector.load_state_dict(trainer.load_head_state(ckpt, ("pose_projector", "proprio_projector"), step, device))
    head.load_state_dict(trainer.load_head_state(ckpt, ("action_head",), step, device))
    capture = _CapturingHead(head)
    num_patches = vla.vision_backbone.get_num_patches() * vla.vision_backbone.get_num_images_in_input() + 1

    root = args.dataset_root
    total_episodes = json.loads((root / "meta" / "info.json").read_text())["total_episodes"]
    rng = random.Random(args.seed)
    pool = load_episode_subset(args.episodes_file) if args.episodes_file else range(total_episodes)
    episodes = rng.sample(pool, min(args.num_samples, len(pool)))
    dataset = KiwiBotDatasetComplete(
        src_dir=root,
        episodes=episodes,
        action_tokenizer=ActionTokenizer(processor.tokenizer),
        base_tokenizer=processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder,
        context_size=int(dataset_saved.get("context_size", 5)),
        action_key=dataset_saved.get("action_key", "action"),
        goal_ahead_frames=args.goal_ahead or dataset_saved.get("goal_ahead_frames"),
        gps_heading=args.gps_heading or bool(dataset_saved.get("gps_heading", False)),
        odom_heading=args.odom_heading or bool(dataset_saved.get("odom_heading", False)),
        goal_stop=args.goal_stop or bool(dataset_saved.get("goal_stop", False)),
        action_spacing=args.action_spacing
        or int(dataset_saved.get("action_spacing", 1 if saved else ORIGINAL_ACTION_SPACING)),
    )
    collator = PaddedCollatorForActionPrediction_Nav_MMN(
        processor.tokenizer.model_max_length,
        processor.tokenizer.pad_token_id,
        padding_side="right",
        num_img=int(model_cfg["num_images_in_input"]),
    )

    rates = turn_rates(root / "data", dataset._index, 8) if args.turning_share > 0 else np.zeros(len(dataset))
    turning = np.flatnonzero(np.abs(rates) > args.turn_rate).tolist()
    n_turn = min(round(args.num_samples * args.turning_share), len(turning))
    picks = rng.sample(turning, n_turn) + rng.sample(range(len(dataset)), min(args.num_samples - n_turn, len(dataset)))
    rng.shuffle(picks)
    samples, sample_episodes, sample_rates = [], [], []
    swapped = 0
    for i in picks:
        try:
            # The loader swaps frames lacking a GPS course via global random; seed it for repeatable picks.
            random.seed(args.seed * 1_000_003 + i)
            sample = dataset[i]
            samples.append(sample)
            sample_episodes.append(sample.get("episode_index", dataset._index[i][0]))
            swapped += sample.get("episode_index", dataset._index[i][0]) != dataset._index[i][0]
            sample_rates.append(rates[i])
        except Exception as exc:
            print(f"skipping sample {i}: {exc}", file=sys.stderr)
    print(
        f"{len(samples)} samples from {len(set(sample_episodes))} episodes"
        f" ({swapped} moved to another episode by the loader)"
    )

    @torch.no_grad()
    def predict(sample: dict) -> np.ndarray:
        tok = processor.tokenizer
        if args.goal_heading_off:
            sample = dict(sample, goal_pose=no_heading_change(sample["goal_pose"]))
        batch = trainer.finalize_batch(collator([sample]), tok.pad_token_id, tok.model_max_length)
        capture.last = None
        trainer.run_forward_pass(
            vla=vla,
            action_head=capture,
            pose_projector=pose_projector,
            batch=batch,
            device=device,
            num_patches=num_patches,
            obj_loss_weight=0.1,
            smoothness_loss_weight=0.1,
        )
        return capture.last[0].float().cpu().numpy()

    def partner_for(k: int, need_pose: bool) -> Optional[dict]:
        for shift in range(1, len(samples)):
            j = (k + shift) % len(samples)
            if sample_episodes[j] != sample_episodes[k] and (not need_pose or samples[j]["modality_id"] == GPS_MODALITY):
                return samples[j]
        return None

    results: dict = {
        "modes": {},
        "baselines": {},
        "goal_sensitivity": {},
        "steering": {},
    }
    for name in args.modes:
        preds, gts, shuffled_gap, poses = [], [], [], []
        for k, sample in enumerate(samples):
            has_gps = sample["modality_id"] == GPS_MODALITY
            mid, needs_pose = (sample["modality_id"], False) if name == "as_trained" else MODES[name]
            if needs_pose and not has_gps:
                continue
            s = dict(sample, modality_id=mid)
            if mid in NO_TEXT_MODES:
                # The paper's loaders train these modes on a fixed "no instruction" prompt.
                s.update(
                    input_ids=sample["input_ids_no_text"],
                    labels=sample["labels_no_text"],
                )
            pred = predict(s)
            preds.append(pred)
            poses.append(sample["goal_pose"])
            gts.append(sample["actions"])
            need = needs_pose or (name == "as_trained" and has_gps)
            partner = partner_for(k, need) if name in ("image", "pose", "pose_image", "as_trained") else None
            if partner is not None:
                other = dict(
                    s,
                    pixel_values_goal=partner["pixel_values_goal"],
                    goal_pose=partner["goal_pose"],
                )
                shuffled_gap.append(float(np.abs(pred - predict(other)).mean()))
        if preds:
            results["modes"][name] = summarize(np.stack(preds), np.stack(gts))
            if shuffled_gap:
                results["goal_sensitivity"][name] = float(np.mean(shuffled_gap))
            if name not in ("image", "language"):
                results["steering"][name] = steering_fit(np.stack(poses), np.stack(preds))
        print(f"done: {name} ({len(preds)} samples)")
    all_gt = np.stack([s["actions"] for s in samples])
    results["baselines"] = baselines(all_gt)
    if args.turning_share > 0:
        results["turn_sign_check"] = turn_sign_check(np.array(sample_rates), all_gt, args.turn_rate)

    if args.text_swap:
        texts = {
            "straight": args.text_straight,
            "left": args.text_left,
            "right": args.text_right,
        }
        parser_module = sys.modules[KiwiBotDatasetComplete.__module__]
        original_parse = parser_module._parse_lerobot_step
        rows = {k: [] for k in texts}
        for i in picks[: args.text_swap_samples]:
            row = {}
            try:
                for label, text in texts.items():
                    parser_module._parse_lerobot_step = _forced_text(original_parse, text)
                    row[label] = predict(dataset[i])
            except Exception as exc:
                print(f"text swap skipping sample {i}: {exc}", file=sys.stderr)
                continue
            finally:
                parser_module._parse_lerobot_step = original_parse
            for label, pred in row.items():
                rows[label].append(pred)
        if rows["straight"]:
            results["text_swap"] = summarize_text_swap({k: np.stack(v) for k, v in rows.items()})
            results["text_swap"]["texts"] = texts
        print(f"done: text swap ({len(rows['straight'])} frames)")
    return results


def _print_eval(results: dict) -> None:
    rows = {
        **results["modes"],
        **{f"[baseline {k}]": v for k, v in results["baselines"].items()},
    }
    print(f"{'mode':<22}{'n':>5}{'l1':>8}{'xy_l1':>8}{'turn_acc':>10}{'n_turn':>7}{'corr_x':>8}{'corr_y':>8}{'sens':>8}")
    for name, m in rows.items():
        sens = results["goal_sensitivity"].get(name)
        print(
            f"{name:<22}{m['n']:>5}{m['l1']:>8.3f}{m['final_xy_l1']:>8.3f}{m['turn_sign_agreement']:>10.2f}"
            f"{m['n_turning']:>7}{m['corr_final_x']:>8.2f}{m['corr_final_y']:>8.2f}"
            f"{'' if sens is None else format(sens, '8.3f'):>8}"
        )
    print("sens: mean change in predicted waypoints when the goal is swapped for another episode's (0 = goal ignored)")
    if results["steering"]:
        print("\nsteering: aim at waypoint 4 (degrees, + is left) = lean + gain x goal bearing")
        for name, fit in results["steering"].items():
            if fit["lean_deg"] is None:
                print(f"  {name:<20}too few samples ({fit['n']})")
                continue
            print(
                f"  {name:<20}lean {fit['lean_deg']:+5.1f}  gain {fit['gain']:+.3f}  corr {fit['corr']:+.2f}  "
                f"aim left on {fit['aim_left_fraction']:.0%}  n={fit['n']}"
            )
            for side in ("left", "right"):
                if fit[f"{side}_n"]:
                    print(
                        f"    goals 30 to 90 deg {side:<5}: aims {side} on {fit[f'{side}_aim_fraction']:.0%}, "
                        f"mean aim {fit[f'{side}_mean_aim_deg']:+5.1f} deg, n={fit[f'{side}_n']}"
                    )
        print(
            "  field logs for reference: 3,000 step model lean +1.0, gain -0.003; earlier salo-20h lean +5.9, gain +0.065"
        )
    check = results.get("turn_sign_check")
    if check:
        print(
            f"\nground truth final y on left turns (angular.z > 0): {check['mean_final_y_left_turns']} "
            f"(n={check['n_left']}), on right turns: {check['mean_final_y_right_turns']} (n={check['n_right']})"
        )
        print("  positive y means left if the left value is positive and the right one negative")
    swap = results.get("text_swap")
    if swap:
        print(f"\ntext swap on {swap['n']} frames (y is positive to the left):")
        for label in swap["mean_final_y"]:
            print(
                f"  {label:<9}mean final y {swap['mean_final_y'][label]:+.3f}"
                f"   mean final x {swap['mean_final_x'][label]:+.3f}   {swap['texts'][label]}"
            )
        print(
            f"  left minus right (final y): {swap['left_minus_right_y']:+.3f}, "
            f"left above right on {swap['left_above_right_fraction']:.0%} of frames, "
            f"mean change between texts {swap['mean_change_between_texts']:.3f}"
        )
        print("  text is used if left minus right is clearly above 0, and the change between texts is not near 0")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gc = sub.add_parser(
        "goal-check",
        help="CPU check: does a computed heading and nearer goal predict turns?",
    )
    gc.add_argument("--dataset-root", type=Path, required=True)
    gc.add_argument("--num-episodes", type=int, default=300)
    gc.add_argument("--seed", type=int, default=0)
    gc.add_argument("--turn-rate", type=float, default=0.3)
    tc = sub.add_parser(
        "text-check",
        help="CPU check: do left and right instructions match the recorded turns?",
    )
    tc.add_argument("--dataset-root", type=Path, required=True)
    tc.add_argument("--num-episodes", type=int, default=1000)
    tc.add_argument("--seed", type=int, default=0)
    tc.add_argument("--min-deg", type=float, default=45.0)
    ho = sub.add_parser(
        "holdout",
        help="CPU: write held-out episodes from whole areas the model never trains on.",
    )
    ho.add_argument("--dataset-root", type=Path, required=True)
    ho.add_argument("--output", type=Path, required=True)
    ho.add_argument("--share", type=float, default=0.02)
    ho.add_argument("--cell-m", type=float, default=1000.0)
    ho.add_argument("--seed", type=int, default=7)
    ev = sub.add_parser("eval", help="Run a checkpoint on sampled R-KNav frames.")
    ev.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="A --<step>_chkpt folder or an HF snapshot.",
    )
    ev.add_argument(
        "--step",
        type=int,
        default=None,
        help="Needed for an HF snapshot (e.g. 120000).",
    )
    ev.add_argument("--dataset-root", type=Path, required=True)
    ev.add_argument(
        "--base-model",
        default=None,
        help="Defaults to the base model saved with the checkpoint.",
    )
    ev.add_argument("--num-samples", type=int, default=100)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument(
        "--goal-ahead",
        type=int,
        nargs=2,
        default=None,
        help="Goal this many frames ahead; defaults to the checkpoint's saved setting.",
    )
    ev.add_argument(
        "--goal-heading-off",
        action="store_true",
        help="Ablation: send goal pose cos/sin as [1, 0] (no heading change) in every prediction.",
    )
    ev.add_argument(
        "--gps-heading",
        action="store_true",
        help="Heading from the GPS track; defaults to the checkpoint's saved setting.",
    )
    ev.add_argument(
        "--odom-heading",
        action="store_true",
        help="Heading from the recorded /odometry/global yaw; defaults to the checkpoint's saved setting.",
    )
    ev.add_argument(
        "--action-spacing",
        type=int,
        default=None,
        help="Frames between waypoints; defaults to the checkpoint's saved setting, 3 for the original.",
    )
    ev.add_argument(
        "--episodes-file",
        type=Path,
        default=None,
        help="Sample only these episodes (JSON list), for example the training holdout.",
    )
    ev.add_argument(
        "--goal-stop",
        action="store_true",
        help="A stop before the goal becomes the goal; defaults to the checkpoint's saved setting.",
    )
    ev.add_argument(
        "--turning-share",
        type=float,
        default=0.5,
        help="Fraction of samples taken from frames that start a turn (0 = random frames).",
    )
    ev.add_argument(
        "--turn-rate",
        type=float,
        default=0.3,
        help="Mean angular.z (rad/s) over the next 8 frames that counts as turning.",
    )
    ev.add_argument("--modes", nargs="+", default=DEFAULT_MODES, choices=DEFAULT_MODES)
    ev.add_argument(
        "--text-swap",
        action="store_true",
        help="Run the same frames with straight, left and right instructions.",
    )
    ev.add_argument("--text-swap-samples", type=int, default=50)
    ev.add_argument("--text-straight", default="Proceed straight on the asphalt path.")
    ev.add_argument("--text-left", default="Turn left at the intersection.")
    ev.add_argument("--text-right", default="Turn right at the intersection.")
    ev.add_argument("--output", type=Path, default=None, help="Write the summary as JSON.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "text-check":
        _print_text_check(text_check(args.dataset_root, args.num_episodes, args.seed, args.min_deg))
        return 0
    if args.command == "holdout":
        result = make_holdout(args.dataset_root, args.share, args.cell_m, args.seed)
        args.output.write_text(json.dumps(result["episodes"]))
        print(
            f"held out {len(result['episodes'])} of {result['total']} episodes "
            f"from {result['cells']} areas of {args.cell_m:.0f} m -> {args.output}"
        )
        return 0
    if args.command == "goal-check":
        _print_goal_check(goal_check(args.dataset_root, args.num_episodes, args.seed, args.turn_rate))
        return 0
    results = run_eval(args)
    _print_eval(results)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
