#!/usr/bin/env python3
"""Offline tests for the CPU parts of omnivla/offline_eval.py (no GPU, no model)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from omnivla_training import offline_eval as oe


def make_actions(final_y: list[float]) -> np.ndarray:
    gt = np.zeros((len(final_y), 8, 4), dtype=np.float32)
    gt[:, :, 0] = np.linspace(0, 8, 8)
    gt[:, -1, 1] = final_y
    return gt


def test_summarize_perfect_prediction() -> None:
    gt = make_actions([3.0, -3.0, 2.0, -2.0])
    result = oe.summarize(gt, gt)
    assert result["l1"] == 0
    assert result["turn_sign_agreement"] == 1.0
    assert result["corr_final_y"] > 0.99


def test_summarize_flipped_turns_disagree() -> None:
    gt = make_actions([3.0, -3.0, 2.0, -2.0])
    pred = gt.copy()
    pred[:, -1, 1] *= -1
    assert oe.summarize(pred, gt)["turn_sign_agreement"] == 0.0


def test_summarize_ignores_small_turns_in_the_agreement() -> None:
    gt = make_actions([0.2, -0.3, 3.0])
    result = oe.summarize(gt, gt)
    assert result["n_turning"] == 1


def test_baselines_report_the_zero_predictor() -> None:
    gt = make_actions([3.0, -3.0])
    assert oe.baselines(gt)["zeros"]["l1"] > 0


def test_text_swap_summary_detects_a_model_that_uses_the_text() -> None:
    base = make_actions([0.0, 0.0, 0.0])
    left, right = base.copy(), base.copy()
    left[:, -1, 1] = 2.0
    right[:, -1, 1] = -2.0
    result = oe.summarize_text_swap({"straight": base, "left": left, "right": right})
    assert result["left_minus_right_y"] == 4.0
    assert result["left_above_right_fraction"] == 1.0
    assert result["mean_change_between_texts"] > 0


def test_text_swap_summary_shows_zero_change_for_a_model_that_ignores_the_text() -> None:
    base = make_actions([1.0, -1.0])
    result = oe.summarize_text_swap({"straight": base, "left": base, "right": base})
    assert result["left_minus_right_y"] == 0.0
    assert result["mean_change_between_texts"] == 0.0


def test_forced_text_keeps_observation_and_action_but_replaces_the_instruction() -> None:
    def parse(item, action_key="action"):
        return {"obs": item}, [1.0, 2.0], "original"

    wrapped = oe._forced_text(parse, "Turn left.")
    assert wrapped("x", action_key="action") == ({"obs": "x"}, [1.0, 2.0], "Turn left.")


def test_window_mean_looks_ahead_and_shrinks_at_the_end() -> None:
    result = oe.window_mean(np.array([0.0, 2.0, 4.0, 6.0]), 2)
    assert result.tolist() == [1.0, 3.0, 5.0, 6.0]


def test_turn_sign_check_separates_left_and_right_turns() -> None:
    gt = make_actions([3.0, -2.0, 0.0])
    result = oe.turn_sign_check(np.array([0.5, -0.5, 0.0]), gt, 0.3)
    assert result["n_left"] == 1 and result["n_right"] == 1
    assert result["mean_final_y_left_turns"] == 3.0
    assert result["mean_final_y_right_turns"] == -2.0


def test_goal_check_episode_needs_the_course_heading_to_see_a_left_turn() -> None:
    # Drives east for 200 frames, then north; turns left around frame 200.
    t = np.arange(400)
    east = np.minimum(t, 199) * 0.1
    north = np.maximum(t - 199, 0) * 0.1
    yaw = np.zeros(400)
    yaw[195:206] = 1.0

    hits = oe.goal_check_episode(east, north, yaw)

    assert hits["turn_left"].all() and len(hits["turn_left"]) > 5
    assert hits["course + ahead"].all()
    assert hits["course + last"].all()
    assert not hits["heading 0 + ahead"].any()


def test_goal_coverage_finds_a_stop_ahead_and_a_goal_behind() -> None:
    # East 10 m, stop 5 s, then back west past the start.
    t = np.arange(400)
    east = np.interp(t, [0, 100, 150, 399], [0.0, 10.0, 10.0, -15.0])
    stop, behind = oe.goal_coverage_episode(east, np.zeros(400))

    assert stop[:10].all() and not stop[-10:].any()
    assert not behind[:10].any() and behind[30:60].any()


def test_goal_check_reads_a_dataset_and_prefers_the_course_heading(
    tmp_path: Path,
) -> None:
    (tmp_path / "meta").mkdir()
    (tmp_path / "data" / "chunk-000").mkdir(parents=True)
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"total_episodes": 1}))
    t = np.arange(400)
    east_m = np.minimum(t, 199) * 0.1
    north_m = np.maximum(t - 199, 0) * 0.1
    yaw = np.zeros(400)
    yaw[195:206] = 1.0
    lat = 4.0 + north_m / 110_540
    lon = -74.0 + east_m / (111_320 * np.cos(np.radians(4.0)))
    pq.write_table(
        pa.table(
            {
                "episode_index": np.zeros(400, dtype=np.int64),
                "frame_index": t[::-1].copy(),
                "action": pa.array([[1.0, v] for v in yaw[::-1]], type=pa.list_(pa.float32())),
                "observation.state.waypoints": pa.array(
                    [[a, b] for a, b in zip(lon[::-1], lat[::-1])],
                    type=pa.list_(pa.float64()),
                ),
            }
        ),
        tmp_path / "data" / "chunk-000" / "file-000.parquet",
    )

    result = oe.goal_check(tmp_path, num_episodes=5, seed=0, turn_rate=0.3)

    assert result["left_share"] == 1.0
    assert result["accuracy"]["course + ahead"] == 1.0
    assert result["accuracy"]["heading 0 + ahead"] == 0.0
    assert result["moving_frames"] > 300 and result["goal_behind_share"] == 0.0


def test_steering_fit_recovers_the_lean_and_the_gain() -> None:
    bearing = np.radians(np.linspace(-90, 90, 40))
    pose = np.stack(
        [np.cos(bearing) * 100, np.sin(bearing) * 100, np.ones(40), np.zeros(40)],
        axis=1,
    )
    aim = np.radians(2.0 + 0.1 * np.degrees(bearing))
    preds = np.zeros((40, 8, 4))
    preds[:, 4, 0], preds[:, 4, 1] = np.cos(aim), np.sin(aim)

    fit = oe.steering_fit(pose, preds)

    assert abs(fit["lean_deg"] - 2.0) < 0.3 and abs(fit["gain"] - 0.1) < 0.01


def test_steering_fit_ignores_samples_without_a_goal_and_far_behind_goals() -> None:
    pose = np.array(
        [
            [0, 0, 1, 0],
            [0, 0, 1, 0],
            [-100, 5, 1, 0],
            [100, 0, 1, 0],
            [100, 10, 1, 0],
            [100, -10, 1, 0],
        ],
        float,
    )
    preds = np.zeros((6, 8, 4))
    preds[:, 4, 0] = 1.0
    fit = oe.steering_fit(pose, preds)
    assert fit["n"] == 3 and abs(fit["gain"]) < 1e-6


def test_no_heading_change_keeps_the_position_and_resets_cos_sin() -> None:
    original = np.array([12.0, -3.0, 0.5, 0.87], dtype=np.float32)
    result = oe.no_heading_change(original)
    assert result.tolist() == [12.0, -3.0, 1.0, 0.0]
    assert original[2] == np.float32(0.5)


def test_classify_text_picks_the_turn_side() -> None:
    assert oe.classify_text("Turn left at the intersection.") == "left"
    assert oe.classify_text("Turn right onto the concrete path.") == "right"
    assert oe.classify_text("Turn left, then turn right.") == "mixed"
    assert oe.classify_text("Proceed straight on the asphalt path.") == "straight"
    assert oe.classify_text("Stop at the curb.") == "other"


def test_turn_extremes_reports_the_largest_left_and_right_change() -> None:
    yaw = np.zeros(200)
    yaw[10:60] = np.radians(90) / 5.0  # 90 degrees to the left over 5 s
    yaw[120:150] = -np.radians(30) / 3.0  # 30 degrees to the right over 3 s
    left, right = oe.turn_extremes(yaw)
    assert round(left) == 90 and round(right) == 30


def test_text_check_compares_instructions_with_recorded_turns(tmp_path: Path) -> None:
    (tmp_path / "meta").mkdir()
    (tmp_path / "data" / "chunk-000").mkdir(parents=True)
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"total_episodes": 2}))
    pq.write_table(
        pa.table({"task_index": [0, 1], "task": ["Turn left now.", "Go straight."]}),
        tmp_path / "meta" / "tasks.parquet",
    )
    yaw = np.zeros(100)
    yaw[10:60] = np.radians(90) / 5.0
    pq.write_table(
        pa.table(
            {
                "episode_index": np.repeat([0, 1], 100),
                "frame_index": np.tile(np.arange(100), 2),
                "task_index": np.repeat([0, 1], 100),
                "action": pa.array(
                    [[1.0, v] for v in np.concatenate([yaw, np.zeros(100)])],
                    type=pa.list_(pa.float32()),
                ),
            }
        ),
        tmp_path / "data" / "chunk-000" / "file-000.parquet",
    )

    result = oe.text_check(tmp_path, num_episodes=2, seed=0, min_deg=45)

    assert result["classes"]["left"] == [1, 1, 0, 0]
    assert result["classes"]["straight"] == [1, 0, 0, 1]


def test_side_aim_splits_left_and_right_goals():
    out = oe.side_aim(np.array([-50.0, -60.0, 45.0, 5.0]), np.array([-10.0, 2.0, 8.0, 0.0]))
    assert out["right_n"] == 2 and out["right_aim_fraction"] == 0.5
    assert out["left_n"] == 1 and out["left_mean_aim_deg"] == 8.0


def test_stop_speed_episode_measures_distance_to_the_stop():
    # Drives north 1 m per frame for 30 frames, then stands still.
    north = np.r_[np.arange(30.0), np.full(30, 29.0)]
    speed = np.r_[np.full(30, 1.0), np.zeros(30)]
    dist, spd = oe.stop_speed_episode(np.zeros(60), north, speed)
    assert len(dist) and dist.min() >= 0 and spd[dist.argmax()] == 1.0
    rows = oe.stop_speed_bins(dist, spd)
    assert abs(sum(r["share"] for r in rows) - 1) < 1e-9


def test_holdout_by_area_keeps_whole_areas_out() -> None:
    # Two areas about 5 km apart, 50 episodes each, plus one with no GPS.
    starts = {i: (-74.000, 4.600) for i in range(50)}
    starts.update({i: (-74.045, 4.600) for i in range(50, 100)})
    starts[100] = (float("nan"), float("nan"))
    held, cells = oe.holdout_by_area(starts, share=0.4, cell_m=1000.0, seed=0)
    assert len(cells) == 1
    assert held in (list(range(50)), list(range(50, 100)))
    held, cells = oe.holdout_by_area(starts, share=0.1, cell_m=1000.0, seed=0)
    assert held == [] and cells == []
