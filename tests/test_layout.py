"""Custom layouts use the same fixtures and writer as standard arm conversions."""

import json
from dataclasses import replace

import numpy as np
import pyarrow.parquet as pq
import pytest

from conftest import ARM, CAMERA, LEFT_ARM, RIGHT_ARM, RIGHT_GRIPPER, WRIST_CAMERA, arm_values
from viam_sequence_to_lerobot.convert import ConversionConfig, EpisodeSkip, build_episode, convert
from viam_sequence_to_lerobot.export_reader import load_export
from viam_sequence_to_lerobot.layout import Field, Layout


def joints(component):
    return Field(component, "JointPositions", "positions.values",
                 tuple(f"{component}.{i}" for i in range(6)), scale=np.pi / 180)


def test_custom_action_and_extra_with_one_camera(bimanual_export, tmp_path):
    jaw = Field(RIGHT_GRIPPER, "DoCommand", "docommand_output.position", ("jaw",), scale=.001)
    layout = Layout(cameras={"front": CAMERA}, state=(joints(LEFT_ARM), jaw),
                    action=(joints(RIGHT_ARM),), extra={"reference": (jaw,)}, robot_type="test")
    config = ConversionConfig(bimanual_export, tmp_path / "ds", "test/example",
                              layout=layout, vcodec="h264", workers=1)
    summary = convert(config)
    # Ignore the sequence missing a gripper and the one with an unexpected joint count.
    assert (summary.episodes_written, summary.frames_written, len(summary.skipped)) == (1, 10, 2)
    info = json.loads((config.output_root / "meta/info.json").read_text())
    assert info["robot_type"] == "test"
    assert "observation.images.front" in info["features"]
    assert info["features"]["observation.state"]["names"][-1] == "jaw"
    assert info["features"]["action"]["shape"] == [6]
    rows = pq.read_table(config.output_root / "data").to_pylist()
    np.testing.assert_allclose(rows[0]["observation.state"], [*np.deg2rad(arm_values(1, 0)), .501])
    np.testing.assert_allclose(rows[0]["reference"], [.501])
    np.testing.assert_allclose(rows[0]["action"], np.deg2rad(arm_values(2, 100)))


def test_two_views_next_state_and_staged_tasks(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    seq = replace(export.sequences[0], tags=("cmd:reach", "stage_ms:500:lift: left", "stage_ms:300:close"))
    layout = Layout(cameras={"room": CAMERA, "tool": WRIST_CAMERA}, state=(joints(ARM),))
    config = ConversionConfig(synthetic_export, tmp_path / "ds", "test/example", layout=layout)
    with pytest.raises(EpisodeSkip, match="missing"):
        build_episode(export, seq, config)
    # At 5 Hz the missing odd ticks are never sampled.
    episode = build_episode(export, seq, replace(config, fps=5))
    assert set(episode.images) == {"room", "tool"}
    assert episode.frame_tasks[:3] == ["reach", "close", "lift: left"]
    np.testing.assert_allclose(episode.states[0], np.deg2rad(arm_values(2, 0)))
    np.testing.assert_array_equal(episode.actions[:-1], episode.states[1:])


def test_calibrated_scalar_and_zero_denominator(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    seq = export.sequences[0]
    sensor = Field(ARM, "EndPosition", "pose.x", ("fraction",), divide_by="pose.y", clip=(0, .75))
    config = ConversionConfig(synthetic_export, tmp_path / "ds", "test/example",
                              layout=Layout({"view": CAMERA}, (sensor,)), fps=5)
    episode = build_episode(export, seq, config)
    np.testing.assert_allclose(episode.states[:2, 0], [2 / 3, .75])
    for row in export.tabular_rows(seq.sequence_id, ARM, "EndPosition"):
        row.payload["pose"]["y"] = 0
    with pytest.raises(EpisodeSkip, match="denominator"):
        build_episode(export, seq, config)


def test_sensor_only_layout_from_json(tmp_path, synthetic_export):
    # A camera and a range sensor, without an arm or a gripper.
    path = tmp_path / "range.json"
    path.write_text(json.dumps({
        "cameras": {"front": CAMERA},
        "state": [{"component": "ranger", "method": "Readings", "path": "readings.range_mm",
                   "names": ["range_m"], "scale": .001}],
    }))
    export = load_export(synthetic_export)
    seq = export.sequences[0]
    readings = export.tabular_rows(seq.sequence_id, ARM, "EndPosition")
    export.tabular_by_sequence[seq.sequence_id] = [
        replace(row, component_name="ranger", method_name="Readings", payload={"readings": {"range_mm": 10 * i}})
        for i, row in enumerate(readings)
    ]
    config = ConversionConfig(synthetic_export, tmp_path / "ds", "test/range", layout=Layout.load(path),
                              tolerance_s=.15)
    episode = build_episode(export, seq, config)
    assert episode.states.shape[1] == 1
    np.testing.assert_allclose(episode.states[0], [.01])
    np.testing.assert_allclose(episode.actions[0], [.02])


@pytest.mark.parametrize("change", [
    {"state": ()}, {"action": ()}, {"state": (joints(ARM), joints(ARM))},
    {"extra": {"action": (joints(ARM),)}}, {"cameras": {}}, {"cameras": {"a.b": "c", "a-b": "d"}},
])
def test_invalid_layout(change):
    with pytest.raises(ValueError):
        replace(Layout({"front": CAMERA}, (joints(ARM),)), **change)
