"""G2 captures exercise the same export reader and streaming writer as ordinary arms."""

import json
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import BASE, _write_image
from viam_sequence_to_lerobot.convert import ConversionConfig, EpisodeSkip, build_episode, convert
from viam_sequence_to_lerobot.export_reader import load_export
from viam_sequence_to_lerobot.g2 import sensors


@pytest.fixture
def g2(tmp_path):
    config = ConversionConfig(
        export_dir=tmp_path, output_root=tmp_path / "ds", repo_id="test/g2",
        input_layout="g2", arm_components=("l", "r"), grippers=("lg", "rg"),
        camera_components=("mouth", "lw", "rw"), vcodec="h264", workers=1,
    )
    sequences = [dict(sequence_id="a", tags=["cmd:reach", "stage_ms:200:lift: left", "stage_ms:100:close"],
                      start_at=BASE, end_at=BASE + timedelta(seconds=2))]
    tabular, binary = [], []
    for i in range(12):
        stamp = BASE + timedelta(milliseconds=i * 100)
        values = [
            ("l", "JointPositions", {"positions": {"values": [i] * 7}}),
            ("r", "JointPositions", {"positions": {"values": [180] * 7}}),
            ("body", "JointPositions", {"positions": {"values": [90] * 5}}),
            ("head", "JointPositions", {"positions": {"values": [0] * 3}}),
            ("lg", "IsHoldingSomething", {"meta": {"jaw": -0.5, "closed": -1}}),
            ("rg", "IsHoldingSomething", {"meta": {"jaw": -1.1, "closed": -1}}),
            ("odometry", "LinearVelocity", {"linear_velocity": {"y": 0.02}}),
            ("odometry", "AngularVelocity", {"angular_velocity": {"z": 90}}),
            ("base", "DoCommand", {"docommand_output": {"pose": {"x": -100 * i, "y": 50, "theta": 90}}}),
        ]
        for name, method, payload in values:
            tabular.append(dict(sequence_id="a", timestamp=stamp, component_name=name,
                                method_name=method, payload=json.dumps(payload)))
        for camera in config.camera_components:
            path = f"{camera}/{i}.jpeg"
            _write_image(tmp_path / path, i)
            binary.append(dict(sequence_id="a", timestamp=stamp + timedelta(milliseconds=25 if i == 1 else 0),
                               component_name=camera, method_name="GetImages", path=path))
    for name, rows in [("sequences", sequences), ("tabular_data", tabular), ("binary_data", binary)]:
        pq.write_table(pa.Table.from_pylist(rows[::-1]), tmp_path / f"{name}.parquet")
    return config


def test_g2_velocity_and_stages(g2):
    assert (g2.image_pad, g2.image_size, g2.tolerance_s) == (True, 224, .15)
    export = load_export(g2.export_dir)
    export.tabular_by_sequence["a"] = [r for r in export.tabular_by_sequence["a"] if r.component_name != "base"]
    episode = build_episode(export, export.sequences[0], g2)
    assert episode.states.shape == (11, 26)
    assert episode.states.dtype == np.float32
    np.testing.assert_allclose(episode.states[0], [
        *([0] * 7), .5, *([np.pi] * 7), 1, *([np.pi / 2] * 5), 0, 0, 0, .02, np.pi / 2,
    ])
    np.testing.assert_array_equal(episode.actions[:-1], episode.states[1:])
    np.testing.assert_allclose(episode.actions[-1, 0], np.deg2rad(11))
    assert episode.base_origins is None
    assert episode.frame_tasks == ["reach", "close"] + ["lift: left"] * 9
    assert episode.images["left_wrist"][1] == g2.export_dir / "lw/1.jpeg"
    with pytest.raises(EpisodeSkip, match="DoCommand"):
        build_episode(export, export.sequences[0], replace(g2, base_target="relative_pose"))


def test_g2_rejects_gaps_and_invalid_grips(g2):
    export = load_export(g2.export_dir)
    rows = export.tabular_by_sequence["a"]
    jaw = next(r.payload["meta"] for r in rows if r.component_name == "lg")
    jaw["closed"] = 0
    with pytest.raises(EpisodeSkip, match="unusable"):
        build_episode(export, export.sequences[0], g2)
    jaw["closed"] = -1
    rows[:] = [r for r in rows if r.component_name != "lg" or not .15 < r.timestamp - BASE.timestamp() < .45]
    with pytest.raises(EpisodeSkip, match="IsHoldingSomething"):
        build_episode(export, export.sequences[0], g2)


def test_g2_writes_origins_and_future_world_targets(g2):
    config = replace(g2, base_target="relative_pose", image_size=32)
    assert ("base", "DoCommand") in sensors(config.arm_components, config.grippers, config.base_target)
    summary = convert(config)
    assert (summary.episodes_written, summary.frames_written) == (1, 11)
    assert summary.tasks_written == {"reach", "close", "lift: left"}
    features = json.loads((config.output_root / "meta/info.json").read_text())["features"]
    assert features["action"]["shape"] == [27]
    assert features["observation.state"]["shape"] == [26]
    for key in ("head", "left_wrist", "right_wrist"):
        assert features[f"observation.images.{key}"]["shape"] == [32, 32, 3]
    rows = pq.read_table(config.output_root / "data").to_pylist()
    np.testing.assert_allclose(rows[0]["base_origin"], [.05, 0, np.pi / 2])
    np.testing.assert_allclose(rows[0]["action"][24:], [.05, .1, np.pi / 2])
    np.testing.assert_allclose(rows[0]["action"][:24], rows[1]["observation.state"][:24])
    assert rows[0]["task_index"] != rows[1]["task_index"] != rows[2]["task_index"]


@pytest.mark.parametrize("options", [
    {"input_layout": "standard", "base_target": "relative_pose"},
    {"base_target": "bad"}, {"arm_components": ("l",)}, {"grippers": ()},
    {"camera_components": ("mouth",)}, {"action_space": "ee"}, {"action_arm": "leader"},
    {"fps": 0}, {"image_size": 31},
])
def test_invalid_layout(g2, options):
    with pytest.raises(ValueError):
        replace(g2, **options)
