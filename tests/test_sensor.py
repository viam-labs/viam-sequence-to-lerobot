"""The sensor source: push-planner's push-state Readings as state and action, one frame per decision."""

from __future__ import annotations

import json

import numpy as np
import pytest

from viam_sequence_to_lerobot.convert import ConversionConfig, EpisodeSkip, build_episode, convert
from viam_sequence_to_lerobot.export_reader import load_export

from conftest import SENSOR, SENSOR_FRAMES, TOP_CAM

NAMES = dict(state_names=("pusher_x", "pusher_y", "goal_x", "goal_y"), action_names=("mode", "dx", "dy"))


def sensor_config(export_dir, tmp_path, **overrides) -> ConversionConfig:
    kw = dict(export_dir=export_dir, output_root=tmp_path / "out", repo_id="test/push", camera_components=(TOP_CAM,),
              arm_components=(), sensor=SENSOR, state_keys=("pusher", "goal"), action_key="decision",
              min_frames=1, **NAMES)
    return ConversionConfig(**{**kw, **overrides})


def test_one_frame_per_decision_with_the_next_decision_as_its_action(sensor_export, tmp_path):
    export = load_export(sensor_export)
    episode = build_episode(export, export.sequences[0], sensor_config(sensor_export, tmp_path))
    np.testing.assert_allclose(episode.states, [s for s, _, _ in SENSOR_FRAMES], rtol=1e-6)
    np.testing.assert_allclose(episode.actions, [a for _, a, _ in SENSOR_FRAMES], rtol=1e-6)
    assert [p.stem for p in episode.images[TOP_CAM]] == [name for _, _, name in SENSOR_FRAMES]
    assert episode.task == "push the block to the goal" and episode.segments == ()


def test_convert_writes_separate_state_and_action_names_and_min_frames_applies(sensor_export, tmp_path):
    summary = convert(sensor_config(sensor_export, tmp_path, workers=1, vcodec="libsvtav1"))
    assert (summary.episodes_written, summary.frames_written) == (1, 6)
    features = json.loads((tmp_path / "out" / "meta" / "info.json").read_text())["features"]
    assert features["observation.state"]["names"] == list(NAMES["state_names"])
    assert features["action"]["names"] == list(NAMES["action_names"])
    assert (features["observation.state"]["shape"], features["action"]["shape"]) == ([4], [3])
    assert "observation.images.top_cam" in features
    with pytest.raises(ValueError, match=r"only 6 frames \(min 7\)"):
        convert(sensor_config(sensor_export, tmp_path, output_root=tmp_path / "out2", min_frames=7))


def test_names_must_match_the_widths_and_keys_must_exist(sensor_export, tmp_path):
    export = load_export(sensor_export)
    with pytest.raises(ValueError, match="state has 4 values but 3 names"):
        build_episode(export, export.sequences[0], sensor_config(sensor_export, tmp_path, state_names=("a", "b", "c")))
    with pytest.raises(ValueError, match="no 'velocity' in Readings"):
        build_episode(export, export.sequences[0], sensor_config(sensor_export, tmp_path, state_keys=("velocity",)))
    with pytest.raises(EpisodeSkip, match="no Readings from 'other-sensor'"):
        build_episode(export, export.sequences[0], sensor_config(sensor_export, tmp_path, sensor="other-sensor"))


@pytest.mark.parametrize("bad, msg", [
    (dict(action_key=None), "needs state_keys"),
    (dict(arm_components=("xarm",)), "replaces the arms"),
    (dict(camera_components=(TOP_CAM, "wrist")), "one camera"),
    (dict(sensor=None), "need a sensor"),
])
def test_sensor_config_is_checked(tmp_path, bad, msg):
    with pytest.raises(ValueError, match=msg):
        sensor_config(tmp_path, tmp_path, **bad)
