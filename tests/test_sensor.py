"""The sensor source: push-planner's push-state Readings as state and action, one frame per decision."""

from __future__ import annotations

import dataclasses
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
    assert (summary.episodes_written, summary.frames_written) == (1, 7)
    features = json.loads((tmp_path / "out" / "meta" / "info.json").read_text())["features"]
    assert features["observation.state"]["names"] == list(NAMES["state_names"])
    assert features["action"]["names"] == list(NAMES["action_names"])
    assert (features["observation.state"]["shape"], features["action"]["shape"]) == ([4], [3])
    assert "observation.images.top_cam" in features
    with pytest.raises(ValueError, match=r"only 7 frames \(min 8\)"):
        convert(sensor_config(sensor_export, tmp_path, output_root=tmp_path / "out2", min_frames=8))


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
    (dict(action_space="ee"), "no action_space"),
    (dict(task_prefixes=("",)), "non-empty"),
    (dict(workers=0), "workers must be positive"),
    (dict(image_size=0), "image_size must be positive"),
    (dict(image_size=5, image_pad=True), "even image_size"),
    (dict(action_space="bogus"), "action_space must be"),
])
def test_sensor_config_is_checked(tmp_path, bad, msg):
    with pytest.raises(ValueError, match=msg):
        sensor_config(tmp_path, tmp_path, **bad)


def test_uneven_lengths_within_an_episode_name_the_sequence(sensor_export, tmp_path):
    export = load_export(sensor_export)
    seq = export.sequences[0]
    export.tabular_by_sequence[seq.sequence_id][20].payload["readings"]["decision"] = [0.0, 0.02]  # run3's action
    with pytest.raises(EpisodeSkip, match=rf"action_key values change length.*{seq.sequence_id}"):
        build_episode(export, seq, sensor_config(sensor_export, tmp_path))


def test_a_null_state_in_the_last_run_is_skipped_like_any_other(sensor_export, tmp_path):
    export = load_export(sensor_export)
    seq = export.sequences[0]
    for row in export.tabular_by_sequence[seq.sequence_id][-5:]:  # run11, the last
        row.payload["readings"]["pusher"] = None
    with pytest.raises(EpisodeSkip, match="null"):
        build_episode(export, seq, sensor_config(sensor_export, tmp_path))


def _append_reading(export, seq, payload):
    rows = export.tabular_by_sequence[seq.sequence_id]
    rows.append(dataclasses.replace(rows[-1], timestamp=rows[-1].timestamp + 0.1, payload={"readings": payload}))


def test_a_trailing_reading_without_the_action_key_ends_the_sequence(sensor_export, tmp_path):
    export = load_export(sensor_export)
    seq = export.sequences[0]
    _append_reading(export, seq, {"episode": 1, "step": 0, "settled": False, "sequences": []})  # next episode's first
    episode = build_episode(export, seq, sensor_config(sensor_export, tmp_path))
    np.testing.assert_allclose(episode.actions, [a for _, a, _ in SENSOR_FRAMES], rtol=1e-6)


def test_a_missing_action_key_before_the_last_reading_still_raises(sensor_export, tmp_path):
    export = load_export(sensor_export)
    seq = export.sequences[0]
    del export.tabular_by_sequence[seq.sequence_id][20].payload["readings"]["decision"]  # mid-sequence
    with pytest.raises(ValueError, match="decision"):
        build_episode(export, seq, sensor_config(sensor_export, tmp_path))
