from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import torch

from viam_sequence_to_lerobot.align import median_spacing
from viam_sequence_to_lerobot.convert import (
    ConversionConfig,
    EpisodeSkip,
    _downscaled_size,
    _load_image,
    _warn_rate_mismatches,
    build_episode,
    convert,
    sequence_task,
)
from viam_sequence_to_lerobot.export_reader import Sequence, load_export
from viam_sequence_to_lerobot.pose import ACTION_NAMES, STATE_NAMES, pose_rotation, state_compose

from conftest import (
    BIMANUAL_SEQ,
    BIMANUAL_TICKS,
    LEFT_ARM,
    LEFT_GRIPPER,
    NO_GRIPPER_SEQ,
    RIGHT_ARM,
    RIGHT_GRIPPER,
    WIDE_SEQ,
    arm_values,
    ARM,
    CAMERA,
    EE2_ARMS,
    EE2_GRIPPERS,
    EE_ARM,
    EE_GRIPPER,
    ee2_pose,
    ee_pose,
    GOOD_SEQ,
    DROPPED_JOINT_TICK,
    GOOD_TICKS,
    IMAGE_SIZE,
    N_JOINTS,
    SHORT_SEQ,
    WRIST_CAMERA,
)


def make_config(synthetic_export, tmp_path, **overrides) -> ConversionConfig:
    defaults = dict(
        export_dir=synthetic_export,
        output_root=tmp_path / "lerobot_out",
        repo_id="test/synthetic",
        task="open the box",
        fps=10,
        min_frames=10,
    )
    defaults.update(overrides)
    return ConversionConfig(**defaults)


def test_build_episode_aligns_and_shifts_actions(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path)
    episode = build_episode(export, export.sequences[0], config)

    # 16 ticks, one dropped (no joint reading), last one consumed for the action.
    assert episode.n_frames == GOOD_TICKS - 2
    assert episode.states.shape == (GOOD_TICKS - 2, N_JOINTS)
    assert episode.actions.shape == (GOOD_TICKS - 2, N_JOINTS)
    assert len(episode.images[CAMERA]) == GOOD_TICKS - 2
    # The action at each frame is the next kept state.
    np.testing.assert_allclose(episode.actions[:-1], episode.states[1:])
    # Tick 7 was dropped, so no state carries its joint marker value 7.0.
    assert float(DROPPED_JOINT_TICK) not in episode.states[:, 0]


def test_build_episode_multi_camera(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    config = make_config(
        synthetic_export, tmp_path, camera_components=(CAMERA, WRIST_CAMERA)
    )
    episode = build_episode(export, export.sequences[0], config)

    # One more tick dropped: the wrist camera has no frame at tick 3.
    assert episode.n_frames == GOOD_TICKS - 3
    assert set(episode.images) == {CAMERA, WRIST_CAMERA}
    assert len(episode.images[CAMERA]) == episode.n_frames
    assert len(episode.images[WRIST_CAMERA]) == episode.n_frames
    # Matched clock/wrist frames belong to the same tick (same file stem).
    for clock_path, wrist_path in zip(episode.images[CAMERA], episode.images[WRIST_CAMERA]):
        assert clock_path.stem == wrist_path.stem


def test_build_episode_missing_camera_skips(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    config = make_config(
        synthetic_export, tmp_path, camera_components=(CAMERA, WRIST_CAMERA)
    )
    short = next(s for s in export.sequences if s.sequence_id == SHORT_SEQ)
    with pytest.raises(EpisodeSkip, match=WRIST_CAMERA):
        build_episode(export, short, config)


def test_convert_end_to_end(synthetic_export, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    config = make_config(
        synthetic_export, tmp_path, camera_components=(CAMERA, WRIST_CAMERA)
    )
    summary = convert(config)

    assert summary.episodes_written == 1
    assert summary.frames_written == GOOD_TICKS - 3
    assert [seq_id for seq_id, _ in summary.skipped] == [SHORT_SEQ]

    dataset = LeRobotDataset(repo_id=config.repo_id, root=config.output_root)
    assert dataset.meta.total_episodes == 1
    assert len(dataset) == GOOD_TICKS - 3
    assert dataset.fps == 10
    assert set(dataset.meta.features) >= {
        "observation.state",
        "action",
        "observation.images.webcam_teleop",
        "observation.images.wrist_cam",
    }

    frame = dataset[0]
    assert frame["observation.state"].shape == (N_JOINTS,)
    assert frame["action"].shape == (N_JOINTS,)
    for key in ("observation.images.webcam_teleop", "observation.images.wrist_cam"):
        assert frame[key].shape[-2:] == (IMAGE_SIZE[1], IMAGE_SIZE[0])
    assert frame["task"] == "open the lid"
    assert summary.tasks_written == {"open the lid"}

    # action[t] == state[t+1] survives the round trip.
    torch.testing.assert_close(frame["action"], dataset[1]["observation.state"])


def test_build_episode_delta_ee(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path, action_space="delta-ee")
    episode = build_episode(export, export.sequences[0], config)

    # EndPosition covers every tick, including the one with no joint reading,
    # so only the final tick is consumed (as the last delta target).
    assert episode.n_frames == GOOD_TICKS - 1
    assert episode.states.shape == (GOOD_TICKS - 1, 9)
    assert episode.actions.shape == (GOOD_TICKS - 1, 6)
    # With no gaps every written frame is the next tick, so the compose chain
    # closes frame to frame. That is a property of gapless alignment, not of
    # the schema: see the gap test below for the contract that always holds.
    for t in range(episode.n_frames - 1):
        np.testing.assert_allclose(
            state_compose(
                episode.states[t].astype(np.float64),
                episode.actions[t].astype(np.float64),
            ),
            episode.states[t + 1],
            atol=1e-4,
        )


def test_build_episode_delta_ee_state_is_continuous(synthetic_export, tmp_path):
    # Consecutive states must move no further than the tool actually moved.
    # Guards the schema against a discontinuous rotation encoding, which the
    # compose round trip above cannot see.
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path, action_space="delta-ee")
    episode = build_episode(export, export.sequences[0], config)

    state_jumps = np.linalg.norm(np.diff(episode.states[:, 3:], axis=0), axis=1)
    action_rotations = np.linalg.norm(episode.actions[:-1, 3:], axis=1)
    assert np.all(state_jumps <= 2 * action_rotations + 1e-5)


def test_build_episode_delta_ee_drops_deltas_spanning_a_gap(synthetic_export, tmp_path):
    # The wrist camera has no frame at DROPPED_WRIST_TICK, so alignment leaves a
    # hole and the delta across it would report two ticks of motion as one
    # frame's worth. That frame must be dropped, not mislabelled.
    export = load_export(synthetic_export)
    gapless = build_episode(
        export,
        export.sequences[0],
        make_config(synthetic_export, tmp_path, action_space="delta-ee"),
    )
    gapped = build_episode(
        export,
        export.sequences[0],
        make_config(
            synthetic_export,
            tmp_path,
            action_space="delta-ee",
            camera_components=(CAMERA, WRIST_CAMERA),
        ),
    )

    # One tick is unaligned, so GOOD_TICKS - 1 candidate frames; the frame whose
    # delta would span the hole is dropped too.
    assert gapless.n_frames == GOOD_TICKS - 1
    assert gapped.n_frames == GOOD_TICKS - 3
    assert len(gapped.images[CAMERA]) == gapped.n_frames
    assert len(gapped.images[WRIST_CAMERA]) == gapped.n_frames

    # The contract that holds with or without gaps: every surviving pair is one
    # tick of real motion. The gapless run has no holes, so each of its pairs is
    # correct by construction; requiring the gapped pairs to be a subset says
    # the same thing without re-deriving poses from the export.
    reference = {
        (tuple(s), tuple(a)) for s, a in zip(gapless.states, gapless.actions)
    }
    for state, action in zip(gapped.states, gapped.actions):
        assert (tuple(state), tuple(action)) in reference


def test_build_episode_delta_ee_missing_endposition_skips(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    config = make_config(
        synthetic_export, tmp_path, action_space="delta-ee", arm_components=("no-such-arm",)
    )
    with pytest.raises(EpisodeSkip, match="EndPosition"):
        build_episode(export, export.sequences[0], config)


def test_build_episode_delta_ee_skips_unusable_endposition(synthetic_export, tmp_path):
    # A zero orientation vector must skip the sequence, not write NaN or abort
    # the whole run.
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path, action_space="delta-ee")
    rows = export.tabular_rows(
        export.sequences[0].sequence_id, config.arm_components[0], "EndPosition"
    )
    rows[0].payload["pose"].update(o_x=0.0, o_y=0.0, o_z=0.0)
    with pytest.raises(EpisodeSkip, match="unusable EndPosition"):
        build_episode(export, export.sequences[0], config)


def test_convert_end_to_end_delta_ee(synthetic_export, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    config = make_config(synthetic_export, tmp_path, action_space="delta-ee")
    summary = convert(config)

    assert summary.episodes_written == 1
    assert summary.frames_written == GOOD_TICKS - 1
    assert summary.segments == ()

    dataset = LeRobotDataset(repo_id=config.repo_id, root=config.output_root)
    assert dataset.meta.features["observation.state"]["names"] == STATE_NAMES
    assert dataset.meta.features["action"]["names"] == ACTION_NAMES

    first, second = dataset[0], dataset[1]
    assert first["observation.state"].shape == (9,)
    assert first["action"].shape == (6,)
    composed = state_compose(
        first["observation.state"].numpy().astype(np.float64),
        first["action"].numpy().astype(np.float64),
    )
    np.testing.assert_allclose(composed, second["observation.state"].numpy(), atol=1e-4)


def test_config_rejects_unknown_action_space(synthetic_export, tmp_path):
    with pytest.raises(ValueError, match="action_space"):
        make_config(synthetic_export, tmp_path, action_space="bogus")


def test_convert_fails_without_episodes(synthetic_export, tmp_path):
    config = make_config(synthetic_export, tmp_path, camera_components=("nope",))
    with pytest.raises(ValueError, match="No convertible episodes"):
        convert(config)


def test_config_requires_a_camera(synthetic_export, tmp_path):
    with pytest.raises(ValueError, match="camera"):
        make_config(synthetic_export, tmp_path, camera_components=())


def test_median_spacing():
    assert median_spacing([]) is None
    assert median_spacing([1.0]) is None
    assert median_spacing([0.0, 0.1, 0.2, 0.3]) == pytest.approx(0.1)
    # Robust to one outlier gap (a dropped frame).
    assert median_spacing([0.0, 0.1, 0.2, 0.7, 0.8]) == pytest.approx(0.1)


def test_rate_check_warns_on_fps_mismatch(synthetic_export, tmp_path, caplog):
    config = make_config(synthetic_export, tmp_path, fps=30)
    ticks = [i * 0.1 for i in range(20)]  # 10 Hz clock, --fps 30
    with caplog.at_level("WARNING"):
        _warn_rate_mismatches("seq", ticks, {}, config)
    assert "but --fps is 30" in caplog.text


def test_rate_check_warns_on_slow_stream(synthetic_export, tmp_path, caplog):
    config = make_config(synthetic_export, tmp_path)
    ticks = [i * 0.1 for i in range(20)]  # 10 Hz clock, matching --fps
    joints = [(i * 0.2, object()) for i in range(10)]  # 5 Hz joints
    with caplog.at_level("WARNING"):
        _warn_rate_mismatches("seq", ticks, {"joints": joints}, config)
    assert "'joints'" in caplog.text
    assert "stale readings" in caplog.text


def test_rate_check_silent_on_fast_stream(synthetic_export, tmp_path, caplog):
    config = make_config(synthetic_export, tmp_path)
    ticks = [i * 0.1 for i in range(20)]  # 10 Hz clock
    joints = [(i * 0.02, object()) for i in range(100)]  # 50 Hz joints: benign
    with caplog.at_level("WARNING"):
        _warn_rate_mismatches("seq", ticks, {"joints": joints}, config)
    assert caplog.text == ""


def test_rate_check_silent_when_rates_match(synthetic_export, tmp_path, caplog):
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path)
    with caplog.at_level("WARNING"):
        build_episode(export, export.sequences[0], config)
    assert "Hz" not in caplog.text


def test_image_size_preserves_aspect_ratio(synthetic_export):
    # Policies disagree on how to square an image (EVO1 squashes to 448, SmolVLA
    # letterboxes to 512), so the converter must only scale, never reshape.
    # Asserted on the loader rather than through convert(): a 16x12 video is
    # small enough to stall the encoder, and _load_image is what feeds both the
    # declared feature shape and the frames.
    export = load_export(synthetic_export)
    path = export.binary_rows(GOOD_SEQ, CAMERA)[0].path
    src_w, src_h = IMAGE_SIZE  # fixture cameras are 32x24

    full = _load_image(path)
    assert full.shape == (src_h, src_w, 3)

    scaled = _load_image(path, image_size=16)
    h, w, c = scaled.shape
    assert (w, h, c) == (16, 12, 3), "longest side pinned to 16, aspect ratio kept"
    assert abs(w / h - src_w / src_h) < 1e-6

    # Larger than the source must not upscale.
    assert _load_image(path, image_size=448).shape == full.shape


def test_image_pad_gives_every_camera_one_square_shape(synthetic_export):
    export = load_export(synthetic_export)
    path = export.binary_rows(GOOD_SEQ, CAMERA)[0].path  # 32x24
    scaled = _load_image(path, image_size=16)  # 16 wide, 12 high
    padded = _load_image(path, image_size=16, pad=True)
    assert padded.shape == (16, 16, 3)
    assert (padded[:4] == 0).all(), "black rows on top"
    assert (padded[4:] == scaled).all(), "the scaled frame sits at the bottom right"


def test_image_pad_needs_image_size(synthetic_export, tmp_path):
    with pytest.raises(ValueError, match="image_pad needs image_size"):
        make_config(synthetic_export, tmp_path, image_pad=True)


def test_downscaled_size_keeps_even_sides_and_never_upscales():
    assert _downscaled_size(1080, 1920, 448) == (252, 448)
    assert _downscaled_size(1280, 720, 448) == (448, 252)
    # An odd result is nudged to even for yuv420, and small inputs are untouched.
    assert all(v % 2 == 0 for v in _downscaled_size(1001, 333, 100))
    assert _downscaled_size(32, 24, 448) == (32, 24)


def test_image_size_rejects_non_positive(synthetic_export, tmp_path):
    with pytest.raises(ValueError, match="image_size must be positive"):
        make_config(synthetic_export, tmp_path, image_size=0)


def _seq(*tags: str) -> Sequence:
    return Sequence(sequence_id="seq", tags=tags, start_at=0.0, end_at=1.0)


def test_sequence_task_strips_prefix():
    assert sequence_task(_seq("session:x", "cmd:open the lid"), ("cmd:",), None) == "open the lid"


def test_sequence_task_trims_whitespace():
    assert sequence_task(_seq("cmd:  open the lid "), ("cmd:",), None) == "open the lid"


def test_sequence_task_falls_back_when_no_tag():
    assert sequence_task(_seq("session:x"), ("cmd:",), "open the box") == "open the box"


@pytest.mark.parametrize("fallback", [None, ""])
def test_sequence_task_skips_when_no_tag_and_no_fallback(fallback):
    with pytest.raises(EpisodeSkip, match="no tag with prefix 'cmd:' and no --task fallback"):
        sequence_task(_seq("session:x"), ("cmd:",), fallback)


def test_sequence_task_prefix_only_tag_counts_as_absent():
    assert sequence_task(_seq("cmd:", "cmd:   "), ("cmd:",), "fallback") == "fallback"


def test_sequence_task_skips_on_multiple_tags():
    with pytest.raises(EpisodeSkip, match="2 tags with prefix 'cmd:', expected one"):
        sequence_task(_seq("cmd:a", "cmd:b"), ("cmd:",), "fallback")


def test_sequence_task_honors_custom_prefix():
    seq = _seq("cmd:ignored", "task:open the lid")
    assert sequence_task(seq, ("task:",), None) == "open the lid"


def test_config_rejects_empty_task_prefix(synthetic_export, tmp_path):
    with pytest.raises(ValueError, match="--task-prefix"):
        make_config(synthetic_export, tmp_path, task_prefixes=("",))


def test_sequence_task_accepts_either_default_prefix():
    prefixes = ("cmd:", "task:")
    assert sequence_task(_seq("cmd:open the lid"), prefixes, None) == "open the lid"
    assert sequence_task(_seq("task:open the lid"), prefixes, None) == "open the lid"


def test_sequence_task_skips_on_cmd_and_task_tags_together():
    with pytest.raises(EpisodeSkip, match="2 tags with prefix 'cmd:' or 'task:'"):
        sequence_task(_seq("cmd:a", "task:b"), ("cmd:", "task:"), None)


def test_sequence_task_ignores_blank_tag_beside_usable_one():
    assert sequence_task(_seq("cmd:", "cmd:open the lid"), ("cmd:",), None) == "open the lid"


def test_build_episode_task_from_tag(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path, task=None)
    episode = build_episode(export, export.sequences[0], config)
    assert episode.task == "open the lid"


def test_build_episode_task_falls_back_to_config(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path, task="open the box")
    short = next(s for s in export.sequences if s.sequence_id == SHORT_SEQ)
    assert build_episode(export, short, config).task == "open the box"


def test_build_episode_skips_without_task(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path, task=None)
    short = next(s for s in export.sequences if s.sequence_id == SHORT_SEQ)
    with pytest.raises(EpisodeSkip, match="no tag with prefix 'cmd:'"):
        build_episode(export, short, config)


def test_build_episode_reports_missing_task_before_missing_streams(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    config = make_config(
        synthetic_export, tmp_path, task=None, arm_components=("nope-arm",), camera_components=("nope",)
    )
    short = next(s for s in export.sequences if s.sequence_id == SHORT_SEQ)
    with pytest.raises(EpisodeSkip, match="no tag with prefix"):
        build_episode(export, short, config)


def test_convert_streams_frames_to_the_encoder(synthetic_export, tmp_path, monkeypatch):
    """Frames go straight to the video encoder; no PNG staging round trip."""
    import lerobot.datasets.dataset_writer as writer

    def no_staging(*args, **kwargs):
        raise AssertionError("frame was staged as an image file")

    monkeypatch.setattr(writer, "write_image", no_staging)
    config = make_config(synthetic_export, tmp_path, camera_components=(CAMERA, WRIST_CAMERA))
    summary = convert(config)
    assert summary.frames_written == GOOD_TICKS - 3


def test_convert_fails_loudly_when_encoder_drops_a_frame(synthetic_export, tmp_path, monkeypatch):
    from lerobot.datasets.video_utils import StreamingVideoEncoder

    real_feed = StreamingVideoEncoder.feed_frame
    dropped = []

    def lossy_feed(self, video_key, image):
        if video_key.endswith("wrist_cam") and not dropped:
            dropped.append(video_key)  # the encoder queue was full: frame silently lost
            return
        real_feed(self, video_key, image)

    monkeypatch.setattr(StreamingVideoEncoder, "feed_frame", lossy_feed)
    config = make_config(synthetic_export, tmp_path, camera_components=(CAMERA, WRIST_CAMERA))
    with pytest.raises(RuntimeError, match="wrist_cam"):
        convert(config)
    assert dropped


def test_blocking_encoder_waits_instead_of_dropping(tmp_path, monkeypatch):
    """A slow encoder with a one-frame queue must still receive every frame."""
    import time

    import lerobot.datasets.compute_stats as compute_stats
    from lerobot.datasets.video_utils import get_video_duration_in_s

    from viam_sequence_to_lerobot.streaming import BlockingStreamingEncoder

    # Called once per frame in the encoder thread; 250 ms is well past the
    # 100 ms after which lerobot's stock encoder gives up and drops the frame.
    slow = compute_stats.auto_downsample_height_width
    monkeypatch.setattr(
        compute_stats, "auto_downsample_height_width", lambda img: (time.sleep(0.25), slow(img))[1]
    )
    encoder = BlockingStreamingEncoder(fps=10, queue_maxsize=1)
    key = "observation.images.cam"
    encoder.start_episode([key], tmp_path)
    for i in range(6):
        encoder.feed_frame(key, np.full((24, 32, 3), i * 40, dtype=np.uint8))
    path, _ = encoder.finish_episode()[key]
    assert round(get_video_duration_in_s(path) * 10) == 6


def test_convert_passes_vcodec_through(synthetic_export, tmp_path):
    import json

    config = make_config(synthetic_export, tmp_path, vcodec="libsvtav1")
    convert(config)
    info = json.loads((config.output_root / "meta" / "info.json").read_text())
    assert info["features"]["observation.images.webcam_teleop"]["info"]["video.codec"] == "av1"


def test_resolve_workers_auto_and_explicit():
    from viam_sequence_to_lerobot.convert import resolve_workers

    assert resolve_workers(None, "libsvtav1") == 1
    assert resolve_workers(None, "h264_videotoolbox") >= 1
    assert resolve_workers(3, "libsvtav1") == 3


def test_config_rejects_non_positive_workers(synthetic_export, tmp_path):
    with pytest.raises(ValueError, match="workers"):
        make_config(synthetic_export, tmp_path, workers=0)


def _with_cloned_good_sequence(export, monkeypatch, task):
    """Add a copy of the good sequence under a new id so the export has 2 episodes."""
    from dataclasses import replace

    import viam_sequence_to_lerobot.convert as convert_module

    good = export.sequences[0]
    clone = replace(good, sequence_id="33333333-3333-3333-3333-333333333333", tags=(f"cmd:{task}",))
    export.sequences.append(clone)
    for table in (export.tabular_by_sequence, export.binary_by_sequence):
        table[clone.sequence_id] = [replace(r, sequence_id=clone.sequence_id) for r in table[GOOD_SEQ]]
    monkeypatch.setattr(convert_module, "load_export", lambda _dir: export)


def test_convert_with_workers_writes_one_ordered_dataset(synthetic_export, tmp_path, monkeypatch):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    _with_cloned_good_sequence(load_export(synthetic_export), monkeypatch, "close the lid")
    config = make_config(
        synthetic_export, tmp_path, camera_components=(CAMERA, WRIST_CAMERA), workers=2, vcodec="libsvtav1"
    )
    summary = convert(config)

    n = GOOD_TICKS - 3
    assert summary.episodes_written == 2
    assert summary.frames_written == 2 * n
    assert summary.tasks_written == {"open the lid", "close the lid"}
    dataset = LeRobotDataset(repo_id=config.repo_id, root=config.output_root)
    assert dataset.meta.total_episodes == 2
    assert len(dataset) == 2 * n
    assert dataset[0]["task"] == "open the lid"
    assert dataset[n]["task"] == "close the lid"
    assert dataset[n]["observation.images.wrist_cam"].shape[-2:] == (IMAGE_SIZE[1], IMAGE_SIZE[0])
    assert not list(config.output_root.parent.glob(".*shard*")), "shard dirs must be cleaned up"


def test_convert_refuses_existing_output_root(synthetic_export, tmp_path):
    """Checked before any encoding: lerobot refuses the directory only at create time,
    which in the sharded path is after every worker has finished."""
    config = make_config(synthetic_export, tmp_path)
    config.output_root.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        convert(config)


LEADER = "leader-arm"
LEADER_OFFSET = 100.0


def _add_leader(export_dir, n_joints=N_JOINTS, drop_tick=None):
    """Duplicate the follower's JointPositions rows as a leader arm, offset by LEADER_OFFSET."""
    path = export_dir / "tabular_data.parquet"
    table = pq.read_table(path)
    mask = pc.and_(
        pc.equal(table["component_name"], ARM), pc.equal(table["method_name"], "JointPositions")
    )
    leader = table.filter(mask)
    if drop_tick is not None:  # payload values encode the tick, so match on the first joint
        keep = [
            round(json.loads(p)["positions"]["values"][0]) != drop_tick
            for p in leader["payload"].to_pylist()
        ]
        leader = leader.filter(pa.array(keep))
    payloads = [
        json.dumps(
            {
                "positions": {
                    "values": [v + LEADER_OFFSET for v in json.loads(p)["positions"]["values"]]
                    + [0.0] * (n_joints - N_JOINTS)
                }
            }
        )
        for p in leader["payload"].to_pylist()
    ]
    names = leader.schema.names
    leader = leader.set_column(
        names.index("component_name"), "component_name", pa.array([LEADER] * len(leader))
    )
    leader = leader.set_column(names.index("payload"), "payload", pa.array(payloads))
    pq.write_table(pa.concat_tables([table, leader]), path)


def test_build_episode_action_arm_uses_leader_readings(synthetic_export, tmp_path):
    _add_leader(synthetic_export)
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path, action_arm=LEADER)
    episode = build_episode(export, export.sequences[0], config)

    # Tick 7 has no follower (or leader) reading; no tick is consumed for a next-state action.
    assert episode.n_frames == GOOD_TICKS - 1
    np.testing.assert_allclose(episode.actions, episode.states + LEADER_OFFSET)


def test_build_episode_action_arm_leader_gap_drops_frame(synthetic_export, tmp_path):
    _add_leader(synthetic_export, drop_tick=4)
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path, action_arm=LEADER)
    episode = build_episode(export, export.sequences[0], config)

    assert episode.n_frames == GOOD_TICKS - 2
    np.testing.assert_allclose(episode.actions, episode.states + LEADER_OFFSET)


def test_build_episode_action_arm_joint_mismatch_raises(synthetic_export, tmp_path):
    _add_leader(synthetic_export, n_joints=N_JOINTS + 1)
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path, action_arm=LEADER)
    with pytest.raises(ValueError, match=f"has {N_JOINTS + 1} joints"):
        build_episode(export, export.sequences[0], config)


def test_convert_action_arm_joint_mismatch_fails_before_writing(synthetic_export, tmp_path):
    _add_leader(synthetic_export, n_joints=N_JOINTS + 1)
    config = make_config(synthetic_export, tmp_path, action_arm=LEADER)
    with pytest.raises(ValueError, match="joints"):
        convert(config)
    assert not config.output_root.exists()


def test_build_episode_missing_action_arm_skips(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    config = make_config(synthetic_export, tmp_path, action_arm="nope")
    with pytest.raises(EpisodeSkip, match="from 'nope'"):
        build_episode(export, export.sequences[0], config)


def test_config_action_arm_requires_joints(synthetic_export, tmp_path):
    with pytest.raises(ValueError, match="action_arm"):
        make_config(synthetic_export, tmp_path, action_arm=LEADER, action_space="delta-ee")


def test_convert_failure_counts_skip_reasons(synthetic_export, tmp_path):
    config = make_config(synthetic_export, tmp_path, camera_components=("nope",))
    with pytest.raises(ValueError, match=r"2× no frames from camera 'nope'"):
        convert(config)


@pytest.mark.parametrize(
    "overrides, msg",
    [
        ({"arm_components": ()}, "At least one arm"),
        ({"arm_components": ("a", "b"), "grippers": ("g",)}, "one per arm"),
        ({"arm_components": ("a", "b"), "action_arm": "leader"}, "action_arm supports a single arm"),
        ({"grippers": ("g",), "action_arm": "leader"}, "action_arm supports a single arm"),
        ({"arm_components": ("a", "b"), "action_space": "delta-ee"}, "delta-ee supports a single arm"),
        ({"grippers": ("g",), "action_space": "delta-ee"}, "delta-ee supports a single arm"),
        ({"arm_components": ("a", "b"), "grippers": ("g", "a")}, "must be distinct"),
        ({"camera_components": ("xarm",)}, "must be distinct"),
    ],
)
def test_config_rejects_bad_arm_layouts(synthetic_export, tmp_path, overrides, msg):
    with pytest.raises(ValueError, match=msg):
        make_config(synthetic_export, tmp_path, **overrides)


def test_config_defaults_to_one_arm_without_grippers(synthetic_export, tmp_path):
    config = make_config(synthetic_export, tmp_path)
    assert (config.arm_components, config.grippers, config.gripper_key) == (("xarm",), (), "position")


BIMANUAL_SEGMENTS = ((LEFT_ARM, N_JOINTS), (LEFT_GRIPPER, 1), (RIGHT_ARM, N_JOINTS), (RIGHT_GRIPPER, 1))


def bimanual_config(bimanual_export, tmp_path, **overrides) -> ConversionConfig:
    defaults = dict(
        export_dir=bimanual_export,
        camera_components=(CAMERA,),
        arm_components=(LEFT_ARM, RIGHT_ARM),
        grippers=(LEFT_GRIPPER, RIGHT_GRIPPER),
        min_frames=5,
    )
    return make_config(bimanual_export, tmp_path, **(defaults | overrides))


def _sequence(export, sequence_id):
    return next(s for s in export.sequences if s.sequence_id == sequence_id)


def test_build_episode_bimanual_layout(bimanual_export, tmp_path):
    export = load_export(bimanual_export)
    episode = build_episode(export, _sequence(export, BIMANUAL_SEQ), bimanual_config(bimanual_export, tmp_path))

    assert episode.segments == BIMANUAL_SEGMENTS
    # Next-state actions: the last tick is an action target only.
    assert episode.n_frames == BIMANUAL_TICKS - 1
    assert episode.states.shape == episode.actions.shape == (BIMANUAL_TICKS - 1, 2 * (N_JOINTS + 1))
    t = 2
    expected = [*arm_values(t, 0.0), 10.0 * t, *arm_values(t, 100.0), 500.0 + t]
    np.testing.assert_allclose(episode.states[t], expected, rtol=1e-6)
    np.testing.assert_allclose(episode.actions[:-1], episode.states[1:])
    assert episode.actions[-1, N_JOINTS] == 10.0 * (BIMANUAL_TICKS - 1)


def test_build_episode_one_arm_with_gripper(bimanual_export, tmp_path):
    export = load_export(bimanual_export)
    config = bimanual_config(bimanual_export, tmp_path, arm_components=(LEFT_ARM,), grippers=(LEFT_GRIPPER,))
    episode = build_episode(export, _sequence(export, BIMANUAL_SEQ), config)
    assert episode.segments == ((LEFT_ARM, N_JOINTS), (LEFT_GRIPPER, 1))
    assert episode.states.shape[1] == N_JOINTS + 1


def test_build_episode_missing_gripper_skips(bimanual_export, tmp_path):
    export = load_export(bimanual_export)
    with pytest.raises(EpisodeSkip, match=RIGHT_GRIPPER):
        build_episode(export, _sequence(export, NO_GRIPPER_SEQ), bimanual_config(bimanual_export, tmp_path))


def test_build_episode_gripper_without_key_fails(bimanual_export, tmp_path):
    export = load_export(bimanual_export)
    config = bimanual_config(bimanual_export, tmp_path, gripper_key="width")
    with pytest.raises(ValueError, match=f"{LEFT_GRIPPER!r}.*no numeric 'width'"):
        build_episode(export, _sequence(export, BIMANUAL_SEQ), config)


def test_build_episode_single_arm_segments(synthetic_export, tmp_path):
    export = load_export(synthetic_export)
    episode = build_episode(export, export.sequences[0], make_config(synthetic_export, tmp_path))
    assert episode.segments == ((ARM, N_JOINTS),)


def test_build_episode_boolean_gripper_value_fails(bimanual_export, tmp_path):
    export = load_export(bimanual_export)
    config = bimanual_config(bimanual_export, tmp_path, gripper_key="is_moving")
    with pytest.raises(ValueError, match="no numeric 'is_moving'"):
        build_episode(export, _sequence(export, BIMANUAL_SEQ), config)


def test_convert_bimanual_names_layout_and_skips(bimanual_export, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    config = bimanual_config(bimanual_export, tmp_path)
    summary = convert(config)

    assert summary.segments == BIMANUAL_SEGMENTS
    skipped = dict(summary.skipped)
    assert set(skipped) == {NO_GRIPPER_SEQ, WIDE_SEQ}
    assert "layout" in skipped[WIDE_SEQ]
    names = LeRobotDataset(repo_id=config.repo_id, root=config.output_root).meta.features[
        "observation.state"
    ]["names"]
    assert names == [
        *(f"{LEFT_ARM}.joint_{i}" for i in range(N_JOINTS)), f"{LEFT_GRIPPER}.position",
        *(f"{RIGHT_ARM}.joint_{i}" for i in range(N_JOINTS)), f"{RIGHT_GRIPPER}.position",
    ]


def test_convert_single_arm_keeps_plain_joint_names(synthetic_export, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    config = make_config(synthetic_export, tmp_path)
    summary = convert(config)
    assert summary.segments == ((ARM, N_JOINTS),)
    features = LeRobotDataset(repo_id=config.repo_id, root=config.output_root).meta.features
    assert features["observation.state"]["names"] == [f"joint_{i}" for i in range(N_JOINTS)]


def ee_config(ee_export, tmp_path, **overrides):
    defaults = dict(export_dir=ee_export, output_root=tmp_path / "ee_out", repo_id="test/ee",
                    camera_components=(CAMERA,), arm_components=(EE_ARM,), grippers=(EE_GRIPPER,),
                    action_space="ee", fps=10, min_frames=2)
    defaults.update(overrides)
    return ConversionConfig(**defaults)


def test_build_episode_ee_layout_and_next_state_actions(ee_export, tmp_path):
    export = load_export(ee_export)
    episode = build_episode(export, export.sequences[0], ee_config(ee_export, tmp_path))
    # 12 ticks: tick 5 dropped (no pose); tick 4's next tick is 6 (a gap), so frame 4 is dropped; tick 11 is
    # only an action target.
    kept_ticks = [0, 1, 2, 3, 6, 7, 8, 9, 10]
    assert episode.states.shape == episode.actions.shape == (len(kept_ticks), 10)
    assert episode.segments == ((EE_ARM, 9), (EE_GRIPPER, 1))
    for row, tick in enumerate(kept_ticks):
        pose = ee_pose(tick)
        np.testing.assert_allclose(episode.states[row, :3], [pose["x"], pose["y"], pose["z"]], rtol=1e-6)
        rows = pose_rotation(pose).as_matrix()[:2, :].reshape(6)
        np.testing.assert_allclose(episode.states[row, 3:9], rows, atol=1e-6)
        assert episode.states[row, 9] == 10.0 * tick  # gripper passed through unscaled
        nxt = ee_pose(tick + 1)
        np.testing.assert_allclose(episode.actions[row, :3], [nxt["x"], nxt["y"], nxt["z"]], rtol=1e-6)
        np.testing.assert_allclose(episode.actions[row, 3:9], pose_rotation(nxt).as_matrix()[:2, :].reshape(6), atol=1e-6)
        assert episode.actions[row, 9] == 10.0 * (tick + 1)


def test_config_ee_rejects_action_arm(ee_export, tmp_path):
    with pytest.raises(ValueError, match="action_arm"):
        ee_config(ee_export, tmp_path, grippers=(), action_arm="leader")


def test_build_episode_ee_without_gripper_is_nine_wide(ee_export, tmp_path):
    export = load_export(ee_export)
    episode = build_episode(export, export.sequences[0], ee_config(ee_export, tmp_path, grippers=()))
    assert episode.states.shape[1] == 9 and episode.segments == ((EE_ARM, 9),)


def test_convert_end_to_end_ee(ee_export, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    config = ee_config(ee_export, tmp_path)
    summary = convert(config)
    assert summary.episodes_written == 1 and summary.frames_written == 9
    dataset = LeRobotDataset(repo_id=config.repo_id, root=config.output_root)
    names = [*STATE_NAMES, "gripper"]
    assert dataset.meta.features["observation.state"]["names"] == names
    assert dataset.meta.features["action"]["names"] == names
    assert dataset[0]["observation.state"].shape == (10,) and dataset[0]["action"].shape == (10,)


def ee2_config(ee2_export, tmp_path, **overrides):
    defaults = dict(export_dir=ee2_export, output_root=tmp_path / "ee2_out", repo_id="test/ee2",
                    camera_components=(CAMERA,), arm_components=EE2_ARMS, grippers=EE2_GRIPPERS,
                    action_space="ee", fps=10, min_frames=2)
    defaults.update(overrides)
    return ConversionConfig(**defaults)


def test_build_episode_ee_two_arms_puts_poses_then_grips(ee2_export, tmp_path):
    export = load_export(ee2_export)
    episode = build_episode(export, export.sequences[0], ee2_config(ee2_export, tmp_path))
    # one arm's gap drops tick 5 for both; frame 4 (next tick 6 across the gap) drops too; tick 11 is only a target
    kept_ticks = [0, 1, 2, 3, 6, 7, 8, 9, 10]
    assert episode.states.shape == episode.actions.shape == (len(kept_ticks), 20)
    assert episode.segments == ((EE2_ARMS[0], 9), (EE2_ARMS[1], 9), (EE2_GRIPPERS[0], 1), (EE2_GRIPPERS[1], 1))
    for row, tick in enumerate(kept_ticks):
        for i in range(2):
            pose = ee2_pose(i, tick)
            np.testing.assert_allclose(episode.states[row, 9 * i:9 * i + 3], [pose["x"], pose["y"], pose["z"]], rtol=1e-6)
            rows = pose_rotation(pose).as_matrix()[:2, :].reshape(6)
            np.testing.assert_allclose(episode.states[row, 9 * i + 3:9 * i + 9], rows, atol=1e-6)
            nxt = ee2_pose(i, tick + 1)
            np.testing.assert_allclose(episode.actions[row, 9 * i:9 * i + 3], [nxt["x"], nxt["y"], nxt["z"]], rtol=1e-6)
            np.testing.assert_allclose(episode.actions[row, 9 * i + 3:9 * i + 9],
                                       pose_rotation(nxt).as_matrix()[:2, :].reshape(6), atol=1e-6)
        assert list(episode.states[row, 18:]) == [10.0 * tick, 10.0 * tick + 1]
        assert list(episode.actions[row, 18:]) == [10.0 * (tick + 1), 10.0 * (tick + 1) + 1]


def test_convert_ee_two_arms_names_each_segment(ee2_export, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    config = ee2_config(ee2_export, tmp_path)
    convert(config)
    names = LeRobotDataset(repo_id=config.repo_id, root=config.output_root).meta.features["observation.state"]["names"]
    assert names == [*(f"left-arm.{n}" for n in STATE_NAMES), *(f"right-arm.{n}" for n in STATE_NAMES),
                     "left-gripper.position", "right-gripper.position"]


def test_config_ee_two_arms_needs_a_gripper_per_arm_or_none(ee2_export, tmp_path):
    ee2_config(ee2_export, tmp_path, grippers=())  # poses only: fine
    with pytest.raises(ValueError, match="one per arm"):
        ee2_config(ee2_export, tmp_path, grippers=("left-gripper",))


def test_image_pad_scales_a_small_camera_up_like_the_controller(synthetic_export):
    export = load_export(synthetic_export)
    path = export.binary_rows(GOOD_SEQ, CAMERA)[0].path  # 32x24
    padded = _load_image(path, image_size=64, pad=True)
    assert padded.shape == (64, 64, 3)
    assert (padded[:16] == 0).all(), "64x48 after scaling up, black above"
    assert padded[16:].any()


def test_image_pad_needs_an_even_image_size(synthetic_export, tmp_path):
    with pytest.raises(ValueError, match="even image_size"):
        make_config(synthetic_export, tmp_path, image_size=227, image_pad=True)
