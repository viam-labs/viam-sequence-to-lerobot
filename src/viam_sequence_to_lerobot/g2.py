"""AgiBot G2 simulation capture layout and fixed-rate episode alignment."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .align import match_stream
from .convert import ConversionConfig, EpisodeFrames, EpisodeSkip, joint_values
from .export_reader import Sequence as CaptureSequence, SequenceExport

VIEWS = ("head", "left_wrist", "right_wrist")
STATE_NAMES = [
    *[f"left_arm.joint{i+1}" for i in range(7)], "left_gripper.pos",
    *[f"right_arm.joint{i+1}" for i in range(7)], "right_gripper.pos",
    *[f"body.joint{i+1}" for i in range(5)], *[f"head.joint{i+1}" for i in range(3)],
    "base.vx", "base.wz",
]
POSE_ACTION_NAMES = STATE_NAMES[:-2] + ["base.dx", "base.dy", "base.dyaw"]


def sensors(arms: Sequence[str], grippers: Sequence[str], base_target: str) -> list[tuple[str, str]]:
    """Tabular streams required by both the converter and training preflight."""
    required = [
        *((name, "JointPositions") for name in [*arms, "body", "head"]),
        *((name, "IsHoldingSomething") for name in grippers),
        ("odometry", "LinearVelocity"), ("odometry", "AngularVelocity"),
    ]
    if base_target == "relative_pose":
        required.append(("base", "DoCommand"))
    return required


def _align(export: SequenceExport, sequence: CaptureSequence, config: ConversionConfig):
    """Sample all streams at fps over their common interval, never bridge a gap."""
    sid = sequence.sequence_id
    streams = {}
    for name, method in sensors(config.arm_components, config.grippers, config.base_target):
        streams[name, method] = export.tabular_rows(sid, name, method)
    for name in config.camera_components:
        streams[name, "GetImages"] = [
            r for r in export.binary_rows(sid, name) if r.method_name == "GetImages"
        ]
    for (name, method), rows in streams.items():
        if not rows:
            raise EpisodeSkip(f"no {method} readings from {name!r}")

    # Work in integer microseconds to keep boundary ticks and break ties consistently.
    def offset(row):
        return round((row.timestamp - sequence.start_at) * 1_000_000)

    first = max(offset(rows[0]) for rows in streams.values())
    last = min(offset(rows[-1]) for rows in streams.values())
    start = (first * config.fps + 999_999) // 1_000_000
    end = last * config.fps // 1_000_000
    ticks = np.arange(start, end + 1) * 1_000_000 / config.fps
    if len(ticks) < 2:
        raise EpisodeSkip("too little overlap between G2 streams")
    aligned = {}
    for key, rows in streams.items():
        matched = match_stream(ticks, [(offset(r), r) for r in rows], config.tolerance_s * 1_000_000)
        if None in matched:
            raise EpisodeSkip(f"missing {key} reading within {config.tolerance_s:g} s")
        aligned[key] = matched
    return ticks / 1_000_000, aligned


def _tasks(tags: tuple[str, ...], ticks: np.ndarray, task: str) -> list[str]:
    stages = {}
    for tag in tags:
        if not tag.startswith("stage_ms:"):
            continue
        ms, _, label = tag.removeprefix("stage_ms:").partition(":")
        if not ms.isdigit() or not label.strip() or int(ms) in stages:
            raise EpisodeSkip(f"invalid or duplicate task stage {tag!r}")
        stages[int(ms)] = label.strip()
    labels = [task] * len(ticks)
    for ms, label in sorted(stages.items()):
        start = np.searchsorted(ticks, ms / 1000)
        labels[start:] = [label] * (len(ticks) - start)
    return labels


def build_episode(
    export: SequenceExport, sequence: CaptureSequence, config: ConversionConfig, task: str
) -> EpisodeFrames:
    ticks, aligned = _align(export, sequence, config)

    def payloads(name, method):
        return [row.payload for row in aligned[name, method]]

    def joints(name, width):
        values = [joint_values(p) for p in payloads(name, "JointPositions")]
        if any(len(row) != width for row in values):
            raise EpisodeSkip(f"expected {width} joints from {name!r}")
        return np.deg2rad(values)

    def grip(name):
        readings = [p["meta"] for p in payloads(name, "IsHoldingSomething")]
        return np.clip([m["jaw"] / m["closed"] for m in readings], 0, 1)

    try:
        left, right = config.arm_components
        lg, rg = config.grippers
        forward = [p["linear_velocity"]["y"] for p in payloads("odometry", "LinearVelocity")]
        yaw = [p["angular_velocity"]["z"] for p in payloads("odometry", "AngularVelocity")]
        states = np.column_stack((
            joints(left, 7), grip(lg), joints(right, 7), grip(rg),
            joints("body", 5), joints("head", 3), forward, np.deg2rad(yaw),
        )).astype(np.float32)
        actions = states[1:]
        origins = None
        if config.base_target == "relative_pose":
            # MuJoCo mm, degrees -> forward-X, left-Y metres, CCW radians. The
            # training reader needs the window's first pose to express every
            # future target in that frame, so keep world coordinates here.
            poses = [p["docommand_output"]["pose"] for p in payloads("base", "DoCommand")]
            world = np.array([
                [p["y"] / 1000, -p["x"] / 1000, np.deg2rad(p["theta"])] for p in poses
            ], dtype=np.float32)
            if not np.isfinite(world).all():
                raise EpisodeSkip("non-finite G2 base pose")
            origins = world[:-1]
            actions = np.column_stack((actions[:, :-2], world[1:]))
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise EpisodeSkip(f"unusable G2 reading: {exc}") from exc
    if not np.isfinite(states).all():
        raise EpisodeSkip("non-finite G2 reading")
    images = {
        view: [r.path for r in aligned[name, "GetImages"][:-1]]
        for view, name in zip(VIEWS, config.camera_components, strict=True)
    }
    return EpisodeFrames(
        sequence=sequence, task=task, images=images, states=states[:-1], actions=actions,
        segments=((left, 7), (lg, 1), (right, 7), (rg, 1), ("body", 5), ("head", 3), ("odometry", 2)),
        frame_tasks=_tasks(sequence.tags, ticks[:-1], task), base_origins=origins,
    )
