"""Convert a Viam sequence export into a LeRobot v3 dataset.

Mapping (Viam capture -> LeRobot feature):
- camera ``GetImages`` frames        -> ``observation.images.<camera>``, one
  feature per configured camera; the first camera defines the frame clock
- ``action_space="joints"`` (default):
  arm ``JointPositions`` (N joints)  -> ``observation.state``;
  ``JointPositions`` at the next tick -> ``action`` (next-state-as-action)
- ``action_space="joints"`` with ``action_arm``: that arm's ``JointPositions``
  at the same tick -> ``action``; no tick is consumed
- ``action_space="delta-ee"``:
  arm ``EndPosition`` as ``[x, y, z]`` plus the first two rotation-matrix rows
  (9 dims) -> ``observation.state``; body-frame delta to the next tick's pose,
  translation plus axis-angle (6 dims) -> ``action``
- ``action_space="ee"``:
  absolute arm ``EndPosition`` pose (9 dims) plus, with a gripper, its
  ``docommand_output.<gripper_key>`` (1 dim) -> ``observation.state``; the next
  tick's state -> ``action``. Frames whose next tick was dropped are skipped,
  because a deployed chunk plays one action per tick on a fixed step.
  With several arms the row is every arm's pose, then every gripper's value.

With ``sensor`` set, state and action come from one sensor's ``Readings`` instead of an arm, one frame per
decision (see ``decision_frames``): ``state_keys`` concatenated -> ``observation.state``, the next decision's
``action_key`` -> ``action``, each named by ``state_names`` / ``action_names``. ``fps`` is then only a label.

In ``joints`` mode several arms are concatenated in order, each followed by its paired gripper's
``docommand_output.<gripper_key>``; ``EpisodeFrames.segments`` records the layout.

Arm readings and the frames of every non-clock camera are matched to each
clock tick by nearest timestamp within ``tolerance_s``; ticks that cannot be
fully matched are dropped. Sequences missing any configured camera entirely
are skipped. In next-state mode (no ``action_arm``) the last tick of each
episode is consumed as the final action target and is not written as a frame.
In ``delta-ee`` mode a frame whose delta
would span one of those dropped ticks is dropped as well, since the delta
across a gap would report several ticks of motion as one frame's worth.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import shutil
import tempfile
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .align import align_streams, median_spacing
from .export_reader import Sequence, SequenceExport, load_export
from .pose import ACTION_NAMES, STATE_NAMES, pose_state, state_delta

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_DATEFMT = "%H:%M:%S"


class EpisodeSkip(Exception):
    """Raised while building an episode when the sequence cannot be converted."""


@dataclass(frozen=True)
class ConversionConfig:
    export_dir: Path
    output_root: Path
    repo_id: str
    task: str | None = None  # fallback for sequences without a task tag
    task_prefixes: tuple[str, ...] = ("cmd:", "task:")
    camera_components: tuple[str, ...] = ("webcam-teleop",)
    arm_components: tuple[str, ...] = ("xarm",)  # concatenated in order into state and action
    action_space: str = "joints"
    action_arm: str | None = None  # arm whose JointPositions at each tick is the action
    grippers: tuple[str, ...] = ()  # DoCommand-captured, one per arm, paired by position
    gripper_key: str = "position"  # numeric field of each gripper's DoCommand response
    fps: int = 10
    tolerance_s: float = 0.05
    min_frames: int = 10
    image_size: int | None = None
    image_pad: bool = False  # pad to image_size x image_size, black on the left and top
    vcodec: str = "auto"  # lerobot codec name; "auto" prefers a hardware encoder
    workers: int | None = None  # writer processes; None picks from the codec and core count
    # A sensor source (decision frames) in place of the arms: Readings keys and the names of their values.
    sensor: str | None = None
    state_keys: tuple[str, ...] = ()
    state_names: tuple[str, ...] = ()
    action_key: str | None = None
    action_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.camera_components:
            raise ValueError("At least one camera component is required")
        if not self.task_prefixes or not all(self.task_prefixes):
            raise ValueError("--task-prefix must be non-empty; an empty prefix matches every tag")
        if self.action_space not in ("joints", "delta-ee", "ee"):
            raise ValueError(
                f"action_space must be 'joints', 'delta-ee' or 'ee', got {self.action_space!r}"
            )
        if self.action_arm is not None and self.action_space != "joints":
            raise ValueError("action_arm requires action_space='joints'")
        if self.image_size is not None and self.image_size < 1:
            raise ValueError(f"image_size must be positive, got {self.image_size}")
        if self.image_pad and self.image_size is None:
            raise ValueError("image_pad needs image_size")
        if self.image_pad and self.image_size % 2:
            # The padded frame is image_size square, and yuv420 video wants even sides.
            raise ValueError(f"image_pad needs an even image_size, got {self.image_size}")
        if self.workers is not None and self.workers < 1:
            raise ValueError(f"workers must be positive, got {self.workers}")
        if self.sensor is not None:
            if not (self.state_keys and self.state_names and self.action_key and self.action_names):
                raise ValueError("a sensor source needs state_keys, state_names, action_key and action_names")
            if self.action_space != "joints":
                raise ValueError("a sensor source takes no action_space (leave it at 'joints')")
            if self.arm_components or self.grippers or self.action_arm is not None:
                raise ValueError("a sensor source replaces the arms: give no arm_components, grippers or action_arm")
            if len(self.camera_components) != 1:
                raise ValueError("decision frames take one camera")
            if self.sensor in self.camera_components:
                raise ValueError(f"sensor and camera names must differ: {self.sensor!r}")
            return
        if self.state_keys or self.state_names or self.action_key or self.action_names:
            raise ValueError("state_keys, state_names, action_key and action_names need a sensor")
        if not self.arm_components:
            raise ValueError("At least one arm component is required")
        if self.grippers and len(self.grippers) != len(self.arm_components):
            raise ValueError(
                f"grippers pair one per arm: got {len(self.grippers)} for {len(self.arm_components)} arms"
            )
        multi = len(self.arm_components) > 1 or bool(self.grippers)
        if multi and self.action_arm is not None:
            raise ValueError("action_arm supports a single arm without grippers")
        if multi and self.action_space == "delta-ee":
            raise ValueError("delta-ee supports a single arm without grippers")
        names = [*self.camera_components, *self.arm_components, *self.grippers]
        if len(set(names)) != len(names):
            raise ValueError(f"camera, arm and gripper names must be distinct: {names}")

    @property
    def clock_camera(self) -> str:
        return self.camera_components[0]


def camera_feature_key(component_name: str) -> str:
    safe = component_name.replace("-", "_").replace(".", "_")
    return f"observation.images.{safe}"


@dataclass
class EpisodeFrames:
    """Fully aligned per-tick data for one episode, ready to be written."""

    sequence: Sequence
    task: str
    images: dict[str, list[Path]]  # camera component -> one path per frame
    states: np.ndarray  # (n_frames, state_dim) float32
    actions: np.ndarray  # (n_frames, action_dim) float32
    # (component, width) per state/action segment, in vector order; empty in delta-ee mode.
    segments: tuple[tuple[str, int], ...] = ()

    @property
    def n_frames(self) -> int:
        return len(self.actions)


@dataclass
class ConversionSummary:
    episodes_written: int = 0
    frames_written: int = 0
    tasks_written: set[str] = field(default_factory=set)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (sequence_id, reason)
    # The dataset's (component, width) layout in joints mode, set by convert(); empty for delta-ee.
    segments: tuple[tuple[str, int], ...] = ()

    def skip(self, sequence_id: str, reason: str) -> None:
        logger.warning("Skipping sequence %s: %s", sequence_id, reason)
        self.skipped.append((sequence_id, reason))

    def merge(self, other: ConversionSummary) -> None:
        self.episodes_written += other.episodes_written
        self.frames_written += other.frames_written
        self.tasks_written |= other.tasks_written
        self.skipped.extend(other.skipped)


# Fraction by which a stream's measured rate may differ from its reference
# (the clock camera vs --fps, other streams vs the clock) before warning.
RATE_MISMATCH_FRACTION = 0.2


def _warn_rate_mismatches(
    sequence_id: str,
    ticks: list[float],
    streams: dict[str, list],
    config: ConversionConfig,
) -> None:
    """Warn when measured capture rates disagree with --fps or each other.

    A clock camera slower/faster than --fps mistimes the dataset timeline and
    the next-state action horizon; a joint or camera stream slower than the
    clock gets duplicated across frames by nearest-timestamp matching (a
    zero-order hold), which for joints turns many actions into "don't move".
    Streams faster than the clock are fine — subsampling to the frame clock
    is standard — so only the slow direction warns.
    """
    clock_dt = median_spacing(ticks)
    if clock_dt is None or clock_dt <= 0:
        return
    expected_dt = 1.0 / config.fps
    if abs(clock_dt - expected_dt) > RATE_MISMATCH_FRACTION * expected_dt:
        logger.warning(
            "Sequence %s: clock camera %r captured at ~%.1f Hz but --fps is %d; "
            "video timing and the next-state action horizon will be wrong "
            "unless --fps matches the capture rate",
            sequence_id,
            config.clock_camera,
            1.0 / clock_dt,
            config.fps,
        )
    for name, stream in streams.items():
        dt = median_spacing([ts for ts, _ in stream])
        if dt is None or dt <= 0:
            continue
        if dt - clock_dt > RATE_MISMATCH_FRACTION * clock_dt:
            logger.warning(
                "Sequence %s: stream %r captured at ~%.1f Hz, slower than the "
                "clock camera at ~%.1f Hz; nearest-timestamp matching will "
                "reuse stale readings across frames or drop ticks",
                sequence_id,
                name,
                1.0 / dt,
                1.0 / clock_dt,
            )


def joint_values(payload: dict) -> list[float]:
    """Extract joint values from an arm JointPositions payload."""
    return [float(v) for v in payload["positions"]["values"]]


def gripper_value(payload: dict, key: str, component: str) -> float:
    """Extract a gripper position from a captured DoCommand payload ({"docommand_output": {...}})."""
    try:
        value = payload["docommand_output"][key]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(value)
        return float(value)
    except (KeyError, TypeError) as exc:
        # A config error (wrong --gripper-key or capture command), not a per-sequence one:
        # raise past convert()'s EpisodeSkip handling so the run fails instead of skipping everything.
        raise ValueError(
            f"gripper {component!r}: no numeric {key!r} in DoCommand output {payload!r}"
        ) from exc


SETTLED_KEY = "settled"  # push-planner's push-state: true once the state after a move is read


def reading_values(reading: dict, keys, component: str) -> list[float] | None:
    """The values under ``keys``, concatenated (a number or a list of numbers each); None if any is null.

    Raises:
        ValueError: if a key is missing or holds anything else (a config error, not skipped).
    """
    out = []
    for key in keys:
        if key not in reading:
            raise ValueError(f"sensor {component!r}: no {key!r} in Readings {sorted(reading)}")
        value = reading[key]
        if value is None:
            return None
        values = value if isinstance(value, list) else [value]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            raise ValueError(f"sensor {component!r}: {key!r} is not numeric: {value!r}")
        out += [float(v) for v in values]
    return out


def decision_frames(readings, frame_times, config: ConversionConfig, sequence_id: str = "") -> list:
    """One frame per decision: [(state, action, frame index)].

    ``readings`` are one sequence's [(timestamp, Readings dict)] in time order, ``frame_times`` its camera
    timestamps, sorted. A run is consecutive settled readings with the same state and action values; a change
    of either starts a new run, so a capture gap that swallowed a move's unsettled readings cannot merge two
    decisions. Each run is one frame: the state from its first reading, the image the last camera frame between
    its first and last readings (the hold after the settle), and the action from the first reading after it
    (the action key is set when the decision is made and kept through the move and the next settle). A run with
    no reading after it (the episode's last state) has no action and is dropped; so is a run with no frame or a
    null action, with a log line. A sequence can end with the next episode's first reading, which carries no
    action: a last reading without the action key is not a decision, so the run before it is the last state.
    """
    keys, out, i = config.state_keys, [], 0
    while i < len(readings):
        t0, r = readings[i]
        if not r.get(SETTLED_KEY):
            i += 1
            continue
        state, action = reading_values(r, keys, config.sensor), r.get(config.action_key)
        j = i + 1
        while (j < len(readings) and readings[j][1].get(SETTLED_KEY)
               and reading_values(readings[j][1], keys, config.sensor) == state
               and readings[j][1].get(config.action_key) == action):
            j += 1
        f = bisect_right(frame_times, readings[j - 1][0]) - 1
        if j == len(readings) - 1 and config.action_key not in readings[j][1]:
            j = len(readings)  # the next episode's first reading: this run is the last state
        nxt = reading_values(readings[j][1], (config.action_key,), config.sensor) if j < len(readings) else None
        if state is None:
            raise EpisodeSkip(f"a settled reading has a null {' or '.join(map(repr, keys))}")
        elif j == len(readings):
            pass  # the last state: nothing was decided from it
        elif f < 0 or frame_times[f] < t0:
            logger.info("Sequence %s: dropped the decision at t=%.3f: no frame in its window", sequence_id, t0)
        elif nxt is None:
            logger.info("Sequence %s: dropped the decision at t=%.3f: null %r", sequence_id, t0, config.action_key)
        else:
            out.append((state, nxt, f))
        i = j
    return out


def _decision_episode(export: SequenceExport, sequence: Sequence, config: ConversionConfig, task: str,
                      camera_rows: list) -> EpisodeFrames:
    rows = export.tabular_rows(sequence.sequence_id, config.sensor, "Readings")
    if not rows:
        raise EpisodeSkip(f"no Readings from {config.sensor!r}")
    readings = [(r.timestamp, r.payload.get("readings", r.payload)) for r in rows]
    frames = decision_frames(readings, [r.timestamp for r in camera_rows], config, sequence.sequence_id)
    if not frames:
        raise EpisodeSkip("no decision frames")
    for what, i in (("state_keys", 0), ("action_key", 1)):
        if len({len(f[i]) for f in frames}) > 1:
            raise EpisodeSkip(f"sensor {config.sensor!r}: {what} values change length within the sequence "
                              f"{sequence.sequence_id}")
    states = np.array([s for s, _, _ in frames], dtype=np.float32)
    actions = np.array([a for _, a, _ in frames], dtype=np.float32)
    for what, arr, names in (("state", states, config.state_names), ("action", actions, config.action_names)):
        if arr.shape[1] != len(names):
            raise ValueError(f"{what} has {arr.shape[1]} values but {len(names)} names: {list(names)}")
    return EpisodeFrames(sequence=sequence, task=task, states=states, actions=actions,
                         images={config.clock_camera: [camera_rows[f].path for _, _, f in frames]})


def joint_names(n_joints: int) -> list[str]:
    return [f"joint_{i}" for i in range(n_joints)]


def sequence_task(
    sequence: Sequence, prefixes: tuple[str, ...], fallback: str | None
) -> str:
    """Return the episode's task: the one tag's value under any of ``prefixes``, else ``fallback``.

    Raises:
        EpisodeSkip: If there is no usable tag and no fallback, or more than
            one tag carries a prefix.
    """
    values = []
    for tag in sequence.tags:
        prefix = next((p for p in prefixes if tag.startswith(p)), None)
        if prefix is not None and tag[len(prefix) :].strip():
            values.append(tag[len(prefix) :].strip())
    named = " or ".join(map(repr, prefixes))
    if len(values) > 1:
        raise EpisodeSkip(f"{len(values)} tags with prefix {named}, expected one")
    if values:
        return values[0]
    if not fallback:
        raise EpisodeSkip(f"no tag with prefix {named} and no --task fallback")
    return fallback


def build_episode(
    export: SequenceExport, sequence: Sequence, config: ConversionConfig
) -> EpisodeFrames:
    """Align one sequence's streams onto the clock camera's ticks.

    Raises:
        EpisodeSkip: If the sequence has no resolvable task, a required
            stream is missing, or too little of the sequence can be aligned.
        ValueError: If a gripper's DoCommand output lacks a numeric gripper_key, or
            action_arm's joint count differs from the arm's (a
            config error, not skipped).
    """
    task = sequence_task(sequence, config.task_prefixes, config.task)
    camera_rows = {
        name: export.binary_rows(sequence.sequence_id, name)
        for name in config.camera_components
    }
    for name, rows in camera_rows.items():
        if not rows:
            raise EpisodeSkip(f"no frames from camera {name!r}")
    if config.sensor is not None:
        return _decision_episode(export, sequence, config, task, camera_rows[config.clock_camera])
    delta_ee = config.action_space == "delta-ee"
    pose_mode = config.action_space in ("delta-ee", "ee")
    # Each tabular stream is keyed by its component name, so rate warnings and skips name it.
    methods = {arm: "EndPosition" if pose_mode else "JointPositions" for arm in config.arm_components}
    methods |= {gripper: "DoCommand" for gripper in config.grippers}
    if config.action_arm is not None:
        methods[config.action_arm] = "JointPositions"

    clock_rows = camera_rows[config.clock_camera]
    ticks = [r.timestamp for r in clock_rows]
    streams: dict[str, list] = {}
    for name, method in methods.items():
        rows = export.tabular_rows(sequence.sequence_id, name, method)
        if not rows:
            raise EpisodeSkip(f"no {method} readings from {name!r}")
        streams[name] = [(r.timestamp, r) for r in rows]
    for name in config.camera_components[1:]:
        streams[name] = [(r.timestamp, r) for r in camera_rows[name]]

    _warn_rate_mismatches(sequence.sequence_id, ticks, streams, config)
    kept, aligned = align_streams(ticks, streams, config.tolerance_s)
    n_dropped = len(ticks) - len(kept)
    if n_dropped:
        logger.info(
            "Sequence %s: dropped %d/%d ticks without a full match within %.0f ms",
            sequence.sequence_id,
            n_dropped,
            len(ticks),
            config.tolerance_s * 1000,
        )
    if len(kept) < 2:
        raise EpisodeSkip("fewer than 2 fully aligned frames")

    segments: list[tuple[str, int]] = []
    if delta_ee:
        try:
            poses = np.stack([pose_state(r.payload) for r in aligned[config.arm_components[0]]])
        except (KeyError, ValueError) as exc:
            raise EpisodeSkip(f"unusable EndPosition reading: {exc}") from exc
        # A delta is only honest between adjacent clock ticks. Where alignment
        # dropped ticks, the delta across the gap would report several ticks of
        # motion as one frame's worth, so the frame that would carry it is
        # dropped rather than mislabelled. joints mode keeps gap-spanning
        # targets (a further-away target is still reachable); ee drops them too,
        # because a deployed ee chunk plays one row per tick.
        frame_idx = [i for i in range(len(kept) - 1) if kept[i + 1] == kept[i] + 1]
        n_spanning = len(kept) - 1 - len(frame_idx)
        if n_spanning:
            logger.info(
                "Sequence %s: dropped %d/%d frames whose delta would span a gap",
                sequence.sequence_id,
                n_spanning,
                len(kept) - 1,
            )
        if not frame_idx:
            raise EpisodeSkip("no two consecutive aligned ticks to form a delta")
        states = poses[frame_idx].astype(np.float32)
        actions = np.stack(
            [state_delta(poses[i], poses[i + 1]) for i in frame_idx]
        ).astype(np.float32)
    elif config.action_space == "ee":
        parts = []
        for arm in config.arm_components:
            try:
                parts.append(np.stack([pose_state(r.payload) for r in aligned[arm]]))
            except (KeyError, ValueError) as exc:
                raise EpisodeSkip(f"unusable EndPosition reading from {arm!r}: {exc}") from exc
            segments.append((arm, 9))
        for gripper in config.grippers:  # every pose, then every grip: vla:controller's ee-pose row
            parts.append(np.array([[gripper_value(r.payload, config.gripper_key, gripper)]
                                   for r in aligned[gripper]]))
            segments.append((gripper, 1))
        rows = np.concatenate(parts, axis=1)
        # Absolute targets, but a deployed chunk plays one row per tick: a target across a dropped tick would
        # be played a tick early, so that frame is dropped (as delta-ee drops its deltas).
        frame_idx = [i for i in range(len(kept) - 1) if kept[i + 1] == kept[i] + 1]
        n_spanning = len(kept) - 1 - len(frame_idx)
        if n_spanning:
            logger.info("Sequence %s: dropped %d/%d frames whose next tick spans a gap",
                        sequence.sequence_id, n_spanning, len(kept) - 1)
        if not frame_idx:
            raise EpisodeSkip("no two consecutive aligned ticks to form an action")
        states = rows[frame_idx].astype(np.float32)
        actions = rows[[i + 1 for i in frame_idx]].astype(np.float32)
    else:
        parts = []
        for i, arm in enumerate(config.arm_components):
            joints = np.array([joint_values(r.payload) for r in aligned[arm]], dtype=np.float32)
            parts.append(joints)
            segments.append((arm, joints.shape[1]))
            if config.grippers:
                gripper = config.grippers[i]
                values = [[gripper_value(r.payload, config.gripper_key, gripper)] for r in aligned[gripper]]
                parts.append(np.array(values, dtype=np.float32))
                segments.append((gripper, 1))
        rows = np.concatenate(parts, axis=1)
        if config.action_arm is None:
            frame_idx = list(range(len(kept) - 1))
            states = rows[:-1]
            actions = rows[1:]  # command for tick t is the measured state at tick t+1
        else:
            # Single arm, no grippers (validated), so rows is that arm's joints.
            leader = np.array(
                [joint_values(r.payload) for r in aligned[config.action_arm]], dtype=np.float32
            )
            if leader.shape[1] != rows.shape[1]:
                # A config error, not a per-sequence one: raise past convert()'s
                # EpisodeSkip handling before any dataset is written.
                raise ValueError(
                    f"action arm {config.action_arm!r} has {leader.shape[1]} joints but "
                    f"arm {config.arm_components[0]!r} has {rows.shape[1]}"
                )
            frame_idx = list(range(len(kept)))
            states = rows
            actions = leader  # the leader's position at tick t is the command at tick t
    images = {config.clock_camera: [clock_rows[kept[i]].path for i in frame_idx]}
    for name in config.camera_components[1:]:
        images[name] = [aligned[name][i].path for i in frame_idx]
    return EpisodeFrames(
        sequence=sequence, task=task, images=images, states=states, actions=actions,
        segments=tuple(segments),
    )


def _downscaled_size(width: int, height: int, longest: int) -> tuple[int, int]:
    """Fit ``longest`` on the longer side, keeping aspect ratio and even sides."""
    scale = min(1.0, longest / max(width, height))

    def even(value: float) -> int:
        # yuv420 video wants even dimensions; round to even, never below 2.
        return max(2, int(round(value / 2)) * 2)

    return even(width * scale), even(height * scale)


def _load_image(path: Path, image_size: int | None = None, pad: bool = False) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB")
        if pad:
            # Fit inside the square, up or down, with the controller's int() sizes (vla image_fit
            # "pad"), so training sees the geometry inference will.
            ratio = max(img.width, img.height) / image_size
            size = (max(1, int(img.width / ratio)), max(1, int(img.height / ratio)))
            img = img.resize(size, Image.Resampling.BICUBIC)
        elif image_size is not None:
            img = img.resize(
                _downscaled_size(img.width, img.height, image_size),
                Image.Resampling.BICUBIC,
            )
        arr = np.asarray(img)
    if not pad:
        return arr
    # One square shape for every camera (GR00T stacks its cameras into one array). Black on the
    # left and top, as lerobot's resize_with_pad and vla's image_fit "pad" place it.
    out = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    h, w = arr.shape[:2]
    out[image_size - h :, image_size - w :] = arr
    return out


def _build_features(
    state_names: list[str],
    action_names: list[str],
    image_shapes: dict[str, tuple[int, int, int]],
) -> dict:
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(state_names),),
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(action_names),),
            "names": action_names,
        },
    }
    for camera, shape in image_shapes.items():
        features[camera_feature_key(camera)] = {
            "dtype": "video",
            "shape": shape,
            "names": ["height", "width", "channels"],
        }
    return features


def _check_encoded_frames(dataset, n_added: int, config: ConversionConfig) -> None:
    """Fail if the encoder wrote fewer frames than were added (backstop for drops)."""
    latest = dataset.meta.latest_episode
    for camera in config.camera_components:
        key = camera_feature_key(camera)
        duration = latest[f"videos/{key}/to_timestamp"][0] - latest[f"videos/{key}/from_timestamp"][0]
        n_encoded = round(duration * config.fps)
        if n_encoded != n_added:
            raise RuntimeError(
                f"{key}: encoded {n_encoded} frames but {n_added} were added; "
                "the video encoder dropped frames, so the dataset is corrupt"
            )


def resolve_workers(workers: int | None, vcodec: str) -> int:
    """Explicit count, else 1 for software codecs and about a third of the cores for hardware ones.

    One SVT-AV1 encoder already threads across every core, so extra workers only
    contend for CPU. A hardware encoder frees the CPU; each worker then needs
    roughly a core for JPEG decoding plus one per camera thread.
    """
    from lerobot.configs.video import HW_VIDEO_CODECS

    if workers is not None:
        return workers
    if vcodec not in HW_VIDEO_CODECS:
        return 1
    # ponytail: calibrated on one 14-core M-series Mac, where the media engine
    # saturates at ~4 workers; --workers N is the knob for other machines.
    return max(1, (os.cpu_count() or 1) // 3)


def _write_episodes(
    episodes: list[EpisodeFrames],
    features: dict,
    image_shapes: dict[str, tuple[int, int, int]],
    config: ConversionConfig,
    vcodec: str,
    root: Path,
    repo_id: str,
    log_level: int | None = None,
) -> ConversionSummary:
    """Write ``episodes`` as one LeRobot dataset at ``root``; runs in a worker when sharded.

    ``vcodec`` must already be resolved (no ``"auto"``) so every shard encodes alike.
    """
    if log_level is not None:  # worker process: configure logging before lerobot is imported
        logging.basicConfig(level=log_level, format=LOG_FORMAT, datefmt=LOG_DATEFMT)
    from lerobot.configs.video import RGBEncoderConfig

    from .streaming import BlockingDataset

    summary = ConversionSummary()
    dataset = BlockingDataset.create(
        repo_id=repo_id,
        fps=config.fps,
        features=features,
        root=root,
        rgb_encoder=RGBEncoderConfig(vcodec=vcodec),
        # Feed frames straight to per-camera encoder threads instead of
        # staging every frame as a PNG and reading it back: ~4x faster.
        streaming_encoding=True,
        encoder_queue_maxsize=64,
    )
    try:
        for idx, episode in enumerate(episodes):
            n_added = 0
            n_bad_images = 0
            for i in range(episode.n_frames):
                frame_images = {}
                for camera in config.camera_components:
                    image = _load_image(episode.images[camera][i], config.image_size, config.image_pad)
                    if image.shape != image_shapes[camera]:
                        break
                    frame_images[camera_feature_key(camera)] = image
                else:
                    dataset.add_frame(
                        {
                            "observation.state": episode.states[i],
                            "action": episode.actions[i],
                            "task": episode.task,
                            **frame_images,
                        }
                    )
                    n_added += 1
                    continue
                n_bad_images += 1
            if n_bad_images:
                logger.warning(
                    "Episode %d (%s): skipped %d frames with unexpected image shape",
                    idx,
                    episode.sequence.sequence_id,
                    n_bad_images,
                )
            if n_added == 0:
                summary.skip(episode.sequence.sequence_id, "all frames rejected")
                continue
            dataset.save_episode()
            _check_encoded_frames(dataset, n_added, config)
            summary.episodes_written += 1
            summary.frames_written += n_added
            summary.tasks_written.add(episode.task)
            logger.info(
                "Saved episode %d/%d (%s): %d frames, tags=%s",
                summary.episodes_written,
                len(episodes),
                episode.sequence.sequence_id,
                n_added,
                list(episode.sequence.tags),
            )
    finally:
        dataset.finalize()
    return summary


def _write_sharded(
    episodes: list[EpisodeFrames],
    features: dict,
    image_shapes: dict[str, tuple[int, int, int]],
    config: ConversionConfig,
    vcodec: str,
    workers: int,
) -> ConversionSummary:
    """Write contiguous chunks of episodes in parallel processes, then merge the shards."""
    from lerobot.datasets.aggregate import aggregate_datasets

    config.output_root.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(
        tempfile.mkdtemp(prefix=f".{config.output_root.name}-shards-", dir=config.output_root.parent)
    )
    bounds = np.linspace(0, len(episodes), workers + 1).astype(int)
    roots = [shard_dir / f"shard-{i}" for i in range(workers)]
    repo_ids = [f"{config.repo_id}-shard-{i}" for i in range(workers)]
    summary = ConversionSummary()
    try:
        log_level = logging.getLogger().getEffectiveLevel()
        # Pool, not ProcessPoolExecutor: leaving the block terminates the other
        # workers, so one shard's failure surfaces at once instead of after the rest finish.
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            pending = [
                pool.apply_async(
                    _write_episodes,
                    (episodes[a:b], features, image_shapes, config, vcodec, root, rid, log_level),
                )
                for a, b, root, rid in zip(bounds, bounds[1:], roots, repo_ids)
            ]
            results = [r.get() for r in pending]
        for r in results:
            summary.merge(r)
        kept = [i for i, r in enumerate(results) if r.episodes_written]
        if kept:
            logger.info("Merging %d shards into %s", len(kept), config.output_root)
            aggregate_datasets(
                [repo_ids[i] for i in kept],
                config.repo_id,
                roots=[roots[i] for i in kept],
                aggr_root=config.output_root,
            )
    finally:
        shutil.rmtree(shard_dir, ignore_errors=True)
    return summary


def convert(config: ConversionConfig) -> ConversionSummary:
    """Run the full conversion and return a summary of what was written."""
    export = load_export(config.export_dir)
    summary = ConversionSummary()

    episodes: list[EpisodeFrames] = []
    layout: tuple | None = None  # (segments, state_dim, action_dim) of the first kept episode
    for sequence in export.sequences:
        try:
            episode = build_episode(export, sequence, config)
        except EpisodeSkip as skip:
            summary.skip(sequence.sequence_id, str(skip))
            continue
        if episode.n_frames < config.min_frames:
            summary.skip(
                sequence.sequence_id,
                f"only {episode.n_frames} frames (min {config.min_frames})",
            )
            continue
        episode_layout = (episode.segments, episode.states.shape[1], episode.actions.shape[1])
        if layout is None:
            layout = episode_layout
        elif episode_layout != layout:
            summary.skip(
                sequence.sequence_id,
                f"state/action layout {episode_layout} != {layout}",
            )
            continue
        episodes.append(episode)

    if not episodes:
        reasons = Counter(reason for _, reason in summary.skipped)
        detail = "; ".join(f"{n}× {reason}" for reason, n in reasons.most_common())
        raise ValueError(f"No convertible episodes found in the export ({detail or 'no sequences'})")
    assert layout is not None
    segments, state_dim, action_dim = layout
    if config.sensor is not None:
        state_names, action_names = list(config.state_names), list(config.action_names)
    elif config.action_space == "delta-ee":
        state_names, action_names = STATE_NAMES, ACTION_NAMES
    elif config.action_space == "ee" and len(config.arm_components) == 1:
        state_names = action_names = [*STATE_NAMES, *(["gripper"] if config.grippers else [])]
    elif config.action_space == "ee":
        state_names = action_names = [
            n
            for name, _ in segments
            for n in (
                [f"{name}.{config.gripper_key}"]
                if name in config.grippers
                else [f"{name}.{s}" for s in STATE_NAMES]
            )
        ]
    elif len(segments) == 1:
        state_names = action_names = joint_names(state_dim)
    else:
        state_names = action_names = [
            f"{name}.{config.gripper_key}" if name in config.grippers else f"{name}.joint_{i}"
            for name, width in segments
            for i in range(width)
        ]
    summary.segments = segments  # set here: merge() of the shard summaries does not carry it

    image_shapes = {
        camera: _load_image(episodes[0].images[camera][0], config.image_size, config.image_pad).shape
        for camera in config.camera_components
    }
    features = _build_features(state_names, action_names, image_shapes)
    # Imported here: see streaming.py for why lerobot must not load before logging is set up.
    from lerobot.configs.video import RGBEncoderConfig

    encoder = RGBEncoderConfig(vcodec=config.vcodec)  # resolves "auto" to a concrete codec
    workers = min(resolve_workers(config.workers, encoder.vcodec), len(episodes))
    logger.info(
        "Converting %d episodes (%d frames total): state dim %d, action dim %d, cameras %s, "
        "codec %s, %d worker(s)",
        len(episodes),
        sum(e.n_frames for e in episodes),
        state_dim,
        action_dim,
        {c: "x".join(map(str, s)) for c, s in image_shapes.items()},
        encoder.vcodec,
        workers,
    )

    if config.output_root.exists():
        # lerobot refuses an existing root only at create time, which for the
        # sharded path would be after every worker has finished encoding.
        raise ValueError(f"Output directory already exists: {config.output_root}")
    if workers == 1:
        written = _write_episodes(
            episodes, features, image_shapes, config, encoder.vcodec, config.output_root, config.repo_id
        )
    else:
        written = _write_sharded(episodes, features, image_shapes, config, encoder.vcodec, workers)
    summary.merge(written)
    if not summary.episodes_written:
        raise ValueError("No episodes were written: every frame was rejected")

    logger.info(
        "Done: %d episodes / %d frames / %d distinct tasks written to %s (%d sequences skipped)",
        summary.episodes_written,
        summary.frames_written,
        len(summary.tasks_written),
        config.output_root,
        len(summary.skipped),
    )
    return summary
