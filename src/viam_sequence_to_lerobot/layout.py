"""Map timestamped Viam fields to ordered LeRobot vectors on a common clock."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .align import match_stream
from .export_reader import Sequence, SequenceExport


def _lookup(payload, path):
    for key in path.split("."):
        payload = payload[key]
    return payload


@dataclass(frozen=True)
class Field:
    """One scalar or vector from a tabular stream. Names specify its exact width."""

    component: str
    method: str
    path: str
    names: tuple[str, ...]
    scale: float = 1.0
    divide_by: str | None = None
    clip: tuple[float, float] | None = None

    def __post_init__(self):
        if not all(isinstance(s, str) and s for s in (self.component, self.method, self.path)):
            raise ValueError("Each field needs a component, method and payload path")
        if not isinstance(self.names, (list, tuple)) or not self.names or not all(
            isinstance(n, str) and n for n in self.names
        ):
            raise ValueError("Field names must be a nonempty list of channel names")
        if self.divide_by is not None and (not isinstance(self.divide_by, str) or not self.divide_by):
            raise ValueError("divide_by must be a payload path")
        if not isinstance(self.scale, (int, float)) or not math.isfinite(self.scale):
            raise ValueError("scale must be finite")
        if self.clip is not None and (
            not isinstance(self.clip, (list, tuple)) or len(self.clip) != 2
            or not all(map(math.isfinite, self.clip)) or self.clip[0] > self.clip[1]
        ):
            raise ValueError("clip must contain lower and upper bounds in that order")

    def read(self, rows) -> np.ndarray:
        values = np.asarray([_lookup(r.payload, self.path) for r in rows], dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        if values.shape != (len(rows), len(self.names)) or not np.isfinite(values).all():
            raise ValueError(f"expected {len(self.names)} finite values from {self.component}.{self.path}")
        if self.divide_by:
            denom = np.asarray([_lookup(r.payload, self.divide_by) for r in rows], dtype=float)
            if denom.ndim != 1 or not np.isfinite(denom).all() or (denom == 0).any():
                raise ValueError(f"invalid denominator at {self.component}.{self.divide_by}")
            values /= denom[:, None]
        values *= self.scale
        if self.clip is not None:
            np.clip(values, *self.clip, out=values)
        return values


@dataclass(frozen=True)
class Layout:
    """Camera aliases and vectors. Only action uses the next tick."""

    cameras: dict[str, str]  # output view -> GetImages component
    state: tuple[Field, ...]
    action: tuple[Field, ...] | None = None  # default to next state
    extra: dict[str, tuple[Field, ...]] = field(default_factory=dict)
    robot_type: str | None = None

    def __post_init__(self):
        if not isinstance(self.cameras, dict) or not self.cameras or not all(
            isinstance(s, str) and s for pair in self.cameras.items() for s in pair
        ):
            raise ValueError("cameras must map view names to camera components")
        keys = [s.replace("-", "_").replace(".", "_") for s in self.cameras]
        if len(set(keys)) != len(keys):
            raise ValueError("camera aliases must give distinct feature keys")
        if self.robot_type is not None and not isinstance(self.robot_type, str):
            raise ValueError("robot_type must be a string")
        reserved = {"action", "observation.state", "task", "index", "task_index", "episode_index",
                    "frame_index", "timestamp"}
        if any(not k or k in reserved or k.startswith("observation.images.") for k in self.extra):
            raise ValueError("extra features cannot overwrite dataset keys")
        for key, fields in self.vectors.items():
            names = [name for f in fields for name in f.names]
            if not names or len(set(names)) != len(names):
                raise ValueError(f"{key} needs nonempty, distinct channel names")

    @property
    def vectors(self):
        action = self.state if self.action is None else self.action
        return {"observation.state": self.state, "action": action, **self.extra}

    @property
    def streams(self):
        return list(dict.fromkeys((f.component, f.method) for fields in self.vectors.values() for f in fields))

    def names(self, key: str) -> list[str]:
        return [name for f in self.vectors[key] for name in f.names]

    @classmethod
    def load(cls, path: Path) -> Layout:
        """Read the same layout from a JSON object, without loading executable code."""
        def fields(items):
            return tuple(Field(**item) for item in items)

        try:
            data = json.loads(path.read_text())
            data["state"] = fields(data["state"])
            if "action" in data:
                data["action"] = fields(data["action"])
            data["extra"] = {k: fields(v) for k, v in data.get("extra", {}).items()}
            return cls(**data)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid layout in {path}: {exc}") from exc


def sample(export: SequenceExport, sequence: Sequence, layout: Layout, fps: int, tolerance_s: float):
    """Sample the common interval. Reject gaps instead of pairing nonadjacent ticks."""
    sid = sequence.sequence_id
    streams = {k: export.tabular_rows(sid, *k) for k in layout.streams}
    for name in layout.cameras.values():
        streams[name, "GetImages"] = [r for r in export.binary_rows(sid, name) if r.method_name == "GetImages"]
    for (name, method), rows in streams.items():
        if not rows:
            raise ValueError(f"no {method} readings from {name!r}")

    # Integer microseconds keep boundary ticks stable after subtracting epoch timestamps.
    def offset(row):
        return round((row.timestamp - sequence.start_at) * 1_000_000)

    first = max(offset(rows[0]) for rows in streams.values())
    last = min(offset(rows[-1]) for rows in streams.values())
    start = (first * fps + 999_999) // 1_000_000
    end = last * fps // 1_000_000
    ticks = np.arange(start, end + 1) * 1_000_000 / fps
    if len(ticks) < 2:
        raise ValueError("too little overlap between streams")
    aligned = {}
    for key, rows in streams.items():
        matched = match_stream(ticks, [(offset(r), r) for r in rows], tolerance_s * 1_000_000)
        if None in matched:
            raise ValueError(f"missing {key} reading within {tolerance_s:g} s")
        aligned[key] = matched

    images = {view: [r.path for r in aligned[name, "GetImages"][:-1]]
              for view, name in layout.cameras.items()}
    vectors = {}
    for key, fields in layout.vectors.items():
        if key == "action" and layout.action is None:
            vectors[key] = vectors["observation.state"]
            continue
        values = np.column_stack([f.read(aligned[f.component, f.method]) for f in fields]).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite {key}")
        vectors[key] = values
    return ticks[:-1] / 1_000_000, images, vectors


def frame_tasks(tags: tuple[str, ...], ticks: np.ndarray, task: str) -> list[str]:
    stages = {}
    for tag in tags:
        if not tag.startswith("stage_ms:"):
            continue
        ms, _, label = tag.removeprefix("stage_ms:").partition(":")
        if not ms.isdigit() or not label.strip() or int(ms) in stages:
            raise ValueError(f"invalid or duplicate task stage {tag!r}")
        stages[int(ms)] = label.strip()
    labels = [task] * len(ticks)
    for ms, label in sorted(stages.items()):
        start = np.searchsorted(ticks, ms / 1000)
        labels[start:] = [label] * (len(ticks) - start)
    return labels
