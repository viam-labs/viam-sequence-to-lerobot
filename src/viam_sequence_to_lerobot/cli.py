"""Command-line entry point: viam-seq-to-lerobot."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .convert import LOG_DATEFMT, LOG_FORMAT, ConversionConfig, convert

logger = logging.getLogger(__name__)

EPILOG = """\
example:
  viam-seq-to-lerobot ~/Downloads/workshop-2-sequences \\
      --repo-id viam/open-box \\
      --output-root ~/datasets/open-box-lerobot

Each Viam sequence becomes one episode. Its task is the value of its
--task-prefix tag (default cmd: or task:), falling back to --task. The camera stream
provides the frame clock; arm readings are matched to each frame by nearest
timestamp. With --action-space joints (default), observation.state is the
joint angles at each frame and action is the joint angles at the next frame.
With --action-space delta-ee, observation.state is the absolute end-effector
pose as [x,y,z] in mm plus the first two rows of its rotation matrix (9
dims), and action is the body-frame delta to the next frame's pose as
[dx,dy,dz] in mm plus an axis-angle rotation in radians (6 dims). Camera
frames are encoded as MP4 video. The result loads with LeRobotDataset and
trains with lerobot-train as-is.
Several --arm values are concatenated in order; each arm's joints are followed by
its gripper's docommand_output.<--gripper-key>.
"""


def _parse_workers(value: str) -> int | None:
    if value == "auto":
        return None
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer or 'auto', got {value!r}") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="viam-seq-to-lerobot",
        description="Convert a Viam sequence dataset export into a LeRobot v3 dataset "
        "for fine-tuning a VLA policy (SmolVLA, pi0, ACT, ...).",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "export_dir",
        type=Path,
        help="Viam sequence export directory: the folder containing "
        "sequences.parquet, tabular_data.parquet, binary_data.parquet "
        "(directly or in a .zip) and the binary_data/ image files",
    )
    parser.add_argument(
        "--task",
        metavar="TEXT",
        default=None,
        help='fallback natural-language instruction for sequences that have no '
        'cmd:/task: tag (see --task-prefix), e.g. "open the box"; sequences with '
        'neither are skipped',
    )
    parser.add_argument(
        "--task-prefix",
        metavar="TEXT",
        action="append",
        dest="task_prefixes",
        help="tag prefix that supplies each sequence's instruction, with the prefix "
        'stripped: a sequence tagged "cmd:open the box" stores the task '
        '"open the box"; repeat to accept several (default: cmd: and task:)',
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        metavar="DIR",
        default=None,
        help="directory to write the LeRobot dataset to "
        "(default: <export_dir>-lerobot next to the export)",
    )
    parser.add_argument(
        "--repo-id",
        metavar="NAMESPACE/NAME",
        default=None,
        help="dataset name in Hugging Face Hub convention, used when loading "
        "(lerobot-train --dataset.repo_id=...) and as the target repo if the "
        "dataset is ever pushed to the Hub "
        "(default: viam/<export dir name>)",
    )
    parser.add_argument(
        "--camera",
        metavar="COMPONENT",
        action="append",
        dest="cameras",
        default=None,
        help="name of a Viam camera component to include as "
        "observation.images.<name>; repeat the flag for multiple cameras. "
        "The first camera defines the frame clock; sequences missing any "
        "listed camera are skipped (default: webcam-teleop)",
    )
    parser.add_argument(
        "--arm",
        metavar="COMPONENT",
        nargs="+",
        default=None,
        help="Viam arm component(s) whose JointPositions become observation.state and action; "
        "several arms are concatenated in order (default: xarm, or none with --sensor)",
    )
    parser.add_argument(
        "--sensor",
        metavar="COMPONENT",
        default=None,
        help="a sensor whose captured Readings give state and action in place of an arm, one frame per "
        "decision: each run of settled readings is a frame, its action the next decision (needs --state-keys, "
        "--state-names, --action-key, --action-names and one --camera; --fps is then only a label)",
    )
    parser.add_argument("--state-keys", nargs="+", default=[], metavar="KEY",
                        help="Readings keys concatenated into observation.state, e.g. pusher goal")
    parser.add_argument("--state-names", nargs="+", default=[], metavar="NAME",
                        help="one name per state value, e.g. pusher_x pusher_y goal_x goal_y")
    parser.add_argument("--action-key", default=None, metavar="KEY",
                        help="the Readings key holding each decision, e.g. decision")
    parser.add_argument("--action-names", nargs="+", default=[], metavar="NAME",
                        help="one name per action value, e.g. mode dx dy")
    parser.add_argument(
        "--grippers",
        metavar="COMPONENT",
        nargs="+",
        default=[],
        help="gripper components captured with DoCommand, one per --arm in the same order; each "
        "gripper's position follows its arm's joints (joints action space, next-state actions); "
        "also works with --action-space ee (one or more arms)",
    )
    parser.add_argument(
        "--gripper-key",
        default="position",
        help="numeric field of each gripper's captured DoCommand response (default: %(default)s)",
    )
    parser.add_argument(
        "--action-space",
        choices=("joints", "delta-ee", "ee"),
        default="joints",
        help="joints: state/action are JointPositions angles (action = next "
        "frame's joints). delta-ee: state is the absolute EndPosition pose as "
        "[x,y,z] plus two rotation-matrix rows (9 dims) and action is the "
        "body-frame delta as [dx,dy,dz] plus an axis-angle rotation (6 dims); "
        "at inference, compose the delta onto the live EndPosition and call "
        "MoveToPosition. ee: state is the absolute EndPosition pose (9 dims) "
        "per arm, every arm's pose first, then one gripper (1) per arm when "
        "--grippers is set; action is the next frame's state, in the same "
        "layout (default: %(default)s)",
    )
    parser.add_argument(
        "--action-arm",
        metavar="COMPONENT",
        default=None,
        help="arm component (e.g. a teleop leader) whose JointPositions at each frame "
        "becomes the action, instead of the --arm's next-frame joints; must have the "
        "same joint count as --arm; joints action space only",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="capture rate of the export in frames per second; stored in the "
        "dataset metadata and used to time video playback during training "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--tolerance-s",
        type=float,
        metavar="SECONDS",
        default=0.05,
        help="maximum clock offset allowed when matching an arm reading or a "
        "non-clock camera frame to a clock tick; ticks with no match within "
        "this window are dropped (default: %(default)s)",
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        metavar="N",
        default=10,
        help="skip sequences that yield fewer than N usable frames, e.g. "
        "aborted or accidental recordings (default: %(default)s)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        metavar="N",
        default=None,
        help="downscale camera frames so the longest side is N, keeping the "
        "aspect ratio.",
    )
    parser.add_argument(
        "--image-pad",
        action="store_true",
        help="with an even --image-size N, fit every camera inside N x N (scaled up or down) and pad "
        "the rest black on the left and top, as vla image_fit \"pad\" does, "
        "for policies that stack cameras into one array (GR00T).",
    )
    parser.add_argument(
        "--vcodec",
        metavar="CODEC",
        default="auto",
        help="video codec for camera streams: auto uses a hardware encoder when "
        "one is available (VideoToolbox on macOS, NVENC/VAAPI/QSV on Linux) and "
        "libsvtav1 otherwise; or name one of libsvtav1, h264, hevc, libaom-av1 "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--workers",
        metavar="N|auto",
        type=_parse_workers,
        default=None,
        help="episode writer processes. auto (default) uses 1 for software codecs, "
        "which already thread across all cores, and about a third of the cores "
        "for hardware codecs",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="log per-frame alignment decisions and other debug detail",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATEFMT,
    )

    export_dir = args.export_dir.expanduser().resolve()
    output_root = args.output_root or export_dir.with_name(export_dir.name + "-lerobot")
    repo_id = args.repo_id or f"viam/{export_dir.name}"

    try:
        config = ConversionConfig(
            export_dir=export_dir,
            output_root=output_root,
            repo_id=repo_id,
            task=args.task,
            task_prefixes=tuple(args.task_prefixes or ("cmd:", "task:")),
            camera_components=tuple(args.cameras) if args.cameras else ("webcam-teleop",),
            arm_components=tuple(args.arm if args.arm is not None else [] if args.sensor else ["xarm"]),
            grippers=tuple(args.grippers),
            gripper_key=args.gripper_key,
            action_space=args.action_space,
            action_arm=args.action_arm,
            fps=args.fps,
            tolerance_s=args.tolerance_s,
            min_frames=args.min_frames,
            image_size=args.image_size,
            image_pad=args.image_pad,
            vcodec=args.vcodec,
            workers=args.workers,
            sensor=args.sensor,
            state_keys=tuple(args.state_keys),
            state_names=tuple(args.state_names),
            action_key=args.action_key,
            action_names=tuple(args.action_names),
        )
        summary = convert(config)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if summary.skipped:
        logger.info("Skipped sequences:")
        for sequence_id, reason in summary.skipped:
            logger.info("  %s: %s", sequence_id, reason)
    return 0


if __name__ == "__main__":
    sys.exit(main())
