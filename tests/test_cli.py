from __future__ import annotations

from viam_sequence_to_lerobot.cli import main
from viam_sequence_to_lerobot.convert import ConversionSummary


def run_main(synthetic_export, tmp_path, monkeypatch, *extra_args):
    captured = {}

    def fake_convert(config):
        captured["config"] = config
        return ConversionSummary()

    monkeypatch.setattr("viam_sequence_to_lerobot.cli.convert", fake_convert)
    rc = main(
        [
            str(synthetic_export),
            "--output-root",
            str(tmp_path / "out"),
            *extra_args,
        ]
    )
    assert rc == 0
    return captured["config"]


def test_action_space_defaults_to_joints(synthetic_export, tmp_path, monkeypatch):
    config = run_main(synthetic_export, tmp_path, monkeypatch)
    assert config.action_space == "joints"


def test_action_space_delta_ee(synthetic_export, tmp_path, monkeypatch):
    config = run_main(synthetic_export, tmp_path, monkeypatch, "--action-space", "delta-ee")
    assert config.action_space == "delta-ee"


def test_action_arm(synthetic_export, tmp_path, monkeypatch):
    config = run_main(synthetic_export, tmp_path, monkeypatch, "--action-arm", "leader-arm")
    assert config.action_arm == "leader-arm"


def test_task_is_optional_and_prefix_defaults(synthetic_export, tmp_path, monkeypatch):
    config = run_main(synthetic_export, tmp_path, monkeypatch)
    assert config.task is None
    assert config.task_prefixes == ("cmd:", "task:")


def test_task_and_prefix_flags(synthetic_export, tmp_path, monkeypatch):
    config = run_main(
        synthetic_export, tmp_path, monkeypatch, "--task", "open the box", "--task-prefix", "task:"
    )
    assert config.task == "open the box"
    assert config.task_prefixes == ("task:",)


def test_empty_task_prefix_is_a_clean_error(synthetic_export, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("viam_sequence_to_lerobot.cli.convert", lambda config: ConversionSummary())
    rc = main([str(synthetic_export), "--task-prefix", ""])
    assert rc == 1
    assert "--task-prefix" in caplog.text


def test_vcodec_and_workers_default_to_auto(synthetic_export, tmp_path, monkeypatch):
    config = run_main(synthetic_export, tmp_path, monkeypatch)
    assert config.vcodec == "auto"
    assert config.workers is None


def test_vcodec_and_workers_flags(synthetic_export, tmp_path, monkeypatch):
    config = run_main(synthetic_export, tmp_path, monkeypatch, "--vcodec", "libsvtav1", "--workers", "3")
    assert config.vcodec == "libsvtav1"
    assert config.workers == 3


def test_importing_convert_leaves_root_logging_alone():
    """lerobot installs a root handler on import, which would turn main()'s
    basicConfig into a no-op and silence every INFO line; keep that import lazy."""
    import subprocess
    import sys

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import logging, viam_sequence_to_lerobot.convert; print(len(logging.getLogger().handlers))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "0"


def test_arm_defaults_to_one_arm_without_grippers(synthetic_export, tmp_path, monkeypatch):
    config = run_main(synthetic_export, tmp_path, monkeypatch)
    assert (config.arm_components, config.grippers, config.gripper_key) == (("xarm",), (), "position")


def test_arms_and_grippers(synthetic_export, tmp_path, monkeypatch):
    config = run_main(
        synthetic_export, tmp_path, monkeypatch,
        "--arm", "left-arm", "right-arm", "--grippers", "left-gripper", "right-gripper", "--gripper-key", "width",
    )
    assert config.arm_components == ("left-arm", "right-arm")
    assert config.grippers == ("left-gripper", "right-gripper")
    assert config.gripper_key == "width"


def test_sensor_flags_replace_the_default_arm(synthetic_export, tmp_path, monkeypatch):
    config = run_main(synthetic_export, tmp_path, monkeypatch, "--camera", "top-cam", "--sensor", "push-state",
                      "--state-keys", "pusher", "goal", "--state-names", "pusher_x", "pusher_y", "goal_x", "goal_y",
                      "--action-key", "decision", "--action-names", "mode", "dx", "dy", "--min-frames", "1")
    assert (config.sensor, config.arm_components, config.min_frames) == ("push-state", (), 1)
    assert config.state_keys == ("pusher", "goal") and config.action_key == "decision"
    assert config.state_names == ("pusher_x", "pusher_y", "goal_x", "goal_y") and config.action_names == ("mode", "dx", "dy")
    assert run_main(synthetic_export, tmp_path, monkeypatch).arm_components == ("xarm",)  # unchanged without it
