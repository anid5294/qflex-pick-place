"""Benchmark an in-place reset against a fresh scene on a recorded Qflex case."""
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

from train_qflex_full_task import verify_native_case
from qflex_comparison import load_manifest
from qflex_reset_variation import load_bank, resolve_inputs

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "verification/native_reward_v2/native_corrected"


def reset_loaded_episode(handle, output, basket_pose, *, review=None, asset=None, reset_seed=None):
    """Reset an existing scene to a screened scenario for the same case."""
    from dataclasses import replace

    from isaacsim.core.utils.stage import get_current_stage
    from harvest_rl.compat import as_torch, asset_call, backend_quat_xyzw, default_root_pose
    from harvest_rl.dense_window_evidence import DurableNativeWindows
    from harvest_rl.mounted_native_telemetry import NativeMountedTelemetryReader

    env = handle.env
    if not env._dense_started or env._dense_in_interval:
        raise RuntimeError("Reset requires a completed physical interval")
    if review is not None:
        if asset is None or reset_seed is None:
            raise ValueError("Changed scenario requires a resolved asset and seed")
        stance = review["robot_stance"]
        root = default_root_pose(env._robot.data)
        root[0, :3] = root.new_tensor(stance["position_m"])
        root[0, 3:] = root.new_tensor(backend_quat_xyzw(stance["orientation_xyzw"]))
        env.cfg.policy_frame_yaw_deg = stance["policy_frame_yaw_deg"]
        env.cfg.dense_initial_joint_positions = dict(review["initial_case"]["joint_positions"])
        env._save_dense_view()
        for row in asset["inventory"]:
            record = env._dense_records[row["target_id"]]
            strength = row["fruit"]["stem_break_force"]
            record["fruit"] = replace(record["fruit"], stem_break_force=strength)
            record["buffers"]["stem_break_force"].fill_(strength)
        env._bind_dense_view(env.active_target_id)
        handle.reset_seed = reset_seed
    handle.native.close()
    handle.windows.close()
    handle.windows = DurableNativeWindows(output / "reset_contacts.jsonl")
    native = NativeMountedTelemetryReader(window_sink=handle.windows,
        allow_robot_branch_contact=handle.native.allow_robot_branch_contact)
    handle.native = env.cfg.mounted_contact_reader = native
    env.cfg.mounted_safety_reader = native.safety
    env._dense_started = env._dense_native_prime_attempted = env.dense_timeout_reached = False
    env._dense_reset_count = 0
    asset_call(env._mounted_body, "write_root_pose_to_sim", root_pose=basket_pose)
    asset_call(env._mounted_body, "write_root_velocity_to_sim",
               root_velocity=basket_pose.new_zeros((1, 6)))
    env.reset(seed=handle.reset_seed)
    native.attach(env, get_current_stage())
    env.prime_native_telemetry()
    frame, safety = env.read_mounted_telemetry()
    if safety["unsafe_collision"] or safety["fallen"] or not frame.contacts_complete:
        raise ValueError("Unsafe or incomplete reused reset")
    if not all(row["attached"] for row in env.dense_fruit_inventory()):
        raise ValueError("Reused reset has detached fruit")


def snapshot(handle):
    """Capture physical reset values outside the active target observation."""
    from dataclasses import asdict
    from harvest_rl.compat import as_torch, canonical_quat

    env = handle.env
    basket = env._mounted_motion(float(env.episode_length_buf[0]) * env.step_dt)
    joints = env._robot.data
    return dict(
        clock=int(env.episode_length_buf[0]),
        root_position=as_torch(joints.root_pos_w).tolist(),
        root_orientation=canonical_quat(as_torch(joints.root_quat_w)).tolist(),
        joints=as_torch(joints.joint_pos).tolist(),
        joint_velocities=as_torch(joints.joint_vel).tolist(),
        basket=asdict(basket),
        fruit={
            row["target_id"]: {
                **{key: value.tolist() for key, value in env.fruit_state(row["target_id"]).items()
                   if key in ("apple_pos", "apple_quat", "apple_lin_vel", "apple_ang_vel",
                              "apple_attached", "stem_tension", "detach_step")},
                "stem_break_force": env._dense_records[row["target_id"]]["buffers"]["stem_break_force"].tolist(),
            }
            for row in env.dense_fruit_inventory()
        },
    )


def compare_reset(left, right, path="reset"):
    import numpy as np
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Different fields at " + path)
        for key in left:
            compare_reset(left[key], right[key], path + "." + key)
    else:
        np.testing.assert_allclose(left, right, atol=1e-4, rtol=1e-4, err_msg=path)


def compare_traces(fresh, reused):
    import numpy as np
    if len(fresh) != len(reused) or not fresh:
        raise ValueError("The trace lengths differ or are empty")
    observation_delta = reward_delta = 0.
    for left, right in zip(fresh, reused):
        for key in ("step", "native_sample", "stage", "verified_stage", "terminal",
                    "stop_reason", "named_placement_success", "physical_failure", "task_deadline"):
            if left[key] != right[key]:
                raise ValueError(f"Step {left['step']} differs on {key}")
        for key in ("observation", "next_observation", "executed_action"):
            a, b = np.asarray(left[key]), np.asarray(right[key])
            np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4, err_msg=key)
            if key != "executed_action":
                observation_delta = max(observation_delta, float(np.max(np.abs(a-b))))
        for name, value in left["reward_terms"].items():
            other = right["reward_terms"][name]
            np.testing.assert_allclose(value, other, atol=1e-5, rtol=0, err_msg=name)
            reward_delta = max(reward_delta, abs(value-other))
    return dict(controls=len(fresh), observation_max_delta=observation_delta,
                reward_term_max_delta=reward_delta)


def read_trace(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def benchmark(output, review, asset, receipt, scenario, reset_seed, recorded):
    import numpy as np
    import torch
    from isaaclab.app import AppLauncher
    from harvest_rl.training.dense_acquisition_env import open_dense_episode
    from harvest_rl.training.qflex_full_task import collect_episode
    from harvest_rl.compat import as_torch

    class RecordedActor:
        config = {"obs_dim": 86}

        def __init__(self):
            self.commands = iter(row["raw_action"] for row in recorded)

        def act(self, observation, *, deterministic):
            return np.asarray(next(self.commands, [[0.] * 14]), dtype=np.float32)

    def replay(handle, filename):
        path = output / filename
        result = collect_episode(handle, RecordedActor(), review, asset, path, deterministic=True,
                                 collection_limit_controls=len(recorded))
        return result, read_trace(path)

    torch.set_num_threads(1)
    app = AppLauncher(headless=True, device="cpu", enable_cameras=False).app
    try:
        started = time.monotonic()
        handle = open_dense_episode(review, asset, output, 0, receipt,
                                   initial_case=review["initial_case"], reset_seed=reset_seed)
        fresh_seconds = time.monotonic() - started
        try:
            # Use the same basket pose measured immediately before the fresh prime.
            before = json.loads((handle.initialization_directory / "before_prime.json").read_text())
            from harvest_rl.compat import backend_quat_xyzw
            basket = before["basket"]
            pose = as_torch(handle.env._mounted_body.data.root_pos_w).new_tensor(
                [basket["position_w_m"] + list(backend_quat_xyzw(basket["orientation_xyzw"]))])
            fresh_reset = snapshot(handle)
            fresh, fresh_trace = replay(handle, "fresh.jsonl")
            detached = sorted(row["target_id"] for row in handle.env.dense_fruit_inventory()
                              if not row["attached"])
            started = time.monotonic()
            reset_loaded_episode(handle, output, pose)
            reused_seconds = time.monotonic() - started
            reused_reset = snapshot(handle)
            (output / "reset_states.json").write_text(json.dumps(
                dict(fresh=fresh_reset, reused=reused_reset), indent=2) + "\n")
            compare_reset(fresh_reset, reused_reset)
            reused, reused_trace = replay(handle, "reused.jsonl")
            parity = compare_traces(fresh_trace, reused_trace)
        finally:
            handle.close()
        report = dict(status="parity_pass", scenario_id=scenario["scenario_id"],
                      fresh_setup_seconds=fresh_seconds, reused_setup_seconds=reused_seconds,
                      setup_speedup=fresh_seconds / reused_seconds, outcomes=[fresh, reused],
                      collision_reset_covered=fresh["physical_failure"] and
                      "collision" in (fresh["stop_reason"] or ""),
                      detached_ids_before_reset=detached, **parity)
        (output / "RESULT.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    except Exception:
        (output / "FAULT.txt").write_text(traceback.format_exc())
        raise
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-for-lock-seconds", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.wait_for_lock_seconds < 0:
        parser.error("--wait-for-lock-seconds must be nonnegative")
    manifest = load_manifest(args.manifest)
    request = json.loads((FIXTURE / "episode0000_request.json").read_text())
    case = next(row for row in manifest["cases"] if row["case_id"] == request["case_id"])
    verify_native_case(case)
    bank = load_bank(manifest)
    scenario = next(row for row in bank["cases"][case["case_id"]]
                    if row["scenario_id"] == request["scenario"]["scenario_id"])
    review, asset, reset_seed = resolve_inputs(case, scenario)
    recorded = read_trace(FIXTURE / "episode0000_qflex.jsonl")
    if not args.execute:
        print(json.dumps(dict(status="preflight_pass", case_id=case["case_id"],
                              scenario_id=scenario["scenario_id"], controls=len(recorded))))
        return
    from harvest_rl.dense_runtime_review import competing_trials
    with ExitStack() as stack:
        lock = stack.enter_context(Path(manifest["runtime_lock_path"]).open("a"))
        deadline = time.monotonic() + args.wait_for_lock_seconds
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("Simulator lock is held") from None
                time.sleep(min(15, remaining))
        gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                       "--format=csv,noheader"], text=True)
        if gpu.strip() or competing_trials():
            raise RuntimeError("Simulator host already in use")
        args.output.mkdir(parents=True)
        benchmark(args.output, review, asset, case["admission"]["receipt_sha256"],
                  scenario, reset_seed, recorded)


if __name__ == "__main__":
    main()
