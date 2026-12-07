"""Single-use native setup probe for a candidate Qflex full-task case.

This does not admit a case: no grasp, detachment, carry or deposit is attempted.
It writes only under a new output directory and never retries automatically.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harvest_rl"))
sys.path.insert(0, str(ROOT / "harvest_rl/harvest_rl/training"))
LOCK = Path("/home/vlakbnn/anikad/harvest_rl_validation_20261022/.harvest_simulation.lock")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight(manifest_path, case_id):
    from qflex_comparison import load_manifest
    manifest = load_manifest(manifest_path)
    matches = [c for c in manifest["cases"] if c["case_id"] == case_id]
    if len(matches) != 1 or matches[0]["admission"]["status"] != "candidate":
        raise ValueError("One unadmitted candidate case required")
    case = matches[0]
    native = case["native"]
    review_path = Path(native["review_path"])
    asset_path = Path(native["asset_manifest_path"])
    source_path = Path(native["tree_path"])
    if (sha(review_path) != case["scene_sha256"]
            or sha(asset_path) != native["asset_manifest_sha256"]
            or sha(source_path) != case["tree_sha256"]):
        raise ValueError("Candidate review, asset or source hash changed")
    review = json.loads(review_path.read_text())
    asset = json.loads(asset_path.read_text())
    if (review["evaluation_target"] != case["target_id"]
            or review["target_order"] != [case["target_id"]]
            or review["initial_case"]["target_id"] != case["target_id"]
            or len(asset["inventory"]) != 40
            or {x["target_id"] for x in asset["inventory"]} != {str(i) for i in range(40)}):
        raise ValueError("Candidate target or full40 inventory changed")
    loaded = Path(asset["source_tree_json"])
    if (sha(loaded) != asset["files"]["source_tree.json"]
            or ("loaded_tree_sha256" in native
                and sha(loaded) != native["loaded_tree_sha256"])):
        raise ValueError("Loaded physical tree bytes changed")
    if "loaded_tree_path" in native and loaded.resolve() != Path(native["loaded_tree_path"]).resolve():
        raise ValueError("Candidate substituted loaded tree path")
    from harvest_rl.training.dense_video_recovery import validate_initial_case
    validate_initial_case(review, asset, review["initial_case"])
    return case, review, asset


def worker(case, review, asset, output):
    from isaaclab.app import AppLauncher
    from harvest_rl.training.dense_acquisition_env import open_dense_episode
    output.mkdir(parents=True, exist_ok=False)
    (output / "REQUEST.json").write_text(json.dumps(dict(case_id=case["case_id"],
        case_sha256=hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest(),
        review_sha256=case["scene_sha256"], reset_seed=case["reset_seed"]), indent=2) + "\n")
    app = handle = None
    try:
        app = AppLauncher(headless=True, device="cpu", enable_cameras=False,
            kit_args=f"--portable-root {output}/kit --/log/file={output}/kit.log").app
        handle = open_dense_episode(review, asset, output, 0,
            case["scene_sha256"], initial_case=review["initial_case"],
            reset_seed=case["reset_seed"], max_task_seconds=30.)
        env = handle.env
        frame, safety = env.read_mounted_telemetry()
        state = env.get_state()
        inventory = env.dense_fruit_inventory()
        evidence = dict(schema="qflex_native_setup_probe_v1", case_id=case["case_id"],
            status="setup_passed_not_admitted", target_id=case["target_id"],
            actual_target_id=str(env.active_target_id), reset_seed=handle.reset_seed,
            worlds=env.num_envs, native_sample=int(env.episode_length_buf[0]),
            inventory_count=len(inventory), target_attached=bool(state["apple_attached"][0]),
            contacts_complete=bool(frame.contacts_complete),
            contacts_calibrated=bool(frame.calibrated_contacts),
            safety_unsafe_collision=bool(safety["unsafe_collision"]),
            safety_fallen=bool(safety["fallen"]),
            native_initialization_path=str(output / "episode0000/initialization.json"),
            native_initialization_sha256=sha(output / "episode0000/initialization.json"),
            task_feasibility_checked=False, admission_status="candidate")
        if (evidence["actual_target_id"] != case["target_id"]
                or evidence["worlds"] != 1 or evidence["native_sample"] != 1
                or evidence["inventory_count"] != 40 or not evidence["target_attached"]
                or not evidence["contacts_complete"] or evidence["safety_unsafe_collision"]
                or evidence["safety_fallen"]):
            raise RuntimeError("Measured native setup differs from requested case")
        (output / "RESULT.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
        return 0
    except BaseException as exc:
        (output / "FAILURE.json").write_text(json.dumps(dict(
            status="setup_failed_no_retry", case_id=case["case_id"],
            error=type(exc).__name__ + ": " + str(exc), traceback=traceback.format_exc(),
            admission_status="candidate"), indent=2) + "\n")
        raise
    finally:
        try:
            if handle is not None:
                handle.close()
        finally:
            if app is not None:
                app.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wall-seconds", type=int, default=300)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.wall_seconds < 60 or args.wall_seconds > 600:
        raise ValueError("Probe wall cap must be 60 to 600 seconds")
    case, review, asset = preflight(args.manifest, args.case_id)
    if not args.execute:
        print(json.dumps(dict(status="offline_preflight_pass", case_id=args.case_id,
            source_tree=case["tree_id"], admission_status="candidate")))
        return 0
    if args.worker:
        return worker(case, review, asset, args.output)
    from harvest_rl.dense_runtime_review import competing_trials
    claim = args.output.with_name(args.output.name + ".claim.json")
    log = args.output.with_name(args.output.name + ".supervisor.log")
    if args.output.exists() or claim.exists() or log.exists():
        raise FileExistsError("Single-use probe output already exists")
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if competing_trials():
            raise RuntimeError("Competing simulator trial; no launch")
        gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
            "--format=csv,noheader,nounits"], text=True)
        if gpu.strip():
            raise RuntimeError("GPU compute process active; no launch")
        with claim.open("x") as stream:
            stream.write(json.dumps(dict(status="claimed", case_id=args.case_id,
                automatic_retry=False, wall_seconds=args.wall_seconds,
                lock_path=str(LOCK))) + "\n")
        command = [sys.executable, "-B", str(Path(__file__).resolve()),
            "--manifest", str(args.manifest), "--case-id", args.case_id,
            "--output", str(args.output), "--wall-seconds", str(args.wall_seconds),
            "--execute", "--worker"]
        started = time.monotonic()
        timed_out = False
        with log.open("x") as stream:
            child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
            try:
                exit_code = child.wait(timeout=args.wall_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                exit_code = child.returncode
        claim.write_text(json.dumps(dict(status="stopped_no_retry" if exit_code or timed_out
            else "setup_complete_not_admitted", case_id=args.case_id,
            exit_code=exit_code, wall_limit=timed_out,
            elapsed_seconds=time.monotonic() - started, automatic_retry=False),
            indent=2) + "\n")
        return 1 if exit_code or timed_out else 0


if __name__ == "__main__":
    raise SystemExit(main())
