"""Shared cold / actor-warm Qflex full pick-and-place trainer.

Default mode is read-only preflight. Native execution requires an admitted,
hash-bound train/validation/test case manifest. No teacher is launched here.
"""
from __future__ import annotations

import argparse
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


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_config(seed):
    # Replay retains the complete comparison run. Validate this bounded recipe
    # on the task before freezing both study conditions.
    return dict(obs_dim=86, seed=seed, hidden_sizes=(64, 64), flow_steps=4,
                gradient_steps=2, capacity=16384, gamma=.999,
                contract_name="qflex_full_pick_place_86_v1")


def failure_limit_reached(binding, physical_failures):
    """Ordinary simulated task failures can consume the declared run budget."""
    return (binding["failure_policy"] == "stop_after_three_v1"
            and physical_failures >= 3)


def worker_result_present(output):
    """Isaac may exit zero on interruption; require a completed result artifact."""
    path = Path(output) / "RESULT.json"
    if not path.is_file():
        return False
    try:
        result = json.loads(path.read_text())
        return (result["status"] in ("stopped_for_inspection", "user_stopped",
            "bounded_collection_complete", "episode_schedule_exhausted", "wall_time_budget")
            and file_sha256(result["checkpoint"]) == result["checkpoint_sha256"])
    except (ValueError, KeyError, OSError, TypeError):
        return False


def verify_native_case(case):
    cid = case["case_id"]
    native = case.get("native")
    receipt = case["admission"].get("receipt_path")
    if not isinstance(native, dict) or not receipt:
        raise ValueError("Admitted case lacks native source and receipt paths: " + cid)
    for key, digest in (("review_path", case["scene_sha256"]),
                        ("asset_manifest_path", native.get("asset_manifest_sha256")),
                        ("tree_path", case["tree_sha256"])):
        path = native.get(key)
        if not path or not digest or file_sha256(path) != digest:
            raise ValueError("Changed or missing native case source: " + cid + "/" + key)
    asset = json.loads(Path(native["asset_manifest_path"]).read_text())
    loaded_tree = Path(asset["source_tree_json"])
    loaded_hash = native.get("loaded_tree_sha256")
    if (not loaded_hash or file_sha256(loaded_tree) != loaded_hash
            or asset.get("files", {}).get("source_tree.json") != loaded_hash
            or (native.get("loaded_tree_path") is not None
                and Path(native["loaded_tree_path"]).resolve() != loaded_tree.resolve())):
        raise ValueError("Changed or missing loaded physical tree: " + cid)
    if file_sha256(receipt) != case["admission"]["receipt_sha256"]:
        raise ValueError("Changed or missing native admission receipt: " + cid)
    record = json.loads(Path(receipt).read_text())
    if (record.get("status") != "admitted"
            or record.get("admission_policy") != "measured_reset_sampled_reach_v1"
            or record.get("case_id") != cid
            or record.get("tree_sha256") != case["tree_sha256"]
            or record.get("loaded_tree_sha256") != loaded_hash
            or record.get("scene_sha256") != case["scene_sha256"]
            or record.get("target_id") != case["target_id"]
            or record.get("reset_seed") != case["reset_seed"]
            or record.get("native_initialization_passed") is not True
            or record.get("contact_reporting_complete") is not True
            or record.get("sampled_reach_path_clear") is not True
            or record.get("task_success_claim") is not False):
        raise ValueError("Admission receipt does not certify a safe reachable case: " + cid)
    setup_ref, path_ref = record.get("native_setup_evidence"), record.get("reach_path_evidence")
    if not isinstance(setup_ref, dict) or not isinstance(path_ref, dict):
        raise ValueError("Admission receipt lacks source evidence: " + cid)
    for ref in (setup_ref, path_ref):
        if (not ref.get("path") or not ref.get("sha256")
                or file_sha256(ref["path"]) != ref["sha256"]):
            raise ValueError("Changed admission evidence: " + cid)
    setup = json.loads(Path(setup_ref["path"]).read_text())
    route = json.loads(Path(path_ref["path"]).read_text())
    if (setup.get("status") != "setup_passed_not_admitted"
            or setup.get("case_id") != cid
            or setup.get("actual_target_id") != case["target_id"]
            or setup.get("reset_seed") != case["reset_seed"]
            or setup.get("worlds") != 1 or setup.get("inventory_count") != 40
            or setup.get("target_attached") is not True
            or setup.get("contacts_complete") is not True
            or setup.get("safety_unsafe_collision") is not False
            or setup.get("safety_fallen") is not False
            or setup.get("task_feasibility_checked") is not False
            or route.get("status") != "sampled_reach_path_clear"
            or route.get("case_id") != cid
            or route.get("samples", 0) < 9
            or route.get("minimum_modeled_wood_gap_m", 0) <= 0
            or route.get("modeled_path_only") is not True
            or route.get("physical_success_claim") is not False):
        raise ValueError("Admission evidence does not match the bounded case scope: " + cid)


def preflight(manifest_path, *, mode, seed, schedule_seed, episodes,
              transition_budget, update_interval, episode_limit_controls,
              wall_seconds, checkpoint_every, actor_checkpoint=None,
              failure_policy="stop_after_three_v1", learning_starts=32,
              experiment_sha256=None, experiment_profile=None):
    from qflex_comparison import load_manifest, run_binding, canonical_sha256
    from qflex_full_task import OBSERVATION_CONTRACT, REWARD_CONTRACT
    manifest = load_manifest(manifest_path)
    task = dict(observation=OBSERVATION_CONTRACT, reward=REWARD_CONTRACT,
                action_dim=14, controller="qflex_only", success="named_mounted_target_deposit_v1")
    task_sha256 = canonical_sha256(task)
    # Existing admission receipts describe the same physical task and can be reused.
    legacy_task_sha256 = canonical_sha256(dict(task, reward="qflex_full_pick_place_reward_v1"))
    if manifest["task_sha256"] not in (task_sha256, legacy_task_sha256):
        raise ValueError("Task contract changed")
    if mode == "actor_warm_start" and actor_checkpoint is None:
        raise ValueError("Warm run requires an externally produced actor checkpoint")
    if mode == "cold" and actor_checkpoint is not None:
        raise ValueError("Cold run cannot load a teacher checkpoint")
    if actor_checkpoint is not None and not Path(actor_checkpoint).is_file():
        raise ValueError("Missing trusted local actor checkpoint")
    config = frozen_config(seed)
    if type(learning_starts) is not int or learning_starts < 32:
        raise ValueError("Learning requires at least 32 collected transitions")
    if experiment_sha256 is not None and (
            len(experiment_sha256) != 64
            or any(c not in "0123456789abcdef" for c in experiment_sha256)):
        raise ValueError("Invalid experiment configuration hash")
    if experiment_profile not in (None, "pilot", "comparison"):
        raise ValueError("Unknown experiment profile")
    binding = run_binding(manifest, mode=mode, schedule_seed=schedule_seed,
        episode_count=episodes, observation_contract=OBSERVATION_CONTRACT,
        action_dim=14,
        reward_sha256=file_sha256(ROOT / "harvest_rl/harvest_rl/training/qflex_full_task.py"),
        qflex_config_sha256=canonical_sha256(config),
        runner_sha256=file_sha256(__file__), transition_budget=transition_budget,
        update_interval=update_interval, episode_limit_controls=episode_limit_controls,
        wall_seconds=wall_seconds, checkpoint_every=checkpoint_every,
        failure_policy=failure_policy)
    binding.update(task_sha256=task_sha256, reward_contract=REWARD_CONTRACT,
                   learning_starts=learning_starts, experiment_sha256=experiment_sha256,
                   experiment_profile=experiment_profile,
                   native_telemetry_sha256=file_sha256(
                       ROOT / "harvest_rl/harvest_rl/mounted_native_telemetry.py"))
    by_id = {c["case_id"]: c for c in manifest["cases"]}
    for cid in dict.fromkeys(binding["training_case_ids"] + binding["validation_case_ids"] + binding["test_case_ids"]):
        verify_native_case(by_id[cid])
    from qflex_reset_variation import load_bank, choose_training
    bank=load_bank(manifest)
    if bank is not None:
        visits={}
        requests=[]
        for cid in binding["training_case_ids"]:
            visit=visits.get(cid,0)
            requests.append(choose_training(bank,cid,visit,schedule_seed)["scenario_id"])
            visits[cid]=visit+1
        binding["reset_variation_sha256"]=manifest["reset_variation"]["sha256"]
        binding["training_scenario_ids"]=requests
    return manifest, binding, config


def execute(manifest, binding, config, output, *, actor_checkpoint=None):
    started = time.monotonic()
    import numpy as np
    import torch
    from isaaclab.app import AppLauncher
    from harvest_rl.training.acquisition_qflex import AcquisitionQflex
    from harvest_rl.training.dense_acquisition_env import open_dense_episode
    from harvest_rl.training.qflex_full_task import collect_episode
    from harvest_rl.training.qflex_reset_variation import load_bank, resolve_inputs

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "binding.json").write_text(json.dumps(binding, indent=2) + "\n")
    learner = AcquisitionQflex(**config)
    initialization = dict(mode=binding["mode"], actor_checkpoint=None)
    if actor_checkpoint is not None:
        initialization = learner.initialize_actor_from(actor_checkpoint)
    (output / "initialization.json").write_text(json.dumps(initialization, indent=2) + "\n")
    initial_checkpoint = output / "checkpoint_t00000000.pkl"
    learner.save(initial_checkpoint)
    # Compile before Kit startup; this does not collect or update task data.
    learner.act(np.zeros((1, 86), np.float32), deterministic=True)
    torch.set_num_threads(1)
    app = AppLauncher(headless=True, device="cpu", enable_cameras=False,
        kit_args=f"--portable-root {output}/kit --/log/file={output}/kit.log").app
    by_id = {c["case_id"]: c for c in manifest["cases"]}
    bank=load_bank(manifest)
    rows = []
    checkpoints = [dict(transitions=0, updates=0, path=str(initial_checkpoint),
                        sha256=file_sha256(initial_checkpoint))]
    transitions = 0
    failures = 0
    requested_stop = False
    wall_stopped = False
    try:
        for index, cid in enumerate(binding["training_case_ids"]):
            if time.monotonic() - started >= max(1., binding["wall_seconds"] - 120.):
                wall_stopped = True
                break
            if (output / "STOP_REQUESTED").exists():
                requested_stop = True
                break
            if transitions >= binding["transition_budget"]:
                break
            case = by_id[cid]
            native = case["native"]
            scenario=(next(s for s in bank["cases"][cid] if s["scenario_id"]==binding["training_scenario_ids"][index])
                      if bank is not None else None)
            review,asset,reset_seed=resolve_inputs(case,scenario)
            (output/f"episode{index:04d}_request.json").write_text(json.dumps(dict(case_id=cid,
                reset_seed=reset_seed,scenario=scenario),indent=2)+'\n')
            if str(review["evaluation_target"]) != case["target_id"]:
                raise ValueError("Active target differs from frozen case request")
            if review["bounds"]["per_pick_steps"] < binding["episode_limit_controls"]:
                raise ValueError("Case ends the Qflex task before the declared episode limit")
            handle = open_dense_episode(review, asset, output, index,
                case["admission"]["receipt_sha256"],
                initial_case=review["initial_case"], reset_seed=reset_seed,
                max_task_seconds=binding["episode_limit_controls"] / 30.)
            try:
                if (str(handle.env.active_target_id) != case["target_id"]
                        or handle.reset_seed != reset_seed):
                    raise ValueError("Native reset differs from frozen case")

                def after_step(_):
                    nonlocal transitions
                    transitions += 1
                    if (transitions % binding["update_interval"] == 0
                            and transitions >= binding.get("learning_starts", 32)
                            and len(learner.replay) >= 32):
                        metrics = learner.update(32)
                        with (output / "updates.jsonl").open("a") as stream:
                            stream.write(json.dumps(dict(transitions=transitions,
                                replay_rows=len(learner.replay), **metrics),
                                allow_nan=False) + "\n")
                    if transitions % binding["checkpoint_every"] == 0:
                        checkpoint = output / f"checkpoint_t{transitions:08d}.pkl"
                        learner.save(checkpoint)
                        checkpoints.append(dict(transitions=transitions, updates=learner.updates,
                            path=str(checkpoint), sha256=file_sha256(checkpoint)))

                cap = min(binding["episode_limit_controls"],
                          binding["transition_budget"] - transitions)
                result = collect_episode(handle, learner, review, asset,
                    output / f"episode{index:04d}_qflex.jsonl",
                    task_limit_controls=binding["episode_limit_controls"],
                    collection_limit_controls=cap, after_step=after_step)
                rows.append(dict(case_id=cid, scenario_id=scenario["scenario_id"] if scenario else None, **result))
                with (output / "episodes.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(episode=index, transitions=transitions,
                        updates=learner.updates, **rows[-1]), allow_nan=False) + "\n")
                failures += int(result["physical_failure"])
                if failure_limit_reached(binding, failures):
                    break
            finally:
                handle.close()
        checkpoint = output / "cold_or_warm_final.pkl"
        learner.save(checkpoint)
        reloaded = AcquisitionQflex.load(checkpoint)
        if reloaded.updates != learner.updates or len(reloaded.replay) != len(learner.replay):
            raise RuntimeError("Qflex checkpoint reload changed counters")
        status = ("user_stopped" if requested_stop else
                  "stopped_for_inspection" if failure_limit_reached(binding, failures) else
                  "bounded_collection_complete" if transitions == binding["transition_budget"] else
                  "wall_time_budget" if wall_stopped else
                  "episode_schedule_exhausted")
        summary = dict(status=status,
            mode=binding["mode"], transitions=transitions, updates=learner.updates,
            failure_policy=binding["failure_policy"],
            physical_failures=failures, episodes=rows, elapsed_seconds=time.monotonic()-started,
            checkpoints=checkpoints, checkpoint=str(checkpoint),
            checkpoint_sha256=file_sha256(checkpoint))
        (output / "RESULT.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        return summary
    except Exception as error:
        # Persist worker faults before simulator shutdown.
        (output / "FAULT.json").write_text(json.dumps(dict(
            status="infrastructure_or_integrity_fault", error_type=type(error).__name__,
            error=str(error), traceback=traceback.format_exc(), automatic_retry=False),
            indent=2, allow_nan=False) + "\n")
        raise
    finally:
        app.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("cold", "actor_warm_start"), default="cold")
    parser.add_argument("--actor-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--schedule-seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--transition-budget", type=int, required=True)
    parser.add_argument("--update-interval", type=int, default=32)
    parser.add_argument("--learning-starts", type=int, default=32)
    parser.add_argument("--experiment-sha256")
    parser.add_argument("--experiment-profile", choices=("pilot", "comparison"))
    parser.add_argument("--episode-limit-controls", type=int, required=True)
    parser.add_argument("--wall-seconds", type=int, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=1024)
    parser.add_argument("--failure-policy", choices=("stop_after_three_v1",
        "task_failures_within_budget_v1"), default="stop_after_three_v1",
        help="Shared rule for ordinary simulated failures within declared budgets")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    manifest, binding, config = preflight(args.manifest, mode=args.mode, seed=args.seed,
        schedule_seed=args.schedule_seed, episodes=args.episodes,
        transition_budget=args.transition_budget, update_interval=args.update_interval,
        episode_limit_controls=args.episode_limit_controls,
        wall_seconds=args.wall_seconds,
        checkpoint_every=args.checkpoint_every,
        actor_checkpoint=args.actor_checkpoint, failure_policy=args.failure_policy,
        learning_starts=args.learning_starts, experiment_sha256=args.experiment_sha256,
        experiment_profile=args.experiment_profile)
    if not args.execute:
        print(json.dumps(dict(status="preflight_pass", binding=binding), indent=2))
        return 0
    if args.worker:
        try:
            execute(manifest, binding, config, args.output, actor_checkpoint=args.actor_checkpoint)
        except Exception as error:
            if args.output.is_dir() and not (args.output / "FAULT.json").exists():
                with (args.output / "FAULT.json").open("x") as stream:
                    json.dump(dict(status="infrastructure_or_integrity_fault",
                        error_type=type(error).__name__, error=str(error),
                        automatic_retry=False), stream, indent=2)
            raise
        return 0
    import fcntl
    from harvest_rl.dense_runtime_review import competing_trials
    lock_path = Path(manifest["runtime_lock_path"])
    claim_path = args.output.with_name(args.output.name + ".claim.json")
    log_path = args.output.with_name(args.output.name + ".supervisor.log")
    if args.output.exists() or claim_path.exists() or log_path.exists():
        raise FileExistsError("Qflex run output or claim already exists")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if competing_trials():
            raise RuntimeError("Competing simulator trial")
        with claim_path.open("x") as claim:
            claim.write(json.dumps(dict(status="claimed", binding=binding), allow_nan=False) + "\n")
        command = [sys.executable, "-B", str(Path(__file__).resolve()),
            "--manifest", str(args.manifest), "--output", str(args.output),
            "--mode", args.mode, "--seed", str(args.seed),
            "--schedule-seed", str(args.schedule_seed), "--episodes", str(args.episodes),
            "--transition-budget", str(args.transition_budget),
            "--update-interval", str(args.update_interval),
            "--learning-starts", str(args.learning_starts),
            "--episode-limit-controls", str(args.episode_limit_controls),
            "--wall-seconds", str(args.wall_seconds),
            "--checkpoint-every", str(args.checkpoint_every),
            "--failure-policy", args.failure_policy, "--execute", "--worker"]
        if args.actor_checkpoint is not None:
            command += ["--actor-checkpoint", str(args.actor_checkpoint)]
        if args.experiment_sha256 is not None:
            command += ["--experiment-sha256", args.experiment_sha256]
        if args.experiment_profile is not None:
            command += ["--experiment-profile", args.experiment_profile]
        start = time.monotonic()
        timed_out = False
        with log_path.open("x") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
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
        valid_result = worker_result_present(args.output)
        claim_path.write_text(json.dumps(dict(status="completed" if exit_code == 0 and not timed_out and valid_result
            else "stopped_no_retry", exit_code=exit_code, wall_limit=timed_out,
            valid_result=valid_result,
            elapsed_seconds=time.monotonic()-start, binding=binding),
            indent=2, allow_nan=False) + "\n")
        return 0 if exit_code == 0 and not timed_out and valid_result else 1


if __name__ == "__main__":
    sys.exit(main())
