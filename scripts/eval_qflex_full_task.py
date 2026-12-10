"""Frozen paired-case evaluation for the shared end-to-end Qflex task."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harvest_rl"))
sys.path.insert(0, str(ROOT / "harvest_rl/harvest_rl/training"))
sys.path.insert(0, str(ROOT / "scripts"))


def preflight(manifest_path, binding_path, checkpoint, *, split):
    from qflex_comparison import canonical_sha256, load_manifest
    from train_qflex_full_task import file_sha256, verify_native_case
    if split not in ("validation", "test"):
        raise ValueError("Evaluation split must be validation or test")
    manifest = load_manifest(manifest_path)
    binding = json.loads(Path(binding_path).read_text())
    if split == "test" and binding.get("experiment_profile") == "pilot":
        raise ValueError("Pilot runs use validation cases only")
    if binding["manifest_sha256"] != canonical_sha256(manifest):
        raise ValueError("Evaluation case list differs from training")
    if binding["runner_sha256"] != file_sha256(ROOT / "scripts/train_qflex_full_task.py"):
        raise ValueError("Training runner changed before evaluation")
    if binding["reward_sha256"] != file_sha256(ROOT / "harvest_rl/harvest_rl/training/qflex_full_task.py"):
        raise ValueError("Reward and physical collector changed before evaluation")
    if binding.get("native_telemetry_sha256") is not None and (
            binding["native_telemetry_sha256"]
            != file_sha256(ROOT / "harvest_rl/harvest_rl/mounted_native_telemetry.py")):
        raise ValueError("Native contact telemetry changed before evaluation")
    if not Path(checkpoint).is_file():
        raise ValueError("Missing frozen Qflex checkpoint")
    if binding.get("selection_policy") in ("fixed_final", "fixed_budget_final") and split == "test":
        result_path = Path(binding_path).parent / "RESULT.json"
        if not result_path.is_file():
            raise ValueError("Fixed-final evaluation requires completed training result")
        result = json.loads(result_path.read_text())
        if (result.get("status") != "bounded_collection_complete"
                or result.get("transitions") != binding["transition_budget"]
                or result.get("checkpoint_sha256") != file_sha256(checkpoint)
                or Path(result.get("checkpoint", "")).resolve() != Path(checkpoint).resolve()):
            raise ValueError("Fixed-final checkpoint is not the declared completed training endpoint")
    ids = binding[split + "_case_ids"]
    by_id = {c["case_id"]: c for c in manifest["cases"]}
    if not ids or any(cid not in by_id or by_id[cid]["split"] != split for cid in ids):
        raise ValueError("Changed or empty evaluation case list")
    for cid in ids:
        verify_native_case(by_id[cid])
    from qflex_reset_variation import load_bank
    bank=load_bank(manifest)
    if bank is not None and binding.get("reset_variation_sha256")!=manifest["reset_variation"]["sha256"]:
        raise ValueError("Evaluation reset bank differs from training")
    return manifest, binding, ids


def evaluation_metrics(outcomes):
    if not outcomes:
        raise ValueError("Evaluation requires at least one outcome")
    groups = {}
    for row in outcomes:
        groups.setdefault(row["tree_id"], []).append(row)
    per_tree = {tree: dict(episodes=len(rows), successes=sum(row["success"] for row in rows),
                          success_rate=sum(row["success"] for row in rows) / len(rows))
                for tree, rows in sorted(groups.items())}
    return dict(per_tree=per_tree,
                tree_balanced_success_rate=sum(row["success_rate"] for row in per_tree.values()) / len(per_tree))


def execute(manifest, binding, ids, checkpoint, output):
    import torch
    from isaaclab.app import AppLauncher
    from harvest_rl.training.acquisition_qflex import AcquisitionQflex
    from harvest_rl.training.dense_acquisition_env import open_dense_episode
    from harvest_rl.training.qflex_full_task import collect_episode
    from qflex_comparison import canonical_sha256
    from train_qflex_full_task import file_sha256
    from harvest_rl.training.qflex_reset_variation import load_bank, resolve_inputs

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    learner = AcquisitionQflex.load(checkpoint)
    if canonical_sha256(learner.config) != binding["qflex_config_sha256"]:
        raise ValueError("Evaluator loaded a different Qflex configuration")
    updates, replay_rows = learner.updates, len(learner.replay)
    checkpoint_sha = file_sha256(checkpoint)
    torch.set_num_threads(1)
    app = AppLauncher(headless=True, device="cpu", enable_cameras=False,
        kit_args=f"--portable-root {output}/kit --/log/file={output}/kit.log").app
    by_id = {c["case_id"]: c for c in manifest["cases"]}
    bank=load_bank(manifest)
    requests=[(cid,scenario) for cid in ids for scenario in (bank["cases"][cid] if bank is not None else [None])]
    outcomes = []
    try:
        for index, (cid,scenario) in enumerate(requests):
            case = by_id[cid]
            native = case["native"]
            review,asset,reset_seed=resolve_inputs(case,scenario)
            (output/f"case{index:04d}_request.json").write_text(json.dumps(dict(case_id=cid,
                reset_seed=reset_seed,scenario=scenario),indent=2)+'\n')
            if review["bounds"]["per_pick_steps"] < binding["episode_limit_controls"]:
                raise ValueError("Evaluation case has a shorter task clock")
            handle = open_dense_episode(review, asset, output, index,
                case["admission"]["receipt_sha256"],
                initial_case=review["initial_case"], reset_seed=reset_seed,
                max_task_seconds=binding["episode_limit_controls"] / 30.)
            try:
                if str(handle.env.active_target_id) != case["target_id"]:
                    raise ValueError("Evaluator substituted target")
                result = collect_episode(handle, learner, review, asset,
                    output / f"case{index:04d}_qflex.jsonl", deterministic=True,
                    task_limit_controls=binding["episode_limit_controls"])
                outcomes.append(dict(case_id=cid, tree_id=case["tree_id"],
                    scenario_id=scenario["scenario_id"] if scenario else None, **result))
            finally:
                handle.close()
        if (learner.updates != updates or len(learner.replay) != replay_rows
                or file_sha256(checkpoint) != checkpoint_sha):
            raise RuntimeError("Frozen evaluation changed Qflex training state")
        summary = dict(schema="qflex_full_task_evaluation_v1", mode=binding["mode"],
            checkpoint_sha256=checkpoint_sha, manifest_sha256=binding["manifest_sha256"],
            cases=len(requests), parent_cases=len(ids),
            frozen_updates=updates, frozen_replay_rows=replay_rows,
            successes=sum(row["success"] for row in outcomes), outcomes=outcomes,
            **evaluation_metrics(outcomes))
        (output / "RESULT.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        return summary
    finally:
        app.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--wall-seconds", type=int, default=None)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.wall_seconds is not None and args.wall_seconds < 1:
        parser.error("--wall-seconds must be positive")
    manifest, binding, ids = preflight(args.manifest, args.binding, args.checkpoint, split=args.split)
    if not args.execute:
        print(json.dumps(dict(status="preflight_pass", split=args.split,
                              cases=ids), indent=2))
        return 0
    if args.worker:
        execute(manifest, binding, ids, args.checkpoint, args.output)
        return 0
    import fcntl
    from harvest_rl.dense_runtime_review import competing_trials
    lock_path = Path(manifest["runtime_lock_path"])
    claim_path = args.output.with_name(args.output.name + ".claim.json")
    log_path = args.output.with_name(args.output.name + ".supervisor.log")
    if args.output.exists() or claim_path.exists() or log_path.exists():
        raise FileExistsError("Qflex evaluation output or claim already exists")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if competing_trials():
            raise RuntimeError("Competing simulator trial")
        with claim_path.open("x") as claim:
            claim.write(json.dumps(dict(status="claimed", split=args.split,
                                        binding=binding), allow_nan=False) + "\n")
        command = [sys.executable, "-B", str(Path(__file__).resolve()),
                   "--manifest", str(args.manifest), "--binding", str(args.binding),
                   "--checkpoint", str(args.checkpoint), "--output", str(args.output),
                   "--split", args.split, "--execute", "--worker"]
        start = time.monotonic()
        timed_out = False
        with log_path.open("x") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            try:
                exit_code = child.wait(timeout=min(binding["wall_seconds"],
                    args.wall_seconds if args.wall_seconds is not None else binding["wall_seconds"]))
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                exit_code = child.returncode
        claim_path.write_text(json.dumps(dict(status="completed" if exit_code == 0 and not timed_out
            else "stopped_no_retry", exit_code=exit_code, wall_limit=timed_out,
            elapsed_seconds=time.monotonic()-start, split=args.split,
            checkpoint=str(args.checkpoint), binding=binding),
            indent=2, allow_nan=False) + "\n")
        return 0 if exit_code == 0 and not timed_out else 1


if __name__ == "__main__":
    sys.exit(main())
