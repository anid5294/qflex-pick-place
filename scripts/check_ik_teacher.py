"""One training-only teacher attempt on an end_to_end_v1 formation start.

Dry run by default. Run on the authorized simulator host with an isolated
environment and the shared simulator lock. No actor fitting or RL updates.
"""
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shutil
import subprocess

from train_qflex_full_task import ROOT, file_sha256, preflight
from qflex_reset_variation import load_bank, resolve_inputs
from harvest_rl.dense_runtime_review import competing_trials


def prepare(path, scenario_id):
    from scipy.spatial.transform import Rotation
    protocol = ROOT / "configs/harvest_training/end_to_end_v1.json"
    cfg = json.loads(protocol.read_text())
    profile = cfg["profiles"]["pilot"]
    manifest, binding, _ = preflight(path, mode="cold", seed=0, schedule_seed=1000,
        episodes=profile["episodes"], transition_budget=profile["transition_budget"],
        wall_seconds=profile["wall_seconds"], checkpoint_every=profile["checkpoint_every"],
        experiment_profile="pilot", experiment_sha256=file_sha256(protocol), **cfg["training"])
    fit = binding["curriculum"]["pools"]["formation"]
    selected = [r for r in fit if r["scenario"] == scenario_id]
    if len(selected) != 1:
        raise ValueError("Expected a single nonreserved training formation scenario")
    row = selected[0]
    case = next(c for c in manifest["cases"] if c["case_id"] == row["case_id"] and c["split"] == "train")
    bank = load_bank(manifest)["cases"]
    scenario = next(s for s in bank[case["case_id"]] if s["scenario_id"] == scenario_id)
    review, asset, seed = resolve_inputs(case, scenario)
    review["initial_case"]["joint_positions"].update(row["joints"])
    reference = json.loads((ROOT / "configs/harvest_training/teacher_closure_v1.json").read_text())
    base = next(s for s in bank[reference["case"]] if s["scenario_id"] == reference["scenario"])
    yaw = scenario["yaw_deg"] - base["yaw_deg"]
    turn = Rotation.from_euler("z", yaw, degrees=True)
    pose = dict(palm_minus_apple_m=turn.apply(reference["palm_minus_apple_m"]).tolist(),
                palm_quaternion_xyzw=(turn * Rotation.from_quat(reference["palm_quaternion_xyzw"])).as_quat().tolist(),
                yaw_delta_deg=yaw)
    request = dict(scenario=scenario, screen=row, case_id=case["case_id"], target_id=case["target_id"],
                   pose=pose, fingers=reference["fingers"], reset_seed=seed, learning_updates=0,
                   manifest_sha256=binding["manifest_sha256"], collector_sha256=binding["reward_sha256"],
                   carry_rule=binding["carry_rule"], carry_sources=binding["carry_sources"],
                   basket_verifier_sha256=binding["basket_verifier_sha256"],
                   native_telemetry_sha256=binding["native_telemetry_sha256"],
                   teacher_sha256=file_sha256(ROOT / "harvest_rl/harvest_rl/training/ik_teacher.py"),
                   finger_ik_sha256=file_sha256(ROOT / "harvest_rl/harvest_rl/finger_contact_ik.py"),
                   max_controls=900, action_owner="scripted_reference", reward="v3")
    return manifest, case, review, asset, request


def run(case, review, asset, request, output):
    import torch
    from isaaclab.app import AppLauncher
    from harvest_rl.training.dense_acquisition_env import open_dense_episode
    from harvest_rl.training.qflex_full_task import collect_episode
    from harvest_rl.training.ik_teacher import PlacementTeacher

    torch.set_num_threads(1)
    with ExitStack() as stack:
        app = AppLauncher(headless=True, device="cpu", enable_cameras=False,
            kit_args=f"--portable-root {output}/kit --/log/file={output}/kit.log").app
        stack.callback(app.close)
        handle = open_dense_episode(review, asset, output, 0, case["admission"]["receipt_sha256"],
            initial_case=review["initial_case"], reset_seed=request["reset_seed"], max_task_seconds=30.)
        stack.callback(handle.close)
        stream = stack.enter_context((output/"teacher.jsonl").open("x"))
        teacher = PlacementTeacher(handle.env, case["target_id"], request["pose"], request["fingers"], stream)

        class TeacherStop(Exception):
            pass

        def stop_if_blocked(_):
            if teacher.stop_reason:
                raise TeacherStop

        trace = output/"reference_qflex.jsonl"
        try:
            result = collect_episode(handle, teacher, review, asset, trace, deterministic=True,
                require_ungrasped=True, task_limit_controls=900, collection_limit_controls=900,
                after_step=stop_if_blocked)
        except TeacherStop:
            rows = list(map(json.loads, trace.read_text().splitlines()))
            result = dict(success=False, teacher_stopped=True, stop_reason=teacher.stop_reason,
                          controls=len(rows), longest_attached_grasp=max(r["attached_grasp_streak"] for r in rows))
        state = handle.env.get_state()
        final = dict(phase=teacher.phase, reason=teacher.stop_reason, route=teacher.route,
                     apple=state["apple_pos"][0].tolist(), basket=handle.env.basket_pos[0].tolist(),
                     attached=bool(state["apple_attached"][0]), break_tension=float(state["break_tension"][0]),
                     threshold=float(handle.env.stem_break_force[0]), external=float(state["break_external_force"][0]))
        with (output/"RESULT.json").open("x") as f:
            json.dump(dict(scenario_id=request["scenario"]["scenario_id"], outcome=result, final=final),
                      f, allow_nan=False, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--scenario", default="qf_train_seed42_fruit30_v1__r00")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--shared-lock", type=Path, help="Existing host simulator lock, required for execution")
    args = p.parse_args()
    manifest, case, review, asset, request = prepare(args.manifest, args.scenario)
    if not args.execute:
        print(json.dumps(request, indent=2))
        return
    if args.shared_lock is None:
        p.error("--execute requires --shared-lock")
    output = args.output.resolve()
    with ExitStack() as stack:
        for path, mode in ((args.shared_lock, "r"), (Path(manifest["runtime_lock_path"]), "a")):
            handle = stack.enter_context(path.open(mode))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if competing_trials() or subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip():
            raise RuntimeError("Competing simulation or GPU activity")
        if shutil.disk_usage(output.parent).free <= 10 * 1024**3:
            raise RuntimeError("Less than the previous launcher's 10 GiB disk margin")
        output.mkdir(exist_ok=False)
        (output/"request.json").write_text(json.dumps(request, indent=2))
        run(case, review, asset, request, output)


if __name__ == "__main__":
    main()
