"""Bounded expansion on existing physical layouts; no fruit relocation or simulation.

Uses planner poses as candidate suggestions, then checks the actual loaded tree
from the common home posture with full inventory. Writes candidates only.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def left_candidates(data):
    return [(str(p["apple"]), e["pose"]) for e in data["events"]
            if e["action"] == "PICKS" for p in e["picks"] if p["arm"] == "left"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--planner-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "plan/training_expansion_v2"
    out.mkdir(exist_ok=False)
    spec = importlib.util.spec_from_file_location("case_preparer", root / "offline/prepare_cases.py")
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    manifest = read(root / "plan/case_requests_ADMITTED_v1.json")
    admitted_original = copy.deepcopy(manifest)
    new, attempts = [], []
    for base in [c for c in manifest["cases"] if c["split"] == "train"]:
        review = read(base["native"]["review_path"])
        asset = read(base["native"]["asset_manifest_path"])
        tree = read(asset["source_tree_json"])
        home = review["initial_case"]["joint_positions"]
        pos = review["robot_stance"]["position_m"]
        quat = review["robot_stance"]["orientation_xyzw"]
        yaw = math.degrees(2 * math.atan2(quat[2], quat[3]))
        seed = base["tree_id"]
        plans = []
        # Reuse additional reachable apples at the admitted stance first.
        nearby = [f for f in tree["fruits"] if str(f["id"]) != base["target_id"]
                  and p.in_workspace(pos, yaw, f["center"])[0]]
        nearby.sort(key=lambda f: math.dist(f["center"], next(x["center"] for x in tree["fruits"] if str(x["id"]) == base["target_id"])))
        plans.extend((str(f["id"]), list(pos), yaw, "additional_target_at_admitted_stance") for f in nearby[:3])
        planner = args.planner_dir / (seed + ".json")
        if planner.exists():
            plans.extend((target, [pose["x"], pose["y"], pose["pelvis_z"]],
                          math.degrees(pose["heading_rad"]), "saved_left_planner_pose")
                         for target, pose in left_candidates(read(planner))[:8])
        # Always reserve two modest pose variations as fallbacks; fixed bank,
        # not unchecked online jitter. Robot and mounted basket move together.
        jitter = [(base["target_id"], [pos[0]+dx, pos[1]+dy, pos[2]], yaw+dyaw,
                   "screened_stance_variant") for dx, dy, dyaw in
                  ((.01, 0., 0.), (-.01, 0., 0.), (0., .01, 0.),
                   (0., -.01, 0.), (0., 0., 1.), (0., 0., -1.))]
        plans = plans[:10] + jitter
        selected = 0
        for target, robot, heading, origin in plans:
            if selected == 2:
                break
            row = dict(tree_id=seed, target_id=target, root=robot, yaw_deg=heading, origin=origin)
            attempts.append(row)
            q = p.yaw_quat(heading)
            obstacles = p.world_boxes(robot, q)
            if p.wood_conflicts(obstacles, tree["branches"]):
                row["status"] = "reset_wood_conflict"
                continue
            start = p.body_screen(robot, q, home, tree["branches"], tree["fruits"], int(target))
            if not start["clear"]:
                row["status"] = "reset_body_or_fruit_conflict"
                continue
            fruit = next(f for f in tree["fruits"] if str(f["id"]) == target)
            if not p.in_workspace(robot, heading, fruit["center"])[0]:
                row["status"] = "outside_left_workspace"
                continue
            reach = p.reach(robot, heading, fruit["center"], tree["branches"])
            if not reach["ok"]:
                row["status"] = "ik_failed"
                continue
            points = [home, {**home, **reach["q_pregrasp"]}, {**home, **reach["q_grasp"]}]
            minimum = math.inf
            clear = True
            samples = 0
            for leg in (0, 1):
                for i in range(17):
                    if leg and i == 0:
                        continue
                    t = i/16
                    joints = {n: points[leg][n]*(1-t)+points[leg+1][n]*t for n in home}
                    check = p.body_screen(robot, q, joints, tree["branches"], tree["fruits"], int(target))
                    samples += 1
                    minimum = min(minimum, check["min_wood_gap_m"])
                    if not check["clear"]:
                        clear = False
                        break
                if not clear:
                    break
            row.update(status="sampled_path_clear" if clear else "sampled_path_collision", samples=samples)
            if not clear:
                continue
            cid = f"qf_train_{seed}_fruit{target}_expand2_{selected+1}"
            directory = root / "cases" / cid
            directory.mkdir(exist_ok=False)
            rv = copy.deepcopy(review)
            rv.update(qflex_case_id=cid, evaluation_target=target, target_order=[target],
                      feasible_ids=[], infeasible_ids=[], unresolved_ids=[target],
                      actual_initialized_state=None, admission_status="candidate", training_eligible=False)
            rv["initial_case"]["target_id"] = target
            rv["robot_stance"].update(position_m=robot, orientation_xyzw=q,
                policy_frame_yaw_deg=90-heading, anchor_fruit_id=int(target))
            rv["provenance"]["expansion_parent_review_sha256"] = sha(base["native"]["review_path"])
            rv["provenance"]["expansion_origin"] = origin
            rp = directory / "review.json"
            dump(rp, rv)
            screen = directory / "offline_screen.json"
            dump(screen, dict(stance_wood_conflicts=0, target=dict(fruit_id=int(target),
                reach_ok=True, endpoints_clear=True, reach=reach), loaded_tree_sha256=sha(asset["source_tree_json"])))
            route = directory / "reach_path_screen_v1.json"
            dump(route, dict(schema="qflex_reach_path_screen_v1", case_id=cid,
                status="sampled_reach_path_clear", samples=samples,
                minimum_modeled_wood_gap_m=minimum, modeled_path_only=True, physical_success_claim=False))
            case = copy.deepcopy(base)
            case.update(case_id=cid, target_id=target, stance_id=cid+"_stance",
                        reset_seed=base["reset_seed"]+100+selected,
                        scene_sha256=sha(rp), admission=dict(status="candidate"))
            case["native"]["review_path"] = str(rp)
            case["native"].pop("output_dir", None)
            case["offline_evidence"] = dict(screen=str(screen), screen_sha256=sha(screen))
            # Remove stale descriptive fields from the parent request.
            case.pop("stance", None)
            case["expansion"] = dict(parent_case=base["case_id"], origin=origin,
                robot_position_m=robot, yaw_deg=heading, original_loaded_geometry_preserved=True)
            new.append(case)
            selected += 1
            row["case_id"] = cid
            print(json.dumps(row), flush=True)
        print(json.dumps(dict(tree=seed, new_candidates=selected)), flush=True)
    manifest["cases"].extend(new)
    manifest["note"] = "Practical expansion candidates on unchanged loaded tree layouts; native reset evidence pending for new rows."
    dump(out / "candidate_manifest.json", manifest)
    dump(out / "SCREENING.json", dict(attempts=attempts, candidates=len(new), original_cases=len(admitted_original["cases"]),
        fruit_relocations=0, simulator_runs=0, admitted_new=0))


if __name__ == "__main__":
    main()
