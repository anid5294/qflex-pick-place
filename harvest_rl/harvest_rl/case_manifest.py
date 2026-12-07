"""Frozen v3 request contract. Importing this module never imports Kit or torch.

Preflight is configuration evidence, never eligibility or measured initialization.
The current v3 cohort has no runtime admission; there is deliberately no bypass flag.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-5
STATUS = "ELIGIBILITY_INCOMPLETE_RUNTIME_NOT_AUTHORIZED"
FROZEN_V3_SHA256 = "d1c1068bcda8bf89823a9f68b05497cda48b2a3b20ad6fe1519f80ee5f25545c"
SAMPLE_TIME = "after_explicit_env_reset_returns_before_first_action_no_extra_physics_steps"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite request/state")
    if isinstance(value, dict):
        for v in value.values():
            finite(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            finite(v)


def vector(value, n):
    if not isinstance(value, (list, tuple)) or len(value) != n or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ValueError(f"Expected finite {n}-vector")
    return list(value)


def mapped_path(path, path_maps):
    """One explicit prefix only; overlapping mappings are ambiguous, even if equal."""
    source = Path(path)
    if not source.is_absolute():
        raise ValueError(f"Absolute provenance path required: {path}")
    matches = []
    for item in path_maps:
        old, sep, new = item.partition("=")
        if not sep or not Path(old).is_absolute() or not Path(new).is_absolute():
            raise ValueError("Path mapping must be /absolute/old=/absolute/new")
        try:
            suffix = source.relative_to(old)
        except ValueError:
            continue
        matches.append(Path(new) / suffix)
    if len(matches) > 1:
        raise ValueError(f"Ambiguous path mapping: {path}")
    result = (matches[0] if matches else source).resolve()
    if not result.is_file():
        raise ValueError(f"Missing explicitly resolved file: {result}")
    return result


def checked(path, expected):
    if not isinstance(expected, str) or len(expected) != 64 or sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return str(Path(path).resolve())


def orchard_adapter():
    # A private package avoids harvest_rl.__init__ registration/gym imports.
    name = "_harvest_manifest_offline"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(Path(__file__).parent)]
        sys.modules[name] = package
    qualified = name + ".orchard_cases"
    if qualified not in sys.modules:
        spec = importlib.util.spec_from_file_location(qualified, Path(__file__).with_name("orchard_cases.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
    return sys.modules[qualified]


def yaw_quat(degrees):
    angle = math.radians(degrees) / 2
    return [0., 0., math.sin(angle), math.cos(angle)]


def pose(position, yaw):
    vector(position, 3)
    if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
        raise ValueError("Invalid yaw")
    return dict(position=list(position), orientation_xyzw=yaw_quat(yaw))


def resolve_inventory(manifest_path, tree_pool, checkpoint, path_maps=(), case_ids=None):
    manifest_path = Path(manifest_path).resolve()
    checked(manifest_path, FROZEN_V3_SHA256)
    manifest = read_json(manifest_path)
    finite(manifest)
    if manifest.get("schema") != "frozen_diverse_development_requests_v3":
        raise ValueError("Expected frozen_diverse_development_requests_v3")
    if manifest.get("status") != "REQUESTS_FROZEN_ELIGIBILITY_INCOMPLETE_RUNTIME_NOT_AUTHORIZED":
        raise ValueError("v3 is an incomplete request cohort, not an admission")
    if manifest["actual_initialization_tolerances_proposed"] != dict(
            position_m=TOL, orientation_rad=TOL, joint_reset_rad=TOL):
        raise ValueError("Initialization tolerances changed")
    sources = {
        "adapter_sha256": ROOT / "harvest_rl/harvest_rl/orchard_cases.py",
        "controller_sha256": ROOT / "harvest_rl/harvest_rl/hybrid_policy.py",
        "source_proposal_sha256": ROOT / "outputs/harvest_presentation_diversity_20261023/pilot_diversity_manifest_PROPOSED.json",
        "reach_model_sha256": ROOT / "harvest_rl/harvest_rl/assets/dex3_arm_chain.json",
        "distal_model_sha256": ROOT / "outputs/grasp_distal_capsules_20261023.json",
        "checkpoint_sha256": Path(checkpoint),
    }
    for field, path in sources.items():
        checked(path, manifest[field])
    ids = [c["case_id"] for c in manifest["cases"]]
    if len(ids) != len(set(ids)) or not ids or any(not re.fullmatch(r"[A-Za-z0-9_]+", i) for i in ids):
        raise ValueError("Duplicate/empty manifest cases")
    selected = ids if case_ids is None else list(case_ids)
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(ids):
        raise ValueError("Unknown/duplicate/empty case selection")
    parent_hash = sha256(manifest_path)
    results = []
    for case in manifest["cases"]:
        if case["case_id"] not in selected:
            continue
        request = case["frozen_adapter_request"]
        if case["actual_initialized_state"] is not None:
            raise ValueError("Frozen requests must not contain invented measured state")
        for field in ("reset", "layout"):
            if type(case[field]) is not int or case[field] < 0:
                raise ValueError(f"Invalid {field}")
        if (request["target_asset"] != case["target_asset"] or
                request["target_instance"] != case["tree_instance"] or
                type(request["use_spec_basket"]) is not bool):
            raise ValueError("Conflicting exact target/basket request")
        pose(**dict(position=request["robot_pose"]["position"], yaw=request["robot_pose"]["yaw_deg"]))
        metadata = case["geometry_metadata"]
        spec_path = mapped_path(metadata["spec_path"], path_maps)
        checked(spec_path, case["spec_sha256"])
        if metadata["spec_sha256"] != case["spec_sha256"]:
            raise ValueError("Conflicting spec hash")
        spec_data = read_json(spec_path)
        if spec_data["seed"] != case["layout"]:
            raise ValueError("Layout seed mismatch")
        instances = [t for t in spec_data["trees"] if t["instance_id"] == case["tree_instance"]]
        if len(instances) != 1 or instances[0]["asset_id"] != case["target_asset"]:
            raise ValueError("Missing/ambiguous exact target instance or wrong asset")
        instance = instances[0]
        if instance["selected_fruit_id"] != case["tree_local_fruit"]["id"]:
            raise ValueError("Wrong omitted physical fruit")
        pool = Path(tree_pool).resolve()
        for asset in metadata["source_assets"].values():
            for kind in ("canonical", "usd", "manifest"):
                path = (pool / asset[kind + "_path"]).resolve()
                if not path.is_relative_to(pool):
                    raise ValueError("Asset escapes explicit tree pool")
                checked(path, asset[kind + "_sha256"])
        tree = read_json(pool / instance["asset"]["canonical_path"])
        fruits = [f for f in tree["fruits"] if f["id"] == case["tree_local_fruit"]["id"]]
        if len(fruits) != 1 or fruits[0] != case["tree_local_fruit"]:
            raise ValueError("Fruit/branch anchor binding changed")
        loaded = orchard_adapter().load_orchard_case(spec_path, pool, **request)
        actual_config = loaded["metadata"]
        for key in ("fruit", "robot_override", "basket_override", "policy_frame_yaw_deg"):
            if json.loads(json.dumps(actual_config[key])) != metadata[key]:
                raise ValueError(f"Frozen adapter geometry mismatch: {case['case_id']} {key}")
        if actual_config["source_assets"] != metadata["source_assets"]:
            raise ValueError("Source asset set changed")
        if actual_config["target_tree_instance_id"] != case["tree_instance"]:
            raise ValueError("Implicit target substitution")
        target_index = next(i for i, t in enumerate(loaded["instances"]) if t["instance_id"] == case["tree_instance"])
        fruit = actual_config["fruit"]
        requested = dict(
            tree=pose(instance["position"], instance["yaw_deg"]),
            fruit=pose(fruit["center"], 0), anchor=list(fruit["anchor"]),
            base=pose(loaded["robot_position"], loaded["robot_yaw_deg"]),
            basket=pose(loaded["basket_position"], 0),
            arm_reset_noise_rad=case["arm_reset_noise_rad"],
            target_asset=case["target_asset"], tree_instance=case["tree_instance"],
            fruit_id=fruit["id"], parent_branch_id=case["tree_local_fruit"]["parent_branch_id"])
        results.append(dict(case_id=case["case_id"], layout=case["layout"], reset_seed=case["reset"],
            spec_path=str(spec_path), spec_sha256=case["spec_sha256"], manifest_sha256=parent_hash,
            request_sha256=digest(case), checkpoint_sha256=manifest["checkpoint_sha256"],
            frozen_adapter_request=copy.deepcopy(request), requested_state=requested,
            tree_prim_path=f"/World/envs/env_0/OrchardTree_{target_index}",
            tree_scale=loaded["instances"][target_index]["scale"],
            tree_local_anchor=case["tree_local_fruit"]["anchor"],
            actual_initialized_state=None, eligibility="incomplete", eligibility_note=case["eligibility"],
            unmet_gates=manifest["unmet_gates"], source_hashes={k: manifest[k] for k in sources},
            source_paths={k: str(v.resolve()) for k, v in sources.items()}, tree_pool=str(pool),
            manifest_path=str(manifest_path), target_usd_path=loaded["instances"][target_index]["usd_path"],
            asset_hashes=metadata["source_assets"]))
    return dict(schema="resolved_development_requests_v1", parent_manifest_sha256=parent_hash,
                status=STATUS, path_maps=list(path_maps), cases=results)


def apply_case_configuration(configure, cfg, resolved, tree_pool):
    """Single forwarding contract shared with mock tests; no controller edits."""
    return configure(cfg, resolved["spec_path"], tree_pool, **resolved["frozen_adapter_request"])


def require_runtime_admission(resolved):
    raise ValueError("Frozen v3 eligibility is incomplete; runtime requires reviewed admission after sensor calibration. No bypass is provided.")


def evaluator_preflight(argv):
    """Called before importing AppLauncher. Legacy invocation returns untouched."""
    for item in argv:
        flag = item.split("=", 1)[0]
        if flag.startswith("--case") and flag not in ("--case-manifest", "--case-id", "--case-dry-run"):
            raise ValueError("Manifest options require exact flag names, without abbreviations")
    if not any(a.split("=", 1)[0] in ("--case-manifest", "--case-id", "--case-dry-run", "--path-map") for a in argv):
        return None
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for flag in ("case-manifest", "case-id", "tree-pool", "checkpoint", "output"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--path-map", action="append", default=[])
    parser.add_argument("--case-dry-run", action="store_true")
    args, remaining = parser.parse_known_args(argv)
    forbidden = {"--orchard-spec", "--target-asset", "--spec-basket", "--seed", "--fixed", "--episodes", "--task"}
    if any(x.split("=", 1)[0] in forbidden for x in remaining):
        raise ValueError("Manifest owns spec, target, basket, reset, task and episode count; remove conflicting overrides")
    inventory = resolve_inventory(args.case_manifest, args.tree_pool, args.checkpoint, args.path_map, [args.case_id])
    resolved = inventory["cases"][0]
    if not args.case_dry_run:
        require_runtime_admission(resolved)
        return resolved  # Future reviewed admission only; v3 currently always raises.
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(inventory, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return resolved


def quaternion_distance(a, b):
    a, b = vector(a, 4), vector(b, 4)
    na, nb = math.sqrt(sum(x*x for x in a)), math.sqrt(sum(x*x for x in b))
    if abs(na-1) > TOL or abs(nb-1) > TOL:
        raise ValueError("Nonunit xyzw quaternion")
    # Chord distance remains stable near zero and treats q and -q identically.
    a, b = [x/na for x in a], [x/nb for x in b]
    delta = min(math.dist(a, b), math.dist(a, [-x for x in b]))
    return 4 * math.asin(min(1., delta/2))


def wrapped_yaw_distance(a, b):
    return abs(math.atan2(math.sin(a-b), math.cos(a-b)))


def compare_initialization(resolved, measured):
    """Compare supplied measurements only; never fill omitted channels with requests."""
    errors = []
    try:
        finite(measured)
        if measured["sampling_time"] != SAMPLE_TIME:
            errors.append("sampling_time")
        if measured["reset_seed"] != resolved["reset_seed"]:
            errors.append("reset_seed")
        for key in ("manifest_sha256", "request_sha256", "checkpoint_sha256", "spec_sha256", "source_hashes", "asset_hashes"):
            if measured[key] != resolved[key]:
                errors.append(key)
        expected = resolved["requested_state"]
        if measured["arm_reset_noise_rad"] != expected["arm_reset_noise_rad"]:
            errors.append("arm_reset_noise_rad")
        for key in ("target_asset", "tree_instance", "fruit_id", "parent_branch_id"):
            if measured[key] != expected[key]:
                errors.append(key)
        for key in ("tree", "fruit", "base", "basket"):
            if math.dist(vector(measured[key]["position"], 3), expected[key]["position"]) > TOL:
                errors.append(key + ".position")
            if quaternion_distance(measured[key]["orientation_xyzw"], expected[key]["orientation_xyzw"]) > TOL:
                errors.append(key + ".orientation")
        for key in ("anchor", "stem_anchor", "task_stem_anchor"):
            if math.dist(vector(measured[key], 3), expected["anchor"]) > TOL:
                errors.append(key)
        arm = measured["arm"]
        names, q, command, default = (arm[k] for k in ("joint_names", "position", "reset_command", "default_position"))
        if not names or len(names) != len(set(names)) or len(set(map(len, (names, q, command, default)))) != 1:
            raise ValueError("Incomplete arm vectors")
        vector(q, len(names)); vector(command, len(names)); vector(default, len(names))
        if any(abs(a-b) > TOL for a, b in zip(q, command)):
            errors.append("arm.reset_command")
        if any(abs(a-b) > expected["arm_reset_noise_rad"] + TOL for a, b in zip(q, default)):
            errors.append("arm.reset_noise")
        if arm["joint_names"] != measured["expected_joint_names"]:
            errors.append("arm.joint_names")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append("missing_or_invalid_measurement: " + str(exc))
    return dict(passed=not errors, errors=errors, tolerances=dict(position_m=TOL, orientation_rad=TOL, joint_reset_rad=TOL),
                sampling_time=SAMPLE_TIME, runtime_validated=False)


def checked_tree_references(references, expected_path):
    # AddReference normally authors prependedItems, not legacy addedItems.
    # Sim4.5's bundled USD may lack GetAppliedItems even when the standalone
    # environment's USD exposes it. ApplyOperations([]) resolves this authored
    # list-op, including prepend/append/delete ordering, without mutating USD.
    items = []
    if references is not None:
        applied = getattr(references, 'GetAppliedItems', None)
        apply_operations = getattr(references, 'ApplyOperations', None)
        if callable(applied):
            items = applied()
        elif callable(apply_operations):
            items = apply_operations([])
        else:
            raise ValueError('Unsupported USD reference list-op API')
        if items is None:
            raise ValueError('USD reference list-op did not resolve')
    paths = [str(r.assetPath) for r in items]
    if str(Path(expected_path).resolve()) not in [str(Path(p).resolve()) for p in paths]:
        raise ValueError("Live target tree USD reference mismatch")
    return paths


def capture_initialization(env, resolved):
    """Prepared runtime reader, never called by dry run. No writes/physics stepping.

    Tree/branch anchor use the live USD transform of a static tree. Fruit/base,
    basket and stem use runtime rigid-body buffers, not config positions. Arm
    reset command is the actual command issued by reset, not a guessed seed replay.
    IDs are provenance bindings checked against live cfg, not observed fruit tags.
    """
    from pxr import Gf, Usd, UsdGeom
    from harvest_rl.compat import as_torch, canonical_quat

    if env.num_envs != 1:
        raise ValueError("Initialization contract requires one environment")
    origin = as_torch(env.scene.env_origins)[0].tolist()
    def row(value):
        return as_torch(value)[0].detach().cpu().tolist()
    def body(asset):
        return dict(position=[a-b for a, b in zip(row(asset.data.root_pos_w), origin)],
                    orientation_xyzw=row(canonical_quat(as_torch(asset.data.root_quat_w))))
    stage = env.sim.stage if hasattr(env.sim, "stage") else None
    if stage is None:
        import omni.usd
        stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(resolved["tree_prim_path"])
    if not prim.IsValid():
        raise ValueError("Exact target tree prim missing")
    references = prim.GetMetadata("references")
    paths = checked_tree_references(references, resolved["target_usd_path"])
    matrix = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
    transform = Gf.Transform(matrix)
    quaternion = transform.GetRotation().GetQuat()
    tree = dict(position=[float(a)-b for a, b in zip(transform.GetTranslation(), origin)],
                orientation_xyzw=[float(x) for x in quaternion.GetImaginary()] + [float(quaternion.GetReal())])
    if any(abs(float(x)-resolved["tree_scale"]) > TOL for x in transform.GetScale()):
        raise ValueError("Live tree scale mismatch")
    anchor = matrix.Transform(Gf.Vec3d(*resolved["tree_local_anchor"]))
    # Verify identity metadata instead of copying requested labels as measurements.
    metadata = env.cfg.orchard_case
    target = metadata["target_override"]
    expected = resolved["requested_state"]
    if (target["asset_id"], target["tree_instance_id"], target["fruit_id"]) != (
            expected["target_asset"], expected["tree_instance"], expected["fruit_id"]):
        raise ValueError("Runtime configured target binding changed")
    source_hashes = {key: sha256(path) for key, path in resolved["source_paths"].items()}
    asset_hashes = copy.deepcopy(resolved["asset_hashes"])
    for asset in asset_hashes.values():
        for kind in ("canonical", "usd", "manifest"):
            asset[kind+"_sha256"] = sha256(Path(resolved["tree_pool"]) / asset[kind+"_path"])
    stem = body(env._stem)
    # This adapter only admits vertical cached stems; runtime stem rotation must agree.
    if quaternion_distance(stem["orientation_xyzw"], [0, 0, 0, 1]) > TOL:
        raise ValueError("Live stem orientation changed")
    stem_anchor = list(stem["position"])
    stem_anchor[2] += float(env.cfg.fruit.stem_length) / 2
    joint_ids = env.ctrl_joint_ids
    return dict(sampling_time=SAMPLE_TIME,
        reset_seed=env.cfg.seed, arm_reset_noise_rad=env.cfg.arm_reset_noise,
        manifest_sha256=sha256(resolved["manifest_path"]), request_sha256=digest(next(
            c for c in read_json(resolved["manifest_path"])["cases"] if c["case_id"] == resolved["case_id"])),
        checkpoint_sha256=source_hashes["checkpoint_sha256"], spec_sha256=sha256(resolved["spec_path"]),
        source_hashes=source_hashes, asset_hashes=asset_hashes,
        identity_source="live_cfg_binding_and_checked_USD_reference_not_observed_fruit_tags",
        target_asset=target["asset_id"], tree_instance=target["tree_instance_id"], fruit_id=target["fruit_id"],
        parent_branch_id=next(f for f in read_json(Path(resolved["tree_pool"]) /
            asset_hashes[target["asset_id"]]["canonical_path"])["fruits"] if f["id"] == target["fruit_id"])["parent_branch_id"],
        tree=tree, tree_prim_path=str(prim.GetPath()), tree_references=paths,
        fruit=body(env._apple), base=body(env._robot), basket=body(env.scene["basket_floor"]),
        anchor=[float(a)-b for a, b in zip(anchor, origin)], stem_anchor=stem_anchor,
        task_stem_anchor=row(env.stem_anchor),
        expected_joint_names=list(env.cfg.robot.controlled_joints),
        arm=dict(joint_names=list(env.ctrl_joint_names),
            position=row(as_torch(env._robot.data.joint_pos)[:, joint_ids]),
            velocity=row(as_torch(env._robot.data.joint_vel)[:, joint_ids]),
            reset_command=row(env._joint_targets),
            default_position=row(as_torch(env._robot.data.default_joint_pos)[:, joint_ids])),
        all_joint_names=list(env.joint_names), all_joint_position=row(env._robot.data.joint_pos),
        root_linear_velocity=row(env._robot.data.root_lin_vel_w),
        root_angular_velocity=row(env._robot.data.root_ang_vel_w),
        fruit_linear_velocity=row(env._apple.data.root_lin_vel_w))


def record_initialization(capture, resolved, path):
    """Persist measured evidence or the first capture error; reject before action."""
    with Path(path).open("x") as stream:
        try:
            measured = capture()
            verification = compare_initialization(resolved, measured)
            report = dict(case_id=resolved["case_id"], actual_initialized_state=measured,
                          verification=verification)
        except Exception as exc:
            report = dict(case_id=resolved["case_id"], actual_initialized_state=None,
                          verification=dict(passed=False, errors=[f"capture_error: {type(exc).__name__}: {exc}"]))
        # Do not emit nonfinite JSON even when the failing raw measurement has NaNs.
        def serializable(value):
            if isinstance(value, float) and not math.isfinite(value):
                return {"invalid_nonfinite": repr(value)}
            if isinstance(value, dict):
                return {k: serializable(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [serializable(v) for v in value]
            return value
        json.dump(serializable(report), stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not report["verification"]["passed"]:
        raise ValueError(f"Requested/actual initialization mismatch: {report['verification']['errors']}")
    return report["actual_initialized_state"]
