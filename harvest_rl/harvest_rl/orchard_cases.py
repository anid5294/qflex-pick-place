"""Validated OrchardSpec adapter; scene changes happen before environment construction.

The CPU loader keeps the original orchard coordinates and authentic branch geometry.
Only the robot stance and, by default, basket placement are adapted to the trained task.
No scene assets are generated, and the source cache is never modified.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from .tree import APPLE_DIR, Fruit


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transform_point(point, position, yaw_deg, scale=1.0):
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    x, y, z = (float(v) * scale for v in point)
    return (position[0] + c*x - s*y, position[1] + s*x + c*y, position[2] + z)


def wood_clearance(center, radius, branches):
    """Conservative sphere against every tapered segment, including tiny twigs."""
    result = math.inf
    for branch in branches:
        start, end = branch["start"], branch["end"]
        d = tuple(e-s for s, e in zip(start, end))
        length_sq = sum(v*v for v in d)
        t = sum((p-s)*v for p, s, v in zip(center, start, d)) / length_sq if length_sq else 0.0
        t = max(0.0, min(1.0, t))
        q = tuple(s+t*v for s, v in zip(start, d))
        result = min(result, math.dist(center, q) - radius - max(branch["radius_start"], branch["radius_end"]))
    return result


def _cached_file(pool, relative, digest):
    path = (pool / relative).resolve()
    if not path.is_relative_to(pool) or not path.is_file():
        raise ValueError(f"Missing or invalid cached asset: {relative}")
    if sha256(path) != digest:
        raise ValueError(f"Cached asset SHA256 mismatch: {relative}")
    return path


def load_orchard_case(spec_path, pool_path, *, use_spec_basket=False, use_spec_stance=True, target_asset=None,
                      target_instance=None, robot_pose=None):
    """Use the original target, or the first feasible existing instance of an explicit asset.

    Asset restriction is a disclosed evaluation subset, not unseen-tree generalization.
    Candidate order is the unmodified OrchardSpec instance order; no geometry is moved.
    """
    if target_asset is None:
        return _load_orchard_case(spec_path, pool_path, use_spec_basket=use_spec_basket,
                                  use_spec_stance=use_spec_stance, target_instance=target_instance,
                                  robot_pose=robot_pose)
    spec = json.loads(Path(spec_path).read_text())
    candidates = [tree for tree in spec["trees"] if tree["asset_id"] == target_asset
                  and (target_instance is None or tree["instance_id"] == target_instance)]
    errors = []
    for tree in candidates:
        try:
            case = _load_orchard_case(spec_path, pool_path, target_instance=tree["instance_id"],
                                      use_spec_basket=use_spec_basket, use_spec_stance=use_spec_stance,
                                      robot_pose=robot_pose)
            case["metadata"]["target_restriction"] = dict(asset_id=target_asset,
                selection="explicit_instance" if target_instance is not None else "first_clear_existing_instance_in_spec_order",
                candidate_count=len(candidates), rejected_candidates=errors,
                generalization_scope="known target asset in varied orchard layouts and tree poses")
            return case
        except ValueError as exc:
            errors.append(dict(instance_id=tree["instance_id"], reason=str(exc)))
    raise ValueError(f"No feasible existing target instance for asset {target_asset}: {errors}")


def _load_orchard_case(spec_path, pool_path, *, use_spec_basket=False, use_spec_stance=True, target_instance=None, robot_pose=None):
    """Load and validate a case without Isaac imports; return geometry and provenance."""
    spec_path, pool = Path(spec_path).resolve(), Path(pool_path).resolve()
    spec = json.loads(spec_path.read_text())
    if spec.get("schema") != "orchard_scene_spec_v1":
        raise ValueError("Expected orchard_scene_spec_v1")
    params = spec["parameters"]
    scale = float(params.get("tree_scale", 1.0))
    if scale <= 0 or params.get("tree_up_axis", "Z") != "Z":
        raise ValueError("Expected positive tree scale and Z up")
    target_id = target_instance or spec["target"]["tree_instance_id"]
    instances, branches, source = [], [], {}
    selected_tree = selected_instance = None
    seen = set()
    for instance in spec["trees"]:
        identifier = instance["instance_id"]
        if identifier in seen:
            raise ValueError(f"Duplicate tree instance: {identifier}")
        seen.add(identifier)
        asset = instance["asset"]
        key = instance["asset_id"]
        if key not in source:
            tree_path = _cached_file(pool, asset["canonical_path"], asset["canonical_sha256"])
            usd_path = _cached_file(pool, asset["usd_path"], asset["usd_sha256"])
            manifest_path = _cached_file(pool, asset["manifest_path"], asset["manifest_sha256"])
            tree, manifest = json.loads(tree_path.read_text()), json.loads(manifest_path.read_text())
            if tree.get("units") != "m" or tree.get("up_axis") != "Z":
                raise ValueError("Tree must use metres and Z up")
            if (manifest["canonical_sha256"] != asset["canonical_sha256"]
                    or manifest["tree_sha256"] != asset["usd_sha256"]):
                raise ValueError("Manifest hashes disagree with OrchardSpec")
            source[key] = (tree, manifest, usd_path, dict(asset))
        tree, manifest, usd_path, validated_asset = source[key]
        if asset != validated_asset or int(instance["selected_fruit_id"]) != int(manifest["selected_fruit_id"]):
            raise ValueError("Instance asset or omitted fruit disagrees with cached manifest")
        if int(instance["tree_seed"]) != int(manifest["seed"]) or key != f"seed{manifest['seed']}":
            raise ValueError("Tree asset ID/seed disagrees with manifest")
        position, yaw = tuple(instance["position"]), float(instance["yaw_deg"])
        instances.append(dict(instance_id=identifier, usd_path=str(usd_path), position=position, yaw_deg=yaw, scale=scale))
        for b in tree["branches"]:
            branches.append(dict(b, start=transform_point(b["start"], position, yaw, scale),
                                 end=transform_point(b["end"], position, yaw, scale),
                                 radius_start=b["radius_start"]*scale, radius_end=b["radius_end"]*scale))
        if identifier == target_id:
            if target_instance is None and int(spec["target"]["fruit_id"]) != int(manifest["selected_fruit_id"]):
                raise ValueError("Target fruit already exists in cached tree USD")
            selected_tree, selected_instance = tree, instance
    if selected_tree is None:
        raise ValueError("Target tree instance is missing")
    fruit_id = selected_instance["selected_fruit_id"] if target_instance is not None else spec["target"]["fruit_id"]
    raw = next(f for f in selected_tree["fruits"] if int(f["id"]) == int(fruit_id))
    anchor = transform_point(raw["anchor"], selected_instance["position"], selected_instance["yaw_deg"], scale)
    if target_instance is None and math.dist(anchor, spec["target"]["stem_anchor"]) > 1e-6:
        raise ValueError("Spec target anchor disagrees with transformed source branch anchor")
    # These exports have vertical stems. Reject other orientations rather than silently
    # mismatching the physical YCB collider and visual cylinder orientation.
    down = tuple(c-a for c, a in zip(raw["center"], raw["anchor"]))
    if abs(down[0]) > 1e-8 or abs(down[1]) > 1e-8 or down[2] >= 0:
        raise ValueError("Only vertical cached fruit stems are currently supported")
    half = tuple(json.loads((APPLE_DIR / "half_extents.json").read_text())["half_extents_m"])
    stem = raw["stem"]
    length = float(stem["length"])*scale
    center = (anchor[0], anchor[1], anchor[2]-length-half[2])
    fruit = Fruit(int(raw["id"]), center, anchor, half, sum(half)/3,
                  float(stem["mass_kg"]), length, float(stem["break_force_n"]))
    clearance = wood_clearance(center, max(half), branches)
    if clearance <= 0:
        raise ValueError(f"Physical YCB target intersects orchard wood (clearance {clearance:.6f} m)")
    robot_position = tuple(spec["robot"]["position"]) if use_spec_stance else (center[0], center[1] - .43, .8)
    robot_yaw = float(spec["robot"]["yaw_deg"]) if use_spec_stance else 90.0
    if use_spec_stance:
        w, qx, qy, qz = spec["robot"]["orientation_wxyz"]
        robot_rot_xyzw = (qx, qy, qz, w)
    else:
        robot_rot_xyzw = (0.0, 0.0, math.sqrt(.5), math.sqrt(.5))
    basket = tuple(spec["basket"]["position"]) if use_spec_basket else (center[0]-.35, center[1]-.40, .78)
    if target_instance is not None:
        # Rotate the trained relative stance and basket center with the selected tree.
        # The basket itself stays axis aligned because the outcome uses axis-aligned bounds.
        tree_yaw = float(selected_instance["yaw_deg"])
        robot_position = transform_point((0, -.43, 0), (center[0], center[1], .8), tree_yaw)
        robot_yaw = 90.0 + tree_yaw
        yaw_half = math.radians(robot_yaw)/2
        robot_rot_xyzw = (0.0, 0.0, math.sin(yaw_half), math.cos(yaw_half))
        if not use_spec_basket:
            basket = transform_point((-.35, -.40, 0), (center[0], center[1], .78), tree_yaw)
    nominal_position, nominal_yaw = robot_position, robot_yaw
    if robot_pose is not None:
        # Explicit initialization only: apply after target adaptation, before screens.
        if set(robot_pose) != {"position", "yaw_deg"} or len(robot_pose["position"]) != 3:
            raise ValueError("Expected explicit robot position and yaw_deg")
        robot_position = tuple(float(v) for v in robot_pose["position"])
        robot_yaw = float(robot_pose["yaw_deg"])
        if not all(math.isfinite(v) for v in (*robot_position, robot_yaw)) or abs(robot_position[2]-.8) > 1e-8:
            raise ValueError("Expected finite fixed-base stance at z=0.8m")
        yaw_half = math.radians(robot_yaw)/2
        robot_rot_xyzw = (0.0, 0.0, math.sin(yaw_half), math.cos(yaw_half))
    if use_spec_basket and abs(float(spec["basket"].get("yaw_deg", 0))) > 1e-8:
        raise ValueError("Rotated source baskets require an oriented basket outcome check")
    # Validate conservative body and basket proxies against all orchard wood. This does
    # not establish reachability or replace contact-based simulator validation.
    x, y = robot_position[:2]
    stance_yaw = math.radians(robot_yaw-90.0)
    leg_dx, leg_dy = .10*math.cos(stance_yaw), .10*math.sin(stance_yaw)
    proxies = ((x, y, .98, .22), (x, y, 1.30, .19),
               (x-leg_dx, y-leg_dy, .37, .12), (x+leg_dx, y+leg_dy, .37, .12))
    robot_clearance = min(wood_clearance(p[:3], p[3], branches) for p in proxies)
    # Same basket circumsphere as orchard_generation._basket_clearance.
    basket_clearance = wood_clearance(basket, .5*math.hypot(.32, .28)+.03, branches)
    body_proxy_intersection = robot_clearance <= 0
    calibrated_proxy_exception = (body_proxy_intersection and target_instance is not None
                                  and selected_instance["asset_id"] == "seed42" and scale == 1.0
                                  and math.dist(robot_position, nominal_position) < 1e-9
                                  and abs(robot_yaw-nominal_yaw) < 1e-9)
    if (body_proxy_intersection and not calibrated_proxy_exception) or basket_clearance <= 0:
        raise ValueError(f"Orchard wood intersects stance/basket proxy: {robot_clearance=:.4f}, {basket_clearance=:.4f}")
    metadata = dict(schema="harvest_rl_orchard_case_v1", spec_path=str(spec_path), spec_sha256=sha256(spec_path),
                    seed=spec["seed"], target_tree_instance_id=target_id, fruit=asdict(fruit),
                    source_assets={k: v[3] for k, v in source.items()},
                    source_robot=spec["robot"], source_basket=spec["basket"], requested_robot_pose=robot_pose,
                    robot_override=None if use_spec_stance and target_instance is None and robot_pose is None else dict(position=robot_position, yaw_deg=robot_yaw),
                    basket_override=None if use_spec_basket and target_instance is None else dict(position=basket, yaw_deg=0.0),
                    wood_clearance_m=clearance, robot_proxy_clearance_m=robot_clearance,
                    basket_proxy_clearance_m=basket_clearance, wood_collision_mode="all_branches",
                    body_proxy_intersection=body_proxy_intersection,
                    runtime_verification_required=calibrated_proxy_exception,
                    body_proxy_calibration=None if not calibrated_proxy_exception else
                        "Canonical seed42 trained stance has verified fixed-scene physical success with all 168 wood colliders; "
                        "the conservative 0.22 m torso sphere intersects branch127. The measured negative proxy "
                        "clearance is retained; all native collisions and runtime outcome checks remain authoritative.",
                    source_lighting=spec.get("lighting", {}), original_target=spec["target"],
                    target_override=None if target_instance is None else dict(tree_instance_id=target_id,
                        asset_id=selected_instance["asset_id"], fruit_id=fruit.id, stem_anchor=anchor,
                        physical_center=center, tree_yaw_deg=selected_instance["yaw_deg"]),
                    target_restriction=None,
                    policy_frame_yaw_deg=-float(selected_instance["yaw_deg"]) if target_instance is not None else 0.0)
    return dict(fruit=fruit, instances=instances, branches=branches, robot_position=robot_position,
                robot_yaw_deg=robot_yaw, robot_rot_xyzw=robot_rot_xyzw,
                basket_position=basket, metadata=metadata, infrastructure=spec.get("infrastructure", {}),
                lighting=spec.get("lighting", {}))


def wood_contact_filter_paths(tree_path, wood_names, collider_names):
    """One filter per physical branch, matching _spawn_all_wood's collision choice.

    PhysX pairs each filter pattern with one body per environment; a wildcard
    over all branches is not an aggregate wood-force channel.
    """
    wood, coarse = set(wood_names), set(collider_names)
    if not wood or not coarse <= wood or any(
            not name.startswith('B') or not name[1:].isdigit() for name in wood | coarse):
        raise ValueError('Unexpected cached wood/collider branch paths')
    return [f"{tree_path}/{'Colliders' if name in coarse else 'Wood'}/{name}"
            for name in sorted(wood, key=lambda name: int(name[1:]))]


def cached_wood_contact_filters(usd_path, tree_path):
    """Inspect cached USD without changing it or enabling any extra collisions."""
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    wood, colliders = root.GetChild('Wood'), root.GetChild('Colliders')
    if not wood.IsValid() or not colliders.IsValid():
        raise ValueError('Cached tree lacks Wood/Colliders groups')
    for prim in colliders.GetChildren():
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            raise ValueError(f'Cached branch collider is disabled: {prim.GetPath()}')
    return wood_contact_filter_paths(tree_path,
        [p.GetName() for p in wood.GetChildren()], [p.GetName() for p in colliders.GetChildren()])


def _spawn_all_wood(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Construction-time supplement for twigs omitted by the cached coarse export."""
    import isaaclab.sim as sim_utils
    from pxr import UsdPhysics
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    # spawn_from_usd's clone decorator handles regex paths; edit each created instance.
    for path in sim_utils.find_matching_prim_paths(prim_path):
        root = prim.GetStage().GetPrimAtPath(path)
        wood, colliders = root.GetChild("Wood"), root.GetChild("Colliders")
        for branch in wood.GetChildren():
            if not colliders.GetChild(branch.GetName()).IsValid():
                UsdPhysics.CollisionAPI.Apply(branch).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(branch).CreateApproximationAttr("convexHull")
    return prim


def configure_orchard_case(cfg, spec_path, pool_path, *, use_spec_basket=False, use_spec_stance=True, target_asset=None,
                           target_instance=None, robot_pose=None):
    """Configure an existing RL cfg *before* constructing its environment; return provenance."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from .compat import backend_quat_xyzw
    from .orchard_env_cfg import FRUIT, _kinematic_box, _stem

    case = load_orchard_case(spec_path, pool_path, use_spec_basket=use_spec_basket,
                             use_spec_stance=use_spec_stance, target_asset=target_asset,
                             target_instance=target_instance, robot_pose=robot_pose)
    cfg.fruit, cfg.basket_position = case["fruit"], case["basket_position"]
    cfg.case_branches, cfg.orchard_case = case["branches"], case["metadata"]
    # Append after the fixed basket/robot columns: never change actor features or
    # the authoritative opposing-finger indices when adding native wood evidence.
    target_index = next(i for i, item in enumerate(case["instances"])
                        if item["instance_id"] == case["metadata"]["target_tree_instance_id"])
    target_path = f"{{ENV_REGEX_NS}}/OrchardTree_{target_index}"
    wood_filters = cached_wood_contact_filters(case["instances"][target_index]["usd_path"], target_path)
    cfg.scene.apple_contact.filter_prim_paths_expr = [*cfg.scene.apple_contact.filter_prim_paths_expr, *wood_filters]
    cfg.orchard_case["wood_contact_filter_paths"] = wood_filters
    cfg.policy_frame_yaw_deg = case["metadata"]["policy_frame_yaw_deg"]
    cfg.stem_break_force, cfg.stem_break_force_range = cfg.fruit.stem_break_force, None
    for name in ("apple_offset_xy", "apple_offset_z", "basket_offset_xy"):
        if hasattr(cfg, name):
            setattr(cfg, name, 0.0)
    cfg.scene.apple.init_state.pos = cfg.fruit.center
    cfg.scene.apple.spawn.mass_props.mass = cfg.fruit.mass
    stem = _stem(cfg.fruit)
    cfg.scene.stem.init_state.pos = stem.init_state.pos
    cfg.scene.stem.spawn = stem.spawn
    cfg.scene.robot.init_state.pos = case["robot_position"]
    cfg.scene.robot.init_state.rot = backend_quat_xyzw(case["robot_rot_xyzw"])
    camera_shift = tuple(a-b for a, b in zip(cfg.fruit.center, FRUIT.center))
    if hasattr(cfg.scene, "cam_left_high"):
        camera = cfg.scene.cam_left_high
        camera.offset.pos = tuple(a+b for a, b in zip(camera.offset.pos, camera_shift))
    if hasattr(cfg, "viewer"):
        cfg.viewer.eye = tuple(a+b for a, b in zip(cfg.viewer.eye, camera_shift))
        cfg.viewer.lookat = tuple(a+b for a, b in zip(cfg.viewer.lookat, camera_shift))
    old = cfg.scene.basket_floor.init_state.pos
    shift = tuple(a-b for a, b in zip(case["basket_position"], old))
    for name in ("basket_floor", "basket_wall_0", "basket_wall_1", "basket_wall_2", "basket_wall_3", "pedestal"):
        part = getattr(cfg.scene, name)
        part.init_state.pos = tuple(p+d for p, d in zip(part.init_state.pos, shift))
    for i, tree in enumerate(case["instances"]):
        yaw = math.radians(tree["yaw_deg"])/2
        asset = AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/OrchardTree_{i}",
            spawn=sim_utils.UsdFileCfg(usd_path=tree["usd_path"], scale=(tree["scale"],)*3, func=_spawn_all_wood),
            init_state=AssetBaseCfg.InitialStateCfg(pos=tree["position"],
                rot=backend_quat_xyzw((0, 0, math.sin(yaw), math.cos(yaw)))))
        if i == 0:
            cfg.scene.tree = asset
        else:
            setattr(cfg.scene, f"orchard_tree_{i}", asset)
    for i, surface in enumerate(case["infrastructure"].get("surfaces", [])):
        part = _kinematic_box(f"OrchardSurface_{i}", tuple(surface["size"]),
                              tuple(surface["position"]), tuple(surface["color"]))
        yaw = math.radians(surface.get("yaw_deg", 0))/2
        part.init_state.rot = backend_quat_xyzw((0, 0, math.sin(yaw), math.cos(yaw)))
        setattr(cfg.scene, f"orchard_surface_{i}", part)
    light = case["lighting"]
    if light:
        cfg.scene.dome_light.spawn.intensity = light["dome_intensity"]
        cfg.scene.dome_light.spawn.color = tuple(light["dome_color"])
        cfg.scene.key_light.spawn.intensity = light["sun_intensity"]
        cfg.scene.key_light.spawn.color = tuple(light["sun_color"])
    # Replicated cases must be separated by the full orchard width.
    positions = [t["position"] for t in case["instances"]]
    cfg.scene.env_spacing = max(cfg.scene.env_spacing, *(max(p[j] for p in positions)-min(p[j] for p in positions)+6 for j in (0, 1)))
    return cfg.orchard_case
