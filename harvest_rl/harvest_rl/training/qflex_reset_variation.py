"""Shared explicit reset scenarios; no implicit simulator or policy RNG sampling."""
import copy
import hashlib
import json
import math
from pathlib import Path
import random


POLICY = dict(schema="qflex_reset_variation_v1", arm_rad=.02, hand_rad=.01,
              base_xy_m=.01, yaw_deg=1., stem_relative=.10, stem_min_n=14., stem_max_n=23.)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def validate_scenario(case, review, asset, scenario):
    if scenario["case_id"] != case["case_id"] or scenario["parent_case_sha256"] != digest(case):
        raise ValueError("Scenario substituted its parent case")
    if type(scenario["reset_seed"]) is not int or not 0 <= scenario["reset_seed"] < 2**32:
        raise ValueError("Explicit scenario reset seed required")
    home = review["initial_case"]["joint_positions"]
    joints = scenario["joint_positions"]
    if set(joints) != set(home):
        raise ValueError("Scenario joint names changed")
    for name, q in joints.items():
        limit = POLICY["hand_rad"] if name.startswith("left_hand_") else POLICY["arm_rad"] if name.startswith("left_") and any(x in name for x in ("shoulder","elbow","wrist")) else 0.
        if not math.isfinite(q) or abs(q-home[name]) > limit+1e-10:
            raise ValueError("Out-of-bounds joint variation: "+name)
    position = scenario["position_m"]
    nominal = review["robot_stance"]["position_m"]
    if len(position)!=3 or any(not math.isfinite(x) for x in position) or any(abs(position[i]-nominal[i]) > (POLICY["base_xy_m"] if i<2 else 0.)+1e-10 for i in range(3)):
        raise ValueError("Out-of-bounds base variation")
    q=review["robot_stance"]["orientation_xyzw"]
    yaw=math.degrees(2*math.atan2(q[2],q[3]))
    if not math.isfinite(scenario["yaw_deg"]) or abs((scenario["yaw_deg"]-yaw+180)%360-180)>POLICY["yaw_deg"]+1e-10:
        raise ValueError("Out-of-bounds yaw variation")
    strengths=scenario["stem_break_forces_n"]
    if set(strengths)!={r["target_id"] for r in asset["inventory"]}:
        raise ValueError("Scenario stem inventory changed")
    for row in asset["inventory"]:
        nominal=row["fruit"]["stem_break_force"]
        value=strengths[row["target_id"]]
        lo=max(POLICY["stem_min_n"],nominal*(1-POLICY["stem_relative"]))
        hi=min(POLICY["stem_max_n"],nominal*(1+POLICY["stem_relative"]))
        if not math.isfinite(value) or not lo-1e-10 <= value <= hi+1e-10:
            raise ValueError("Out-of-bounds stem strength")
    screen=scenario["screen"]
    if screen["samples"]<33 or not screen["path_clear"] or screen["minimum_wood_gap_m"]<=0 or screen["minimum_hand_basket_gap_m"]<=0:
        raise ValueError("Unscreened reset scenario")


def load_bank(manifest, *, require_native=True):
    ref=manifest.get("reset_variation")
    if ref is None:
        return None
    raw=Path(ref["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ref["sha256"]:
        raise ValueError("Reset scenario bank changed")
    bank=json.loads(raw)
    if bank["policy"]!=POLICY or set(bank["cases"])!={c["case_id"] for c in manifest["cases"]}:
        raise ValueError("Reset bank policy or cases changed")
    for case in manifest["cases"]:
        review=json.loads(Path(case["native"]["review_path"]).read_text())
        asset=json.loads(Path(case["native"]["asset_manifest_path"]).read_text())
        rows=bank["cases"][case["case_id"]]
        if not rows or len({s["scenario_id"] for s in rows})!=len(rows):
            raise ValueError("Empty or duplicate reset scenarios")
        for row in rows:
            validate_scenario(case,review,asset,row)
    if require_native:
        sources=ref.get("runtime_sources",{})
        if not sources:
            raise ValueError("Frozen reset runtime sources required")
        for path,expected in sources.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
                raise ValueError("Reset runtime source changed")
        probes=bank.get("native_probes",[])
        if {p["split"] for p in probes}!={"train","validation","test"}:
            raise ValueError("Representative native reset probes required in each split")
        for p in probes:
            raw=Path(p["path"]).read_bytes()
            record=json.loads(raw)
            matches=[s for c in manifest["cases"] if c["split"]==p["split"] for s in bank["cases"][c["case_id"]] if s["scenario_id"]==record.get("scenario_id")]
            if (hashlib.sha256(raw).hexdigest()!=p["sha256"] or record["status"]!="reset_variation_probe_passed"
                    or len(matches)!=1 or record["scenario_sha256"]!=digest(matches[0])):
                raise ValueError("Missing or changed native reset evidence")
            for prefix in ("measured_parameters","setup_result"):
                data=Path(record[prefix+"_path"]).read_bytes()
                if hashlib.sha256(data).hexdigest()!=record[prefix+"_sha256"]:
                    raise ValueError("Native reset proof bytes changed")
            measured=json.loads(Path(record["measured_parameters_path"]).read_text())
            if measured["scenario"]!=matches[0] or any(abs(measured["measured_stem_break_forces_n"][fid]-value)>1e-4
                    for fid,value in matches[0]["stem_break_forces_n"].items()):
                raise ValueError("Native stem request and measurements differ")
            setup=json.loads(Path(record["setup_result_path"]).read_text())
            if (setup["status"]!="setup_passed_not_admitted" or setup["reset_seed"]!=matches[0]["reset_seed"]
                    or setup["case_id"]!=matches[0]["case_id"] or not setup["contacts_complete"]
                    or setup["safety_unsafe_collision"] or setup["safety_fallen"] or not setup["target_attached"]):
                raise ValueError("Native reset probe did not pass safety and identity checks")
    return bank


def choose_training(bank, case_id, visit, schedule_seed):
    rows=bank["cases"][case_id]
    order=list(range(len(rows)))
    random.Random(f"qflex-reset:{schedule_seed}:{case_id}:{visit//len(rows)}").shuffle(order)
    return rows[order[visit%len(rows)]]


def resolve_inputs(case, scenario):
    review=json.loads(Path(case["native"]["review_path"]).read_text())
    asset=json.loads(Path(case["native"]["asset_manifest_path"]).read_text())
    if scenario is None:
        return review,asset,case["reset_seed"]
    validate_scenario(case,review,asset,scenario)
    review=copy.deepcopy(review)
    asset=copy.deepcopy(asset)
    review["initial_case"]["joint_positions"]=dict(scenario["joint_positions"])
    yaw=scenario["yaw_deg"]
    angle=math.radians(yaw)/2
    review["robot_stance"].update(position_m=scenario["position_m"],
        orientation_xyzw=[0.,0.,math.sin(angle),math.cos(angle)],policy_frame_yaw_deg=90-yaw)
    for row in asset["inventory"]:
        row["fruit"]["stem_break_force"]=scenario["stem_break_forces_n"][row["target_id"]]
    review["reset_variation"]=scenario
    return review,asset,scenario["reset_seed"]
