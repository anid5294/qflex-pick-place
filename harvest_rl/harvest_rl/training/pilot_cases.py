"""Pure, fail-closed four-case policy recovery binding; never launches physics.

This adds a known-target recovery screen, not diversity admission. Original v3
requests and stopped groups are immutable. Admission is separate reviewed data.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path


def _contract():
    path = Path(__file__).resolve().parents[1] / "case_manifest.py"
    spec = importlib.util.spec_from_file_location("_pilot_case_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C = _contract()
ROOT = Path(__file__).resolve().parents[3]
RECOVERY_REPORT = ROOT / "outputs/harvest_delivery_20261023/evidence/orchard404.json"
RECOVERY_SHA256 = "f3f9d27b985af4912c95f17d325081098b70169761c9477b6c46a3831537fe55"
COMPARISON_IDS = ("anchor_1001", "anchor_303", "anchor_202", "recovery_404")
B_FLAGS = dict(hybrid_transfer=True, bounded_transfer=True, branch_aware_transfer=True,
               upright_transfer=True, learned_grasp_governor=True, contact_retention=False,
               secure_grasp=False, contact_ik=False, planned_grasp=False,
               learned_contact_clutch=False, learned_grasp_prealign=False,
               grasp_handoff=False, learned_retention=False)
COLLECTION_RESET_PROTOCOL = dict(first_seed=10000000, increment_per_rollout=1,
                                 arm_reset_noise_rad=0.1,
                                 comparison_resets_excluded=True,
                                 actual_initialization_check_before_each_action_prefix=True)


def _recovery(tree_pool, checkpoint, path_maps, template):
    C.checked(RECOVERY_REPORT, RECOVERY_SHA256)
    report = C.read_json(RECOVERY_REPORT)
    metadata = report["orchard_case"]
    if report["seed"] != 45 or report["checkpoint_sha256"] != C.sha256(checkpoint):
        raise ValueError("Recovery reset/checkpoint changed")
    if report["episodes"][0]["outcome"] != "detached_without_sustained_grasp":
        raise ValueError("Recovery is not the predeclared failed development case")
    if any(report.get(k) != v for k, v in B_FLAGS.items()):
        raise ValueError("Historical recovery used different B flags")
    spec_path = C.mapped_path(metadata["spec_path"], path_maps)
    C.checked(spec_path, metadata["spec_sha256"])
    request = dict(target_asset="seed42", target_instance=metadata["target_tree_instance_id"],
                   robot_pose=metadata["robot_override"], use_spec_basket=False)
    loaded = C.orchard_adapter().load_orchard_case(spec_path, tree_pool, **request)
    for key in ("fruit", "robot_override", "basket_override", "source_assets", "policy_frame_yaw_deg"):
        if json.loads(json.dumps(loaded["metadata"][key])) != metadata[key]:
            raise ValueError(f"Historical recovery geometry changed: {key}")
    spec_data = C.read_json(spec_path)
    tree_index = next(i for i, t in enumerate(loaded["instances"])
                      if t["instance_id"] == request["target_instance"])
    instance = next(t for t in spec_data["trees"] if t["instance_id"] == request["target_instance"])
    tree = C.read_json(Path(tree_pool) / instance["asset"]["canonical_path"])
    fruit = next(f for f in tree["fruits"] if f["id"] == metadata["fruit"]["id"])
    if instance["asset_id"] != "seed42" or instance["selected_fruit_id"] != fruit["id"]:
        raise ValueError("Recovery target/omitted fruit changed")
    result = copy.deepcopy(template)
    result.update(case_id="recovery_404", layout=404, reset_seed=45,
                  spec_path=str(spec_path), spec_sha256=metadata["spec_sha256"],
                  frozen_adapter_request=request, asset_hashes=metadata["source_assets"],
                  tree_prim_path=f"/World/envs/env_0/OrchardTree_{tree_index}",
                  target_usd_path=loaded["instances"][tree_index]["usd_path"],
                  tree_scale=loaded["instances"][tree_index]["scale"],
                  tree_local_anchor=fruit["anchor"], actual_initialized_state=None,
                  eligibility="incomplete", eligibility_note="Historical failed recovery case; independent native admission still required")
    result["requested_state"] = dict(
        tree=C.pose(instance["position"], instance["yaw_deg"]),
        fruit=C.pose(metadata["fruit"]["center"], 0), anchor=metadata["fruit"]["anchor"],
        base=C.pose(loaded["robot_position"], loaded["robot_yaw_deg"]),
        basket=C.pose(loaded["basket_position"], 0), arm_reset_noise_rad=0.1,
        target_asset="seed42", tree_instance=request["target_instance"],
        fruit_id=fruit["id"], parent_branch_id=fruit["parent_branch_id"])
    result["request_sha256"] = C.digest(dict(
        historical_report_sha256=RECOVERY_SHA256, request=request, reset_seed=45,
        requested_state=result["requested_state"], spec_sha256=result["spec_sha256"]))
    result["historical_report_sha256"] = RECOVERY_SHA256
    return result


def resolve_pilot_cases(request_path, tree_pool, checkpoint, path_maps=()):
    """Resolve exact bytes/configuration only; actual state remains unmeasured."""
    inventory = C.resolve_inventory(request_path, tree_pool, checkpoint, path_maps,
                                    case_ids=COMPARISON_IDS[:3])
    resolved = inventory["cases"]
    resolved.append(_recovery(tree_pool, checkpoint, path_maps, resolved[0]))
    rows = []
    for case_id in COMPARISON_IDS:
        case = next(c for c in resolved if c["case_id"] == case_id)
        rows.append(dict(case_id=case_id, kind="orchard", role="recovery" if case_id == "recovery_404" else "anchor",
                         reset_seed=case["reset_seed"], spec_path=case["spec_path"],
                         spec_sha256=case["spec_sha256"], adapter_request=case["frozen_adapter_request"],
                         initialization_contract=case, eligibility="incomplete",
                         actual_initialized_state=None))
    result = dict(schema="pilot_case_binding_v1", cases=rows,
                  comparison_case_ids=list(COMPARISON_IDS), path_maps=list(path_maps),
                  parent_hashes=dict(frozen_v3=C.sha256(request_path),
                                     historical_recovery_report=RECOVERY_SHA256,
                                     original_checkpoint=C.sha256(checkpoint)),
                  frozen_transfer_flags=B_FLAGS.copy(),
                  collection_reset_protocol=COLLECTION_RESET_PROTOCOL.copy(),
                  collection_population_status="NOT_ADMITTED; collection resets must be predeclared separately from comparison resets",
                  final_evaluation_excluded=True, diversity_gate_complete=False)
    result["binding_sha256"] = C.digest(result)
    return result


def require_runtime_cases(binding, admission_path, *, training_protocol=None):
    """Require reviewed native eligibility + sensor + measured init for every case.

    No code path creates admission. Evidence paths must be absolute and hashed;
    measurement acceptance reuses M0's 1e-5 contract, not a claimed boolean.
    """
    unsigned = {k: v for k, v in binding.items() if k != "binding_sha256"}
    if C.digest(unsigned) != binding["binding_sha256"]:
        raise ValueError("Pilot binding changed")
    if not admission_path:
        raise ValueError("Runtime blocked: reviewed eligibility admission is absent")
    admission = C.read_json(admission_path)
    if (admission.get("schema") != "reviewed_pilot_case_admission_v1" or
            admission.get("binding_sha256") != binding["binding_sha256"] or
            not admission.get("human_review_reference")):
        raise ValueError("Missing or mismatched reviewed admission")
    if training_protocol is None:
        if admission.get("collection_reset_protocol") != binding["collection_reset_protocol"]:
            raise ValueError("Collection reset/noise protocol has not been reviewed")
    else:
        spec = importlib.util.spec_from_file_location('_pilot_collection_protocol',
            Path(__file__).with_name('collection_protocol.py'))
        api = importlib.util.module_from_spec(spec); spec.loader.exec_module(api)
        api.require_collection_protocol(training_protocol)
        if admission.get('collection_protocol') != training_protocol:
            raise ValueError('Episode-continuous training protocol has not been reviewed')
    sensor_spec = importlib.util.spec_from_file_location("_pilot_sensor_admission",
        Path(__file__).with_name("calibration_admission.py"))
    sensor_admission = importlib.util.module_from_spec(sensor_spec)
    sensor_spec.loader.exec_module(sensor_admission)
    sensor_admission.require_verified_calibration(admission["sensor_calibration"])
    records = admission["cases"]
    expected_ids = set(COMPARISON_IDS)
    if binding.get('schema') in ('diverse_acquisition_binding_v1','diverse_acquisition_binding_v2'):
        spec = importlib.util.spec_from_file_location('_diverse_case_admission',
            Path(__file__).with_name('diverse_acquisition_cases.py'))
        diverse = importlib.util.module_from_spec(spec); spec.loader.exec_module(diverse)
        diverse.validate_binding(binding)
        expected_ids = {c['case_id'] for c in binding['cases']}
    if len(records) != len(binding["cases"]) or {r["case_id"] for r in records} != expected_ids:
        raise ValueError("Admission cases differ from frozen training/comparison cohort")
    for case in binding["cases"]:
        contract = case["initialization_contract"]
        C.checked(case["spec_path"], case["spec_sha256"])
        for key, source in contract["source_paths"].items():
            C.checked(source, contract["source_hashes"][key])
        for asset in contract["asset_hashes"].values():
            for kind in ("canonical", "usd", "manifest"):
                C.checked(Path(contract["tree_pool"]) / asset[kind + "_path"], asset[kind + "_sha256"])
        record = next(r for r in records if r["case_id"] == case["case_id"])
        if record.get("eligibility") != "reviewed_eligible" or not record.get("native_collision_and_stability_passed") is True:
            raise ValueError("Native eligibility incomplete")
        native_path = C.mapped_path(record["native_eligibility_path"], ())
        C.checked(native_path, record["native_eligibility_sha256"])
        native = C.read_json(native_path)
        if admission.get("eligibility_protocol") == "finite_native_reset_geometric_approach_v1":
            spec=importlib.util.spec_from_file_location('_pilot_model_scope',Path(__file__).with_name('model_scope_admission.py'))
            model_scope=importlib.util.module_from_spec(spec);spec.loader.exec_module(model_scope)
            model_scope.require_record(native,contract)
        elif (native.get("case_id") != case["case_id"] or
                native.get("request_sha256") != contract["request_sha256"] or
                any(native.get(k) is not True for k in
                    ("reset_collision_free", "approach_collision_free", "fixed_base_stable"))):
            raise ValueError("Native collision/stability evidence does not admit this case")
        if 'initialization_capture_reference' in record:
            spec = importlib.util.spec_from_file_location('_pilot_initialization_admission',
                Path(__file__).with_name('pilot_admission.py'))
            api = importlib.util.module_from_spec(spec); spec.loader.exec_module(api)
            measured = api.prepare_initialization_alias(contract,
                record['initialization_capture_reference'])['measurement']
        else:
            snapshot = C.mapped_path(record["actual_initialization_path"], ())
            C.checked(snapshot, record["actual_initialization_sha256"])
            measured = C.read_json(snapshot)
        if not C.compare_initialization(contract, measured)["passed"]:
            raise ValueError("Actual initialization mismatch")
    return copy.deepcopy(binding["cases"])
