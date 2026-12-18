"""Shared full pick-and-place trainer for Qflex and PPO.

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


from qflex_full_task import OBSERVATION_CONTRACT, CLEARANCE_CONTRACT, GRIP_CONTRACT, STABILITY_CONTRACT, STEM_CONTRACT, RELEASE_CONTRACT, REHEARSAL_CONTRACT, PROGRESS_CONTRACT, FORMATION_LIMIT, HOLD_CONTROLS, FORMATION_OBJECTIVES


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_size(contract):
    if contract == STABILITY_CONTRACT:
        return 121
    if contract == GRIP_CONTRACT:
        return 114
    if contract == CLEARANCE_CONTRACT:
        return 106
    if contract == STEM_CONTRACT:
        return 92
    if contract == RELEASE_CONTRACT:
        return 94
    if contract == REHEARSAL_CONTRACT:
        return 88
    if contract not in (OBSERVATION_CONTRACT, PROGRESS_CONTRACT):
        raise ValueError("Unknown policy observation contract")
    return 89 if contract == PROGRESS_CONTRACT else 86


def frozen_config(seed, contract=OBSERVATION_CONTRACT):
    # Replay retains at most the last 16,384 controls.
    return dict(obs_dim=input_size(contract), seed=seed, hidden_sizes=(64, 64), flow_steps=4,
                gradient_steps=2, capacity=16384, gamma=.999,
                contract_name=contract)


def frozen_ppo_config(seed, contract=OBSERVATION_CONTRACT):
    return dict(obs_dim=input_size(contract), seed=seed, hidden_sizes=(64, 64), rollout_steps=256,
                minibatches=8, epochs=4, gamma=.999, gae_lambda=.95,
                learning_rate=.0003, clip_ratio=.2, entropy_coef=.005, initial_std=.5)


ACQUISITION_FIRST = ("end_to_end_v2", "end_to_end_v3", "rehearsal_v1")
END_TO_END = ("end_to_end_v1", *ACQUISITION_FIRST)
ACQUISITION_END = 16384


def episode_settings(binding, transitions, objective=None):
    limit = binding["episode_limit_controls"]
    remaining = binding["transition_budget"] - transitions
    schema = binding.get("curriculum", {}).get("schema")
    if schema == "rehearsal_v1":
        horizon, version = {"acquisition_v1": (FORMATION_LIMIT, "v4"),
                            "controlled_detach_v1": (300, "v5"),
                            "full_task": (limit, "v5")}[objective]
        # Align reset/objective changes at rollout boundaries without charging
        # a task failure on the last partial episode of each quarter.
        left = ACQUISITION_END - transitions % ACQUISITION_END
        return dict(objective=objective, reward_version=version, task_limit_controls=horizon,
                    collection_limit_controls=min(horizon, left, remaining))
    if (schema in ACQUISITION_FIRST
            and transitions < ACQUISITION_END):
        # The phase boundary is an administrative cutoff, never a -10 timeout.
        return dict(objective="acquisition_v1", reward_version="v4",
                    task_limit_controls=FORMATION_LIMIT,
                    collection_limit_controls=min(FORMATION_LIMIT, ACQUISITION_END - transitions))
    if schema == "end_to_end_v3":
        version = binding["curriculum"].get("detachment_reward","v5")
        if transitions < 2 * ACQUISITION_END:
            return dict(objective="controlled_detach_v1", reward_version=version,
                        task_limit_controls=300,
                        collection_limit_controls=min(300, 2 * ACQUISITION_END - transitions))
        return dict(objective="full_task", reward_version=version,
                    task_limit_controls=limit, collection_limit_controls=min(limit, remaining))
    return dict(objective=binding.get("objective", "full_task"),
                reward_version=binding.get("reward_version", "v3"),
                task_limit_controls=limit, collection_limit_controls=min(limit, remaining))


def training_stop(rows, transitions, schema="end_to_end_v2"):
    if transitions == ACQUISITION_END and not any(r["acquisition_success"] for r in rows):
        return "no_verified_acquisition"
    if schema in ("end_to_end_v3", "rehearsal_v1"):
        if transitions == 2 * ACQUISITION_END and not any(r.get("controlled_detachment") for r in rows):
            return "no_controlled_detachment"
        if transitions >= 3 * ACQUISITION_END and not any(
                r["objective"] == "full_task" and (r["longest_attached_grasp"] or r["success"])
                for r in rows):
            return "no_full_task_grasp_or_placement"
        return None
    if transitions >= 2 * ACQUISITION_END and not any(
            r["objective"] == "full_task" and (r["longest_attached_grasp"] or
            "detached" in r["credited_milestones"] or r["success"]) for r in rows):
        return "no_full_task_grasp_or_detachment"
    return None


def scheduled_updates(options):
    """Control counts immediately after which to update, shared by planner and worker."""
    interval = options["update_interval"]
    start = options.get("learning_starts", 32)
    budget = options["transition_budget"]
    warmup = options.get("random_steps", 0)
    if warmup and start == warmup:
        # Update before each policy block, including the first. The last
        # block has no following action, so preserve the old update count.
        return range(warmup, budget, interval)
    first = ((start + interval - 1) // interval) * interval
    curriculum = options.get("curriculum")
    schema = curriculum.get("schema") if isinstance(curriculum, dict) else curriculum
    if schema in ("end_to_end_v2", "end_to_end_v3") and interval == 1:
        # Qflex must refill after the terminal semantics change.
        updates = set(range(first, ACQUISITION_END + 1)) | set(range(ACQUISITION_END + start, budget + 1))
        if schema == "end_to_end_v3":
            updates.difference_update(range(2 * ACQUISITION_END + 1, 2 * ACQUISITION_END + start))
        return updates
    return range(first, budget + 1, interval)


def critic_guard_reason(calibration):
    """Development only. Compare terminal MAE with a constant zero prediction."""
    penalty = calibration.get("penalty")
    if penalty and penalty["count"] >= 16 and penalty["mae"] >= 10.:
        return "terminal_penalty_mae_at_least_zero_predictor"
    return None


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
              failure_policy="stop_after_three_v1", learning_starts=None,
              experiment_sha256=None, experiment_profile=None, algorithm="qflex",
              formation_bank=None, formation_sha256=None, backoff_bank=None, backoff_sha256=None,
              objective="full_task", reward_version="v3", observation_contract=OBSERVATION_CONTRACT,
              critic_guard="off", random_steps=0, curriculum=None):
    from qflex_comparison import load_manifest, run_binding, canonical_sha256
    from qflex_full_task import OBSERVATION_CONTRACT, REWARD_CONTRACTS
    if reward_version not in REWARD_CONTRACTS:
        raise ValueError("Unknown training reward")
    reward_contract = REWARD_CONTRACTS[reward_version]
    if objective not in ("full_task", "acquisition_v1", "retention_v1"):
        raise ValueError("Unknown training objective")
    if objective in FORMATION_OBJECTIVES and (formation_bank is None or backoff_bank is not None
                                         or experiment_profile != "pilot"):
        raise ValueError("Stage 1 requires a formation-only pilot")
    if observation_contract == PROGRESS_CONTRACT and (
            objective not in FORMATION_OBJECTIVES or episode_limit_controls != FORMATION_LIMIT or reward_version != "v4"):
        raise ValueError("Progress observations require the 180-control V4 formation pilot")
    if objective == "retention_v1":
        if observation_contract != PROGRESS_CONTRACT:
            raise ValueError("Retention requires the 89-field formation observation")
        reward_contract += "_retention_v1"
    if critic_guard != "off" and not (
            critic_guard == "terminal_mae_v1" and algorithm == "qflex"
            and observation_contract == PROGRESS_CONTRACT and experiment_profile == "pilot"):
        raise ValueError("Critic guard requires a Qflex progress pilot")
    if type(random_steps) is not int or random_steps < 0:
        raise ValueError("Invalid random collection length")
    if random_steps and (algorithm != "qflex" or mode != "cold" or
                         observation_contract != PROGRESS_CONTRACT or
                         type(update_interval) is not int or update_interval < 1 or random_steps % update_interval or
                         learning_starts not in (random_steps, random_steps + update_interval) or
                         (learning_starts == random_steps and
                          (transition_budget <= random_steps or transition_budget % update_interval)) or
                         random_steps != checkpoint_every or learning_starts > transition_budget):
        raise ValueError("Random warmup requires a cold Qflex run with an aligned first update")
    if (curriculum == "rehearsal_v1") != (observation_contract == REHEARSAL_CONTRACT):
        raise ValueError("Rehearsal requires the objective-conditioned contract")
    if curriculum is not None and not (
            curriculum in END_TO_END and objective == "full_task" and reward_version == "v3"
            and observation_contract in (OBSERVATION_CONTRACT, REHEARSAL_CONTRACT, CLEARANCE_CONTRACT, GRIP_CONTRACT, STABILITY_CONTRACT, STEM_CONTRACT, RELEASE_CONTRACT) and episode_limit_controls == 900
            and failure_policy == "task_failures_within_budget_v1"
            and experiment_profile in ("pilot", "comparison") and experiment_sha256
            and formation_bank is None and backoff_bank is None):
        raise ValueError("End-to-end curriculum requires the shared full-task protocol")
    manifest = load_manifest(manifest_path)
    task = dict(observation=observation_contract, reward=reward_contract,
                action_dim=14, controller="qflex_only", success="named_mounted_target_deposit_v1")
    task_sha256 = canonical_sha256(dict(task, carry="controlled_displacement_v1"))
    # Existing admission receipts describe the same physical task and can be reused.
    physical_task_hashes = {canonical_sha256(dict(task, observation=OBSERVATION_CONTRACT, reward=reward)) for reward in (
        "qflex_full_pick_place_reward_v1", "qflex_full_pick_place_reward_v2", *REWARD_CONTRACTS.values())}
    if manifest["task_sha256"] not in physical_task_hashes:
        raise ValueError("Task contract changed")
    if mode == "actor_warm_start" and actor_checkpoint is None:
        raise ValueError("Warm run requires an externally produced actor checkpoint")
    if mode == "cold" and actor_checkpoint is not None:
        raise ValueError("Cold run cannot load a teacher checkpoint")
    if actor_checkpoint is not None and not Path(actor_checkpoint).is_file():
        raise ValueError("Missing trusted local actor checkpoint")
    if algorithm == "ppo":
        if mode != "cold" and curriculum not in END_TO_END:
            raise ValueError("PPO actor initialization requires the end-to-end protocol")
        config = frozen_ppo_config(seed, observation_contract)
        rollout_steps = config["rollout_steps"]
        update_interval = rollout_steps if update_interval is None else update_interval
        learning_starts = rollout_steps if learning_starts is None else learning_starts
        if (update_interval != rollout_steps or learning_starts != rollout_steps
                or transition_budget % rollout_steps or checkpoint_every % rollout_steps):
            raise ValueError("PPO budgets and checkpoint intervals must align with a 256-control rollout")
    elif algorithm == "qflex":
        config = frozen_config(seed, observation_contract)
        update_interval = 32 if update_interval is None else update_interval
        learning_starts = 32 if learning_starts is None else learning_starts
    else:
        raise ValueError("Unknown full-task learning algorithm")
    if type(learning_starts) is not int or learning_starts < 32:
        raise ValueError("Learning requires at least 32 collected transitions")
    if experiment_sha256 is not None and (
            len(experiment_sha256) != 64
            or any(c not in "0123456789abcdef" for c in experiment_sha256)):
        raise ValueError("Invalid experiment configuration hash")
    if experiment_profile not in (None, "pilot", "comparison"):
        raise ValueError("Unknown experiment profile")
    binding = run_binding(manifest, mode=mode, schedule_seed=schedule_seed,
        episode_count=episodes, observation_contract=observation_contract,
        action_dim=14,
        reward_sha256=file_sha256(ROOT / "harvest_rl/harvest_rl/training/qflex_full_task.py"),
        algorithm=algorithm, **{f"{algorithm}_config_sha256": canonical_sha256(config)},
        runner_sha256=file_sha256(__file__), transition_budget=transition_budget,
        update_interval=update_interval, episode_limit_controls=episode_limit_controls,
        wall_seconds=wall_seconds, checkpoint_every=checkpoint_every,
        failure_policy=failure_policy)
    binding.update(task_sha256=task_sha256, reward_contract=reward_contract,
                   reward_version=reward_version, evaluation_reward_version="v3",
                   learning_starts=learning_starts, experiment_sha256=experiment_sha256,
                   experiment_profile=experiment_profile,
                   carry_rule="controlled_displacement_v1",
                   carry_sources={name: file_sha256(ROOT / "harvest_rl/harvest_rl" / name)
                                  for name in ("task_logic.py", "orchard_env.py")},
                   basket_verifier_sha256=file_sha256(
                       ROOT / "harvest_rl/harvest_rl/mounted_basket_verifier.py"),
                   native_telemetry_sha256=file_sha256(
                       ROOT / "harvest_rl/harvest_rl/mounted_native_telemetry.py"))
    if algorithm == "ppo":
        binding["ppo_source_sha256"] = file_sha256(
            ROOT / "harvest_rl/harvest_rl/training/full_task_ppo.py")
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
    if curriculum is not None:
        from grasp_curriculum import end_to_end_binding
        if bank is None:
            raise ValueError("Missing screened reset scenarios")
        directory = ROOT / "configs/harvest_training" / curriculum
        protocol = directory.with_suffix(".json")
        if observation_contract in (CLEARANCE_CONTRACT, GRIP_CONTRACT, STABILITY_CONTRACT):
            if curriculum != "end_to_end_v3":
                raise ValueError("Finger clearance requires the controlled detachment curriculum")
            profile_name = {CLEARANCE_CONTRACT: "clearance", GRIP_CONTRACT: "grip",
                            STABILITY_CONTRACT: "stability"}[observation_contract]
            protocol = directory.parent / f"end_to_end_{profile_name}_v1.json"
        if experiment_sha256 != file_sha256(protocol):
            raise ValueError("Unrecognized end-to-end experiment configuration")
        experiment = json.loads(protocol.read_text())
        profile = experiment["profiles"][experiment_profile]
        seeds = {r["learner_seed"]: r["schedule_seed"] for r in experiment["seed_pairs"]}
        if (seed not in profile["learner_seeds"] or seeds[seed] != schedule_seed
                or episodes != profile["episodes"] or transition_budget != profile["transition_budget"]
                or checkpoint_every != profile["checkpoint_every"] or wall_seconds != profile["wall_seconds"]
                or (algorithm == "qflex" and (update_interval, learning_starts) != (1, 256))):
            raise ValueError("Unmatched end-to-end seed, cadence or budget")
        from prepare_cases import verify_curriculum_relocation
        verify_curriculum_relocation(manifest, bank)
        end_to_end_binding(binding, manifest, bank, directory.parent / "end_to_end_v1")
        if curriculum in ACQUISITION_FIRST:
            weights = experiment["reset_percentages_formation_approach_reach_nominal"]
            if (transition_budget != 4 * ACQUISITION_END or experiment_profile != "comparison"
                    or len(weights) != 4 or weights[0] != [100, 0, 0, 0]
                    or any(len(w) != 4 or min(w) < 0 or sum(w) != 100 for w in weights)):
                raise ValueError("Invalid acquisition-first protocol")
            binding["curriculum"].update(schema=curriculum, weights=weights,
                acquisition_controls=ACQUISITION_END, acquisition_limit=FORMATION_LIMIT,
                acquisition_reward="v4", full_task_reward="v3",
                stop_if_no_acquisition_at=ACQUISITION_END,
                stop_if_no_full_task_grasp_or_detachment_after=2 * ACQUISITION_END)
            binding["reward_contract"] = REWARD_CONTRACTS["v4"] + "_then_" + reward_contract
            if curriculum in ("end_to_end_v3", "rehearsal_v1"):
                spec = binding["curriculum"]
                del spec["stop_if_no_full_task_grasp_or_detachment_after"]
                spec.update(detachment_limit=300, detachment_end=2 * ACQUISITION_END,
                            full_task_reward="v5", detachment_reward="v5", hold_after_break=HOLD_CONTROLS,
                            stop_if_no_controlled_detachment_at=2 * ACQUISITION_END,
                            stop_if_no_full_task_grasp_or_placement_after=3 * ACQUISITION_END)
                binding["reward_contract"] = REWARD_CONTRACTS["v4"] + "_then_controlled_detachment_v5"
                if observation_contract in (CLEARANCE_CONTRACT, GRIP_CONTRACT, STABILITY_CONTRACT):
                    binding["reward_contract"] += "_finger_clearance_v1"
                    spec.update(contact_policy="finger_brush_v1", clearance="finger_clearance_v1")
                if observation_contract == STABILITY_CONTRACT:
                    from qflex_full_task import stability_spec
                    binding["reward_contract"] += "_post_break_stability_v1"
                    spec.update(stabilization=stability_spec())
                if observation_contract == RELEASE_CONTRACT:
                    spec.update(full_task_reward="release_v8",detachment_reward="release_v8")
                    binding["reward_contract"] = REWARD_CONTRACTS["v4"] + "_then_release_v8"
            if curriculum == "rehearsal_v1":
                from grasp_curriculum import REHEARSAL, STAGES, REHEARSAL_STAGES
                from qflex_full_task import OBJECTIVE_BITS
                if weights != [[10 * sum(REHEARSAL_STAGES[c[1]] == stage for c in cycle.split())
                                for stage in STAGES] for cycle in REHEARSAL]:
                    raise ValueError("Rehearsal reset percentages changed")
                spec.pop("detachment_end")
                spec.update(episode_cycles=REHEARSAL, objective_bits=OBJECTIVE_BITS,
                            replay="retain_labelled_transitions")
                binding["reward_contract"] = "objective_conditioned_acquisition_v4_detach_full_v5"
            binding["task_sha256"] = canonical_sha256(dict(task, reward=binding["reward_contract"],
                                                          carry="controlled_displacement_v1"))
        binding["learner_seed"] = seed
        # A paired comparison must have the same task, scenarios and curriculum.
        optimizer_fields = {"mode", "algorithm", "qflex_config_sha256", "ppo_config_sha256",
                            "ppo_source_sha256", "update_interval", "learning_starts"}
        binding["shared_protocol_sha256"] = canonical_sha256(
            {k: v for k, v in binding.items() if k not in optimizer_fields} | {"objective": objective})
    if backoff_bank is not None and formation_bank is None:
        raise ValueError("Backoff requires the formation bank")
    if formation_bank is not None:
        from grasp_curriculum import pilot_binding, progressive_binding
        pilot_binding(binding, formation_bank, manifest, bank,
                      file_sha256(ROOT / 'scripts/screen_grasp_curriculum.py'), formation_sha256,
                      progressive=backoff_bank is not None)
        if backoff_bank is not None:
            progressive_binding(binding, backoff_bank, manifest, bank,
                                file_sha256(ROOT / 'scripts/screen_grasp_curriculum.py'), backoff_sha256)
    if random_steps:
        binding["random_steps"] = random_steps
        binding["random_action_distribution"] = "uniform_box_14_v1"
    if critic_guard != "off":
        binding["critic_guard"] = critic_guard
    if objective == "retention_v1":
        binding["hold_controls"] = HOLD_CONTROLS
    # Keep the original physical time observation and full evaluation clock.
    # The simulator also counts priming steps, the collector counts only actions.
    if (objective == "acquisition_v1" and episode_limit_controls == FORMATION_LIMIT
            and observation_contract in (OBSERVATION_CONTRACT, CLEARANCE_CONTRACT, GRIP_CONTRACT, STABILITY_CONTRACT, STEM_CONTRACT, RELEASE_CONTRACT) and reward_version == "v4"):
        binding["physical_limit_controls"] = 900
    binding["objective"] = objective
    return manifest, binding, config


def execute(manifest, binding, config, output, *, actor_checkpoint=None):
    started = time.monotonic()
    import numpy as np
    import torch
    from isaaclab.app import AppLauncher
    from harvest_rl.training.dense_acquisition_env import open_dense_episode
    from harvest_rl.training.qflex_full_task import RandomWarmup, collect_episode
    from harvest_rl.training.qflex_reset_variation import load_bank, resolve_inputs

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "binding.json").write_text(json.dumps(binding, indent=2) + "\n")
    algorithm = binding.get("algorithm", "qflex")
    if algorithm == "ppo":
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        learner_type, suffix = FullTaskPPO, ".pt"
    else:
        from harvest_rl.training.acquisition_qflex import AcquisitionQflex
        learner_type, suffix = AcquisitionQflex, ".pkl"
    learner = learner_type(**config)
    random_steps = binding.get("random_steps", 0)
    warmup = RandomWarmup(random_steps, config["seed"]) if random_steps else None
    update_steps = scheduled_updates(binding) if algorithm == "qflex" else None
    initialization = dict(mode=binding["mode"], actor_checkpoint=None)
    if actor_checkpoint is not None:
        initialization = learner.initialize_actor_from(actor_checkpoint)
        initialization.update(mode=binding["mode"], actor_sha256=file_sha256(actor_checkpoint))
    (output / "initialization.json").write_text(json.dumps(initialization, indent=2) + "\n")
    initial_checkpoint = output / ("checkpoint_t00000000" + suffix)
    learner.save(initial_checkpoint)
    # Compile before Kit startup; this does not collect or update task data.
    learner.act(np.zeros((1, config["obs_dim"]), np.float32), deterministic=True)
    torch.set_num_threads(1)
    app = AppLauncher(headless=True, device="cpu", enable_cameras=False,
        kit_args=f"--portable-root {output}/kit --/log/file={output}/kit.log").app
    by_id = {c["case_id"]: c for c in manifest["cases"]}
    bank=load_bank(manifest)
    scheduler = None
    if "curriculum" in binding:
        from grasp_curriculum import ResetScheduler
        scheduler = ResetScheduler(binding)
    physical_limit = binding.get("physical_limit_controls", binding["episode_limit_controls"])
    rows = []
    checkpoints = [dict(transitions=0, updates=0, path=str(initial_checkpoint),
                        sha256=file_sha256(initial_checkpoint))]
    transitions = 0
    failures = 0
    requested_stop = False
    critic_stop = None
    curriculum_stop = None
    schema = binding.get("curriculum", {}).get("schema")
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
            extra = {}
            sid = binding["training_scenario_ids"][index] if bank is not None else None
            override = None
            if scheduler is not None:
                cid,sid,stage,override = scheduler.request(index, transitions)
                extra = dict(curriculum_stage=stage, joint_override=override, start_transition=transitions)
            case = by_id[cid]
            scenario = (next(s for s in bank["cases"][cid] if s["scenario_id"]==sid)
                        if bank is not None else None)
            review,asset,reset_seed=resolve_inputs(case,scenario)
            if override is not None:
                review["initial_case"]["joint_positions"].update(override)
            (output/f"episode{index:04d}_request.json").write_text(json.dumps(dict(case_id=cid,
                reset_seed=reset_seed,scenario=scenario,**extra),indent=2)+'\n')
            if str(review["evaluation_target"]) != case["target_id"]:
                raise ValueError("Active target differs from frozen case request")
            if review["bounds"]["per_pick_steps"] < physical_limit:
                raise ValueError("Case ends the Qflex task before the declared episode limit")
            handle = open_dense_episode(review, asset, output, index,
                case["admission"]["receipt_sha256"],
                initial_case=review["initial_case"], reset_seed=reset_seed,
                max_task_seconds=30. if config["obs_dim"] == 89 else physical_limit / 30.)
            try:
                if (str(handle.env.active_target_id) != case["target_id"]
                        or handle.reset_seed != reset_seed):
                    raise ValueError("Native reset differs from frozen case")

                def after_step(_):
                    nonlocal transitions, critic_stop
                    transitions += 1
                    update = None
                    if warmup is not None and transitions == random_steps:
                        if learner.updates or len(learner.replay) != random_steps or warmup.active:
                            raise RuntimeError("Warmup must fill replay without updating the learner")
                        (output / "warmup.json").write_text(
                            json.dumps(warmup.summary(), indent=2, allow_nan=False) + "\n")
                    if algorithm == "ppo":
                        if learner.rollout_rows == config["rollout_steps"]:
                            update = dict(rollout_rows=config["rollout_steps"], **learner.update())
                    elif transitions in update_steps and len(learner.replay) >= 32:
                        update = dict(replay_rows=len(learner.replay), **learner.update(32))
                    if update is not None:
                        with (output / "updates.jsonl").open("a") as stream:
                            stream.write(json.dumps(dict(transitions=transitions, **update),
                                                    allow_nan=False) + "\n")
                    if transitions % binding["checkpoint_every"] == 0:
                        checkpoint = output / f"checkpoint_t{transitions:08d}{suffix}"
                        if algorithm == "qflex" and config["obs_dim"] == 89 and transitions > random_steps:
                            calibration = learner.terminal_calibration()
                            if binding.get("critic_guard") == "terminal_mae_v1":
                                reason = critic_guard_reason(calibration)
                                if reason and critic_stop is None:
                                    critic_stop = dict(transitions=transitions, reason=reason,
                                                       **calibration["penalty"])
                            with (output / "critic_calibration.jsonl").open("a") as stream:
                                print(json.dumps(dict(transitions=transitions, **calibration),
                                                 allow_nan=False), file=stream)
                        learner.save(checkpoint)
                        checkpoints.append(dict(transitions=transitions, updates=learner.updates,
                            path=str(checkpoint), sha256=file_sha256(checkpoint)))

                settings = episode_settings(binding, transitions, getattr(scheduler, "objective", None))
                result = collect_episode(handle, learner, review, asset,
                    output / f"episode{index:04d}_{algorithm}.jsonl",
                    after_step=after_step, warmup=warmup,
                    require_ungrasped=schema in END_TO_END, **settings)
                if (("physical_limit_controls" in binding or settings["task_limit_controls"] < physical_limit)
                        and result["deadline"] and result["controls"] != settings["task_limit_controls"]):
                    raise RuntimeError("Native timeout preceded the acquisition deadline")
                if schema in ACQUISITION_FIRST:
                    result["reward_version"] = settings["reward_version"]
                if scheduler is not None:
                    result.update(curriculum_stage=stage, start_transition=extra["start_transition"],
                                  curriculum_quarter=1 + 4 * extra["start_transition"] // binding["transition_budget"])
                rows.append(dict(case_id=cid, scenario_id=scenario["scenario_id"] if scenario else None, **result))
                with (output / "episodes.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(episode=index, transitions=transitions,
                        updates=learner.updates, **rows[-1]), allow_nan=False) + "\n")
                failures += int(result["physical_failure"])
                if schema in ACQUISITION_FIRST:
                    curriculum_stop = training_stop(rows, transitions, schema)
                    if curriculum_stop:
                        break
                    if transitions == ACQUISITION_END or (
                            schema == "end_to_end_v3" and transitions == 2 * ACQUISITION_END):
                        if algorithm == "qflex" and schema != "rehearsal_v1":
                            # Old replay marks grasp as terminal. Keep networks, RNG and optimizers.
                            learner.replay.clear()
                            learner.cursor = 0
                        elif algorithm == "ppo" and learner.rollout_rows:
                            raise RuntimeError("Incomplete PPO rollout at objective change")
                if critic_stop or failure_limit_reached(binding, failures):
                    break
            finally:
                handle.close()
        checkpoint = output / ("ppo_final.pt" if algorithm == "ppo" else "cold_or_warm_final.pkl")
        learner.save(checkpoint)
        reloaded = learner_type.load(checkpoint)
        recorded = reloaded.transitions if algorithm == "ppo" else len(reloaded.replay)
        expected = transitions if algorithm == "ppo" else len(learner.replay)
        if reloaded.updates != learner.updates or recorded != expected:
            raise RuntimeError("Learner checkpoint reload changed counters")
        status = ("user_stopped" if requested_stop else
                  "stopped_for_inspection" if curriculum_stop or critic_stop or failure_limit_reached(binding, failures) else
                  "bounded_collection_complete" if transitions == binding["transition_budget"] else
                  "wall_time_budget" if wall_stopped else
                  "episode_schedule_exhausted")
        summary = dict(status=status, objective=binding.get("objective", "full_task"),
            reward_version=binding.get("reward_version", "v3"),
            acquisition_successes=sum(row.get("acquisition_success", False) for row in rows),
            retention_successes=sum(row.get("retention_success", False) for row in rows),
            mode=binding["mode"], transitions=transitions, updates=learner.updates,
            failure_policy=binding["failure_policy"],
            physical_failures=failures, episodes=rows, elapsed_seconds=time.monotonic()-started,
            checkpoints=checkpoints, checkpoint=str(checkpoint),
            checkpoint_sha256=file_sha256(checkpoint))
        if schema in ACQUISITION_FIRST:
            summary.update(curriculum_stop=curriculum_stop, reward_schedule=["v4", "v3"])
            if schema in ("end_to_end_v3", "rehearsal_v1"):
                summary.update(reward_schedule=["v4", "v5", "v5"], controlled_detachments=sum(
                    r.get("controlled_detachment", False) for r in rows))
        if schema == "rehearsal_v1":
            summary.update(reward_schedule={"acquisition_v1":"v4", "controlled_detach_v1":"v5", "full_task":"v5"},
                           objective_controls={k:sum(r["controls"] for r in rows if r["objective"]==k)
                                               for k in binding["curriculum"]["objective_bits"]})
        if schema in END_TO_END:
            from grasp_curriculum import summarize_progression
            summary["curriculum"] = summarize_progression(rows)
            summary["attached_grasp_episodes"] = sum(r["longest_attached_grasp"] > 0 for r in rows)
            summary["placements"] = sum(r["success"] for r in rows)
            summary["shared_protocol_sha256"] = binding["shared_protocol_sha256"]
        if warmup is not None:
            summary["warmup"] = warmup.summary()
            summary["policy_controls"] = transitions - len(warmup.actions)
            summary["policy_acquisitions"] = summary["acquisition_successes"] - sum(
                row["verified_grasps"] for row in warmup.by_target.values())
        if critic_stop:
            summary["critic_stop"] = critic_stop
        if algorithm == "ppo":
            summary.update(algorithm=algorithm, unused_rollout_rows=learner.rollout_rows)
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
    parser.add_argument("--algorithm", choices=("qflex", "ppo"), default="qflex")
    parser.add_argument("--update-interval", type=int)
    parser.add_argument("--learning-starts", type=int)
    parser.add_argument("--experiment-sha256")
    parser.add_argument("--experiment-profile", choices=("pilot", "comparison"))
    parser.add_argument("--episode-limit-controls", type=int, required=True)
    parser.add_argument("--wall-seconds", type=int, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=1024)
    parser.add_argument("--failure-policy", choices=("stop_after_three_v1",
        "task_failures_within_budget_v1"), default="stop_after_three_v1",
        help="Shared rule for ordinary simulated failures within declared budgets")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--curriculum", choices=END_TO_END)
    parser.add_argument("--backoff-bank", type=Path)
    parser.add_argument("--backoff-sha256")
    parser.add_argument("--formation-bank", type=Path)
    parser.add_argument("--random-steps", type=int, default=0)
    parser.add_argument("--critic-guard", choices=("off", "terminal_mae_v1"), default="off")
    parser.add_argument("--observation-contract", default=OBSERVATION_CONTRACT)
    parser.add_argument("--reward-version", choices=("v3", "v4"), default="v3")
    parser.add_argument("--objective", choices=("full_task", "acquisition_v1", "retention_v1"), default="full_task")
    parser.add_argument("--formation-sha256")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.algorithm == "qflex" and args.mode == "cold" and not args.random_steps:
        import warnings
        warnings.warn("Legacy scalar cold collection uses an uncalibrated reference before "
                      "the first update. Use an aligned random warmup for new comparisons.")
    manifest, binding, config = preflight(args.manifest, mode=args.mode, seed=args.seed,
        schedule_seed=args.schedule_seed, episodes=args.episodes,
        transition_budget=args.transition_budget, update_interval=args.update_interval,
        episode_limit_controls=args.episode_limit_controls,
        wall_seconds=args.wall_seconds,
        checkpoint_every=args.checkpoint_every,
        actor_checkpoint=args.actor_checkpoint, failure_policy=args.failure_policy,
        learning_starts=args.learning_starts, experiment_sha256=args.experiment_sha256,
        experiment_profile=args.experiment_profile, algorithm=args.algorithm,
        curriculum=args.curriculum, random_steps=args.random_steps, critic_guard=args.critic_guard, reward_version=args.reward_version, objective=args.objective, observation_contract=args.observation_contract,
        formation_bank=args.formation_bank, formation_sha256=args.formation_sha256,
        backoff_bank=args.backoff_bank, backoff_sha256=args.backoff_sha256)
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
            "--update-interval", str(binding["update_interval"]),
            "--learning-starts", str(binding["learning_starts"]), "--random-steps", str(args.random_steps),
            "--algorithm", args.algorithm, "--objective", args.objective, "--critic-guard", args.critic_guard,
            "--reward-version", args.reward_version, "--observation-contract", args.observation_contract,
            "--episode-limit-controls", str(args.episode_limit_controls),
            "--wall-seconds", str(args.wall_seconds),
            "--checkpoint-every", str(args.checkpoint_every),
            "--failure-policy", args.failure_policy, "--execute", "--worker"]
        if args.curriculum is not None:
            command += ["--curriculum", args.curriculum]
        if args.backoff_bank is not None:
            command += ["--backoff-bank", str(args.backoff_bank), "--backoff-sha256", args.backoff_sha256]
        if args.formation_bank is not None:
            command += ["--formation-bank", str(args.formation_bank), "--formation-sha256", args.formation_sha256]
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
