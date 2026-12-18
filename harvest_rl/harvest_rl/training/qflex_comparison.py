"""Shared case and initialization contract for end-to-end Qflex studies.

This module has no Isaac/JAX imports.  A case is a *request*, not a claim that a
tree or target has passed native physical admission.  The same frozen request
list can be consumed by cold and externally initialized warm runs.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


SCHEMA = "qflex_pick_place_comparison_v1"
SPLITS = ("train", "validation", "test")
INIT_MODES = ("cold", "actor_warm_start")
SELECTION_POLICIES = ("validation_best", "fixed_final", "fixed_budget_final")


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def load_manifest(path):
    manifest = json.loads(Path(path).read_text())
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("Wrong Qflex comparison manifest schema")
    if not isinstance(manifest.get("task_sha256"), str) or len(manifest["task_sha256"]) != 64:
        raise ValueError("Missing frozen task contract hash")
    if not isinstance(manifest.get("runtime_lock_path"), str) or not manifest["runtime_lock_path"]:
        raise ValueError("Missing shared simulator lock path")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("At least one explicit case is required")
    selection_policy = manifest.get("selection_policy", "validation_best")
    if selection_policy not in SELECTION_POLICIES:
        raise ValueError("Unknown checkpoint selection policy")
    ids, tree_splits, asset_splits, tree_hashes = set(), {}, {}, {}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Case must be an object")
        required = ("case_id", "split", "tree_id", "tree_sha256", "target_id",
                    "stance_id", "reset_seed", "scene_sha256", "admission")
        if any(key not in case for key in required):
            raise ValueError("Incomplete case request")
        if any(not isinstance(case[k], str) or not case[k] for k in
               ("case_id", "tree_id", "target_id", "stance_id")):
            raise ValueError("Empty case identity")
        if case["case_id"] in ids or case["split"] not in SPLITS:
            raise ValueError("Duplicate case or invalid split")
        ids.add(case["case_id"])
        if type(case["reset_seed"]) is not int or case["reset_seed"] < 0:
            raise ValueError("Invalid physical reset seed")
        if any(not isinstance(case[k], str) or len(case[k]) != 64 or
               any(c not in "0123456789abcdef" for c in case[k])
               for k in ("tree_sha256", "scene_sha256")):
            raise ValueError("Invalid asset digest")
        for identity, splits in ((case["tree_id"], tree_splits),
                                 (case["tree_sha256"], asset_splits)):
            if identity in splits and splits[identity] != case["split"]:
                raise ValueError("Whole tree asset leaks across data splits")
            splits[identity] = case["split"]
        old_hash = tree_hashes.setdefault(case["tree_id"], case["tree_sha256"])
        if old_hash != case["tree_sha256"]:
            raise ValueError("One tree ID refers to different asset bytes")
        admission = case["admission"]
        if not isinstance(admission, dict) or admission.get("status") not in ("candidate", "admitted", "rejected"):
            raise ValueError("Explicit admission status required")
        if admission["status"] == "admitted" and (
            not isinstance(admission.get("receipt_sha256"), str)
            or len(admission["receipt_sha256"]) != 64):
            raise ValueError("Admitted case requires native evidence receipt")
    counts = {split: sum(c["split"] == split for c in cases) for split in SPLITS}
    if not counts["train"] or not counts["test"]:
        raise ValueError("Training and held-out test trees are required")
    if selection_policy == "validation_best" and not counts["validation"]:
        raise ValueError("Validation-selected checkpoint requires validation trees")
    if selection_policy == "fixed_final" and counts["validation"]:
        raise ValueError("Fixed-final study reserves all held-out trees for test")
    return manifest


def admitted_cases(manifest, split):
    validate_manifest(manifest)
    if split not in SPLITS:
        raise ValueError("Unknown split")
    cases = [c for c in manifest["cases"] if c["split"] == split]
    if split == "validation" and manifest.get("selection_policy") == "fixed_final":
        return []
    if not cases or any(c["admission"]["status"] != "admitted" for c in cases):
        raise ValueError("Split is empty or contains an unadmitted case")
    return cases


def episode_schedule(manifest, split, episode_count, *, schedule_seed):
    """Balanced fixed case requests, independent of policy exploration RNG.

    All cases in the selected split occur once per cycle.  The case order for
    cold and warm is identical when manifest and schedule_seed match.  A policy
    failure never changes or removes a later request.
    """
    cases = admitted_cases(manifest, split)
    if type(episode_count) is not int or episode_count < 1:
        raise ValueError("Positive episode count required")
    if type(schedule_seed) is not int:
        raise ValueError("Integer schedule seed required")
    rng = random.Random(schedule_seed)
    result = []
    while len(result) < episode_count:
        block = [c["case_id"] for c in cases]
        rng.shuffle(block)
        result.extend(block)
    return result[:episode_count]


def run_binding(manifest, *, mode, schedule_seed, episode_count, observation_contract,
                action_dim, reward_sha256, qflex_config_sha256=None, runner_sha256,
                transition_budget, update_interval, episode_limit_controls,
                wall_seconds, checkpoint_every, failure_policy="stop_after_three_v1",
                algorithm="qflex", ppo_config_sha256=None):
    """Bind the shared environment and the condition's learning configuration."""
    if mode not in INIT_MODES or action_dim != 14 or not observation_contract:
        raise ValueError("Invalid full-task Qflex run binding")
    if algorithm == "qflex" and ppo_config_sha256 is None:
        learner = dict(qflex_config_sha256=qflex_config_sha256)
        config_hash = qflex_config_sha256
    elif algorithm == "ppo" and qflex_config_sha256 is None:
        learner = dict(algorithm=algorithm, ppo_config_sha256=ppo_config_sha256)
        config_hash = ppo_config_sha256
    else:
        raise ValueError("Invalid learner binding")
    if failure_policy not in ("stop_after_three_v1", "task_failures_within_budget_v1"):
        raise ValueError("Unknown Qflex failure policy")
    if not isinstance(reward_sha256, str) or len(reward_sha256) != 64:
        raise ValueError("Frozen reward hash required")
    if any(not isinstance(value, str) or len(value) != 64
           for value in (config_hash, runner_sha256)):
        raise ValueError("Frozen learner and runner hashes required")
    if any(type(value) is not int or value < 1 for value in
           (transition_budget, update_interval, episode_limit_controls, wall_seconds,
            checkpoint_every)):
        raise ValueError("Positive common training budgets required")
    schedule = episode_schedule(manifest, "train", episode_count,
                                schedule_seed=schedule_seed)
    return dict(schema=SCHEMA, mode=mode, manifest_sha256=canonical_sha256(manifest),
                task_sha256=manifest["task_sha256"], reward_sha256=reward_sha256,
                selection_policy=manifest.get("selection_policy", "validation_best"),
                observation_contract=observation_contract, action_dim=action_dim,
                runner_sha256=runner_sha256,
                transition_budget=transition_budget, update_interval=update_interval,
                episode_limit_controls=episode_limit_controls, wall_seconds=wall_seconds,
                checkpoint_every=checkpoint_every,
                failure_policy=failure_policy, episode_budget=episode_count,
                schedule_seed=schedule_seed, training_case_ids=schedule,
                validation_case_ids=[c["case_id"] for c in admitted_cases(manifest, "validation")],
                test_case_ids=[c["case_id"] for c in admitted_cases(manifest, "test")],
                **learner)


def assert_matched_runs(cold, warm):
    if cold.get("mode") != "cold" or warm.get("mode") != "actor_warm_start":
        raise ValueError("Expected cold and actor-warm runs")
    differing = {key for key in set(cold) | set(warm) if cold.get(key) != warm.get(key)}
    if differing != {"mode"}:
        raise ValueError("Study contracts differ beyond actor initialization: " + ", ".join(sorted(differing)))
