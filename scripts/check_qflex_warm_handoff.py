"""Validate Qflex actor import, paired run settings, and frozen evaluation inputs."""

import argparse
import json
from pathlib import Path
import tempfile

from train_qflex_full_task import file_sha256, preflight
from eval_qflex_full_task import preflight as eval_preflight
from qflex_comparison import assert_matched_runs
from qflex_reset_variation import load_bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    import jax
    import numpy as np
    from harvest_rl.training.acquisition_qflex import AcquisitionQflex

    if jax.default_backend() != "cpu":
        raise RuntimeError("Set JAX_PLATFORMS=cpu for this check")
    options = dict(episodes=27, transition_budget=32, update_interval=32,
                   episode_limit_controls=900, wall_seconds=180, checkpoint_every=32,
                   failure_policy="task_failures_within_budget_v1")
    for seed in (0, 1, 2):
        manifest, cold, config = preflight(args.manifest, mode="cold",
            seed=seed, schedule_seed=seed, **options)
        _, warm, _ = preflight(args.manifest, mode="actor_warm_start",
            actor_checkpoint=args.checkpoint, seed=seed, schedule_seed=seed, **options)
        assert_matched_runs(cold, warm)
        if len(set(cold["training_scenario_ids"])) != 27:
            raise ValueError("Expected 27 distinct training scenarios")

    bank = load_bank(manifest)
    with tempfile.TemporaryDirectory() as tmp:
        binding_path = Path(tmp) / "binding.json"
        binding_path.write_text(json.dumps(cold))
        for split, expected in (("validation", 9), ("test", 21)):
            if split == "test" and manifest.get("selection_policy") == "fixed_budget_final":
                # Training preflight verifies all scene receipts. Final checkpoint
                # eligibility is checked when a completed run enters test evaluation.
                ids = cold["test_case_ids"]
            else:
                _, _, ids = eval_preflight(args.manifest, binding_path, args.checkpoint, split=split)
            if sum(len(bank["cases"][cid]) for cid in ids) != expected:
                raise ValueError(f"Unexpected {split} scenario count")

    source = AcquisitionQflex.load(args.checkpoint)
    learner = AcquisitionQflex(**config)
    before = learner.algorithm.state
    learner.initialize_actor_from(args.checkpoint)
    after = learner.algorithm.state

    def verify_equal(actual, expected):
        if jax.tree.structure(actual) != jax.tree.structure(expected):
            raise ValueError("Qflex parameter structure differs")
        for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))

    actor_fields = {"velocity_field", "reference_gn", "velocity_field_state", "reference_gn_state"}
    for name, value in after.params._asdict().items():
        expected = source.algorithm.state if name in actor_fields else before
        verify_equal(value, getattr(expected.params, name))
    verify_equal(after.opt_state, before.opt_state)
    if learner.replay or learner.updates:
        raise ValueError("Warm initialization populated RL history")
    observation = np.zeros((1, config["obs_dim"]), dtype=np.float32)
    if source.replay:
        observation = np.asarray(source.replay[0][0]).reshape(observation.shape)
    command = learner.act(observation, deterministic=True)
    if command.shape != (1, 14) or not np.isfinite(command).all() or np.max(np.abs(command)) > 1:
        raise ValueError("Invalid imported actor command")
    np.testing.assert_allclose(command, source.act(observation, deterministic=True),
                               rtol=1e-6, atol=1e-6)
    report = dict(status="passed", manifest_sha256=file_sha256(args.manifest),
        bank_sha256=manifest["reset_variation"]["sha256"],
        checkpoint_sha256=file_sha256(args.checkpoint),
        test_scenarios=21, validation_scenarios=9, training_scenarios=27,
        paired_preflight_seeds=[0, 1, 2], native_evidence_records=len(bank["native_probes"]),
        deterministic_action_parity=True, actor_import_and_fresh_rl_state=True)
    if args.report:
        with args.report.open("x") as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
