"""Regression checks for training budgets and evaluation weighting."""
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "harvest_rl"))
from train_qflex_full_task import execute, frozen_config
from eval_qflex_full_task import evaluation_metrics
from harvest_rl.training import acquisition_qflex, dense_acquisition_env, qflex_full_task, qflex_reset_variation


class Learner:
    def __init__(self, **config):
        self.replay = []
        self.updates = 0

    def act(self, *args, **kwargs):
        return np.zeros((1, 14))

    def update(self, batch_size):
        assert len(self.replay) >= batch_size
        self.updates += 1
        return {"updates": self.updates}

    def save(self, path):
        Path(path).write_text(json.dumps(dict(rows=len(self.replay), updates=self.updates)))

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text())
        learner = cls()
        learner.replay = [None] * state["rows"]
        learner.updates = state["updates"]
        return learner


class ExperimentTests(unittest.TestCase):
    def test_updates_start_at_declared_sample_and_initial_checkpoint_is_saved(self):
        binding = dict(mode="cold", training_case_ids=["case"], transition_budget=300,
            learning_starts=256, update_interval=1, checkpoint_every=128,
            episode_limit_controls=900, wall_seconds=3600,
            failure_policy="task_failures_within_budget_v1")
        case = dict(case_id="case", target_id="3", native={},
                    admission={"receipt_sha256": "a" * 64})
        handle = SimpleNamespace(env=SimpleNamespace(active_target_id="3"), reset_seed=42,
                                 close=lambda: None)

        def collect(handle, learner, review, asset, trace, **options):
            for index in range(300):
                learner.replay.append(None)
                options["after_step"](index+1)
            return dict(physical_failure=False, controls=300, success=False)

        app_module = ModuleType("isaaclab.app")
        app_module.AppLauncher = lambda **kwargs: SimpleNamespace(
            app=SimpleNamespace(close=lambda: None))
        torch = ModuleType("torch")
        torch.set_num_threads = lambda count: None
        review = {"evaluation_target": "3", "bounds": {"per_pick_steps": 900}, "initial_case": {}}
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(sys.modules, {"torch": torch, "isaaclab": ModuleType("isaaclab"),
                                      "isaaclab.app": app_module}), \
             patch.object(acquisition_qflex, "AcquisitionQflex", Learner), \
             patch.object(dense_acquisition_env, "open_dense_episode", return_value=handle), \
             patch.object(qflex_full_task, "collect_episode", side_effect=collect), \
             patch.object(qflex_reset_variation, "load_bank", return_value=None), \
             patch.object(qflex_reset_variation, "resolve_inputs", return_value=(review, {}, 42)):
            result = execute({"cases": [case]}, binding, frozen_config(0), Path(directory)/"run")
            self.assertEqual(result["updates"], 45)
            self.assertEqual(result["transitions"], 300)
            self.assertEqual(result["status"], "bounded_collection_complete")
            self.assertEqual([row["transitions"] for row in result["checkpoints"]], [0, 128, 256])
            updates = [json.loads(line) for line in
                       (Path(directory)/"run/updates.jsonl").read_text().splitlines()]
            self.assertEqual(updates[0]["transitions"], 256)
            self.assertEqual(updates[-1]["transitions"], 300)

    def test_tree_weighting_handles_unequal_validation_case_counts(self):
        outcomes = [dict(tree_id="a", success=False)]*3 + [dict(tree_id="b", success=True)]
        self.assertEqual(evaluation_metrics(outcomes)["tree_balanced_success_rate"], .5)

    def test_final_budget_policy_preserves_validation_trees(self):
        from harvest_rl.training.qflex_comparison import validate_manifest
        path = ROOT / "cases/comparison_manifest_v5.json"
        manifest = json.loads(path.read_text())
        manifest["selection_policy"] = "fixed_budget_final"
        self.assertIs(validate_manifest(manifest), manifest)
        self.assertEqual(sum(case["split"] == "validation" for case in manifest["cases"]), 3)


    def test_test_split_requires_a_completed_fixed_budget_run(self):
        import eval_qflex_full_task as evaluator
        from qflex_comparison import canonical_sha256
        from train_qflex_full_task import file_sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = json.loads((ROOT / "cases/comparison_manifest_v5.json").read_text())
            manifest["selection_policy"] = "fixed_budget_final"
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            checkpoint = root / "checkpoint.pkl"
            checkpoint.write_bytes(b"checkpoint")
            binding = dict(manifest_sha256=canonical_sha256(manifest),
                runner_sha256=file_sha256(ROOT / "scripts/train_qflex_full_task.py"),
                reward_sha256=file_sha256(ROOT / "harvest_rl/harvest_rl/training/qflex_full_task.py"),
                carry_rule="controlled_displacement_v1",
                carry_sources={name: file_sha256(ROOT / "harvest_rl/harvest_rl" / name)
                               for name in ("task_logic.py", "orchard_env.py")},
                basket_verifier_sha256=file_sha256(ROOT / "harvest_rl/harvest_rl/mounted_basket_verifier.py"),
                native_telemetry_sha256=file_sha256(ROOT / "harvest_rl/harvest_rl/mounted_native_telemetry.py"),
                selection_policy="fixed_budget_final", experiment_profile="comparison",
                transition_budget=100,
                test_case_ids=[case["case_id"] for case in manifest["cases"] if case["split"]=="test"],
                validation_case_ids=[case["case_id"] for case in manifest["cases"] if case["split"]=="validation"])
            binding_path = root / "binding.json"
            binding_path.write_text(json.dumps(binding))
            with patch("train_qflex_full_task.verify_native_case"), \
                 patch("qflex_reset_variation.load_bank", return_value=None):
                evaluator.preflight(manifest_path, binding_path, checkpoint, split="validation")
                for key, reason in (("carry_rule", "carry rule"), ("carry_sources", "carry rule"),
                                    ("basket_verifier_sha256", "basket verifier"),
                                    ("native_telemetry_sha256", "contact telemetry")):
                    changed = dict(binding)
                    changed[key] = "0"*64
                    binding_path.write_text(json.dumps(changed))
                    with self.assertRaisesRegex(ValueError, reason):
                        evaluator.preflight(manifest_path, binding_path, checkpoint, split="validation")
                binding_path.write_text(json.dumps(binding))
                with self.assertRaisesRegex(ValueError, "completed training result"):
                    evaluator.preflight(manifest_path, binding_path, checkpoint, split="test")
                result = dict(status="wall_time_budget", transitions=50,
                    checkpoint=str(checkpoint), checkpoint_sha256=file_sha256(checkpoint))
                (root/"RESULT.json").write_text(json.dumps(result))
                with self.assertRaisesRegex(ValueError, "completed training endpoint"):
                    evaluator.preflight(manifest_path, binding_path, checkpoint, split="test")
                result.update(status="bounded_collection_complete",transitions=100)
                (root/"RESULT.json").write_text(json.dumps(result))
                evaluator.preflight(manifest_path, binding_path, checkpoint, split="test")
                binding["experiment_profile"]="pilot"
                binding_path.write_text(json.dumps(binding))
                with self.assertRaisesRegex(ValueError, "validation cases only"):
                    evaluator.preflight(manifest_path, binding_path, checkpoint, split="test")


if __name__ == "__main__":
    unittest.main()
