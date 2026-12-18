"""Checks that cold and warm Qflex cannot silently change the case population."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "harvest_rl/harvest_rl/training/qflex_comparison.py"
SPEC = importlib.util.spec_from_file_location("qflex_comparison", SOURCE)
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)
RUNNER = Path(__file__).resolve().parents[1] / "scripts/train_qflex_full_task.py"
RUNNER_SPEC = importlib.util.spec_from_file_location("train_qflex_full_task", RUNNER)
runner = importlib.util.module_from_spec(RUNNER_SPEC)
RUNNER_SPEC.loader.exec_module(runner)
EVALUATOR = Path(__file__).resolve().parents[1] / "scripts/eval_qflex_full_task.py"
EVALUATOR_SPEC = importlib.util.spec_from_file_location("eval_qflex_full_task", EVALUATOR)
evaluator = importlib.util.module_from_spec(EVALUATOR_SPEC)
EVALUATOR_SPEC.loader.exec_module(evaluator)


def case(name, split, tree, target):
    return dict(case_id=name, split=split, tree_id=tree,
                tree_sha256=('%064x' % (len(tree) + ord(tree[-1]))),
                target_id=target, stance_id="parked_a", reset_seed=42,
                scene_sha256="a" * 64,
                admission=dict(status="admitted", receipt_sha256="b" * 64))


class ComparisonManifestTests(unittest.TestCase):
    def setUp(self):
        self.manifest = dict(schema=comparison.SCHEMA, task_sha256="c" * 64,
            runtime_lock_path="/tmp/qflex_test.lock",
            cases=[case("a", "train", "tree1", "28"),
                   case("b", "train", "tree1", "30"),
                   case("c", "train", "tree2", "13"),
                   case("v", "validation", "tree4", "16"),
                   case("d", "test", "tree3", "21")])

    def binding(self, mode):
        return comparison.run_binding(self.manifest, mode=mode, schedule_seed=7,
            episode_count=12, observation_contract="full_task_v1", action_dim=14,
            reward_sha256="d" * 64, qflex_config_sha256="e" * 64,
            runner_sha256="f" * 64, transition_budget=50000,
            update_interval=32, episode_limit_controls=900,
            wall_seconds=600, checkpoint_every=1024)

    def test_balanced_schedule_is_shared_across_initializations(self):
        cold = self.binding("cold")
        warm = self.binding("actor_warm_start")
        comparison.assert_matched_runs(cold, warm)
        self.assertEqual(set(cold["training_case_ids"]), {"a", "b", "c"})
        self.assertEqual({x: cold["training_case_ids"].count(x) for x in ("a", "b", "c")},
                         {"a": 4, "b": 4, "c": 4})

    def test_same_tree_in_test_is_rejected(self):
        bad = copy.deepcopy(self.manifest)
        bad["cases"][-1]["tree_sha256"] = bad["cases"][0]["tree_sha256"]
        with self.assertRaisesRegex(ValueError, "leaks"):
            comparison.validate_manifest(bad)

    def test_unadmitted_case_cannot_be_scheduled(self):
        bad = copy.deepcopy(self.manifest)
        bad["cases"][0]["admission"] = {"status": "candidate"}
        with self.assertRaisesRegex(ValueError, "unadmitted"):
            comparison.episode_schedule(bad, "train", 3, schedule_seed=1)

    def test_reward_or_case_changes_break_pairing(self):
        cold = self.binding("cold")
        warm = dict(cold, mode="actor_warm_start", reward_sha256="e" * 64)
        with self.assertRaisesRegex(ValueError, "reward_sha256"):
            comparison.assert_matched_runs(cold, warm)

    def test_failure_allowance_is_shared_and_bounded_by_run(self):
        cold = self.binding("cold")
        self.assertTrue(runner.failure_limit_reached(cold, 3))
        allowed = dict(cold, failure_policy="task_failures_within_budget_v1")
        self.assertFalse(runner.failure_limit_reached(allowed, 128))
        self.assertEqual(allowed["episode_budget"], 12)
        with self.assertRaisesRegex(ValueError, "failure_policy"):
            comparison.assert_matched_runs(allowed, dict(cold, mode="actor_warm_start"))
        comparison.assert_matched_runs(allowed, dict(allowed, mode="actor_warm_start"))

    def test_zero_exit_requires_result_and_matching_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(runner.worker_result_present(root))
            checkpoint = root / "final.pkl"
            checkpoint.write_bytes(b"checkpoint bytes")
            result = dict(status="user_stopped", checkpoint=str(checkpoint),
                checkpoint_sha256=runner.file_sha256(checkpoint))
            (root / "RESULT.json").write_text(json.dumps(result))
            self.assertTrue(runner.worker_result_present(root))
            checkpoint.write_bytes(b"changed")
            self.assertFalse(runner.worker_result_present(root))

    def test_fixed_final_uses_both_heldout_trees_without_validation_selection(self):
        plan = copy.deepcopy(self.manifest)
        plan["selection_policy"] = "fixed_final"
        plan["cases"][3]["split"] = "test"
        comparison.validate_manifest(plan)
        self.assertEqual(comparison.admitted_cases(plan, "validation"), [])
        cold = comparison.run_binding(plan, mode="cold", schedule_seed=7,
            episode_count=12, observation_contract="full_task_v1", action_dim=14,
            reward_sha256="d" * 64, qflex_config_sha256="e" * 64,
            runner_sha256="f" * 64, transition_budget=50000,
            update_interval=32, episode_limit_controls=900,
            wall_seconds=600, checkpoint_every=1024)
        self.assertEqual(cold["selection_policy"], "fixed_final")
        self.assertEqual(cold["validation_case_ids"], [])
        self.assertEqual(cold["test_case_ids"], ["v", "d"])
        warm = dict(cold, mode="actor_warm_start")
        comparison.assert_matched_runs(cold, warm)

    def test_fixed_final_rejects_validation_tree(self):
        plan = copy.deepcopy(self.manifest)
        plan["selection_policy"] = "fixed_final"
        with self.assertRaisesRegex(ValueError, "reserves all held-out"):
            comparison.validate_manifest(plan)

    def test_native_preflight_checks_case_bytes_without_simulator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for split in ("train", "validation", "test"):
                source = root / f"{split}_tree.json"
                review = root / f"{split}_review.json"
                asset = root / f"{split}_manifest.json"
                receipt = root / f"{split}_receipt.json"
                setup = root / f"{split}_setup.json"
                route = root / f"{split}_route.json"
                for path in (source, review):
                    path.write_text(json.dumps({"name": path.name}))
                digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
                asset.write_text(json.dumps(dict(source_tree_json=str(source),
                    files={"source_tree.json":digest(source)})))
                setup.write_text(json.dumps(dict(status="setup_passed_not_admitted", case_id=split,
                    actual_target_id="28", reset_seed=42, worlds=1, inventory_count=40,
                    target_attached=True, contacts_complete=True, safety_unsafe_collision=False,
                    safety_fallen=False, task_feasibility_checked=False)))
                route.write_text(json.dumps(dict(status="sampled_reach_path_clear", case_id=split,
                    samples=33, minimum_modeled_wood_gap_m=.02, modeled_path_only=True,
                    physical_success_claim=False)))
                receipt.write_text(json.dumps(dict(status="admitted",case_id=split,
                    admission_policy="measured_reset_sampled_reach_v1",
                    tree_sha256=digest(source),loaded_tree_sha256=digest(source),
                    scene_sha256=digest(review),target_id="28",reset_seed=42,
                    native_initialization_passed=True,contact_reporting_complete=True,
                    sampled_reach_path_clear=True,task_success_claim=False,
                    native_setup_evidence=dict(path=str(setup),sha256=digest(setup)),
                    reach_path_evidence=dict(path=str(route),sha256=digest(route)))))
                rows.append(dict(case_id=split, split=split, tree_id=split,
                    tree_sha256=digest(source), target_id="28", stance_id="parked",
                    reset_seed=42, scene_sha256=digest(review),
                    admission=dict(status="admitted", receipt_path=str(receipt),
                                   receipt_sha256=digest(receipt)),
                    native=dict(review_path=str(review), asset_manifest_path=str(asset),
                                asset_manifest_sha256=digest(asset), tree_path=str(source),
                                loaded_tree_sha256=digest(source))))
            task = dict(observation="qflex_full_pick_place_86_v1",
                reward="qflex_full_pick_place_reward_v1", action_dim=14,
                controller="qflex_only", success="named_mounted_target_deposit_v1")
            manifest = root / "cases.json"
            manifest.write_text(json.dumps(dict(schema=comparison.SCHEMA,
                task_sha256=comparison.canonical_sha256(task),
                runtime_lock_path=str(root / "sim.lock"), cases=rows)))
            data, cold, _ = runner.preflight(manifest, mode="cold", seed=1,
                schedule_seed=2, episodes=3, transition_budget=100,
                update_interval=32, episode_limit_controls=90,
                wall_seconds=600, checkpoint_every=1024)
            self.assertEqual(cold["training_case_ids"], ["train"] * 3)
            self.assertEqual(cold["reward_contract"], "qflex_full_pick_place_reward_v3")
            self.assertEqual(cold["task_sha256"], comparison.canonical_sha256(
                dict(task, reward=cold["reward_contract"], carry="controlled_displacement_v1")))
            fixed_manifest = json.loads(manifest.read_text())
            fixed_manifest["selection_policy"] = "fixed_final"
            fixed_manifest["cases"][1]["split"] = "test"
            manifest.write_text(json.dumps(fixed_manifest))
            _, fixed, _ = runner.preflight(manifest, mode="cold", seed=1,
                schedule_seed=2, episodes=3, transition_budget=100,
                update_interval=32, episode_limit_controls=90,
                wall_seconds=600, checkpoint_every=1024)
            binding_path = root / "binding.json"
            binding_path.write_text(json.dumps(fixed))
            checkpoint = root / "final.pkl"
            checkpoint.write_bytes(b"frozen checkpoint bytes")
            result_path = root / "RESULT.json"
            result_path.write_text(json.dumps(dict(status="stopped_for_inspection",
                transitions=90, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint))))
            with self.assertRaisesRegex(ValueError, "not the declared completed"):
                evaluator.preflight(manifest, binding_path, checkpoint, split="test")
            result_path.write_text(json.dumps(dict(status="bounded_collection_complete",
                transitions=100, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint))))
            _, _, heldout = evaluator.preflight(manifest, binding_path, checkpoint, split="test")
            self.assertEqual(set(heldout), {"validation", "test"})
            original_route = route.read_text()
            route.write_text("changed route evidence")
            with self.assertRaisesRegex(ValueError, "Changed admission evidence"):
                runner.preflight(manifest, mode="cold", seed=1,
                    schedule_seed=2, episodes=3, transition_budget=100,
                    update_interval=32, episode_limit_controls=90,
                    wall_seconds=600, checkpoint_every=1024)
            route.write_text(original_route)
            source.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed or missing"):
                runner.preflight(manifest, mode="cold", seed=1,
                    schedule_seed=2, episodes=3, transition_budget=100,
                    update_interval=32, episode_limit_controls=90,
                    wall_seconds=600, checkpoint_every=1024)


if __name__ == "__main__":
    unittest.main()
