"""Test the development guard without opening a simulator or a live run."""
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'harvest_rl')]
from train_qflex_full_task import critic_guard_reason, execute, frozen_config, PROGRESS_CONTRACT
from harvest_rl.training import acquisition_qflex, dense_acquisition_env, qflex_full_task, qflex_reset_variation
from test_qflex_experiment import Learner


class CadenceTests(unittest.TestCase):
    def test_profile_changes_only_qflex_schedule_and_guard(self):
        folder = ROOT/'configs/harvest_training'
        old = json.loads((folder/'stage1_visible_v4_8k.json').read_text())
        new = json.loads((folder/'stage1_cadence_v1.json').read_text())
        self.assertEqual(new.pop("qflex_critic_guard"),"terminal_mae_v1")
        self.assertEqual(new["training"]["update_interval"],4)
        old["training"]["update_interval"] = 4
        for k in ("experiment","rationale"):
            old.pop(k)
            new.pop(k)
        self.assertEqual(old,new)

    def test_no_trigger_with_insufficient_evidence(self):
        self.assertIsNone(critic_guard_reason(dict(terminals=0)))
        self.assertIsNone(critic_guard_reason(dict(penalty=dict(count=15,mae=40))))
        self.assertIsNone(critic_guard_reason(dict(penalty=dict(count=16,mae=9.99))))
        self.assertTrue(critic_guard_reason(dict(penalty=dict(count=16,mae=10))))

    def test_guard_saves_checkpoint_and_finishes_current_episode(self):
        class BadCritic(Learner):
            def terminal_calibration(self):
                return dict(terminals=20,penalty=dict(count=20,median=2.,mae=12.))
        binding = dict(mode="cold",training_case_ids=["case"]*4,transition_budget=512,
                       learning_starts=256,update_interval=4,checkpoint_every=256,
                       episode_limit_controls=180,wall_seconds=3600,critic_guard="terminal_mae_v1",
                       failure_policy="task_failures_within_budget_v1")
        case = dict(case_id="case",target_id="3",native={},admission={"receipt_sha256":"a"*64})
        handle = NS(env=NS(active_target_id="3"),reset_seed=42,close=lambda:None)
        def collect(handle,learner,review,asset,trace,**options):
            for i in range(140):
                learner.replay.append(None)
                options["after_step"](i+1)
            return dict(physical_failure=True,controls=140,success=False)
        app = ModuleType("isaaclab.app")
        app.AppLauncher=lambda **kwargs:NS(app=NS(close=lambda:None))
        torch=ModuleType("torch")
        torch.set_num_threads=lambda _:None
        review=dict(evaluation_target="3",bounds=dict(per_pick_steps=900),initial_case={})
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(sys.modules,dict(torch=torch,isaaclab=ModuleType("isaaclab"),**{"isaaclab.app":app})), \
             patch.object(acquisition_qflex,"AcquisitionQflex",BadCritic), \
             patch.object(dense_acquisition_env,"open_dense_episode",return_value=handle), \
             patch.object(qflex_full_task,"collect_episode",side_effect=collect), \
             patch.object(qflex_reset_variation,"load_bank",return_value=None), \
             patch.object(qflex_reset_variation,"resolve_inputs",return_value=(review,{},42)):
            run=Path(tmp)/"run"
            result=execute({"cases":[case]},binding,frozen_config(0,PROGRESS_CONTRACT),run)
            self.assertEqual(result["status"],"stopped_for_inspection")
            self.assertEqual(result["transitions"],280)
            self.assertEqual(result["updates"],7)
            self.assertEqual(result["critic_stop"]["transitions"],256)
            self.assertTrue(Path(result["checkpoints"][-1]["path"]).is_file())
            self.assertEqual(json.loads((run/"critic_calibration.jsonl").read_text())["penalty"]["mae"],12.)
