"""Four-condition comparison protocol and reset checks. No simulator."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_cases
from grasp_curriculum import MIX, STAGES, ResetScheduler, summarize_progression
from run_qflex_experiment import build_plan
from train_qflex_full_task import preflight
from qflex_comparison import assert_matched_runs

CONFIG = ROOT / "configs/harvest_training/end_to_end_v1.json"


class SharedProtocolTests(unittest.TestCase):
    def test_paired_plans_and_real_screens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Relocate once. Share the computed documents across read-only plans.
            original, docs = prepare_cases.derive(root, selection_policy="fixed_budget_final")
            with patch.object(prepare_cases, "derive", return_value=(original, docs)):
                path = prepare_cases.relocate(root, selection_policy="fixed_budget_final")
                actor = root / "placeholder"
                actor.write_bytes(b"only check the plan, never deserialize")
                bindings = []
                def capture(*args, **kw):
                    result = preflight(*args, **kw)
                    bindings.append(result[1])
                    return result
                with patch("run_qflex_experiment.preflight", side_effect=capture):
                    for algorithm in ("qflex", "ppo"):
                        for mode in ("cold", "actor_warm_start"):
                            plan, cfg = build_plan(CONFIG, path, root / algorithm, profile="comparison",
                                algorithm=algorithm, mode=mode, seed=1,
                                actor_checkpoint=actor if mode != "cold" else None)
                            self.assertIn("--curriculum", plan["command"])
                            self.assertEqual(plan["objective"], "full_task")
                            self.assertEqual(plan["reward_version"], "v3")
                            self.assertEqual(plan["expected_updates"], 64 if algorithm == "ppo" else 16129)
                        assert_matched_runs(*bindings[-2:])
                self.assertEqual(len({b["shared_protocol_sha256"] for b in bindings}), 1)
                reference = json.loads((CONFIG.parent / "comparison_v1.json").read_text())
                for k in ("profiles", "evaluation", "learner", "seed_pairs", "optimizer"):
                    self.assertEqual(cfg[k], reference[k])
                schedulers = [ResetScheduler(b) for b in bindings]
                spec = bindings[0]["curriculum"]
                self.assertEqual(len(spec["reserved"]), 6)
                for pool in spec["pools"].values():
                    self.assertEqual(len({(r["tree"], r["fruit"]) for r in pool}), 6)
                    self.assertFalse(set(spec["reserved"]) & {r["scenario"] for r in pool})
                for quarter in range(4):
                    counts = Counter()
                    for i in range(10):
                        requests = [s.request(quarter*10+i, quarter*4096+i*400) for s in schedulers]
                        self.assertTrue(all(r == requests[0] for r in requests))
                        cid, sid, stage, joints = requests[0]
                        self.assertTrue(cid.startswith("qf_train"))
                        self.assertNotIn(sid, spec["reserved"])
                        self.assertEqual(joints is None, stage == "nominal")
                        counts[stage] += 1
                    self.assertEqual(tuple(10 * counts[k] for k in STAGES), MIX[quarter])
                with self.assertRaises(ValueError):
                    schedulers[0].request(40, 16384)
                with self.assertRaisesRegex(ValueError, "Changed curriculum screen"):
                    with patch.dict("grasp_curriculum.SCREENS", {"backoff": "0" * 64}):
                        build_plan(CONFIG, path, root / "bad", profile="pilot", mode="cold", seed=0)

    def test_rollup_uses_actual_controls_and_verified_outcomes(self):
        rows = [dict(curriculum_quarter=1, curriculum_stage="formation", controls=45,
                     longest_attached_grasp=7, retention_success=True, success=False,
                     physical_failure=True, credited_milestones=["grasp_contact", "detached"])]
        self.assertEqual(summarize_progression(rows), [dict(quarter=1, stage="formation",
            episodes=1, controls=45, attached_grasps=1, holds=1, placements=0,
            physical_failures=1, detached=1, carried=0, released=0)])

    def test_only_verified_placement_ends_successful_sequence(self):
        from harvest_rl.training import qflex_full_task as task
        state = dict(apple_attached=[True], grasp_contact=[False], carried=[False], released=[False])
        env = NS(get_state=lambda: state, episode_length_buf=[0], dense_timeout_reached=False)
        cycle = NS(events=[], deposited=set())
        flags = []
        learner = NS(record=lambda *args, **kw: flags.append(kw))
        policy = NS(last_observation={"policy": np.zeros((1, 86))},
                    last_raw=np.zeros((1, 14)), last_executed=np.zeros((1, 14)))
        adapter = NS(task=NS(detached_seen=False, carried_seen=False), last_decision=None,
                     stopped=False, action=lambda: policy.last_raw, observation_view=None)

        def step(_):
            env.episode_length_buf[0] += 1
            n = env.episode_length_buf[0]
            state.update(apple_attached=[n < 6], grasp_contact=[n < 8],
                         carried=[n >= 7], released=[n >= 8])
            adapter.task.detached_seen = n >= 6
            adapter.task.carried_seen = n >= 7
            adapter.last_decision = NS(evidence=NS(
                sample=n, target_id="15", calibrated_contacts=True, opposing_grasp=n < 8,
                physical_detachment_verified=n >= 6, released=n >= 8, inside_basket=n >= 8,
                named_task_success=n == 9))
            if n == 9:
                cycle.deposited.add("15")
                adapter.last_result = NS(valid=True, retained_ids={"15"})

        env.step = step
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(task, "make_native_adapter", return_value=(adapter, policy, cycle)), \
             patch.object(task, "reward_proximity", return_value=(0., None)), \
             patch.object(task, "terminal_observation", return_value=policy.last_observation):
            trace = Path(tmp) / "trace.jsonl"
            result = task.collect_episode(NS(env=env), learner, {"evaluation_target": "15"},
                {}, trace, task_limit_controls=900, require_ungrasped=True)
            self.assertTrue(result["success"])
            self.assertEqual(result["longest_attached_grasp"], 5)
            self.assertEqual(result["return_sum"], 24.5)
            self.assertEqual([r["terminated"] for r in flags], [False] * 8 + [True])
            self.assertEqual(set(result["credited_milestones"]),
                             {"grasp_contact", "detached", "carried", "released"})


class AcquisitionFirstTests(unittest.TestCase):
    def test_four_plans(self):
        self.check_plans("end_to_end_v2.json", 65026)

    def test_detachment_plans(self):
        self.check_plans("end_to_end_v3.json", 64771)

    def check_plans(self, config_name, qflex_updates):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, docs = prepare_cases.derive(root, selection_policy="fixed_budget_final")
            with patch.object(prepare_cases, "derive", return_value=(original, docs)):
                path = prepare_cases.relocate(root, selection_policy="fixed_budget_final")
                actor = root / "placeholder"
                actor.write_bytes(b"preflight only")
                hashes = set()
                for algo in ("qflex", "ppo"):
                    for mode in ("cold", "actor_warm_start"):
                        plan, _ = build_plan(CONFIG.with_name(config_name), path,
                            root / algo, profile="comparison", algorithm=algo, mode=mode,
                            seed=0, actor_checkpoint=actor if mode != "cold" else None)
                        hashes.add(plan["shared_protocol_sha256"])
                        self.assertEqual(plan["expected_updates"], 256 if algo == "ppo" else qflex_updates)
                        self.assertEqual(plan["validation_transitions"], list(range(0,65537,16384)))
                self.assertEqual(len(hashes), 1)

    def test_switch_and_stops(self):
        from train_qflex_full_task import episode_settings, scheduled_updates, training_stop
        b = dict(curriculum=dict(schema="end_to_end_v2"), episode_limit_controls=900,
                 transition_budget=65536, update_interval=1, learning_starts=256)
        self.assertEqual(episode_settings(b, 16380), dict(objective="acquisition_v1",
            reward_version="v4", task_limit_controls=180, collection_limit_controls=4))
        self.assertEqual(episode_settings(b, 16384), dict(objective="full_task",
            reward_version="v3", task_limit_controls=900, collection_limit_controls=900))
        updates = scheduled_updates(b)
        self.assertIn(16384, updates)
        self.assertNotIn(16639, updates)
        self.assertIn(16640, updates)
        rows = [dict(objective="acquisition_v1", acquisition_success=False)]
        self.assertIsNone(training_stop(rows, 16383))
        self.assertEqual(training_stop(rows, 16384), "no_verified_acquisition")
        rows[0]["acquisition_success"] = True
        self.assertIsNone(training_stop(rows, 16384))
        rows.append(dict(objective="full_task", longest_attached_grasp=0,
                         credited_milestones=[], success=False))
        self.assertEqual(training_stop(rows, 32841), "no_full_task_grasp_or_detachment")
        rows[-1]["longest_attached_grasp"] = 1
        self.assertIsNone(training_stop(rows, 32841))

    def test_detachment_settings(self):
        from train_qflex_full_task import episode_settings, scheduled_updates, training_stop
        schema = "end_to_end_v3"
        b = dict(curriculum=dict(schema=schema), episode_limit_controls=900,
                 transition_budget=65536, update_interval=1, learning_starts=256)
        self.assertEqual(episode_settings(b, 16383)["reward_version"], "v4")
        self.assertEqual(episode_settings(b, 16384)["task_limit_controls"], 300)
        self.assertEqual(episode_settings(b, 32765)["collection_limit_controls"], 3)
        self.assertEqual(episode_settings(b, 32768)["objective"], "full_task")
        updates = scheduled_updates(b)
        self.assertIn(32768, updates)
        self.assertNotIn(33023, updates)
        self.assertIn(33024, updates)
        rows = [dict(objective="controlled_detach_v1", controlled_detachment=False)]
        self.assertEqual(training_stop(rows,32768,schema),"no_controlled_detachment")
        rows[0]["controlled_detachment"]=True
        self.assertIsNone(training_stop(rows,32768,schema))
        self.assertEqual(training_stop(rows,49200,schema),"no_full_task_grasp_or_placement")

    def test_continuous_opposition(self):
        from qflex_full_task import ControlledDetach, controlled_reward
        for seq, count in [([True]*10,1), ([True]*5,0), ([True,False]+[True]*10,0)]:
            d=ControlledDetach()
            self.assertEqual(sum(d.update(detached=True, opposing=v, attached_grasp_seen=True)
                                 for v in seq),count)
        terms=dict(detached=2.)
        controlled_reward(terms,terminal=False,collision=False,completed=False)
        self.assertAlmostEqual(sum(terms.values()),.49)
        terms=dict(detached=0.,physical_failure=-10.)
        controlled_reward(terms,terminal=True,collision=True,completed=False)
        self.assertEqual(sum(terms.values()),-11.)

    def test_detachment_collector(self):
        from harvest_rl.training import qflex_full_task as task
        state=dict(apple_attached=[True],grasp_contact=[False],carried=[False],released=[False])
        env=NS(get_state=lambda:state,episode_length_buf=[0],dense_timeout_reached=False,active_target_id="15")
        cycle=NS(events=[],deposited=set())
        flags=[]
        learner=NS(record=lambda *args,**kw:flags.append(kw))
        obs=np.zeros((1,86));obs[0,64]=1
        policy=NS(last_observation={"policy":obs},last_raw=np.zeros((1,14)),
                  last_executed=np.zeros((1,14)),unsafe_collision=False)
        adapter=NS(task=NS(detached_seen=False,carried_seen=False),last_decision=None,
                   stopped=False,action=lambda:policy.last_raw,observation_view=None)
        def step(_):
            env.episode_length_buf[0]+=1
            n=env.episode_length_buf[0]
            state.update(apple_attached=[n<3],grasp_contact=[True])
            adapter.task.detached_seen=n>=3
            adapter.last_decision=NS(evidence=NS(sample=n,target_id="15",calibrated_contacts=True,
                opposing_grasp=True,physical_detachment_verified=n>=3,released=False,inside_basket=False))
        env.step=step
        with tempfile.TemporaryDirectory() as tmp, patch.object(task,"make_native_adapter",
                return_value=(adapter,policy,cycle)), patch.object(task,"reward_proximity",return_value=(0.,None)), patch.object(
                task,"terminal_observation",return_value=policy.last_observation):
            result=task.collect_episode(NS(env=env),learner,{"evaluation_target":"15"},{},
                Path(tmp)/"trace",task_limit_controls=300,objective="controlled_detach_v1",reward_version="v5")
            self.assertEqual(result["controls"],8)
            self.assertTrue(result["controlled_detachment"])
            self.assertFalse(result["success"])
            self.assertAlmostEqual(result["return_sum"],2.43)
            self.assertEqual([r["terminated"] for r in flags],[False]*7+[True])

    def test_rehearsal_plans(self):
        self.check_plans("rehearsal_v1.json", 65281)

    def test_rehearsal_cycles(self):
        from grasp_curriculum import REHEARSAL
        from train_qflex_full_task import episode_settings, training_stop
        pools={s:[dict(tree=1,fruit=1,case_id="t",scenario=s,joints={})] for s in STAGES}
        b=dict(transition_budget=65536,episode_limit_controls=900,schedule_seed=1000,
               training_case_ids=["t"]*40,training_scenario_ids=["n"]*40,
               curriculum=dict(schema="rehearsal_v1",episode_cycles=REHEARSAL,pools=pools,weights=MIX))
        scheduler=ResetScheduler(b)
        for q,expected in enumerate([(10,0,0),(3,7,0),(2,3,5),(1,1,8)]):
            c=Counter()
            for i in range(10):
                t=q*16384+i*50
                _,_,stage,_=scheduler.request(q*10+i,t)
                settings=episode_settings(b,t,scheduler.objective)
                c[settings["objective"]]+=1
                if scheduler.objective=="acquisition_v1":
                    self.assertEqual((stage,settings["reward_version"],settings["task_limit_controls"]),
                                     ("formation","v4",180))
            self.assertEqual(tuple(c[k] for k in ("acquisition_v1","controlled_detach_v1","full_task")),expected)
        self.assertEqual(episode_settings(b,32767,"acquisition_v1")["collection_limit_controls"],1)
        self.assertEqual(training_stop([dict(objective="acquisition_v1",acquisition_success=True)],
                                       49152,"rehearsal_v1"),"no_full_task_grasp_or_placement")

    def test_objective_labels(self):
        import torch
        from harvest_rl.training.qflex_full_task import QflexOnlyPolicy, OBJECTIVE_BITS
        env=NS(episode_length_buf=[2],max_episode_length=900)
        view=NS(_env=env,get_state=lambda:dict(carried=[False],released=[False],basket_supported=[False]))
        policy=QflexOnlyPolicy(NS(config=dict(obs_dim=88))).bind(view)
        obs={"policy":torch.zeros(1,82)}
        self.assertEqual(policy.observe(obs)["policy"][0,-2:].tolist(),[0.,0.])
        for task,bits in OBJECTIVE_BITS.items():
            policy.objective=task
            self.assertEqual(policy.observe(obs)["policy"][0,-2:].tolist(),list(bits))

    def test_rehearsal_qflex_replay_and_actor_copy(self):
        import importlib.util
        if not importlib.util.find_spec("jax"):
            self.skipTest("Optional Qflex dependency")
        from harvest_rl.training.acquisition_qflex import AcquisitionQflex
        from train_qflex_full_task import frozen_config, REHEARSAL_CONTRACT
        cfg = frozen_config(0, REHEARSAL_CONTRACT)
        model = AcquisitionQflex(**cfg)
        for code in ((1.,0.),(0.,1.),(0.,0.)):
            x = np.zeros((1,88),dtype=np.float32)
            x[0,-2:] = code
            model.record(x,np.zeros((1,14)),.5,x,terminated=code==(1.,0.))
        self.assertEqual([a[3] for a in model.replay],[1.,0.,0.])
        self.assertTrue(all(np.array_equal(a[0][-2:],a[4][-2:]) for a in model.replay))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"source.pkl"
            model.save(path)
            dest=AcquisitionQflex(**dict(cfg,seed=1))
            dest.initialize_actor_from(path)
            self.assertFalse(dest.replay)
            self.assertEqual(dest.updates,0)

    def test_rehearsal_ppo_actor_copy(self):
        import importlib.util
        if not importlib.util.find_spec("rsl_rl"):
            self.skipTest("Optional PPO dependency")
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        from train_qflex_full_task import frozen_ppo_config, REHEARSAL_CONTRACT
        with tempfile.TemporaryDirectory() as tmp:
            model=FullTaskPPO(**frozen_ppo_config(0,REHEARSAL_CONTRACT))
            dest=FullTaskPPO(**frozen_ppo_config(1,REHEARSAL_CONTRACT))
            path=Path(tmp)/"source.pt"
            model.save(path)
            dest.initialize_actor_from(path)
            x=np.zeros((1,88),dtype=np.float32)
            np.testing.assert_array_equal(model.act(x,deterministic=True),dest.act(x,deterministic=True))
            self.assertEqual(dest.transitions,0)
