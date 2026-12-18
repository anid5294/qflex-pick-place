"""IK-teacher demonstrations, actor fitting and verified actor-only initialization (CPU, synthetic)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "harvest_rl"), str(ROOT / "tests")]
from train_qflex_full_task import frozen_config, frozen_ppo_config
from harvest_rl.training import ik_demonstrations as D
from harvest_rl.training import actor_warm_start as W
from harvest_rl.training.acquisition_qflex import AcquisitionQflex, jax
from harvest_rl.training.full_task_ppo import FullTaskPPO

STABILITY = D.STABILITY_CONTRACT
BASE = D.OBSERVATION_CONTRACT
TRACE = ROOT / "outputs/ik_placement_apple30_v11/reference_qflex.jsonl"


def synthetic(contract=STABILITY, n=240, seed=0, reserved=True):
    """Two training episodes; labels a smooth bounded function of observations."""
    dim = D.contract_dim(contract)
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, dim)).astype(np.float32)
    weights = rng.normal(size=(dim, 14)).astype(np.float32) / np.sqrt(dim)
    act = (.4 * np.tanh(obs @ weights)).astype(np.float32)
    scale = rng.uniform(.35, 1., n).astype(np.float32)
    executed = act.copy()
    executed[:, :7] *= scale[:, None]
    episodes = []
    for i, (rows, success) in enumerate(((np.arange(0, 3*n//4), True), (np.arange(3*n//4, n), False))):
        k = len(rows)
        summary = dict(episode_id=f"e{i}", case_id="qf_train_c", scenario_id="qf_train_c__r0", tree="t",
                       target_id="1", split="train", owner=D.TEACHER_OWNER, controls=k, success=success,
                       termination="placement_success" if success else "teacher_stop:lost_grip",
                       milestones={}, acquisition_success=success, reward_version="v3",
                       teacher_sha256="teacher", trace_sha256="trace", reservation_checked=reserved)
        terminal = np.zeros(k, bool)
        terminal[-1] = success
        episodes.append((summary, dict(observations=obs[rows], actions=act[rows], executed=executed[rows],
                                       executed_available=np.ones(k, bool), step=np.arange(1, k+1),
                                       milestones=np.zeros((k, 4), bool), terminal=terminal)))
    return D.combine(episodes, contract=contract, collection=dict(episodes=2, controls=n, simulator_seconds=1.))


class Fixture:
    """Fitted checkpoints shared by tests (fitting cost paid once)."""
    root = None

    @classmethod
    def build(cls):
        if cls.root is None:
            cls.tmp = tempfile.TemporaryDirectory()
            cls.root = Path(cls.tmp.name)
            for contract in (STABILITY, BASE):
                demos = cls.root / f"{contract}.npz"
                synthetic(contract).save(demos)
                for algorithm in ("ppo", "qflex"):
                    make = frozen_ppo_config if algorithm == "ppo" else frozen_config
                    W.fit_and_save(algorithm, make(0, contract), demos, cls.path(algorithm, contract),
                                   steps=200, batch_size=64, learning_rate=3e-3, seed=0)
        return cls

    @classmethod
    def path(cls, algorithm, contract):
        return cls.root / f"{algorithm}_{contract}" if algorithm == "ppo" else cls.root / f"{algorithm}_{contract}.pkl"

    @classmethod
    def sidecar(cls, algorithm, contract):
        return json.loads(Path(str(cls.path(algorithm, contract)) + W.SIDE_CAR).read_text())


def ppo(contract=STABILITY, seed=0):
    return FullTaskPPO(**frozen_ppo_config(seed, contract))


def qflex(contract=STABILITY, seed=0):
    return AcquisitionQflex(**frozen_config(seed, contract))


class DemonstrationFormat(unittest.TestCase):
    def test_round_trip_and_selection(self):
        demos = synthetic()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "demos.npz"
            digest = demos.save(path)
            loaded = D.Demonstrations.load(path)
            self.assertEqual(digest, D.sha256(path))
            np.testing.assert_array_equal(loaded.actions, demos.actions)
            self.assertEqual(loaded.meta, demos.meta)
            with self.assertRaises(FileExistsError):
                demos.save(path)
        rows, info = demos.select("placement_success")
        self.assertEqual((len(rows), info["episodes"]), (180, ["e0"]))
        self.assertEqual(len(demos.select("all")[0]), 240)
        self.assertEqual(demos.meta["action_contract"]["semantics"], "bounded_pre_governor_command")

    def test_rejections(self):
        demos = synthetic()
        cases = {
            "unbounded label": lambda d: d.actions.__setitem__((0, 0), 1.5),
            "double governor": lambda d: d.executed.__setitem__((0, slice(0, 7)), d.actions[0, :7] * 2),
            "post-governor hand": lambda d: d.executed.__setitem__((0, 9), d.actions[0, 9] + .1),
            "validation split": lambda d: d.meta["episodes"][1].__setitem__("split", "validation"),
            "non-teacher": lambda d: d.meta["episodes"][0].__setitem__("owner", "qflex"),
            "early terminal": lambda d: d.terminal.__setitem__(3, True),
            "nonfinite": lambda d: d.observations.__setitem__((5, 5), np.nan),
        }
        for name, corrupt in cases.items():
            copy = D.Demonstrations(**{k: (v.copy() if isinstance(v, np.ndarray) else json.loads(json.dumps(v)))
                                       for k, v in vars(demos).items()})
            corrupt(copy)
            with self.assertRaises(ValueError, msg=name):
                copy.validate()

    @unittest.skipUnless(TRACE.is_file(), "local v11 teacher trace not present")
    def test_existing_teacher_trace(self):
        kw = dict(episode_id="v11", case_id="qf_train_seed42_fruit30_v1", scenario_id="qf_train_seed42_fruit30_v1__r00",
                  tree="seed42", target_id="30", split="train", teacher_sha256="t")
        summary, arrays = D.episode_from_trace(TRACE, contract=BASE, **kw)
        self.assertEqual((summary["controls"], summary["termination"]), (453, "placement_success"))
        self.assertTrue(all(summary["milestones"].values()))
        scale = D.governor_scale(arrays["actions"], arrays["executed"])
        self.assertTrue(((scale >= .35 - 1e-6) & (scale <= 1)).all())
        with self.assertRaisesRegex(ValueError, "86 fields"):
            D.episode_from_trace(TRACE, contract=STABILITY, **kw)


class Fitting(unittest.TestCase):
    def test_both_algorithms_reduce_imitation_error_on_same_rows(self):
        f = Fixture.build()
        a, b = (f.sidecar(alg, STABILITY) for alg in ("ppo", "qflex"))
        self.assertEqual(a["selection"], b["selection"])
        self.assertEqual(a["demonstrations_sha256"], b["demonstrations_sha256"])
        for side in (a, b):
            self.assertLess(side["fit"]["after_mse"], .1 * side["fit"]["before_mse"])
            self.assertEqual(side["costs"]["teacher_collection"]["simulator_seconds"], 1.)
            self.assertGreater(side["costs"]["teacher_fitting"]["seconds"], 0)
        self.assertEqual(a["fit"]["objective"], "actor_mean_mse")
        self.assertEqual(b["fit"]["objective"], "conditional_flow_matching")

    def test_endpoint_matches_deployed_flow(self):
        demos = synthetic(n=64)
        rows, _ = demos.select("all")
        learner, report = W.fit_qflex_actor(frozen_config(0, STABILITY), demos, rows,
                                            steps=3, batch_size=32, reference="mean_endpoint")
        self.assertEqual(report["endpoint_weight"], 1.)
        a = learner.algorithm
        x = demos.observations[rows]
        expected = jax.vmap(lambda row: a.agent.get_deterministic_action(
            a.get_policy_params(), a.get_policy_state(), row[None])[0])(x)
        mse = np.mean((np.clip(np.asarray(expected), -1, 1) - demos.actions[rows])**2)
        self.assertAlmostEqual(report["after_mse"], mse, places=5)
        W._verify_fresh_non_actor(learner)

    def test_calibrated_reference_keeps_weights_and_has_sample_variation(self):
        demos = synthetic(n=120)
        rows, _ = demos.select("all")
        learner, report = W.fit_qflex_actor(frozen_config(0, STABILITY), demos, rows,
                                            steps=2, batch_size=32, reference="calibrated")
        self.assertIn("reference_gn_state", report["fitted"])
        a = learner.algorithm
        p = a.state.params
        cold = qflex().algorithm.state.params
        for x, y in zip(jax.tree.leaves(p.reference_gn), jax.tree.leaves(cold.reference_gn)):
            np.testing.assert_array_equal(x, y)
        samples = [a.agent.evaluate_reference(jax.random.key(i), p.reference_gn,
                   p.reference_gn_state, demos.observations[rows], is_training=False)[0]
                   for i in (0, 1)]
        self.assertTrue(np.isfinite(samples).all())
        self.assertGreater(np.mean(np.abs(samples[0] - samples[1])), .01)

    def test_qflex_reference_mean_mode_preserves_critics(self):
        demos = synthetic(n=120)
        rows, _ = demos.select("all")
        learner, report = W.fit_qflex_actor(frozen_config(0, STABILITY), demos, rows, steps=60,
                                            batch_size=32, learning_rate=3e-3, reference="mean")
        self.assertLess(report["after_mse"], report["before_mse"])
        self.assertIn("reference_gn", report["fitted"])
        cold = qflex().algorithm
        p = cold.state.params
        apply = cold.agent.flow.reference_gn.apply
        x = demos.observations[rows]
        _, calibrated = apply(p.reference_gn, p.reference_gn_state, x, is_training=True)
        (_, std), _ = apply(p.reference_gn, calibrated, x, is_training=False)
        expected = np.sqrt(np.mean(np.log(np.asarray(std)) ** 2))
        self.assertAlmostEqual(report["log_std_target_rms"], expected, places=5)
        self.assertEqual(report["log_std_target"], "frozen_calibrated_reference")
        for name in ("q1", "q2", "target_q1", "target_q2", "log_alpha"):
            for x, y in zip(jax.tree.leaves(getattr(learner.algorithm.state.params, name)),
                            jax.tree.leaves(getattr(qflex().algorithm.state.params, name))):
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_unchecked_reservation_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "demos.npz"
            synthetic(reserved=False, n=40).save(path)
            with self.assertRaisesRegex(ValueError, "reservations"):
                W.fit_and_save("ppo", frozen_ppo_config(0, STABILITY), path, Path(d) / "a", steps=2)
            W.fit_and_save("ppo", frozen_ppo_config(0, STABILITY), path, Path(d) / "a", steps=2,
                           allow_unchecked_reservation=True)


class Initialization(unittest.TestCase):
    def test_ppo_actor_only(self):
        f = Fixture.build()
        cold, warm = ppo(), ppo()
        self.assertEqual(W.initialize(cold, mode="cold"), dict(mode="cold", actor_checkpoint=None))
        record = W.initialize(warm, mode="actor_warm_start", actor_checkpoint=f.path("ppo", STABILITY))
        self.assertEqual(record["observation_contract"], STABILITY)
        side = f.sidecar("ppo", STABILITY)
        with torch.no_grad():
            out = warm.policy.act_inference(torch.tensor(side["probe_observations"]))
        np.testing.assert_allclose(out.numpy(), side["probe_actions"], rtol=0, atol=1e-6)
        fitted = FullTaskPPO.load(f.path("ppo", STABILITY))
        a, b, c = warm.policy.state_dict(), cold.policy.state_dict(), fitted.policy.state_dict()
        for k in b:
            if k.startswith("actor."):
                self.assertTrue(torch.equal(a[k], c[k]), k)
                self.assertFalse(torch.equal(a[k], b[k]), k)
            else:
                self.assertTrue(torch.equal(a[k], b[k]), k)
        self.assertTrue(torch.equal(warm._rng, cold._rng))
        self.assertEqual((warm.transitions, warm.updates, warm.rollout_rows, warm.alg.optimizer.state), (0, 0, 0, {}))
        self.assertEqual(warm.config, cold.config)

    def test_qflex_actor_only(self):
        f = Fixture.build()
        cold, warm = qflex(), qflex()
        record = W.initialize(warm, mode="actor_warm_start", actor_checkpoint=f.path("qflex", STABILITY))
        self.assertIn("velocity_field", record["copied"])
        side = f.sidecar("qflex", STABILITY)
        from harvest_rl.training.vector_qflex import BatchedPolicy
        np.testing.assert_allclose(BatchedPolicy(warm)(np.asarray(side["probe_observations"], np.float32),
                                                       deterministic=True), side["probe_actions"], rtol=0, atol=1e-6)
        same = lambda x, y: all(np.array_equal(np.asarray(p), np.asarray(q))
                                for p, q in zip(jax.tree.leaves(x), jax.tree.leaves(y)))
        pw, pc = warm.algorithm.state.params, cold.algorithm.state.params
        self.assertFalse(same(pw.velocity_field, pc.velocity_field))
        # Same fitting seed and fresh reference: the exploration source is the cold one.
        for name in pw._fields:
            if name not in ("velocity_field", "velocity_field_state"):
                self.assertTrue(same(getattr(pw, name), getattr(pc, name)), name)
        self.assertTrue(same(warm.algorithm.state.opt_state, cold.algorithm.state.opt_state))
        self.assertEqual((warm.replay, warm.updates, warm.cursor), ([], 0, 0))
        self.assertEqual(warm.config, cold.config)

    def test_rejections(self):
        f = Fixture.build()
        with self.assertRaisesRegex(ValueError, "another algorithm"):
            W.initialize(qflex(), mode="actor_warm_start", actor_checkpoint=f.path("ppo", STABILITY))
        with self.assertRaisesRegex(ValueError, "contract"):
            W.initialize(ppo(BASE), mode="actor_warm_start", actor_checkpoint=f.path("ppo", STABILITY))
        with self.assertRaisesRegex(ValueError, "contract"):
            W.initialize(qflex(BASE), mode="actor_warm_start", actor_checkpoint=f.path("qflex", STABILITY))
        with self.assertRaises(ValueError):
            W.initialize(ppo(), mode="cold", actor_checkpoint=f.path("ppo", STABILITY))
        with self.assertRaises(ValueError):
            W.initialize(ppo(), mode="actor_warm_start")
        with self.assertRaises(ValueError):
            W.initialize(ppo(), mode="warm")
        used = qflex()
        used.record(np.zeros((1, 121), np.float32), np.zeros((1, 14), np.float32), 0., np.zeros((1, 121), np.float32))
        with self.assertRaisesRegex(ValueError, "first RL transition"):
            W.initialize(used, mode="actor_warm_start", actor_checkpoint=f.path("qflex", STABILITY))
        wide = FullTaskPPO(**dict(frozen_ppo_config(0, STABILITY), hidden_sizes=(32, 32)))
        with self.assertRaisesRegex(ValueError, "architecture"):
            W.initialize(wide, mode="actor_warm_start", actor_checkpoint=f.path("ppo", STABILITY))
        with tempfile.TemporaryDirectory() as d:
            import shutil
            # Tampered checkpoint bytes, missing sidecar, and an RL-experienced source.
            copy = Path(d) / "tampered.pkl"
            shutil.copy(f.path("qflex", STABILITY), copy)
            shutil.copy(str(f.path("qflex", STABILITY)) + W.SIDE_CAR, str(copy) + W.SIDE_CAR)
            with copy.open("ab") as stream:
                stream.write(b"0")
            with self.assertRaisesRegex(ValueError, "provenance"):
                W.initialize(qflex(), mode="actor_warm_start", actor_checkpoint=copy)
            bare = Path(d) / "bare.pkl"
            shutil.copy(f.path("qflex", STABILITY), bare)
            with self.assertRaises(FileNotFoundError):
                W.initialize(qflex(), mode="actor_warm_start", actor_checkpoint=bare)
            trained = AcquisitionQflex.load(f.path("qflex", STABILITY))
            trained.record(np.zeros((1, 121), np.float32), np.zeros((1, 14), np.float32), 0.,
                           np.zeros((1, 121), np.float32))
            experienced = Path(d) / "experienced.pkl"
            trained.save(experienced)
            side = dict(f.sidecar("qflex", STABILITY), checkpoint_sha256=D.sha256(experienced))
            Path(str(experienced) + W.SIDE_CAR).write_text(json.dumps(side))
            with self.assertRaisesRegex(ValueError, "RL experience"):
                W.initialize(qflex(), mode="actor_warm_start", actor_checkpoint=experienced)


class Collectors(unittest.TestCase):
    def test_vector_qflex_accepts_warm_learner(self):
        from test_vector_qflex import Fake
        from harvest_rl.training.vector_qflex import Trainer, collect
        f = Fixture.build()
        learner = qflex(BASE)
        W.initialize(learner, mode="actor_warm_start", actor_checkpoint=f.path("qflex", BASE))
        trainer = Trainer(learner, learning_starts=8, batch_size=4)
        stats = collect(Fake(), learner, trainer=trainer, ticks=8)
        self.assertEqual((len(learner.replay), trainer.transitions), (stats["controls"], stats["controls"]))
        self.assertGreater(learner.updates, 0)

    def test_vector_ppo_accepts_warm_learner(self):
        from test_vector_ppo import Fake
        from harvest_rl.training.vector_ppo import collect, initialize
        f = Fixture.build()
        learner = FullTaskPPO(**dict(frozen_ppo_config(0, BASE), rollout_steps=8))
        with self.assertRaisesRegex(ValueError, "architecture"):
            # Rollout length is not actor architecture, but sidecar-config equality on
            # architecture keys still requires the matching input and hidden sizes.
            W.initialize(FullTaskPPO(**dict(frozen_ppo_config(0, BASE), hidden_sizes=(16,))),
                         mode="actor_warm_start", actor_checkpoint=f.path("ppo", BASE))
        W.initialize(learner, mode="actor_warm_start", actor_checkpoint=f.path("ppo", BASE))
        initialize(learner, 2, 4)
        stats = collect(Fake(), learner)
        self.assertEqual((learner.transitions, stats["controls"]), (8, 8))
        self.assertTrue(torch.isfinite(learner.alg.storage.actions).all())


class EntryPoints(unittest.TestCase):
    def test_vector_qflex_cold_and_warm_differ_only_in_initialization(self):
        import contextlib
        from argparse import Namespace
        from unittest import mock
        import train_vector_qflex as script
        from test_vector_qflex import Fake
        f = Fixture.build()
        pool = [dict(case_id=f"c{i}", tree=i, fruit=10+i, scenario=f"s{i}", joints=None) for i in range(2)]

        def bind(spec, *_):
            spec["curriculum"] = dict(pools=dict(formation=pool), reserved=[])

        @contextlib.contextmanager
        def scene(review, asset, seed, ref, n):
            yield Fake(n=n, fail=(3, 0), acquire=4)

        manifest = dict(cases=[dict(split="train", case_id=r["case_id"], admission=dict(receipt_sha256="r"))
                               for r in pool])
        stubs = dict(load_bank=lambda m: dict(cases={r["case_id"]: [dict(scenario_id=r["scenario"])] for r in pool}),
                     verify_curriculum_relocation=lambda *a: None, end_to_end_binding=bind,
                     verify_native_case=lambda c: None, check_space=lambda p: None, probe_scene=scene,
                     resolve_inputs=lambda case, sc: (dict(evaluation_target=10+int(case["case_id"][1:]),
                                                           initial_case=dict(joint_positions={})), {}, 0))
        base = dict(worlds=2, horizon=6, window_blocks=1, transition_budget=12, learning_starts=8,
                    update_to_data=1., batch_size=4, random_steps=0, observation=86, hidden_sizes=None,
                    flow_steps=None, gradient_steps=None, capacity=512, gamma=None, objective="acquisition_v1",
                    detachment_reward="v5", rehearsal="none", pool="formation", curriculum_dir=None,
                    schedule_seed=1000, check_every=100, save_every=0, eval_worlds=2, panel_size=1,
                    skip_initial_evaluation=False, integration_check=False, resume=None, jax_platform="cpu", seed=0)
        reports = {}
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(script, **stubs), \
                mock.patch.dict(sys.modules, {"isaaclab": mock.MagicMock(), "isaaclab.app": mock.MagicMock()}):
            for mode, checkpoint in (("cold", None), ("actor_warm_start", f.path("qflex", BASE))):
                out = Path(d) / mode
                out.mkdir()
                script.run(Namespace(**base, mode=mode, actor_checkpoint=checkpoint), {**manifest}, out)
                reports[mode] = json.loads((out / "RESULT.json").read_text())
                init = json.loads((out / "initialization.json").read_text())
                self.assertEqual(init["mode"], mode)
        cold, warm = reports["cold"], reports["actor_warm_start"]
        for key in ("config", "training", "observation_contract", "schedule_seed", "worlds", "horizon",
                    "objective", "reward_version", "transitions", "updates"):
            self.assertEqual(cold[key], warm[key], key)
        self.assertEqual([b["scenario"] for b in cold["batches"]], [b["scenario"] for b in warm["batches"]])
        self.assertEqual(warm["initialization"]["fit"]["objective"], "conditional_flow_matching")
        self.assertIsNone(cold["initialization"]["actor_checkpoint"])

    def test_argument_contracts(self):
        from unittest import mock
        import train_vector_ppo
        import train_vector_qflex
        for module, extra in ((train_vector_ppo, []), (train_vector_qflex, ["--transition-budget", "8"])):
            for bad in (["--mode", "actor_warm_start"], ["--actor-checkpoint", "x.pt"]):
                with mock.patch.object(sys, "argv", ["prog", "m.json", "out", *extra, *bad]), \
                        mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                    module.main()
        with mock.patch.object(sys, "argv", ["prog", "m.json", "out", "--mode", "actor_warm_start",
                                             "--actor-checkpoint", "a.pt", "--acquisition-checkpoint", "b.pt"]), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            train_vector_ppo.main()


if __name__ == "__main__":
    unittest.main()
