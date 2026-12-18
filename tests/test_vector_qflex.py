import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "harvest_rl")]
from train_qflex_full_task import frozen_config, scheduled_updates
from harvest_rl.training.acquisition_qflex import AcquisitionQflex, jax
from harvest_rl.training.qflex_full_task import RandomWarmup, STEM_CONTRACT
from harvest_rl.training.vector_qflex import (BatchedPolicy, Stream, Trainer, collect,
                                              owed_updates, train_window)


def learner(dim=86, seed=0, **kw):
    contract = STEM_CONTRACT if dim == 92 else frozen_config(seed)["contract_name"]
    return AcquisitionQflex(**dict(frozen_config(seed, contract), **kw))


class Fake:
    """Lane k counts ticks since reset. Lane 0 fails at its second tick."""
    device = "cpu"

    def __init__(self, n=2, fail=(2, 0), acquire=6, dim=86):
        self.num_envs, self.dim = n, dim
        self.stem_break_force = torch.ones(n)
        self.basket_pos = torch.ones(n, 3)
        self.k = torch.zeros(n, dtype=torch.long)
        self.fail = torch.tensor(list(fail) + [0]*(n-len(fail)))
        self.acquire = acquire
        self.commands, self.resets = [], []
        # Stem geometry for the 92-input contract.
        self.cfg = SimpleNamespace(fruit=SimpleNamespace(stem_length=.03), policy_frame_yaw_deg=90.)
        self._stem_anchor = torch.zeros(n, 3)
        self._stem_axis = torch.tensor([[0., 0., 1.]]).repeat(n, 1)

    def get_state(self):
        n = self.num_envs
        return dict(apple_pos=torch.zeros(n, 3), body_pos=torch.zeros(n, 1, 3),
                    stem_tension=torch.zeros(n), grasp_contact=torch.zeros(n, dtype=torch.bool),
                    apple_lin_vel=self.k[:, None].float().repeat(1, 3)*.01,
                    body_lin_vel=torch.zeros(n, 1, 3))

    def _grasp_point(self):
        return torch.zeros(self.num_envs, 3)

    def reset_rows(self, ids):
        self.resets.append(ids.tolist())
        self.k[ids] = 0

    def advance_commands(self, cmd):
        self.commands.append(cmd.clone())
        self.k += 1
        obs = torch.zeros(self.num_envs, 86)
        obs[:, 0] = self.k
        obs[:, 64] = 1.
        failed = self.k == self.fail
        return obs, dict(failed=failed, collision=failed, acquired=self.k == self.acquire,
                         attached=self.k > 0, invalid=self.k < 0)


def rows(q):
    return [(float(x[0]), float(y[0]), r, d) for x, _, r, d, y in q.replay]


class Tests(unittest.TestCase):
    def test_batched_matches_scalar(self):
        for dim in (86, 92):
            q = learner(dim)
            policy = BatchedPolicy(q)
            x = np.random.default_rng(0).normal(size=(5, dim)).astype(np.float32)
            batch = policy(x, deterministic=True)
            self.assertEqual(batch.shape, (5, 14))
            for i in range(5):
                np.testing.assert_allclose(batch[i], q.act(x[i:i+1], deterministic=True)[0],
                                           rtol=0, atol=1e-6)
            keys = policy.keys(5)
            batch = policy(x, keys=keys)
            for i in range(5):
                scalar = np.clip(q.algorithm.get_action(keys[i], x[i:i+1]), -1, 1)[0]
                np.testing.assert_allclose(batch[i], scalar, rtol=0, atol=1e-6)
            # Deterministic actions never depend on how many worlds are batched.
            np.testing.assert_allclose(policy(x[:2], deterministic=True),
                                       policy(x, deterministic=True)[:2], rtol=0, atol=1e-6)
            with self.assertRaises(ValueError):
                policy(x[:, :-1])

    def test_replay_excludes_primes_and_marks_terminals(self):
        q, env = learner(), Fake()
        trainer = Trainer(q, learning_starts=64)
        stats = collect(env, q, trainer=trainer, ticks=4)
        # Lane 0: prime, fail, prime, fail. Lane 1: prime, then three live controls.
        self.assertEqual((stats["primes"], stats["controls"], stats["failures"]), (3, 5, 2))
        self.assertEqual(sorted(rows(q)), sorted([(1., 2., -10., 1.), (1., 2., 0., 0.),
            (1., 2., -10., 1.), (2., 3., 0., 0.), (3., 4., 0., 0.)]))
        self.assertEqual(env.resets, [[0], [0]])
        self.assertFalse(env.commands[0].any())
        self.assertFalse(env.commands[2][0].any())
        # Replay stores the bounded pre-governor command; first control is rate-limited.
        actions = np.stack([u for _, u, *_ in q.replay])
        self.assertTrue((np.abs(actions) <= 1).all())
        torch.testing.assert_close(env.commands[1][:, :7],
            torch.from_numpy(actions[:2, :7]).clamp(-1, 1)*.35)
        self.assertEqual((trainer.transitions, q.updates, stats["censored"]), (5, 0, 1))
        self.assertEqual((stats["truncations"], stats["terminals"]), (1, 2))

    def test_continuity_across_blocks(self):
        q, env = learner(), Fake(fail=(3, 0), acquire=-1)
        trainer = Trainer(q, learning_starts=64)
        result = train_window(env, trainer, blocks=3, ticks=4)
        history = result["history"]
        self.assertEqual([h["entering"] for h in history], [0, 2, 2])
        self.assertEqual(sum(h["primes"] + h["controls"] for h in history), 24)
        self.assertEqual(result["controls"], len(q.replay))
        lane1 = [(x, y) for x, y, _, d in rows(q) if d == 0 and y > 2]
        # Lane 1 never resets: one unbroken chain of successors across block boundaries.
        self.assertEqual(lane1, [(float(i), float(i+1)) for i in range(2, 12)])
        self.assertTrue(all(ids == [0] for ids in env.resets))
        # Lane 0 fails on the final tick and waits to prime; only lane 1 is censored.
        self.assertEqual((result["censored"], result["truncations"], result["failures"]), (1, 1, 4))

    def test_deadline_is_terminal_and_cutoff_bootstraps(self):
        q, env = learner(), Fake(fail=(0, 0), acquire=-1)
        trainer = Trainer(q, learning_starts=1000, transition_budget=10000)
        stats = collect(env, q, trainer=trainer, ticks=190)
        self.assertEqual(stats["deadlines"], 2)
        done = [(x, r) for x, _, r, d in rows(q) if d]
        self.assertEqual(done, [(180., -10.), (180., -10.)])
        # Tick 182 primes both lanes; ticks 183-190 are eight live controls.
        live = [(x, y) for x, y, _, d in rows(q)[-2:]]
        self.assertEqual(live, [(8., 9.)]*2)
        self.assertEqual((stats["censored"], stats["truncations"]), (2, 2))

    def test_budget_clips_exact_transitions(self):
        q, env = learner(), Fake(n=4, fail=(0, 0))
        trainer = Trainer(q, learning_starts=64, transition_budget=10)
        stats = collect(env, q, trainer=trainer, ticks=8)
        self.assertEqual((trainer.transitions, len(q.replay), stats["controls"]), (10, 10, 10))
        # Two lanes close at the third live tick, the other two at the next.
        self.assertEqual(stats["budget_clipped"], 4)
        self.assertEqual(stats["censored"], 4)
        again = collect(env, q, trainer=trainer, ticks=8)
        self.assertEqual((again["controls"], again["ticks"]), (0, 0))

    def test_random_warmup_covers_boundary_lanes(self):
        q = learner(capacity=256)
        trainer = Trainer(q, learning_starts=7, batch_size=4, random_steps=7)
        stats = collect(Fake(n=4, fail=(3, 0, 5, 0)), q, trainer=trainer, ticks=3)
        self.assertEqual(stats["random_controls"], 8)
        self.assertEqual(trainer.random_rows(4), 0)
        expected = RandomWarmup(8, q.config["seed"])
        np.testing.assert_array_equal(np.stack([r[1] for r in q.replay]),
                                      np.concatenate([expected.sample() for _ in range(8)]))

    def test_warmup_and_update_to_data(self):
        q, env = learner(capacity=256), Fake(n=4, fail=(3, 0, 5, 0))
        trainer = Trainer(q, learning_starts=8, update_to_data=.5, batch_size=4, random_steps=8)
        key = jax.random.key_data(q.key).copy()
        collect(env, q, trainer=trainer, ticks=3)
        # Two live ticks of four lanes are random: the policy draws no key and
        # only the first owed update (at 8 transitions) consumes one.
        old = jax.random.wrap_key_data(key)
        self.assertTrue(np.array_equal(jax.random.key_data(q.key),
                                       jax.random.key_data(jax.random.split(old)[0])))
        expected = RandomWarmup(8, q.config["seed"])
        reference = np.concatenate([expected.sample() for _ in range(8)])
        np.testing.assert_array_equal(np.stack([u for _, u, *_ in q.replay[:8]]), reference)
        self.assertEqual((trainer.transitions, q.updates), (8, 1))
        stats = collect(env, q, trainer=trainer, ticks=5)
        self.assertEqual(q.updates, owed_updates(trainer.transitions, learning_starts=8,
                                                 update_to_data=.5))
        self.assertEqual(stats["optimizer_updates"], q.updates-1)
        self.assertEqual(trainer.warmup.summary()["collected"], 8)
        self.assertFalse(np.array_equal(jax.random.key_data(q.key), key))

    def test_schedule_matches_scalar_trainer(self):
        for interval in (1, 2, 4):
            for warmup in (0, 256):
                updates = sorted(scheduled_updates(dict(update_interval=interval, learning_starts=256,
                    transition_budget=2048, random_steps=warmup)))
                for t in range(2048):
                    self.assertEqual(owed_updates(t, learning_starts=256, update_to_data=1/interval),
                                     sum(u <= t for u in updates))
        self.assertEqual(owed_updates(256, learning_starts=256, update_to_data=2), 2)
        with self.assertRaises(ValueError):
            Trainer(learner(), learning_starts=8, random_steps=16, batch_size=4)

    def test_observation_contracts(self):
        q, env = learner(92), Fake(dim=92)
        trainer = Trainer(q, learning_starts=64)
        collect(env, q, trainer=trainer, ticks=3)
        self.assertEqual({x.shape for x, *_ in q.replay}, {(92,)})
        self.assertEqual({y.shape for *_, y in q.replay}, {(92,)})
        self.assertTrue(any(x[86:].any() for x, *_ in q.replay))
        with self.assertRaises(ValueError):
            Trainer(AcquisitionQflex(**frozen_config(0, "harvest_objective_88_v1")))

    def test_evaluation_is_frozen(self):
        q, env = learner(), Fake()
        key = jax.random.key_data(q.key).copy()
        stats = collect(env, q, evaluate=True)
        self.assertEqual((stats["failures"], stats["grasps"], stats["completed"]), (1, 1, 2))
        self.assertEqual((stats["censored"], len(q.replay), q.updates), (0, 0, 0))
        self.assertTrue(np.array_equal(jax.random.key_data(q.key), key))
        self.assertEqual(env.resets, [])

    def test_checkpoint_resumes_exactly(self):
        q = learner(capacity=512)
        trainer = Trainer(q, learning_starts=8, batch_size=4, random_steps=8, transition_budget=40)
        train_window(Fake(n=4, fail=(3, 0, 7, 0)), trainer, blocks=2, ticks=4)
        self.assertGreater(q.updates, 0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"window_001.pkl"
            trainer.save(path)
            loaded = Trainer.load(path)
            self.assertEqual((loaded.transitions, loaded.learner.updates, loaded.windows),
                             (trainer.transitions, q.updates, 1))
            self.assertEqual(rows(loaded.learner), rows(q))
            x = np.stack([x for x, *_ in q.replay[:6]])
            np.testing.assert_array_equal(loaded.policy(x, deterministic=True),
                                          trainer.policy(x, deterministic=True))
            # Plain official checkpoints still load for frozen evaluation.
            self.assertEqual(AcquisitionQflex.load(path).updates, q.updates)
            for t in (trainer, loaded):
                train_window(Fake(n=4, fail=(2, 5, 0, 0)), t, blocks=2, ticks=5)
            self.assertEqual((loaded.transitions, trainer.transitions), (40, 40))
            for a, b in zip(jax.tree.leaves(q.algorithm.state), jax.tree.leaves(loaded.learner.algorithm.state)):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            self.assertEqual(rows(loaded.learner), rows(q))
            Path(str(path) + ".trainer.json").write_text(Path(str(path) + ".trainer.json").read_text()
                                                         .replace('"transitions": ', '"transitions": 1'))
            with self.assertRaises(ValueError):
                Trainer.load(path)

    def test_interleaved_rehearsal_detachment(self):
        from harvest_rl.training.tensor_bridge import Bridge
        env = Fake(n=4, fail=(0, 0, 0, 0))
        bridge = Bridge(4, "cpu")
        env.get_state = lambda: dict(apple_pos=env.basket_pos, body_pos=torch.zeros(4, 1, 3),
            grasp_contact=env.k > 1, stem_tension=torch.zeros(4))
        env._grasp_point = lambda: env.basket_pos

        def step(cmd):
            env.k += 1
            grip, yes = env.k > 1, env.k > 0
            e = bridge.advance(yes, grip, ~yes, ~yes)
            e.update(grasp=grip, attached=yes, collision=~yes, invalid=~yes)
            return torch.zeros(4, 86), e

        def reset(ids):
            self.assertEqual(ids.tolist(), [3])
            env.k[ids] = 0
            bridge.reset(ids)

        env.advance_commands, env.reset_rows = step, reset
        q = learner()
        trainer = Trainer(q, learning_starts=64)
        stream = Stream(env, trainer, detach=True, interleave=True)
        r = collect(env, q, trainer=trainer, stream=stream, ticks=16, detach=True)
        self.assertEqual((r["rehearsal_controls"], r["rehearsal_grasps"]), (8, 8))
        self.assertEqual(r["completed"], 8 + r["controlled"] + r["failures"] + r["deadlines"])
        terminal = [rw for _, _, rw, d in rows(q) if d]
        self.assertEqual(len(terminal), 8)
        self.assertTrue(all(abs(x - .5) < 1e-6 for x in terminal))
        self.assertEqual(len(q.replay), r["controls"])

    def test_entry_point_orchestration(self):
        """Run the script's driver on mocked scenes: budget, panels, checkpoints and resume."""
        import contextlib, json
        from argparse import Namespace
        from unittest import mock
        import train_vector_qflex as script
        pool = [dict(case_id=f"c{i}", tree=i, fruit=10+i, scenario=f"s{i}", joints=None) for i in range(3)]

        def bind(spec, *_):
            spec["curriculum"] = dict(pools=dict(formation=pool), reserved=[])

        @contextlib.contextmanager
        def scene(review, asset, seed, ref, n):
            yield Fake(n=n, fail=(3, 0, 5, 0)[:n], acquire=4)

        manifest = dict(cases=[dict(split="train", case_id=r["case_id"],
                                    admission=dict(receipt_sha256="ref")) for r in pool])
        stubs = dict(load_bank=lambda m: dict(cases={r["case_id"]: [dict(scenario_id=r["scenario"])] for r in pool}),
                     verify_curriculum_relocation=lambda *a: None, end_to_end_binding=bind,
                     verify_native_case=lambda c: None, check_space=lambda p: None, probe_scene=scene,
                     resolve_inputs=lambda case, sc: (dict(evaluation_target=10+int(case["case_id"][1:]),
                                                           initial_case=dict(joint_positions={})), {}, 0))
        app = mock.MagicMock()
        args = Namespace(worlds=2, horizon=6, window_blocks=2, transition_budget=40, learning_starts=8,
            update_to_data=1., batch_size=4, random_steps=8, observation=86, hidden_sizes=None,
            flow_steps=None, gradient_steps=None, capacity=512, gamma=None, objective="acquisition_v1",
            detachment_reward="v5", rehearsal="none", pool="formation", curriculum_dir=None,
            schedule_seed=1000, check_every=2, save_every=1, eval_worlds=2, panel_size=2,
            skip_initial_evaluation=False, integration_check=False, resume=None, jax_platform="cpu", seed=0,
            mode="cold", actor_checkpoint=None)
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(script, **stubs), \
                mock.patch.dict(sys.modules, {"isaaclab": mock.MagicMock(), "isaaclab.app": app}):
            first = Path(d)/"first"
            first.mkdir()
            script.run(args, manifest, first)
            result = json.loads((first/"RESULT.json").read_text())
            self.assertEqual((result["transitions"], result["stop"]), (40, "budget"))
            self.assertEqual(result["updates"], owed_updates(40, learning_starts=8, update_to_data=1.))
            self.assertEqual(result["warmup"]["collected"], 8)
            self.assertEqual(sum(b["controls"] for b in result["batches"]), 40)
            # Panels at start, every second window and at budget exhaustion.
            evaluated = sorted(map(int, result["evaluations"]))
            self.assertEqual((evaluated[0], evaluated[-1], len(evaluated)),
                             (0, 40, 1 + (result["windows"] + 1)//2))
            panels = [r for rows in result["evaluations"].values() for r in rows]
            self.assertTrue(all(r["deterministic"] and r["censored"] == 0 and r["completed"] == 2 for r in panels))
            self.assertEqual(len((first/"updates.jsonl").read_text().splitlines()),
                             len(result["batches"]) + len(panels))
            # Resume from the final resumable checkpoint into a later, larger budget.
            second = Path(d)/"second"
            second.mkdir()
            script.run(Namespace(**dict(vars(args), resume=first/"policy_00000040.pkl",
                                        transition_budget=64, skip_initial_evaluation=True)), manifest, second)
            resumed = json.loads((second/"RESULT.json").read_text())
            self.assertEqual((resumed["resumed_transitions"], resumed["transitions"]), (40, 64))
            self.assertEqual(resumed["updates"], owed_updates(64, learning_starts=8, update_to_data=1.))
            self.assertEqual(resumed["batches"][0]["tree"],
                             script.window_rows(args, pool, 1000, 0)[result["windows"]][0]["tree"])


if __name__ == "__main__":
    unittest.main()
