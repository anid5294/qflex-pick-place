"""Experimental, training-only cold Qflex acquisition and controlled detachment on the dense GPU tensor bridge.

Mirrors vector_ppo's lane bookkeeping. Unlike PPO, Qflex is off-policy:

* Every valid lane transition goes into the unmodified AcquisitionQflex replay
  through its scalar ``record``. Primes (the zero-command reset tick), idle
  lanes and budget-clipped lanes are never recorded.
* Optimizer updates use the official ``AcquisitionQflex.update`` and run inline
  after each simulator tick, as many as the update-to-data schedule owes for the
  transitions actually collected so far. Episodes therefore run across updates;
  window boundaries only matter for logging and scene switches.
* A task deadline or failure is a terminal (``done=1``). A scene switch or
  transition budget cutoff is a truncation: the last transition was recorded
  with its real pre-reset successor and ``done=0``, so the critic bootstraps.
* Batched inference vmaps the official scalar jitted entry points row by row,
  so each lane's action equals the scalar ``act`` for the same observation (and
  key, when stochastic). Upstream's batched ``flow.sample`` splits its key by
  batch size, which would make "deterministic" actions depend on world count.

Exact resumption is supported at scene-window boundaries only: learner state
(networks, optimizers, JAX key, replay, minibatch RNG) is in the official
checkpoint and the collector's counters and warmup RNG are in a hash-bound
sidecar. Live physical episodes are never serialized; they are censored at the
window boundary like any other scene switch.
"""
from fractions import Fraction
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .acquisition_qflex import AcquisitionQflex, array, jax
from .qflex_full_task import (OBSERVATION_CONTRACT, STEM_CONTRACT, CLEARANCE_CONTRACT, GRIP_CONTRACT, STABILITY_CONTRACT, tracking_observation, grip_observation, RandomWarmup,
                              stem_observation)
from .tensor_bridge import arm_command
from .vector_ppo import Acquisition, Detachment

CONTRACTS = {86: OBSERVATION_CONTRACT, 92: STEM_CONTRACT, 106: CLEARANCE_CONTRACT, 114: GRIP_CONTRACT, 121: STABILITY_CONTRACT}
REWARD_VERSIONS = {"acquisition_v1": ("v4",), "controlled_detach_v1": ("v5", "extraction_v7")}
SIDE_CAR = ".trainer.json"


def check_learner(learner):
    dim = learner.config["obs_dim"]
    if dim not in CONTRACTS or learner.config["contract_name"] != CONTRACTS[dim]:
        raise ValueError("Vector Qflex supports 86, 92, 106, 114 or 121 inputs with matching contracts")
    return dim


class BatchedPolicy:
    """Per-row vmap of the official scalar Qflex action functions."""

    def __init__(self, learner):
        check_learner(learner)
        self.learner = learner
        a = learner.algorithm
        self._stochastic = jax.jit(jax.vmap(
            lambda key, params, state, obs: a._get_action(key, params, state, obs[None])[0],
            in_axes=(0, None, None, 0)))
        self._deterministic = jax.jit(jax.vmap(
            lambda params, state, obs: a._get_deterministic_action(params, state, obs[None])[0],
            in_axes=(None, None, 0)))

    def keys(self, n):
        """One learner key per batch, split into independent per-row keys."""
        return jax.random.split(self.learner._key(), n)

    def __call__(self, obs, *, deterministic=False, keys=None):
        x = array(obs)
        dim = self.learner.config["obs_dim"]
        if x.ndim != 2 or x.shape[1] != dim or not len(x):
            raise ValueError("Require a batch of declared-dimension policy observations")
        a = self.learner.algorithm
        params, state = a.get_policy_params(), a.get_policy_state()
        if deterministic:
            result = self._deterministic(params, state, x)
        else:
            result = self._stochastic(self.keys(len(x)) if keys is None else keys, params, state, x)
        result = array(result)
        if result.shape != (len(x), 14):
            raise ValueError("Invalid batched action shape")
        return np.clip(result, -1., 1.)


def batched(learner):
    """Compile once per learner; the cache is never checkpointed."""
    if getattr(learner, "_batched_policy", None) is None:
        learner._batched_policy = BatchedPolicy(learner)
    return learner._batched_policy


def split_acquisition(checkpoint):
    """Trusted, method-owned Qflex acquisition checkpoint for hierarchical training."""
    source = AcquisitionQflex.load(checkpoint)
    if check_learner(source)!=121 or source.config["gamma"]!=.999:
        raise ValueError("Expected a 121-input V5 acquisition policy")
    child = AcquisitionQflex(**source.config)
    child.initialize_actor_from(checkpoint)
    return batched(source), child


def owed_updates(transitions, *, learning_starts, update_to_data):
    """Cumulative updates after ``transitions`` collected controls.

    For update_to_data = 1/k with learning_starts divisible by k this equals the
    scalar trainer's ``scheduled_updates``: an update at learning_starts, then
    one every k controls. Ratios above one front-load integer multiples.
    """
    if transitions < learning_starts:
        return 0
    return math.ceil(Fraction(str(update_to_data)) * (transitions - learning_starts + 1))


class Trainer:
    """Learner, replay schedule, warmup and transition accounting across scenes."""

    def __init__(self, learner, *, learning_starts=256, update_to_data=1., batch_size=32,
                 random_steps=0, transition_budget=None):
        check_learner(learner)
        if (batch_size < 2 or learning_starts < batch_size or not update_to_data > 0
                or not 0 <= random_steps <= learning_starts or learner.config["capacity"] < batch_size
                or (transition_budget is not None and transition_budget < 1)):
            raise ValueError("Invalid Qflex replay schedule")
        if learner.replay or learner.updates:
            raise ValueError("Cold Qflex starts from an empty learner; resume with Trainer.load")
        self.learner = learner
        self.policy = batched(learner)
        self.config = dict(learning_starts=learning_starts, update_to_data=update_to_data,
                           batch_size=batch_size, random_steps=random_steps,
                           transition_budget=transition_budget)
        self.warmup = RandomWarmup(random_steps, learner.config["seed"]) if random_steps else None
        self.transitions = 0
        self.windows = 0

    @property
    def remaining(self):
        budget = self.config["transition_budget"]
        return None if budget is None else budget - self.transitions

    def owed(self):
        return owed_updates(self.transitions, learning_starts=self.config["learning_starts"],
                            update_to_data=self.config["update_to_data"])

    def random_rows(self, count):
        if self.warmup is None:
            return 0
        # A synchronous tick cannot update between lanes. Finish the whole
        # boundary tick uniformly when warmup ends at the first update.
        if self.warmup.active and self.warmup.steps == self.config["learning_starts"]:
            return count
        return max(0, min(count, self.warmup.steps - len(self.warmup.actions)))

    def catch_up(self):
        """Run every update owed by the transitions collected so far."""
        metrics = []
        while self.learner.updates < self.owed():
            if self.warmup is not None and self.warmup.active:
                raise RuntimeError("Learner update before random warmup completed")
            metrics.append(self.learner.update(self.config["batch_size"]))
        return metrics

    def state(self):
        w = self.warmup
        return dict(schema="harvest_vector_qflex_trainer_v1", config=self.config,
                    transitions=self.transitions, updates=self.learner.updates,
                    windows=self.windows, replay_rows=len(self.learner.replay),
                    warmup=None if w is None else dict(rng=w.rng.bit_generator.state,
                        actions=np.asarray(w.actions).tolist(), by_target=w.by_target))

    def save(self, path, *, training=True):
        """Official Qflex checkpoint, plus a hash-bound trainer sidecar when training."""
        path = Path(path)
        self.learner.save(path)
        if training:
            state = dict(self.state(), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            with Path(str(path) + SIDE_CAR).open("x") as f:
                json.dump(state, f, allow_nan=False)
        return path

    @classmethod
    def load(cls, path):
        """Restore a training checkpoint exactly, at a scene-window boundary."""
        path = Path(path)
        state = json.loads(Path(str(path) + SIDE_CAR).read_text())
        if (state["schema"] != "harvest_vector_qflex_trainer_v1" or
                state["checkpoint_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError("Trainer sidecar does not match the Qflex checkpoint")
        learner = AcquisitionQflex.load(path)
        if learner.updates != state["updates"] or len(learner.replay) != state["replay_rows"]:
            raise ValueError("Checkpoint and trainer accounting disagree")
        replay, updates = learner.replay, learner.updates
        learner.replay, learner.updates = [], 0
        result = cls(learner, **state["config"])
        learner.replay, learner.updates = replay, updates
        result.transitions, result.windows = state["transitions"], state["windows"]
        if state["warmup"] is not None:
            result.warmup.rng.bit_generator.state = state["warmup"]["rng"]
            result.warmup.actions = [np.asarray(x, np.float32) for x in state["warmup"]["actions"]]
            result.warmup.by_target = state["warmup"]["by_target"]
        if result.owed() != learner.updates:
            raise ValueError("Checkpoint is not at an update-schedule boundary")
        return result


class Stream:
    """One physical scene and objective across multiple collection blocks."""

    def __init__(self, env, trainer, *, detach, shaped=False, interleave=False,
                 label=("scene", "target")):
        n = env.num_envs
        if interleave and (not detach or n % 4):
            raise ValueError("Interleaving requires four-lane groups in detachment")
        if shaped and (not detach or trainer.learner.config["gamma"] != .999):
            raise ValueError("Extraction shaping requires detachment and gamma .999")
        self.env, self.trainer, self.detach, self.shaped, self.label = env, trainer, detach, shaped, label
        self.task = Detachment(n, shaped=shaped) if detach else Acquisition(n)
        self.rehearsal = Acquisition(n) if interleave else None
        self.mask = (torch.arange(n) % 4 == 3) & interleave
        self.obs = torch.zeros(n, trainer.learner.config["obs_dim"])
        self.prime = torch.ones(n, dtype=torch.bool)
        self.closed = torch.zeros(n, dtype=torch.bool)


def extend(dim, following, st, env):
    if dim in (92, 106, 114, 121):
        following = stem_observation(following, st, env)
    if dim in (106, 114, 121):
        following = env.fingers.read(env, following)
    if dim in (114, 121):
        following = grip_observation(following, st)
    return tracking_observation(following, st) if dim == 121 else following


def _mean(rows):
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))] if rows else []
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


@torch.no_grad()
def collect(env, learner, *, trainer=None, stream=None, ticks=None, evaluate=False,
            detach=False, shaped=False, final=True, acquisition=None, reward_version=None):
    """Advance lanes for ``ticks`` simulator ticks (training) or one episode per lane (evaluation).

    Without ``stream``, training starts every lane with a prime tick, so the
    scene must be freshly reset (as in vector_ppo's single-update mode).

    ``final`` marks the last block before a scene switch: live episodes are then
    truncated (bootstrapped), never terminated.
    """
    start = time.monotonic()
    n = env.num_envs
    dim = check_learner(learner)
    if dim in (106, 114, 121):
        if shaped or learner.config["gamma"] != .999:
            raise ValueError("Clearance uses V5 and gamma .999")
        if not hasattr(env, "fingers"):
            from isaacsim.core.utils.stage import get_current_stage
            from ..mounted_native_telemetry import inspect_collision_geometry
            env.enable_clearance(inspect_collision_geometry(get_current_stage(), batch_vertices=True))
    if evaluate:
        if trainer is not None or stream is not None:
            raise ValueError("Evaluation never writes replay or updates")
        policy = batched(learner)
    else:
        if trainer is None or trainer.learner is not learner or ticks is None or ticks < 1:
            raise ValueError("Training requires the learner's Trainer and a tick count")
        policy = trainer.policy
    if shaped and (not detach or learner.config["gamma"] != .999):
        raise ValueError("Extraction shaping requires detachment and gamma .999")
    if stream is None:
        stream = Stream(env, trainer, detach=detach, shaped=shaped) if trainer else None
    elif (stream.env is not env or stream.trainer is not trainer or stream.detach != detach
          or stream.shaped != shaped):
        raise ValueError("Stream must keep the same scene, trainer and objective")
    if stream is not None:
        task, prime, obs, finished = stream.task, stream.prime, stream.obs, stream.closed
        mixed = stream.rehearsal is not None
        mask = stream.mask
    else:
        task = Detachment(n, shaped=shaped) if detach else Acquisition(n)
        prime, obs = torch.ones(n, dtype=torch.bool), torch.zeros(n, dim)
        finished = torch.zeros(n, dtype=torch.bool)
        mixed, mask = False, torch.zeros(n, dtype=torch.bool)
    if acquisition is not None:
        if (not detach or shaped or mixed or dim!=121 or hasattr(stream,"starts")
                or acquisition.learner is learner or acquisition.learner.config!=learner.config):
            raise ValueError("Require independent compatible policies and natural handoffs")
        if trainer is not None and (trainer.remaining is not None or trainer.warmup is not None):
            raise ValueError("Bound hierarchical collection by physical ticks, without random warmup")
    if stream is not None:
        if getattr(stream,"acquisition",acquisition) is not acquisition:
            raise ValueError("Acquisition must remain fixed across a stream")
        stream.acquisition=acquisition
    starts = getattr(stream, "starts", None)
    assisted = starts.mask if starts else torch.zeros_like(prime)
    if reward_version is not None or getattr(task,"reward_version",None) is not None:
        from .extraction_reward import configure
        configure(task,reward_version,acquisition is not None,learner.config["gamma"])
    entering = int((~prime & ~finished).sum())
    # Evaluation: one prime tick plus at most task.limit controls per lane.
    limit = task.limit + 1 if evaluate else ticks
    counts = torch.zeros(n, dtype=torch.long)
    totals = dict(grasps=0, failures=0, deadlines=0, collisions=0, primes=0, idle=0,
                  reward=0., random_controls=0, terminals=0, truncations=0, budget_clipped=0)
    if mixed:
        totals.update(rehearsal_controls=0, rehearsal_grasps=0, rehearsal_failures=0,
                      rehearsal_collisions=0, rehearsal_deadlines=0)
    if acquisition is not None:
        totals.update(acquisition_controls=0,extraction_controls=0,extraction_reward=0.)
    updates, update_seconds, tick = [], 0., 0
    while tick < limit and not finished.all():
        active = ~(prime | finished)
        if trainer is not None and trainer.remaining is not None:
            # Close surplus live lanes in lane order; they are censored, never recorded.
            surplus = active & (active.long().cumsum(0) > trainer.remaining)
            totals["budget_clipped"] += int(surplus.sum())
            finished |= surplus
            active &= ~surplus
            if not active.any() and trainer.remaining <= 0:
                break
        tick += 1
        rows = active.nonzero().flatten()
        learning = active & task.seen if acquisition is not None else active
        if acquisition is not None:
            totals["acquisition_controls"] += int((active & ~learning).sum())
            totals["extraction_controls"] += int(learning.sum())
        totals["primes"] += int(prime.sum())
        totals["idle"] += int(finished.sum())
        steps = torch.where(mask, stream.rehearsal.steps, task.steps) if mixed else task.steps
        raw = torch.zeros(n, 14)
        commands = torch.zeros(n, 14, device=env.device)
        k = trainer.random_rows(len(rows)) if trainer is not None else 0
        if len(rows):
            if k:
                raw[rows[:k]] = torch.from_numpy(np.concatenate([trainer.warmup.sample() for _ in range(k)]))
            if k < len(rows):
                # Infer on every lane so JAX compiles one batch shape; inactive
                # lanes hold finite stale observations and are discarded. Keys
                # are lane-indexed, so each row is still the scalar computation.
                full = torch.from_numpy(policy(obs, deterministic=evaluate))
                raw[rows[k:]] = full[rows[k:]]
            if acquisition is not None:
                frozen = torch.from_numpy(acquisition(obs,deterministic=True))
                raw[active & ~learning] = frozen[active & ~learning]
            if not torch.isfinite(raw).all() or (raw.abs() > 1).any():
                raise RuntimeError("Invalid Qflex action")
            st = env.get_state()
            distance = (st["apple_pos"] - st["body_pos"][:, 0]).norm(dim=1)
            ids = rows.to(env.device)
            commands[ids] = arm_command(raw[rows].to(env.device), distance[ids],
                (st["stem_tension"]/env.stem_break_force)[ids], st["grasp_contact"][ids],
                ((steps[rows] == 0) & ~assisted[rows]).to(env.device))
        following, event = env.advance_commands(commands)
        st = env.get_state()
        distance = (env._grasp_point() - st["apple_pos"]).norm(dim=1)
        reach = (.20 / (.20 + distance)).cpu()
        following = extend(dim, following, st, env).cpu().clone()
        if dim in (106, 114, 121):
            totals["brushes"] = totals.get("brushes", 0) + int((active & event["brush"].cpu()).sum())
        if following.shape != (n, dim):
            raise RuntimeError("Observation contract mismatch")
        failed, acquired, collision, invalid = (event[key].cpu() for key in
            ("failed", "acquired", "collision", "invalid"))
        if invalid.any() or not torch.isfinite(following).all() or not torch.isfinite(reach).all():
            raise RuntimeError("Invalid simulator state")
        rejected = starts.verify(prime, following, event) if starts else torch.zeros_like(prime)
        if (prime & ~assisted & (failed | acquired | st["grasp_contact"].cpu() | ~event["attached"].cpu())).any():
            raise RuntimeError("Unsafe or already acquired physical prime")
        if detach:
            basket = (env.basket_pos - st["apple_pos"]).norm(dim=1)
            transport = (.20 / (.20 + basket)).cpu()
            if not torch.isfinite(transport).all():
                raise RuntimeError("Invalid basket distance")
            load = (st["stem_tension"]/env.stem_break_force).cpu() if shaped or reward_version else None
            reward, done, won, expired, marks = task.step(prime, active & ~mask, following, reach,
                                                          event, transport, load, previous=obs)
            if starts:
                starts.account(task, prime, active, event, transport, marks, done, rejected)
            if dim == 121:
                totals["stability_credit"] = totals.get("stability_credit", 0.) + float(task.stability.sum())
            if mixed:
                # Shared policy and replay; each lane keeps its own objective,
                # terminal mask, episode clock and bootstrap.
                ar, ad, aw, ax = stream.rehearsal.advance(prime, active & mask, following, reach,
                                                          failed, acquired)
                reward = torch.where(mask, ar, reward)
                done, won, expired = done | ad, won | aw, expired | ax
                totals["rehearsal_controls"] += int((active & mask).sum())
                totals["rehearsal_grasps"] += int(aw.sum())
                totals["rehearsal_failures"] += int((ad & ~aw & ~ax).sum())
                totals["rehearsal_deadlines"] += int(ax.sum())
                totals["rehearsal_collisions"] += int((active & mask & collision).sum())
            for key, milestone in marks.items():
                totals[key] = totals.get(key, 0) + int(milestone.sum())
        else:
            reward, done, won, expired = task.advance(prime, active, following, reach, failed, acquired)
            totals["grasps"] += int(won.sum())
        if (done & ~active).any():
            raise RuntimeError("Terminal on an inactive lane")
        counts += active.long()
        if acquisition is not None:
            rows = learning.nonzero().flatten()
            totals["extraction_reward"] += float(reward[learning].sum())
        if trainer is not None and len(rows):
            closing = (final and tick == limit) or (trainer.remaining is not None and
                                        trainer.remaining - len(rows) <= 0)
            for j, i in enumerate(rows.tolist()):
                terminal = bool(done[i])
                learner.record(obs[i:i+1], raw[i:i+1].numpy(), float(reward[i]), following[i:i+1],
                               terminated=terminal, truncated=closing and not terminal)
                if j < k:
                    trainer.warmup.record(*stream.label, raw[i:i+1].numpy(),
                                          following[i].numpy(), bool(acquired[i]))
            trainer.transitions += len(rows)
            totals["random_controls"] += k
            totals["terminals"] += int((done & learning).sum())
            totals["truncations"] += int((learning & ~done).sum()) if closing else 0
            begin = time.monotonic()
            updates += trainer.catch_up()
            update_seconds += time.monotonic() - begin
        totals["failures"] += int((done & ~won & ~expired).sum())
        totals["deadlines"] += int(expired.sum())
        totals["collisions"] += int((active & collision).sum())
        totals["reward"] += float(reward.sum())
        obs = following
        if evaluate:
            finished |= done
        prime = (done | rejected) & ~finished
        if starts and prime.any():
            starts.reset(env, prime)
        elif prime.any():
            env.reset_rows(prime.nonzero().flatten().to(env.device))
    if reward_version:
        task.loading.flush(totals)
    completed = totals["failures"] + totals["deadlines"] + totals["controlled" if detach else "grasps"]
    if mixed:
        completed += totals["rehearsal_grasps"]
    live = int((~prime).sum()) if not evaluate else int((~finished).sum())
    completed += totals.get("detached_holds", 0)
    pending = entering + totals["primes"] - totals.get("detached_rejections", 0) - completed
    if pending != live:
        raise RuntimeError("Missing or repeated episode at collection boundary")
    if stream is not None:
        stream.prime, stream.obs, stream.closed = prime, obs, finished
    result = dict(totals, entering=entering, completed=completed, controls=int(counts.sum()),
                  ticks=tick, censored=0 if evaluate else live, seconds=time.monotonic()-start)
    if trainer is not None:
        result.update(optimizer_updates=len(updates), update_seconds=update_seconds,
                      losses=_mean([{k: v for k, v in u.items() if k != "parameter_changes"}
                                    for u in updates]),
                      transitions=trainer.transitions, updates=learner.updates,
                      replay_rows=len(learner.replay),
                      longest=int(task.steps.max()))
    return result


def train_window(env, trainer, *, blocks, ticks, detach=False, shaped=False, interleave=False,
                 label=("scene", "target"), starts=None, acquisition=None, reward_version=None):
    """One scene: ``blocks`` collection blocks of ``ticks`` ticks, episodes continuous across them."""
    stream = Stream(env, trainer, detach=detach, shaped=shaped, interleave=interleave, label=label)
    if starts is not None:
        starts.install(stream)
    history = []
    for block in range(blocks):
        history.append(collect(env, trainer.learner, trainer=trainer, stream=stream, ticks=ticks,
                               detach=detach, shaped=shaped, final=block == blocks-1, acquisition=acquisition, reward_version=reward_version))
        if trainer.remaining is not None and trainer.remaining <= 0:
            break
    trainer.windows += 1
    keys = [k for k, v in history[0].items() if isinstance(v, (int, float)) and k not in (
        "entering", "censored", "transitions", "updates", "replay_rows", "longest")]
    totals = {k: sum(r[k] for r in history) for k in keys}
    return dict(totals, censored=history[-1]["censored"], history=history,
                longest=max(r["longest"] for r in history), transitions=trainer.transitions,
                updates=trainer.learner.updates, replay_rows=len(trainer.learner.replay))
