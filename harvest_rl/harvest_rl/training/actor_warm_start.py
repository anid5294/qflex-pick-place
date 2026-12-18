"""IK-teacher actor fitting and verified actor-only initialization for PPO and Qflex.

Fitting is offline and uses one demonstration file and one eligibility rule
for both algorithms. The fitted checkpoint carries freshly constructed critics,
no replay or rollout history and zero interaction counters; a hash-bound
``.fit.json`` sidecar records demonstrations, rows, settings, imitation error
and fitting cost.

``initialize`` is the only warm-start entry point for training scripts. It
runs before the first RL transition, imports through each learner's existing
``initialize_actor_from`` and then proves that everything except the actor
equals a cold learner built from the same configuration.

Algorithm-specific fitting:

* PPO: mean-squared behavior cloning of the actor mean MLP on its own Adam.
  The RSL-RL exploration std, critic, RL optimizer and sampling RNG are never
  touched (the import interface copies ``policy.actor`` only).
* Qflex: conditional flow matching of the official velocity field from the
  reference Gaussian sample x0 to the teacher label a, on the straight path
  x_t = (1 - t) x0 + t a with target a - x0, the same target form as the
  official Qflex velocity update. The reference Gaussian is kept at its fresh
  initialization by default (``reference="fresh"``), so the exploration source
  matches cold. Both calibrated and mean modes initialize running statistics
  on the selected rows. Mean mode also fits tanh(mean) to the labels while
  anchoring log std to its calibrated initial per-observation value. Both components are
  part of the actor that ``initialize_actor_from`` copies.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from .ik_demonstrations import CONTRACT_DIMS, Demonstrations, contract_dim, sha256

FIT_SCHEMA = "harvest_ik_actor_fit_v1"
SIDE_CAR = ".fit.json"
PROBES = 8
MODES = ("cold", "actor_warm_start")


def _source_sha():
    return sha256(__file__)


def _batches(n, batch_size, steps, rng):
    for _ in range(steps):
        yield rng.integers(n, size=min(batch_size, n))


def fit_ppo_actor(config, demos, rows, *, steps, batch_size=256, learning_rate=1e-3, seed=0):
    import torch
    from .full_task_ppo import FullTaskPPO
    learner = FullTaskPPO(**config)
    if contract_dim(demos.contract) != config["obs_dim"]:
        raise ValueError("Demonstration contract does not match the PPO input size")
    x = torch.as_tensor(demos.observations[rows])
    y = torch.as_tensor(demos.actions[rows])
    actor = learner.policy.actor
    frozen = {k: v.clone() for k, v in learner.policy.state_dict().items() if not k.startswith("actor.")}
    rng_state = learner._rng.clone()
    optimizer = torch.optim.Adam(actor.parameters(), lr=learning_rate)

    def error():
        with torch.no_grad():
            return float((learner.policy.act_inference(x) - y).square().mean())

    before, start = error(), time.monotonic()
    for idx in _batches(len(rows), batch_size, steps, np.random.default_rng(seed)):
        idx = torch.as_tensor(idx)
        loss = (actor(x[idx]) - y[idx]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    seconds = time.monotonic() - start
    after = error()
    state = learner.policy.state_dict()
    if (any(not torch.equal(state[k], v) for k, v in frozen.items()) or not torch.equal(learner._rng, rng_state)
            or learner.transitions or learner.updates or learner.rollout_rows
            or not all(torch.isfinite(p).all() for p in learner.policy.parameters())):
        raise RuntimeError("PPO fitting touched non-actor state or produced nonfinite weights")
    return learner, dict(objective="actor_mean_mse", before_mse=before, after_mse=after,
                         fitted=["policy.actor"], untouched=["policy.std", "policy.critic",
                         "rl_optimizer", "sampling_rng"], fit_seconds=seconds)


def fit_qflex_actor(config, demos, rows, *, steps, batch_size=256, learning_rate=1e-3, seed=0,
                    reference="fresh"):
    import jax
    import jax.numpy as jnp
    import optax
    from .acquisition_qflex import AcquisitionQflex
    from .vector_qflex import BatchedPolicy
    if reference not in ("fresh", "mean", "calibrated", "mean_endpoint"):
        raise ValueError("Reference Gaussian must be fresh, calibrated, mean or mean_endpoint")
    fit_mean = reference in ("mean", "mean_endpoint")
    learner = AcquisitionQflex(**config)
    if contract_dim(demos.contract) != config["obs_dim"]:
        raise ValueError("Demonstration contract does not match the Qflex input size")
    a = learner.algorithm
    flow, agent = a.agent.flow, a.agent
    p0 = a.state.params
    x = jnp.asarray(demos.observations[rows])
    y = jnp.asarray(demos.actions[rows])
    policy = BatchedPolicy(learner)

    def error():
        return float(np.mean(np.square(policy(np.asarray(x), deterministic=True) - np.asarray(y))))

    # A fresh reference has never observed a batch. Inference with zero
    # running variances can saturate tanh before flow fitting even starts.
    # Calibrate on eligible observations only, without gradient updates.
    ref_initial = p0.reference_gn_state
    if reference == "calibrated" or fit_mean:
        _, ref_initial = flow.reference_gn.apply(p0.reference_gn, ref_initial, x, is_training=True)

    # Freeze the anchor before minibatch updates can move either the weights
    # or the running statistics. Index it in the same order as x and y.
    log_std_target = None
    if fit_mean:
        (_, std0), _ = flow.reference_gn.apply(p0.reference_gn, ref_initial, x, is_training=False)
        log_std_target = jnp.log(std0)

    def loss(trainable, states, key, obs, act, target):
        vf, ref = trainable
        vf_state, ref_state = states
        k_ref, k_t = jax.random.split(key)
        # Same x0 law as action sampling: tanh(mean + std * z) in inference mode.
        x0, _, _, _, _ = agent.evaluate_reference(k_ref, jax.lax.stop_gradient(ref), ref_state, obs,
                                                  is_training=False)
        t = jax.random.uniform(k_t, (obs.shape[0], 1))
        xt = (1 - t) * x0 + t * act
        v, vf_state = flow.velocity_field_apply(vf, vf_state, obs, xt, t, is_training=True)
        total = flow_loss = jnp.mean(jnp.square(v - (act - x0)))
        if fit_mean:
            (mean, std), ref_state = flow.reference_gn.apply(ref, ref_state, obs, is_training=True)
            total = total + jnp.mean(jnp.square(jnp.tanh(mean) - act)) + jnp.mean(
                jnp.square(jnp.log(std) - target))
        if reference == "mean_endpoint":
            # Warm start only. Keep random-source flow matching, and give the
            # actual deployed, bounded single-row action equal MSE weight.
            # Use populated running statistics, never differentiate through EMA.
            inference_state = jax.lax.stop_gradient((vf_state, ref_state))
            def deployed(row):
                action = agent.get_deterministic_action(
                    (vf, ref, p0.exp_prob), inference_state, row[None])
                return jnp.clip(action[0], -1., 1.)
            total += jnp.mean(jnp.square(jax.vmap(deployed)(obs) - act))
        return total, ((vf_state, ref_state), flow_loss)

    optimizer = optax.adam(learning_rate)
    trainable = (p0.velocity_field, p0.reference_gn)
    states = (p0.velocity_field_state, ref_initial)
    opt = optimizer.init(trainable)

    @jax.jit
    def step(trainable, states, opt, key, obs, act, target):
        (_, (states, flow_loss)), grads = jax.value_and_grad(loss, has_aux=True)(
            trainable, states, key, obs, act, target)
        if reference in ("fresh", "calibrated"):
            grads = (grads[0], jax.tree.map(jnp.zeros_like, grads[1]))
        updates, opt = optimizer.update(grads, opt, trainable)
        return optax.apply_updates(trainable, updates), states, opt, flow_loss

    before, start = error(), time.monotonic()
    key = jax.random.key(seed)
    for idx in _batches(len(rows), batch_size, steps, np.random.default_rng(seed)):
        key, sub = jax.random.split(key)
        target = None if log_std_target is None else log_std_target[idx]
        trainable, states, opt, _ = step(trainable, states, opt, sub, x[idx], y[idx], target)
    if reference in ("fresh", "calibrated"):
        trainable, states = (trainable[0], p0.reference_gn), (states[0], ref_initial)
    params = p0._replace(velocity_field=trainable[0], reference_gn=trainable[1],
                         velocity_field_state=states[0], reference_gn_state=states[1])
    a.state = a.state._replace(params=params)
    seconds = time.monotonic() - start
    after = error()
    untouched = ("q1", "q2", "target_q1", "target_q2", "q1_state", "q2_state", "log_alpha", "exp_prob")
    if reference == "calibrated":
        untouched += ("reference_gn",)
    for name in untouched + (("reference_gn", "reference_gn_state") if reference == "fresh" else ()):
        for left, right in zip(jax.tree.leaves(getattr(params, name)), jax.tree.leaves(getattr(p0, name))):
            if not np.array_equal(np.asarray(left), np.asarray(right)):
                raise RuntimeError("Qflex fitting touched " + name)
    if learner.replay or learner.updates or not all(
            np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(a.state)):
        raise RuntimeError("Qflex fitting produced RL history or nonfinite state")
    fitted = ["velocity_field", "velocity_field_state"] + (
        ["reference_gn", "reference_gn_state"] if fit_mean else [])
    if reference == "calibrated":
        fitted.append("reference_gn_state")
    details = {}
    if fit_mean:
        details = dict(reference_calibration="selected_rows", mean_loss="tanh_mean_mse",
                       std_loss="log_std_mse", log_std_target="frozen_calibrated_reference",
                       log_std_target_rms=float(jnp.sqrt(jnp.mean(log_std_target ** 2))))
    if reference == "mean_endpoint":
        details.update(endpoint_loss="bounded_deterministic_action_mse", endpoint_weight=1.0)
    return learner, dict(objective="conditional_flow_matching", reference=reference, **details,
                         before_mse=before, after_mse=after, fitted=fitted,
                         untouched=list(untouched) + ["rl_optimizers", "replay", "jax_key", "replay_rng"]
                         + (["reference_gn", "reference_gn_state"] if reference == "fresh" else []),
                         fit_seconds=seconds)


def deterministic_actions(learner, obs):
    """Raw PPO actor mean or Qflex deterministic flow action, as compared after import."""
    if getattr(learner, "algorithm_name", "qflex") == "ppo":
        import torch
        with torch.no_grad():
            return learner.policy.act_inference(torch.as_tensor(obs)).numpy()
    from .vector_qflex import BatchedPolicy
    return BatchedPolicy(learner)(obs, deterministic=True)


def fit_and_save(algorithm, config, demos_path, output, *, eligibility="placement_success", steps,
                 batch_size=256, learning_rate=1e-3, seed=0, reference="fresh",
                 allow_unchecked_reservation=False):
    """Fit one actor and write its checkpoint plus the provenance sidecar."""
    demos = Demonstrations.load(demos_path)
    if not allow_unchecked_reservation and not all(ep["reservation_checked"] for ep in demos.meta["episodes"]):
        raise ValueError("Demonstration scenarios were not checked against curriculum reservations")
    rows, selection = demos.select(eligibility)
    if algorithm == "ppo":
        learner, report = fit_ppo_actor(config, demos, rows, steps=steps, batch_size=batch_size,
                                        learning_rate=learning_rate, seed=seed)
    elif algorithm == "qflex":
        learner, report = fit_qflex_actor(config, demos, rows, steps=steps, batch_size=batch_size,
                                          learning_rate=learning_rate, seed=seed, reference=reference)
    else:
        raise ValueError("Unknown algorithm")
    probe = demos.observations[rows[np.linspace(0, len(rows) - 1, min(PROBES, len(rows))).astype(int)]]
    actions = deterministic_actions(learner, probe)
    if not np.isfinite(actions).all():
        raise RuntimeError("Nonfinite fitted actor outputs")
    output = Path(output)
    learner.save(output)
    collection = demos.meta.get("collection", {})
    sidecar = dict(schema=FIT_SCHEMA, algorithm=algorithm, learner_config=_jsonable(learner.config),
                   observation_contract=demos.contract, action_contract=demos.meta["action_contract"],
                   checkpoint_sha256=sha256(output), demonstrations=str(demos_path),
                   demonstrations_sha256=sha256(demos_path), selection=selection,
                   settings=dict(steps=steps, batch_size=batch_size, learning_rate=learning_rate,
                                 seed=seed, reference=reference if algorithm == "qflex" else None),
                   fit=report, costs=dict(teacher_collection=collection,
                                          teacher_fitting=dict(gradient_steps=steps,
                                                               seconds=report["fit_seconds"],
                                                               rows=selection["rows"])),
                   probe_observations=probe.tolist(), probe_actions=actions.tolist(),
                   fitting_source_sha256=_source_sha())
    with Path(str(output) + SIDE_CAR).open("x") as f:
        json.dump(sidecar, f, indent=2, allow_nan=False)
    return sidecar


def _jsonable(config):
    return json.loads(json.dumps(config))


def _verify_fresh_non_actor(learner):
    """Prove every non-actor component equals a cold learner of the same configuration."""
    cold = type(learner)(**learner.config)
    if getattr(learner, "algorithm_name", "qflex") == "ppo":
        import torch
        warm, ref = learner.policy.state_dict(), cold.policy.state_dict()
        for k in ref:
            if not k.startswith("actor.") and not torch.equal(warm[k], ref[k]):
                raise RuntimeError("Warm PPO differs from cold outside the actor: " + k)
        if (not torch.equal(learner._rng, cold._rng) or learner.alg.optimizer.state
                or learner.transitions or learner.updates or learner.rollout_rows
                or learner.alg.transition.actions is not None):
            raise RuntimeError("Warm PPO carries RL optimizer, sampler or rollout history")
        return ["policy.critic", "policy.std", "rl_optimizer", "sampling_rng", "rollout_storage", "counters"]
    import jax
    actor = {"velocity_field", "reference_gn", "velocity_field_state", "reference_gn_state"}
    warm, ref = learner.algorithm.state, cold.algorithm.state

    def same(x, y):
        return jax.tree.structure(x) == jax.tree.structure(y) and all(
            np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(jax.tree.leaves(x), jax.tree.leaves(y)))

    for name in warm.params._fields:
        if name not in actor and not same(getattr(warm.params, name), getattr(ref.params, name)):
            raise RuntimeError("Warm Qflex differs from cold outside the actor: " + name)
    if not same(warm.opt_state, ref.opt_state):
        raise RuntimeError("Warm Qflex optimizer state is not fresh")
    if (learner.replay or learner.updates or learner.cursor
            or not np.array_equal(jax.random.key_data(learner.key), jax.random.key_data(cold.key))
            or learner.rng.bit_generator.state != cold.rng.bit_generator.state):
        raise RuntimeError("Warm Qflex carries replay, RNG or update history")
    return ["q1", "q2", "target_q1", "target_q2", "critic_bn_states", "log_alpha", "exp_prob",
            "all_optimizers", "replay", "jax_key", "replay_rng", "counters"]


def initialize(learner, *, mode, actor_checkpoint=None, contract=None):
    """Apply cold or IK-teacher actor initialization to a freshly built learner.

    Returns the provenance record that training scripts store with their run.
    """
    if mode not in MODES:
        raise ValueError("Initialization mode must be cold or actor_warm_start")
    algorithm = getattr(learner, "algorithm_name", "qflex")
    fresh = (not learner.transitions and not learner.updates and not learner.rollout_rows
             if algorithm == "ppo" else not learner.replay and not learner.updates)
    if not fresh:
        raise ValueError("Initialization must precede the first RL transition")
    if mode == "cold":
        if actor_checkpoint is not None:
            raise ValueError("Cold initialization takes no actor checkpoint")
        return dict(mode="cold", actor_checkpoint=None)
    if actor_checkpoint is None:
        raise ValueError("Actor warm start requires --actor-checkpoint")
    path = Path(actor_checkpoint)
    sidecar = json.loads(Path(str(path) + SIDE_CAR).read_text())
    if sidecar.get("schema") != FIT_SCHEMA or sidecar["checkpoint_sha256"] != sha256(path):
        raise ValueError("Actor checkpoint lacks matching IK-fit provenance")
    if sidecar["algorithm"] != algorithm:
        raise ValueError("Actor checkpoint was fitted for another algorithm")
    dim = learner.config["obs_dim"]
    # PPO configs carry no contract name; input sizes are unique per contract.
    expected = contract or learner.config.get("contract_name") or {
        d: name for name, d in CONTRACT_DIMS.items()}.get(dim)
    if (sidecar["learner_config"]["obs_dim"] != dim or contract_dim(sidecar["observation_contract"]) != dim
            or (expected is not None and sidecar["observation_contract"] != expected)):
        raise ValueError("Actor checkpoint observation contract differs from the learner")
    architecture = ("obs_dim", "hidden_sizes") if algorithm == "ppo" else (
        "obs_dim", "hidden_sizes", "flow_steps", "gradient_steps", "gamma", "contract_name")
    if any(sidecar["learner_config"][k] != _jsonable(learner.config)[k] for k in architecture):
        raise ValueError("Actor checkpoint architecture differs from the learner")
    source = type(learner).load(path)
    empty = (not source.transitions and not source.updates if algorithm == "ppo"
             else not source.replay and not source.updates)
    if not empty:
        raise ValueError("Actor checkpoint carries RL experience; warm starts import IK-fitted actors only")
    probe = np.asarray(sidecar["probe_observations"], np.float32)
    if probe.shape[1:] != (dim,):
        raise ValueError("Invalid provenance probe observations")
    record = learner.initialize_actor_from(path)
    actions = deterministic_actions(learner, probe)
    if not np.isfinite(actions).all() or not np.allclose(actions, sidecar["probe_actions"], rtol=0, atol=1e-6):
        raise RuntimeError("Imported actor outputs differ from the fitted actor")
    fresh_components = _verify_fresh_non_actor(learner)
    return dict(record, mode="actor_warm_start", actor_checkpoint=str(path), actor_sha256=sidecar["checkpoint_sha256"],
                fit_sidecar_sha256=sha256(str(path) + SIDE_CAR), demonstrations_sha256=sidecar["demonstrations_sha256"],
                selection=sidecar["selection"], observation_contract=sidecar["observation_contract"],
                fit=dict(algorithm=algorithm, objective=sidecar["fit"]["objective"],
                         before_mse=sidecar["fit"]["before_mse"], after_mse=sidecar["fit"]["after_mse"]),
                costs=sidecar["costs"], verified_fresh=fresh_components, output_parity_atol=1e-6)
