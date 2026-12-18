"""RSL-RL PPO for the shared full pick-and-place collector."""
from contextlib import contextmanager
from importlib.metadata import version
import math
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic


class FullTaskPPO:
    algorithm_name = "ppo"
    schema = "harvest_full_task_ppo_v1"

    def __init__(self, *, obs_dim, seed, hidden_sizes, rollout_steps, minibatches,
                 epochs, gamma, gae_lambda, learning_rate, clip_ratio,
                 entropy_coef, initial_std, schedule="fixed", desired_kl=.01):
        if version("rsl-rl-lib") != "2.3.3":
            raise ValueError("Full-task PPO requires rsl-rl-lib 2.3.3")
        if obs_dim not in (86, 88, 89, 92, 94, 106, 114, 121) or rollout_steps < 2 or minibatches < 1 or rollout_steps % minibatches:
            raise ValueError("Invalid full-task PPO observation or rollout shape")
        self.config = dict(obs_dim=obs_dim, seed=seed, hidden_sizes=tuple(hidden_sizes),
            rollout_steps=rollout_steps, minibatches=minibatches, epochs=epochs, gamma=gamma,
            gae_lambda=gae_lambda, learning_rate=learning_rate, clip_ratio=clip_ratio,
            entropy_coef=entropy_coef, initial_std=initial_std)
        if schedule not in ("fixed","adaptive") or not math.isfinite(desired_kl) or desired_kl <= 0:
            raise ValueError("Invalid PPO schedule")
        if schedule == "adaptive":
            self.config.update(schedule=schedule, desired_kl=desired_kl)
        self.updates = self.transitions = 0
        self._next_observation = None
        self._rng = torch.Generator(device="cpu").manual_seed(seed).get_state()
        with self._private_rng():
            self.policy = ActorCritic(obs_dim, obs_dim, 14, actor_hidden_dims=list(hidden_sizes),
                critic_hidden_dims=list(hidden_sizes), activation="elu",
                noise_std_type="log", init_noise_std=initial_std)
        self.alg = PPO(self.policy, device="cpu", num_learning_epochs=epochs,
            num_mini_batches=minibatches, gamma=gamma, lam=gae_lambda, learning_rate=learning_rate,
            clip_param=clip_ratio, entropy_coef=entropy_coef, schedule=schedule, desired_kl=desired_kl,
            value_loss_coef=1., max_grad_norm=1., use_clipped_value_loss=True)
        self.alg.init_storage("rl", 1, rollout_steps, [obs_dim], [obs_dim], [14])

    def inherit_acquisition(self, source):
        """Preserve both networks, including exploration, on 86 -> 92, 94, 106, 114 or 121 expansion."""
        if (source.config["obs_dim"] != 86 or self.config["obs_dim"] not in (92, 94, 106, 114, 121)
                or self.transitions or self.updates or self.rollout_rows or source.rollout_rows
                or source.alg.transition.actions is not None or self.alg.transition.actions is not None
                or self.config["hidden_sizes"] != source.config["hidden_sizes"]
                or self.config["rollout_steps"] != source.config["rollout_steps"]):
            raise ValueError("Require compatible idle acquisition and fresh release policies")
        state = source.policy.state_dict()
        for key in ("actor.0.weight","critic.0.weight"):
            state[key] = torch.nn.functional.pad(state[key],(0,self.config["obs_dim"] - 86))
        self.policy.load_state_dict(state,strict=True)
        self.updates, self.transitions = source.updates, source.transitions
        if hasattr(source,"batch_sizes"):
            self.batch_sizes = list(source.batch_sizes)


    @contextmanager
    def _private_rng(self):
        # Explicit simulator reset seeds must not reseed policy exploration or shuffling.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self._rng)
            yield
            self._rng = torch.get_rng_state()

    @property
    def rollout_rows(self):
        return self.alg.storage.step

    def _observation(self, observations):
        value = observations["policy"] if isinstance(observations, dict) else observations
        obs = torch.as_tensor(value, dtype=torch.float32, device="cpu").detach().clone()
        if obs.shape != (1, self.config["obs_dim"]) or not torch.isfinite(obs).all():
            raise ValueError("Expected one finite full-task PPO observation")
        return obs

    @torch.no_grad()
    def act(self, observations, *, deterministic=False):
        obs = self._observation(observations)
        if deterministic:
            raw = self.policy.act_inference(obs)
        else:
            if self.alg.transition.actions is not None or self.rollout_rows == self.config["rollout_steps"]:
                raise RuntimeError("Record the PPO action and update a full rollout before sampling again")
            with self._private_rng():
                raw = self.alg.act(obs, obs)
        if raw.shape != (1, 14) or not torch.isfinite(raw).all():
            raise RuntimeError("Invalid PPO action")
        # PPO keeps the original Gaussian sample and log probability in its
        # rollout. Only the command reaching the shared governor is clipped.
        return raw.clamp(-1., 1.).cpu().numpy().copy()

    @torch.no_grad()
    def record(self, obs, command, reward, following, *, terminated=False, truncated=False):
        pending = self.alg.transition
        if (pending.actions is None or not torch.equal(pending.observations, self._observation(obs))
                or not torch.equal(pending.actions.clamp(-1., 1.), torch.as_tensor(command))):
            raise RuntimeError("PPO transition does not match its sampled action")
        if not math.isfinite(reward) or type(terminated) is not bool or type(truncated) is not bool or (
                terminated and truncated):
            raise ValueError("Invalid full-task PPO transition flags or reward")
        self._next_observation = self._observation(following)
        # Task deadlines are terminal. A transition-budget cutoff keeps the
        # measured successor for rollout bootstrapping, without a reset step.
        self.alg.process_env_step(torch.tensor([reward]), torch.tensor([terminated]), {})
        self.transitions += 1

    def update(self):
        if self.rollout_rows != self.config["rollout_steps"] or self.alg.transition.actions is not None:
            raise RuntimeError("PPO requires one complete, fully recorded rollout")
        self.alg.compute_returns(self._next_observation)
        with self._private_rng():
            metrics = {name: float(value) for name, value in self.alg.update().items()}
        if (not all(math.isfinite(value) for value in metrics.values()) or
                not all(torch.isfinite(p).all() for p in self.policy.parameters())):
            raise RuntimeError("Nonfinite full-task PPO update")
        self.updates += 1
        return dict(metrics, updates=self.updates)

    def initialize_actor_from(self, trusted_local_checkpoint):
        """Initialize only the mean network. Keep the seeded exploration scale and critic."""
        if (self.transitions or self.updates or self.rollout_rows
                or self.alg.transition.actions is not None):
            raise ValueError("Actor warm start must precede PPO collection")
        source = self.load(trusted_local_checkpoint)
        if any(source.config[k] != self.config[k] for k in ("obs_dim", "hidden_sizes")):
            raise ValueError("Incompatible PPO actor architecture")
        self.policy.actor.load_state_dict(source.policy.actor.state_dict(), strict=True)
        return dict(source=str(trusted_local_checkpoint), copied=["actor"],
                    fresh_critics=True, fresh_exploration_scale=True,
                    fresh_actor_optimizers=True, empty_rollout=True, updates=0)

    def save(self, path, *, training_window=None):
        extra = {}
        if training_window is not None:
            if self.rollout_rows or type(training_window) is not int or training_window < 1:
                raise ValueError("Training checkpoints require a completed window")
            extra = dict(training_window=training_window, optimizer=self.alg.optimizer.state_dict(),
                         sampling_rng=self._rng)
        if self.alg.transition.actions is not None:
            raise RuntimeError("Cannot checkpoint an unrecorded PPO action")
        with Path(path).open("xb") as stream:
            torch.save(dict(schema=self.schema, config=self.config,
                policy=self.policy.state_dict(), updates=self.updates,
                transitions=self.transitions, **extra,
                **({"batch_sizes":self.batch_sizes} if hasattr(self,"batch_sizes") else {})), stream)

    @classmethod
    def load(cls, path, *, restore_training=False):
        """Optionally restore Adam and sampler at a completed scene boundary."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("schema") != cls.schema:
            raise ValueError("Wrong full-task PPO checkpoint schema")
        learner = cls(**data["config"])
        learner.policy.load_state_dict(data["policy"], strict=True)
        learner.updates, learner.transitions = data["updates"], data["transitions"]
        if "batch_sizes" in data:
            sizes = data["batch_sizes"]
            if (not isinstance(sizes,list) or len(sizes)!=learner.updates
                    or any(type(n) is not int or n<1 for n in sizes)
                    or sum(sizes)!=learner.transitions):
                raise ValueError("Invalid variable PPO batch sizes")
            learner.batch_sizes = sizes
        if (type(learner.transitions) is not int or learner.transitions < 0
                or type(learner.updates) is not int
                or ("batch_sizes" not in data and learner.updates != learner.transitions // learner.config["rollout_steps"])
                or not all(torch.isfinite(p).all() for p in learner.policy.parameters())):
            raise ValueError("Invalid full-task PPO checkpoint state")
        if restore_training:
            if type(data.get("training_window")) is not int or data["training_window"] < 1:
                raise ValueError("Missing training checkpoint state")
            learner.alg.optimizer.load_state_dict(data["optimizer"])
            learner.alg.learning_rate = learner.alg.optimizer.param_groups[0]["lr"]
            learner._rng = torch.Generator().set_state(data["sampling_rng"]).get_state()
            learner.training_window = data["training_window"]
        return learner
