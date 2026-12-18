"""Experimental, training-only acquisition and controlled detachment on the dense GPU tensor bridge."""
import math
import time

import torch

from .qflex_full_task import (CONTACT_THRESHOLD, FORMATION_LIMIT, extraction_credit,
                              extraction_potential, stem_observation, release_observation, release_cost)
from .tensor_bridge import arm_command


def initialize(learner, worlds, horizon, *, continuation=False):
    if ((not continuation and (learner.transitions or learner.updates)) or learner.rollout_rows or
            learner.alg.transition.actions is not None or
            learner.config["obs_dim"] not in (86,92,94,106,114,121) or not 1 <= horizon <= FORMATION_LIMIT or
            worlds * horizon != learner.config["rollout_steps"]):
        raise ValueError("Require an idle 86-, 92-, 94-, 106-, 114- or 121-input PPO and a whole vector rollout")
    dim = learner.config["obs_dim"]
    learner.alg.init_storage("rl", worlds, horizon, [dim], [dim], [14])


class Acquisition:
    def __init__(self, n, limit=FORMATION_LIMIT):
        self.limit = limit
        self.steps = torch.zeros(n, dtype=torch.long)
        self.touched = torch.zeros(n, dtype=torch.bool)
        self.best = self.steps.clone()
        self.streak = self.steps.clone()
        self.reach = torch.zeros(n)

    def advance(self, prime, active, obs, reach, failure, acquired):
        self.steps[prime] = self.best[prime] = self.streak[prime] = 0
        self.touched[prime] = False
        self.steps += active.long()
        deadline = active & (self.steps >= self.limit)
        lost = active & (failure | deadline)
        won = active & acquired & ~lost
        done = lost | won
        forces = obs[:, 65:72]
        if not ((forces >= 0) & (forces <= 1)).all():
            raise ValueError("Invalid contact channels")
        thumb = forces[:, :3].amax(1) >= CONTACT_THRESHOLD
        finger = forces[:, 3:].amax(1) >= CONTACT_THRESHOLD
        touch = (thumb | finger) & ~done & (active | prime)
        first = touch & ~self.touched & active
        self.touched |= touch
        self.streak = (self.streak + 1) * (active & ~done & thumb & finger)
        progress = (self.streak > self.best) & (self.streak <= 4)
        self.best[progress] = self.streak[progress]
        reward = torch.where(lost, -10., reach - self.reach + .5*won + .02*first + .05*progress)
        self.reach = reach
        return reward * active, done, won, deadline


class Detachment(Acquisition):
    """V5 or extraction_v7. Stop approach and contact shaping at the first attached grasp."""
    def __init__(self, n, *, shaped=False):
        super().__init__(n, limit=300)
        self.shaped = shaped
        self.potential = self.reach.clone()
        self.consecutive = self.steps.clone()
        self.seen = self.touched.clone()
        self.hold = self.steps.clone()
        self.held = self.seen.clone()
        self.broken = self.seen.clone()
        self.gap_potential = self.reach.clone()
        self.transport = self.reach.clone()
        self.transport_valid = self.seen.clone()

    def step(self, prime, active, obs, reach, event, transport, load=None, *, previous=None):
        for state in (self.seen, self.hold, self.held, self.broken, self.transport_valid,
                      self.gap_potential, self.potential, self.consecutive):
            state[prime] = 0
        extraction = active & self.seen
        failed, acquired, collision, attached, grasp, verified, controlled = (
            event[k].cpu() for k in ('failed','acquired','collision','attached','grasp',
                                      'verified_break','controlled'))
        # V4's acquisition terminal blocks the contact bonuses on the grasp
        # sample. V5 instead continues through the break and retention.
        reward, _, new, expired = super().advance(prime, active, obs, reach, failed, acquired)
        lost = active & (failed | expired)
        valid = active & ~lost
        reward[self.seen & valid] = 0.
        self.seen |= new
        self.hold = (self.hold + 1) * (valid & attached & grasp)
        held = (self.hold >= 5) & ~self.held
        self.held |= held
        raw_break = active & ~attached & ~self.broken
        self.broken |= raw_break
        clean = verified & valid
        won = controlled & valid
        done = lost | won
        reward -= .01*(active & ~done) + (active & collision).float()
        if self.shaped:
            if load is None or not torch.isfinite(load).all():
                raise ValueError("Require finite normalized stem tension")
            retained = event['retained'].cpu() & valid
            self.consecutive = clean.long() + retained * (self.consecutive + 1)
            if not torch.equal(self.consecutive == 6, won):
                raise RuntimeError("Retention tracking disagrees with bridge")
            following = extraction_potential(valid & attached & grasp, load.clamp(0,1),
                                              self.consecutive) * (valid & ~done)
            reward += extraction_credit(self.potential, following, won) * active
            self.potential = following
        else:
            present = valid & ~attached & grasp
            reward += 2. * (transport-self.transport) * (present & self.transport_valid)
            self.transport = transport
            self.transport_valid = present
            reward += .5*clean + 1.5*won
        if obs.shape[1] in (106,114,121):
            from .finger_clearance import clearance_credit
            eligible = valid & ((attached & grasp) | clean | event["retained"].cpu())
            credit, self.gap_potential = clearance_credit(self.gap_potential, obs, eligible, won)
            reward += credit * active
        if obs.shape[1] == 121:
            from .qflex_full_task import stability_credit
            if previous is None or self.shaped:
                raise ValueError("Stability requires consecutive observations and V5")
            self.stability = stability_credit(previous, obs, valid & event["retained"].cpu())
            if hasattr(self,"assisted"):
                from .qflex_full_task import HOLD_CONTROLS
                self.stability[self.assisted & (self.steps>HOLD_CONTROLS)] = 0
            reward += self.stability
        if hasattr(self,"loading"):
            from .extraction_reward import RECOVERY
            if self.reward_version == RECOVERY:
                replacement = self.loading.replace(extraction,new,event,load,expired,won,self.stability)
                reward = torch.where(extraction,replacement+credit,reward)
            else:
                reward += self.loading.apply(extraction,new,event,load,done,expired,won,raw_break)
        milestones = dict(grasps=new, attached_hold5=held, breaks=raw_break,
                          breaks_after_grasp=raw_break & self.seen, gripped_breaks=clean,
                          controlled=won)
        return reward, done, won, expired, milestones


class ContinuousRollout:
    """One physical scene and objective across multiple optimizer updates."""
    def __init__(self, env, learner, horizon, *, detach, interleave=False):
        from rsl_rl.storage import RolloutStorage

        class LiveStorage(RolloutStorage):
            def compute_returns(self, last_values, gamma, lam, normalize_advantage=True):
                # Right-align packed histories so each lane bootstraps from its
                # actual successor. Padding precedes, never follows, live rows.
                n = self.num_transitions_per_env
                ticks = torch.arange(n)[:, None]
                self.valid = ticks >= n-self.counts
                source = (ticks + self.counts) % n
                lanes = torch.arange(self.num_envs)
                for key in ("observations","privileged_observations","actions","values",
                            "actions_log_prob","mu","sigma","rewards","dones"):
                    data = getattr(self,key)
                    data.copy_(data[source,lanes])
                super().compute_returns(last_values, gamma, lam, normalize_advantage=False)
                if normalize_advantage:
                    a = self.advantages[self.valid]
                    self.advantages[self.valid] = (a-a.mean())/(a.std()+1e-8)

            def mini_batch_generator(self, num_mini_batches, num_epochs=8):
                # RSL-RL 2.3.3 feed-forward tuple. tensor_split retains the
                # remainder when asynchronous primes make the batch uneven.
                fields = [getattr(self,key)[self.valid] for key in (
                    "observations","privileged_observations","actions","values",
                    "advantages","returns","actions_log_prob","mu","sigma")]
                order = torch.randperm(len(fields[0]))
                if len(order) < num_mini_batches:
                    raise RuntimeError("Too few live transitions")
                for _ in range(num_epochs):
                    for idx in order.tensor_split(num_mini_batches):
                        yield (*[v[idx] for v in fields], (None,None), None, None)

        if (learner.rollout_rows or learner.alg.transition.actions is not None
                or learner.config["obs_dim"] not in (86,92,94,106,114,121) or learner.config["gamma"] != .999
                or horizon < 2 or learner.policy.is_recurrent):
            raise ValueError("Expected idle feed-forward PPO")
        self.env, self.learner, self.detach = env, learner, detach
        n = env.num_envs
        if interleave and (not detach or n % 4):
            raise ValueError("Interleaving requires four-lane groups in detachment")
        self.rehearsal = Acquisition(n) if interleave else None
        self.mask = (torch.arange(n) % 4 == 3) & interleave
        self.task = Detachment(n) if detach else Acquisition(n)
        dim = learner.config["obs_dim"]
        self.obs = torch.zeros(n,dim)
        self.prime = torch.ones(n,dtype=torch.bool)
        self.storage = LiveStorage("rl",n,horizon,[dim],[dim],[14],device="cpu")
        learner.alg.storage = self.storage
        if not hasattr(learner, "batch_sizes"):
            size = learner.config["rollout_steps"]
            if learner.transitions != size*learner.updates:
                raise ValueError("Start from a completed PPO update")
            learner.batch_sizes = [size]*learner.updates


@torch.no_grad()
def collect(env, learner, *, evaluate=False, detach=False, shaped=False, stream=None, handoff=None, shadow=False, reward_version=None):
    """Pack live transitions in temporal order per world. One episode per lane for inference."""
    start = time.monotonic()
    n = env.num_envs
    alg = learner.alg
    buf = alg.storage
    if not evaluate and (buf.num_envs != n or buf.step or alg.transition.actions is not None):
        raise ValueError("Expected empty matching PPO storage")
    if shaped and (not detach or learner.config["gamma"] != .999):
        raise ValueError("Extraction shaping requires detachment and gamma .999")
    task = Detachment(n, shaped=shaped) if detach else Acquisition(n)
    horizon = task.limit if evaluate else buf.num_transitions_per_env
    counts = torch.zeros(n, dtype=torch.long)
    finished = torch.zeros(n, dtype=torch.bool)
    prime = ~finished
    dim = learner.config["obs_dim"]
    if dim in (94,106,114,121) and shaped:
        raise ValueError("Release inputs use V4 acquisition and release_v8 detachment")
    obs = torch.zeros(n, dim)
    if stream is not None:
        if (evaluate or shaped or stream.env is not env or stream.learner is not learner
                or stream.detach != detach or stream.storage is not buf):
            raise ValueError("Stream must keep the same scene, learner and objective")
        task, prime, obs = stream.task, stream.prime, stream.obs
    mixed = stream is not None and stream.rehearsal is not None
    mask = stream.mask if mixed else torch.zeros(n,dtype=torch.bool)
    starts = getattr(stream, "starts", None)
    assisted = starts.mask if starts else torch.zeros_like(prime)
    if handoff is not None:
        if not detach or shaped or mixed or starts or dim!=121 or (not evaluate and stream is None):
            raise ValueError("Natural 121-input extraction only")
        handoff.verify()
        if stream is not None:
            if getattr(stream,"handoff",handoff) is not handoff:
                raise RuntimeError("Frozen actor changed within episode")
            stream.handoff=handoff
    elif shadow or getattr(stream,"handoff",None) is not None:
        raise ValueError("Missing frozen policy")
    if shadow:
        if not evaluate:
            raise ValueError("Switch verification is deterministic")
        from .tensor_bridge import Bridge
        reference_bridge=Bridge(n,"cpu")
        reference_task=Detachment(n)
        from .extraction_reward import configure
        configure(reference_task,reward_version,True,learner.config["gamma"])
    if reward_version is not None or getattr(task,"reward_version",None) is not None:
        from .extraction_reward import configure
        configure(task,reward_version,handoff is not None,learner.config["gamma"])
    entering = int((~prime).sum())
    ticks = longest = 0
    last = obs.clone()
    totals = dict(grasps=0, failures=0, deadlines=0, collisions=0, primes=0, idle=0, reward=0.)
    if mixed:
        totals.update(rehearsal_controls=0,rehearsal_grasps=0,rehearsal_failures=0,
                      rehearsal_collisions=0,rehearsal_deadlines=0)
    if handoff is not None:
        totals.update(acquisition_controls=0,extraction_controls=0,extraction_reward=0.,
                      handoffs=[],loss_tail_controls=0)
        if evaluate:
            totals["timeline"]=[]
    if shaped:
        totals["events"] = []
    while not finished.all():
        ticks += 1
        active = ~(prime | finished)
        rows = active.nonzero().flatten()
        # Stage ownership is decided BEFORE the action which may establish grasp.
        learning = active & task.seen if handoff is not None else active
        if handoff is not None:
            totals["acquisition_controls"] += int((active & ~learning).sum())
            totals["extraction_controls"] += int(learning.sum())
            totals["loss_tail_controls"] += int((learning & task.broken & (env.bridge.streak.cpu()==0)).sum())
        totals["primes"] += int(prime.sum())
        totals["idle"] += int(finished.sum())
        steps = torch.where(mask,stream.rehearsal.steps,task.steps) if mixed else task.steps
        commands = torch.zeros(n, 14, device=env.device)
        if len(rows):
            if handoff is not None:
                sample = handoff.act(learner,obs[rows],learning[rows],evaluate)
            elif evaluate:
                sample = learner.policy.act_inference(obs[rows])
            else:
                with learner._private_rng():
                    sample = alg.act(obs[rows], obs[rows])
            if not torch.isfinite(sample).all():
                raise RuntimeError("Invalid policy action")
            st = env.get_state()
            distance = (st["apple_pos"] - st["body_pos"][:, 0]).norm(dim=1)
            ids = rows.to(env.device)
            commands[ids] = arm_command(sample.to(env.device), distance[ids],
                (st["stem_tension"]/env.stem_break_force)[ids], st["grasp_contact"][ids],
                ((steps[rows] == 0) & ~assisted[rows]).to(env.device))
            if shadow:
                handoff.shadow(obs[rows],sample,commands[ids],distance[ids],
                    (st["stem_tension"]/env.stem_break_force)[ids],st["grasp_contact"][ids],
                    (steps[rows]==0).to(env.device))
        following, event = env.advance_commands(commands)
        st = env.get_state()
        distance = (env._grasp_point() - st["apple_pos"]).norm(dim=1)
        reach = (.20 / (.20 + distance)).cpu()
        if dim in (92,106,114,121):
            following = stem_observation(following, st, env)
        if dim == 94:
            following = release_observation(following, st, env.stem_break_force)
        if dim in (106,114,121):
            following = env.fingers.read(env, following)
            if dim in (114, 121):
                from .qflex_full_task import grip_observation
                following = grip_observation(following, st)
            if dim == 121:
                from .qflex_full_task import tracking_observation
                following = tracking_observation(following, st)
            totals["brushes"] = totals.get("brushes", 0) + int((active & event["brush"].cpu()).sum())
        previous = obs
        obs = following.cpu().clone()
        failed, acquired, collision, invalid = (event[k].cpu() for k in
            ("failed", "acquired", "collision", "invalid"))
        if invalid.any() or not torch.isfinite(obs).all() or not torch.isfinite(reach).all():
            raise RuntimeError("Invalid simulator state")
        rejected = starts.verify(prime, obs, event) if starts else torch.zeros_like(prime)
        if (prime & ~assisted & (failed | acquired | st["grasp_contact"].cpu() | ~event["attached"].cpu())).any():
            raise RuntimeError("Unsafe or already acquired physical prime")
        # Read the same peak used by the terminal decision before any reset.
        # Net residuals locate the affected link, not its contact partner.
        if hasattr(env, "monitor") and (active & collision).any():
            for i in (active & collision).nonzero().flatten().tolist():
                link = int(env.monitor.peak[i].argmax())
                phase = "approach"
                if detach and task.seen[i]:
                    phase = "attached" if event["attached"][i] else (
                        "after_break" if task.broken[i] else "break_step")
                totals.setdefault("contacts", []).append(dict(
                    lane=i, step=int(steps[i])+1, phase=phase, rehearsal=bool(mask[i]),
                    link=env.monitor.names[link], peak_N=float(event["peak"][i]),
                    grip=bool(event["grasp"][i]), attached=bool(event["attached"][i])))
        if detach:
            basket = (env.basket_pos - st["apple_pos"]).norm(dim=1)
            transport = (.20 / (.20 + basket)).cpu()
            if not torch.isfinite(transport).all():
                raise RuntimeError("Invalid basket distance")
            load = (st["stem_tension"]/env.stem_break_force).cpu() if shaped or reward_version else None
            reward, done, won, expired, marks = task.step(prime, active & ~mask, obs, reach, event, transport, load, previous=previous)
            if shadow:
                # Verify the unswitched task on the same physical observations.
                ref={k:v.cpu() for k,v in event.items()}
                physical=ref["invalid"]|ref["collateral"]|ref["limits"]|(ref["native"]!=0)
                check=reference_bridge.advance(ref["attached"],ref["grasp"],ref["collision"],physical)
                if any(not torch.equal(v[active],ref[k][active]) for k,v in check.items()):
                    raise RuntimeError("Bridge mismatch")
                ref.update(check)
                rr,rd,rw,rx,rm=reference_task.step(prime,active,obs,reach,ref,transport,load,previous=previous)
                if (not torch.equal(rr,reward) or not torch.equal(rd,done)
                        or any(not torch.equal(marks[k],v) for k,v in rm.items())):
                    raise RuntimeError("Unswitched event mismatch")
            if handoff is not None:
                totals["extraction_reward"]+=float(reward[learning].sum())
                for i in marks["grasps"].nonzero().flatten().tolist():
                    totals["handoffs"].append(dict(lane=i,tick=ticks,step=int(task.steps[i]),
                        thumb=float(obs[i,65:68].max()),finger=float(obs[i,68:72].max()),
                        tension=float(st["stem_tension"][i]),clearance=float(obs[i,92:106].min()),
                        tracking_error=float(obs[i,114:121].norm())))
                if evaluate:
                    for name,flag in dict(**marks,collision=collision,terminal=done).items():
                        for i in (active & flag).nonzero().flatten().tolist():
                            totals["timeline"].append([ticks,i,name])
            if starts:
                starts.account(task, prime, active, event, transport, marks, done, rejected)
            if dim == 121:
                totals["stability_credit"] = totals.get("stability_credit", 0.) + float(task.stability.sum())
            if dim == 94:
                # Rotating velocity into the policy frame preserves speed.
                speed = obs[:,61:64].norm(dim=1)
                cost = release_cost(speed) * marks["gripped_breaks"]
                reward -= cost
                totals["release_cost"] = totals.get("release_cost",0.) + float(cost.sum())
                for i in marks["breaks"].nonzero().flatten().tolist():
                    totals.setdefault("release_events",[]).append(dict(
                        lane=i, episode_step=int(task.steps[i]), speed=float(speed[i]),
                        gripped=bool(marks["gripped_breaks"][i]), cost=float(cost[i])))
            if mixed:
                # The two objectives share a policy, but each lane has its own
                # terminal mask, episode clock, reward history and bootstrap.
                ar, ad, aw, ax = stream.rehearsal.advance(prime, active & mask, obs, reach, failed, acquired)
                reward = torch.where(mask,ar,reward)
                done = done | ad
                won = won | aw
                expired = expired | ax
                totals["rehearsal_controls"] += int((active & mask).sum())
                totals["rehearsal_grasps"] += int(aw.sum())
                totals["rehearsal_failures"] += int((ad & ~aw & ~ax).sum())
                totals["rehearsal_deadlines"] += int(ax.sum())
                totals["rehearsal_collisions"] += int((active & mask & collision).sum())
            if shaped:
                for i in (marks["grasps"] | marks["attached_hold5"] | marks["breaks"] | done).nonzero().flatten().tolist():
                    totals["events"].append(dict(lane=i, control=int(counts[i])+1,
                        episode_step=int(task.steps[i]), load=float(load[i]),
                        marks=[k for k,m in marks.items() if m[i]], collision=bool(collision[i]),
                        failed=bool(failed[i]), terminal=bool(done[i]), reward=float(reward[i])))
            for key, milestone in marks.items():
                totals[key] = totals.get(key, 0) + int(milestone.sum())
        else:
            reward, done, won, expired = task.advance(prime, active, obs, reach, failed, acquired)
            totals["grasps"] += int(won.sum())
        rows = learning.nonzero().flatten()
        if len(rows) and not evaluate:
            # RSL-RL's single storage cursor cannot skip asynchronous priming.
            # Scatter the same feed-forward fields as RolloutStorage.add_transitions.
            index = counts[rows], rows
            t = alg.transition
            buf.observations[index] = t.observations
            buf.privileged_observations[index] = t.privileged_observations
            buf.actions[index] = t.actions
            buf.values[index] = t.values
            buf.actions_log_prob[index] = t.actions_log_prob.view(-1, 1)
            buf.mu[index] = t.action_mean
            buf.sigma[index] = t.action_sigma
            buf.rewards[index] = reward[rows, None]
            buf.dones[index] = done[rows, None].to(buf.dones.dtype)
            t.clear()
            last[rows] = obs[rows]
        counts += learning.long()
        totals["failures"] += int((done & ~won & ~expired).sum())
        totals["deadlines"] += int(expired.sum())
        totals["collisions"] += int((active & collision).sum())
        totals["reward"] += float(reward.sum())
        if stream is not None:
            longest = max(longest, int(task.steps.max()))
        else:
            finished |= done if evaluate else counts == horizon
        prime = (done | rejected) & ~finished
        if starts and prime.any():
            starts.reset(env, prime)
        elif prime.any():
            env.reset_rows(prime.nonzero().flatten().to(env.device))
        if stream is not None and ticks == horizon:
            stream.prime, stream.obs = prime, obs
            buf.counts = counts
            totals.update(entering=entering, continuing=int((~prime).sum()), longest=longest,
                          beyond_128=int(((task.steps>128) & ~prime).sum()))
            break
    if handoff is not None:
        handoff.verify()
        if int(counts.sum())!=totals["extraction_controls"]:
            raise RuntimeError("Stage accounting mismatch")
    if not evaluate:
        buf.step = horizon
        learner.transitions += int(counts.sum())
        learner._next_observation = last
    if reward_version:
        task.loading.flush(totals)
    completed = totals["failures"] + totals["deadlines"] + totals["controlled" if detach else "grasps"]
    if mixed:
        completed += totals["rehearsal_grasps"]
        if not 0 < totals["rehearsal_controls"] < int(counts.sum()):
            raise RuntimeError("Missing objective in mixed PPO update")
    completed += totals.get("detached_holds", 0)
    pending = entering + totals["primes"] - totals.get("detached_rejections", 0) - completed
    if stream is not None and pending != totals["continuing"]:
        raise RuntimeError("Missing or repeated episode at PPO boundary")
    return dict(totals, completed=completed, censored=pending if stream is None else 0,
                controls=int(counts.sum()), seconds=time.monotonic()-start)


def train_update(env, learner, *, detach=False, shaped=False, stream=None):
    result = collect(env, learner, detach=detach, shaped=shaped, stream=stream)
    return optimize_rollout(learner, result, stream)


def optimize_rollout(learner, result, stream):
    """Optimize one local or synchronously merged rollout."""
    before = [p.detach().clone() for p in learner.policy.actor.parameters()]
    start = time.monotonic()
    learner.alg.compute_returns(learner._next_observation)
    with learner._private_rng():
        metrics = {k: float(v) for k, v in learner.alg.update().items()}
    if not all(math.isfinite(x) for x in metrics.values()) or not all(
            torch.isfinite(p).all() for p in learner.policy.parameters()):
        raise RuntimeError("Nonfinite PPO update")
    learner.updates += 1
    if stream is not None:
        learner.batch_sizes.append(result["controls"])
        with torch.no_grad():
            b = stream.storage
            old = torch.distributions.Normal(b.mu[b.valid], b.sigma[b.valid])
            learner.policy.update_distribution(b.observations[b.valid])
            kl = torch.distributions.kl_divergence(old,learner.policy.distribution).sum(-1).mean()
            if not torch.isfinite(kl):
                raise RuntimeError("Invalid policy divergence")
            result.update(policy_kl=float(kl), learning_rate=learner.alg.learning_rate)
    delta = sum(float((x-y.detach()).square().sum()) for x,y in zip(before, learner.policy.actor.parameters()))
    return dict(result, update_seconds=time.monotonic()-start, actor_delta_l2=math.sqrt(delta),
                losses=metrics, updates=learner.updates, transitions=learner.transitions)
