"""Training-only reward overlay for natural, hierarchical extraction.

All state is per physical episode on CPU. No extra policy observations, controller
changes, or replay-time reconstruction. Detachment supplies V5 clearance. RecoveryCredit replaces the remaining extraction terms.
"""
import torch

GAMMA = .999
VERSION = "opposition_load_v1"
RECOVERY = "recoverable_extraction_v1"


class _EpisodeState:
    def __init__(self, n):
        self.floor = torch.zeros(n)
        self.best = torch.zeros(n)
        self.previous = torch.zeros(n)
        self.balance = torch.zeros(n, dtype=torch.float64)
        self.lost = torch.zeros(n, dtype=torch.long)
        self.age = torch.zeros_like(self.lost)
        self.penalized = torch.zeros(n, dtype=torch.bool)
        self.reached = torch.zeros(n, 3, dtype=torch.bool)
        self.levels = torch.tensor([.3, .6, .8])
        self.metrics = []

    def begin(self, ids, load):
        self.floor[ids] = load[ids].clamp(.20, .90)
        self.best[ids] = self.floor[ids]
        for x in (self.previous,self.balance,self.lost,self.age,self.penalized,self.reached):
            x[ids] = 0


class LoadingCredit(_EpisodeState):
    def advance(self, live, load, attached, grip, unsafe, done, timeout, success, invalid_break=None):
        """Return extra reward and diagnostic terms. 'done' excludes truncations."""
        self.age += live.long()
        self.lost[live] = (self.lost[live]+1) * ~grip[live]
        loss = live & ((self.lost >= 6) | (~attached & ~grip))
        if invalid_break is not None:
            loss |= live & invalid_break
        penalty = loss & ~self.penalized
        self.penalized |= loss
        safe = live & attached & grip & ~unsafe
        sustained = torch.minimum(load.clamp(0,.90), self.previous) * safe
        self.previous[live] = load[live].clamp(0,.90) * safe[live]
        reached = sustained[:,None] >= self.levels
        milestones = reached & ~self.reached
        self.reached |= reached
        gain = (sustained-self.best).clamp_min(0) * ~self.penalized
        self.best += gain
        bonus = gain * (.75/.70)
        # Balance is in current-tick units, equivalent to dividing the
        # cumulative discounted payments by gamma ** (age - 1).
        self.balance += bonus.double()
        keep = (live & timeout & safe & ~self.penalized)
        # Retain only the fraction of peak progress still sustained at timeout.
        fraction = ((sustained-self.floor).clamp_min(0) /
                    (self.best-self.floor).clamp_min(1e-8)).clamp(0,1)
        revoke = live & (loss | unsafe | (done & ~success))
        refund = self.balance * revoke * (1. - keep.double()*fraction.double())
        self.balance -= refund
        self.balance[live & ~done] /= GAMMA
        delta = bonus - penalty.float() - refund.float() + 1.5*(live & success)
        return delta, bonus, refund, penalty, milestones

    def apply(self, live, handoff, event, load, done, timeout, success, raw_break):
        if not torch.isfinite(load).all() or (load<0).any():
            raise ValueError("Nonfinite or negative normalized tension")
        self.begin(handoff,load)
        attached,grip,failed,collision = (event[k].cpu().bool() for k in
                                          ('attached','grasp','failed','collision'))
        delta,bonus,refund,penalty,levels=self.advance(
            live,load,attached,grip,failed|collision,done,timeout,success,raw_break & ~event["verified_break"].cpu())
        self.metrics.append(torch.stack([
            live & grip, live & attached, live & attached & grip,
            *levels.unbind(1), penalty, self.age*penalty, bonus, refund,
            live & timeout & ~self.reached[:,0], live & collision,
            live & (self.age==10) & grip, live & (self.age==10),
        ],dim=1).double())
        return delta

    def flush(self, totals):
        m=torch.stack(self.metrics)
        self.metrics.clear()
        keys=('opposition_controls','attached_controls','attached_opposition_controls',
              'load30','load60','load80','loss_events','loss_age','load_paid','load_reversed',
              'low_load_timeouts','extraction_collisions','grip10','observed10')
        sums=m.sum((0,1))
        for i,k in enumerate(keys):
            if k!='loss_age':
                totals[k]=float(sums[i]) if k in ('load_paid','load_reversed') else int(sums[i])
        totals['loss_ages']=m[:,:,7][m[:,:,6].bool()].long().tolist()


def configure(task, version, hierarchical, gamma):
    if version not in (None,VERSION,RECOVERY) or (version and (not hierarchical or gamma!=GAMMA)):
        raise ValueError("Loading requires natural hierarchical extraction at gamma=.999")
    if getattr(task,'reward_version',version)!=version:
        raise ValueError("Reward version cannot change on a live stream")
    task.reward_version=version
    if version and not hasattr(task,'loading'):
        task.loading=(RecoveryCredit if version==RECOVERY else LoadingCredit)(len(task.steps))




class RecoveryCredit(_EpisodeState):
    """Centered extraction outcome with reversible progress, for offline qualification.

    The V5 failure and time terms have a constant return of -10 on failure.
    Removing this constant gives 0 on failure and +10 on success. A unit of
    opposition credit is outstanding at handoff. Keep clearance separately.
    """
    def __init__(self, n):
        super().__init__(n)
        self.potential = torch.zeros(n)
        self.debt = torch.zeros_like(self.penalized)
        self.irreversible = torch.zeros_like(self.penalized)
        self.stable = torch.zeros(n)
        self.contact = torch.zeros_like(self.age)

    def begin(self, ids, load):
        super().begin(ids, load)
        self.potential[ids] = 1.
        self.debt[ids] = self.irreversible[ids] = False
        self.stable[ids] = self.contact[ids] = 0

    def score(self, live, load, attached, grip, unsafe, collision, timeout, success,
              clean, retained, stability):
        # Reuse V1's event counters only. Never gate recovery on the first loss.
        self.age += live.long()
        self.lost[live] = (self.lost[live]+1) * ~grip[live]
        safe = live & attached & grip & ~unsafe
        self.contact[live] = (self.contact[live]+1) * safe[live]
        sustained = torch.minimum(self.previous, load.clamp(0,.90)) * safe
        self.previous[live] = load[live].clamp(0,.90) * safe[live]
        levels = sustained[:,None] >= self.levels
        new = levels & ~self.reached
        self.reached |= levels
        tail = live & self.penalized
        self.irreversible |= live & ~attached & ~(clean | retained)
        loss = live & ((self.lost >= 6) | self.irreversible)
        first = loss & ~self.penalized
        self.penalized |= loss
        self.debt |= loss
        recover = live & self.debt & ~self.irreversible & ~unsafe & ((self.contact >= 2) | clean)
        self.debt &= ~recover
        progress = (sustained-self.floor).clamp_min(0) * (.75/.70)
        # Only a verified, uninterrupted break can bank break and stability credit.
        self.stable += stability * (live & retained & ~unsafe)
        following = torch.where(attached, (~self.debt).float()+progress,
                                (2.25+self.stable) * ~self.irreversible)
        reward = GAMMA*following - self.potential
        # At a true terminal cash out exactly once, without discounting twice.
        keep = timeout & (self.contact >= 2) & safe
        terminal = (14.5+self.stable)*success + (1.+progress)*keep
        reward = torch.where(unsafe | timeout | success, terminal-self.potential, reward)
        self.potential[live] = following[live]
        self.metrics.append(torch.stack([
            live & grip, live & attached, live & attached & grip, *new.unbind(1),
            first, self.age*first, live & timeout & ~self.reached[:,0],
            live & collision, live & (self.age==10) & grip, live & (self.age==10),
            tail, recover, live & success & self.penalized, tail & self.debt,
        ],dim=1).double())
        return (reward-collision.float())*live

    def replace(self, live, handoff, event, load, timeout, success, stability):
        if not torch.isfinite(load).all() or (load<0).any():
            raise ValueError('Invalid stem tension')
        self.begin(handoff, load)
        attached,grip,failed,collision,clean,retained = (
            event[k].cpu().bool() for k in ('attached','grasp','failed','collision','verified_break','retained'))
        return self.score(live,load,attached,grip,failed|collision,collision,timeout,
                          success,clean,retained,stability)

    def flush(self, totals):
        m = torch.stack(self.metrics)
        self.metrics.clear()
        keys = ('opposition_controls','attached_controls','attached_opposition_controls',
                'load30','load60','load80','loss_events','loss_age','low_load_timeouts',
                'extraction_collisions','grip10','observed10','after_loss_controls',
                'recoveries','recovered_successes','unrecovered_tail_controls')
        totals.update({k:int(v) for k,v in zip(keys,m.sum((0,1))) if k!='loss_age'})
        totals['loss_ages'] = m[:,:,7][m[:,:,6].bool()].long().tolist()
