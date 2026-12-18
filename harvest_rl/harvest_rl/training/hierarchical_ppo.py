"""Independent extraction PPO. Switch only after the physical acquisition sample."""
import torch
from .full_task_ppo import FullTaskPPO
from .tensor_bridge import arm_command


def split_parent(parent):
    if parent.config['obs_dim'] != 121 or parent.rollout_rows:
        raise ValueError("Expected an idle 121-input acquisition checkpoint")
    frozen = parent.policy.eval().requires_grad_(False)
    extraction = FullTaskPPO(**parent.config)
    extraction.policy.actor.load_state_dict(frozen.actor.state_dict())
    with torch.no_grad():
        extraction.policy.log_std.copy_(frozen.log_std)
    if extraction.alg.optimizer.state or extraction.transitions or extraction.updates:
        raise RuntimeError("Extraction optimizer must be fresh")
    return frozen, extraction


class Handoff:
    """Immutable upstream reference. No simulator or episode state is held here."""
    def __init__(self, frozen):
        if frozen.training or any(p.requires_grad for p in frozen.parameters()):
            raise ValueError("Acquisition must be frozen")
        self.frozen = frozen
        self.reference = {k:v.clone() for k,v in frozen.state_dict().items()}

    def verify(self):
        if self.frozen.training or any(p.requires_grad for p in self.frozen.parameters()) or any(
                not torch.equal(v,self.reference[k]) for k,v in self.frozen.state_dict().items()):
            raise RuntimeError("Frozen policy changed")

    def act(self, learner, x, downstream, evaluate):
        upstream = self.frozen.act_inference(x)
        if evaluate:
            return torch.where(downstream[:,None],learner.policy.act_inference(x),upstream)
        if downstream.any():
            with learner._private_rng():
                active = x[downstream]
                upstream[downstream] = learner.alg.act(active,active)
        return upstream

    def shadow(self, x, sample, command, distance, load, grip, first):
        parent = self.frozen.act_inference(x)
        expected = arm_command(parent.to(distance.device),distance,load,grip,first)
        if not torch.equal(parent,sample) or not torch.equal(command,expected):
            raise RuntimeError("Identical actors produced different actions at handoff")
