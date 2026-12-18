"""Shared opt-in extraction features, credit and conservative incidental contact budget."""
import math

FINGERS = tuple(f"left_hand_{digit}_{i}_link" for digit, n in
                (("thumb", 3), ("middle", 2), ("index", 2)) for i in range(n))
# Development convention, not a damage calibration. Aggregate across links.
BRUSH_PEAK_N = 2.
BRUSH_IMPULSE_NS = 2. / 120.
BRUSH_STEPS = 2


def within_budget(peak, impulse, steps):
    return ((peak <= BRUSH_PEAK_N) & (impulse <= BRUSH_IMPULSE_NS) &
            (steps <= BRUSH_STEPS))


def clearance_credit(previous, following, held, completed):
    """Potential on the worst gap during verified opposition (gamma .999).

    Reverse partial credit on loss. Cash out only once, at the verified hold.
    A 2 cm proxy overlap to 3 cm separation spans the bounded signal.
    """
    score = ((following[..., 92:106].amin(-1) + .2) / .5).clamp(0., 1.)
    potential = .25 * score * held
    return .999 * potential - previous, potential * (~completed)


def gaps(pos, quat, centers, radii, segments):
    """Signed lower bounds in metres. Shape [world, finger, stem + nearest wood]."""
    import torch
    v = quat[:, :, None, :3].expand(-1, -1, centers.shape[1], -1)
    t = 2 * torch.cross(v, centers.expand_as(v), dim=-1)
    c = pos[:, :, None] + centers + quat[:, :, None, 3:] * t + torch.cross(v, t, dim=-1)
    a = segments[:, :3]
    u = segments[:, 3:6] - a
    d = c[..., None, :] - a
    w = ((d * u).sum(-1) / u.square().sum(-1)).clamp(0, 1)
    dist = ((d - w[..., None] * u).norm(dim=-1) - segments[:, 6] - radii[..., None]).amin(2)
    return torch.stack((dist[..., 0], dist[..., 1:].amin(-1)), -1)


class FingerGeometry:
    def __init__(self, env, bounds):
        import torch
        self.ids, names = env._robot.find_bodies(list(FINGERS), preserve_order=True)
        if tuple(names) != FINGERS:
            raise ValueError("Unexpected finger order")
        tensor = lambda x: torch.as_tensor(x, device=env.device, dtype=torch.float32)
        root = env.cfg.mounted_spec.robot_prim_path
        boxes = tensor([bounds[root + '/' + name] for name in names])
        half = (boxes[:, 1] - boxes[:, 0]) / 2
        if not torch.isfinite(boxes).all() or (half <= 0).any():
            raise ValueError("Invalid finger collision boxes")
        # Enclose each third of the longest axis in a separate sphere.
        along = torch.zeros_like(half).scatter_(1, half.argmax(1, keepdim=True), 1.) * half
        self.centers = boxes.mean(1)[:, None] + along[:, None] * tensor([-2/3, 0, 2/3])[:, None]
        self.radii = (half - along * (2/3)).norm(dim=-1, keepdim=True)
        f = env.cfg.fruit
        length = math.dist(f.center, f.anchor)
        tip = [a + (c-a)*f.stem_length/length for a,c in zip(f.anchor, f.center)]
        self.target = str(env.active_target_id)
        self.segments = tensor([[*f.anchor, *tip, .003]] + [
            [*b['start'], *b['end'], max(b['radius_start'], b['radius_end'])]
            for b in env.cfg.case_branches])
        if (len(self.segments) < 2 or not torch.isfinite(self.segments).all()
                or ((self.segments[:, :3]-self.segments[:, 3:6]).norm(dim=-1) <= 0).any()):
            raise ValueError("Invalid extraction geometry")

    def read(self, env, base):
        import torch
        from harvest_rl.compat import as_torch, canonical_quat
        if str(env.active_target_id) != self.target or base.shape != (env.num_envs, 92):
            raise ValueError("Wrong clearance target or observation")
        data = env._robot.data
        p = as_torch(data.body_pos_w)[:, self.ids] - as_torch(env.scene.env_origins)[:, None]
        q = canonical_quat(as_torch(data.body_quat_w)[:, self.ids])
        extra = gaps(p, q, self.centers, self.radii, self.segments)
        return torch.cat((base, (10 * extra.flatten(1)).clamp(-1, 1).to(base)), 1)


class FingerContacts:
    """Per-lane, per-episode budget. Subtract only identified wood on fingers."""
    def __init__(self, env, monitor, geometry):
        import torch
        from harvest_rl.mounted_native_telemetry import (inspected_branch_colliders,
                                                        inspected_target_stem_colliders)
        owners = geometry['collider_owners']
        root = '/World/envs/env_0/'
        shapes = (*inspected_branch_colliders(geometry),
                  *inspected_target_stem_colliders(geometry, env.active_target_id))
        paths = sorted({owners[p][len(root):] for p in shapes if owners[p].startswith(root)})
        if (not paths or not any(x.startswith('Stem_') for x in paths)
                or not any('/Colliders/B' in x for x in paths)
                or any(p not in shapes for p, a in owners.items()
                       if a.startswith(root) and a[len(root):] in paths)):
            raise ValueError("Ambiguous wood contact filters")
        roots = [f'/World/envs/env_{i}/' for i in range(env.num_envs)]
        actors = [r+'Robot/'+f for r in roots for f in FINGERS]
        filters = [[r+p for p in paths] for r in roots for _ in FINGERS]
        self.view = monitor.sim.create_rigid_contact_view(actors, filter_patterns=filters)
        order = list(self.view.sensor_paths)
        if (len(order) != len(actors) or set(order) != set(actors)
                or self.view.filter_count != len(paths)):
            raise RuntimeError("Incomplete finger/wood contact view")
        self.order = torch.tensor([order.index(x) for x in actors], device=env.device)
        self.ids = [monitor.names.index(f) for f in FINGERS]
        self.steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.impulse = torch.zeros_like(self.steps, dtype=torch.float)
        self.brush = torch.zeros_like(self.steps, dtype=torch.bool)

    def reset(self, ids):
        self.steps[ids] = self.impulse[ids] = 0

    def sample(self, residual, dt):
        pairs = self.view.get_contact_force_matrix(dt)[self.order].view(
            len(residual), len(FINGERS), -1, 3)
        return self.classify(residual, pairs, dt)

    def classify(self, residual, pairs, dt):
        import torch
        load = pairs.norm(dim=-1).sum((1, 2))
        touch = load > .01
        self.steps += touch.long()
        self.impulse += load * dt * touch
        allowed = touch & within_budget(load, self.impulse, self.steps)
        self.brush |= allowed
        rest = residual.clone()
        rest[:, self.ids] -= pairs.sum(2) * allowed[:, None, None]
        # If the budget is exceeded, opposing normals must not cancel the stop.
        force = rest.norm(dim=-1)
        force[:, self.ids] = torch.maximum(force[:, self.ids],
            pairs.norm(dim=-1).sum(2) * (touch & ~allowed)[:, None])
        return force
