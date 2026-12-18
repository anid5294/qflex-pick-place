"""Capture natural breaks on six fit scenes. No optimization or hold-based selection."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import train_mixed_ppo as driver

base = driver.base


def sample(env, learner, seed):
    import torch
    from harvest_rl.training.detached_curriculum import (
        N, capture, combine, fresh, map_state, restore, validate)
    from harvest_rl.training.vector_ppo import arm_command, stem_observation
    from harvest_rl.training.qflex_full_task import grip_observation, tracking_observation

    def advance(cmd):
        obs, event = env.advance_commands(cmd)
        st = env.get_state()
        obs = env.fingers.read(env, stem_observation(obs, st, env))
        obs = tracking_observation(grip_observation(obs, st), st).cpu().clone()
        if event["invalid"].any() or not torch.isfinite(obs).all():
            raise RuntimeError("Invalid physics")
        return obs, {k:v.cpu().clone() for k,v in event.items()}

    zero = torch.zeros(N,14,device=env.device)
    noise = torch.randn((301,N,14), generator=torch.Generator().manual_seed(seed))
    obs, event = advance(zero.clone())
    if (event["failed"] | event["acquired"] | ~event["attached"]).any():
        raise RuntimeError("Unsafe prime")
    policy = learner.policy
    done = torch.zeros(N,dtype=torch.bool)
    pending = torch.zeros_like(done)
    parts, lanes, checks = [], [], {}
    for step in range(1,122):
        policy.update_distribution(obs)
        raw = policy.action_mean + policy.action_std * noise[step-1]
        st = env.get_state()
        distance = (st["apple_pos"]-st["body_pos"][:,0]).norm(dim=1)
        cmd = arm_command(raw.to(env.device), distance, st["stem_tension"]/env.stem_break_force,
                          st["grasp_contact"], torch.full_like(distance,step==1,dtype=torch.bool))
        cmd[(done | pending).to(env.device)] = 0
        obs, event = advance(cmd)
        valid = fresh(obs,event)
        for i in pending.nonzero().flatten().tolist():
            checks[i]["checks"].append(bool(valid[i]))
        done |= pending | event["failed"]
        pending = event["verified_break"] & ~done & (step<=120)
        ids = pending.nonzero().flatten()
        if len(ids):
            parts.append(capture(env,ids.to(env.device)))
            for i in ids.tolist():
                lanes.append(i)
                checks[i] = dict(step=step,seed=seed,checks=[])
        if done.all() or (step>=120 and not pending.any()):
            break
    if not lanes:
        return {}, {}
    snap = combine(parts)
    validate(env,snap,len(lanes))
    ids = torch.tensor(lanes,device=env.device)
    for _ in range(2):
        restore(env,ids,snap)
        valid = fresh(*advance(zero.clone()))
        for i in lanes:
            checks[i]["checks"].append(bool(valid[i]))
    admitted = {}
    for j,i in enumerate(lanes):
        if checks[i]["checks"] == [True]*3:
            row = map_state(snap,lambda x:x[j:j+1].cpu().clone())
            admitted[i] = dict(**checks[i],snapshot=row)
    return admitted, checks


def build(manifest, path, out):
    import torch
    from isaaclab.app import AppLauncher
    torch.set_num_threads(1)
    app = AppLauncher(headless=True,device="cuda:0",enable_cameras=False,
        kit_args=f"--portable-root {out}/kit --/log/file={out}/kit.log").app
    try:
        driver.overlay()
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        from harvest_rl.training.detached_curriculum import N, SOURCE, identity, load_bank, sha256_stream
        if hashlib.sha256(path.read_bytes()).hexdigest()!=SOURCE:
            raise ValueError("Frozen development policy mismatch")
        learner = FullTaskPPO.load(path,restore_training=True)
        learner.policy.eval()
        rows, resolve = driver.setup(manifest,detached=True)
        scenes = {}
        report = dict(source=SOURCE,scenes=[],ready=False)
        with torch.no_grad():
            # Fail fast on sparse fit targets, preserving the original per-scene seeds.
            priority = {"15":0, "3":1, "29":2}
            for j,row in sorted(enumerate(rows),key=lambda item: priority.get(str(item[1]["fruit"]),3)):
                samples = scenes[identity(row)] = {}
                info = dict(scene=identity(row),attempts=[])
                report["scenes"].append(info)
                args = resolve(row)
                for attempt in range(3):
                    base.check_space(out)
                    # Previous matched audit found no admissible lane for fruit 15 on seed 66411.
                    seed = 66407+j+(attempt+int(str(row["fruit"])=="15"))*1000
                    admitted, checks = base.measure(*args,N,learner,False,True,False,3,32,True,
                        collector=lambda env:sample(env,learner,seed))
                    info["attempts"].append(dict(seed=seed,candidates=checks))
                    for i,entry in admitted.items():
                        samples.setdefault(i,entry)
                    info["lanes"] = sorted(samples)
                    print("target",row["fruit"],"attempt",attempt+1,"lanes",len(samples),flush=True)
                    (out/"progress.json").write_text(json.dumps(report,indent=2))
                    if len(samples)>=2:
                        break
                if len(samples)<2:
                    report["stop"] = "insufficient_coverage"
                    break
        path = out/"snapshots.pt"
        torch.save(dict(version=1,worlds=N,source=SOURCE,scenes=scenes),path)
        with path.open("rb") as f:
            report["sha256"] = sha256_stream(f)
        if len(scenes)==6 and all(len(samples)>=2 for samples in scenes.values()):
            load_bank(path,report["sha256"],rows)
            report["ready"] = True
        (out/"RESULT.json").write_text(json.dumps(report,indent=2))
    finally:
        app.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","output","checkpoint"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    manifest = base.load_manifest(args.manifest.resolve())
    lock = Path(manifest["runtime_lock_path"]).resolve()
    out = args.output.resolve()
    if base.ROOT.parent not in lock.parents or base.ROOT.parent not in out.parents:
        raise ValueError("Require isolated workspace")
    with lock.open("r") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if base.competing_trials():
            raise RuntimeError("Competing simulator")
        base.check_space(out.parent)
        out.mkdir()
        build(manifest,args.checkpoint,out)
