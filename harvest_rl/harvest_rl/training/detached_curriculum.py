"""Training-only, same-world restoration of natural detached grasps."""
import hashlib
from pathlib import Path

import torch

from .qflex_full_task import CONTACT_THRESHOLD

N = 32
HOLD = 15
SOURCE = "f726121174cd13c0e8e8f824a4947d77e6b4799286bdf0d9fbb3e0758b66736c"


def fresh(obs, event):
    ok = ((obs[:,65:68].amax(1) >= CONTACT_THRESHOLD) &
          (obs[:,68:72].amax(1) >= CONTACT_THRESHOLD) & torch.isfinite(obs).all(1))
    for key in ("grasp", "retained"):
        ok &= event[key].cpu().bool()
    for key in ("attached", "failed", "collision", "native", "limits", "collateral", "invalid"):
        ok &= ~event[key].cpu().bool()
    return ok


def map_state(data, fn):
    if isinstance(data, dict):
        return {k:map_state(v,fn) for k,v in data.items()}
    return fn(data)


def buffers(env):
    env._save_dense_view()
    def tensors(obj):
        return {k:t for k,t in vars(obj).items() if isinstance(t,torch.Tensor) and t.ndim and t.shape[0]==env.num_envs}
    result={k:getattr(env,k) for k in ['_joint_targets','actions','_prev_actions','episode_length_buf']}
    for name,obj in [('bridge',env.bridge),('brush',env.monitor.wood)]:
        result.update({(name,k):v for k,v in tensors(obj).items()})
    for name,r in env._dense_records.items():
        for k,v in r['buffers'].items():
            if k=='harvest':
                result.update({('tracker',name,key):t for key,t in tensors(v).items()})
            elif isinstance(v,torch.Tensor) and v.ndim and v.shape[0]==env.num_envs:
                result['fruit',name,k]=v
    return result

def objects(env):
    return {'robot':env._robot,'mount':env._mounted_body,**{'apple'+str(k):r['object'] for k,r in env._dense_records.items()}}

def capture(env,ids):
    # Asset poses stored in world coordinates. A snapshot is valid only for its original lane.
    data=env._robot.data
    return dict(lanes=ids.clone(),state={k:v[ids].clone() for k,v in buffers(env).items()},
                roots={k:o.data.root_state_w[ids].clone() for k,o in objects(env).items()},
                q=data.joint_pos[ids].clone(),qd=data.joint_vel[ids].clone(),
                target=data.joint_pos_target[ids].clone())

def combine(parts):
    if isinstance(parts[0],dict):
        return {k:combine([p[k] for p in parts]) for k in parts[0]}
    return torch.cat(parts,dim=0)

def restore(env,ids,snap):
    from harvest_rl.compat import asset_call
    if env._dense_in_interval: raise RuntimeError("Reset during physics")
    if not torch.equal(ids,snap["lanes"]):
        raise ValueError("World-space snapshots cannot change lanes")
    # New episode boundary. Clear previous sensor histories.
    # Structural validation happens once on bank admission.
    env.reset_rows(ids)
    for k,o in objects(env).items():
        state=snap['roots'][k]
        asset_call(o,'write_root_pose_to_sim',root_pose=state[:,:7].clone(),env_ids=ids)
        asset_call(o,'write_root_velocity_to_sim',root_velocity=state[:,7:].clone(),env_ids=ids)
    for method,key,field in [('write_joint_position_to_sim','position','q'),
                             ('write_joint_velocity_to_sim','velocity','qd'),
                             ('set_joint_position_target','target','target')]:
        asset_call(env._robot,method,env_ids=ids,**{key:snap[field]})
    dst=buffers(env)
    for k,v in snap['state'].items():dst[k][ids]=v
    env.scene.write_data_to_sim()
    env.sim.forward()

    if (env.apple_attached[ids].any() or env.apple_external_force[ids].any()
            or not torch.equal(env._joint_targets[ids],snap['state']['_joint_targets'])):
        raise RuntimeError("Invalid detached restart")


def validate(env, snap, count):
    def check(x, ref):
        if isinstance(ref, dict):
            if not isinstance(x,dict) or x.keys()!=ref.keys():
                raise ValueError("Snapshot schema mismatch")
            for k,v in ref.items():
                check(x[k],v)
        elif (not isinstance(x,torch.Tensor) or x.shape!=(count,*ref.shape[1:])
              or x.dtype!=ref.dtype or not torch.isfinite(x).all()):
            raise ValueError("Invalid snapshot tensor")
    data=env._robot.data
    check(snap,dict(lanes=env.bridge.streak,state=buffers(env),roots={k:o.data.root_state_w for k,o in objects(env).items()},
                    q=data.joint_pos,qd=data.joint_vel,target=data.joint_pos_target))
    for name in env._dense_records:
        attached=snap["state"]["fruit",name,"apple_attached"]
        if not (attached==(name!=env.active_target_id)).all():
            raise ValueError("Only the specified apple may be detached")
    if snap["state"]["fruit",env.active_target_id,"apple_external_force"].any():
        raise ValueError("External force at reset")
    for key,value in dict(attached_seen=True,broken=True,streak=1,done=False,goal=6).items():
        if not (snap["state"]["bridge",key]==value).all():
            raise ValueError("Expected natural break")


def identity(row):
    return tuple(str(row[k]) for k in ("tree","fruit","scenario","case_id"))


def panel(pool, reserved):
    from .grasp_curriculum import balanced
    rows=balanced(pool,1000,6)
    if (len({r["tree"] for r in rows})!=3 or len({identity(r)[:2] for r in rows})!=6
            or any(r["scenario"] in reserved for r in rows)):
        raise ValueError("Expected six formation targets on three training trees")
    return rows


def sha256_stream(f):
    # The simulator still uses Python 3.10.
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1024*1024), b""):
        h.update(block)
    return h.hexdigest()


def load_bank(path, digest, rows):
    """rows must come from the verified training-only formation binding."""
    path=Path(path)
    with path.open("rb") as f:
        if sha256_stream(f)!=digest:
            raise ValueError("Detached bank hash mismatch")
        f.seek(0)
        bank=torch.load(f,map_location="cpu",weights_only=True)
    scenes=bank["scenes"]
    if (bank["version"]!=1 or bank["source"]!=SOURCE or bank["worlds"]!=N
            or len(rows)!=6 or set(scenes)!={identity(r) for r in rows}):
        raise ValueError("Detached bank binding mismatch")
    for samples in scenes.values():
        if len(samples)<2 or any(type(i)!=int or not 0<=i<N for i in samples):
            raise ValueError("Need two distinct verified lanes per training target")
        for sample in samples.values():
            if sample["checks"] != [True]*3 or not 1<=sample["step"]<=120:
                raise ValueError("Missing natural and repeated restore evidence")
    return scenes


def schedule(rows, windows):
    """Equal time per tree, rotating fit targets within each tree."""
    from .grasp_curriculum import balanced
    columns = [balanced([r for r in rows if r["tree"]==tree],1000+i,windows)
               for i,tree in enumerate(sorted({r["tree"] for r in rows}))]
    return [list(block) for block in zip(*columns)]


class DetachedStarts:
    """Two fixed world lanes per window. Rotate only at a scene boundary."""
    def __init__(self, env, samples, window):
        if env.num_envs!=N or len(samples)<2:
            raise ValueError("Detached starts require two verified lanes in 32 worlds")
        lanes=sorted(samples)
        self.mask=torch.zeros(N,dtype=torch.bool)
        self.snap={}
        for j in range(2):
            i=lanes[(2*window+j)%len(lanes)]
            self.mask[i]=True
            snap=samples[i]["snapshot"]
            validate(env,snap,1)
            self.snap[i]=map_state(snap,lambda x:x.to(env.device))
        self.retries=torch.zeros(N,dtype=torch.long)

    def install(self, stream):
        if (not stream.detach or stream.rehearsal is None or stream.obs.shape!=(N,121)
                or stream.task.shaped or not stream.prime.all() or hasattr(stream,"starts")):
            raise ValueError("Require a fresh interleaved 121-input V5 training stream")
        # Keep exactly eight rehearsal lanes, even if their usual lane is occupied.
        rehearsal=stream.mask & ~self.mask
        available=(~rehearsal & ~self.mask).nonzero().flatten()
        rehearsal[available[:8-int(rehearsal.sum())]]=True
        stream.mask=rehearsal
        stream.starts=self
        stream.task.assisted=self.mask
        self.reset(stream.env,self.mask)

    def reset(self,env,prime):
        regular=(prime & ~self.mask).nonzero().flatten()
        if len(regular):
            env.reset_rows(regular.to(env.device))
        ids=(prime & self.mask).nonzero().flatten()
        if len(ids):
            restore(env,ids.to(env.device),combine([self.snap[i] for i in ids.tolist()]))
            # Break sample, one unscored recheck, then HOLD actual policy commands.
            env.bridge.goal[ids.to(env.device)]=2+HOLD

    def verify(self,prime,obs,event):
        setup=prime & self.mask
        rejected=setup & ~fresh(obs,event) if setup.any() else setup
        # Losing opposition ends the retention exercise immediately.
        event["failed"]=event["failed"] | (self.mask.to(event["failed"].device) & ~event["retained"])
        self.retries[setup & ~rejected]=0
        self.retries[rejected]+=1
        if (self.retries>=3).any():
            raise RuntimeError("Repeated detached reset rejection")
        return rejected

    def account(self,task,prime,active,event,transport,marks,done,rejected):
        setup=prime & self.mask & ~rejected
        task.seen[setup]=task.broken[setup]=task.transport_valid[setup]=True
        task.transport[setup]=transport[setup]
        live=active & self.mask
        won=marks["controlled"] & live
        marks["controlled"] = marks["controlled"] & ~self.mask
        marks["detached_holds"]=won
        marks["detached_starts"]=setup
        marks["detached_rejections"]=rejected
        marks["detached_controls"]=live
        marks["detached_hold5"]=live & ~event["failed"].cpu() & (task.steps==5)
        marks["detached_losses"]=live & done & ~won
        marks["detached_collisions"]=live & event["collision"].cpu()
