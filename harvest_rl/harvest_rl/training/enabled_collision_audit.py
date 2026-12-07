"""Opt-in raw contact evidence for original-policy404, not an eligibility grant.

Reuses the existing native report buffer/subscriber. No sign assumption, grasp
assistance, collision/material/filter change, extra hold action or simulation.
Native SDK behavior remains unvalidated until the reviewed diagnostic runs.
"""
from dataclasses import asdict
import importlib.util
import json
import math
from pathlib import Path
import sys

_path=Path(__file__).resolve().parents[1]/'mounted_contact_reports.py'
_spec=importlib.util.spec_from_file_location('_enabled_collision_raw_reports',_path)
RAW=importlib.util.module_from_spec(_spec);sys.modules[_spec.name]=RAW;_spec.loader.exec_module(RAW)


def concrete_scene_asset_path(expression,env_paths,env_regex_ns):
    """Resolve only the scene's known namespace, never arbitrary regex bodies."""
    if (not isinstance(expression,str) or not isinstance(env_paths,(list,tuple)) or len(env_paths)!=1):
        raise ValueError('Require one actual scene environment and an asset path')
    env=env_paths[0]
    if (not isinstance(env,str) or not env.startswith('/') or env.endswith('/') or '//' in env
            or any(p in ('.','..') for p in env.split('/')) or not env.rsplit('/',1)[-1].startswith('env_')
            or not env.rsplit('_',1)[-1].isdigit()
            or env_regex_ns!=env.rsplit('/',1)[0]+'/env_.*'):
        raise ValueError('Invalid or ambiguous actual scene namespace')
    for prefix in ('{ENV_REGEX_NS}',env_regex_ns,env):
        if expression.startswith(prefix+'/'):
            suffix=expression[len(prefix):]
            if (any(c in suffix for c in '*?[](){}|+^$\\') or '//' in suffix
                    or any(p in ('.','..') for p in suffix.split('/')) or suffix.endswith('/')):
                raise ValueError('Require literal asset suffix; no arbitrary regex replacement')
            return env+suffix
    raise ValueError('Asset expression is outside the actual single scene namespace')


def classify_window(window, *, robot_actors, hand_actors, positive_actors, fruit_actor,
                    ground_colliders, foot_actors, collider_owners, rigid_actors, physics_dt):
    """Scope to enabled native contacts. Missing identities never mean no contact."""
    if (not window.complete or type(physics_dt) not in (int,float)
            or not math.isfinite(physics_dt) or physics_dt<=0):
        raise ValueError('Require complete native interval and physical dt')
    positive=set();unexpected=[];peaks={}
    for contact in window.contacts:
        pairs=((contact.actor0,contact.collider0),(contact.actor1,contact.collider1))
        for actor,collider in pairs:
            owner=collider_owners.get(collider)
            if owner is None:raise ValueError('Unmapped native collider: '+collider)
            if owner in rigid_actors:
                if actor!=owner:raise ValueError('Native rigid actor/collider ownership mismatch')
            elif not (actor==collider or collider.startswith(actor+'/')):
                raise ValueError('Static actor does not own collider hierarchy')
        impulse=math.sqrt(sum(x*x for x in contact.impulse_w_ns))
        pair=tuple(sorted((contact.actor0,contact.actor1)))
        key=(contact.physics_step,pair)
        peaks[key]=peaks.get(key,0.)+impulse/physics_dt
        actors={contact.actor0,contact.actor1}
        robot=actors & set(robot_actors)
        hand_fruit=fruit_actor in actors and bool(robot & set(hand_actors))
        if hand_fruit and robot & set(positive_actors) and impulse/physics_dt>.05:
            positive.add(contact.physics_step)
        feet_ground=any(actor in foot_actors and other_collider in ground_colliders
                        for (actor,_),(_,other_collider) in (pairs,pairs[::-1]))
        allowed=not robot or hand_fruit or feet_ground
        if not allowed and (peaks[key]>.01 or contact.separation_m < -1e-5):
            unexpected.append(asdict(contact))
    return dict(positive_control_physics_steps=sorted(positive),unexpected=unexpected,
                max_pair_force_upper_bound_n=max(peaks.values(),default=0.))


class EnabledCollisionAudit:
    def __init__(self,path):
        self.path=Path(path);self.stream=self.path.open('x')
        self.source=self.buffer=None;self.sample=0;self.positive=set();self.errors=[]
        self.closed=False;self.in_step=False;self.metadata=None;self.autoreset_suppressed=False
        self.contact_points=0;self.unexpected_points=0

    def attach(self,env):
        from pxr import Usd,UsdPhysics
        from omni.usd import get_context
        stage=get_context().get_stage()
        identity=dict(schema='enabled_collision_identity_map_v1',phase='namespace_resolution',
            configured_robot_path=env.cfg.scene.robot.prim_path,configured_fruit_path=env.cfg.scene.apple.prim_path,
            actual_env_prim_paths=list(env.scene.env_prim_paths),env_regex_ns=env.scene.env_regex_ns)
        identity_path=self.path.with_suffix('.identities.json')
        with identity_path.open('x') as stream:json.dump(identity,stream,indent=2);stream.write('\n')
        robot_root=concrete_scene_asset_path(env.cfg.scene.robot.prim_path,env.scene.env_prim_paths,env.scene.env_regex_ns)
        fruit=concrete_scene_asset_path(env.cfg.scene.apple.prim_path,env.scene.env_prim_paths,env.scene.env_regex_ns)
        identity.update(resolved_robot_root=robot_root,resolved_fruit_actor=fruit,phase='namespace_resolved')
        identity_path.write_text(json.dumps(identity,indent=2)+'\n')
        if not stage.GetPrimAtPath(robot_root).IsValid() or not stage.GetPrimAtPath(fruit).IsValid():
            raise ValueError('Resolved robot/fruit prim absent from the actual stage')
        rigid=set();owners={}
        # Identities only: do not infer an exact collider surface from a BBox.
        for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():
                rigid.add(str(prim.GetPath()))
        for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
            parent=prim
            while parent.IsValid() and str(parent.GetPath()) not in rigid:
                parent=parent.GetParent()
            collider=str(prim.GetPath());owners[collider]=str(parent.GetPath()) if parent.IsValid() else collider
        robot=sorted(p for p in rigid if p.startswith(robot_root+'/'))
        hands={robot_root+'/'+name for name in (*env.cfg.robot.contact_bodies,env.cfg.robot.grasp_palm_body)}
        positive={robot_root+'/'+name for name in (*env.cfg.robot.grasp_thumb_bodies,*env.cfg.robot.grasp_finger_bodies)}
        identity.update(phase='usd_enumerated',rigid_actor_paths=sorted(rigid),
            robot_actor_paths=robot,required_hand_actors=sorted(hands),
            missing_hand_actors=sorted(hands-set(robot)),fruit_rigid_present=fruit in rigid,
            collider_owners=owners)
        identity_path.write_text(json.dumps(identity,indent=2)+'\n')
        if (not robot or fruit not in rigid or not hands.issubset(set(robot))
                or not positive or not positive.issubset(set(robot))):
            raise ValueError('Missing actual robot/fruit/hand rigid identities')
        if env.cfg.scene.robot.spawn.articulation_props.enabled_self_collisions is not False:
            raise ValueError('Preserve original self-collision-disabled physics; no silent scope change')
        self.rules=dict(robot_actors=robot,hand_actors=sorted(hands),positive_actors=sorted(positive),
            fruit_actor=fruit,ground_colliders=sorted(p for p in owners if p.startswith('/World/Ground/')),
            foot_actors=[robot_root+'/left_ankle_roll_link',robot_root+'/right_ankle_roll_link'],
            collider_owners=owners,rigid_actors=sorted(rigid),physics_dt=float(env.physics_dt))
        self.metadata=dict(schema='enabled_collision_audit_v1',rules=self.rules,
            self_collisions_enabled=False,reset_geometry_overlap_measured=False,
            unexpected_force_threshold_n=.01,unexpected_penetration_m=1e-5,
            positive_control_force_threshold_n=.05,positive_control_minimum_substeps=3,
            scope='Reported enabled robot collisions during the measured policy prefix only',
            limitations=['No geometric self-collision certificate','No new-seed/envelope coverage',
                         'Startup/reset callbacks outside measured intervals are not negative-contact proof'])
        self.path.with_suffix('.metadata.json').write_text(json.dumps(self.metadata,indent=2)+'\n')
        self.buffer=RAW.ContactReportBuffer(env.physics_dt,env.cfg.decimation)
        self.source=RAW.NativePhysxReportSource(self.buffer,int(get_context().get_stage_id()),lambda:int(env._sim_step_counter))
        self.source.attach(stage,(*robot,fruit))

    def begin(self,env):
        if self.closed or self.buffer is None:raise RuntimeError('Native audit not attached/open')
        start=int(env._sim_step_counter)
        self.buffer.begin_interval(self.sample+1,start,start*env.physics_dt)
        self.in_step=True

    def capture_interval(self,env):
        """Persist/classify native evidence; caller must explicitly handle collisions.

        Capture/identity errors still raise. Evaluators use finish(), which retains
        their stop-on-first-contact behavior; training terminates that episode.
        """
        end=int(env._sim_step_counter)
        window=self.buffer.finish_interval(end,end*env.physics_dt)
        try:
            classified=classify_window(window,**self.rules)
        except BaseException as exc:
            self.stream.write(json.dumps(dict(window=asdict(window),classification_error=type(exc).__name__+': '+str(exc)),allow_nan=False)+'\n')
            self.stream.flush();self.sample+=1;self.in_step=False;self.contact_points+=len(window.contacts)
            raise
        self.stream.write(json.dumps(dict(window=asdict(window),classification=classified),allow_nan=False)+'\n');self.stream.flush()
        self.sample+=1;self.in_step=False;self.positive.update(classified['positive_control_physics_steps'])
        self.contact_points+=len(window.contacts);self.unexpected_points+=len(classified['unexpected'])
        return classified

    def finish(self,env):
        classified=self.capture_interval(env)
        if classified['unexpected']:
            raise RuntimeError('Unexpected enabled robot contact; stop before another action')

    def fail(self,exc):
        self.errors.append(type(exc).__name__+': '+str(exc))

    def summary(self):
        errors=[*self.errors,*(self.buffer.errors if self.buffer is not None else [])]
        return dict(schema='enabled_collision_audit_summary_v1',samples=self.sample,
            positive_control_substeps=len(self.positive),errors=errors,
            measurement_gate_passed=bool(self.sample and len(self.positive)>=3 and not errors),
            reported_contact_points=self.contact_points,unexpected_contact_points=self.unexpected_points,
            measured_native_physics_steps=self.sample*self.buffer.decimation if self.buffer else 0,
            terminal_autoreset_suppressed=self.autoreset_suppressed,
            ignored_startup_callbacks=self.source.ignored_outside_windows if self.source else 0,
            reset_collision_free=None,approach_collision_free=None,fixed_base_stable=None,
            self_collision_certificate=False,collection_envelope_certificate=False,
            authorizes_training=False)

    def close(self):
        if self.closed:return
        self.closed=True
        if self.source is not None:self.source.close()
        self.path.with_suffix('.summary.json').write_text(json.dumps(self.summary(),indent=2)+'\n')
        self.stream.close()


def audited_environment(base,path):
    """Only wrap the reviewed evaluator; preserve its policy and task criteria."""
    class ContactAuditedEnvironment(base):
        def __init__(self,*args,**kwargs):
            self.enabled_contact_audit=EnabledCollisionAudit(path);self._audit_started=False
            try:super().__init__(*args,**kwargs)
            except BaseException as exc:
                self.enabled_contact_audit.fail(exc);self.enabled_contact_audit.close();raise

        def _setup_scene(self):
            super()._setup_scene();self.enabled_contact_audit.attach(self)

        def reset(self,*args,**kwargs):
            if self._audit_started:raise RuntimeError('No explicit world reset after audit actions')
            return super().reset(*args,**kwargs)

        def _reset_idx(self,env_ids):
            if self._audit_started:
                if (self.enabled_contact_audit.in_step and len(self.completed)==1
                        and (self.last_terminated or self.last_timed_out)):
                    self.enabled_contact_audit.autoreset_suppressed=True
                    return  # Preserve the actual terminal state; no fruit respawn.
                raise RuntimeError('Unexpected audit reset; stop')
            return super()._reset_idx(env_ids)

        def step(self,actions):
            try:
                if self._audit_started and self.completed:
                    raise RuntimeError('One audit episode complete; no further actions')
                self._audit_started=True
                self.enabled_contact_audit.begin(self);result=super().step(actions)
                self.enabled_contact_audit.finish(self);return result
            except BaseException as exc:
                self.enabled_contact_audit.fail(exc);raise

        def close(self):
            self.enabled_contact_audit.close();return super().close()
    return ContactAuditedEnvironment
