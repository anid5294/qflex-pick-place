import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"),str(ROOT/"harvest_rl")]
from train_qflex_full_task import frozen_ppo_config
from harvest_rl.training import detached_curriculum as dc, vector_ppo, vector_qflex
from harvest_rl.training.full_task_ppo import FullTaskPPO
from harvest_rl.training.tensor_bridge import Bridge


class World:
    num_envs = 32
    device = "cpu"
    cfg = NS(fruit=NS(stem_length=.03),policy_frame_yaw_deg=0.)
    _stem_anchor = _stem_axis = basket_pos = torch.zeros(32,3)
    stem_break_force = torch.ones(32)
    fingers = NS(read=lambda env,x:torch.cat((x,torch.zeros(32,14)),1))

    def __init__(self):
        self.bridge = Bridge(32,"cpu")
        self.tick = 0
        self.attached = torch.ones(32,dtype=torch.bool)
        self.commands = []

    def reset_rows(self,ids):
        self.bridge.reset(ids)
        self.attached[ids] = True

    def restore(self,ids,snap):
        self.reset_rows(ids)
        self.attached[ids] = False
        self.bridge.attached_seen[ids] = self.bridge.broken[ids] = True
        self.bridge.streak[ids] = 1

    def get_state(self):
        return dict(apple_pos=self.basket_pos,body_pos=torch.zeros(32,1,3),
            apple_lin_vel=self.basket_pos,body_lin_vel=torch.zeros(32,1,3),
            stem_tension=torch.zeros(32),grasp_contact=~self.attached,
            apple_attached=self.attached,finger_contact_force=torch.ones(32,7),
            ctrl_joint_target=torch.zeros(32,14),ctrl_joint_pos=torch.zeros(32,14))

    def _grasp_point(self):
        return self.basket_pos

    def advance_commands(self,cmd):
        self.tick += 1
        self.commands.append(cmd.clone())
        grip = ~self.attached
        if self.tick==4:
            grip[3] = False
        no = torch.zeros_like(grip)
        event = self.bridge.advance(self.attached,grip,no,no)
        event.update(attached=self.attached,grasp=grip,collision=no,invalid=no,
                     collateral=no,native=no,limits=no,brush=no)
        x = torch.zeros(32,86)
        x[:,57] = 1
        x[:,64] = self.attached
        x[grip,65:72] = .1
        if self.tick==1:
            x[3,65:68] = 0  # stale tracker with missing live thumb
        return x,event


class Tests(unittest.TestCase):
    def test_same_world_roundtrip(self):
        env = World()
        env._dense_in_interval = False
        env._save_dense_view = lambda:None
        env.scene = NS(write_data_to_sim=lambda:None)
        env.sim = NS(forward=lambda:None)
        env.monitor = NS(wood=NS(brush=torch.zeros(32,dtype=torch.bool)))
        env._joint_targets = torch.ones(32,14)
        env.actions = env._prev_actions = torch.zeros(32,14)
        env.episode_length_buf = torch.arange(32)
        env.apple_external_force = torch.zeros(32,3)
        env.active_target_id = "28"
        env.apple_attached = env.attached
        def asset():
            return NS(data=NS(root_state_w=torch.randn(32,13),joint_pos=torch.randn(32,14),
                        joint_vel=torch.randn(32,14),joint_pos_target=torch.randn(32,14)))
        env._robot,env._mounted_body = asset(),asset()
        env._dense_records = {"28":dict(object=asset(),buffers=dict(apple_attached=env.attached,
            apple_external_force=env.apple_external_force,harvest=NS(history=torch.arange(32))))}
        ids = torch.tensor([3,4])
        env.restore(ids,None)
        snap = dc.capture(env,ids)
        dc.validate(env,snap,2)
        env._robot.data.joint_pos.zero_()
        env._joint_targets.zero_()
        env.reset_rows(ids)
        def write(obj,method,env_ids,**kw):
            data = obj.data
            fields = dict(root_pose=data.root_state_w[:,:7],root_velocity=data.root_state_w[:,7:],
                          position=data.joint_pos,velocity=data.joint_vel,target=data.joint_pos_target)
            for k,v in kw.items():
                fields[k][env_ids]=v
        with patch("harvest_rl.compat.asset_call",write):
            with self.assertRaises(ValueError):
                dc.restore(env,ids.flip(0),snap)
            dc.restore(env,ids,snap)
        self.assertTrue(torch.equal(env._robot.data.joint_pos[ids],snap["q"]))
        self.assertTrue(env.attached[0])
        self.assertFalse(env._joint_targets[0].any())
        snap["state"]["bridge","streak"][0]=2
        with self.assertRaises(ValueError):
            dc.validate(env,snap,2)

    def test_binding(self):
        rows = [dict(tree=str(i%3),fruit=i,case_id=str(i),scenario=str(i)) for i in range(6)]
        with self.assertRaises(ValueError):
            dc.panel(rows,["4"])
        rows = dc.panel(rows,[])
        self.assertEqual(len(dc.schedule(rows,2)),2)
        samples = {i:dict(checks=[True]*3,step=3,snapshot={}) for i in [0,3]}
        scenes = {dc.identity(r):dict(samples) for r in rows}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"bank.pt"
            def load():
                torch.save(dict(version=1,source=dc.SOURCE,worlds=32,scenes=scenes),path)
                return dc.load_bank(path,hashlib.sha256(path.read_bytes()).hexdigest(),rows)
            self.assertEqual(len(load()),6)
            with self.assertRaises(ValueError):
                dc.load_bank(path,"bad",rows)
            samples[0]["checks"][2] = False
            with self.assertRaises(ValueError):
                load()
            samples[0]["checks"][2] = True
            del scenes[dc.identity(rows[0])][3]
            with self.assertRaises(ValueError):
                load()

    def run_stream(self,kind):
        env = World()
        if kind=="ppo":
            learner = FullTaskPPO(**dict(frozen_ppo_config(0),obs_dim=121))
            stream = vector_ppo.ContinuousRollout(env,learner,8,detach=True,interleave=True)
            def block():
                result = vector_ppo.collect(env,learner,detach=True,stream=stream)
                self.assertEqual(int(stream.storage.counts.sum()),result["controls"])
                stream.storage.clear()
                return result
        else:
            replay = []
            learner = NS(config=dict(obs_dim=121,contract_name=vector_qflex.CONTRACTS[121],gamma=.999),
                         updates=0,replay=replay,record=lambda *a,**kw:replay.append((a,kw)))
            trainer = NS(learner=learner,transitions=0,remaining=None,random_rows=lambda n:0,
                         policy=lambda *a,**kw:np.ones((32,14),dtype=np.float32),catch_up=lambda:[])
            stream = vector_qflex.Stream(env,trainer,detach=True,interleave=True)
            def block():
                return vector_qflex.collect(env,learner,trainer=trainer,stream=stream,ticks=8,detach=True)
        with patch.object(dc,"validate"),patch.object(dc,"restore",World.restore):
            starts = dc.DetachedStarts(env,{i:dict(snapshot={}) for i in (3,4)},0)
            starts.install(stream)
            self.assertEqual(int(stream.mask.sum()),8)
            self.assertFalse((stream.mask & starts.mask).any())
            first,second = block(),block()
        self.assertEqual(first["detached_rejections"],1)
        self.assertEqual(first["detached_losses"],1)
        self.assertEqual(second["detached_holds"],1)
        self.assertEqual(first["controlled"]+second["controlled"],0)
        self.assertEqual(first["breaks"]+second["breaks"],0)
        self.assertEqual(first["detached_hold5"]+second["detached_hold5"],2)
        self.assertFalse(env.commands[1][3].any())
        self.assertEqual(first["controls"]+second["controls"],32*15-2)
        if kind=="qflex":
            self.assertEqual(len(replay),32*15-2)
            self.assertEqual(sum(kw["terminated"] for a,kw in replay),2)
            self.assertTrue(all(a[1].any() for a,kw in replay))

    def test_ppo(self):
        self.run_stream("ppo")

    def test_qflex(self):
        self.run_stream("qflex")


class BuilderBudgetTests(unittest.TestCase):
    def test_fail_fast_and_success(self):
        import json
        from unittest.mock import MagicMock
        import build_detached_bank as builder

        rows = [dict(tree=str(i%3),fruit=f,scenario=str(i),case_id=str(i))
                for i,f in enumerate(("28","39","29","3","15","30"))]
        source = b"frozen"
        for lanes,expected,ready in [([2],3,False),([2,4],6,True)]:
            calls = []
            def measure(*args,collector):
                calls.append(args[0])
                samples = {k:dict(checks=[True]*3,step=1,snapshot={}) for k in lanes}
                return samples,{}
            with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,
                    {"isaaclab":MagicMock(),"isaaclab.app":MagicMock()}), \
                    patch.object(builder.driver,"setup",return_value=(rows,lambda r:(r["fruit"],))), \
                    patch.object(builder.driver,"overlay"), patch.object(builder.base,"measure",measure), \
                    patch.object(builder.base,"check_space"), patch.object(FullTaskPPO,"load"), \
                    patch.object(dc,"SOURCE",hashlib.sha256(source).hexdigest()), \
                    patch.object(torch,"set_num_threads"):
                out = Path(tmp)
                checkpoint = out/"policy.pt"
                checkpoint.write_bytes(source)
                builder.build({},checkpoint,out)
                result = json.loads((out/"RESULT.json").read_text())
                self.assertEqual(result["ready"],ready)
                self.assertEqual(len(calls),expected)
                self.assertEqual(calls[0],"15")
                if not ready:
                    self.assertEqual(calls,["15"]*3)
                    self.assertEqual(result["stop"],"insufficient_coverage")
