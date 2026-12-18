"""No simulator needed for the development tensor checks."""
from pathlib import Path
import ast,sys,unittest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'harvest_rl'))
from harvest_rl.training.tensor_bridge import Bridge, geometry, residual_forces, arm_command
from harvest_rl.geometry_features import build_geometry_features


class TensorTests(unittest.TestCase):
    def test_isolated_reset_and_hold(self):
        b=Bridge(2,'cpu')
        tick=lambda a,g,c:b.advance(*(torch.tensor(x,dtype=torch.bool) for x in (a,g,c,[0,0])))
        self.assertEqual(tick([1,1],[1,1],[0,1])['acquired'].tolist(),[True,False])
        self.assertTrue(tick([0,1],[1,1],[0,0])['verified_break'][0])
        b.reset([1])
        self.assertEqual(b.streak.tolist(),[1,0])
        self.assertFalse(b.done.any())
        for j in range(5):
            r=tick([0,0],[1,1],[0,0])
            self.assertEqual(r['controlled'].tolist(),[j==4,False])
        self.assertTrue(b.done.all())

    def test_no_regrasp_credit(self):
        b=Bridge(2,'cpu')
        t=torch.ones(2,dtype=torch.bool)
        b.advance(t,t,~t,~t)
        b.advance(~t,t,~t,~t)
        b.advance(~t,~t,~t,~t)
        for _ in range(7):
            self.assertFalse(b.advance(~t,t,~t,~t)['controlled'].any())

    def test_residual(self):
        net=torch.tensor([[[1.,0,0],[0,1.,0]],[[1.,0,1.],[0,0,0]]])
        pair=net.clone()
        pair[1,0,2]=0
        self.assertEqual(residual_forces(net,pair,torch.tensor([True,False])).tolist(),[[0.,1.],[1.,0.]])

    def test_geometry(self):
        torch.manual_seed(1)
        p=torch.rand(2,3,3)
        q=torch.nn.functional.normalize(torch.rand(2,3,4),dim=-1)
        centers=torch.rand(3,3)/50
        radii=torch.rand(3)/8
        branches=torch.rand(5,7)
        b=[dict(start=r[:3],end=r[3:6],radius_start=r[6],radius_end=r[6]) for r in branches.tolist()]
        want=[build_geometry_features(link_positions_world=x.tolist(),link_quaternions_xyzw_world=y.tolist(),
            collision_bound_centers_local=centers.tolist(),collision_bound_radii=radii.tolist(),
            branches_world=b,parent_branch_index=2,policy_yaw_degrees=35) for x,y in zip(p,q)]
        torch.testing.assert_close(geometry(p,q,centers,radii,branches,2,35),torch.tensor(want),atol=2e-6,rtol=0)

    def test_governor(self):
        source=ast.parse((ROOT/'harvest_rl/harvest_rl/hybrid_policy.py').read_text())
        fn=next(x for x in source.body if getattr(x,'name','')=='_learned_arm_rate')
        ns={}
        exec(compile(ast.Module([fn],type_ignores=[]),'rate','exec'),ns)
        d=torch.linspace(.1,.4,10)
        load=torch.linspace(0,1,10)
        grasp=torch.arange(10)%3==0
        first=torch.arange(10)==0
        raw=torch.ones((10,14))
        expected=raw.clone()
        for i in range(10):
            scale=ns['_learned_arm_rate'](float(d[i]),float(load[i]),bool(grasp[i]))
            expected[i,:7]*=min(scale,.35) if first[i] else scale
        torch.testing.assert_close(arm_command(raw,d,load,grasp,first),expected)
