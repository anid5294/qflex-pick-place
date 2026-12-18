import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from test_actor_warm_start import synthetic, BASE, torch
from test_hierarchical_ppo import HandoffWorld
import warm_extraction as warm
from types import SimpleNamespace
from harvest_rl.training.tensor_bridge import Bridge


class LateWorld(HandoffWorld):
    """Timing fixture only. Commands have no effect on the simulated events."""
    num_envs=8
    _stem_anchor=_stem_axis=basket_pos=torch.zeros(8,3)
    stem_break_force=torch.ones(8)
    fingers=SimpleNamespace(read=lambda env,x:torch.cat((x,torch.zeros(8,14)),1))

    def __init__(self):
        self.bridge=Bridge(8,'cpu')
        self.age=torch.full((8,),-1)
        self.attached=torch.ones(8,dtype=torch.bool)

    def reset_rows(self,ids):
        super().reset_rows(ids)
        self.age[ids]=-1

    def get_state(self):
        z=self.basket_pos
        return dict(apple_pos=z,body_pos=z[:,None],apple_lin_vel=z,body_lin_vel=z[:,None],
                    stem_tension=self.attached.float()*.5,grasp_contact=self.grip(),
                    apple_attached=self.attached,finger_contact_force=torch.ones(8,7),
                    ctrl_joint_target=torch.zeros(8,14),ctrl_joint_pos=torch.zeros(8,14))

    def grip(self):
        return (self.age>=130)&((self.age<210)|(self.age>=223))

    def advance_commands(self,cmd):
        self.age+=1
        self.attached=self.age<257
        grip=self.grip()
        no=torch.zeros_like(grip)
        e=self.bridge.advance(self.attached,grip,no,no)
        e.update(attached=self.attached,grasp=grip,collision=no,invalid=no,
                 collateral=no,native=no,limits=no,brush=no)
        x=torch.zeros(8,86)
        x[:,57]=1
        x[:,64]=self.attached
        x[grip,65:72]=.1
        return x,e


def pair_data():
    d=synthetic()
    targets=warm.panel()[0]
    for i,(r,e) in enumerate(zip([targets[0],targets[2]],d.meta['episodes'])):
        e.update(case_id=r['case_id'],tree=r['tree'],target_id=r['fruit'],scenario_id=r['scenario'],
                 trace_sha256=str(i),termination='placement_success',success=True)
        d.terminal[d.episode==i]=d.step[d.episode==i]==e['controls']
    d.milestones[:]=True
    return d.validate()


class TestWarm(unittest.TestCase):
    def test_reject_legacy_mean_and_mismatched_budget(self):
        settings = dict(warm.SPEC['fit'], seed=warm.SPEC['seed'])
        meta = dict(settings=settings, selection=dict(rule=settings.pop('eligibility')),
                    fit=dict(reference='mean'))
        with self.assertRaisesRegex(ValueError, 'calibrated'):
            warm.check_fit_settings(meta, 'qflex')
        meta['fit'].update(reference_calibration='selected_rows',
                           log_std_target='frozen_calibrated_reference')
        warm.check_fit_settings(meta, 'qflex')
        settings['steps'] += 1
        with self.assertRaisesRegex(ValueError, 'settings'):
            warm.check_fit_settings(meta, 'qflex')

    def test_admission(self):
        with self.assertRaises(ValueError):
            warm.validate(synthetic(BASE))
        d=pair_data()
        warm.validate(d)
        d.meta['episodes'][1].update(success=False,termination='incomplete')
        with self.assertRaises(ValueError):
            warm.validate(d)
        d=pair_data()
        d.meta['episodes'][0]['scenario_id']=warm.panel()[1][0]
        with self.assertRaises(ValueError):
            warm.validate(d)

    def test_pair(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as root, patch.dict(warm.SPEC,
                fit=dict(warm.SPEC['fit'],steps=3,batch_size=32),
                qflex=dict(warm.SPEC['qflex'],learning_starts=64,update_to_data=.01)):
            folder=Path(root)/'pair'
            data=Path(root)/'demo.npz'
            pair_data().save(data)
            warm.fit(data,folder)
            records=[]
            for method in warm.METHODS:
                up,down,record=warm.actors(folder,method)
                records.append(record)
                eval_stats=warm.window(HandoffWorld(),method,up,down,True)
                self.assertEqual(eval_stats['controlled'],16)
                stats=warm.window(LateWorld(),method,up,down,False)
                self.assertEqual(stats['extraction_controls'],8*(262-130))
                self.assertEqual(stats['recoveries'],8)
                self.assertEqual(stats['recovered_successes'],8)
                self.assertEqual(stats['primes'],16)
                if method=='ppo':
                    self.assertEqual(down.batch_sizes,[1056])
                    reward=stats['extraction_reward']
                else:
                    self.assertAlmostEqual(stats['extraction_reward'],reward,places=4)
                    self.assertEqual(len(down.learner.replay),1056)
                self.assertEqual(stats['extraction_controls'],stats['transitions'])
                self.assertGreater(stats["updates"],0)
                self.assertEqual(sum(stats[k] for k in ('acquisition_controls','extraction_controls','primes','idle')),2560)
                self.assertEqual(stats['controlled'],8)
                down.save(Path(root)/warm.METHODS[method])
            self.assertEqual(records[0]['selection'],records[1]['selection'])
            (folder/'qflex.pkl.fit.json').write_text('{}')
            with self.assertRaises(ValueError):
                warm.actors(folder,'ppo')
