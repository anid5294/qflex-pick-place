"""Numerical boundary regressions; no simulator imports or task-success claims."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'harvest_rl'))
from harvest_rl.training.acquisition_qflex import AcquisitionQflex


class QflexBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=AcquisitionQflex(obs_dim=72,hidden_sizes=(8,8),flow_steps=2,gradient_steps=1,capacity=4)

    def test_action_shape_bounds_and_repeatability(self):
        obs=np.zeros((1,72),np.float32)
        a=self.model.act(obs,deterministic=True)
        np.testing.assert_array_equal(a,self.model.act(obs,deterministic=True))
        self.assertEqual(a.shape,(1,14));self.assertTrue((np.abs(a)<=1).all())

    def test_invalid_inputs_fail_closed(self):
        for obs in (np.zeros((2,72)),np.zeros((1,82)),np.full((1,72),np.nan)):
            with self.assertRaises(ValueError):self.model.act(obs)
        with self.assertRaises(ValueError):
            self.model.record(np.zeros((1,72)),np.full((1,14),1.1),0.,np.zeros((1,72)))

    def test_terminal_masks_and_replay_copy(self):
        obs=np.zeros((1,72),np.float32);command=np.zeros((1,14),np.float32)
        self.model.record(obs,command,1.,obs,truncated=True)
        self.assertEqual(self.model.replay[-1][3],0.)
        obs.fill(1);command.fill(1)
        self.assertTrue((self.model.replay[-1][0]==0).all())
        self.assertTrue((self.model.replay[-1][1]==0).all())
        self.model.record(obs,command,1.,obs,terminated=True,truncated=True)
        self.assertEqual(self.model.replay[-1][3],1.)

    def test_checkpoint_contract_rejects_mismatch(self):
        import pickle
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'checkpoint.pkl';self.model.save(p)
            loaded=AcquisitionQflex.load(p)
            self.assertEqual(loaded.observation_contract,self.model.observation_contract)
            with p.open('rb') as f:payload=pickle.load(f)
            payload['observation_contract']['normalization']='wrong'
            with p.open('wb') as f:pickle.dump(payload,f)
            with self.assertRaises(ValueError):AcquisitionQflex.load(p)

if __name__=='__main__':unittest.main()
