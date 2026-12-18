import unittest
import torch
from harvest_rl.training.extraction_reward import VERSION, LoadingCredit, GAMMA, configure


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.c = LoadingCredit(2)
        self.y = torch.ones(2, dtype=torch.bool)
        self.n = ~self.y
        self.c.begin(self.y, torch.tensor([0., .6]))

    def tick(self, load=.9, grip=True, attached=True, unsafe=False, end=False, won=False):
        flag = lambda v: self.y if v else self.n
        return self.c.advance(self.y, torch.full((2,),load), flag(attached),
                              flag(grip), flag(unsafe), flag(end), flag(end and not unsafe and not won), flag(won))

    def test_sustained_and_timeout(self):
        self.assertFalse(self.tick()[1].any())
        self.assertFalse(self.tick(.1)[1].any())
        self.tick()
        self.assertTrue(torch.allclose(self.tick()[1], torch.tensor([.75,.75*.30/.70])))
        self.tick(.55)
        _,bonus,refund,_,_=self.tick(.55,end=True)
        self.assertFalse(bonus.any())
        self.assertAlmostEqual(float(refund[0])*GAMMA**2,.375,6)
        self.assertAlmostEqual(float(self.c.balance[1]),0)
        self.c.begin(torch.tensor([True,False]),torch.zeros(2))
        self.assertFalse(self.tick()[1].any())

    def test_flicker_reversal_and_no_farming(self):
        self.tick()
        self.tick()
        for _ in range(5):
            self.assertFalse(self.tick(grip=False)[3].any())
        self.tick()
        self.assertFalse(self.tick()[1].any())
        for _ in range(5):
            self.tick(grip=False)
        _,_,refund,loss,_=self.tick(grip=False)
        self.assertTrue(loss.all())
        self.assertAlmostEqual(float(refund[0])*GAMMA**13,.75,6)
        self.assertFalse(self.tick(grip=False)[0].any())
        self.tick()
        self.assertFalse(self.tick()[1].any())

    def test_outcomes(self):
        self.tick()
        self.tick()
        self.assertAlmostEqual(float(self.tick(unsafe=True,end=True)[2][0])*GAMMA,.75,6)
        self.setUp()
        self.assertTrue(self.tick(attached=False,grip=False)[3].all())
        self.setUp()
        self.assertTrue((self.tick(attached=False,end=True,won=True)[0]==1.5).all())
        with self.assertRaises(ValueError):
            configure(self.c,VERSION,False,.999)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        from harvest_rl.training.extraction_reward import RecoveryCredit
        self.c = RecoveryCredit(1)
        self.y = torch.ones(1,dtype=torch.bool)
        self.c.begin(self.y,torch.zeros(1))
        self.total = 0.
        self.age = 0

    def tick(self, load=.9, grip=True, collision=False, end=False, detached=False,
             clean=False, retained=False, won=False):
        flags=[not detached,grip,collision,collision,end,won,clean,retained]
        r=self.c.score(self.y,torch.tensor([float(load)]),*(torch.tensor([v]) for v in flags),
                       torch.tensor([.05 if retained else 0.]))
        self.total+=GAMMA**self.age*float(r)
        self.age+=1

    def test_cycles_do_not_pay(self):
        for _ in range(10):
            for _ in range(6):self.tick(grip=False)
            self.tick()
            self.assertTrue(self.c.debt.item())
            self.tick()
            self.assertFalse(self.c.debt.item())
        self.tick(load=0,end=True)
        self.assertAlmostEqual(self.total,GAMMA**80-1,5)
        stats={}
        self.c.flush(stats)
        self.assertEqual(stats['loss_events'],1)
        self.assertEqual(stats['recoveries'],10)

    def test_credit_survives_truncation_and_recovery(self):
        for _ in range(16):self.tick(grip=False)
        self.c.flush({})
        self.tick()
        self.tick(end=True)
        self.assertAlmostEqual(self.total,GAMMA**17*1.75-1,5)
        self.c.begin(self.y,torch.tensor([.9]))
        self.tick()
        self.tick(end=True)
        self.assertEqual(float(self.c.potential),1.)
        self.assertFalse(bool(self.c.penalized))

    def test_failed_retention_cannot_cash_out(self):
        self.tick()
        self.tick()
        self.tick(detached=True,clean=True)
        self.tick(detached=True,retained=True)
        self.tick(detached=True,grip=False)
        self.tick(detached=True)
        self.tick(detached=True,collision=True)
        self.assertAlmostEqual(self.total,-1-GAMMA**6,5)

    def test_success_with_and_without_loss(self):
        for gap in (0,5,6,16):
            self.setUp()
            for _ in range(gap):self.tick(grip=False)
            self.tick()
            self.tick(detached=True,clean=True)
            for i in range(5):self.tick(detached=True,retained=True,won=i==4)
            self.assertAlmostEqual(self.total,14.75*GAMMA**(gap+6)-1,5)

    def test_shortcut_and_spike(self):
        self.tick(load=0)
        self.tick(end=True)
        self.assertAlmostEqual(self.total,GAMMA-1,5)
        self.setUp()
        self.tick()
        self.tick(grip=False,end=True)
        self.assertAlmostEqual(self.total,-1,5)
