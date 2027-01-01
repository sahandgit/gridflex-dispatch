import itertools
import unittest
import numpy as np
from gridflex import Battery, solve, evaluate, greedy

class DispatchTests(unittest.TestCase):
    def test_selective_agrees_with_full(self):
        for p in ([1,100],[10,10],[100,1],[-100,-100],[-100,100,40],[0,0,0]):
            with self.subTest(p=p):
                b=Battery(); a=solve(p,b,mode="full"); s=solve(p,b)
                self.assertAlmostEqual(s.profit,a.profit,places=6)
                self.assertLess(np.minimum(s.charge,s.discharge).max(),1e-7)

    def test_independent_discrete_exhaustion(self):
        p=[0,20,80,-40,90]; b=Battery(capacity=2,power=1,eta_c=1,eta_d=1,wear=2)
        vals=[]
        for actions in itertools.product((-1,0,1),repeat=len(p)):
            states=1+np.cumsum(actions)
            if states[-1]==1 and states.min()>=0 and states.max()<=2:
                vals.append(sum(-a*z-2*abs(a) for a,z in zip(actions,p)))
        self.assertAlmostEqual(solve(p,b,initial=1).profit,max(vals))

    def test_negative_price_lp_is_unphysical(self):
        b=Battery(capacity=1,power=1,eta_c=.8,eta_d=.8,wear=0)
        lp=solve([-100],b,initial=1,mode="lp"); s=solve([-100],b,initial=1)
        self.assertGreater(lp.profit,0)
        self.assertAlmostEqual(s.profit,0)
        self.assertGreater(lp.charge[0],0); self.assertGreater(lp.discharge[0],0)

    def test_two_step_analytic(self):
        b=Battery(capacity=4,power=1,eta_c=.8,eta_d=.9,wear=2)
        s=solve([0,100],b,initial=0)
        self.assertAlmostEqual(s.charge[0],1)
        self.assertAlmostEqual(s.discharge[1],.72)
        self.assertAlmostEqual(s.profit,72-2*1.72)

    def test_dt_and_terminal(self):
        b=Battery(capacity=4,power=2,eta_c=1,eta_d=1,wear=0,dt=.5)
        s=solve([0,100],b,initial=0,terminal=0)
        self.assertAlmostEqual(s.profit,100)
        self.assertAlmostEqual(s.soc[-1],0)

    def test_infeasible_terminal(self):
        with self.assertRaises(RuntimeError): solve([5],Battery(),initial=0,terminal=4)

    def test_replay_rejects_overlap(self):
        with self.assertRaises(ValueError): evaluate([20],Battery(),[.1],[.1],2)

    def test_greedy_feasible(self):
        p=[-50,-50,200,100,200,-100]; b=Battery(); s=greedy(p,b)
        self.assertAlmostEqual(s.soc[-1],2)
        self.assertGreaterEqual(solve(p,b).profit,s.profit-1e-7)

    def test_invalid_prices(self):
        for p in ([],[float("nan")],[[1,2]]):
            with self.subTest(p=p):
                with self.assertRaises(ValueError): solve(p)

    def test_positive_prices_no_binaries(self):
        self.assertEqual(solve([10,100,20]).binaries,0)

    def test_invalid_battery(self):
        with self.assertRaises(ValueError): Battery(eta_d=0)

    def test_randomized_replay(self):
        rng=np.random.default_rng(123)
        for i in range(12):
            b=Battery(eta_c=rng.uniform(.7,1),eta_d=rng.uniform(.7,1),wear=rng.uniform(0,8))
            p=rng.uniform(-150,150,12); s=solve(p,b); full=solve(p,b,mode="full")
            self.assertAlmostEqual(s.profit,full.profit,places=6)
            self.assertLess(np.min(s.soc),b.capacity)
            self.assertAlmostEqual(s.soc[-1],2)
