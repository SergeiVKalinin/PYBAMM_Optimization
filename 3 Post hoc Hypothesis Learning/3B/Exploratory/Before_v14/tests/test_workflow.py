"""CPU integration and interruption tests. No network access or Julia required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
from temporal import ROTATIONS, torch_setup, PARAMS, Bank
from training import Fold
from experiment import (settings,rotations_for,prepare,evolve,generation_rows,read,save,
                        pretrain,finalists,freeze,stability,log_summary)
from finish import evaluate
from genetics import library


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch_setup()
        n=180
        torch.manual_seed(117)
        v=3.8+torch.rand(n,32)
        j=torch.rand(n,32)*2-.3
        h=torch.rand(n,1)+.05
        d=pd.DataFrame(dict(seed=np.repeat([42,12345,67890],60),id=[str(i) for i in range(n)],
                       group=np.arange(n),D=(h[:,0]*j.relu().mean(1)*100).numpy(),
                       window=np.arange(n)%3==0))
        cls.data=Fold(d,(v,j,h),ROTATIONS[0],'cpu')
    def test_budgets(self):
        for mode,n in [('light',672),('medium',1280),('full',19200),('heavy',96000)]:
            for strength in ('light','heavy'):
                c=settings(mode,strength)
                self.assertEqual(len(rotations_for(mode))*c['pop']*c['restarts']*c['generations'],n)
                self.assertAlmostEqual(sum(c['probabilities'].values()),1.)
    def test_bank(self):
        b=Bank(library(128,117))
        z=b(self.data.x)
        self.assertTrue(torch.isfinite(z).all())
        z.sum().backward()
        self.assertTrue(torch.isfinite(b.raw.grad).all())
        self.assertEqual(set(b.kinds),set(PARAMS))
    def test_resume(self):
        c=settings('light','heavy')
        c.update(initial=1,epochs=1,generations=3,restarts=1,pop=8,kmax=4,batch=12,
                 steps=4,warmup=2,refit_warmup=2)
        d=self.data
        with TemporaryDirectory() as tmp:
            root=prepare(tmp,c)
            with self.assertRaises(ValueError):
                prepare(tmp,{**c,'seed':2})
            lib=pretrain(d,c,root)
            folder=evolve(d,c,root,0,lib)
            original=read(folder/'generation_002.json')
            # Simulate an interruption halfway through the last generation.
            save(folder/'pending.json',dict(generation=2,births=original['births'][:4]))
            (folder/'generation_002.json').unlink()
            evolve(d,c,root,0,lib)
            restored=read(folder/'generation_002.json')
            for a,b in zip(original['births'],restored['births']):
                for key in ('op','parents','rmse','genes','origin','survived'):
                    self.assertEqual(a[key],b[key])
            rows=list(generation_rows(folder))
            self.assertEqual(len(log_summary(rows,folder)),24)
            front=finalists(d,c,root)
            self.assertEqual(front.selected.sum(),1)
            freeze(d,root,front)
            self.assertEqual(len(stability(root,front)),1)
            self.assertFalse(evaluate(root,False).empty)
            held=pd.read_csv(root/'heldout.csv')
            self.assertEqual(set(held.seed),{67890})
            self.assertEqual(len(held),60)


if __name__=='__main__':
    unittest.main()
