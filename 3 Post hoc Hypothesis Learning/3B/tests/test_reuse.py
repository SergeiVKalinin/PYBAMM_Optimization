"""Exercise the old Full to Medium import without expensive gradient updates."""
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import random
import torch

import experiment as ex
from genetics import library, propose, complexity, survive
from temporal import Bank, Readout, export_net
from reuse import ORIGINAL, reuse_full


class FullReuse(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base=Path(tmp.name)
        self.cfg=ex.settings('medium')
        self.root=ex.prepare(base/'medium_light_771_x',self.cfg)
        self.source=ex.prepare(base/'full_light_771_x',dict(ex.settings('full'),revision=ORIGINAL))
        self.src=self.source/'fold_67890'
        self.lib=library(128,771)
        b=Bank(self.lib)
        ex.save(self.src/'initial_bank.json',dict(start=self.lib,genes=b.spec(),
                history=[dict(epoch=i,rmse=25.) for i in range(61)]))
        export_net(torch.nn.Sequential(b,Readout(torch.ones(3,128))),self.src/'initial_weights.json')
        self.pop=[]

    def make_generation(self,gen):
        births=[]
        for pos in range(64):
            seed=ex._seed(self.cfg,67890,0,gen,pos)
            genes,meta=propose(self.pop,self.lib,self.cfg,random.Random(seed),gen,pos)
            k=len(genes)
            score=pos+1.
            births.append(dict(id=f'g{gen:03d}i{pos:02d}',generation=gen,restart=0,test_seed=67890,
                 k=k,seed=seed,genes=genes,start=genes,complexity=complexity(genes),rmse=score,
                 corr=torch.eye(k).tolist(),warm=score,seconds=1.,proxy=score,effective_rank=k,
                 history=[dict(epoch=i,rmse=score) for i in range(0,201,50)],**meta))
        pool=self.pop+births
        self.pop=survive(pool,len(pool))[:64]
        for r in births:
            r['survived']=r in self.pop
        p=self.src/'restart_00'/f'generation_{gen:03d}.json'
        ex.save(p,dict(generation=gen,births=births,survivors=self.pop))
        return p

    def test_all_twenty_and_no_repeat(self):
        first=self.make_generation(0)
        for gen in range(1,20):
            self.make_generation(gen)
        ex.save(self.src/'restart_00/pending.json',{})
        ex.save(self.src/'restart_01/generation_000.json',{})
        self.assertIn('20/20',reuse_full(self.root,self.cfg,'x'))
        self.assertIn('existing',reuse_full(self.root,self.cfg,'x'))
        self.assertEqual((self.root/'fold_67890/restart_00'/first.name).read_bytes(),first.read_bytes())
        self.assertEqual(len(list((self.root/'fold_67890').rglob('*.json'))),22)
        provenance=ex.read(self.root/'reuse.json')
        self.assertNotIn(str(self.root.parent),json.dumps(provenance))
        self.assertEqual(provenance['candidates'],1280)

    def test_truncated_prefix(self):
        self.make_generation(0)
        p=self.make_generation(1)
        self.make_generation(2)
        p.write_text('{')
        self.assertIn('1/20',reuse_full(self.root,self.cfg,'x'))
        self.assertEqual(len(list(self.root.rglob('generation_*'))),1)

    def test_revision_and_population_guard(self):
        self.make_generation(0)
        old=ex.read(self.source/'settings.json')
        ex.save(self.source/'settings.json',dict(old,revision='example'))
        self.assertIn('No compatible',reuse_full(self.root,self.cfg,'x'))
        ex.save(self.source/'settings.json',old)
        self.assertIn('differ',reuse_full(self.root,dict(self.cfg,pop=16),'x'))
        self.assertFalse((self.root/'fold_67890').exists())

    def test_existing_medium_not_mixed(self):
        ex.save(self.root/'fold_67890/restart_00/pending.json',{'ok':1})
        self.assertIn('existing',reuse_full(self.root,self.cfg,'x'))
        self.assertFalse((self.root/'fold_67890/initial_bank.json').exists())


if __name__=='__main__':
    unittest.main()
