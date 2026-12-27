"""Run from the project directory with PYTHONPATH=src python tests/test_genetics.py."""
import copy
import json
import math
import random
import unittest
from collections import Counter

from genetics import BASE, BOUNDS, PARAMS, complexity, library, probabilities, propose, survive


class Force(random.Random):
    """Force the requested operation, keeping stochastic choices within it."""
    def __init__(self, op, seed=17):
        super().__init__(seed)
        self.op = op

    def choices(self, population, **kwargs):
        assert self.op in population
        return [self.op]


def row(label, genes, score=1):
    n = len(genes)
    return dict(id=label, genes=genes, k=n, complexity=complexity(genes), rmse=score,
                corr=[[float(a == b) for b in range(n)] for a in range(n)],
                rank=0, crowding=0.0)


class Genetics(unittest.TestCase):
    def setUp(self):
        self.lib = library(24, 99)
        self.cfg = dict(mode="light", intensity="light", kmax=6, pop=16)
        a = row("P", [self.lib[i] for i in (0, 1, 2, 3)])
        b = row("Q", [self.lib[i] for i in (5, 6, 9)])
        a["corr"] = [[1, .999, .996, .2], [.999, 1, .995, .3],
                     [.996, .995, 1, .993], [.2, .3, .993, 1]]
        self.pop = [a, b]

    def test_modes_are_independent(self):
        for intensity, pr, fu in (("light", .05, .10), ("heavy", .20, .30)):
            p = probabilities(intensity)
            self.assertAlmostEqual(sum(p.values()), 1)
            self.assertEqual((p["pruning"], p["fusion"]), (pr, fu))
            for name, w in BASE.items():
                self.assertAlmostEqual(p[name], (1-pr-fu) * w / 85)
            # Check the distribution on actual proposals in a fully eligible population.
            rng = random.Random(888)
            cfg = dict(self.cfg, intensity=intensity)
            events = Counter(propose(self.pop, self.lib, cfg, rng, 1, i)[1]["op"]
                             for i in range(5000))
            for op in p:
                self.assertAlmostEqual(events[op] / 5000, p[op], delta=.022)
        with self.assertRaises(ValueError):
            probabilities("unknown")

    def test_initialization(self):
        rng = random.Random(123)
        for size, kmax in [(24, 6), (128, 12)]:
            lib = library(size, 970)
            self.assertEqual(size, len(lib))
            self.assertEqual(len(set(map(str, lib))), size)
            self.assertEqual(lib[:24], self.lib)
            self.assertEqual(lib, library(size, 970))
            if size == 128:
                self.assertEqual(set(g[0] for g in lib), set(PARAMS))
            for i in range(kmax):
                genes, log = propose([], lib, dict(self.cfg, kmax=kmax), rng, 0, i)
                self.assertEqual(len(genes), i+1)
                self.assertEqual(log["origin"], [[]] * (i+1))

    def test_operations_and_bounds(self):
        original = copy.deepcopy(self.pop)
        for op in probabilities("light"):
            for seed in range(12):
                genes, log = propose(self.pop, self.lib, self.cfg, Force(op, seed), 1, 1)
                self.assertEqual(log["op"], op)
                self.assertEqual(len(genes), len(log["origin"]))
                self.assertEqual(len(genes), len(set(map(str, genes))))
                self.assertTrue(1 <= len(genes) <= self.cfg["kmax"])
                for family, values in genes:
                    self.assertEqual(len(values), len(PARAMS[family]))
                    for key, v in zip(PARAMS[family], values):
                        self.assertTrue(BOUNDS[key][0] <= v <= BOUNDS[key][1])
                json.dumps([genes, log], allow_nan=False)
                # Perturb a child after generation. Its parents must stay unchanged.
                genes[0][1].append(-1)
        self.assertEqual(self.pop, original)

    def test_complete_link_pruning_and_fallback(self):
        genes, log = propose(self.pop, self.lib, self.cfg, Force("pruning"), 2, 0)
        self.assertEqual(len(genes), 2)
        self.assertEqual(set(log["clusters"][0]["members"]), {0, 1, 2})
        self.assertIn(["P:3"], log["origin"])
        genes, log = propose(self.pop[1:], self.lib, self.cfg, Force("pruning"), 2, 0)
        self.assertEqual(log["requested"], "pruning")
        self.assertEqual(log["op"], "immigration")
        self.assertIn("fallback", log)

    def test_fusion_and_inheritance(self):
        # Use previously fitted values that differ from every initial template.
        g = ["memory", [4.061, 50.]]
        h = ["memory", [4.081, 200.]]
        net = row("old", [g, h, ["duration", []]])
        genes, log = propose([net], self.lib, self.cfg, Force("fusion"), 3, 0)
        self.assertEqual(log["origin"], [["old:0","old:1"],["old:2"]])
        self.assertEqual(genes[1], ["duration", []])
        self.assertAlmostEqual(genes[0][1][0], 4.071)
        self.assertAlmostEqual(genes[0][1][1], 100.)  # geometric midpoint
        genes, log = propose([row("A", [g]), row("B", [h])], self.lib,
                             self.cfg, Force("fusion"), 2, 0)
        self.assertTrue(log["cross_parent"])
        self.assertEqual(set(log["origin"][0]), {"A:0","B:0"})
        self.assertAlmostEqual(genes[0][1][1], 100.)
        genes, log = propose([row("A", [g])], self.lib, self.cfg, Force("duplication"), 1, 0)
        self.assertEqual(genes[0], g)
        self.assertNotEqual(genes[1], g)
        self.assertEqual(log["origin"], [["A:0"], ["A:0"]])

    def test_pareto_selection(self):
        rows = [dict(id=i, rmse=q[0], k=q[1], complexity=q[2])
                for i, q in enumerate([(3, 1, 2), (2, 2, 4), (1, 3, 6),
                                      (3, 3, 6), (5, 6, 8)])]
        all_rows = survive(rows, len(rows))
        self.assertEqual([r["rank"] for r in all_rows], [0, 0, 0, 1, 2])
        self.assertTrue(all(math.isfinite(r["crowding"]) for r in rows))
        self.assertEqual({r["id"] for r in survive(rows, 2)}, {0, 2})
        self.assertEqual(len(survive([dict(rows[0]) for _ in range(5)], 3)), 3)


if __name__ == "__main__":
    unittest.main()
