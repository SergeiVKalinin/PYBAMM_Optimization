"""Evolution of analytical descriptors. Only fitting-set correlations enter proposals.

A gene is [family, parameter_values] in the order given by temporal.PARAMS.
Each child carries an origin list per gene. IDs end with a zero-based gene index.
Fresh genes have no origins. A merge can have several origins. The parent lists are
never modified. Selection uses inner RMSE, bank size and analytical complexity.
"""
import math
import random
from itertools import combinations

import numpy as np
from temporal import GENES, BOUNDS, PARAMS


# Relative weights of the eight non-compression operators, unchanged across modes.
BASE = dict(addition=10, deletion=10, replacement=10, crossover=15, duplication=15,
            numerical=10, structural=10, immigration=5)
COMPRESSION = {"light": (.05, .10), "heavy": (.20, .30)}


def probabilities(intensity):
    """Unconditional requested probabilities for offspring, excluding generation 0."""
    if intensity not in COMPRESSION:
        raise ValueError(f"Unknown intensity {intensity!r}. Choose light or heavy.")
    prune, fuse = COMPRESSION[intensity]
    remaining = (1 - prune - fuse) / sum(BASE.values())
    return {**{name: weight * remaining for name, weight in BASE.items()},
            "pruning": prune, "fusion": fuse}


def _sample(key, rng):
    lo, hi = BOUNDS[key]
    # Keep initial values away from the extremes of the sigmoid parameterization.
    q = rng.uniform(.04, .96)
    if key == "tau_s":
        return lo * (hi / lo) ** q
    return lo + (hi - lo) * q


def library(size, seed):
    """Keep the original 24 entries, then cycle the parameterized grammar."""
    if size < 1:
        raise ValueError("The descriptor library must be nonempty")
    lib = [[kind, list(map(float, values))] for kind, values in GENES[:min(size, 24)]]
    rng = random.Random(seed)
    families = [kind for kind in PARAMS if PARAMS[kind]]
    while len(lib) < size:
        rng.shuffle(families)
        for kind in families[:size-len(lib)]:
            lib.append([kind, [_sample(key, rng) for key in PARAMS[kind]]])
    return lib


# Discrete description-length proxy. A smooth threshold counts as one primitive.
# Include a unit cost per fitted scalar and two more for a memory state.
COST = dict(duration=1, net=1, positive=2, variation=3, voltage=3, current=3,
            reverse=4, joint=5, moving=7, gated=6, memory=4, early=6, late=6,
            dwell=2, slope=6, peak=5, decay=5, moving_gate=10)


def complexity(genes):
    return sum(COST.get(kind, 6) + len(values) + 2 * ("tau_s" in PARAMS[kind])
               for kind, values in genes)


def survive(rows, n):
    """NSGA-II survival, including finite crowding scores for JSON checkpoints.

    Both parents and children are candidates. For each nonconstant objective the
    boundary points get an effectively infinite score. Other points receive the
    sum of their normalized neighbor gaps. Ties are stable in input order.
    """
    if not rows or n <= 0:
        return []
    objectives = np.asarray([[r["rmse"], r["k"], r["complexity"]] for r in rows], float)
    if not np.isfinite(objectives).all():
        raise ValueError("All Pareto objectives must be finite")
    u, v = objectives[:, None, :], objectives[None, :, :]
    dominates = (u <= v).all(axis=2) & (u < v).any(axis=2)
    remaining = dominates.sum(axis=0)
    selected = []
    rank = 0
    while len(selected) < min(len(rows), n):
        front = np.flatnonzero(remaining == 0)
        crowd = np.zeros(len(front))
        for column in objectives[front].T:
            order = np.argsort(column, kind="stable")
            vals = column[order]
            span = vals[-1] - vals[0]
            if span > 0:
                crowd[order[[0, -1]]] = 1e9
                crowd[order[1:-1]] += (vals[2:] - vals[:-2]) / span
        for i, score in zip(front, crowd):
            rows[i].update(rank=rank, crowding=float(min(score, 1e9)))
        selected.extend(rows[front[j]] for j in np.argsort(-crowd, kind="stable"))
        remaining[front] = -1
        remaining -= dominates[front].sum(axis=0)
        rank += 1
    return selected[:n]


def _choose(pool, rng):
    # Two-way crowded tournament among parents eligible for this operation.
    return min(rng.sample(pool, min(2, len(pool))),
               key=lambda r: (r["rank"], -r["crowding"]))


def _corr(parent, i, j):
    val = parent["corr"][i][j]
    return min(abs(float(val)), 1.) if val is not None and math.isfinite(val) else 0.


def _clusters(parent, threshold):
    """Complete-link agglomeration. A single bridging pair cannot join two clusters."""
    groups = [[i] for i in range(len(parent["genes"]))]
    while len(groups) > 1:
        links = ((min(_corr(parent, a, b) for a in groups[i] for b in groups[j]), i, j)
                 for i, j in combinations(range(len(groups)), 2))
        score, i, j = max(links)
        if score < threshold:
            break
        groups[i].extend(groups.pop(j))
    return [group for group in groups if len(group) > 1]


def _perturb(gene, rng):
    kind, values = gene
    new = []
    for key, val in zip(PARAMS[kind], values):
        lo, hi = BOUNDS[key]
        if key == "tau_s":
            val, lo, hi = map(math.log, (val, lo, hi))
        change = rng.gauss(0, .055) * (hi - lo)
        margin = .002 * (hi - lo)
        moved = min(max(val + change, lo + margin), hi - margin)
        new.append(math.exp(moved) if key == "tau_s" else moved)
    return [kind, new]


def _change_family(gene, lib, rng):
    """Keep shared physical parameters and sample newly introduced parameters."""
    kind, values = gene
    old = dict(zip(PARAMS[kind], values))
    options = sorted({g[0] for g in lib if g[0] != kind})
    near = [k for k in options if old.keys() & set(PARAMS[k])]
    other = rng.choice(near or options)
    return [other, [old[key] if key in old else _sample(key, rng) for key in PARAMS[other]]]


def _mix(a, b):
    """Midpoint in physical units, or in log seconds for causal memory times."""
    assert a[0] == b[0]
    kind = a[0]
    return [kind, [math.sqrt(x * y) if key == "tau_s" else (x + y) / 2
                   for key, x, y in zip(PARAMS[kind], a[1], b[1])]]


def _key(gene):
    return gene[0], tuple(gene[1])


def _origin(parent, i):
    return f"{parent['id']}:{i}"


def _entries(parent):
    return [(g, [_origin(parent, i)]) for i, g in enumerate(parent["genes"])]


def _finish(entries, meta):
    """Copy the bank and collapse exact duplicate expressions before learning."""
    unique = {}
    for gene, lineage in entries:
        unique.setdefault(_key(gene), []).extend(lineage)
    genes = [[name, list(map(float, values))] for name, values in unique]
    meta.update(origin=list(unique.values()), exact_removed=len(entries) - len(genes))
    return genes, meta


def _fusion_pair(pop, rng):
    # Within an individual prefer the most correlated same-family pair.
    eligible = {}
    for row in pop:
        genes = row["genes"]
        pairs = [(i, j) for i, j in combinations(range(len(genes)), 2)
                 if genes[i][0] == genes[j][0] and _key(genes[i]) != _key(genes[j])]
        if pairs:
            eligible[row["id"]] = max(pairs, key=lambda ij: _corr(row, *ij))
    if eligible:
        parent = _choose([p for p in pop if p["id"] in eligible], rng)
        i, j = eligible[parent["id"]]
        return parent, i, parent, j
    # One member per parent is still a viable two-parent fusion.
    pools = {}
    for row in pop:
        for i, (kind, values) in enumerate(row["genes"]):
            if values:
                pools.setdefault(kind, []).append((row, i))
    candidates = [group for group in pools.values()
                  if len({_key(p["genes"][i]) for p, i in group}) > 1]
    if not candidates:
        return None
    group = rng.choice(candidates)
    a, i = rng.choice(group)
    b, j = rng.choice([(p, j) for p, j in group if _key(p["genes"][j]) != _key(a["genes"][i])])
    return a, i, b, j


def propose(pop, lib, cfg, rng, generation, pos):
    """Sample one operation and return an unevaluated child with its genealogy.

    Probability is allocated to an operation first. Eligible parents then compete.
    Infeasible events become explicit immigrants, leaving the original requested
    label in the log. Parents stay in the pool for survival against trained children.
    """
    limit = min(cfg["kmax"], len(lib))
    threshold = float(cfg.get("prune_corr", .99))
    if not 0 < threshold <= 1 or limit < 1:
        raise ValueError("Invalid bank size or pruning threshold")
    probs = probabilities(cfg["intensity"])
    op = "initial" if generation == 0 else rng.choices(list(probs), weights=list(probs.values()))[0]
    meta = dict(op=op, requested=op, parents=[])

    def fresh(reason=None):
        if reason:
            meta.update(op="immigration", fallback=reason, parents=[])
        k = 1 + pos % limit if generation == 0 else rng.randint(1, limit)
        return _finish([(gene, []) for gene in rng.sample(lib, k)], meta)

    if op in ("initial", "immigration"):
        return fresh()
    if op == "fusion":
        pair = _fusion_pair(pop, rng)
        if pair is None:
            return fresh("No distinct same-family pair")
        parent, i, other, j = pair
        entries = _entries(parent)
        a, b = parent["genes"][i], other["genes"][j]
        meta.update(parents=[parent["id"]], family=a[0], cross_parent=other is not parent)
        entries[i] = (_mix(a, b), [_origin(parent, i), _origin(other, j)])
        if other is parent:
            meta["similarity"] = _corr(parent, i, j)
            entries.pop(j)  # combinations guarantee i < j
        else:
            meta["parents"].append(other["id"])
        return _finish(entries, meta)

    def eligible(row):
        genes = row["genes"]
        if op == "pruning":
            return any(_corr(row, i, j) >= threshold for i, j in combinations(range(len(genes)), 2))
        if op in ("duplication", "numerical"):
            return (op == "numerical" or len(genes) < limit) and any(g[1] for g in genes)
        if op == "deletion":
            return len(genes) > 1
        if op == "addition":
            return len(genes) < limit
        return True

    pool = [p for p in pop if eligible(p)]
    if not pool:
        return fresh(f"No eligible parent for {op}")
    parent = _choose(pool, rng)
    entries = _entries(parent)
    meta["parents"] = [parent["id"]]
    if op == "pruning":
        groups = _clusters(parent, threshold)
        drop, details = set(), []
        for group in groups:
            # Vary representatives across offspring to avoid a fixed preference.
            simplest = min(group, key=lambda i: complexity([entries[i][0]]))
            keep = simplest if rng.random() < .5 else rng.choice(group)
            drop.update(i for i in group if i != keep)
            details.append(dict(members=group, retained=keep,
                                min_abs_corr=min(_corr(parent, i, j) for i, j in combinations(group, 2))))
        meta.update(clusters=details, removed=sorted(drop))
        entries = [entry for i, entry in enumerate(entries) if i not in drop]
    elif op == "deletion":
        idx = rng.randrange(len(entries))
        meta["removed"] = [idx]
        entries.pop(idx)
    elif op in ("addition", "replacement"):
        present = {_key(gene) for gene, _ in entries}
        free = [g for g in lib if _key(g) not in present]
        if not free:
            return fresh("All templates already in parent")
        if op == "replacement":
            idx = rng.randrange(len(entries))
            meta["removed"] = [idx]
            entries.pop(idx)
        entries.append((rng.choice(free), []))
    elif op in ("numerical", "duplication"):
        idx = rng.choice([i for i, (g, _) in enumerate(entries) if g[1]])
        gene, origin = entries[idx]
        mutant = (_perturb(gene, rng), origin)
        if op == "duplication":
            entries.append(mutant)
        else:
            entries[idx] = mutant
    elif op == "structural":
        idx = rng.randrange(len(entries))
        gene, origin = entries[idx]
        entries[idx] = (_change_family(gene, lib, rng), origin)
    elif op == "crossover":
        others = [p for p in pop if p["id"] != parent["id"]]
        if not others or limit < 2:
            return fresh("Crossover requires two parents and two slots")
        other = _choose(others, rng)
        meta["parents"].append(other["id"])
        second = _entries(other)
        rng.shuffle(entries)
        rng.shuffle(second)
        k = rng.randint(2, min(limit, len(entries) + len(second)))
        entries = entries[:1] + second[:1] + rng.sample(entries[1:] + second[1:], k - 2)
    else:
        raise ValueError(op)
    return _finish(entries, meta)
