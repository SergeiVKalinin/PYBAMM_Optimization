"""Recover the first completed Full search prefix in a Medium run, locally only."""
import hashlib
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from experiment import _seed
from genetics import complexity, library, probabilities
from temporal import PARAMS, ROTATIONS, reload_net

ORIGINAL = 'be1346acb9be177391a1fa8ed045e5d5f1e3df89'
SEARCH = dict(size=128, pop=64, generations=20, kmax=12, initial=60, steps=200,
              batch=192, warmup=40, refit_warmup=250)
BAD = (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, OverflowError)


def _check(condition):
    if not condition:
        raise ValueError('Incompatible checkpoint')


def _load(path):
    _check(path.is_file() and not path.is_symlink() and path.stat().st_size <= 4_000_000)
    raw = path.read_bytes()
    value = json.loads(raw)
    json.dumps(value, allow_nan=False)  # Reject non-finite numbers, including overflows.
    return value, raw


def _genes(bank, start):
    _check(len(bank) == len(start))
    for (kind, params), (old, _) in zip(bank, start):
        _check(kind == old and len(params) == len(PARAMS[kind]))
        _check(all(math.isfinite(v) for v in params))


def _generation(checkpoint, index, cfg, previous):
    births, retained = checkpoint['births'], checkpoint['survivors']
    _check(checkpoint['generation'] == index and len(births) == len(retained) == cfg['pop'])
    pool = {row['id']: row for row in previous}
    for pos, row in enumerate(births):
        _check(row['id'] == f'g{index:03d}i{pos:02d}' and row['generation'] == index)
        _check(row['restart'] == 0 and row['test_seed'] == 67890)
        _check(row['seed'] == _seed(cfg, 67890, 0, index, pos))
        k = row['k']
        _check(1 <= k <= cfg['kmax'] and k == len(row['genes']) == len(row['origin']))
        _genes(row['genes'], row['start'])
        _check(row['complexity'] == complexity(row['genes']))
        _check(np.shape(row['corr']) == (k,k) and np.isfinite(row['corr']).all())
        _check([r['epoch'] for r in row['history']] == [0, 50, 100, 150, 200])
        _check(row['rmse'] == min(r['rmse'] for r in row['history']) >= 0)
        _check(all(v in pool for v in row['parents']))
        _check(all(key in row for key in ('survived','op','requested','warm','seconds','proxy','effective_rank')))
        pool[row['id']] = row
    _check(len({r['id'] for r in retained}) == cfg['pop'])
    for row in retained:
        original = pool[row['id']]
        _check(row == dict(original, rank=row['rank'], crowding=row['crowding']))
    return retained


def _prefix(source, expected):
    _check(not source.is_symlink() and _load(source/'settings.json')[0] == expected)
    src = source/'fold_67890'
    _check(not src.is_symlink())
    bank, b = _load(src/'initial_bank.json')
    weights, w = _load(src/'initial_weights.json')
    _check(bank['start'] == library(128, expected['seed']))
    _check([r['epoch'] for r in bank['history']] == list(range(61)))
    _check(all(r['rmse'] >= 0 for r in bank['history']))
    _genes(bank['genes'],bank['start'])
    _check(bank['genes'] == weights['spec'])
    with torch.random.fork_rng(devices=[]):
        model = reload_net(src/'initial_weights.json')
        _check(all(torch.isfinite(t).all().item() for t in model.state_dict().values()))
    files = {'initial_bank.json': b, 'initial_weights.json': w}
    previous = []
    for index in range(expected['generations']):
        path = f'restart_00/generation_{index:03d}.json'
        try:
            _check(not (src/'restart_00').is_symlink())
            record, raw = _load(src/path)
            previous = _generation(record, index, expected, previous)
        except BAD:
            break  # Nothing after a gap or an incomplete generation may be imported.
        files[path] = raw
    return files


def reuse_full(root, cfg, label):
    """Use a matching old Full checkpoint once. Existing Medium work always wins."""
    root = Path(root)
    if cfg.get('mode') != 'medium':
        return 'Full checkpoint import applies to Medium only.'
    if cfg.get('restarts') != 1 or ROTATIONS[0] != (42,12345,67890) or any(
            cfg.get(k) != v for k,v in SEARCH.items()):
        return 'Search settings differ. Skipped Full import.'
    if not re.fullmatch(r'[A-Za-z0-9_-]+', label):
        return 'Skipped Full import because the label is invalid.'
    if any(root.glob('fold_*')) or any((root/p).exists() for p in
            ['reuse.json','single_bank','fronts.csv','metrics.csv','bank_67890.csv']):
        return 'Retaining existing Medium checkpoints.'
    expected = dict(SEARCH, mode='full', intensity=cfg['intensity'], seed=cfg['seed'],
                    prune_corr=cfg['prune_corr'], probabilities=probabilities(cfg['intensity']),
                    epochs=60, restarts=5, revision=ORIGINAL)
    if cfg['probabilities'] != expected['probabilities']:
        return 'Compression settings differ. Skipped Full import.'
    name = f"full_{cfg['intensity']}_{cfg['seed']}_{label}"
    locations = [root.parent, Path.cwd()/'work_3b_v2'/'runs']
    drive = Path('/content/drive/MyDrive/PyBaMM_3B_v2/runs')
    if drive.is_dir():
        locations.append(drive)
    files = {}
    for base in dict.fromkeys(locations):
        try:
            candidate = _prefix(base/name, expected)
        except BAD:
            continue
        if len(candidate) > len(files):
            files = candidate
    if not files:
        return 'No compatible Full checkpoint found. Starting Medium from scratch.'
    count = len(files)-2
    info = dict(source_run=name, revision=ORIGINAL, test_seed=67890, restart=0,
                generations=count, candidates=count*64,
                sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    root.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)/'fold_67890'
        for key, raw in files.items():
            path = stage/key
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(raw)
        if (root/stage.name).exists() or (root/'reuse.json').exists():
            return 'Retaining existing Medium checkpoints.'
        stage.rename(root/stage.name)
        with (root/'reuse.json').open('x') as fp:
            json.dump(info,fp,indent=2)
    return f'Reused the Full initial bank and {count}/20 complete generations ({count*64:,} candidates).'
