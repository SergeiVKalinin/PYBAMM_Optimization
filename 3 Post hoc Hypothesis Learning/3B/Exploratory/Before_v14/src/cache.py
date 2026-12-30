"""Validated, sharded binary cache of the public waveform cohort."""
from pathlib import Path
import hashlib, os, time
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
from data_3b import ensure_inputs

PARTS = {'cohort.00': 'eeb2c27980317237432bf409fe24ac3aee4464eb877bc4c5b82b1f7040363195', 'cohort.01': '3b7fcaea9464c56b3e13e6981551cd768bd922091e63b1ef63b8e257cc29e7ca', 'cohort.02': '9980212d7f77405bc2f092e18a3d804147d3d8cc405e7bc77d0e526b5fdd014e', 'cohort.03': 'd48993311e4dc3686277cc304637191ab3ee747c6534aabfa2e4916dd0f2b2ea', 'cohort.04': 'f5ffe71932e0d8e115c1559234d3c9f6fe70ffe8f4bf9132a51e87d7ba1b8e69', 'cohort.05': '7efe8322a9fe1d7a0bc224a512c28fa5c6bb6d6e11cb1505dd883a1139acd02a', 'cohort.06': 'f2bcee2938f4b9c9acd910b1dceae8d68eeed9e3f4f01811bb575500b7b91c8b', 'cohort.07': '81b31c4bf34127129f1e8f08bdba48c9571462bc511bfe6d7269036149650de3', 'cohort.08': '132aa96643329e21505f676ffcf7886f103d3965ad910aaa1406d94b198ff32a', 'cohort.09': '336e56f3d6c7bfb6ce154cb5c5a14f9877ffd4144609e45a9fc7d458a9f28d3d', 'cohort.10': '7646ac3a073c15e9f0f5c6c54ba78a9f3eb80a552e41047af14fec42c9a0f090'}


def load_inputs(destination, url, archive='', rebuild=False):
    """Offline bundle cache, Type C ZIP, or the same cohort from 96 pinned campaigns."""
    destination=Path(destination)
    inputs=destination/'inputs'
    if archive or all((inputs/f).exists() for f in ('groups.csv','waveforms.npz')):
        return ensure_inputs(inputs,archive or None)
    if rebuild:
        return ensure_inputs(inputs,directory=destination/'public_bundles')
    folder=destination/'cohort'
    folder.mkdir(parents=True, exist_ok=True)
    def fetch(item):
        name,digest=item
        local=Path(__file__).resolve().parent.parent/'data'/name
        stored=folder/name
        for p in (local,stored):
            if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==digest:
                return p
        for attempt in range(4):
            try:
                with urlopen(url+'data/'+name,timeout=150) as stream:
                    data=stream.read()
                if hashlib.sha256(data).hexdigest()!=digest:
                    raise ValueError('Cache part failed checksum '+name)
                tmp=stored.with_suffix('.part'+name[-2:])
                tmp.write_bytes(data)
                tmp.replace(stored)
                return stored
            except Exception:
                if attempt==3:
                    raise RuntimeError('Could not load '+name+'. Retry, supply TYPE_C_ZIP, or enable REBUILD_RAW.')
                time.sleep(2**attempt)
    print("Validating the 40.9 MB prepared cohort.")
    with ThreadPoolExecutor(max_workers=4) as pool:
        shards=list(pool.map(fetch,PARTS.items()))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        z=Path(tmp)/'cohort.zip'
        with z.open('wb') as f:
            for p in shards:
                f.write(p.read_bytes())
        return ensure_inputs(inputs,z)
