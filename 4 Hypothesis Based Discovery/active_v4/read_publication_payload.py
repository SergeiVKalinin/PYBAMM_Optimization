"""Bounded local byte transfer to the authorized GitHub tool orchestrator."""
from pathlib import Path
import base64
import json
import sys

manifest=json.loads((Path(__file__).resolve().parent/'publication_manifest.json').read_text())
index=int(sys.argv[1]);offset=int(sys.argv[2]);count=int(sys.argv[3])
entry=manifest['files'][index]
path=Path(entry['local'])
assert path.stat().st_size==entry['bytes']
with path.open('rb') as stream:
    stream.seek(offset)
    data=stream.read(count)
sys.stdout.write(base64.b64encode(data).decode('ascii'))
