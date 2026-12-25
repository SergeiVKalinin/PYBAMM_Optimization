"""Restore the exact uncompressed proposal ledgers after downloading the GitHub run folder."""
from pathlib import Path
import gzip,json,hashlib
root=Path(__file__).resolve().parent
manifest=json.loads((root/"github_storage_manifest.json").read_text())
for logical,metadata in manifest["logical_files"].items():
    stored=root/metadata["stored_as"]
    assert hashlib.sha256(stored.read_bytes()).hexdigest()==metadata["compressed_sha256"],stored
    data=gzip.decompress(stored.read_bytes())
    assert hashlib.sha256(data).hexdigest()==metadata["original_sha256"],logical
    (root/logical).write_bytes(data)
    print("Restored and verified:",logical)
