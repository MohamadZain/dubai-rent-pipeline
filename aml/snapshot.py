"""snapshot.py - verify the retained data snapshot before training or evaluating on it.

Copied from Lab-8 project/ml_contract.py (snapshot_fingerprint), unchanged except for the
error messages. The snapshot is the folder aml/retain_for_aml.py wrote and registered as
dubai-rents-features:<version>: every *.parquet part must be listed in _manifest.json with the
same SHA-256, and the manifest must hash to its own snapshot_sha256. One changed byte stops the job.
"""
import hashlib
import json
from pathlib import Path


def snapshot_fingerprint(folder):
    root = Path(folder)
    manifest = root / "_manifest.json"
    if not manifest.exists():
        raise ValueError(f"no _manifest.json in {folder}: register a snapshot made by aml/retain_for_aml.py")
    data = json.loads(manifest.read_text())
    actual = {str(p.relative_to(root)) for p in root.rglob("*.parquet")}
    if actual != {p["path"] for p in data["parts"]}:
        raise ValueError("the snapshot's parquet parts differ from its _manifest.json")
    for part in data["parts"]:
        h = hashlib.sha256()
        with (root / part["path"]).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != part["sha256"]:
            raise ValueError(f"snapshot bytes changed: {part['path']}")
    payload = {k: v for k, v in data.items() if k != "snapshot_sha256"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if digest != data["snapshot_sha256"]:
        raise ValueError("the snapshot manifest does not hash to its snapshot_sha256")
    return digest
