"""Verify the files listed in the documentation package manifest."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "PROJECT_MANIFEST.json").read_text(encoding="utf-8"))
for rel, expected in manifest["files_sha256"].items():
    path = (root / rel).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise SystemExit(f"Missing or invalid file: {rel}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Fingerprint mismatch: {rel}")
print(f"PASS: {len(manifest['files_sha256'])} listed documentation-package files verified.")
