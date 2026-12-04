"""Assemble and verify the public files used by the native M9 controller."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
B80 = "finance_program_student_b80_eval_20261021_r2"


def read(path):
    return json.loads(Path(path).read_bytes())


def prepare(destination, scopes):
    """Use a private temporary directory per process. Preserve archived files."""
    destination = Path(destination)
    for name, entry in read(ROOT / "native/files.json").items():
        data = (ROOT / entry["source"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Unexpected native file: {name}")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    expected = read(ROOT / "assets/vendor-hashes.json")
    base = destination / B80
    manifest = base / "runtime-inputs/manifest.json"
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(json.dumps({"vendor_files_sha256": expected}), encoding="utf-8")
    scoped = destination / "finance_program_recovery_source_scope_20261024_r9/source-scopes.json"
    scoped.write_text(json.dumps({"rows": scopes}, ensure_ascii=False), encoding="utf-8")
    return destination
