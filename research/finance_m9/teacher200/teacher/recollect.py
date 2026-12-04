"""Request fresh teacher replies under each retained field's recorded protocol."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def prepare_worker(worker):
    """Materialize the collector's pinned import layout in a private directory."""
    original = json.loads((HERE / "runtime-sha256.json").read_bytes())
    sources = json.loads((HERE / "runtime-layout.json").read_bytes())
    manifest = {}
    for virtual, relative in sources.items():
        source = HERE / relative
        if hashlib.sha256(source.read_bytes()).hexdigest() != original[virtual]:
            raise ValueError(f"Unexpected teacher input or runtime source: {relative}")
        destination = worker / virtual
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        manifest[virtual] = original[virtual]
    (worker / "runtime-sha256.json").write_bytes(
        json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("indices", nargs="+", type=int)
    args = parser.parse_args()
    protocols = json.loads((HERE/"protocols.json").read_bytes())
    unknown = [i for i in args.indices if str(i) not in protocols["by_source_index"]]
    if unknown:
        parser.error(f"Source index outside the released 200 fields: {unknown}")
    with tempfile.TemporaryDirectory() as temp:
        worker = Path(temp)
        prepare_worker(worker)
        collector = worker / "runtime/collector"
        for index in args.indices:
            output = args.output.resolve() / f"field-{index:03d}"
            output.mkdir(parents=True, exist_ok=False)
            name = protocols["by_source_index"][str(index)]
            plan = dict(protocols["plans"][name], source_indices=[index])
            (output/"plan.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
            subprocess.run([sys.executable, "-B", str(collector/"smoke.py"), "run",
                            str(output/f"source-{index:03d}"), "--source-index", str(index)], check=True)
            subprocess.run([sys.executable, "-B", str(collector/"score_smoke.py"), str(output),
                            "--references", str(HERE/"references.json")], check=True)


if __name__ == "__main__":
    main()
