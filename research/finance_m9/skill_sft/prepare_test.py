"""Recreate the two public TEST lookup contexts from the official finance split."""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def prepare(source, output):
    source_rows = {r["id"]: r for r in json.loads(source.read_bytes())}
    groups = {107: [], 310: []}
    with (HERE / "results/fields.csv").open(encoding="utf8", newline="") as stream:
        for record in csv.DictReader(stream):
            if record["split"] != "TEST":
                continue
            sid = record["source_id"]
            keys = ["table_name", "table_description", "field_name", "field_description"]
            if record["include_database_name"] == "1":
                keys.insert(0, "database_name")
            metadata = {k: source_rows[sid]["metadata"][k] for k in keys}
            groups[int(record["context_size"])].append({"source_id": sid, "metadata": metadata})
    for size, rows in groups.items():
        if len(rows) != size:
            raise ValueError(f"Expected {size} TEST fields")
    output.mkdir(parents=True, exist_ok=True)
    for size, rows in groups.items():
        with (output / f"test{size}.json").open("x", encoding="utf8") as stream:
            json.dump({"split": "TEST", "rows": rows}, stream, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Official DCG_FIN_TEST.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
