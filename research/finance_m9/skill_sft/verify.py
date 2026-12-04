"""Recompute paired end-to-end scores from the released per-field results."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def counts(row):
    matches = {}
    for arm in ("baseline", "accepted"):
        matches[arm] = int(row[f"{arm}_valid"] == "1" and
                           (row[f"{arm}_category"], row[f"{arm}_grade"]) == (row["category"], row["grade"]))
    left, right = matches["baseline"], matches["accepted"]
    return Counter(n=1, before=left, after=right, wins=int(right > left), losses=int(left > right),
                   old_valid=int(row["baseline_valid"]), valid=int(row["accepted_valid"]),
                   old_calls=int(row["baseline_calls"]), calls=int(row["accepted_calls"]),
                   expert=int(row["used_specialist"]))


def verify():
    for name in ("ranker", "stock_trade"):
        folder = HERE / "weights" / name
        receipt = json.loads((folder / "sft.json").read_bytes())
        for path, key in [("adapter_model.safetensors", "sha256"), ("examples.json", "data_sha256")]:
            assert hashlib.sha256((folder / path).read_bytes()).hexdigest() == receipt[key]
    with (HERE / "results/fields.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({r["source_id"] for r in rows}) == 839
    for split, expected_size in (("VAL", 422), ("TEST", 417)):
        fields = [r for r in rows if r["split"] == split]
        assert len(fields) == expected_size
        report = json.loads((HERE / f"results/{split.lower()}-scores.json").read_bytes())["all"]
        total = Counter()
        cats, tables = defaultdict(Counter), defaultdict(Counter)
        for row in fields:
            tally = counts(row)
            total.update(tally)
            cats[row["category"].split("/")[-1]].update(tally)
            tables[row["table_name"] or "(unnamed)"].update(tally)
        assert total == report["scores"] and cats == report["cats"] and tables == report["tables"]
        print(f"{split}: {total['before']} -> {total['after']} / {total['n']}, "
              f"{total['wins']} gained, {total['losses']} lost")


if __name__ == "__main__":
    verify()
