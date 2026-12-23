#!/usr/bin/env python3
"""Compare the numbers a tracker gave with the people you marked (tools/mark_people.html).

  python tools/score_ids.py class_truth.csv output/class_tracks.csv
  python tools/score_ids.py class_truth.csv sam3.csv sam2.csv now.csv --windows 10-22,300-312 --json scores.json

Give --windows when the tracker was run on separate parts of the video: its numbers start afresh in each part.
A folder named "labels" next to a table is used automatically, if you give only one table from that folder.
What the results mean is explained at the top of sam_tracker/score.py.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sam_tracker.score import score, tidy_text  # noqa: E402
from sam_tracker.table import load_table  # noqa: E402

COLUMNS = dict(people="people", numbers_used="numbers", extra_numbers="extra", swaps="wrong changes", new_number="new",
               takes_other="somebody else's", idf1="match", seconds_visible_without_number="sec without",
               double_boxes="double", numbers_on_nobody="on nobody")


def windows(text):
    out = [tuple(float(v) for v in part.split("-")) for part in text.split(",") if part.strip()]
    if any(len(w) != 2 or w[1] <= w[0] for w in out):
        raise argparse.ArgumentTypeError("write windows as start-end in seconds, for example 10-22,300-312")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("truth", help="the CSV file saved by mark_people.html")
    ap.add_argument("tables", nargs="+", help="one or more track tables (CSV)")
    ap.add_argument("--labels", help="folder with label maps (only with one table)")
    ap.add_argument("--windows", type=windows, help="parts of the video in seconds, for example 10-22,300-312")
    ap.add_argument("--json", help="also save all results, with every person's numbers, to this file")
    args = ap.parse_args()
    if args.labels and len(args.tables) > 1:
        ap.error("--labels works with one table only. Put a folder named labels next to each table instead")
    truth, results = pd.read_csv(args.truth), {}
    for path in map(Path, args.tables):
        name = path.stem if path.stem not in results else str(path)
        alone = sum(Path(p).resolve().parent == path.resolve().parent for p in args.tables) == 1
        labels = args.labels or (path.parent / "labels" if alone else None)
        results[name] = score(truth, load_table(path), labels, args.windows)
        print(tidy_text(results[name], name) + "\n")
    if len(results) > 1:
        print(pd.DataFrame({n: {v: r["overall"][k] for k, v in COLUMNS.items()} for n, r in results.items()}).T.to_string())
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
