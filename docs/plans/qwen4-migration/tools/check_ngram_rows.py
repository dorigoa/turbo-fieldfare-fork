# S8 step 4: compare the 64 golden n-gram records in
# Tests/Qwen4Fixtures/checkpoint/ngram_rows.json against the rows packed in
# the installed scratch/qwen4.gturbo. Each golden entry is (head, row,
# record_hex); the installed row `r` of head `h` lives at offset r * 72 in
# ngram/head_HH.bin (D8, C5). Usage:
#   python3 -I check_ngram_rows.py [--gturbo DIR] [--golden FILE]
# Exit 0 only when every record is byte-identical.
import argparse
import json
import sys
from pathlib import Path

RECORD_BYTES = 72


def main() -> int:
    repo = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gturbo", default=str(repo / "scratch/qwen4.gturbo"))
    parser.add_argument(
        "--golden",
        default=str(repo / "Tests/Qwen4Fixtures/checkpoint/ngram_rows.json"))
    args = parser.parse_args()

    gturbo = Path(args.gturbo)
    layout = json.loads((gturbo / "ngram/layout.json").read_text())
    if layout.get("recordBytes") != RECORD_BYTES:
        print(f"layout.json recordBytes is {layout.get('recordBytes')}, "
              f"expected {RECORD_BYTES}", file=sys.stderr)
        return 1

    golden = json.loads(Path(args.golden).read_text())
    failures = 0
    for entry in golden:
        head, row, expected_hex = entry["head"], entry["row"], entry["record_hex"]
        expected = bytes.fromhex(expected_hex)
        if len(expected) != RECORD_BYTES:
            print(f"golden head {head} row {row}: {len(expected)} bytes, "
                  f"expected {RECORD_BYTES}", file=sys.stderr)
            failures += 1
            continue
        heads = layout["heads"]
        if head >= len(heads) or heads[head]["file"] != f"head_{head:02d}.bin":
            print(f"golden head {head}: layout has no such head", file=sys.stderr)
            failures += 1
            continue
        rows = heads[head]["rows"]
        if row >= rows:
            print(f"golden head {head} row {row}: head has {rows} rows",
                  file=sys.stderr)
            failures += 1
            continue
        path = gturbo / "ngram" / heads[head]["file"]
        with path.open("rb") as handle:
            handle.seek(row * RECORD_BYTES)
            actual = handle.read(RECORD_BYTES)
        if actual != expected:
            print(f"MISMATCH head {head} row {row} in {path.name}",
                  file=sys.stderr)
            failures += 1

    total = len(golden)
    if failures:
        print(f"{failures} of {total} records differ", file=sys.stderr)
        return 1
    print(f"OK: {total} of {total} records identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())